#!/usr/bin/env python3
"""Zero-text-cheat Social Signal Bench evaluator (mimir-22 Phase 2).

Evaluates any MimirV12Live checkpoint on the staged Interhuman Social Signal
Bench (SSB) parquet splits with a strict zero-metadata contract:

  * Only clip_id, channel_id (administrative pairing / split diagnostics),
    label_source, signals, engagement_status, and the embedded media bytes are
    ever read from parquet.  forbidden columns (transcript, youtube_id,
    youtube_url, channel_title, video_title, ...) are never selected or passed
    to the model.
  * Model input is ONLY raw decoded video frames -> frozen DINOv2 patches and
    raw decoded audio waveform -> frozen WavLM (1-layer 24Hz or all-layer
    SALMONN-2 MLF) features, plus a fixed label-free prompt for lm_head
    scoring.  No ASR/transcript/label text is ever injected.

Two complementary readouts:
  (A) probe:     regularized linear/ridge probes on mean-pooled sensory hidden
                 states (VIS, AUD, BOT, ALL_SENSORY) fitted on channel-disjoint
                 train and evaluated on held-out human expert val, with optional
                 raw frozen DINOv2 / WavLM reference baselines.
  (B) zeroshot:  native lm_head contiguous yes/no log-prob scoring for every
                 signal + 3-way engagement, raw and mean-calibrated.

Ablations:
  video config -> full, blind (drop_v), deaf (drop_a), text_only (drop both),
                  pair_swapped (real V from clip i + real A from deterministic
                  different-channel clip j)
  audio config -> full, text_only
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
)
from mimir.ssb_media import (  # noqa: E402
    decode_audio_embedded_wav,
    decode_video_embedded_mp4,
)
import train_v12_sft_stage15 as sft  # noqa: E402

# ---------------------------------------------------------------------------
# Inductive biases / official SSB schema
# ---------------------------------------------------------------------------
SIGNALS_BY_CONFIG: Dict[str, List[str]] = {
    "video": [
        "Agreement", "Confidence", "Interest", "Disagreement", "Skepticism",
        "Frustration", "Stress", "Confusion", "Hesitation", "Uncertainty",
    ],
    "audio": [
        "Agreement", "Confidence", "Interest", "Frustration",
        "Hesitation", "Uncertainty",
    ],
}
ENGAGEMENT_CLASSES: List[str] = ["engaged", "neutral", "disengaged"]
ENGAGEMENT_TO_IDX = {c: i for i, c in enumerate(ENGAGEMENT_CLASSES)}

CONDITIONS_BY_CONFIG: Dict[str, List[str]] = {
    "video": ["full", "blind", "deaf", "text_only", "pair_swapped"],
    "audio": ["full", "text_only"],
}
PROBE_POOLS_DEFAULT = "vis,aud,bot,all_sensory"
PRIMARY_POOL_DEFAULT = "all_sensory"

# Exact allowed columns read from parquet. channel_id is NEVER fed to the model;
# it exists only for deterministic different-channel pair-swap construction.
MEDIA_COL_BY_CONFIG = {"video": "video", "audio": "audio"}
STRICT_BASE_COLUMNS = {
    "clip_id", "channel_id", "label_source", "signals",
    "engagement_status", "video", "audio",
}
# Anything here (and any unlisted text metadata) must never reach the model.
FORBIDDEN_TEXT_COLUMNS = frozenset({
    "transcript", "youtube_id", "youtube_url", "channel_id",
    "channel_title", "video_title", "published_at", "selection",
    "media_license", "start_ms", "end_ms", "duration_ms",
})
# channel_id is required for admin pairing but forbidden as model input; keep a
# separate model-input guard below.  The loader allowlist permits channel_id.
LOADER_FORBIDDEN_COLUMNS = FORBIDDEN_TEXT_COLUMNS - {"channel_id"}
MODEL_INPUT_FORBIDDEN_COLUMNS = FORBIDDEN_TEXT_COLUMNS | {"clip_id", "label_source"}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [ssb-eval] {msg}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description="Zero-text-cheat Social Signal Bench evaluator (MimirV12Live)")
    ap.add_argument("--ckpt", default="checkpoints/v14_step_05000.pt", help="MimirV12Live checkpoint path")
    ap.add_argument("--data-dir", default="data/benchmarks/social_signal_bench",
                    help="Staged SSB root (parquet/{video,audio}, splits/{video,audio})")
    ap.add_argument("--config", choices=["video", "audio", "both"], default="both")
    ap.add_argument("--val-label-source", default="human",
                    help="Filter held-out val to this label_source (default human; 'all' disables)")
    ap.add_argument("--max-train", type=int, default=0, help="Deterministic cap on train clips (0=all)")
    ap.add_argument("--max-val", type=int, default=0, help="Deterministic cap on val clips (0=all)")
    ap.add_argument("--batch-size", type=int, default=8, help="Forward batch size for probe/zeroshot")
    ap.add_argument("--encode-batch-size", type=int, default=8, help="Clips per media decode/encode batch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="docs/results/eval_social_signal_bench.json")
    ap.add_argument("--mode", choices=["probe", "zeroshot", "both"], default="both")
    ap.add_argument("--cache-dir", default="", help="Optional directory caching extracted frozen encoder features")
    ap.add_argument("--cache-raw-features", action="store_true",
                    help="With --cache-dir, also persist full raw v_patches/a_ml13 tensors "
                         "(~60 MB/clip; OFF by default so disk stays lean)")
    ap.add_argument("--chunk-size", type=int, default=0,
                    help="Streaming clip chunk size (0 = auto max(batch_size*4, 32))")
    ap.add_argument("--include-raw-baselines", action="store_true",
                    help="Also fit raw frozen DINOv2/WavLM reference probes")
    ap.add_argument("--probe-c", type=float, default=1.0, help="LogisticRegression C for probes")
    ap.add_argument("--probe-max-iter", type=int, default=500)
    ap.add_argument("--probe-pools", default=PROBE_POOLS_DEFAULT,
                    help="Comma-separated hidden-state pools: vis,aud,bot,all_sensory,all")
    ap.add_argument("--primary-pool", default=PRIMARY_POOL_DEFAULT)
    ap.add_argument("--max-seconds", type=float, default=30.0, help="Cap decoded clip duration (seconds)")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--strict-decode", action="store_true",
                    help="Raise on media decode errors instead of skipping the clip")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Parquet / split loading with strict zero-text column allowlist
# ---------------------------------------------------------------------------
def iter_parquet_batches(path: Path, columns: Sequence[str], batch_size: int = 64):
    """Yield sanitized pylist rows reading ONLY the requested strict columns.

    This is the single parquet read primitive so anti-leakage tests can wrap it
    and verify forbidden text columns are never requested.
    """
    import pyarrow.parquet as pq

    req = list(columns)
    bad = set(req) & LOADER_FORBIDDEN_COLUMNS
    if bad:
        raise AssertionError(f"Refusing to read forbidden parquet columns: {sorted(bad)}")
    extra = set(req) - STRICT_BASE_COLUMNS
    if extra:
        raise AssertionError(f"Refusing to read non-allowlisted parquet columns: {sorted(extra)}")
    pf = pq.ParquetFile(str(path))
    available = set(pf.schema_arrow.names)
    cols = [c for c in req if c in available]
    for batch in pf.iter_batches(batch_size=int(batch_size), columns=cols):
        for row in batch.to_pylist():
            # Keep only allowlisted columns even if a caller supplied a wider dict.
            yield {k: v for k, v in row.items() if k in STRICT_BASE_COLUMNS}


def read_parquet_columns(path: Path, columns: Sequence[str], batch_size: int = 64) -> List[dict]:
    return list(iter_parquet_batches(path, columns, batch_size=batch_size))


def schema_columns(path: Path) -> List[str]:
    import pyarrow.parquet as pq
    return list(pq.ParquetFile(str(path)).schema_arrow.names)


def _strict_columns_for_config(config: str) -> List[str]:
    return ["clip_id", "channel_id", "label_source", "signals", "engagement_status", MEDIA_COL_BY_CONFIG[config]]


def _base_parquet_files(data_dir: Path, config: str) -> List[Path]:
    data_dir = Path(data_dir)
    for d in (data_dir / "parquet" / config, data_dir / config, data_dir / "parquet"):
        if d.is_dir():
            files = sorted(p for p in d.glob("*.parquet") if p.is_file())
            if files:
                return files
    files = sorted(
        p for p in data_dir.rglob("*.parquet")
        if p.is_file() and "splits" not in {
            x.lower() for x in p.relative_to(data_dir).parts
        }
    )
    if files:
        return files
    raise FileNotFoundError(f"No base parquet files found for config={config!r} under {data_dir}")


def _normalize_split_key(key: str) -> Optional[str]:
    k = str(key).strip().lower()
    if k == "train":
        return "train"
    if k in ("val", "valid", "validation", "dev"):
        return "val"
    return None


def _split_token_from_path(rel_parts: Sequence[str]) -> Optional[str]:
    for part in rel_parts:
        stem = Path(str(part)).stem.lower()
        tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
        for tok in tokens:
            if tok == "train":
                return "train"
            if tok in ("val", "valid", "validation"):
                return "val"
    return None


def _coerce_ids(obj: Any) -> Optional[List[str]]:
    if isinstance(obj, dict):
        for k in ("clip_ids", "ids", "clip_id", "id", "data", "items"):
            if k in obj:
                return _coerce_ids(obj[k])
        # fall back to keys when it looks like a mapping id -> metadata
        if obj and all(isinstance(k, str) for k in obj.keys()):
            return [str(k) for k in obj.keys()]
        return None
    if not isinstance(obj, (list, tuple, set, np.ndarray)):
        return None
    out: List[str] = []
    for item in obj:
        if isinstance(item, dict):
            cid = item.get("clip_id", item.get("id", item.get("clip", None)))
            if cid is not None:
                out.append(str(cid))
        else:
            out.append(str(item))
    return out


def _read_id_collection(path: Path) -> Optional[List[str]]:
    suf = path.suffix.lower()
    try:
        if suf == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            return _coerce_ids(obj)
        if suf == ".jsonl":
            ids: List[str] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                c = _coerce_ids([obj])
                if c:
                    ids.extend(c)
            return ids
        if suf == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            if rows and ("clip_id" in rows[0] or "id" in rows[0]):
                key = "clip_id" if "clip_id" in rows[0] else "id"
                return [str(r[key]) for r in rows if r.get(key) is not None]
            with path.open("r", encoding="utf-8") as f:
                return [line.strip() for line in f if line.strip()]
        if suf == ".txt":
            return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if suf == ".npy":
            arr = np.load(path, allow_pickle=True)
            return _coerce_ids(arr.tolist())
        if suf == ".pt":
            obj = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(obj, dict) and "clip_ids" in obj:
                obj = obj["clip_ids"]
            return _coerce_ids(obj)
    except Exception as exc:  # pragma: no cover - defensive parse path
        raise ValueError(f"Failed to parse split id file {path}: {exc}") from exc
    return None


def discover_splits(data_dir: Path, config: str) -> Dict[str, List[dict]]:
    """Find staged channel-disjoint train/val split files under splits/<config>/.

    Supports full-row parquet splits, id-only parquet/json/jsonl/txt/csv/npy/pt,
    and a JSON split bundle with train/val keys.
    """
    data_dir = Path(data_dir)
    result: Dict[str, List[dict]] = {"train": [], "val": []}
    splits_dir = data_dir / "splits" / config
    top_splits = data_dir / "splits"
    roots: List[Tuple[Path, bool]] = []
    if splits_dir.is_dir():
        roots.append((splits_dir, False))
    if top_splits.is_dir():
        roots.append((top_splits, True))
    if not roots:
        return result

    allowed_suffixes = {".parquet", ".json", ".jsonl", ".txt", ".csv", ".npy", ".pt"}
    for root, is_top in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in allowed_suffixes:
                continue
            rel = p.relative_to(root)
            if is_top and splits_dir.is_dir():
                try:
                    p.relative_to(splits_dir)
                    continue  # already covered by the config-specific root
                except ValueError:
                    pass
            rel_low = rel.as_posix().lower()
            if is_top:
                # Only pick files that clearly belong to this config.
                if config.lower() not in rel_low:
                    continue
            # JSON bundle with explicit train/val keys (e.g. splits.json).
            if p.suffix.lower() == ".json":
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    obj = None
                if isinstance(obj, dict) and any(_normalize_split_key(k) for k in obj.keys()):
                    added_bundle = False
                    for k, v in obj.items():
                        tk = _normalize_split_key(k)
                        if tk is None:
                            continue
                        ids = _coerce_ids(v)
                        if ids is not None:
                            result[tk].append({"kind": "ids", "ids": set(ids), "source": f"{p}#{k}"})
                            added_bundle = True
                    if added_bundle:
                        continue
            token = _split_token_from_path(rel.parts)
            if token is None:
                continue
            result[token].append({"kind": "auto", "path": p})
    return result


def _label_source_matches(row: dict, want: Optional[str]) -> bool:
    if want is None:
        return True
    w = str(want).strip().lower()
    if w in ("", "all", "any", "*"):
        return True
    return str(row.get("label_source", "")).strip().lower() == w


def parse_signals(raw: Any, signal_names: Sequence[str]) -> Optional[List[int]]:
    """Parse official signals list<struct<name,probability>>; None means null -> skip."""
    if raw is None:
        return None
    present = set()
    for item in raw:
        if isinstance(item, dict):
            name = item.get("name")
            if name is not None:
                present.add(str(name).strip())
        elif isinstance(item, (tuple, list)) and item:
            present.add(str(item[0]).strip())
        else:
            present.add(str(item).strip())
    return [1 if str(s).strip() in present else 0 for s in signal_names]


def parse_engagement(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    key = str(raw).strip().lower()
    return ENGAGEMENT_TO_IDX.get(key)


def get_media_bytes(media: Any) -> Optional[bytes]:
    if media is None:
        return None
    if isinstance(media, dict):
        b = media.get("bytes")
    elif isinstance(media, (bytes, bytearray, memoryview)):
        b = media
    else:
        b = None
    if b is None:
        return None
    b = bytes(b)
    return b if len(b) > 0 else None


def row_to_record(
    row: dict,
    config: str,
    signal_names: Sequence[str],
    require_label_source: Optional[str] = None,
) -> Optional[dict]:
    """Convert one strict-column row into a model-safe record.

    Raises AssertionError if any forbidden metadata key slipped into the row.
    """
    leaked_keys = [k for k in row.keys() if k in LOADER_FORBIDDEN_COLUMNS]
    if leaked_keys:
        raise AssertionError(f"Forbidden text metadata columns reached record loader: {leaked_keys}")
    if require_label_source is not None and not _label_source_matches(row, require_label_source):
        return None
    media_col = MEDIA_COL_BY_CONFIG[config]
    media_bytes = get_media_bytes(row.get(media_col))
    if media_bytes is None:
        return None
    sig = parse_signals(row.get("signals"), signal_names)
    if sig is None:
        return None  # official scorer skips null-signal rows
    eng = parse_engagement(row.get("engagement_status"))
    if eng is None:
        return None
    clip_id = str(row.get("clip_id", "") or "")
    if not clip_id:
        return None
    return {
        "clip_id": clip_id,
        "channel_id": str(row.get("channel_id", "") or ""),
        "label_source": str(row.get("label_source", "") or ""),
        "signals": sig,
        "engagement": int(eng),
        "media_bytes": media_bytes,
    }


def load_split_records(
    data_dir: Path,
    config: str,
    split: str,
    *,
    val_label_source: Optional[str] = "human",
    stats: Optional[dict] = None,
) -> List[dict]:
    """Load one channel-disjoint split with strict zero-text column selection."""
    data_dir = Path(data_dir)
    split = _normalize_split_key(split) or split
    signal_names = SIGNALS_BY_CONFIG[config]
    splits = discover_splits(data_dir, config)
    entries = splits.get(split, [])
    if not entries:
        raise FileNotFoundError(
            f"No {split} split found for config={config!r} under {data_dir / 'splits' / config} "
            f"(expected train*/val* parquet or id files)"
        )
    require_ls = val_label_source if split == "val" else None
    strict_cols = _strict_columns_for_config(config)
    media_col = MEDIA_COL_BY_CONFIG[config]
    base_files: Optional[List[Path]] = None
    ids_needed: Optional[set] = None
    direct_rows: List[dict] = []
    source_desc: List[str] = []

    for entry in entries:
        kind = entry.get("kind")
        if kind == "ids":
            if ids_needed is None:
                ids_needed = set()
            ids_needed.update(entry["ids"])
            source_desc.append(str(entry.get("source", "ids")))
            continue
        path: Path = entry["path"]
        source_desc.append(str(path))
        suf = path.suffix.lower()
        if suf == ".parquet":
            cols = schema_columns(path)
            if media_col in cols and "signals" in cols:
                # Full-row split parquet: read strict columns only.
                for row in iter_parquet_batches(path, strict_cols):
                    rec = row_to_record(row, config, signal_names, require_ls)
                    if rec is not None:
                        direct_rows.append(rec)
            else:
                # ID-only split parquet.
                id_col = next((c for c in ("clip_id", "id", "video_id", "clip") if c in cols), None)
                if id_col is None:
                    raise ValueError(f"Split parquet {path} has neither media/signals nor an id column")
                # Administrative split id column; never metadata text.
                pf_ids = []
                import pyarrow.parquet as pq
                for batch in pq.ParquetFile(str(path)).iter_batches(columns=[id_col], batch_size=4096):
                    for val in batch.column(0).to_pylist():
                        if val is not None:
                            pf_ids.append(str(val))
                if ids_needed is None:
                    ids_needed = set()
                ids_needed.update(pf_ids)
        else:
            ids = _read_id_collection(path)
            if ids is None:
                raise ValueError(f"Could not parse ids from split file {path}")
            if ids_needed is None:
                ids_needed = set()
            ids_needed.update(ids)

    if direct_rows:
        # Deduplicate by clip_id deterministically.
        seen = set()
        rows_out = []
        for r in direct_rows:
            if r["clip_id"] in seen:
                continue
            seen.add(r["clip_id"])
            rows_out.append(r)
        direct_rows = rows_out

    if ids_needed is not None:
        if base_files is None:
            base_files = _base_parquet_files(data_dir, config)
        id_recs: List[dict] = []
        for bf in base_files:
            for row in iter_parquet_batches(bf, strict_cols):
                cid = str(row.get("clip_id", "") or "")
                if cid not in ids_needed:
                    continue
                rec = row_to_record(row, config, signal_names, require_ls)
                if rec is not None:
                    id_recs.append(rec)
        # dedupe by clip_id
        seen = {r["clip_id"] for r in direct_rows}
        for r in id_recs:
            if r["clip_id"] not in seen:
                seen.add(r["clip_id"])
                direct_rows.append(r)

    records = sorted(direct_rows, key=lambda r: r["clip_id"])
    if stats is not None:
        stats.setdefault(split, {})
        stats[split].update({
            "n_loaded": len(records),
            "n_loaded_train_unfiltered": len(records),
            "sources": source_desc,
            "val_label_source": require_ls if split == "val" else None,
        })
    return records


def limit_records(records: List[dict], max_n: int, seed: int) -> List[dict]:
    """Deterministic subset selection (sorted by clip_id first, seed-shuffled indices)."""
    if not max_n or max_n <= 0 or max_n >= len(records):
        return list(records)
    rng = np.random.RandomState(int(seed))
    idx = np.sort(rng.choice(len(records), size=int(max_n), replace=False))
    return [records[int(i)] for i in idx]


# ---------------------------------------------------------------------------
# Pair-swap pairing (deterministic, different-channel where possible)
# ---------------------------------------------------------------------------
def build_pair_swap_indices(channels: Sequence[str], seed: int = 0) -> List[int]:
    """Return deterministic partner index j != i with channel[j] != channel[i]
    whenever a different-channel assignment is feasible (>=2 channels and no
    single channel holds > n/2 clips).  Falls back to best-effort otherwise.

    Construction: order channels in shuffled contiguous blocks and pair every
    position with the position shifted by the largest block size.  Because the
    shift is >= every block size, no source can land in its own channel block
    whenever max_block <= n/2; the mapping is a permutation (each target used
    exactly once).  A single-channel fallback rotates by 1 to avoid self-pairs.
    """
    n = len(channels)
    if n == 0:
        return []
    if n == 1:
        return [0]
    ch = [str(c) for c in channels]
    rng = np.random.RandomState(int(seed))
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(ch):
        groups[c].append(i)
    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)
    ordered: List[int] = []
    max_block = 0
    for c in group_keys:
        idxs = list(groups[c])
        rng.shuffle(idxs)
        ordered.extend(idxs)
        max_block = max(max_block, len(idxs))
    if len(group_keys) >= 2:
        shift = int(max_block)
        if shift >= n:
            shift = n - 1
    else:
        shift = 1
    partners = [-1] * n
    for pos, i in enumerate(ordered):
        j = ordered[(pos + shift) % n]
        partners[i] = int(j)
    return partners


# ---------------------------------------------------------------------------
# Media decode (embedded MP4 video+audio / embedded 16k WAV)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Frozen encoder feature store (optional disk cache)
# ---------------------------------------------------------------------------
def _raw_pooled_baselines(entry: dict, config: str) -> Dict[str, Any]:
    """Compute compact [768] raw encoder pooled baselines from one clip entry."""
    out: Dict[str, Any] = {
        "dino_mean": None,
        "wavlm_last": None,
        "wavlm_mean": None,
    }
    if config == "video":
        vp = entry.get("v_patches")
        if vp is not None and torch.is_tensor(vp) and vp.numel() > 0:
            out["dino_mean"] = vp.float().mean(dim=tuple(range(vp.ndim - 1))).numpy().astype(np.float32)
    a_ml = entry.get("a_ml13")
    if a_ml is not None and torch.is_tensor(a_ml) and a_ml.numel() > 0:
        a = a_ml.float()
        out["wavlm_last"] = a[..., -1, :].mean(dim=0).numpy().astype(np.float32)
        out["wavlm_mean"] = a.mean(dim=tuple(range(a.ndim - 1))).numpy().astype(np.float32)
    else:
        af = entry.get("a_feats")
        if af is not None and torch.is_tensor(af) and af.numel() > 0:
            mean = af.float().mean(dim=tuple(range(af.ndim - 1))).numpy().astype(np.float32)
            out["wavlm_mean"] = mean
            out["wavlm_last"] = mean
    return out


def _pack_fp16(vec: Optional[np.ndarray]) -> Optional[bytes]:
    if vec is None:
        return None
    return np.asarray(vec, dtype=np.float16).reshape(-1).tobytes()


def _unpack_fp16(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32)


class FeatureStore:
    """Per-clip frozen encoder feature store.

    Full raw features (v_patches/a_ml13, ~40-60 MB/clip) are NEVER persisted or
    retained across streaming chunks unless ``cache_raw_features=True`` is
    explicitly requested.  By default an optional ``cache_dir`` only keeps a
    compact SQLite cache of pooled [768] raw encoder baselines (~4-5 KB/clip).
    """

    def __init__(
        self,
        cache_dir: Optional[str],
        config: str,
        tag: str,
        *,
        cache_raw_features: bool = False,
        cache_pooled: bool = True,
    ):
        self.config = str(config)
        self.tag = str(tag)
        self.memory: Dict[str, dict] = {}
        self.cache_raw_features = bool(cache_raw_features)
        self.cache_dir: Optional[Path] = None
        self.pooled_db_path: Optional[Path] = None
        self._conn: Optional[sqlite3.Connection] = None
        if cache_dir:
            safe_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", self.tag)[:80]
            if self.cache_raw_features:
                self.cache_dir = Path(cache_dir) / "encoder_features" / f"{self.config}_{safe_tag}"
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            if cache_pooled:
                pooled_dir = Path(cache_dir) / "encoder_pooled"
                pooled_dir.mkdir(parents=True, exist_ok=True)
                self.pooled_db_path = pooled_dir / f"{self.config}_{safe_tag}.sqlite"
                self._conn = sqlite3.connect(str(self.pooled_db_path), timeout=30.0)
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS pooled ("
                    "clip_id TEXT PRIMARY KEY, tag TEXT, config TEXT, S INTEGER, "
                    "dino_mean BLOB, wavlm_last BLOB, wavlm_mean BLOB)"
                )
                self._conn.commit()
        self.hits = 0
        self.misses = 0

    def __del__(self):
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def clear_memory(self) -> None:
        """Drop all raw feature tensors currently held in RAM."""
        self.memory.clear()

    def _path(self, clip_id: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        h = hashlib.sha1(str(clip_id).encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{h}.pt"

    def has_raw_disk(self, clip_id: str) -> bool:
        p = self._path(clip_id)
        return bool(p is not None and p.is_file())

    def has(self, clip_id: str) -> bool:
        cid = str(clip_id)
        if cid in self.memory:
            return True
        p = self._path(cid)
        if p is not None and p.is_file():
            try:
                obj = torch.load(str(p), map_location="cpu", weights_only=False)
                if isinstance(obj, dict) and obj.get("tag") == self.tag and obj.get("config") == self.config and obj.get("clip_id") == cid:
                    self.memory[cid] = {
                        "S": int(obj["S"]),
                        "v_patches": obj.get("v_patches"),
                        "a_ml13": obj.get("a_ml13"),
                        "a_feats": obj.get("a_feats"),
                    }
                    self.hits += 1
                    return True
            except Exception:
                return False
        return False

    def _write_pooled(self, cid: str, entry: dict) -> None:
        if self._conn is None:
            return
        pooled = _raw_pooled_baselines(entry, self.config)
        self._conn.execute(
            "INSERT OR REPLACE INTO pooled "
            "(clip_id, tag, config, S, dino_mean, wavlm_last, wavlm_mean) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                cid, self.tag, self.config, int(entry.get("S", 0)),
                _pack_fp16(pooled["dino_mean"]),
                _pack_fp16(pooled["wavlm_last"]),
                _pack_fp16(pooled["wavlm_mean"]),
            ),
        )
        self._conn.commit()

    def get_pooled(self, clip_id: str) -> Optional[dict]:
        """Read compact pooled raw encoder baselines (never full patch tensors)."""
        if self._conn is None:
            return None
        cid = str(clip_id)
        row = self._conn.execute(
            "SELECT tag, config, S, dino_mean, wavlm_last, wavlm_mean "
            "FROM pooled WHERE clip_id = ?", (cid,)
        ).fetchone()
        if row is None or row[0] != self.tag or row[1] != self.config:
            return None
        return {
            "S": int(row[2]),
            "dino_mean": _unpack_fp16(row[3]),
            "wavlm_last": _unpack_fp16(row[4]),
            "wavlm_mean": _unpack_fp16(row[5]),
        }

    def put(
        self,
        clip_id: str,
        entry: dict,
        *,
        persist: bool = True,
        count_miss: bool = True,
    ) -> None:
        cid = str(clip_id)
        self.memory[cid] = entry
        if count_miss:
            self.misses += 1
        if not persist:
            return
        if self.cache_dir is not None:
            p = self._path(cid)
            if p is not None:
                payload = {
                    "tag": self.tag,
                    "config": self.config,
                    "clip_id": cid,
                    "S": int(entry["S"]),
                    "v_patches": entry.get("v_patches"),
                    "a_ml13": entry.get("a_ml13"),
                    "a_feats": entry.get("a_feats"),
                }
                tmp = p.with_suffix(".tmp")
                torch.save(payload, str(tmp))
                os.replace(str(tmp), str(p))
        self._write_pooled(cid, entry)

    def get(self, clip_id: str) -> dict:
        cid = str(clip_id)
        if cid not in self.memory:
            if not self.has(cid):
                raise KeyError(cid)
        return self.memory[cid]


def _model_feature_tag(model_config: dict, model: MimirV12Live) -> str:
    return (
        f"L{int(model.audio_num_layers)}_NA{int(model.N_A)}_NV{int(model.N_V)}_"
        f"res{model_config.get('vision_resampler', 'v1')}_"
        f"pool{model_config.get('vision_pool_mode', 'fovea')}"
    )


def _encode_uncached_batch(
    batch_records: List[dict],
    config: str,
    model: MimirV12Live,
    device: torch.device,
    args,
    *,
    audio_only: bool = False,
) -> Dict[str, dict]:
    """Decode + encode a batch of clips with batched frozen DINOv2/WavLM calls.

    ``audio_only`` skips the vision tower (used for pair-swapped partner clips
    whose video is never needed) and returns a partial entry suitable only for
    the in-memory chunk store.
    """
    def _decode_one(rec: dict) -> Tuple[str, Optional[torch.Tensor], Optional[np.ndarray]]:
        cid = rec["clip_id"]
        if config == "video":
            frames, wav = decode_video_embedded_mp4(
                rec["media_bytes"], max_seconds=float(args.max_seconds), fps=2.0, size=224
            )
            return (cid, frames, wav)
        wav = decode_audio_embedded_wav(
            rec["media_bytes"], max_seconds=float(args.max_seconds), fps=2.0
        )
        return (cid, None, wav)

    decoded: List[Tuple[str, Optional[torch.Tensor], Optional[np.ndarray]]] = []
    if batch_records:
        n_workers = min(4, len(batch_records))
        if n_workers <= 1:
            decoded = [_decode_one(rec) for rec in batch_records]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                decoded = list(pool.map(_decode_one, batch_records))
    out: Dict[str, dict] = {}
    L = int(model.audio_num_layers)

    # Batch vision frames across clips in chunks to keep VRAM bounded.
    if config == "video" and not audio_only:
        frame_chunks: List[torch.Tensor] = []
        slices: List[Tuple[str, int, int]] = []
        offset = 0
        for cid, frames, _wav in decoded:
            assert frames is not None
            n = int(frames.shape[0])
            slices.append((cid, offset, offset + n))
            offset += n
        # flatten and chunk encode; drop per-clip frame refs immediately
        all_frames = torch.cat([f for _cid, f, _w in decoded if f is not None], dim=0)
        decoded = [(cid, None, wav) for cid, _fr, wav in decoded]
        chunk_size = 64
        patch_chunks = []
        for start in range(0, all_frames.shape[0], chunk_size):
            fr = all_frames[start:start + chunk_size].to(device)
            with torch.no_grad():
                patches, _ = model.extract_live_vision(fr)
            patch_chunks.append(patches.detach().to(torch.float16).cpu())
            del fr
        del all_frames
        all_patches = torch.cat(patch_chunks, dim=0) if patch_chunks else torch.zeros((0, 256, 768), dtype=torch.float16)
        del patch_chunks
        for cid, a, b in slices:
            out.setdefault(cid, {})["v_patches"] = all_patches[a:b].contiguous()
            out[cid]["S"] = int(b - a)
        del all_patches
    elif config == "video" and audio_only:
        # Release decoded video frames; only the waveform is needed for partner audio.
        decoded = [(cid, None, wav) for cid, _fr, wav in decoded]

    # Batch audio grouped by exact tick count S so WavLM context matches per-clip.
    by_S: Dict[int, List[str]] = defaultdict(list)
    wav_by_cid: Dict[str, np.ndarray] = {}
    for cid, _frames, wav in decoded:
        assert wav is not None
        S = int(len(wav) // 8000)
        S = max(1, S)
        by_S[S].append(cid)
        wav_by_cid[cid] = wav
    for S, cids in sorted(by_S.items()):
        wav_batch = torch.from_numpy(
            np.stack([wav_by_cid[c][:S * 8000] for c in cids], axis=0)
        ).float().to(device)
        with torch.no_grad():
            if L > 1:
                a_ml13 = model.extract_live_audio_ml13(wav_batch, S).detach().to(torch.float16).cpu()
                for k, cid in enumerate(cids):
                    out.setdefault(cid, {})["a_ml13"] = a_ml13[k].contiguous()
                    out[cid]["a_feats"] = None
                    out[cid]["S"] = int(out.get(cid, {}).get("S", S))
            else:
                h48, _ = model.extract_live_audio(wav_batch, S)
                a_feats = h48.detach().to(torch.float16).cpu()
                for k, cid in enumerate(cids):
                    out.setdefault(cid, {})["a_feats"] = a_feats[k].contiguous()
                    out[cid]["a_ml13"] = None
                    out[cid]["S"] = int(out.get(cid, {}).get("S", S))
    for cid in list(out.keys()):
        e = out[cid]
        if config == "audio":
            e["v_patches"] = None
        if L > 1:
            e.setdefault("a_feats", None)
        else:
            e.setdefault("a_ml13", None)
        e.setdefault("v_patches", None)
    return out


def encode_records_to_store(
    records: List[dict],
    config: str,
    model: MimirV12Live,
    store: FeatureStore,
    device: torch.device,
    args,
) -> Tuple[List[dict], Dict[str, Any]]:
    """Encode all uncached records and return only records with usable features."""
    if model.dino is None or model.wavlm is None:
        raise RuntimeError(
            "Model frozen encoders are not loaded (load_frozen_encoders=False); "
            "this evaluator needs live DINOv2/WavLM encoders to encode raw media."
        )
    uncached = [r for r in records if not store.has(r["clip_id"])]
    skipped = 0
    bs = max(1, int(getattr(args, "encode_batch_size", 8)))
    for start in range(0, len(uncached), bs):
        sub = uncached[start:start + bs]
        try:
            encoded = _encode_uncached_batch(sub, config, model, device, args)
        except Exception as exc:
            if bool(getattr(args, "strict_decode", False)):
                raise
            _log(f"batch encode failed ({exc}); retrying clips individually")
            encoded = {}
            for rec in sub:
                try:
                    one = _encode_uncached_batch([rec], config, model, device, args)
                    encoded.update(one)
                except Exception as exc2:
                    if bool(getattr(args, "strict_decode", False)):
                        raise
                    skipped += 1
                    _log(f"skip clip {rec['clip_id']}: {exc2}")
        for cid, entry in encoded.items():
            if entry.get("S", 0) > 0:
                store.put(cid, entry)
        if (start // bs + 1) % 10 == 0 or start + bs >= len(uncached):
            _log(f"encoded {min(start + bs, len(uncached))}/{len(uncached)} uncached clips "
                 f"(cache_hits={store.hits}, new={store.misses}, skipped={skipped})")
    kept = [r for r in records if store.has(r["clip_id"])]
    stats = {
        "n_requested": len(records),
        "n_kept": len(kept),
        "n_skipped_encode": len(records) - len(kept),
        "cache_hits": store.hits,
        "cache_misses": store.misses,
    }
    return kept, stats


# ---------------------------------------------------------------------------
# Condition inputs + forward utilities
# ---------------------------------------------------------------------------
def condition_spec(config: str, condition: str) -> Dict[str, bool]:
    if config == "video":
        table = {
            "full": {"drop_v": False, "drop_a": False, "swap": False},
            "blind": {"drop_v": True, "drop_a": False, "swap": False},
            "deaf": {"drop_v": False, "drop_a": True, "swap": False},
            "text_only": {"drop_v": True, "drop_a": True, "swap": False},
            "pair_swapped": {"drop_v": False, "drop_a": False, "swap": True},
        }
    elif config == "audio":
        table = {
            "full": {"drop_v": True, "drop_a": False, "swap": False},
            "text_only": {"drop_v": True, "drop_a": True, "swap": False},
        }
    else:
        raise ValueError(f"Unknown config {config!r}")
    if condition not in table:
        raise ValueError(f"Unknown condition {condition!r} for config {config!r}")
    return dict(table[condition])


def _fit_audio_frames(a: torch.Tensor, target_len: int) -> torch.Tensor:
    if a is None:
        return None
    n = int(a.shape[0])
    if n >= target_len:
        return a[:target_len].contiguous()
    if n == 0:
        return torch.zeros((target_len,) + tuple(a.shape[1:]), dtype=a.dtype)
    pad = a[-1:].repeat(target_len - n, *([1] * (a.ndim - 1)))
    return torch.cat([a, pad], dim=0).contiguous()


def select_condition_input(
    config: str,
    condition: str,
    store: FeatureStore,
    records: List[dict],
    idx: int,
    partner_indices: Optional[Sequence[int]],
    model: MimirV12Live,
) -> dict:
    """Return model-ready (v, a) features for clip idx under a condition."""
    spec = condition_spec(config, condition)
    rec = records[idx]
    own = store.get(rec["clip_id"])
    S = int(own["S"])
    L = int(model.audio_num_layers)
    v = own.get("v_patches") if config == "video" else None
    if config == "video" and condition == "pair_swapped":
        assert partner_indices is not None
        partner_rec = records[int(partner_indices[idx])]
        pfeat = store.get(partner_rec["clip_id"])
        a_src = pfeat.get("a_ml13") if L > 1 else pfeat.get("a_feats")
        target_len = S * int(model.N_A) if L > 1 else S * 24
        a = _fit_audio_frames(a_src, target_len)
        # Verify partner is different-channel when possible (admin invariant).
        if partner_rec["channel_id"] == rec["channel_id"]:
            # only warn; build_pair_swap_indices already maximizes cross-channel
            pass
    else:
        a = own.get("a_ml13") if L > 1 else own.get("a_feats")
    if spec["drop_v"]:
        v = None
    if spec["drop_a"]:
        a = None
    return {
        "S": S,
        "v": v,
        "a_ml13": a if (L > 1 and a is not None) else None,
        "a_feats": a if (L == 1 and a is not None) else None,
        "drop_v": bool(spec["drop_v"]),
        "drop_a": bool(spec["drop_a"]),
    }


def _run_forward_batch(
    model: MimirV12Live,
    items: List[dict],
    contiguous: bool,
    eot_id: int,
    max_seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Collate condition-ready items and run MimirV12Live.forward_batch."""
    if not items:
        raise ValueError("empty forward batch")
    B = len(items)
    max_s = max(int(it["S"]) for it in items)
    L = int(model.audio_num_layers)
    v_list = []
    for it in items:
        v = it.get("v")
        v_list.append(v.to(device) if (v is not None and torch.is_tensor(v)) else None)
    if L > 1:
        max_frames = max_s * int(model.N_A)
        a_batch = torch.zeros((B, max_frames, L, 768), dtype=torch.float16, device=device)
        for i, it in enumerate(items):
            a = it.get("a_ml13")
            if a is not None and torch.is_tensor(a):
                n = min(int(a.shape[0]), max_frames)
                a_batch[i, :n] = a[:n].to(device=device, dtype=torch.float16)
        audio_kw = {"a_ml13": a_batch}
    else:
        max_frames = max_s * 24
        a_batch = torch.zeros((B, max_frames, 768), dtype=torch.float16, device=device)
        for i, it in enumerate(items):
            a = it.get("a_feats")
            if a is not None and torch.is_tensor(a):
                n = min(int(a.shape[0]), max_frames)
                a_batch[i, :n] = a[:n].to(device=device, dtype=torch.float16)
        audio_kw = {"a_feats": a_batch}
    dv = torch.tensor([bool(it.get("drop_v", False)) for it in items], dtype=torch.bool, device=device)
    da = torch.tensor([bool(it.get("drop_a", False)) for it in items], dtype=torch.bool, device=device)
    tli = [it.get("tick_text_label_ids") for it in items]
    tli_arg = None if all(x is None for x in tli) else tli
    kwargs: Dict[str, Any] = {}
    if contiguous:
        kwargs["contiguous_text_after_sensory"] = True
        kwargs["contiguous_text_label_ids"] = [it.get("contiguous_labels") for it in items]
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with amp:
        out = model.forward_batch(
            None, None,
            [int(it["ticks_per_clip"]) for it in items],
            [it["tick_text_ids"] for it in items],
            eot_id,
            drop_v_mask=dv,
            drop_a_mask=da,
            max_seq_len=int(max_seq_len),
            v_patches_list=v_list,
            sensory_ticks=[int(it["S"]) for it in items],
            tick_text_label_ids=tli_arg,
            **audio_kw,
            **kwargs,
        )
    return out["h"]


# ---------------------------------------------------------------------------
# Probe feature extraction + fitting
# ---------------------------------------------------------------------------
def _parse_pools(pools_arg: str) -> List[str]:
    if isinstance(pools_arg, str):
        pools = [p.strip() for p in pools_arg.split(",") if p.strip()]
    else:
        pools = [str(p) for p in pools_arg]
    valid = {"vis", "aud", "bot", "all_sensory", "all"}
    bad = [p for p in pools if p not in valid]
    if bad:
        raise ValueError(f"Unknown probe pools {bad}; valid={sorted(valid)}")
    return pools or ["all_sensory"]


def _empty_text_item(model: MimirV12Live, contiguous: bool, S: int, cond_input: dict) -> dict:
    """Build label-free sensory-only forward item (no text tokens at all)."""
    if contiguous:
        tick_text_ids = [[] for _ in range(int(S))] + [[]]
        ticks_per_clip = int(S) + 1
        tick_text_label_ids = None
        cont_labels = None
    else:
        tick_text_ids = [[] for _ in range(int(S))]
        ticks_per_clip = int(S)
        tick_text_label_ids = None
        cont_labels = None
    item = dict(cond_input)
    item.update({
        "tick_text_ids": tick_text_ids,
        "tick_text_label_ids": tick_text_label_ids,
        "ticks_per_clip": ticks_per_clip,
        "contiguous_labels": cont_labels,
    })
    return item


def _extract_pooled_for_indices(
    model: MimirV12Live,
    records: List[dict],
    indices: Sequence[int],
    config: str,
    condition: str,
    partner_indices: Optional[Sequence[int]],
    store: FeatureStore,
    device: torch.device,
    *,
    contiguous: bool,
    eot_id: int,
    max_seq_len: int,
    batch_size: int,
    pools: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Extract pooled hidden states for a subset of records (streaming chunk)."""
    idx_list = [int(i) for i in indices]
    n = len(idx_list)
    D = int(model.d_model)
    out = {p: np.zeros((n, D), dtype=np.float32) for p in pools}
    if n == 0:
        return out
    cond_inputs = [
        select_condition_input(config, condition, store, records, i, partner_indices, model)
        for i in idx_list
    ]
    bs = max(1, int(batch_size))
    model.eval()
    NS = int(model.N_SENSORY)
    N_V = int(model.N_V)
    N_A = int(model.N_A)
    with torch.inference_mode():
        for start in range(0, n, bs):
            local_idx = list(range(start, min(start + bs, n)))
            items = [
                _empty_text_item(model, contiguous, cond_inputs[j]["S"], cond_inputs[j])
                for j in local_idx
            ]
            h = _run_forward_batch(model, items, contiguous, eot_id, max_seq_len, device)
            for local, j in enumerate(local_idx):
                S = int(cond_inputs[j]["S"])
                h_i = h[local, : S * (NS + 1)].float().view(S, NS + 1, D)
                for pool in pools:
                    if pool == "vis":
                        vec = h_i[:, :N_V, :].mean(dim=(0, 1))
                    elif pool == "aud":
                        vec = h_i[:, N_V:N_V + N_A, :].mean(dim=(0, 1))
                    elif pool == "bot":
                        vec = h_i[:, NS, :].mean(dim=0)
                    elif pool == "all_sensory":
                        vec = h_i[:, :NS, :].mean(dim=(0, 1))
                    elif pool == "all":
                        vec = h_i.mean(dim=(0, 1))
                    else:  # pragma: no cover
                        raise ValueError(pool)
                    out[pool][j] = vec.detach().cpu().numpy()
            del h, items
    return out


def extract_pooled_features(
    model: MimirV12Live,
    records: List[dict],
    config: str,
    condition: str,
    partner_indices: Optional[Sequence[int]],
    store: FeatureStore,
    device: torch.device,
    *,
    contiguous: bool,
    eot_id: int,
    max_seq_len: int,
    batch_size: int,
    pools: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Extract mean-pooled last-layer sensory hidden states for all records/condition."""
    return _extract_pooled_for_indices(
        model, records, range(len(records)), config, condition, partner_indices,
        store, device, contiguous=contiguous, eot_id=eot_id,
        max_seq_len=max_seq_len, batch_size=batch_size, pools=pools,
    )


def _make_logreg(C: float, max_iter: int) -> LogisticRegression:
    # sklearn 1.10 renamed C -> alpha (alpha=1/C); stay compatible with older versions.
    try:
        return LogisticRegression(alpha=1.0 / float(C), max_iter=int(max_iter))
    except TypeError:
        return LogisticRegression(C=float(C), max_iter=int(max_iter))


def _fit_binary_probe(
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    y_train: np.ndarray,
    C: float,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_train).astype(int)
    n_val = X_val_scaled.shape[0]
    if y.size == 0:
        return np.zeros(n_val, dtype=int), np.zeros(n_val, dtype=np.float64)
    if float(y.sum()) == 0.0:
        return np.zeros(n_val, dtype=int), np.zeros(n_val, dtype=np.float64)
    if float(y.sum()) == float(y.size):
        return np.ones(n_val, dtype=int), np.ones(n_val, dtype=np.float64)
    clf = _make_logreg(C, max_iter)
    clf.fit(X_train_scaled, y)
    try:
        prob = clf.predict_proba(X_val_scaled)[:, 1]
    except Exception:
        prob = clf.decision_function(X_val_scaled)
    pred = (prob >= 0.5).astype(int)
    return pred, np.asarray(prob, dtype=np.float64)


def _fit_multiclass_probe(
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    C: float,
    max_iter: int,
) -> np.ndarray:
    y = np.asarray(y_train).astype(int)
    n_val = X_val_scaled.shape[0]
    uniq = np.unique(y)
    if len(uniq) == 0:
        return np.zeros(n_val, dtype=int)
    if len(uniq) == 1:
        return np.full(n_val, int(uniq[0]), dtype=int)
    clf = _make_logreg(C, max_iter)
    clf.fit(X_train_scaled, y)
    return clf.predict(X_val_scaled).astype(int)


# ---------------------------------------------------------------------------
# Metrics (matching official SSB score.py)
# ---------------------------------------------------------------------------
def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_pred = np.asarray(y_pred).astype(int).reshape(-1)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float(2.0 * tp / denom) if denom > 0 else 0.0


def compute_signal_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: Optional[np.ndarray],
    signal_names: Sequence[str],
) -> dict:
    """Macro-F1 (mean per-signal binary F1), micro-F1, mean AUROC, per-signal dict."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    if yt.ndim == 1:
        yt = yt[:, None]
    if yp.ndim == 1:
        yp = yp[:, None]
    n, L = yt.shape
    per_signal: Dict[str, dict] = {}
    f1s: List[float] = []
    aurocs: List[float] = []
    sc = None
    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        if sc.ndim == 1:
            sc = sc[:, None]
    for j, name in enumerate(signal_names):
        f1 = _binary_f1(yt[:, j], yp[:, j])
        f1s.append(f1)
        if sc is not None and n > 0 and len(np.unique(yt[:, j])) == 2:
            try:
                auc = float(roc_auc_score(yt[:, j], sc[:, j]))
            except Exception:
                auc = 0.5
        else:
            auc = 0.5
        aurocs.append(auc)
        per_signal[str(name)] = {
            "f1": round(float(f1), 6),
            "auroc": round(float(auc), 6),
            "support_pos": int(yt[:, j].sum()) if n > 0 else 0,
            "support": int(n),
        }
    micro = _binary_f1(yt.reshape(-1), yp.reshape(-1))
    macro = float(np.mean(f1s)) if f1s else 0.0
    mean_auc = float(np.mean(aurocs)) if aurocs else 0.0
    n_empty = int(np.sum(yt.sum(axis=1) == 0)) if n > 0 else 0
    if n_empty > 0:
        empty_mask = yt.sum(axis=1) == 0
        empty_acc = float(np.mean(yp[empty_mask].sum(axis=1) == 0))
    else:
        empty_acc = 0.0
    return {
        "n": int(n),
        "signal_macro_f1": round(macro, 6),
        "signal_micro_f1": round(micro, 6),
        "signal_mean_auroc": round(mean_auc, 6),
        "per_signal": per_signal,
        "empty_clip_accuracy": round(empty_acc, 6),
        "n_empty_clips": n_empty,
    }


def compute_engagement_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true).astype(int).reshape(-1)
    yp = np.asarray(y_pred).astype(int).reshape(-1)
    n = int(yt.size)
    if n == 0:
        return {"n": 0, "engagement_macro_f1": 0.0, "engagement_accuracy": 0.0}
    acc = float(accuracy_score(yt, yp))
    macro = float(f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0))
    per_class = {}
    for ci, name in enumerate(ENGAGEMENT_CLASSES):
        tp = int(np.sum((yt == ci) & (yp == ci)))
        fp = int(np.sum((yt != ci) & (yp == ci)))
        fn = int(np.sum((yt == ci) & (yp != ci)))
        den = 2 * tp + fp + fn
        per_class[name] = {
            "f1": round(2.0 * tp / den, 6) if den > 0 else 0.0,
            "support": int(np.sum(yt == ci)),
        }
    return {
        "n": n,
        "engagement_macro_f1": round(macro, 6),
        "engagement_accuracy": round(acc, 6),
        "engagement_per_class": per_class,
    }


def compute_full_metrics(
    y_true_signals: np.ndarray,
    y_pred_signals: np.ndarray,
    scores_signals: Optional[np.ndarray],
    y_true_engagement: np.ndarray,
    y_pred_engagement: np.ndarray,
    signal_names: Sequence[str],
) -> dict:
    sig = compute_signal_metrics(y_true_signals, y_pred_signals, scores_signals, signal_names)
    eng = compute_engagement_metrics(y_true_engagement, y_pred_engagement)
    out = dict(sig)
    out.update(eng)
    return out


def compute_deltas(cond_metrics: Dict[str, dict], baseline: str = "full") -> Dict[str, dict]:
    keys = [
        "signal_macro_f1", "signal_micro_f1", "signal_mean_auroc",
        "engagement_macro_f1", "engagement_accuracy", "empty_clip_accuracy",
    ]
    if baseline not in cond_metrics:
        return {}
    base = cond_metrics[baseline]
    out: Dict[str, dict] = {}
    for cond, metrics in cond_metrics.items():
        if cond == baseline:
            continue
        d = {
            "full_minus_" + cond: {
                k: round(float(base.get(k, 0.0)) - float(metrics.get(k, 0.0)), 6)
                for k in keys
            }
        }
        out.update(d)
    return out


def evaluate_probe_condition(
    X_train: Dict[str, np.ndarray],
    X_val: Dict[str, np.ndarray],
    y_train_signals: np.ndarray,
    y_val_signals: np.ndarray,
    y_train_eng: np.ndarray,
    y_val_eng: np.ndarray,
    signal_names: Sequence[str],
    pools: Sequence[str],
    C: float,
    max_iter: int,
    primary_pool: str,
) -> dict:
    pools_out: Dict[str, dict] = {}
    for pool in pools:
        if pool not in X_train or pool not in X_val:
            continue
        Xtr_raw = np.asarray(X_train[pool], dtype=np.float64)
        Xva_raw = np.asarray(X_val[pool], dtype=np.float64)
        if Xtr_raw.size == 0 or Xva_raw.size == 0:
            continue
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr_raw)
        Xva = scaler.transform(Xva_raw)
        n_val = Xva.shape[0]
        L = len(signal_names)
        pred_sig = np.zeros((n_val, L), dtype=int)
        prob_sig = np.zeros((n_val, L), dtype=np.float64)
        for j in range(L):
            p, prob = _fit_binary_probe(Xtr, Xva, y_train_signals[:, j], C=C, max_iter=max_iter)
            pred_sig[:, j] = p
            prob_sig[:, j] = prob
        pred_eng = _fit_multiclass_probe(
            Xtr, Xva, y_train_eng, len(ENGAGEMENT_CLASSES), C=C, max_iter=max_iter
        )
        metrics = compute_full_metrics(
            y_val_signals, pred_sig, prob_sig, y_val_eng, pred_eng, signal_names
        )
        pools_out[pool] = metrics
    primary = primary_pool if primary_pool in pools_out else (pools_out and next(iter(pools_out)) or None)
    return {
        "pools": pools_out,
        "primary_pool": primary,
        "primary": pools_out.get(primary) if primary else None,
    }


def evaluate_raw_baselines_from_arrays(
    feats: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y_train_signals: np.ndarray,
    y_val_signals: np.ndarray,
    y_train_eng: np.ndarray,
    y_val_eng: np.ndarray,
    signal_names: Sequence[str],
    C: float,
    max_iter: int,
) -> Dict[str, dict]:
    """Fit raw frozen encoder reference probes from pre-pooled arrays."""
    out: Dict[str, dict] = {}
    for name, (tr_arr, va_arr) in feats.items():
        if tr_arr is None or va_arr is None:
            continue
        if int(np.asarray(tr_arr).shape[0]) == 0 or int(np.asarray(va_arr).shape[0]) == 0:
            continue
        Xtr_raw = np.asarray(tr_arr, dtype=np.float64)
        Xva_raw = np.asarray(va_arr, dtype=np.float64)
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr_raw)
        Xva = scaler.transform(Xva_raw)
        n_val = Xva.shape[0]
        L = len(signal_names)
        pred_sig = np.zeros((n_val, L), dtype=int)
        prob_sig = np.zeros((n_val, L), dtype=np.float64)
        for j in range(L):
            p, prob = _fit_binary_probe(Xtr, Xva, y_train_signals[:, j], C=C, max_iter=max_iter)
            pred_sig[:, j] = p
            prob_sig[:, j] = prob
        pred_eng = _fit_multiclass_probe(
            Xtr, Xva, y_train_eng, len(ENGAGEMENT_CLASSES), C=C, max_iter=max_iter
        )
        out[name] = compute_full_metrics(
            y_val_signals, pred_sig, prob_sig, y_val_eng, pred_eng, signal_names
        )
    return out


def evaluate_raw_baselines(
    store: FeatureStore,
    train_records: List[dict],
    val_records: List[dict],
    config: str,
    y_train_signals: np.ndarray,
    y_val_signals: np.ndarray,
    y_train_eng: np.ndarray,
    y_val_eng: np.ndarray,
    signal_names: Sequence[str],
    C: float,
    max_iter: int,
) -> Dict[str, dict]:
    """Raw frozen DINOv2 / WavLM mean-pooled reference probes (no LLM fusion)."""
    feats_list: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
    if config == "video":
        feats_list["raw_dino_only"] = ([], [])
    feats_list["raw_wavlm_last"] = ([], [])
    feats_list["raw_wavlm_mean"] = ([], [])
    for split, records in (("train", train_records), ("val", val_records)):
        for rec in records:
            e = store.get(rec["clip_id"])
            idx = 0 if split == "train" else 1
            pooled = _raw_pooled_baselines(e, config)
            if config == "video":
                d = pooled["dino_mean"]
                feats_list["raw_dino_only"][idx].append(
                    d if d is not None else np.zeros(768, dtype=np.float32)
                )
            feats_list["raw_wavlm_last"][idx].append(
                pooled["wavlm_last"] if pooled["wavlm_last"] is not None
                else np.zeros(768, dtype=np.float32)
            )
            feats_list["raw_wavlm_mean"][idx].append(
                pooled["wavlm_mean"] if pooled["wavlm_mean"] is not None
                else np.zeros(768, dtype=np.float32)
            )
    feats = {
        name: (
            np.stack(tr_list, axis=0).astype(np.float32) if tr_list else np.zeros((0, 768), np.float32),
            np.stack(va_list, axis=0).astype(np.float32) if va_list else np.zeros((0, 768), np.float32),
        )
        for name, (tr_list, va_list) in feats_list.items()
    }
    return evaluate_raw_baselines_from_arrays(
        feats, y_train_signals, y_val_signals, y_train_eng, y_val_eng,
        signal_names, C=C, max_iter=max_iter,
    )


# ---------------------------------------------------------------------------
# Sequence preparation + zeroshot prompt scoring
# ---------------------------------------------------------------------------
def _encode_ids(tok, text: str) -> List[int]:
    try:
        ids = [int(x) for x in tok.encode(str(text), add_special_tokens=False)]
    except Exception:
        ids = []
    if not ids:
        unk = getattr(tok, "unk_token_id", None)
        ids = [int(unk) if unk is not None else 0]
    return ids


def prepare_sequence_item(
    model: MimirV12Live,
    contiguous: bool,
    S: int,
    cond_input: dict,
    prompt_ids: Sequence[int],
    target_ids: Optional[Sequence[int]] = None,
) -> dict:
    """Pack a fixed post-sensory prompt (and optional target) like eval_av_necessity."""
    prompt_ids = [int(x) for x in prompt_ids]
    target_ids_list = [int(x) for x in target_ids] if target_ids is not None else None
    NS = int(model.N_SENSORY)
    item = dict(cond_input)
    if contiguous:
        if target_ids_list is None:
            flat = prompt_ids
            labels = None
            active_positions: List[int] = []
            active_targets: List[int] = []
        else:
            flat = prompt_ids + target_ids_list
            P = len(prompt_ids)
            K = len(target_ids_list)
            labels = [-100] * len(flat)
            for j in range(max(0, P - 1), len(flat) - 1):
                labels[j] = flat[j + 1]
            active_positions = [int(S) * (NS + 1) + j for j in range(max(0, P - 1), P + K - 1)]
            active_targets = list(target_ids_list)
        tick_text_ids = [[] for _ in range(int(S))] + [flat]
        tick_text_label_ids = None
        ticks_per_clip = int(S) + 1
        last_pos = int(S) * (NS + 1) + len(prompt_ids) - 1
        item.update({
            "tick_text_ids": tick_text_ids,
            "tick_text_label_ids": tick_text_label_ids,
            "ticks_per_clip": ticks_per_clip,
            "contiguous_labels": labels,
            "active_positions": active_positions,
            "active_targets": active_targets,
            "last_pos": int(last_pos),
            "text_flat": flat,
            "prompt_ids": list(prompt_ids),
            "target_ids": target_ids_list,
        })
        return item

    # Non-contiguous per-tick text chunks (legacy fallback).
    if target_ids_list is None:
        flat = prompt_ids
        P = len(prompt_ids)
        K = 0
    else:
        flat = prompt_ids + target_ids_list
        P = len(prompt_ids)
        K = len(target_ids_list)
    chunks = sft.chunk_ids(flat, int(model.max_w_per_tick)) if flat else []
    labels_chunks = []
    active_positions = []
    active_targets = []
    g0 = 0
    for c in chunks:
        Lc = len(c)
        labs = [-100] * (1 + Lc)
        if target_ids_list is not None:
            for slot in range(Lc):
                tgt_flat_idx = g0 + slot
                if P <= tgt_flat_idx < P + K:
                    labs[slot] = flat[tgt_flat_idx]
        labels_chunks.append(labs)
        g0 += Lc
    if target_ids_list is not None and K > 0:
        pos = int(S) * (NS + 1)
        for c, labs in zip(chunks, labels_chunks):
            Lc = len(c)
            for slot in range(1 + Lc):
                if labs[slot] != -100:
                    active_positions.append(pos + NS + slot)
                    active_targets.append(int(labs[slot]))
            pos += NS + 1 + Lc
    pos = int(S) * (NS + 1)
    for c in chunks:
        pos += NS + 1 + len(c)
    last_pos = pos - 1
    tick_text_ids = [[] for _ in range(int(S))] + chunks
    ticks_per_clip = int(S) + len(chunks)
    item.update({
        "tick_text_ids": tick_text_ids,
        "tick_text_label_ids": [[-100] for _ in range(int(S))] + labels_chunks,
        "ticks_per_clip": ticks_per_clip,
        "contiguous_labels": None,
        "active_positions": active_positions,
        "active_targets": active_targets,
        "last_pos": int(last_pos),
        "text_flat": flat,
        "prompt_ids": list(prompt_ids),
        "target_ids": target_ids_list,
    })
    return item


def score_prompt_rows(
    model: MimirV12Live,
    tok,
    rows: List[dict],
    cond_inputs: List[dict],
    *,
    contiguous: bool,
    eot_id: int,
    max_seq_len: int,
    device: torch.device,
    batch_size: int,
) -> List[List[float]]:
    """Score candidate target sequences after a fixed prompt.

    rows: [{"record_idx": int, "prompt_ids": [...], "candidate_ids": [[...], ...]}]
    Returns per-row list of summed target log-probabilities.
    Single-token candidate rows use ONE prompt-only forward; multi-token targets
    fall back to exact full-sequence log-prob scoring.
    """
    results: List[List[float]] = [[float("nan")] * len(r.get("candidate_ids", [])) for r in rows]
    items: List[dict] = []
    meta: List[Tuple[int, Optional[int], str]] = []
    for ri, row in enumerate(rows):
        cids = row["candidate_ids"]
        rec_idx = int(row["record_idx"])
        cond_in = cond_inputs[rec_idx]
        S = int(cond_in["S"])
        if all(len(c) == 1 for c in cids):
            it = prepare_sequence_item(model, contiguous, S, cond_in, row["prompt_ids"], None)
            it["score_type"] = "last_logits"
            items.append(it)
            meta.append((ri, None, "last_logits"))
        else:
            for ci, cand in enumerate(cids):
                it = prepare_sequence_item(model, contiguous, S, cond_in, row["prompt_ids"], cand)
                it["score_type"] = "seq_logprob"
                items.append(it)
                meta.append((ri, ci, "seq_logprob"))
    bs = max(1, int(batch_size))
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(items), bs):
            sub = items[start:start + bs]
            h = _run_forward_batch(model, sub, contiguous, eot_id, max_seq_len, device)
            for local, it in enumerate(sub):
                ri, ci, stype = meta[start + local]
                row = rows[ri]
                if stype == "last_logits":
                    pos = max(0, min(int(it["last_pos"]), h.shape[1] - 1))
                    logits = model.decode_lm_logits(h[local, pos:pos + 1]).float()[0]
                    lp = F.log_softmax(logits, dim=-1)
                    vals = []
                    for cand in row["candidate_ids"]:
                        tok_id = int(cand[0])
                        if tok_id < 0 or tok_id >= lp.shape[-1]:
                            vals.append(float("-inf"))
                        else:
                            vals.append(float(lp[tok_id].item()))
                    results[ri] = vals
                else:
                    positions = it.get("active_positions") or []
                    targets = it.get("active_targets") or []
                    valid = [(p, t) for p, t in zip(positions, targets) if 0 <= p < h.shape[1]]
                    if not valid:
                        results[ri][ci] = float("-inf")
                        continue
                    ps = torch.tensor([p for p, _ in valid], dtype=torch.long, device=h.device)
                    ts = torch.tensor([t for _, t in valid], dtype=torch.long, device=h.device)
                    logits = model.decode_lm_logits(h[local, ps]).float()
                    lp = F.log_softmax(logits, dim=-1).gather(1, ts.unsqueeze(1)).sum().item()
                    results[ri][ci] = float(lp)
    return results


SIGNAL_PROMPT_TEMPLATE = "Does the speaker show {signal}? Answer Yes or No.\nAnswer:"
ENGAGEMENT_PROMPT = (
    "What is the speaker's engagement status? Choose one of: engaged, neutral, disengaged.\nAnswer:"
)
YES_TEXT = " Yes"
NO_TEXT = " No"


def _zeroshot_scores_for_indices(
    model: MimirV12Live,
    tok,
    val_records: List[dict],
    indices: Sequence[int],
    store: FeatureStore,
    config: str,
    condition: str,
    partner_indices: Optional[Sequence[int]],
    *,
    contiguous: bool,
    eot_id: int,
    max_seq_len: int,
    device: torch.device,
    batch_size: int,
    log_prefix: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score yes/no + engagement log-probs for a subset of val records."""
    signal_names = SIGNALS_BY_CONFIG[config]
    idx_list = [int(i) for i in indices]
    m = len(idx_list)
    L = len(signal_names)
    margins = np.zeros((m, L), dtype=np.float64)
    eng_scores = np.zeros((m, len(ENGAGEMENT_CLASSES)), dtype=np.float64)
    if m == 0:
        return margins, eng_scores
    cond_inputs = [
        select_condition_input(config, condition, store, val_records, i, partner_indices, model)
        for i in idx_list
    ]
    yes_ids = _encode_ids(tok, YES_TEXT)
    no_ids = _encode_ids(tok, NO_TEXT)
    eng_prompt_ids = _encode_ids(tok, ENGAGEMENT_PROMPT)
    eng_cand_ids = [_encode_ids(tok, " " + c) for c in ENGAGEMENT_CLASSES]

    rows: List[dict] = []
    row_lookup: Dict[Tuple[int, str], int] = {}
    signal_prompt_ids = [
        _encode_ids(tok, SIGNAL_PROMPT_TEMPLATE.format(signal=sig))
        for sig in signal_names
    ]
    for i in range(m):
        for j in range(L):
            row_lookup[(i, f"sig:{j}")] = len(rows)
            rows.append({
                "record_idx": i,
                "prompt_ids": signal_prompt_ids[j],
                "candidate_ids": [yes_ids, no_ids],
                "kind": "signal",
                "signal_idx": j,
            })
        row_lookup[(i, "eng")] = len(rows)
        rows.append({
            "record_idx": i,
            "prompt_ids": eng_prompt_ids,
            "candidate_ids": eng_cand_ids,
            "kind": "engagement",
        })

    if log_prefix:
        _log(f"{log_prefix} zeroshot scoring {len(rows)} prompt rows on {m} clips")
    try:
        scored = score_prompt_rows(
            model, tok, rows, cond_inputs,
            contiguous=contiguous, eot_id=eot_id, max_seq_len=max_seq_len,
            device=device, batch_size=batch_size,
        )
    except Exception as exc:
        # Fallback row-by-row makes rare malformed lengths diagnosable.
        if log_prefix:
            _log(f"{log_prefix} batched scoring failed ({exc}); retrying per-row")
        scored = []
        for row in rows:
            scored.extend(score_prompt_rows(
                model, tok, [row], cond_inputs,
                contiguous=contiguous, eot_id=eot_id, max_seq_len=max_seq_len,
                device=device, batch_size=1,
            ))
    for i in range(m):
        for j in range(L):
            vals = scored[row_lookup[(i, f"sig:{j}")]]
            # log P(Yes) - log P(No); positive => Yes more likely
            margins[i, j] = float(vals[0]) - float(vals[1])
        eng_scores[i, :] = np.asarray(scored[row_lookup[(i, "eng")]], dtype=np.float64)
    return margins, eng_scores


def _zeroshot_metrics_from_scores(
    margins: np.ndarray,
    eng_scores: np.ndarray,
    val_records: List[dict],
    signal_names: Sequence[str],
) -> dict:
    n = len(val_records)
    y_true_sig = np.asarray([r["signals"] for r in val_records], dtype=int)
    y_true_eng = np.asarray([r["engagement"] for r in val_records], dtype=int)

    def _metrics_from_scores(marg: np.ndarray, escore: np.ndarray) -> dict:
        pred_sig = (marg > 0.0).astype(int)
        pred_eng = np.argmax(escore, axis=1).astype(int)
        return compute_full_metrics(
            y_true_sig, pred_sig, marg, y_true_eng, pred_eng, signal_names
        )

    raw_metrics = _metrics_from_scores(margins, eng_scores)
    # Unsupervised mean calibration: center each signal / engagement option across clips.
    cal_margins = margins - margins.mean(axis=0, keepdims=True) if n > 0 else margins
    cal_eng = eng_scores - eng_scores.mean(axis=0, keepdims=True) if n > 0 else eng_scores
    cal_metrics = _metrics_from_scores(cal_margins, cal_eng)
    return {
        "n": int(n),
        "raw": raw_metrics,
        "calibrated": cal_metrics,
    }


def run_zeroshot_condition(
    model: MimirV12Live,
    tok,
    val_records: List[dict],
    store: FeatureStore,
    config: str,
    condition: str,
    partner_indices: Sequence[int],
    *,
    contiguous: bool,
    eot_id: int,
    max_seq_len: int,
    device: torch.device,
    batch_size: int,
) -> dict:
    """Native lm_head yes/no + 3-way engagement scoring for one condition."""
    signal_names = SIGNALS_BY_CONFIG[config]
    margins, eng_scores = _zeroshot_scores_for_indices(
        model, tok, val_records, range(len(val_records)), store, config, condition,
        partner_indices, contiguous=contiguous, eot_id=eot_id,
        max_seq_len=max_seq_len, device=device, batch_size=batch_size,
        log_prefix=f"[{config}/{condition}]",
    )
    return _zeroshot_metrics_from_scores(margins, eng_scores, val_records, signal_names)


# ---------------------------------------------------------------------------
# Per-config orchestration
# ---------------------------------------------------------------------------
def _resolve_chunk_size(args) -> int:
    raw = int(getattr(args, "chunk_size", 0) or 0)
    if raw <= 0:
        raw = max(int(args.batch_size) * 4, 32)
    return max(1, raw)


def _stream_split(
    split_name: str,
    records: List[dict],
    config: str,
    model: MimirV12Live,
    tok,
    store: FeatureStore,
    device: torch.device,
    args,
    *,
    contiguous: bool,
    eot_id: int,
    conditions: Sequence[str],
    pools: Sequence[str],
    do_probe_features: bool,
    do_zeroshot_scores: bool,
    do_raw_baselines: bool,
    chunk_size: int,
) -> Dict[str, Any]:
    """Single-pass streaming encode -> immediate forward for a split.

    Raw v_patches/a_ml13 live only for the current mini-batch; only tiny pooled
    hidden-state vectors / zeroshot margins / compact raw baselines survive.
    """
    if model.dino is None or model.wavlm is None:
        raise RuntimeError(
            "Model frozen encoders are not loaded (load_frozen_encoders=False); "
            "this evaluator needs live DINOv2/WavLM encoders to encode raw media."
        )
    n = len(records)
    D = int(model.d_model)
    signal_names = SIGNALS_BY_CONFIG[config]
    L_sig = len(signal_names)
    partner_indices = build_pair_swap_indices(
        [r["channel_id"] for r in records], seed=int(args.seed)
    )
    has_pair = config == "video" and "pair_swapped" in conditions

    probe_buf = None
    if do_probe_features:
        probe_buf = {
            cond: {p: np.zeros((n, D), dtype=np.float32) for p in pools}
            for cond in conditions
        }
    zs_buf = None
    if do_zeroshot_scores:
        zs_buf = {
            cond: {
                "margins": np.zeros((n, L_sig), dtype=np.float64),
                "eng": np.zeros((n, len(ENGAGEMENT_CLASSES)), dtype=np.float64),
            }
            for cond in conditions
        }
    raw_buf = None
    if do_raw_baselines:
        raw_buf = {
            "raw_wavlm_last": np.zeros((n, 768), dtype=np.float32),
            "raw_wavlm_mean": np.zeros((n, 768), dtype=np.float32),
        }
        if config == "video":
            raw_buf["raw_dino_only"] = np.zeros((n, 768), dtype=np.float32)

    valid_mask = np.ones(n, dtype=bool)
    failed_ids = set()
    encoded_ids = set()
    cache_hit_ids = set()
    next_log = chunk_size
    peak_entries = 0
    bs_fwd = max(1, int(args.batch_size))
    mini_size = max(1, min(bs_fwd, int(chunk_size)))
    bs_enc = max(1, int(getattr(args, "encode_batch_size", 8)))
    strict_decode = bool(getattr(args, "strict_decode", False))

    def _encode_missing(missing_idx: List[int], audio_only: bool) -> None:
        nonlocal failed_ids
        for start in range(0, len(missing_idx), bs_enc):
            idx_sub = missing_idx[start:start + bs_enc]
            subs = [records[k] for k in idx_sub]
            try:
                encoded = _encode_uncached_batch(
                    subs, config, model, device, args, audio_only=audio_only
                )
            except Exception as exc:
                if strict_decode:
                    raise
                _log(f"batch encode failed ({exc}); retrying clips individually")
                encoded = {}
                for k, rec in zip(idx_sub, subs):
                    try:
                        one = _encode_uncached_batch(
                            [rec], config, model, device, args, audio_only=audio_only
                        )
                        encoded.update(one)
                    except Exception as exc2:
                        if strict_decode:
                            raise
                        failed_ids.add(int(k))
                        _log(f"skip clip {rec['clip_id']}: {exc2}")
            for k, rec in zip(idx_sub, subs):
                cid = rec["clip_id"]
                entry = encoded.get(cid)
                if entry is not None and int(entry.get("S", 0)) > 0:
                    # Partial audio-only partner entries stay in RAM only and
                    # must never poison the raw/compact disk caches.
                    store.put(
                        cid, entry,
                        persist=not audio_only,
                        count_miss=False,
                    )
                    encoded_ids.add(cid)
                else:
                    failed_ids.add(int(k))
            del encoded, subs

    if n > 0:
        model.eval()
    for mb_start in range(0, n, mini_size):
        mb_end = min(mb_start + mini_size, n)
        mb_indices = list(range(mb_start, mb_end))
        mb_set = set(mb_indices)
        store.clear_memory()

        pair_needed: List[int] = []
        if has_pair:
            for i in mb_indices:
                if i not in failed_ids:
                    pair_needed.append(int(partner_indices[i]))
        needed = sorted(set(mb_indices) | set(pair_needed))

        full_missing: List[int] = []
        partner_missing: List[int] = []
        for idx in needed:
            if idx in failed_ids:
                continue
            cid = records[idx]["clip_id"]
            had_raw = store.cache_raw_features and store.has_raw_disk(cid)
            if store.has(cid):
                if had_raw:
                    cache_hit_ids.add(cid)
                continue
            if idx in mb_set:
                full_missing.append(idx)
            else:
                partner_missing.append(idx)

        if full_missing:
            _encode_missing(full_missing, audio_only=False)
        if partner_missing:
            _encode_missing(partner_missing, audio_only=True)
        peak_entries = max(peak_entries, len(store.memory))

        valid_own: List[int] = []
        for i in mb_indices:
            if i in failed_ids:
                valid_mask[i] = False
                continue
            cid = records[i]["clip_id"]
            if not store.has(cid):
                failed_ids.add(i)
                valid_mask[i] = False
                continue
            if has_pair:
                pj = int(partner_indices[i])
                if pj in failed_ids or not store.has(records[pj]["clip_id"]):
                    failed_ids.add(i)
                    valid_mask[i] = False
                    continue
            valid_own.append(i)

        if valid_own:
            if do_probe_features and probe_buf is not None:
                for cond in conditions:
                    feats = _extract_pooled_for_indices(
                        model, records, valid_own, config, cond, partner_indices,
                        store, device, contiguous=contiguous, eot_id=eot_id,
                        max_seq_len=int(args.max_seq_len), batch_size=bs_fwd,
                        pools=pools,
                    )
                    for p in pools:
                        probe_buf[cond][p][valid_own] = feats[p]
                    del feats
            if do_zeroshot_scores and zs_buf is not None:
                for cond in conditions:
                    margins, eng = _zeroshot_scores_for_indices(
                        model, tok, records, valid_own, store, config, cond,
                        partner_indices, contiguous=contiguous, eot_id=eot_id,
                        max_seq_len=int(args.max_seq_len), device=device,
                        batch_size=bs_fwd,
                    )
                    zs_buf[cond]["margins"][valid_own] = margins
                    zs_buf[cond]["eng"][valid_own] = eng
                    del margins, eng
            if do_raw_baselines and raw_buf is not None:
                for i in valid_own:
                    e = store.get(records[i]["clip_id"])
                    pooled = _raw_pooled_baselines(e, config)
                    if config == "video":
                        dm = pooled["dino_mean"]
                        raw_buf["raw_dino_only"][i] = (
                            dm if dm is not None else np.zeros(768, dtype=np.float32)
                        )
                    wl = pooled["wavlm_last"]
                    wm = pooled["wavlm_mean"]
                    raw_buf["raw_wavlm_last"][i] = (
                        wl if wl is not None else np.zeros(768, dtype=np.float32)
                    )
                    raw_buf["raw_wavlm_mean"][i] = (
                        wm if wm is not None else np.zeros(768, dtype=np.float32)
                    )
                del e, pooled

        # Immediately release raw tensors for this mini-batch.
        store.clear_memory()
        del valid_own
        gc.collect()
        if mb_end >= next_log or mb_end >= n:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            kept_so_far = int(valid_mask[:mb_end].sum())
            _log(
                f"[{config}/{split_name}] streamed {mb_end}/{n} clips "
                f"(kept={kept_so_far}, skipped={mb_end - kept_so_far}, "
                f"cache_hits={len(cache_hit_ids)}, newly_encoded={len(encoded_ids)}, "
                f"peak_chunk_entries={peak_entries}, chunk_size={chunk_size})"
            )
            next_log += chunk_size

    kept_indices = np.flatnonzero(valid_mask).astype(int).tolist()
    out: Dict[str, Any] = {
        "kept_indices": kept_indices,
        "stats": {
            "n_requested": int(n),
            "n_kept": int(len(kept_indices)),
            "n_skipped_encode": int(n - len(kept_indices)),
            "cache_hits": int(len(cache_hit_ids)),
            "cache_misses": int(len(encoded_ids)),
        },
    }
    sel = np.asarray(kept_indices, dtype=int)
    all_kept = len(kept_indices) == n
    if do_probe_features and probe_buf is not None:
        if all_kept:
            out["probe"] = probe_buf
        else:
            out["probe"] = {
                cond: {
                    p: (probe_buf[cond][p][sel] if len(sel) else np.zeros((0, D), np.float32))
                    for p in pools
                }
                for cond in conditions
            }
    if do_zeroshot_scores and zs_buf is not None:
        if all_kept:
            out["zeroshot"] = zs_buf
        else:
            out["zeroshot"] = {
                cond: {
                    "margins": zs_buf[cond]["margins"][sel] if len(sel) else np.zeros((0, L_sig), np.float64),
                    "eng": zs_buf[cond]["eng"][sel] if len(sel) else np.zeros((0, len(ENGAGEMENT_CLASSES)), np.float64),
                }
                for cond in conditions
            }
    if do_raw_baselines and raw_buf is not None:
        if all_kept:
            out["raw"] = raw_buf
        else:
            out["raw"] = {
                name: (arr[sel] if len(sel) else np.zeros((0, 768), np.float32))
                for name, arr in raw_buf.items()
            }
    return out


def evaluate_config(
    config: str,
    model: MimirV12Live,
    tok,
    model_config: dict,
    args,
    device: torch.device,
) -> dict:
    signal_names = SIGNALS_BY_CONFIG[config]
    contiguous = bool(model_config.get("contiguous_text", False))
    eot_id = int(getattr(tok, "eos_token_id", 0) or 0)
    data_dir = Path(args.data_dir)
    do_probe = args.mode in ("probe", "both")
    do_zeroshot = args.mode in ("zeroshot", "both")
    pools = _parse_pools(args.probe_pools)
    primary_pool = args.primary_pool if args.primary_pool in pools else pools[0]

    load_stats: dict = {}
    val_records = load_split_records(
        data_dir, config, "val",
        val_label_source=getattr(args, "val_label_source", "human"),
        stats=load_stats,
    )
    val_records = limit_records(val_records, int(args.max_val), int(args.seed))
    _log(f"[{config}] loaded val records: {len(val_records)} (val label_source={args.val_label_source!r})")

    train_records: List[dict] = []
    if do_probe:
        train_records = load_split_records(
            data_dir, config, "train",
            val_label_source=None,
            stats=load_stats,
        )
        train_records = limit_records(train_records, int(args.max_train), int(args.seed))
        _log(f"[{config}] loaded train records: {len(train_records)}")

    tag = _model_feature_tag(model_config, model)
    store = FeatureStore(
        args.cache_dir or None, config, tag,
        cache_raw_features=bool(getattr(args, "cache_raw_features", False)),
    )
    conditions = CONDITIONS_BY_CONFIG[config]
    chunk_size = _resolve_chunk_size(args)
    include_raw = bool(do_probe and getattr(args, "include_raw_baselines", False))
    enc_stats: dict = {}

    val_stream = _stream_split(
        "val", val_records, config, model, tok, store, device, args,
        contiguous=contiguous, eot_id=eot_id, conditions=conditions, pools=pools,
        do_probe_features=do_probe, do_zeroshot_scores=do_zeroshot,
        do_raw_baselines=include_raw, chunk_size=chunk_size,
    )
    enc_stats["val"] = val_stream["stats"]
    val_kept = [val_records[i] for i in val_stream["kept_indices"]]
    train_stream = None
    train_kept: List[dict] = []
    if do_probe:
        train_stream = _stream_split(
            "train", train_records, config, model, tok, store, device, args,
            contiguous=contiguous, eot_id=eot_id, conditions=conditions, pools=pools,
            do_probe_features=True, do_zeroshot_scores=False,
            do_raw_baselines=include_raw, chunk_size=chunk_size,
        )
        enc_stats["train"] = train_stream["stats"]
        train_kept = [train_records[i] for i in train_stream["kept_indices"]]
    if len(val_kept) == 0:
        raise RuntimeError(f"[{config}] no val records survived loading/encoding")

    # Channel-disjoint sanity diagnostic (not an assertion: log overlap clearly).
    train_channels = set(r["channel_id"] for r in train_kept if r["channel_id"])
    val_channels = set(r["channel_id"] for r in val_kept if r["channel_id"])
    channel_overlap = len(train_channels & val_channels) if train_channels else 0
    if do_probe and channel_overlap > 0:
        _log(f"[{config}] WARNING: {channel_overlap} channels overlap train/val")

    result: dict = {
        "config": config,
        "signal_names": signal_names,
        "conditions_available": conditions,
        "contiguous_text": contiguous,
        "model_flags": {
            k: model_config.get(k) for k in (
                "audio_num_layers", "audio_ml_target_mode", "audio_ml_residual_skip",
                "audio_skip_inject_layer", "modality_kv_lora_rank", "vision_resampler",
                "vision_num_queries", "vision_pool_mode", "modality_decoupled_norm",
                "modality_lora_rank", "contiguous_text",
            )
        },
        "splits": {
            "n_train": len(train_kept) if do_probe else None,
            "n_val": len(val_kept),
            "load_stats": load_stats,
            "encode_stats": enc_stats,
            "channel_overlap_train_val": channel_overlap,
        },
        "probe": None,
        "zeroshot": None,
        "raw_baselines": None,
        "deltas": {},
    }

    y_train_sig = None
    y_train_eng = None
    y_val_sig = np.asarray([r["signals"] for r in val_kept], dtype=int)
    y_val_eng = np.asarray([r["engagement"] for r in val_kept], dtype=int)

    if do_probe:
        if len(train_kept) == 0:
            raise RuntimeError(f"[{config}] empty train split for probe mode")
        assert train_stream is not None
        y_train_sig = np.asarray([r["signals"] for r in train_kept], dtype=int)
        y_train_eng = np.asarray([r["engagement"] for r in train_kept], dtype=int)
        max_iter = int(args.probe_max_iter)
        probe_conditions: Dict[str, dict] = {}
        for cond in conditions:
            _log(f"[{config}/{cond}] fitting probe (train={len(train_kept)}, val={len(val_kept)})")
            probe_conditions[cond] = evaluate_probe_condition(
                train_stream["probe"][cond], val_stream["probe"][cond],
                y_train_sig, y_val_sig, y_train_eng, y_val_eng,
                signal_names, pools, C=float(args.probe_c), max_iter=max_iter,
                primary_pool=primary_pool,
            )
        result["probe"] = {
            "primary_pool": primary_pool,
            "pools": pools,
            "conditions": probe_conditions,
            "primary_by_condition": {
                c: v.get("primary") for c, v in probe_conditions.items()
            },
            "primary": (probe_conditions.get("full") or {}).get("primary"),
        }
        # deltas on primary pool
        cond_metrics = {
            c: (v.get("primary") or {}) for c, v in probe_conditions.items()
        }
        result["deltas"]["probe"] = compute_deltas(cond_metrics)
        if include_raw:
            _log(f"[{config}] fitting raw frozen encoder reference baselines")
            raw_names = (
                ["raw_dino_only", "raw_wavlm_last", "raw_wavlm_mean"]
                if config == "video" else ["raw_wavlm_last", "raw_wavlm_mean"]
            )
            feats = {
                name: (train_stream["raw"][name], val_stream["raw"][name])
                for name in raw_names
            }
            result["raw_baselines"] = evaluate_raw_baselines_from_arrays(
                feats, y_train_sig, y_val_sig, y_train_eng, y_val_eng,
                signal_names, C=float(args.probe_c), max_iter=int(args.probe_max_iter),
            )

    if do_zeroshot:
        zs_conditions: Dict[str, dict] = {}
        for cond in conditions:
            sc = val_stream["zeroshot"][cond]
            zs_conditions[cond] = _zeroshot_metrics_from_scores(
                sc["margins"], sc["eng"], val_kept, signal_names,
            )
        result["zeroshot"] = {"conditions": zs_conditions}
        raw_by_cond = {c: v["raw"] for c, v in zs_conditions.items()}
        cal_by_cond = {c: v["calibrated"] for c, v in zs_conditions.items()}
        result["deltas"]["zeroshot_raw"] = compute_deltas(raw_by_cond)
        result["deltas"]["zeroshot_calibrated"] = compute_deltas(cal_by_cond)

    return result


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model_from_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = resolve_model_config(ckpt)
    _log(
        f"loading {ckpt_path} step={ckpt.get('step') if isinstance(ckpt, dict) else None} "
        f"resampler={cfg.get('vision_resampler')} audio_hz={cfg.get('audio_target_hz')} "
        f"queries={cfg.get('vision_num_queries')} pool={cfg.get('vision_pool_mode')} "
        f"audio_layers={cfg.get('audio_num_layers')} ml_mode={cfg.get('audio_ml_target_mode')} "
        f"residual_skip={cfg.get('audio_ml_residual_skip')} skip_inject={cfg.get('audio_skip_inject_layer')} "
        f"kv_lora={cfg.get('modality_kv_lora_rank')} mod_norm={cfg.get('modality_decoupled_norm')} "
        f"contiguous_text={cfg.get('contiguous_text')}"
    )
    model = MimirV12Live(
        hf_model_name=cfg["llm"],
        grad_checkpoint=False,
        load_frozen_encoders=True,
        vision_resampler=cfg["vision_resampler"],
        audio_target_hz=cfg.get("audio_target_hz", 0.0),
        vision_num_queries=cfg.get("vision_num_queries", 16),
        vision_pool_mode=cfg.get("vision_pool_mode", "fovea"),
        modality_decoupled_norm=cfg.get("modality_decoupled_norm", False),
        modality_lora_rank=cfg.get("modality_lora_rank", 0),
        modality_kv_lora_rank=cfg.get("modality_kv_lora_rank", 0),
        cross_modal_infonce_weight=cfg.get("cross_modal_infonce_weight", 0.0),
        pair_swap_weight=cfg.get("pair_swap_weight", 0.0),
        delta_flow_target=cfg.get("delta_flow_target", False),
        flow_horizons=cfg.get("flow_horizons", "1"),
        audio_num_layers=cfg.get("audio_num_layers", 1),
        audio_ml_target_mode=cfg.get("audio_ml_target_mode", "l12"),
        audio_ml_sample_layers=cfg.get("audio_ml_sample_layers", 3),
        audio_ml_recon_weight=cfg.get("audio_ml_recon_weight", 0.0),
        audio_ml_residual_skip=cfg.get("audio_ml_residual_skip", False),
        audio_skip_inject_layer=cfg.get("audio_skip_inject_layer", -1),
        encoder_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    state = ckpt.get("state", ckpt) if isinstance(ckpt, dict) else ckpt
    load_info = load_checkpoint_state_safe(model, state, ckpt_resampler_version=cfg["vision_resampler"])
    if device.type == "cpu":
        model.float()
    model.eval()
    tok = AutoTokenizer.from_pretrained(cfg["llm"])
    _log(
        f"checkpoint loaded: loaded={load_info.get('loaded')} "
        f"skipped_shape={load_info.get('skipped_shape_count')} "
        f"skipped_resampler={load_info.get('skipped_resampler_count')} "
        f"missing_required={load_info.get('missing_required_count')}"
    )
    return model, tok, cfg, load_info


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    model, tok, model_cfg, load_info = load_model_from_checkpoint(args.ckpt, device)
    configs = ["video", "audio"] if args.config == "both" else [args.config]
    results: Dict[str, Any] = {
        "script": "eval_social_signal_bench",
        "ckpt": str(args.ckpt),
        "config_arg": args.config,
        "seed": int(args.seed),
        "mode": args.mode,
        "anti_leakage": {
            "strict_columns": sorted(STRICT_BASE_COLUMNS),
            "forbidden_text_columns": sorted(LOADER_FORBIDDEN_COLUMNS),
            "media_only_inputs": True,
            "channel_id_used_for_pairing_only": True,
        },
        "model_flags": {
            k: model_cfg.get(k) for k in (
                "llm", "audio_num_layers", "audio_ml_target_mode", "audio_ml_residual_skip",
                "audio_skip_inject_layer", "modality_kv_lora_rank", "vision_resampler",
                "vision_num_queries", "vision_pool_mode", "modality_decoupled_norm",
                "modality_lora_rank", "contiguous_text",
            )
        },
        "load_info": load_info,
        "configs": {},
    }
    t0 = time.time()
    for cfg_name in configs:
        _log(f"=== evaluating config: {cfg_name} ===")
        results["configs"][cfg_name] = evaluate_config(cfg_name, model, tok, model_cfg, args, device)
    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=_json_default), encoding="utf-8")
    _log(f"wrote {out_path} in {results['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
