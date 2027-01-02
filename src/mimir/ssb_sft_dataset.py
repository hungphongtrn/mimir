"""Zero-transcript Social Signal Bench train SFT dataset (mimir-27).

Loads ONLY the official channel-disjoint TRAIN split under `--ssb-dir` and
generates balanced, clean contiguous Q&A samples for Mimir Stage-2 SFT.

Hard anti-leakage guarantees:
  1. Strict parquet column allowlist: ONLY clip_id, channel_id, label_source,
     signals, engagement_status, and the configured embedded media column
     (video | audio) are ever requested.  transcript / youtube_id / youtube_url
     / channel_title / video_title / published_at are NEVER requested or kept.
  2. Split disjointness: when splits/{config}/val* exists, val clip_ids and
     channel_ids are loaded and cross-checked against train records; any overlap
     hard-raises AssertionError.

Q&A mix per 10 samples (matching eval_social_signal_bench --mode zeroshot):
  * 60% balanced 50/50 binary signal Yes/No QA
  * 20% 3-way engagement QA (engaged / neutral / disengaged)
  * 20% multi-label sorted present-signal list QA (or none)
"""
from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from . import ssb_media
from .ssb_media import decode_audio_embedded_wav, decode_video_embedded_mp4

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

MEDIA_COL_BY_CONFIG = {"video": "video", "audio": "audio"}
SSB_ALLOWED_BASE_COLUMNS = frozenset({
    "clip_id", "channel_id", "label_source", "signals",
    "engagement_status", "video", "audio",
})
SSB_FORBIDDEN_TEXT_COLUMNS = frozenset({
    "transcript", "youtube_id", "youtube_url", "channel_title",
    "video_title", "published_at", "selection", "media_license",
    "start_ms", "end_ms", "duration_ms",
})
SSB_TRAIN_SPLIT_TOKENS = ("train",)
SSB_VAL_SPLIT_TOKENS = ("val", "valid", "validation", "dev")

SIGNAL_PROMPT_TEMPLATE = "Does the speaker show {signal}? Answer Yes or No.\nAnswer:"
ENGAGEMENT_PROMPT = (
    "What is the speaker's engagement level (engaged, neutral, or disengaged)?\nAnswer:"
)
MULTILABEL_PROMPT = (
    "List the social signals shown by the speaker from facial expression and voice, "
    "or reply none.\nAnswer:"
)
YES_TEXT = " Yes"
NO_TEXT = " No"


def strict_columns_for_config(config: str) -> List[str]:
    return [
        "clip_id", "channel_id", "label_source", "signals",
        "engagement_status", MEDIA_COL_BY_CONFIG[config],
    ]


def iter_parquet_batches(path: Path, columns: Sequence[str], batch_size: int = 64):
    """Yield sanitized pylist rows reading ONLY strict allowlisted columns."""
    import pyarrow.parquet as pq

    req = list(columns)
    bad = set(req) & SSB_FORBIDDEN_TEXT_COLUMNS
    if bad:
        raise AssertionError(f"Refusing to read forbidden parquet columns: {sorted(bad)}")
    extra = set(req) - SSB_ALLOWED_BASE_COLUMNS
    if extra:
        raise AssertionError(f"Refusing to read non-allowlisted parquet columns: {sorted(extra)}")
    pf = pq.ParquetFile(str(path))
    available = set(pf.schema_arrow.names)
    cols = [c for c in req if c in available]
    for batch in pf.iter_batches(batch_size=int(batch_size), columns=cols):
        for row in batch.to_pylist():
            yield {k: v for k, v in row.items() if k in SSB_ALLOWED_BASE_COLUMNS}


def schema_columns(path: Path) -> List[str]:
    import pyarrow.parquet as pq

    return list(pq.ParquetFile(str(path)).schema_arrow.names)


def _base_parquet_files(ssb_dir: Path, config: str) -> List[Path]:
    ssb_dir = Path(ssb_dir)
    roots = [ssb_dir]
    if ssb_dir.name == "splits":
        roots.append(ssb_dir.parent)
    for root in roots:
        for d in (root / "parquet" / config, root / config, root / "parquet"):
            if d.is_dir():
                files = sorted(p for p in d.glob("*.parquet") if p.is_file())
                if files:
                    return files
    files = sorted(
        p for p in ssb_dir.rglob("*.parquet")
        if p.is_file() and "splits" not in {x.lower() for x in p.relative_to(ssb_dir).parts}
    )
    if files:
        return files
    raise FileNotFoundError(f"No base parquet files found for config={config!r} under {ssb_dir}")


def _normalize_split_key(key: str) -> Optional[str]:
    k = str(key).strip().lower()
    if k == "train":
        return "train"
    if k in SSB_VAL_SPLIT_TOKENS:
        return "val"
    return None


def _split_token_from_path(rel_parts: Sequence[str]) -> Optional[str]:
    for part in rel_parts:
        stem = Path(str(part)).stem.lower()
        for tok in [t for t in stem.replace("-", "_").replace(".", "_").split("_") if t]:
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
            return _coerce_ids(json.loads(path.read_text(encoding="utf-8")))
        if suf == ".jsonl":
            ids: List[str] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                c = _coerce_ids([json.loads(line)])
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
            return _coerce_ids(np.load(path, allow_pickle=True).tolist())
        if suf == ".pt":
            obj = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(obj, dict) and "clip_ids" in obj:
                obj = obj["clip_ids"]
            return _coerce_ids(obj)
    except Exception as exc:
        raise ValueError(f"Failed to parse split id file {path}: {exc}") from exc
    return None


def discover_splits(ssb_dir: Path, config: str) -> Dict[str, List[dict]]:
    """Find staged channel-disjoint train/val split files under splits/<config>/."""
    ssb_dir = Path(ssb_dir)
    result: Dict[str, List[dict]] = {"train": [], "val": []}
    split_dirs = [ssb_dir / "splits" / config, ssb_dir / "splits" / config / "splits"]
    # Also accept ssb_dir pointing directly at a splits root containing <config>/train*.
    if not (ssb_dir / "splits" / config).is_dir() and (ssb_dir / config).is_dir():
        split_dirs.append(ssb_dir / config)
    allowed_suffixes = {".parquet", ".json", ".jsonl", ".txt", ".csv", ".npy", ".pt"}
    seen_roots = set()
    for root in split_dirs:
        if not root.is_dir():
            continue
        key_root = str(root.resolve())
        if key_root in seen_roots:
            continue
        seen_roots.add(key_root)
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in allowed_suffixes:
                continue
            if p.suffix.lower() == ".json":
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    obj = None
                if isinstance(obj, dict) and any(_normalize_split_key(k) for k in obj.keys()):
                    for k, v in obj.items():
                        tk = _normalize_split_key(k)
                        if tk is None:
                            continue
                        ids = _coerce_ids(v)
                        if ids is not None:
                            result[tk].append({
                                "kind": "ids", "ids": set(ids), "source": f"{p}#{k}",
                            })
                    continue
            token = _split_token_from_path((p.name,))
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
    return ENGAGEMENT_TO_IDX.get(str(raw).strip().lower())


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
    *,
    human_only: bool = False,
) -> Optional[dict]:
    """Convert one strict-column row to a model-safe record; rejects leakage."""
    bad = [k for k in row.keys() if k in SSB_FORBIDDEN_TEXT_COLUMNS or k not in SSB_ALLOWED_BASE_COLUMNS]
    if bad:
        raise AssertionError(f"Forbidden/non-allowlisted keys reached SSB SFT loader: {sorted(bad)}")
    if human_only and not _label_source_matches(row, "human"):
        return None
    media_col = MEDIA_COL_BY_CONFIG[config]
    media_bytes = get_media_bytes(row.get(media_col))
    if media_bytes is None:
        return None
    sig = parse_signals(row.get("signals"), signal_names)
    if sig is None:
        return None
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
        "engagement_label": ENGAGEMENT_CLASSES[int(eng)],
        "media_bytes": media_bytes,
        "config": config,
    }


def _load_split_from_entries(
    ssb_dir: Path,
    config: str,
    entries: List[dict],
    *,
    human_only: bool = False,
    identities_only: bool = False,
) -> Tuple[List[dict], Dict[str, Any]]:
    signal_names = SIGNALS_BY_CONFIG[config]
    media_col = MEDIA_COL_BY_CONFIG[config]
    strict_cols = (
        ["clip_id", "channel_id"]
        if identities_only
        else strict_columns_for_config(config)
    )
    ids_needed: Optional[set] = None
    direct_rows: List[dict] = []
    sources: List[str] = []
    base_files: Optional[List[Path]] = None

    for entry in entries:
        if entry.get("kind") == "ids":
            if ids_needed is None:
                ids_needed = set()
            ids_needed.update(str(x) for x in entry["ids"])
            sources.append(str(entry.get("source", "ids")))
            continue
        path: Path = entry["path"]
        sources.append(str(path))
        suf = path.suffix.lower()
        if suf == ".parquet":
            cols = schema_columns(path)
            if identities_only:
                if "clip_id" in cols or "id" in cols:
                    idc = "clip_id" if "clip_id" in cols else "id"
                    if idc == "clip_id":
                        for row in iter_parquet_batches(path, ["clip_id", "channel_id"]):
                            direct_rows.append({
                                "clip_id": str(row.get("clip_id", "") or ""),
                                "channel_id": str(row.get("channel_id", "") or ""),
                            })
                    else:
                        import pyarrow.parquet as pq
                        for batch in pq.ParquetFile(str(path)).iter_batches(columns=[idc, "channel_id"] if "channel_id" in cols else [idc], batch_size=4096):
                            for row in batch.to_pylist():
                                direct_rows.append({
                                    "clip_id": str(row.get("clip_id", row.get("id", "")) or ""),
                                    "channel_id": str(row.get("channel_id", "") or ""),
                                })
                continue
            if media_col in cols and "signals" in cols:
                for row in iter_parquet_batches(path, strict_cols):
                    rec = row_to_record(row, config, signal_names, human_only=human_only)
                    if rec is not None:
                        direct_rows.append(rec)
            else:
                id_col = next((c for c in ("clip_id", "id", "video_id", "clip") if c in cols), None)
                if id_col is None:
                    raise ValueError(f"Split parquet {path} has neither media/signals nor an id column")
                pf_ids = []
                if id_col == "clip_id":
                    for row in iter_parquet_batches(path, ["clip_id"]):
                        if row.get("clip_id") is not None:
                            pf_ids.append(str(row["clip_id"]))
                else:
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
            ids_needed.update(str(x) for x in ids)

    if identities_only:
        seen = set()
        out = []
        for r in direct_rows:
            cid = r.get("clip_id")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            out.append(r)
        if ids_needed is not None:
            if base_files is None:
                base_files = _base_parquet_files(ssb_dir, config)
            for bf in base_files:
                for row in iter_parquet_batches(bf, ["clip_id", "channel_id"]):
                    cid = str(row.get("clip_id", "") or "")
                    if cid in ids_needed and cid not in seen:
                        seen.add(cid)
                        out.append({
                            "clip_id": cid,
                            "channel_id": str(row.get("channel_id", "") or ""),
                        })
        return out, {"sources": sources}

    seen = set()
    dedup = []
    for r in direct_rows:
        if r["clip_id"] in seen:
            continue
        seen.add(r["clip_id"])
        dedup.append(r)
    if ids_needed is not None:
        if base_files is None:
            base_files = _base_parquet_files(ssb_dir, config)
        for bf in base_files:
            for row in iter_parquet_batches(bf, strict_cols):
                cid = str(row.get("clip_id", "") or "")
                if cid not in ids_needed or cid in seen:
                    continue
                rec = row_to_record(row, config, signal_names, human_only=human_only)
                if rec is not None:
                    seen.add(cid)
                    dedup.append(rec)
    dedup.sort(key=lambda r: r["clip_id"])
    return dedup, {"sources": sources}


def load_split_records(
    ssb_dir: Path,
    config: str,
    split: str,
    *,
    human_only: bool = False,
) -> List[dict]:
    """Load one channel-disjoint split with strict zero-transcript column selection."""
    entries = discover_splits(Path(ssb_dir), config).get(split, [])
    if not entries:
        raise FileNotFoundError(
            f"No {split} split found for config={config!r} under {Path(ssb_dir) / 'splits' / config}"
        )
    recs, _ = _load_split_from_entries(
        Path(ssb_dir), config, entries, human_only=human_only, identities_only=False,
    )
    return recs


def _val_identities_if_present(ssb_dir: Path, config: str) -> Optional[Tuple[set, set]]:
    entries = discover_splits(Path(ssb_dir), config).get("val", [])
    if not entries:
        return None
    rows, _ = _load_split_from_entries(Path(ssb_dir), config, entries, identities_only=True)
    clip_ids = {str(r["clip_id"]) for r in rows if r.get("clip_id")}
    channels = {str(r["channel_id"]) for r in rows if r.get("channel_id")}
    return clip_ids, channels


def _build_contiguous_text(
    prompt_ids: Sequence[int], answer_ids: Sequence[int], eos_id: int
) -> Tuple[List[int], List[int]]:
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    if not a:
        return [], []
    flat = p + a
    labels = [-100] * len(flat)
    start = max(0, len(p) - 1)
    for j in range(start, len(flat) - 1):
        labels[j] = flat[j + 1]
    if start < len(flat):
        labels[-1] = int(eos_id)
    return flat, labels


def _fit_prompt_answer(
    prompt_ids: Sequence[int],
    answer_ids: Sequence[int],
    eos_id: int,
    *,
    desired_sensory_ticks: int,
    n_sensory: int,
    max_seq_len: int,
) -> Optional[Tuple[int, List[int], List[int], List[int], List[int]]]:
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    if not a:
        return None
    S = max(1, int(desired_sensory_ticks))
    while True:
        flat, labels = _build_contiguous_text(p, a, eos_id)
        total = S * (int(n_sensory) + 1) + len(flat)
        if flat and total <= int(max_seq_len):
            return S, flat, labels, p, a
        if S > 1:
            excess = total - int(max_seq_len)
            dec = max(1, (excess + (int(n_sensory) + 1) - 1) // (int(n_sensory) + 1))
            S = max(1, S - dec)
            continue
        excess = total - int(max_seq_len)
        if excess <= 0 and flat:
            return S, flat, labels, p, a
        if len(p) > 16:
            p = p[: max(16, len(p) - max(1, excess // 2))]
        elif len(a) > 1:
            a = a[: max(1, len(a) - max(1, excess // 2))]
        elif len(p) > 1:
            p = p[: max(1, len(p) - max(1, excess // 2))]
        else:
            return None
        if not a:
            return None


class SSBSftDataset(Dataset):
    """Balanced zero-text transcript SSB train/val SFT dataset."""

    def __init__(
        self,
        ssb_dir: os.PathLike | str,
        tokenizer,
        *,
        config: str = "both",
        human_only: bool = False,
        split: str = "train",
        num_ticks: int = 20,
        max_seq_len: int = 1024,
        n_sensory: int = 10,
        audio_num_layers: int = 13,
        audio_tokens_per_tick: int = 6,
        mp4_size: int = 224,
        max_seconds: float = 30.0,
        seed: int = 42,
        length: Optional[int] = None,
    ):
        if tokenizer is None:
            raise ValueError("SSBSftDataset requires a tokenizer")
        self.ssb_dir = Path(ssb_dir)
        self.tokenizer = tokenizer
        self.tok = tokenizer
        cfg = str(config or "both").lower()
        if cfg not in ("video", "audio", "both"):
            raise ValueError(f"ssb config must be video|audio|both, got {config!r}")
        self.config = cfg
        self.human_only = bool(human_only)
        self.split = str(split).lower()
        if self.split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.num_ticks = int(num_ticks)
        self.max_seq_len = int(max_seq_len)
        self.n_sensory = int(n_sensory)
        self.audio_num_layers = int(audio_num_layers)
        self.audio_tokens_per_tick = int(audio_tokens_per_tick)
        self.mp4_size = int(mp4_size)
        self.max_seconds = float(max_seconds)
        self.seed = int(seed)
        self._decode_cache: Dict[str, Tuple[Optional[torch.Tensor], torch.Tensor, int]] = {}

        configs = ["video", "audio"] if cfg == "both" else [cfg]
        self.records: List[dict] = []
        self.val_split_present: Dict[str, bool] = {}
        per_cfg_records: Dict[str, List[dict]] = {}
        for c in configs:
            if self.split == "train":
                recs = load_split_records(self.ssb_dir, c, "train", human_only=self.human_only)
                val_ident = _val_identities_if_present(self.ssb_dir, c)
                if val_ident is not None:
                    val_clips, val_channels = val_ident
                    train_clips = {str(r["clip_id"]) for r in recs}
                    train_channels = {str(r["channel_id"]) for r in recs if r.get("channel_id")}
                    clip_overlap = train_clips & val_clips
                    chan_overlap = train_channels & val_channels
                    if clip_overlap or chan_overlap:
                        raise AssertionError(
                            f"SSB {c} split leakage: clip_overlap={len(clip_overlap)} "
                            f"channel_overlap={len(chan_overlap)}"
                        )
                    self.val_split_present[c] = True
                else:
                    self.val_split_present[c] = False
            else:
                recs = load_split_records(self.ssb_dir, c, "val", human_only=self.human_only)
            per_cfg_records[c] = recs
            for r in recs:
                r2 = dict(r)
                r2["config"] = c
                self.records.append(r2)
        if not self.records:
            raise ValueError(f"No usable SSB {self.split} records found under {self.ssb_dir} for config={cfg}")
        # Interleave video/audio deterministically if both present.
        if cfg == "both":
            merged: List[dict] = []
            vid = per_cfg_records.get("video", [])
            aud = per_cfg_records.get("audio", [])
            for i in range(max(len(vid), len(aud))):
                if i < len(aud):
                    merged.append(dict(aud[i], config="audio"))
                if i < len(vid):
                    merged.append(dict(vid[i], config="video"))
            self.records = merged
        self.length = max(1, int(length) if length else len(self.records) * 10)

    def __len__(self) -> int:
        return self.length

    def _decode_record(self, rec: dict) -> Tuple[Optional[torch.Tensor], torch.Tensor, int]:
        key = f"{rec['config']}:{rec['clip_id']}"
        if key in self._decode_cache:
            return self._decode_cache[key]
        cfg = rec["config"]
        media_bytes = rec["media_bytes"]
        if cfg == "video":
            frames, wav_arr = decode_video_embedded_mp4(
                media_bytes, max_seconds=self.max_seconds, fps=2.0, size=self.mp4_size,
            )
            frames = torch.as_tensor(frames, dtype=torch.float32)
        else:
            wav_arr = decode_audio_embedded_wav(
                media_bytes, max_seconds=self.max_seconds, fps=2.0,
            )
            frames = None
        wav_arr = np.asarray(wav_arr, dtype=np.float32).reshape(-1)
        avail = int(wav_arr.size) // 8000
        if frames is not None:
            avail = min(avail, int(frames.shape[0]))
        S = min(int(self.num_ticks), max(0, avail))
        if S <= 0:
            raise ValueError(f"decoded zero ticks for SSB clip {rec['clip_id']}")
        if frames is not None:
            frames = frames[:S].contiguous()
        wav = torch.from_numpy(wav_arr[: S * 8000].copy()).to(torch.float32).contiguous()
        out = (frames, wav, S)
        self._decode_cache[key] = out
        return out

    def _choose_qa(self, idx: int) -> Tuple[dict, str, str, str]:
        slot = int(idx) % 10
        n = len(self.records)
        start = int(idx) % n
        if slot < 6:
            desired_yes = (slot % 2 == 0)
            chosen = None
            for off in range(n):
                rec = self.records[(start + off) % n]
                names = SIGNALS_BY_CONFIG[rec["config"]]
                present = [names[j] for j, v in enumerate(rec["signals"]) if int(v) == 1]
                absent = [names[j] for j, v in enumerate(rec["signals"]) if int(v) == 0]
                if desired_yes and present:
                    # deterministic pick varying by question index
                    sig = present[(int(idx) // 10 + off) % len(present)]
                    chosen = (rec, sig, True)
                    break
                if (not desired_yes) and absent:
                    sig = absent[(int(idx) // 10 + off) % len(absent)]
                    chosen = (rec, sig, False)
                    break
            if chosen is None:
                # Degenerate record pool lacks the desired polarity; use opposite.
                for off in range(n):
                    rec = self.records[(start + off) % n]
                    names = SIGNALS_BY_CONFIG[rec["config"]]
                    present = [names[j] for j, v in enumerate(rec["signals"]) if int(v) == 1]
                    absent = [names[j] for j, v in enumerate(rec["signals"]) if int(v) == 0]
                    if desired_yes and absent:
                        chosen = (rec, absent[0], False)
                        break
                    if (not desired_yes) and present:
                        chosen = (rec, present[0], True)
                        break
            if chosen is None:
                raise ValueError("SSB record pool has no valid binary signal candidates")
            rec, sig, is_yes = chosen
            prompt = SIGNAL_PROMPT_TEMPLATE.format(signal=sig)
            answer = YES_TEXT if is_yes else NO_TEXT
            kind = "binary_yes" if is_yes else "binary_no"
            return rec, prompt, answer, kind
        if slot < 8:
            rec = self.records[start]
            prompt = ENGAGEMENT_PROMPT
            answer = " " + str(rec["engagement_label"])
            return rec, prompt, answer, "engagement"
        rec = self.records[start]
        names = SIGNALS_BY_CONFIG[rec["config"]]
        present = sorted(names[j] for j, v in enumerate(rec["signals"]) if int(v) == 1)
        answer = " " + (", ".join(present) if present else "none")
        return rec, MULTILABEL_PROMPT, answer, "multilabel"

    def _build_item_for_record(self, rec: dict, prompt: str, answer: str, kind: str) -> Optional[dict]:
        frames, wav, avail_S = self._decode_record(rec)
        eos_id = int(getattr(self.tokenizer, "eos_token_id", 0) or 0)
        pids = [int(x) for x in self.tokenizer.encode(str(prompt), add_special_tokens=False)]
        aids = [int(x) for x in self.tokenizer.encode(str(answer), add_special_tokens=False)]
        if not aids:
            return None
        fitted = _fit_prompt_answer(
            pids, aids, eos_id,
            desired_sensory_ticks=min(int(self.num_ticks), avail_S),
            n_sensory=self.n_sensory,
            max_seq_len=self.max_seq_len,
        )
        if fitted is None:
            return None
        S, flat, labels, p_used, a_used = fitted
        S = min(int(S), int(avail_S))
        if S <= 0:
            return None
        fr = frames[:S].contiguous() if frames is not None else None
        w = wav[: S * 8000].contiguous()
        return {
            "dataset": "ssb",
            "task": "ssb_sft",
            "qa_kind": kind,
            "ssb_config": rec["config"],
            "clip_id": f"ssb:{rec['config']}:{rec['clip_id']}",
            "channel_id": rec["channel_id"],
            "prompt": str(prompt),
            "answer": str(answer),
            "prompt_ids": list(p_used),
            "answer_ids": list(a_used),
            "frames": fr,
            "wav": w,
            "v_patches": None,
            "a_feats": None,
            "ticks_per_clip": int(S + 1),
            "sensory_ticks": int(S),
            "tick_text_ids": [[] for _ in range(int(S))] + [flat],
            "tick_text_label_ids": [[-100] for _ in range(int(S))] + [labels],
            "contiguous_text_label_ids": labels,
            "drop_v": bool(fr is None),
            "drop_a": False,
            "text_only": False,
            "skip_aux_flow": False,
            "audio_num_layers": int(self.audio_num_layers),
            "audio_tokens_per_tick": int(self.audio_tokens_per_tick),
            "n_answer_tokens": len(a_used),
            "n_prompt_tokens": len(p_used),
        }

    def __getitem__(self, idx: int):
        n = len(self.records)
        for attempt in range(min(n, 8)):
            cur = int(idx) + attempt
            rec, prompt, answer, kind = self._choose_qa(cur)
            try:
                item = self._build_item_for_record(rec, prompt, answer, kind)
            except Exception:
                item = None
            if item is not None:
                return item
        raise RuntimeError(f"SSBSftDataset failed to build item {idx}")

    def iter_forever(self, start_index: int = 0):
        """Infinite epoch-resetting train iteration."""
        idx = int(start_index)
        while True:
            yield self[idx]
            idx += 1


SocialSignalBenchSftDataset = SSBSftDataset
SSBSFTDataset = SSBSftDataset
