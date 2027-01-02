#!/usr/bin/env python3
"""Mimir v12 A+V Affective Linear Probe (MUStARD sarcasm: Full / Blind / Deaf).

Evaluates ANY MimirV12Live checkpoint (auto-detecting resampler v1/v2) on the
MUStARD multimodal sarcasm benchmark (690 clips, 345 sarcastic / 345 not) with
frozen hidden states and speaker/show-disjoint linear probing (LogisticRegression,
GroupKFold), BEFORE any SFT.

Protocol
--------
- For every clip we decode synchronized 2 Hz RGB frames (224x224) and 16 kHz mono
  audio from the raw utterance MP4 (PyAV), pack the exact Mimir v12 live format
  [16 V + 12 A + BOT/W text slots] per 0.5 s tick, and run THREE ablations on the
  EXACT SAME clip / ticks / text:
    * Full  (A+V): drop_v=False, drop_a=False  (modalities active)
    * Blind (A-only): drop_v=True, drop_a=False (vision slots replaced by mask token)
    * Deaf  (V-only): drop_v=False, drop_a=True (audio slots replaced by mask token)
- Hidden state feature = concat(mean BOT slots, last valid token hidden,
  mean active V slots, mean active A slots), matching the showdown/probe BOT
  convention. Blind drops the masked V mean; Deaf drops the masked A mean.
- Reference baseline = raw concatenated frozen DINOv2 (mean over 256 patches and
  ticks) + frozen WavLM L12 (mean over valid 50 Hz frames).
- Primary grouping = show::speaker (5-fold GroupKFold, no speaker/show-pair
  leakage). Supplementary speaker-only 5-fold and strict show-disjoint (4-fold)
  protocols are also reported.
- Linear probe: StandardScaler + LogisticRegression(max_iter=2000, C=0.1),
  macro-F1 computed with fixed labels=[0,1] (even if a fold lacks a class).
- Reports accuracy + macro-F1 for Full, Blind, Deaf, raw baseline and explicit
  "Full > Blind" / "Full > Deaf" comparisons.

Data support
------------
- --mustard-dir PATH: hanoi-style cached copy containing utterances_final/*.mp4
  (also checks utterances/, raw/, videos/, flat dir, or a mmsd_raw_data.zip), plus
  sarcasm_data.json (or data/sarcasm_data.json). Missing annotation JSON is
  auto-downloaded (374 KB, public GitHub mirror).
- Without --mustard-dir (or with --allow-hf-download), the public HF dataset
  MichiganNLP/MUStARD is fetched via HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  (mmsd_raw_data.zip, 1.4 GB), and only the needed utterances_final/*.mp4 entries
  are extracted to the local cache.
- --synthetic N: deterministic synthetic A+V clips for a local RTX 3060 smoke
  test that needs no dataset download.

Example
-------
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python scripts/probe_v12_av_affect.py \
      --ckpt checkpoints/v12_smollm2_360m_wave2_real_cache/step_06500_best.pt \
      --out-json docs/results/v12_step6500_av_affect_probe.json

  # local smoke test (synthetic clips, no MUStARD download):
  python scripts/probe_v12_av_affect.py --synthetic 60 --out-json /tmp/av_smoke.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Must be set BEFORE importing huggingface/datasets: never pick up implicit tokens.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
warnings.filterwarnings("ignore", message=".*deprecated.*Use alpha instead.*")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import build_overclock_attn_mask
from mimir.model_v12_live import (
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
    resolve_resampler_version,
)

MUSTARD_HF_REPO = "MichiganNLP/MUStARD"
MUSTARD_HF_ZIP = "mmsd_raw_data.zip"
MUSTARD_ANNOT_URLS = [
    "https://raw.githubusercontent.com/soujanyaporia/MUStARD/master/data/sarcasm_data.json",
    "https://raw.githubusercontent.com/jjwangnlp/MUStARD/master/data/sarcasm_data.json",
]
MUSTARD_ANNOT_FILENAME = "sarcasm_data.json"


# ---------------------------------------------------------------------------
# Data discovery / loading
# ---------------------------------------------------------------------------
def _download_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mimir-av-probe/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def find_or_fetch_annotations(
    mustard_dir: Optional[Path],
    cache_dir: Path,
    allow_network: bool = True,
) -> Tuple[Path, Dict[str, dict]]:
    """Locate sarcasm_data.json locally or download the small public mirror."""
    candidates: List[Path] = []
    if mustard_dir is not None:
        if mustard_dir.is_file():
            candidates.extend([
                mustard_dir.parent / MUSTARD_ANNOT_FILENAME,
                mustard_dir.parent / "data" / MUSTARD_ANNOT_FILENAME,
            ])
        else:
            candidates.extend([
                mustard_dir / MUSTARD_ANNOT_FILENAME,
                mustard_dir / "data" / MUSTARD_ANNOT_FILENAME,
                mustard_dir / "mustard" / MUSTARD_ANNOT_FILENAME,
            ])
    candidates.append(cache_dir / "annotations" / MUSTARD_ANNOT_FILENAME)
    for p in candidates:
        if p.is_file() and p.stat().st_size > 1000:
            try:
                data = json.loads(p.read_text())
                if isinstance(data, dict) and len(data) > 0:
                    return p, data
            except Exception:
                continue

    if not allow_network:
        raise FileNotFoundError(
            "Could not find sarcasm_data.json locally (looked in --mustard-dir and cache) "
            "and network download is disabled."
        )
    dest = cache_dir / "annotations" / MUSTARD_ANNOT_FILENAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in MUSTARD_ANNOT_URLS:
        try:
            raw = _download_bytes(url, timeout=90)
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict) and len(data) > 0:
                dest.write_bytes(raw)
                print(f"[probe] downloaded MUStARD annotations -> {dest} ({len(data)} entries)", flush=True)
                return dest, data
        except Exception as e:  # try next mirror
            last_err = e
    raise RuntimeError(f"Failed to download MUStARD annotations: {last_err}")


def _candidate_clip_dirs(mustard_dir: Optional[Path], cache_dir: Path) -> List[Path]:
    dirs: List[Path] = [cache_dir / "extracted" / "utterances_final", cache_dir / "extracted"]
    if mustard_dir is not None:
        base = mustard_dir.parent if mustard_dir.is_file() else mustard_dir
        dirs = [
            base / "utterances_final",
            base / "utterances",
            base / "raw",
            base / "videos",
            base,
        ] + dirs
    return dirs


def _find_local_clip(dirs: Sequence[Path], key: str) -> Optional[Path]:
    names = [f"{key}.mp4"]
    if key.endswith(".mp4"):
        names = [key]
    for d in dirs:
        if not d.exists():
            continue
        for n in names:
            p = d / n
            if p.is_file() and p.stat().st_size > 0:
                return p
    return None


def _find_local_zip(mustard_dir: Optional[Path], cache_dir: Path) -> Optional[Path]:
    cands: List[Path] = []
    if mustard_dir is not None:
        if mustard_dir.is_file() and mustard_dir.suffix.lower() == ".zip":
            cands.append(mustard_dir)
        elif mustard_dir.is_dir():
            cands.extend([mustard_dir / MUSTARD_HF_ZIP, mustard_dir / "raw" / MUSTARD_HF_ZIP])
    cands.append(cache_dir / MUSTARD_HF_ZIP)
    for p in cands:
        if p.is_file() and p.stat().st_size > 10000 and zipfile.is_zipfile(p):
            return p
    return None


def _hf_download_zip(cache_dir: Path) -> Path:
    """Download public MichiganNLP/MUStARD zip via huggingface_hub (tokenless)."""
    print(f"[probe] fetching public HF dataset {MUSTARD_HF_REPO}/{MUSTARD_HF_ZIP} ...", flush=True)
    try:
        from huggingface_hub import hf_hub_download

        local_dir = cache_dir / "hf_download"
        local_dir.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(
            repo_id=MUSTARD_HF_REPO,
            filename=MUSTARD_HF_ZIP,
            repo_type="dataset",
            local_dir=str(local_dir),
        )
        return Path(path)
    except Exception as e:
        print(f"[probe] huggingface_hub download failed ({e}); trying direct HTTP URL", flush=True)
        url = f"https://huggingface.co/datasets/{MUSTARD_HF_REPO}/resolve/main/{MUSTARD_HF_ZIP}"
        dest = cache_dir / MUSTARD_HF_ZIP
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "mimir-av-probe/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        return dest


def _extract_zip_clips(zip_path: Path, records: List[dict], out_dir: Path) -> int:
    """Extract only missing utterances_final/{key}.mp4 entries from the HF zip."""
    need = {r["key"] for r in records if r.get("clip_path") is None}
    if not need:
        return 0
    extracted = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for key in sorted(need):
            entry = f"utterances_final/{key}.mp4"
            if entry not in names:
                # tolerate key already including .mp4
                if key.endswith(".mp4") and key in names:
                    entry = key
                else:
                    continue
            dest = out_dir / Path(entry).name
            if not dest.exists() or dest.stat().st_size == 0:
                with zf.open(entry) as src, open(dest, "wb") as dst:
                    while True:
                        buf = src.read(1 << 20)
                        if not buf:
                            break
                        dst.write(buf)
                extracted += 1
            for r in records:
                if r["key"] == key and r.get("clip_path") is None:
                    r["clip_path"] = str(dest)
                    r["source"] = "hf_zip_extracted"
    return extracted


def build_mustard_records(
    mustard_dir: Optional[Path],
    cache_dir: Path,
    allow_hf_download: bool,
    max_samples: int,
    seed: int,
    text_mode: str,
    max_ticks: int,
) -> List[dict]:
    allow_network = allow_hf_download or (mustard_dir is None)
    annot_path, annotations = find_or_fetch_annotations(mustard_dir, cache_dir, allow_network=True)

    records: List[dict] = []
    for key, meta in annotations.items():
        utterance = str(meta.get("utterance", "") or "").strip()
        context = meta.get("context") or []
        if isinstance(context, str):
            context = [context]
        context_lines = [str(c).strip() for c in context if str(c).strip()]
        if text_mode == "none":
            text = ""
        elif text_mode == "utterance":
            text = utterance
        else:  # context_utterance (default; preserve sarcasm-supporting context)
            text = " ".join(context_lines + ([utterance] if utterance else [])).strip()
        records.append({
            "key": str(key),
            "label": int(bool(meta.get("sarcasm", False))),
            "speaker": str(meta.get("speaker", "UNKNOWN") or "UNKNOWN"),
            "show": str(meta.get("show", "UNKNOWN") or "UNKNOWN"),
            "group": f"{meta.get('show', 'UNKNOWN')}::{meta.get('speaker', 'UNKNOWN')}",
            "text": text,
            "orig_index": len(records),
        })

    if max_samples > 0 and max_samples < len(records):
        rng = random.Random(seed)
        half = max_samples // 2
        chosen: List[int] = []
        for lab in (0, 1):
            idxs = [i for i, r in enumerate(records) if r["label"] == lab]
            rng.shuffle(idxs)
            take = half if lab == 0 else max_samples - len(chosen)
            chosen.extend(idxs[:take])
        if len(chosen) < max_samples:
            remaining = [i for i in range(len(records)) if i not in set(chosen)]
            rng.shuffle(remaining)
            chosen.extend(remaining[: max_samples - len(chosen)])
        chosen_set = set(chosen)
        records = [r for i, r in enumerate(records) if i in chosen_set]
    rng = random.Random(seed)
    rng.shuffle(records)

    clip_dirs = _candidate_clip_dirs(mustard_dir, cache_dir)
    for r in records:
        p = _find_local_clip(clip_dirs, r["key"])
        if p is not None:
            r["clip_path"] = str(p)
            r["source"] = "local"

    missing = [r for r in records if r.get("clip_path") is None]
    if missing:
        zip_path = _find_local_zip(mustard_dir, cache_dir)
        if zip_path is None and allow_hf_download:
            try:
                zip_path = _hf_download_zip(cache_dir)
            except Exception as e:
                print(f"[probe] HF zip download unavailable: {e}", flush=True)
                zip_path = None
        if zip_path is not None:
            n_ext = _extract_zip_clips(zip_path, records, cache_dir / "extracted" / "utterances_final")
            print(
                f"[probe] resolved missing clips from {zip_path.name}: extracted={n_ext} remaining_missing="
                f"{sum(1 for r in records if r.get('clip_path') is None)}",
                flush=True,
            )
        else:
            print(
                f"[probe] {len(missing)} clips missing locally and no MUStARD zip available; skipping them",
                flush=True,
            )

    usable = [r for r in records if r.get("clip_path") is not None]
    if not usable:
        raise RuntimeError(
            "No usable MUStARD clips found. Pass --mustard-dir pointing to extracted utterances_final/*.mp4 "
            "or allow HF download (omit --mustard-dir / pass --allow-hf-download)."
        )
    usable = _assign_ticks_for_paths(usable, max_ticks)
    print(
        f"[probe] MUStARD annotations={annot_path} usable={len(usable)} "
        f"pos={sum(r['label'] for r in usable)} neg={sum(1 - r['label'] for r in usable)} "
        f"groups={len(set(r['group'] for r in usable))}",
        flush=True,
    )
    return usable


def build_synthetic_records(
    n: int,
    seed: int,
    text_mode: str,
    max_ticks: int,
    synthetic_ticks: int = 4,
    synthetic_modality: str = "av",
) -> List[dict]:
    """Deterministic synthetic A+V clips (balanced, >=5 speaker/show groups)."""
    n = max(10, int(n))
    if n % 2 == 1:
        n += 1
    n_groups = max(5, min(10, n // 4))
    records: List[dict] = []
    text = "synthetic clip" if text_mode != "none" else ""
    for i in range(n):
        g = i % n_groups
        pos_in_group = i // n_groups
        label = int(pos_in_group % 2)
        show = f"SYN_SHOW_{g % 2}"
        speaker = f"SYN_SPK_{g}"
        records.append({
            "key": f"syn_{i:04d}",
            "label": label,
            "speaker": speaker,
            "show": show,
            "group": f"{show}::{speaker}",
            "text": text,
            "source": "synthetic",
            "synthetic": True,
            "syn_index": i,
            "syn_modality": synthetic_modality,
            "n_ticks": max(2, min(max_ticks, synthetic_ticks)),
        })
    random.Random(seed).shuffle(records)
    print(
        f"[probe] synthetic clips={len(records)} pos={sum(r['label'] for r in records)} "
        f"neg={sum(1 - r['label'] for r in records)} groups={len(set(r['group'] for r in records))}",
        flush=True,
    )
    return records


# ---------------------------------------------------------------------------
# Media decode (PyAV + Pillow; no OpenCV dependency)
# ---------------------------------------------------------------------------
def get_media_duration(path: str) -> float:
    import av

    dur = 0.0
    try:
        with av.open(path) as container:
            if container.duration is not None and container.duration > 0:
                dur = float(container.duration) / 1_000_000.0
            else:
                vals = []
                for s in container.streams:
                    if getattr(s, "duration", None) and getattr(s, "time_base", None):
                        try:
                            vals.append(float(s.duration * s.time_base))
                        except Exception:
                            pass
                if vals:
                    dur = max(vals)
    except Exception:
        dur = 0.0
    return dur if dur > 0.05 else 1.0


def _assign_ticks_for_paths(records: List[dict], max_ticks: int) -> List[dict]:
    out = []
    for r in records:
        dur = get_media_duration(str(r["clip_path"]))
        n_ticks = max(2, min(max_ticks, int(math.ceil(dur * 2.0 - 1e-6))))
        r["n_ticks"] = n_ticks
        r["duration_s"] = round(dur, 3)
        out.append(r)
    return out


def decode_media_clip(
    path: str,
    n_ticks: int,
    target_sr: int = 16000,
    frame_size: int = 224,
) -> Tuple[torch.Tensor, np.ndarray, int]:
    """Decode n_ticks RGB frames at 2 Hz + 16 kHz mono audio from an mp4/a/v file.

    Returns (frames [T,3,H,W] float in [0,1], wav [T*sr/2] float32, valid_wav_len).
    """
    import av
    from PIL import Image

    T = int(n_ticks)
    targets = [i * 0.5 for i in range(T)]
    frames = torch.zeros(T, 3, frame_size, frame_size, dtype=torch.float32)
    last_frame = None
    ti = 0

    try:
        with av.open(path) as container:
            if container.streams.video:
                vstream = container.streams.video[0]
                try:
                    vstream.thread_type = "AUTO"
                except Exception:
                    pass
                for frame in container.decode(vstream):
                    ft = frame.time
                    if ft is None and frame.pts is not None:
                        ft = float(frame.pts * vstream.time_base)
                    ft = float(ft) if ft is not None else targets[min(ti, T - 1)]
                    if ft + 1e-6 < targets[min(ti, T - 1)]:
                        continue
                    arr = frame.to_ndarray(format="rgb24")
                    pil = Image.fromarray(arr).resize((frame_size, frame_size), Image.BILINEAR)
                    img = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
                    while ti < T and ft + 1e-6 >= targets[ti]:
                        frames[ti] = img
                        last_frame = img
                        ti += 1
                    if ti >= T:
                        break
    except Exception as e:
        print(f"[probe] video decode warning for {path}: {e}", flush=True)

    if ti > 0 and ti < T and last_frame is not None:
        frames[ti:] = last_frame.unsqueeze(0)
    # If no video frames decoded, frames stay zeros (black); record still has audio.

    n_target = int(round((T * 0.5) * target_sr))
    wav = np.zeros(n_target, dtype=np.float32)
    valid_len = 0
    try:
        with av.open(path) as container:
            if container.streams.audio:
                astream = container.streams.audio[0]
                resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=target_sr)
                chunks: List[np.ndarray] = []
                got = 0
                for frame in container.decode(astream):
                    for rf in resampler.resample(frame):
                        arr = rf.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                        if arr.size > 0:
                            chunks.append(arr)
                            got += int(arr.size)
                    if got >= n_target:
                        break
                try:
                    flushed = resampler.resample(None)
                    if flushed:
                        for rf in flushed:
                            arr = rf.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                            if arr.size > 0:
                                chunks.append(arr)
                                got += int(arr.size)
                except Exception:
                    pass
                if chunks:
                    w = np.concatenate(chunks)[:n_target].astype(np.float32, copy=False)
                    wav[: w.size] = w
                    valid_len = int(w.size)
    except Exception as e:
        print(f"[probe] audio decode warning for {path}: {e}", flush=True)

    return frames, wav, valid_len


def synthesize_clip(record: dict) -> Tuple[torch.Tensor, np.ndarray, int]:
    """Deterministic synthetic A+V clip; label manifests in both color layout and tone."""
    T = int(record["n_ticks"])
    y = int(record["label"])
    idx = int(record.get("syn_index", 0))
    rng = np.random.default_rng(100003 + 97 * idx + 13 * y)
    frames = np.zeros((T, 3, 224, 224), dtype=np.float32)
    modality = str(record.get("syn_modality", "av"))
    video_cue = modality in ("av", "video")
    audio_cue = modality in ("av", "audio")
    if video_cue:
        vrng = rng
        base = np.array([0.82, 0.30, 0.18], dtype=np.float32) if y == 0 else np.array([0.16, 0.42, 0.86], dtype=np.float32)
        accent = np.array([1.0, 0.85, 0.25], dtype=np.float32) if y == 0 else np.array([0.20, 1.0, 0.80], dtype=np.float32)
        side_right = bool(y == 1)
    else:
        # modality control: label-independent random visual appearance
        vrng = np.random.default_rng(555003 + 97 * idx)
        base = vrng.uniform(0.25, 0.65, size=3).astype(np.float32)
        accent = vrng.uniform(0.45, 0.95, size=3).astype(np.float32)
        side_right = bool(vrng.integers(0, 2))
    for t in range(T):
        img = np.empty((3, 224, 224), dtype=np.float32)
        img[:] = base[:, None, None]
        if not side_right:
            img[:, 32:192, 18:108] = accent[:, None, None]
        else:
            img[:, 32:192, 116:206] = accent[:, None, None]
        shift = (t * 37 + idx * 11) % 224
        img[:, :, shift : min(224, shift + 14)] += 0.22
        img += vrng.normal(0.0, 0.07, size=img.shape).astype(np.float32)
        frames[t] = np.clip(img, 0.0, 1.0)

    sr = 16000
    n = T * (sr // 2)
    t_arr = np.arange(n, dtype=np.float32) / sr
    if audio_cue:
        arng = rng
        base_freq = 220.0 if y == 0 else 720.0
        mod_hz = 3.0 if y == 0 else 8.0
    else:
        # modality control: label-independent random tone
        arng = np.random.default_rng(777003 + 97 * idx)
        base_freq = float(arng.uniform(260.0, 680.0))
        mod_hz = float(arng.uniform(2.5, 9.0))
    freq = base_freq * float(1.0 + 0.03 * arng.standard_normal())
    wav = 0.35 * np.sin(2.0 * np.pi * freq * t_arr + arng.uniform(0, 2 * np.pi))
    wav *= 0.6 + 0.4 * np.sin(2.0 * np.pi * mod_hz * t_arr)
    wav += arng.normal(0.0, 0.06, size=n).astype(np.float32)
    wav = np.clip(wav, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(frames), wav, int(n)


# ---------------------------------------------------------------------------
# Text token layout
# ---------------------------------------------------------------------------
def tokenize_records(
    records: List[dict],
    tokenizer,
    max_w_per_tick: int,
    max_seq_len: int,
    n_sensory: int,
) -> None:
    """Attach per-tick text token ids to each record (in-place)."""
    for r in records:
        T = int(r["n_ticks"])
        text = str(r.get("text", "") or "").strip()
        ids = tokenizer.encode(text, add_special_tokens=False) if text else []
        # Ensure all T sensory ticks fit within max_seq_len, then fill text slots.
        base = T * (n_sensory + 1)
        text_budget = min(T * max_w_per_tick, max(0, max_seq_len - base))
        if len(ids) > text_budget:
            ids = ids[-text_budget:] if text_budget > 0 else []
        ticks: List[List[int]] = []
        p = 0
        for _ in range(T):
            if p < len(ids):
                take = ids[p : p + max_w_per_tick]
                p += len(take)
                ticks.append([int(x) for x in take])
            else:
                ticks.append([])
        r["tick_text"] = ticks


# ---------------------------------------------------------------------------
# Model loading + frozen feature extraction
# ---------------------------------------------------------------------------
def load_v12_model(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = resolve_model_config(ck)
    llm_name = mcfg["llm"]
    resampler_version = mcfg["vision_resampler"]
    model = MimirV12Live(
        hf_model_name=llm_name,
        grad_checkpoint=False,
        load_frozen_encoders=True,
        vision_resampler=resampler_version,
        audio_target_hz=mcfg["audio_target_hz"],
        vision_num_queries=mcfg["vision_num_queries"],
        vision_pool_mode=mcfg["vision_pool_mode"],
        modality_decoupled_norm=mcfg["modality_decoupled_norm"],
        modality_lora_rank=mcfg["modality_lora_rank"],
        modality_kv_lora_rank=mcfg.get("modality_kv_lora_rank", 0),
        audio_num_layers=mcfg.get("audio_num_layers", 1),
        audio_ml_target_mode=mcfg.get("audio_ml_target_mode", "l12"),
        audio_ml_sample_layers=mcfg.get("audio_ml_sample_layers", 3),
        audio_ml_recon_weight=mcfg.get("audio_ml_recon_weight", 0.0),
        audio_ml_residual_skip=mcfg.get("audio_ml_residual_skip", False),
        audio_skip_inject_layer=mcfg.get("audio_skip_inject_layer", -1),
    ).to(device)
    load_info = load_checkpoint_state_safe(
        model, ck.get("state", ck), ckpt_resampler_version=resampler_version
    )
    model.float()
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model.eval()
    print(
        f"[probe] ckpt={ckpt_path} step={ck.get('step') if isinstance(ck, dict) else None} "
        f"llm={llm_name} resampler={resampler_version} "
        f"loaded={load_info['loaded']} missing_required={load_info['missing_required_count']} "
        f"skipped_shape={load_info['skipped_shape_count']}",
        flush=True,
    )
    return model, ck, llm_name, resampler_version, load_info


def pack_and_extract_hidden(
    model: MimirV12Live,
    device: torch.device,
    v_patches_list: List[torch.Tensor],
    a_feats: torch.Tensor,
    tick_text_ids: List[List[List[int]]],
    ticks_per_clip: List[int],
    drop_v: List[bool],
    drop_a: List[bool],
    max_seq_len: int = 768,
    a_ml13: Optional[torch.Tensor] = None,
) -> Dict[str, np.ndarray]:
    """Exact replica of MimirV12Live.forward_batch packing + hidden-state pooling."""
    B = len(ticks_per_clip)
    D = model.d_model
    T_max = max(ticks_per_clip)

    # 1. Audio front-end (single-layer h48 or all-13-layer MLF).
    a_skip_flat = None
    if int(getattr(model, "audio_num_layers", 1)) > 1:
        raw_ml = a_ml13.to(device, non_blocking=True).float() if a_ml13 is not None else None
        if raw_ml is None:
            raise ValueError("multi-layer v14 model requires a_ml13 in pack_and_extract_hidden")
        a_in_all, a_skip_flat = model.audio_tokens_from_ml13(raw_ml, T_max)
    else:
        h48 = a_feats.to(device, non_blocking=True).float()
        a_in_all = model.audio_tokens_from_h48(h48, T_max)

    # 2. Vision front-end (frozen DINOv2 patches -> foveal resampler v1/v2).
    flat_patches = []
    v_slices: List[Optional[Tuple[int, int]]] = []
    offset = 0
    for bi in range(B):
        vp = v_patches_list[bi]
        if vp is not None and vp.shape[0] > 0 and ticks_per_clip[bi] > 0:
            n_f = min(vp.shape[0], ticks_per_clip[bi])
            flat_patches.append(vp[:n_f].to(device, non_blocking=True))
            v_slices.append((offset, offset + n_f))
            offset += n_f
        else:
            v_slices.append(None)
    if flat_patches:
        all_p = torch.cat(flat_patches, dim=0).float()
        v_in_flat, _ = model.vision_tokens_from_patches(all_p)
    else:
        v_in_flat = a_in_all.new_zeros((0, model.N_V, D))

    emb_layer = model.llm.get_input_embeddings()
    out_dtype = emb_layer.weight.dtype
    v_in_flat = v_in_flat.to(out_dtype)
    a_in_all = a_in_all.to(out_dtype)

    seq_lens: List[int] = []
    used_ticks_list: List[int] = []
    for bi in range(B):
        T = int(ticks_per_clip[bi])
        s = 0
        uT = 0
        for t in range(T):
            w_t = tick_text_ids[bi][t][: model.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
            need = model.N_SENSORY + 1 + len(w_t)
            if s + need > max_seq_len and uT > 0:
                break
            s += need
            uT += 1
        seq_lens.append(max(1, s))
        used_ticks_list.append(uT)

    S = max(seq_lens)
    x = torch.zeros(B, S, D, device=device, dtype=out_dtype)
    mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
    slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    valid_tok = torch.zeros(B, S, device=device, dtype=torch.bool)

    m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
    m_aud = model.mask_tokens[CH_AUDIO].to(out_dtype)
    bot_e = model.bot_token[0].to(out_dtype)
    skip_seq = (
        torch.zeros(B, S, D, device=device, dtype=out_dtype)
        if a_skip_flat is not None else None
    )

    bot_idxs: List[List[int]] = [[] for _ in range(B)]
    v_idxs: List[List[int]] = [[] for _ in range(B)]
    a_idxs: List[List[int]] = [[] for _ in range(B)]

    for bi in range(B):
        uT = used_ticks_list[bi]
        v_sl = v_slices[bi]
        has_v = (v_sl is not None) and (not drop_v[bi])
        has_a = not drop_a[bi]
        v_clip_in = v_in_flat[v_sl[0] : v_sl[1]] if v_sl is not None else None
        n_sens_here = min(int(ticks_per_clip[bi]), uT)
        pos = 0
        for t in range(uT):
            # 16 Vision slots
            if has_v and v_clip_in is not None and t < n_sens_here and t < v_clip_in.shape[0]:
                x[bi, pos : pos + model.N_V] = v_clip_in[t]
            else:
                x[bi, pos : pos + model.N_V] = m_vis
            mod_type[bi, pos : pos + model.N_V] = CH_VISION
            slot_ids[bi, pos : pos + model.N_V] = torch.arange(0, model.N_V, device=device)
            tick_ids[bi, pos : pos + model.N_V] = t
            valid_tok[bi, pos : pos + model.N_V] = True
            v_idxs[bi].extend(range(pos, pos + model.N_V))
            pos += model.N_V

            # N_A Audio slots
            if has_a and t < n_sens_here and t < a_in_all.shape[1]:
                x[bi, pos : pos + model.N_A] = a_in_all[bi, t]
                if skip_seq is not None:
                    skip_seq[bi, pos : pos + model.N_A] = a_skip_flat[bi, t].to(out_dtype)
            else:
                x[bi, pos : pos + model.N_A] = m_aud
            mod_type[bi, pos : pos + model.N_A] = CH_AUDIO
            slot_ids[bi, pos : pos + model.N_A] = torch.arange(
                model.N_V, model.N_SENSORY, device=device
            )
            tick_ids[bi, pos : pos + model.N_A] = t
            valid_tok[bi, pos : pos + model.N_A] = True
            a_idxs[bi].extend(range(pos, pos + model.N_A))
            pos += model.N_A

            # Text slots: BOT + W_t
            w_t = tick_text_ids[bi][t][: model.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
            n_w = 1 + len(w_t)
            x[bi, pos] = bot_e
            bot_idxs[bi].append(pos)
            if w_t:
                w_ten = torch.tensor(w_t, device=device, dtype=torch.long).clamp(0, model.vocab_size - 1)
                x[bi, pos + 1 : pos + n_w] = emb_layer(w_ten)
            mod_type[bi, pos : pos + n_w] = CH_TEXT
            slot_ids[bi, pos : pos + n_w] = torch.arange(n_w, device=device)
            tick_ids[bi, pos : pos + n_w] = t
            valid_tok[bi, pos : pos + n_w] = True
            pos += n_w

    is_w = mod_type == CH_TEXT
    sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, model.N_SENSORY - 1)].to(out_dtype)
    w_emb = model.w_subpos_emb[slot_ids.clamp(0, model.max_w_per_tick + 1)].to(out_dtype)
    x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
    x = model.apply_input_adapters(x, mod_type)

    allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
    neg_inf = torch.finfo(out_dtype).min
    attn_mask_4d = torch.where(
        allowed,
        torch.zeros(1, device=device, dtype=out_dtype),
        torch.tensor(neg_inf, device=device, dtype=out_dtype),
    )
    pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
    out = model.llm.model(
        inputs_embeds=x,
        attention_mask=attn_mask_4d,
        position_ids=pos_ids,
        use_cache=False,
        return_dict=True,
    )
    h = out.last_hidden_state.float()
    if skip_seq is not None:
        h = h + skip_seq.float()

    bot_mean = np.zeros((B, D), dtype=np.float32)
    bot_last = np.zeros((B, D), dtype=np.float32)
    v_mean = np.zeros((B, D), dtype=np.float32)
    a_mean = np.zeros((B, D), dtype=np.float32)
    for bi in range(B):
        hb = h[bi]
        bot_mean[bi] = hb[bot_idxs[bi]].mean(dim=0).cpu().numpy()
        last_idx = max(0, seq_lens[bi] - 1)
        bot_last[bi] = hb[last_idx].cpu().numpy()
        v_mean[bi] = hb[v_idxs[bi]].mean(dim=0).cpu().numpy()
        a_mean[bi] = hb[a_idxs[bi]].mean(dim=0).cpu().numpy()
    return {
        "bot_mean": bot_mean,
        "bot_last": bot_last,
        "v_mean": v_mean,
        "a_mean": a_mean,
    }


@torch.inference_mode()
def encode_batch(
    model: MimirV12Live,
    device: torch.device,
    frames: torch.Tensor,
    wavs: np.ndarray,
    valid_lens: Sequence[int],
    tick_text_ids: List[List[List[int]]],
    ticks_per_clip: List[int],
    max_seq_len: int = 768,
) -> Dict[str, np.ndarray]:
    """Extract raw DINOv2/WavLM baseline + Mimir hidden states for 3 ablations."""
    B, T = frames.shape[0], frames.shape[1]
    if any(int(t) != T for t in ticks_per_clip):
        raise ValueError("All clips in a batch must have identical tick count")

    # Frozen DINOv2 patches (mean CLS/register skipped -> 256 patches/frame).
    f_flat = frames.reshape(B * T, 3, 224, 224).to(device).float()
    f_norm = (f_flat - model.img_mean) / model.img_std
    dino_out = model.dino(pixel_values=f_norm).last_hidden_state.float()
    patches_flat = dino_out[:, 5:, :]  # [B*T, 256, 768]
    raw_dino = patches_flat.view(B, T, 256, 768).mean(dim=(1, 2)).cpu().numpy()
    patches_clip = patches_flat.view(B, T, 256, 768)

    # Frozen WavLM raw mean-pool + single/multi-layer features for Mimir audio front-end.
    wav_t = torch.from_numpy(wavs.astype(np.float32)).to(device)
    a_ml = None
    if int(getattr(model, "audio_num_layers", 1)) > 1:
        wout = model.wavlm(wav_t, output_hidden_states=True)
        h50 = wout.hidden_states[-1].float()
        a_ml = model.audio_ml13_from_hidden_states(wout.hidden_states, T)
    else:
        h50 = model.wavlm(wav_t).last_hidden_state.float()  # [B, T50, 768]
    T50 = h50.shape[1]
    raw_wavlm = np.zeros((B, 768), dtype=np.float32)
    for i in range(B):
        n_frames = max(1, min(T50, int(math.ceil(max(1, int(valid_lens[i])) / 320.0))))
        raw_wavlm[i] = h50[i, :n_frames].mean(dim=0).cpu().numpy()
    h48 = F.interpolate(
        h50.transpose(1, 2), size=T * 24, mode="linear", align_corners=False
    ).transpose(1, 2)  # [B, T*24, 768]

    v_list = [patches_clip[i] for i in range(B)]
    a_feats = h48
    ticks = [int(T)] * B
    n = B

    res_full = pack_and_extract_hidden(
        model, device, v_list, a_feats, tick_text_ids, ticks,
        drop_v=[False] * n, drop_a=[False] * n, max_seq_len=max_seq_len, a_ml13=a_ml,
    )
    res_blind = pack_and_extract_hidden(
        model, device, v_list, a_feats, tick_text_ids, ticks,
        drop_v=[True] * n, drop_a=[False] * n, max_seq_len=max_seq_len, a_ml13=a_ml,
    )
    res_deaf = pack_and_extract_hidden(
        model, device, v_list, a_feats, tick_text_ids, ticks,
        drop_v=[False] * n, drop_a=[True] * n, max_seq_len=max_seq_len, a_ml13=a_ml,
    )

    out: Dict[str, np.ndarray] = {"raw_dino": raw_dino, "raw_wavlm": raw_wavlm}
    for tag, res in (("full", res_full), ("blind", res_blind), ("deaf", res_deaf)):
        for k, v in res.items():
            out[f"{tag}_{k}"] = v
    return out


# ---------------------------------------------------------------------------
# Linear probing
# ---------------------------------------------------------------------------
class _ConstantClassifier:
    def __init__(self, label: int):
        self.label = int(label)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.label, dtype=np.int64)


def probe_features(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    C: float = 0.1,
    max_iter: int = 2000,
) -> dict:
    """GroupKFold OOF linear probe: StandardScaler + LogisticRegression."""
    n_groups = len(set(groups.tolist()))
    k = max(2, min(int(n_splits), n_groups))
    gkf = GroupKFold(n_splits=k)
    accs, f1s = [], []
    oof = np.full(len(y), -1, dtype=np.int64)
    for tr, va in gkf.split(X, y, groups):
        assert len(set(groups[tr].tolist()) & set(groups[va].tolist())) == 0
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xva = sc.transform(X[va])
        ytr = y[tr]
        if len(np.unique(ytr)) < 2:
            clf = _ConstantClassifier(int(ytr[0]))
            pr = clf.predict(Xva)
        else:
            clf = LogisticRegression(max_iter=max_iter, C=C)
            clf.fit(Xtr, ytr)
            pr = clf.predict(Xva)
        oof[va] = pr
        accs.append(accuracy_score(y[va], pr))
        f1s.append(f1_score(y[va], pr, average="macro", labels=[0, 1], zero_division=0))
    return {
        "n": int(len(y)),
        "n_groups": int(n_groups),
        "folds": int(k),
        "acc": round(100.0 * float(np.mean(accs)), 2),
        "acc_std": round(100.0 * float(np.std(accs)), 2),
        "macro_f1": round(100.0 * float(np.mean(f1s)), 2),
        "macro_f1_std": round(100.0 * float(np.std(f1s)), 2),
        "oof_acc": round(100.0 * float(accuracy_score(y, oof)), 2),
        "oof_macro_f1": round(
            100.0 * float(f1_score(y, oof, average="macro", labels=[0, 1], zero_division=0)), 2
        ),
        "per_fold_acc": [round(100.0 * float(a), 2) for a in accs],
        "per_fold_macro_f1": [round(100.0 * float(f), 2) for f in f1s],
    }


def _concat_blocks(blocks: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([b.astype(np.float32, copy=False) for b in blocks], axis=1)


def main():
    ap = argparse.ArgumentParser(description="Mimir v12 A+V affective linear probe (MUStARD)")
    ap.add_argument("--ckpt", default="checkpoints/v12_smollm2_360m_wave2_real_cache/step_06500_best.pt")
    ap.add_argument("--out-json", default="docs/results/v12_av_affect_probe.json")
    ap.add_argument("--mustard-dir", default="", help="Path to hanoi cached MUStARD dir or mmsd_raw_data.zip")
    ap.add_argument("--mustard-cache-dir", default="", help="Cache dir for annotations/zip/extracted clips")
    ap.add_argument("--allow-hf-download", action="store_true",
                    help="Allow downloading MichiganNLP/MUStARD even when --mustard-dir is given")
    ap.add_argument("--no-hf-download", action="store_true",
                    help="Disallow HF download of mmsd_raw_data.zip (annotations JSON may still download)")
    ap.add_argument("--synthetic", type=int, default=0,
                    help="Use N synthetic A+V clips instead of MUStARD (local smoke test)")
    ap.add_argument("--synthetic-ticks", type=int, default=4)
    ap.add_argument("--synthetic-modality", choices=["av", "audio", "video"], default="av",
                    help="Control modality cue for synthetic smoke tests (av/audio/video)")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all available clips")
    ap.add_argument("--max-ticks", type=int, default=20)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--text-mode", choices=["context_utterance", "utterance", "none"],
                    default="context_utterance")
    ap.add_argument("--logreg-c", type=float, default=0.1)
    ap.add_argument("--logreg-max-iter", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path(args.mustard_cache_dir) if args.mustard_cache_dir else (
        Path.home() / ".cache" / "mimir" / "mustard"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    mustard_dir: Optional[Path] = Path(args.mustard_dir).expanduser() if args.mustard_dir else None
    if mustard_dir is not None and not mustard_dir.exists():
        raise FileNotFoundError(
            f"--mustard-dir does not exist: {mustard_dir} (pass hanoi's cached MUStARD dir or omit to fetch HF)"
        )

    if args.synthetic > 0:
        records = build_synthetic_records(
            args.synthetic, args.seed, args.text_mode, args.max_ticks, args.synthetic_ticks,
            args.synthetic_modality,
        )
        dataset_name = "synthetic_av_clips"
    else:
        allow_hf = (not args.no_hf_download) and (
            mustard_dir is None or args.allow_hf_download
        )
        records = build_mustard_records(
            mustard_dir, cache_dir, allow_hf_download=allow_hf, max_samples=args.max_samples,
            seed=args.seed, text_mode=args.text_mode, max_ticks=args.max_ticks,
        )
        dataset_name = "MUStARD"

    model, ck, llm_name, resampler_version, load_info = load_v12_model(args.ckpt, device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(llm_name, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(llm_name)
    tokenize_records(records, tokenizer, model.max_w_per_tick, args.max_seq_len, model.N_SENSORY)

    n = len(records)
    d_model = model.d_model
    feat: Dict[str, np.ndarray] = {}

    buckets: Dict[int, List[int]] = {}
    for i, r in enumerate(records):
        buckets.setdefault(int(r["n_ticks"]), []).append(i)

    t_enc = time.time()
    done = 0
    Bsz = max(1, int(args.batch_size))
    for T in sorted(buckets):
        idxs = buckets[T]
        for j in range(0, len(idxs), Bsz):
            sub = idxs[j : j + Bsz]
            frames_list = []
            wav_list = []
            valid_lens = []
            tick_text_ids = []
            ticks_per_clip = []
            for i in sub:
                r = records[i]
                if r.get("synthetic"):
                    frames, wav, valid_len = synthesize_clip(r)
                else:
                    frames, wav, valid_len = decode_media_clip(str(r["clip_path"]), T)
                frames_list.append(frames)
                wav_list.append(wav)
                valid_lens.append(valid_len)
                tick_text_ids.append(r["tick_text"])
                ticks_per_clip.append(T)
            frames_batch = torch.stack(frames_list, dim=0)  # [B,T,3,224,224]
            wav_len = T * 8000
            wavs = np.zeros((len(sub), wav_len), dtype=np.float32)
            for k, w in enumerate(wav_list):
                m = min(wav_len, len(w))
                wavs[k, :m] = w[:m]
            res = encode_batch(
                model, device, frames_batch, wavs, valid_lens,
                tick_text_ids, ticks_per_clip, max_seq_len=args.max_seq_len,
            )
            for key, val in res.items():
                if key not in feat:
                    feat[key] = np.zeros((n,) + val.shape[1:], dtype=np.float32)
                feat[key][sub] = val
            done += len(sub)
        print(f"[probe] T={T} done={done}/{n} elapsed={time.time() - t_enc:.1f}s", flush=True)

    y = np.array([int(r["label"]) for r in records], dtype=np.int64)
    groups_show_speaker = np.array([str(r["group"]) for r in records])
    groups_speaker = np.array([str(r["speaker"]) for r in records])
    groups_show = np.array([str(r["show"]) for r in records])

    # Primary hidden-state features: BOT(mean+last) + active modality means.
    X_full = _concat_blocks([
        feat["full_bot_mean"], feat["full_bot_last"], feat["full_v_mean"], feat["full_a_mean"]
    ])
    X_blind = _concat_blocks([
        feat["blind_bot_mean"], feat["blind_bot_last"], feat["blind_a_mean"]
    ])
    X_deaf = _concat_blocks([
        feat["deaf_bot_mean"], feat["deaf_bot_last"], feat["deaf_v_mean"]
    ])
    X_raw = _concat_blocks([feat["raw_dino"], feat["raw_wavlm"]])

    feature_sets = {
        "full_av": X_full,
        "blind_a_only": X_blind,
        "deaf_v_only": X_deaf,
        "raw_dino_wavlm": X_raw,
    }
    diagnostic_sets = {
        "full_bot_only": _concat_blocks([feat["full_bot_mean"], feat["full_bot_last"]]),
        "full_va_only": _concat_blocks([feat["full_v_mean"], feat["full_a_mean"]]),
        "raw_dino_only": feat["raw_dino"],
        "raw_wavlm_only": feat["raw_wavlm"],
    }

    def run_protocol(group_arr: np.ndarray, n_splits: int) -> Dict[str, dict]:
        return {
            name: probe_features(
                X, y, group_arr, n_splits=n_splits, C=args.logreg_c, max_iter=args.logreg_max_iter
            )
            for name, X in feature_sets.items()
        }

    primary = run_protocol(groups_show_speaker, 5)
    speaker_protocol = run_protocol(groups_speaker, 5)
    show_protocol = run_protocol(groups_show, 5)
    diagnostics = {
        name: probe_features(
            X, y, groups_show_speaker, n_splits=5, C=args.logreg_c, max_iter=args.logreg_max_iter
        )
        for name, X in diagnostic_sets.items()
    }

    full_r = primary["full_av"]
    blind_r = primary["blind_a_only"]
    deaf_r = primary["deaf_v_only"]
    raw_r = primary["raw_dino_wavlm"]
    comparisons = {
        "full_vs_blind": {
            "acc_diff": round(full_r["acc"] - blind_r["acc"], 2),
            "macro_f1_diff": round(full_r["macro_f1"] - blind_r["macro_f1"], 2),
            "full_gt_blind_acc": bool(full_r["acc"] > blind_r["acc"]),
            "full_gt_blind_macro_f1": bool(full_r["macro_f1"] > blind_r["macro_f1"]),
        },
        "full_vs_deaf": {
            "acc_diff": round(full_r["acc"] - deaf_r["acc"], 2),
            "macro_f1_diff": round(full_r["macro_f1"] - deaf_r["macro_f1"], 2),
            "full_gt_deaf_acc": bool(full_r["acc"] > deaf_r["acc"]),
            "full_gt_deaf_macro_f1": bool(full_r["macro_f1"] > deaf_r["macro_f1"]),
        },
        "full_beats_both_by_macro_f1": bool(
            full_r["macro_f1"] > blind_r["macro_f1"] and full_r["macro_f1"] > deaf_r["macro_f1"]
        ),
        "full_beats_both_by_acc": bool(
            full_r["acc"] > blind_r["acc"] and full_r["acc"] > deaf_r["acc"]
        ),
    }

    out = {
        "probe": "v12_av_affect_linear_probe",
        "ckpt": args.ckpt,
        "step": ck.get("step") if isinstance(ck, dict) else None,
        "llm": llm_name,
        "resampler_version": resampler_version,
        "load_info": {
            "loaded": load_info["loaded"],
            "missing_required_count": load_info["missing_required_count"],
            "skipped_shape_count": load_info["skipped_shape_count"],
            "skipped_unexpected_count": load_info["skipped_unexpected_count"],
            "resampler_changed": load_info["resampler_changed"],
        },
        "device": str(device),
        "dataset": {
            "name": dataset_name,
            "n": int(n),
            "n_pos": int(y.sum()),
            "n_neg": int((1 - y).sum()),
            "n_groups_show_speaker": int(len(set(groups_show_speaker.tolist()))),
            "n_speakers": int(len(set(groups_speaker.tolist()))),
            "n_shows": int(len(set(groups_show.tolist()))),
            "n_ticks_distribution": {
                str(T): int(sum(1 for r in records if int(r["n_ticks"]) == T)) for T in sorted(buckets)
            },
            "text_mode": args.text_mode,
            "max_seq_len": args.max_seq_len,
            "batch_size": Bsz,
        },
        "protocol": {
            "primary": "5-fold GroupKFold grouped by show::speaker; no speaker/show-pair leakage across folds",
            "supplementary_speaker": "5-fold GroupKFold grouped by speaker",
            "supplementary_show": "show-disjoint GroupKFold grouped by show (k = min(5, n_shows))",
            "classifier": f"StandardScaler + LogisticRegression(max_iter={args.logreg_max_iter}, C={args.logreg_c})",
            "macro_f1_labels": [0, 1],
            "ablations": {
                "full_av": "A+V active",
                "blind_a_only": "V slots masked; feature = BOT + mean A",
                "deaf_v_only": "A slots masked; feature = BOT + mean V",
            },
            "feature_layout": {
                "mimir_bot": "concat(mean over BOT hidden states, last valid token hidden) = 2*D",
                "mimir_v": "mean over active V slot hidden states = D",
                "mimir_a": "mean over active A slot hidden states = D",
                "full_dim": int(X_full.shape[1]),
                "blind_dim": int(X_blind.shape[1]),
                "deaf_dim": int(X_deaf.shape[1]),
                "raw_dim": int(X_raw.shape[1]),
                "raw": "concat(frozen DINOv2 patch-mean over 256 patches & ticks [768], frozen WavLM L12 time-mean [768])",
            },
            "seed": args.seed,
        },
        "results": {
            "full_av": full_r,
            "blind_a_only": blind_r,
            "deaf_v_only": deaf_r,
            "raw_dino_wavlm": raw_r,
        },
        "comparisons": comparisons,
        "diagnostics_full_bot_va_raw": diagnostics,
        "supplementary_speaker_disjoint_5fold": speaker_protocol,
        "supplementary_show_disjoint": show_protocol,
        "elapsed_s": round(time.time() - t0, 1),
        "timings_s": {"encode": round(time.time() - t_enc, 1), "total": round(time.time() - t0, 1)},
    }
    if device.type == "cuda":
        out["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    print("\n=== Mimir v12 A+V Affective Linear Probe ===", flush=True)
    print(
        f"dataset={dataset_name} n={n} pos={int(y.sum())} neg={int((1 - y).sum())} "
        f"groups={len(set(groups_show_speaker.tolist()))} folds={full_r['folds']} "
        f"ckpt_step={out['step']} resampler={resampler_version}",
        flush=True,
    )
    header = "method".ljust(28) + "acc%".rjust(10) + "macroF1%".rjust(12) + "oof_acc%".rjust(12) + "oof_F1%".rjust(11)
    print(header, flush=True)
    for name, label in [
        ("full_av", "Full (A+V)"),
        ("blind_a_only", "Blind (A only, V masked)"),
        ("deaf_v_only", "Deaf (V only, A masked)"),
        ("raw_dino_wavlm", "Raw DINOv2+WavLM"),
    ]:
        r = primary[name]
        print(
            label.ljust(28)
            + f"{r['acc']:10.2f}{r['macro_f1']:12.2f}{r['oof_acc']:12.2f}{r['oof_macro_f1']:11.2f}",
            flush=True,
        )
    print(
        f"Full > Blind: acc {comparisons['full_vs_blind']['acc_diff']:+.2f} / "
        f"macro-F1 {comparisons['full_vs_blind']['macro_f1_diff']:+.2f} "
        f"({comparisons['full_vs_blind']['full_gt_blind_macro_f1']})",
        flush=True,
    )
    print(
        f"Full > Deaf : acc {comparisons['full_vs_deaf']['acc_diff']:+.2f} / "
        f"macro-F1 {comparisons['full_vs_deaf']['macro_f1_diff']:+.2f} "
        f"({comparisons['full_vs_deaf']['full_gt_deaf_macro_f1']})",
        flush=True,
    )
    print(
        f"FULL BEATS BOTH: by_acc={comparisons['full_beats_both_by_acc']} "
        f"by_macro_f1={comparisons['full_beats_both_by_macro_f1']}",
        flush=True,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(
        f"\n[SAVED] {out_path} in {out['elapsed_s']}s | peak_vram={out.get('peak_vram_gib')} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
