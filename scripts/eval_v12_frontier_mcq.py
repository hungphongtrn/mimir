#!/usr/bin/env python3
"""Mimir v12 Frontier Zero-Shot MCQ Evaluator (Daily-Omni + MMAU-Pro).

Zero-shot multiple-choice evaluation via log-likelihood option scoring (no
instruction SFT / no fine-tuning), comparing five conditions:
  - full_AV       : vision + audio available
  - blind_A_only  : audio only (vision slots masked)
  - deaf_V_only   : vision only (audio slots masked)
  - text_only     : no media ticks at all (question prompt only)
  - random_chance : uniform 1/N over options (baseline)

Supports auto-detecting the checkpoint's vision resampler version (v1 vs v2),
batched option scoring on consumer GPUs (RTX 3060 12 GB), and small,
deterministic, stratified n=200 subsets streamed from the official HF repos
(Daily-Omni 30s clips; MMAU-Pro <=30s audio MCQs) so local disk stays small.

Data prep is reproducible from pinned HF commit SHAs + seed and never stores
the full Daily-Omni tar or MMAU-Pro zip on disk.

Usage:
  .venv/bin/python scripts/eval_v12_frontier_mcq.py \
      --ckpt checkpoints/v12_smollm2_360m_wave2_real_cache/step_06500_best.pt \
      --out-json docs/results/v12_wave2_step6500_frontier_mcq.json
  # smoke / prep only:
  .venv/bin/python scripts/eval_v12_frontier_mcq.py --prepare-only --n-per-benchmark 4
"""
from __future__ import annotations

import os

# Public HF access only; never implicitly send a stored token.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import argparse
import io
import json
import math
import re
import struct
import sys
import tarfile
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf
import torch
import torch.nn.functional as F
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

# Pinned public revisions (2026-12-30) for reproducible subset reconstruction.
DAILY_REPO = "liarliar/Daily-Omni"
DAILY_REV = "bf5a6ee4c829510b7a14869e3104efeafc330b07"
MMAU_REPO = "gamma-lab-umd/MMAU-Pro"
MMAU_REV = "b8516c217464d53be36d6dc334fda3cd578ed103"

CONDITIONS = ["full_AV", "blind_A_only", "deaf_V_only", "text_only"]
COND_MODALITIES = {
    "full_AV": (True, True),
    "blind_A_only": (False, True),
    "deaf_V_only": (True, False),
    "text_only": (False, False),
}

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _amp_ctx(device: torch.device, precision: str):
    if precision == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext
    return nullcontext()


def _hf_metadata_path(repo_id: str, filename: str, revision: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision)


# ---------------------------------------------------------------------------
# Deterministic stratified sampling
# ---------------------------------------------------------------------------

def _stratified_sample_indices(strata: Dict[str, List[int]], n: int, seed: int) -> Tuple[Dict[str, List[int]], Dict[str, int]]:
    """Proportional allocation (largest remainder) + deterministic RNG sampling."""
    keys = sorted(strata)
    total = sum(len(v) for v in strata.values())
    n = min(int(n), total)
    alloc = {k: int(n * len(strata[k]) / total) for k in keys}
    rem = n - sum(alloc.values())
    frac_sorted = sorted(keys, key=lambda k: (-(n * len(strata[k]) / total - alloc[k]), k))
    for k in frac_sorted[:rem]:
        alloc[k] += 1

    rng = np.random.default_rng(seed)
    picked: Dict[str, List[int]] = {}
    for k in keys:
        idxs = np.array(sorted(strata[k]), dtype=np.int64)
        if alloc[k] == 0:
            picked[k] = []
            continue
        chosen = rng.choice(len(idxs), size=alloc[k], replace=False)
        picked[k] = sorted(int(idxs[i]) for i in chosen)
    return picked, alloc


def _strip_option_prefix(s: str) -> str:
    return re.sub(r"^[A-Z]\.\s*", "", str(s).strip()).strip()


# ---------------------------------------------------------------------------
# Daily-Omni subset + streamed tar extraction
# ---------------------------------------------------------------------------

def _select_daily_subset(qa: List[dict], n: int, seed: int, max_seconds: int) -> dict:
    eligible = []
    for idx, row in enumerate(qa):
        dur_s = str(row.get("video_duration", ""))
        m = re.match(r"(\d+)s", dur_s)
        if not m or int(m.group(1)) > max_seconds:
            continue
        choices = row.get("Choice") or []
        ans = str(row.get("Answer", "")).strip().upper()
        if len(choices) != 4 or ans not in ("A", "B", "C", "D"):
            continue
        clean_choices = [_strip_option_prefix(c) for c in choices]
        if not all(clean_choices):
            continue
        eligible.append(idx)
    if not eligible:
        raise RuntimeError("No eligible Daily-Omni items found under the requested filters")

    strata: Dict[str, List[int]] = defaultdict(list)
    for idx in eligible:
        strata[str(qa[idx].get("Type", "unknown"))].append(idx)
    picked, alloc = _stratified_sample_indices(strata, n, seed)

    items = []
    for key in sorted(picked):
        for idx in picked[key]:
            row = qa[idx]
            ans = str(row["Answer"]).strip().upper()
            items.append({
                "id": f"daily:{idx}",
                "idx": int(idx),
                "video_id": str(row["video_id"]),
                "stratum": str(row.get("Type", "unknown")),
                "video_duration": str(row.get("video_duration", "")),
                "question": str(row["Question"]),
                "choices": [_strip_option_prefix(c) for c in row["Choice"]],
                "answer_letter": ans,
                "gold_index": ord(ans) - ord("A"),
            })
    return {
        "benchmark": "Daily-Omni",
        "repo": DAILY_REPO,
        "revision": DAILY_REV,
        "modalities": "video+audio",
        "seed": int(seed),
        "n_requested": int(n),
        "n_selected": len(items),
        "filters": {
            "video_duration_max_s": int(max_seconds),
            "exactly_4_choices": True,
            "answer_in_ABCD": True,
            "source_split": "qa.json (official full 1,197-question set)",
        },
        "strata_key": "Type",
        "strata_allocation": alloc,
        "eligible_pool": len(eligible),
        "unique_videos": len(set(it["video_id"] for it in items)),
        "item_indices": [it["idx"] for it in items],
        "items": items,
    }


def _daily_tar_stream_extract(url: str, missing_vids: List[str], media_root: Path) -> None:
    wanted = set()
    for vid in missing_vids:
        wanted.add(f"Videos/{vid}/{vid}_audio.wav")
        wanted.add(f"Videos/{vid}/{vid}_video.mp4")
    if not wanted:
        return
    _log(f"[Daily-Omni prep] streaming Videos.tar (3.9 GB) to extract {len(missing_vids)} videos / {len(wanted)} files; no tar written to disk")
    session = requests.Session()
    r = session.get(url, stream=True, timeout=(30, 300))
    r.raise_for_status()

    class CountingReader:
        def __init__(self, raw):
            self.raw = raw
            self.n = 0
            self.next_log = 256 * 1024 * 1024

        def read(self, size=-1):
            b = self.raw.read(size)
            self.n += len(b)
            if self.n >= self.next_log:
                _log(f"[Daily-Omni prep] streamed {self.n / 1e9:.2f} GB")
                self.next_log += 256 * 1024 * 1024
            return b

    reader = CountingReader(r.raw)
    got = 0
    try:
        with tarfile.open(fileobj=reader, mode="r|") as tf:
            for member in tf:
                if member.name not in wanted or not member.isfile():
                    continue
                vid = Path(member.name).parts[1]
                fname = Path(member.name).name
                dst_dir = media_root / vid
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / fname
                if dst.exists() and dst.stat().st_size == member.size:
                    got += 1
                    continue
                tmp = dst.with_suffix(dst.suffix + ".tmp")
                src = tf.extractfile(member)
                if src is None:
                    continue
                with open(tmp, "wb") as f:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                tmp.replace(dst)
                got += 1
                if got % 20 == 0 or got == len(wanted):
                    _log(f"[Daily-Omni prep] extracted {got}/{len(wanted)} selected media files")
    finally:
        r.close()
    if got < len(wanted):
        raise RuntimeError(f"Daily-Omni tar stream extracted {got}/{len(wanted)} expected files")


def prepare_daily(data_dir: Path, n: int, seed: int, max_seconds: int) -> dict:
    meta_path = _hf_metadata_path(DAILY_REPO, "qa.json", DAILY_REV)
    with open(meta_path, "r", encoding="utf-8") as f:
        qa = json.load(f)
    subset = _select_daily_subset(qa, n, seed, max_seconds)
    daily_dir = data_dir / "daily_omni"
    daily_dir.mkdir(parents=True, exist_ok=True)
    with open(daily_dir / "subset.json", "w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2)
    media_root = daily_dir / "media"
    missing = []
    for vid in sorted(set(it["video_id"] for it in subset["items"])):
        vdir = media_root / vid
        if not ((vdir / f"{vid}_audio.wav").exists() and (vdir / f"{vid}_video.mp4").exists()):
            missing.append(vid)
    if missing:
        url = f"https://huggingface.co/datasets/{DAILY_REPO}/resolve/{DAILY_REV}/Videos.tar"
        _daily_tar_stream_extract(url, missing, media_root)
    for it in subset["items"]:
        vid = it["video_id"]
        it["audio_path"] = str(media_root / vid / f"{vid}_audio.wav")
        it["video_path"] = str(media_root / vid / f"{vid}_video.mp4")
    with open(daily_dir / "subset.json", "w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2)
    _log(f"[Daily-Omni prep] ready n={subset['n_selected']} items / {subset['unique_videos']} videos (seed={seed})")
    return subset


# ---------------------------------------------------------------------------
# Minimal remote ZIP reader (HTTP Range) for MMAU-Pro data.zip (47.5 GB)
# ---------------------------------------------------------------------------

class RemoteZipIndex:
    """Read only the ZIP central directory + selected members via HTTP Range."""

    def __init__(self, url: str, timeout: int = 120):
        self.url = url
        self.timeout = timeout
        self.session = requests.Session()
        r = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=timeout)
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        if "/" not in cr:
            raise RuntimeError(f"Range requests not supported for {url}: {r.status_code} {cr!r}")
        self.size = int(cr.split("/")[-1])

        tail_start = max(0, self.size - 131072)
        tail = self._get_range(tail_start, self.size - 1)
        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos < 0:
            raise RuntimeError("ZIP EOCD not found")
        (
            _sig, _disk, _cd_disk, _n_disk, n_total, cd_size, cd_offset, _clen
        ) = struct.unpack_from("<4sHHHHIIH", tail, eocd_pos)
        if n_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
            loc_pos = tail.rfind(b"PK\x06\x07")
            if loc_pos < 0:
                raise RuntimeError("ZIP64 locator not found")
            _lsig, _zdisk, zoff, _ndisks = struct.unpack_from("<4sIQI", tail, loc_pos)
            z = self._get_range(zoff, zoff + 55)
            (
                _zsig, _zsize, _vmade, _vneed, _zdiskno, _zcddisk,
                _zn_disk, _zn_total, cd_size, cd_offset,
            ) = struct.unpack_from("<4sQHHIIQQQQ", z, 0)
        cd = self._get_range(cd_offset, cd_offset + cd_size - 1)
        self.entries: Dict[str, dict] = {}
        p = 0
        while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
            (
                _sig, _ver_made, _ver_need, flags, method, _mt, _md, crc,
                csize, usize, fnlen, extralen, commentlen, disk_start,
                _int_attr, _ext_attr, rel_off,
            ) = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd, p)
            name = cd[p + 46 : p + 46 + fnlen].decode("utf-8", errors="replace")
            extra = cd[p + 46 + fnlen : p + 46 + fnlen + extralen]
            if usize == 0xFFFFFFFF or csize == 0xFFFFFFFF or rel_off == 0xFFFFFFFF or disk_start == 0xFFFF:
                q = 0
                while q + 4 <= len(extra):
                    fid, fsz = struct.unpack_from("<HH", extra, q)
                    q += 4
                    if fid == 0x0001:
                        zp = q
                        if usize == 0xFFFFFFFF:
                            usize = struct.unpack_from("<Q", extra, zp)[0]; zp += 8
                        if csize == 0xFFFFFFFF:
                            csize = struct.unpack_from("<Q", extra, zp)[0]; zp += 8
                        if rel_off == 0xFFFFFFFF:
                            rel_off = struct.unpack_from("<Q", extra, zp)[0]; zp += 8
                        if disk_start == 0xFFFF:
                            disk_start = struct.unpack_from("<I", extra, zp)[0]; zp += 4
                        break
                    q += fsz
            self.entries[name] = {
                "filename": name,
                "method": int(method),
                "crc": int(crc),
                "compress_size": int(csize),
                "file_size": int(usize),
                "header_offset": int(rel_off),
            }
            p += 46 + fnlen + extralen + commentlen
        if not self.entries:
            raise RuntimeError("Remote ZIP central directory parsed zero entries")

    def _get_range(self, start: int, end: int, retries: int = 3) -> bytes:
        if end < start:
            return b""
        headers = {"Range": f"bytes={start}-{end}"}
        last_err = None
        for attempt in range(retries):
            try:
                r = self.session.get(self.url, headers=headers, timeout=self.timeout)
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                data = r.content
                if len(data) != (end - start + 1):
                    # Some CDNs may return the full object on 200; slice if needed.
                    if r.status_code == 200 and len(data) > end:
                        data = data[start : end + 1]
                    elif len(data) < (end - start + 1):
                        raise RuntimeError(f"short range read {len(data)} < {end - start + 1}")
                return data
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"Range GET failed for {start}-{end}: {last_err}")

    def fetch_member(self, name: str) -> bytes:
        info = self.entries[name]
        ho = info["header_offset"]
        lh = self._get_range(ho, ho + 29)
        _sig, _ver, _flags, _method, _mt, _md, _crc, _cs, _us, fnlen, extralen = struct.unpack_from(
            "<4sHHHHHIIIHH", lh, 0
        )
        data_start = ho + 30 + fnlen + extralen
        data_end = data_start + info["compress_size"] - 1
        comp = self._get_range(data_start, data_end)
        if info["method"] == 0:
            raw = comp
        elif info["method"] == 8:
            raw = zlib.decompress(comp, -15)
        else:
            raise RuntimeError(f"Unsupported ZIP method {info['method']} for {name}")
        if len(raw) != info["file_size"]:
            raise RuntimeError(f"ZIP size mismatch for {name}: {len(raw)} != {info['file_size']}")
        if (zlib.crc32(raw) & 0xFFFFFFFF) != info["crc"]:
            raise RuntimeError(f"ZIP CRC mismatch for {name}")
        return raw


def _select_mmau_subset(df, zip_idx: RemoteZipIndex, n: int, seed: int, max_seconds: int) -> dict:
    def as_list(x):
        if x is None:
            return []
        if isinstance(x, (list, tuple, np.ndarray)):
            return list(x)
        return [x]

    max_bytes = int(max_seconds) * 32000
    eligible_rows = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        choices = [str(c).strip() for c in as_list(row["choices"])]
        ans = str(row["answer"]).strip()
        if len(choices) != 4 or not ans:
            continue
        matches = [j for j, c in enumerate(choices) if c == ans]
        if len(matches) != 1:
            continue
        aps = [str(p) for p in as_list(row["audio_path"])]
        if not aps or any(p not in zip_idx.entries for p in aps):
            continue
        total_bytes = sum(zip_idx.entries[p]["file_size"] for p in aps)
        # WAV header overhead: 44 bytes/file + tiny slack.
        if total_bytes > max_bytes + 44 * len(aps) + 256:
            continue
        eligible_rows.append({
            "idx": idx,
            "id": str(row["id"]),
            "category": str(row.get("category", "unknown")),
            "length_type": str(row.get("length_type", "")),
            "question": str(row["question"]),
            "choices": choices,
            "gold_index": int(matches[0]),
            "audio_paths": aps,
            "raw_bytes": int(total_bytes),
            "est_duration_s": round(max(0.0, (total_bytes - 44 * len(aps)) / 32000.0), 3),
        })
    if not eligible_rows:
        raise RuntimeError("No eligible MMAU-Pro items found under the requested filters")

    strata: Dict[str, List[int]] = defaultdict(list)
    for j, item in enumerate(eligible_rows):
        strata[item["category"]].append(j)
    picked, alloc = _stratified_sample_indices(strata, n, seed)
    items = []
    for key in sorted(picked):
        for j in picked[key]:
            items.append(eligible_rows[j])

    return {
        "benchmark": "MMAU-Pro",
        "repo": MMAU_REPO,
        "revision": MMAU_REV,
        "modalities": "audio-only",
        "seed": int(seed),
        "n_requested": int(n),
        "n_selected": len(items),
        "filters": {
            "max_total_audio_duration_s": int(max_seconds),
            "exactly_4_choices": True,
            "answer_exactly_matches_one_choice": True,
            "source_split": "test.parquet (official 5,305-question set)",
        },
        "strata_key": "category",
        "strata_allocation": alloc,
        "eligible_pool": len(eligible_rows),
        "unique_audio_files": len(set(p for it in items for p in it["audio_paths"])),
        "item_ids": [it["id"] for it in items],
        "items": items,
    }


def prepare_mmau(data_dir: Path, n: int, seed: int, max_seconds: int) -> dict:
    meta_path = _hf_metadata_path(MMAU_REPO, "test.parquet", MMAU_REV)
    import pandas as pd
    df = pd.read_parquet(meta_path)
    zip_url = f"https://huggingface.co/datasets/{MMAU_REPO}/resolve/{MMAU_REV}/data.zip"
    _log("[MMAU-Pro prep] reading remote zip central directory via HTTP Range")
    zip_idx = RemoteZipIndex(zip_url)
    subset = _select_mmau_subset(df, zip_idx, n, seed, max_seconds)
    out_dir = data_dir / "mmau_pro"
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "subset.json", "w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2)

    unique_paths = sorted(set(p for it in subset["items"] for p in it["audio_paths"]))
    todo = []
    for zp in unique_paths:
        dst = audio_dir / Path(zp).name
        if not dst.exists() or dst.stat().st_size == 0:
            todo.append((zp, dst))
    if todo:
        _log(f"[MMAU-Pro prep] fetching {len(todo)} selected WAVs from remote data.zip (no zip saved)")
        for k, (zp, dst) in enumerate(todo, 1):
            raw = zip_idx.fetch_member(zp)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(raw)
            tmp.replace(dst)
            if k % 25 == 0 or k == len(todo):
                _log(f"[MMAU-Pro prep] fetched {k}/{len(todo)} WAVs")

    for it in subset["items"]:
        it["audio_local_paths"] = [str(audio_dir / Path(p).name) for p in it["audio_paths"]]
    with open(out_dir / "subset.json", "w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2)
    tot_mb = sum(dst.stat().st_size for _, dst in todo) / 1e6 if todo else 0.0
    _log(f"[MMAU-Pro prep] ready n={subset['n_selected']} items (seed={seed}); fetched {tot_mb:.1f} MB")
    return subset


# ---------------------------------------------------------------------------
# Media decoding
# ---------------------------------------------------------------------------

def _decode_audio_16k(data_or_path, T: int) -> np.ndarray:
    n_target = int(T * 8000)
    if isinstance(data_or_path, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(data_or_path), dtype="float32")
    else:
        arr, sr = sf.read(str(data_or_path), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        arr = F.interpolate(t, size=max(1, int(round(len(arr) * 16000.0 / sr))), mode="linear", align_corners=False).squeeze(0).squeeze(0).numpy()
    if len(arr) < n_target:
        arr = np.pad(arr, (0, n_target - len(arr)))
    return arr[:n_target].astype(np.float32, copy=False)


def _decode_video_2hz(video_path: str, T: int) -> torch.Tensor:
    """Decode T frames at 2 Hz (targets at 0, 0.5, ..., (T-1)*0.5 s), RGB 224x224."""
    import av
    frames_u8 = np.zeros((T, 224, 224, 3), dtype=np.uint8)
    targets = [i * 0.5 for i in range(T)]
    ti = 0
    last_img = None
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise RuntimeError(f"No video stream in {video_path}")
        vstream = container.streams.video[0]
        try:
            vstream.thread_type = "AUTO"
        except Exception:
            pass
        for frame in container.decode(vstream):
            ft = frame.time
            if ft is None:
                continue
            ft = float(ft)
            if ti >= T:
                break
            if ft + 1e-6 < targets[ti]:
                continue
            img = frame.reformat(width=224, height=224, format="rgb24").to_ndarray()
            last_img = img
            while ti < T and ft + 1e-6 >= targets[ti]:
                frames_u8[ti] = img
                ti += 1
    if ti == 0:
        raise RuntimeError(f"Failed to decode any frames from {video_path}")
    if ti < T and last_img is not None:
        frames_u8[ti:] = last_img
    return torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 255.0


def _load_media_for_item(bench_key: str, group_items: List[dict], max_seconds: int) -> dict:
    """Decode media once for a group sharing the same media key."""
    item = group_items[0]
    if bench_key == "daily":
        vid = item["video_id"]
        audio_path = item["audio_path"]
        video_path = item["video_path"]
        info = sf.info(audio_path)
        dur_s = float(info.frames) / float(info.samplerate)
        T = max(2, min(int(max_seconds) * 2, int(math.ceil(dur_s * 2.0))))
        wav = _decode_audio_16k(audio_path, T)
        frames = _decode_video_2hz(video_path, T)
        return {"T": T, "wav": wav, "frames": frames, "has_vision": True, "has_audio": True}
    else:
        paths = item["audio_local_paths"]
        chunks = []
        for k, p in enumerate(paths):
            arr, sr = sf.read(str(p), dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            if sr != 16000:
                t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
                arr = F.interpolate(t, size=max(1, int(round(len(arr) * 16000.0 / sr))), mode="linear", align_corners=False).squeeze(0).squeeze(0).numpy()
            if k > 0:
                chunks.append(np.zeros(4000, dtype=np.float32))  # 0.25s separator
            chunks.append(arr.astype(np.float32, copy=False))
        wav = np.concatenate(chunks) if chunks else np.zeros(16000, dtype=np.float32)
        dur_s = len(wav) / 16000.0
        T = max(2, min(int(max_seconds) * 2, int(math.ceil(dur_s * 2.0))))
        wav = _pad_or_trim_audio(wav, T)
        return {"T": T, "wav": wav, "frames": None, "has_vision": False, "has_audio": True}


def _pad_or_trim_audio(arr: np.ndarray, T: int) -> np.ndarray:
    n_target = int(T * 8000)
    if len(arr) < n_target:
        arr = np.pad(arr, (0, n_target - len(arr)))
    return arr[:n_target].astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Media encoding -> model input tokens
# ---------------------------------------------------------------------------

@torch.inference_mode()
def encode_media_tokens(model: MimirV12Live, media: dict, device: torch.device, precision: str) -> dict:
    T = int(media["T"])
    D = model.d_model
    out = {"T": T, "v_tokens": None, "a_tokens": None, "a_skip": None, "has_vision": bool(media.get("has_vision")), "has_audio": bool(media.get("has_audio"))}

    if media.get("frames") is not None:
        frames = media["frames"].to(device)
        x = (frames.float() - model.img_mean) / model.img_std
        with _amp_ctx(device, precision):
            if precision == "bf16":
                patches = model.dino(pixel_values=x.to(torch.bfloat16)).last_hidden_state[:, 5:, :]
            else:
                patches = model.dino(pixel_values=x).last_hidden_state[:, 5:, :]
            v_tokens, _ = model.vision_tokens_from_patches(patches.float())  # [T, N_V, D]
        out["v_tokens"] = v_tokens.float()

    if media.get("wav") is not None:
        wav_np = media["wav"]
        wav_t = torch.from_numpy(wav_np).unsqueeze(0).to(device)
        if int(getattr(model, "audio_num_layers", 1)) > 1:
            with _amp_ctx(device, precision):
                wout = model.wavlm(wav_t, output_hidden_states=True)
            a_ml = model.audio_ml13_from_hidden_states(wout.hidden_states, T)
            a_tok_b, a_skip_b = model.audio_tokens_from_ml13(a_ml, T)
            out["a_tokens"] = a_tok_b[0].float()
            if a_skip_b is not None:
                out["a_skip"] = a_skip_b[0].float()
        else:
            with _amp_ctx(device, precision):
                if precision == "bf16":
                    h50 = model.wavlm(wav_t).last_hidden_state
                else:
                    h50 = model.wavlm(wav_t).last_hidden_state.float()
                h48 = F.interpolate(h50.float().transpose(1, 2), size=T * 24, mode="linear", align_corners=False).transpose(1, 2)
                a_in = model.audio_tokens_from_h48(h48, T)[0]
            out["a_tokens"] = a_in.float()
    return out


# ---------------------------------------------------------------------------
# Prompt / candidate packing + batched log-likelihood option scoring
# ---------------------------------------------------------------------------

def _chunk_ids(ids: List[int], k: int) -> List[List[int]]:
    if not ids:
        return [[]]
    return [ids[i : i + k] for i in range(0, len(ids), k)]


def _build_rows_for_condition(
    tok,
    items: List[dict],
    media_tokens: Optional[dict],
    condition: str,
    max_w_per_tick: int,
) -> Tuple[List[dict], int]:
    """Build (rows, T_media) for all item/option pairs under one condition."""
    allow_v, allow_a = COND_MODALITIES[condition]
    has_v = bool(media_tokens and allow_v and media_tokens.get("v_tokens") is not None)
    has_a = bool(media_tokens and allow_a and media_tokens.get("a_tokens") is not None)
    T_media = int(media_tokens["T"]) if (has_v or has_a) and media_tokens is not None else 0
    rows = []
    for it in items:
        prompt = PROMPT_TEMPLATE.format(question=it["question"].strip())
        prompt_ids = tok.encode(prompt, add_special_tokens=False)
        prompt_chunks = _chunk_ids(prompt_ids, max_w_per_tick)
        for oi, choice in enumerate(it["choices"]):
            cand_ids = tok.encode(" " + choice.strip(), add_special_tokens=False)
            cand_chunks = _chunk_ids(cand_ids, max_w_per_tick)
            rows.append({
                "item": it,
                "option_index": oi,
                "prompt_chunks": prompt_chunks,
                "cand_chunks": cand_chunks,
                "n_prompt_ticks": len(prompt_chunks),
            })
    return rows, T_media


@torch.inference_mode()
def score_rows_batch(
    model: MimirV12Live,
    rows: List[dict],
    media_tokens: Optional[dict],
    condition: str,
    T_media: int,
    eot_id: int,
    device: torch.device,
    precision: str,
) -> List[Tuple[float, float, int]]:
    """One batched forward for option rows; returns (sum_logp, mean_logp, n_scored_tokens)."""
    B = len(rows)
    emb_layer = model.llm.get_input_embeddings()
    out_dtype = emb_layer.weight.dtype
    N_V, N_A, N_SENSORY = model.N_V, model.N_A, model.N_SENSORY
    D = model.d_model

    allow_v, allow_a = COND_MODALITIES[condition]
    use_v = bool(allow_v and media_tokens and media_tokens.get("v_tokens") is not None)
    use_a = bool(allow_a and media_tokens and media_tokens.get("a_tokens") is not None)
    v_tokens = media_tokens["v_tokens"] if use_v else None
    a_tokens = media_tokens["a_tokens"] if use_a else None
    a_skip = media_tokens.get("a_skip") if use_a else None
    if T_media == 0:
        use_v = use_a = False
        a_skip = None

    # Compute per-row sequence lengths.
    seq_lens = []
    for r in rows:
        ticks_text = r["prompt_chunks"] + r["cand_chunks"]
        T_total = T_media + len(ticks_text)
        S_i = T_total * (N_SENSORY + 1) + sum(len(c) for c in ticks_text)
        seq_lens.append(S_i)
    S = max(seq_lens)
    if S > 4096:
        _log(f"[warn] sequence length S={S} > 4096 (context risk); item={rows[0]['item']['id']}")

    x = torch.zeros(B, S, D, device=device, dtype=out_dtype)
    mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
    slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    valid_tok = torch.zeros(B, S, device=device, dtype=torch.bool)
    tgt_w_ids = torch.full((B, S), -100, device=device, dtype=torch.long)
    score_mask = torch.zeros(B, S, device=device, dtype=torch.bool)
    skip_seq = torch.zeros(B, S, D, device=device, dtype=out_dtype) if a_skip is not None else None

    m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
    m_aud = model.mask_tokens[CH_AUDIO].to(out_dtype)
    bot_e = model.bot_token[0].to(out_dtype)

    for bi, r in enumerate(rows):
        prompt_chunks = r["prompt_chunks"]
        cand_chunks = r["cand_chunks"]
        text_chunks = prompt_chunks + cand_chunks
        n_prompt = len(prompt_chunks)
        T_total = T_media + len(text_chunks)
        pos = 0
        for t in range(T_total):
            # Vision slots
            if t < T_media and use_v:
                x[bi, pos : pos + N_V] = v_tokens[t].to(device=device, dtype=out_dtype)
            else:
                x[bi, pos : pos + N_V] = m_vis
            mod_type[bi, pos : pos + N_V] = CH_VISION
            slot_ids[bi, pos : pos + N_V] = torch.arange(0, N_V, device=device)
            tick_ids[bi, pos : pos + N_V] = t
            valid_tok[bi, pos : pos + N_V] = True
            pos += N_V
            # Audio slots
            if t < T_media and use_a:
                x[bi, pos : pos + N_A] = a_tokens[t].to(device=device, dtype=out_dtype)
                if skip_seq is not None and t < a_skip.shape[0]:
                    skip_seq[bi, pos : pos + N_A] = a_skip[t].to(device=device, dtype=out_dtype)
            else:
                x[bi, pos : pos + N_A] = m_aud
            mod_type[bi, pos : pos + N_A] = CH_AUDIO
            slot_ids[bi, pos : pos + N_A] = torch.arange(N_V, N_SENSORY, device=device)
            tick_ids[bi, pos : pos + N_A] = t
            valid_tok[bi, pos : pos + N_A] = True
            pos += N_A
            # Text slots: BOT + up to max_w tokens
            if t < T_media:
                w_t: List[int] = []
                is_cand_tick = False
            else:
                k = t - T_media
                w_t = text_chunks[k]
                is_cand_tick = k >= n_prompt
            n_w = 1 + len(w_t)
            x[bi, pos] = bot_e
            if w_t:
                x[bi, pos + 1 : pos + n_w] = emb_layer(
                    torch.tensor(w_t, device=device, dtype=torch.long)
                )
            mod_type[bi, pos : pos + n_w] = CH_TEXT
            slot_ids[bi, pos : pos + n_w] = torch.arange(0, n_w, device=device)
            tick_ids[bi, pos : pos + n_w] = t
            valid_tok[bi, pos : pos + n_w] = True
            if is_cand_tick:
                tgt_w_ids[bi, pos : pos + n_w] = torch.tensor(
                    list(w_t) + [eot_id], device=device, dtype=torch.long
                )
                score_mask[bi, pos : pos + n_w] = True
            pos += n_w
        assert pos == seq_lens[bi], (pos, seq_lens[bi])

    # Add slot / sub-position embeddings exactly as in forward_batch.
    is_w = mod_type == CH_TEXT
    sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, N_SENSORY - 1)].to(out_dtype)
    w_emb = model.w_subpos_emb[slot_ids.clamp(0, model.max_w_per_tick + 1)].to(out_dtype)
    x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
    x = model.apply_input_adapters(x, mod_type)

    allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
    neg_inf = torch.finfo(out_dtype).min
    attn_mask_4d = torch.where(
        allowed,
        torch.zeros((), device=device, dtype=out_dtype),
        torch.tensor(neg_inf, device=device, dtype=out_dtype),
    )
    pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)

    with _amp_ctx(device, precision):
        h = model.llm.model(
            inputs_embeds=x,
            attention_mask=attn_mask_4d,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        if skip_seq is not None:
            h = h + skip_seq

    out_scores: List[Tuple[float, float, int]] = []
    for bi in range(B):
        mask = score_mask[bi]
        cnt = int(mask.sum().item())
        if cnt == 0:
            out_scores.append((0.0, 0.0, 0))
            continue
        logits = model.decode_lm_logits(h[bi][mask]).float()
        tgt = tgt_w_ids[bi][mask]
        nll = float(F.cross_entropy(logits, tgt, reduction="sum").item())
        sum_lp = -nll
        mean_lp = -nll / float(cnt)
        out_scores.append((sum_lp, mean_lp, cnt))
    return out_scores


def score_rows_resilient(
    model, rows, media_tokens, condition, T_media, eot_id, device, precision, batch_size
):
    """Score rows in chunks with automatic OOM batch-split fallback."""
    results: List[Optional[Tuple[float, float, int]]] = [None] * len(rows)

    def run_range(start: int, end: int) -> None:
        if start >= end:
            return
        sub = rows[start:end]
        try:
            sc = score_rows_batch(model, sub, media_tokens, condition, T_media, eot_id, device, precision)
            for k, s in enumerate(sc):
                results[start + k] = s
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower() and not isinstance(e, torch.cuda.OutOfMemoryError):
                raise
            torch.cuda.empty_cache()
            if end - start == 1:
                raise
            _log(f"[warn] CUDA OOM at batch={end - start}; splitting")
            mid = start + max(1, (end - start) // 2)
            run_range(start, mid)
            run_range(mid, end)
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for start in range(0, len(rows), batch_size):
        run_range(start, min(len(rows), start + batch_size))
    return results  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Benchmark evaluation loop
# ---------------------------------------------------------------------------

def _init_condition_stats() -> dict:
    return {c: {"n": 0, "correct_mean": 0, "correct_sum": 0, "nll_chosen_sum": 0.0} for c in CONDITIONS}


def _update_stats(
    stats: dict,
    cond_stats: dict,
    stratum_stats: Dict[str, Dict[str, List[int]]],
    items: List[dict],
    scores: List[Tuple[float, float, int]],
    n_options: int,
    condition: str,
    stratum_key: str,
) -> None:
    # rows are ordered item-major, option-minor with n_options per item.
    for ii, it in enumerate(items):
        base = ii * n_options
        opt_scores = scores[base : base + n_options]
        sum_lps = [s[0] for s in opt_scores]
        mean_lps = [s[1] for s in opt_scores]
        pred_mean = int(np.argmax(mean_lps))
        pred_sum = int(np.argmax(sum_lps))
        gold = int(it["gold_index"])
        cs = cond_stats[condition]
        cs["n"] += 1
        cs["correct_mean"] += int(pred_mean == gold)
        cs["correct_sum"] += int(pred_sum == gold)
        cs["nll_chosen_sum"] += float(-mean_lps[pred_mean])
        st = str(it.get(stratum_key, "unknown"))
        st_rec = stratum_stats.setdefault(condition, {}).setdefault(st, [0, 0])
        st_rec[0] += 1
        st_rec[1] += int(pred_mean == gold)


def evaluate_benchmark(
    bench_key: str,
    subset: dict,
    model: MimirV12Live,
    tok,
    eot_id: int,
    device: torch.device,
    precision: str,
    batch_size: int,
    max_seconds: int,
    max_items: int = 0,
    partial_path: Optional[Path] = None,
    partial_every: int = 20,
) -> dict:
    t0 = time.time()
    items = list(subset["items"])
    if max_items and max_items > 0:
        items = items[:max_items]
    n_options = 4
    for it in items:
        assert len(it["choices"]) == n_options
    stratum_key = "stratum" if "stratum" in items[0] else "category"

    # Group by media key so each video/audio is decoded + encoded once.
    groups: Dict[str, List[dict]] = defaultdict(list)
    for it in items:
        if bench_key == "daily":
            key = it["video_id"]
        else:
            key = "|".join(it["audio_local_paths"])
        groups[key].append(it)
    group_keys = list(groups.keys())

    cond_stats = _init_condition_stats()
    stratum_stats: Dict[str, Dict[str, List[int]]] = {c: {} for c in CONDITIONS}
    random_chance_items = [100.0 / len(it["choices"]) for it in items]

    _log(f"[{subset['benchmark']}] launching n={len(items)} items / {len(group_keys)} unique media | precision={precision} batch_size={batch_size}")
    for gi, key in enumerate(group_keys, 1):
        g_items = groups[key]
        media = _load_media_for_item(bench_key, g_items, max_seconds)
        media_tokens = encode_media_tokens(model, media, device, precision)
        del media

        for condition in CONDITIONS:
            rows, T_media = _build_rows_for_condition(tok, g_items, media_tokens, condition, 12)
            scores = score_rows_resilient(
                model, rows, media_tokens, condition, T_media, eot_id, device, precision, batch_size
            )
            _update_stats({}, cond_stats, stratum_stats, g_items, scores, n_options, condition, stratum_key)

        del media_tokens
        if gi % 10 == 0 or gi == len(group_keys):
            el = time.time() - t0
            _log(
                f"[{subset['benchmark']}] media {gi}/{len(group_keys)} | "
                f"acc(mean) Full={100*cond_stats['full_AV']['correct_mean']/max(1,cond_stats['full_AV']['n']):.1f}% "
                f"Blind={100*cond_stats['blind_A_only']['correct_mean']/max(1,cond_stats['blind_A_only']['n']):.1f}% "
                f"Deaf={100*cond_stats['deaf_V_only']['correct_mean']/max(1,cond_stats['deaf_V_only']['n']):.1f}% "
                f"Text={100*cond_stats['text_only']['correct_mean']/max(1,cond_stats['text_only']['n']):.1f}% "
                f"| elapsed={el:.0f}s"
            )
            if partial_path is not None:
                try:
                    partial_path.write_text(json.dumps({
                        "benchmark": subset["benchmark"],
                        "partial": True,
                        "items_done": cond_stats["full_AV"]["n"],
                        "conditions": cond_stats,
                    }, indent=2))
                except Exception:
                    pass

    conditions_out = {}
    for c in CONDITIONS:
        cs = cond_stats[c]
        n = max(1, cs["n"])
        conditions_out[c] = {
            "n": cs["n"],
            "correct": cs["correct_mean"],
            "accuracy_pct": round(100.0 * cs["correct_mean"] / n, 2),
            "accuracy_sum_logprob_pct": round(100.0 * cs["correct_sum"] / n, 2),
            "mean_nll_of_pred_choice": round(cs["nll_chosen_sum"] / n, 4),
        }
    by_stratum = {}
    for st in sorted({it.get(stratum_key, "unknown") for it in items}):
        rec = {"n": 0}
        for c in CONDITIONS:
            arr = stratum_stats[c].get(st, [0, 0])
            rec["n"] = max(rec["n"], arr[0])
            rec[c] = round(100.0 * arr[1] / max(1, arr[0]), 2)
        by_stratum[st] = rec

    selection_out = {
        "seed": subset["seed"],
        "n_requested": subset["n_requested"],
        "n_selected": subset["n_selected"],
        "eligible_pool": subset["eligible_pool"],
        "filters": subset["filters"],
        "strata_key": subset["strata_key"],
        "strata_allocation": subset["strata_allocation"],
        "repo": subset["repo"],
        "revision": subset["revision"],
    }
    if "item_indices" in subset:
        selection_out["item_indices"] = subset["item_indices"]
    if "item_ids" in subset:
        selection_out["item_ids"] = subset["item_ids"]

    deltas = {
        "full_minus_blind_pp": round(conditions_out["full_AV"]["accuracy_pct"] - conditions_out["blind_A_only"]["accuracy_pct"], 2),
        "full_minus_deaf_pp": round(conditions_out["full_AV"]["accuracy_pct"] - conditions_out["deaf_V_only"]["accuracy_pct"], 2),
        "full_minus_text_pp": round(conditions_out["full_AV"]["accuracy_pct"] - conditions_out["text_only"]["accuracy_pct"], 2),
    }
    elapsed = round(time.time() - t0, 1)
    return {
        "benchmark": subset["benchmark"],
        "media_modalities": subset["modalities"],
        "n": len(items),
        "n_unique_media": len(group_keys),
        "n_choices": n_options,
        "random_chance_pct": round(float(np.mean(random_chance_items)), 4),
        "primary_metric": "accuracy_pct (mean log-likelihood per option token, length-normalized)",
        "conditions": conditions_out,
        "deltas_pp": deltas,
        "by_stratum": by_stratum,
        "selection": selection_out,
        "timings_s": {"evaluate": elapsed},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Mimir v12 zero-shot frontier MCQ evaluator")
    ap.add_argument("--ckpt", default="checkpoints/v12_smollm2_360m_wave2_real_cache/step_06500_best.pt")
    ap.add_argument("--out-json", default="docs/results/v12_wave2_step6500_frontier_mcq.json")
    ap.add_argument("--data-dir", default="data/frontier_mcq")
    ap.add_argument("--benchmarks", choices=["both", "daily", "mmau"], default="both")
    ap.add_argument("--n-per-benchmark", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-seconds", type=int, default=30, help="Max media seconds selected per item (30s -> 60ticks @2Hz)")
    ap.add_argument("--batch-size", type=int, default=8, help="Batched option rows per forward (RTX 3060 safe default 8)")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--max-items", type=int, default=0, help="Debug cap per benchmark after deterministic selection (0=all)")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    subsets = {}
    if args.benchmarks in ("both", "daily"):
        subsets["daily"] = prepare_daily(data_dir, args.n_per_benchmark, args.seed, args.max_seconds)
    if args.benchmarks in ("both", "mmau"):
        subsets["mmau"] = prepare_mmau(data_dir, args.n_per_benchmark, args.seed, args.max_seconds)
    if args.prepare_only:
        _log("prepare-only complete")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck_path = Path(args.ckpt)
    _log(f"loading checkpoint {ck_path}")
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    mcfg = resolve_model_config(ck)
    llm_name = mcfg["llm"]
    resampler_version = mcfg["vision_resampler"]
    _log(f"checkpoint step={ck.get('step')} resampler_version={resampler_version} llm={llm_name}")

    model = MimirV12Live(
        hf_model_name=llm_name,
        grad_checkpoint=False,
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
    state = ck.get("state", ck)
    load_info = load_checkpoint_state_safe(model, state, ckpt_resampler_version=resampler_version)
    _log(
        f"loaded={load_info['loaded']} non_resampler={load_info['loaded_non_resampler']} "
        f"skipped_resampler={load_info['skipped_resampler_count']} "
        f"missing_required={load_info['missing_required_count']}"
    )
    if args.precision == "fp32":
        model.float()
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    model.eval()
    tok = AutoTokenizer.from_pretrained(llm_name)
    eot_id = int(tok.eos_token_id)
    _log(f"tokenizer loaded eos_id={eot_id}; precision={args.precision}; device={device}")

    t_start = time.time()
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(".partial.json")

    res = {
        "ckpt": str(ck_path),
        "step": ck.get("step", -1),
        "resampler_version": resampler_version,
        "llm": llm_name,
        "load_info": {
            "src_resampler_version": load_info["src_resampler_version"],
            "target_resampler_version": load_info["target_resampler_version"],
            "loaded": load_info["loaded"],
            "loaded_non_resampler": load_info["loaded_non_resampler"],
            "skipped_resampler_count": load_info["skipped_resampler_count"],
            "missing_required_count": load_info["missing_required_count"],
        },
        "config": {
            "precision": args.precision,
            "batch_size": args.batch_size,
            "max_seconds": args.max_seconds,
            "seed": args.seed,
            "n_per_benchmark": args.n_per_benchmark,
            "max_w_per_tick": 12,
            "prompt_template": PROMPT_TEMPLATE,
            "candidate_scoring": "sum/mean log P(option tokens + EOT | media + question prompt)",
            "conditions": {
                "full_AV": "vision + audio (as available for the benchmark)",
                "blind_A_only": "audio only; vision slots = learned [VISION_MASK]",
                "deaf_V_only": "vision only; audio slots = learned [AUDIO_MASK]",
                "text_only": "no media ticks; question/option tokens only",
            },
            "note_mmau_pro": "audio-only benchmark: full_AV == blind_A_only (audio) and deaf_V_only == text_only (no vision/audio media ticks)",
        },
        "benchmarks": {},
        "timings_s": {},
    }

    for key in ("daily", "mmau"):
        if key not in subsets:
            continue
        subset = subsets[key]
        t_b = time.time()
        bench_res = evaluate_benchmark(
            key, subset, model, tok, eot_id, device, args.precision, args.batch_size,
            args.max_seconds, max_items=args.max_items, partial_path=partial_path,
        )
        res["benchmarks"][subset["benchmark"]] = bench_res
        res["timings_s"][subset["benchmark"]] = round(time.time() - t_b, 1)
        _log(f"[{subset['benchmark']}] DONE in {res['timings_s'][subset['benchmark']]}s")
        # Save incrementally after each benchmark.
        out_path.write_text(json.dumps(res, indent=2))
        _log(f"partial results written to {out_path}")

    res["elapsed_s"] = round(time.time() - t_start, 1)
    if device.type == "cuda":
        res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    out_path.write_text(json.dumps(res, indent=2))
    try:
        if partial_path.exists():
            partial_path.unlink()
    except Exception:
        pass
    _log(f"SAVED {out_path} (elapsed={res['elapsed_s']}s, peak_vram={res.get('peak_vram_gib')} GiB)")

    # Print a compact report table.
    print("\n=== FINAL ZERO-SHOT FRONTIER MCQ TABLE ===")
    for bname, br in res["benchmarks"].items():
        print(f"\n{bname} (n={br['n']}, random={br['random_chance_pct']:.2f}%)")
        for c, label in [("full_AV", "Full A+V"), ("blind_A_only", "Blind A-only"), ("deaf_V_only", "Deaf V-only"), ("text_only", "Text-only")]:
            print(f"  {label:14s}: {br['conditions'][c]['accuracy_pct']:6.2f}%  ({br['conditions'][c]['correct']}/{br['conditions'][c]['n']})")
        print(f"  Deltas (pp): {br['deltas_pp']}")


if __name__ == "__main__":
    main()
