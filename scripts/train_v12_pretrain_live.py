#!/usr/bin/env python3
"""Mimir v12 Live-Encoder Continuous-Flow Pretraining (Zero .pt Extraction!).

Streams raw 10-second clips (20 ticks @ 2 Hz) directly from:
  - 35% FineVideo parquet shards (mp4 bytes -> PyAV 2 Hz RGB + 16 kHz mono audio + timecoded speech)
  - 30% RealTalk raw videos (.avi + .mp3 + Whisper ASR .json) — strictly excluding 8 held-out eval videos!
  - 20% MultiDialog train split (.wav + metadata.jsonl) — strictly train/ audpaths only (no val/test leak)!
  - 15% Stress-17K-raw (audio + prosodic stress) — strictly excluding StressTest & StressPresso sentences!
( Easy-Turn nested Chinese tars are intentionally skipped. )

Runs frozen DINOv2 L12 (256 patches -> 16-query Foveal Resampler) + frozen WavLM L12 (48->24 Hz Conv1D)
LIVE on GPU in bf16, inside a single unified SmolLM2-360M Continuous-Flow Transformer.
Evaluates held-out RealTalk (Full / Blind / Deaf / TextOnly PPL + V/A Flow) every --eval-every steps
and logs everything natively to W&B (project="mimir").
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model_v12_live import (
    MimirV12Live,
    is_backbone_active,
    load_checkpoint_state_safe,
    resolve_resampler_version,
)

HELDOUT_REALTALK_VIDS = {
    "2bDX4Uzy8Wc", "2voGGZvKOZ8", "3t8JGblR__0", "5M9kx6mrXrA",
    "GL4-_sVTlxU", "Ta80nbePlpg", "bk8P0oWAX8E", "ffrAC4YpcEo",
}


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def decode_audio_window_pyav(mp3_path: str, start_s: float, dur_s: float, target_sr: int = 16000) -> np.ndarray:
    """Fast seek + decode audio slice [start_s, start_s + dur_s] at 16 kHz mono."""
    n_target = int(round(dur_s * target_sr))
    try:
        with av.open(mp3_path) as container:
            stream = container.streams.audio[0]
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=target_sr)
            seek_ts = max(0, int(max(0.0, start_s - 0.1) / float(stream.time_base)))
            container.seek(seek_ts, stream=stream)
            chunks = []
            got = 0
            for frame in container.decode(stream):
                t_f = float(frame.pts * stream.time_base) if frame.pts is not None else start_s
                if t_f + (frame.samples / float(frame.sample_rate or target_sr)) < start_s:
                    continue
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray().reshape(-1)
                    if t_f < start_s:
                        skip = int((start_s - t_f) * target_sr)
                        arr = arr[skip:]
                        t_f = start_s
                    if arr.size > 0:
                        chunks.append(arr)
                        got += arr.size
                if got >= n_target:
                    break
            if chunks:
                wav = np.concatenate(chunks)[:n_target]
                if wav.size < n_target:
                    wav = np.pad(wav, (0, n_target - wav.size))
                return wav.astype(np.float32)
    except Exception:
        pass
    return np.zeros(n_target, dtype=np.float32)


def decode_video_frames_cv2(avi_path: str, start_s: float, num_ticks: int) -> torch.Tensor:
    """Decode `num_ticks` RGB frames at 2 Hz starting at `start_s` with ONE seek + fast sequential grab()."""
    import cv2  # lazy import: consumer cache mode does not need OpenCV
    frames = np.zeros((num_ticks, 224, 224, 3), dtype=np.uint8)
    cap = cv2.VideoCapture(avi_path)
    if cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        target_idxs = [int(round((start_s + i * 0.5) * fps)) for i in range(num_ticks)]
        start_f = target_idxs[0]
        end_f = target_idxs[-1]
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        cur = start_f
        t_ptr = 0
        while cur <= end_f and t_ptr < num_ticks:
            if cur == target_idxs[t_ptr]:
                ok, img = cap.read()
                if not ok or img is None:
                    break
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
                frames[t_ptr] = img
                t_ptr += 1
            else:
                if not cap.grab():
                    break
            cur += 1
        cap.release()
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0


def _parse_hms_seconds(ts) -> float:
    """Parse FineVideo timestamp strings ('HH:MM:SS.mmm', 'MM:SS', numeric) -> seconds."""
    if ts is None:
        return 0.0
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).strip()
    if not s:
        return 0.0
    try:
        parts = s.split(":")
        val = 0.0
        for p in parts:
            val = val * 60.0 + float(p)
        return val
    except Exception:
        return 0.0


def decode_mp4_window_pyav(
    mp4_bytes: bytes,
    start_s: float,
    num_ticks: int = 20,
    target_sr: int = 16000,
) -> Tuple[Optional[torch.Tensor], np.ndarray, bool]:
    """Decode a window from in-memory MP4 bytes with PyAV.

    Returns:
      frames: [T, 3, 224, 224] float in [0, 1] at 2 Hz (None if no video stream),
      wav:    [T * sr/2] float32 mono @ 16 kHz (zero-padded / zeros if no audio stream),
      has_audio: False when the file has no decodable audio stream (caller drops audio modality).
    """
    import cv2  # lazy import: consumer cache mode does not need OpenCV
    T = num_ticks
    dur_s = T * 0.5
    n_target = int(round(dur_s * target_sr))
    wav = np.zeros(n_target, dtype=np.float32)
    frames_u8 = np.zeros((T, 224, 224, 3), dtype=np.uint8)
    has_video = False
    has_audio = False

    # 1) Video: one seek + sequential decode, snap nearest frame >= each 0.5s tick.
    if mp4_bytes:
        try:
            with av.open(io.BytesIO(mp4_bytes)) as container:
                if container.streams.video:
                    vstream = container.streams.video[0]
                    try:
                        vstream.thread_type = "AUTO"
                    except Exception:
                        pass
                    targets = [start_s + i * 0.5 for i in range(T)]
                    seek_s = max(0.0, start_s - 0.5)
                    container.seek(max(0, int(seek_s / float(vstream.time_base))), stream=vstream, backward=True)
                    ti = 0
                    for frame in container.decode(vstream):
                        if frame.time is None:
                            continue
                        ft = float(frame.time)
                        if ti >= T:
                            break
                        if ft + 1e-6 < targets[ti]:
                            continue
                        img = frame.to_ndarray(format="rgb24")
                        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
                        while ti < T and ft + 1e-6 >= targets[ti]:
                            frames_u8[ti] = img
                            ti += 1
                    if ti > 0:
                        has_video = True
        except Exception:
            pass

        # 2) Audio: seek + resample to 16 kHz mono float32.
        try:
            with av.open(io.BytesIO(mp4_bytes)) as container:
                if container.streams.audio:
                    astream = container.streams.audio[0]
                    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=target_sr)
                    seek_s = max(0.0, start_s - 0.1)
                    container.seek(max(0, int(seek_s / float(astream.time_base))), stream=astream, backward=True)
                    chunks = []
                    got = 0
                    for frame in container.decode(astream):
                        t_f = float(frame.pts * astream.time_base) if frame.pts is not None else start_s
                        if t_f + (frame.samples / float(frame.sample_rate or target_sr)) < start_s:
                            continue
                        for rf in resampler.resample(frame):
                            arr = rf.to_ndarray().reshape(-1)
                            if t_f < start_s:
                                skip = int(round((start_s - t_f) * target_sr))
                                if skip > 0:
                                    arr = arr[skip:]
                                t_f = start_s
                            if arr.size > 0:
                                chunks.append(arr)
                                got += int(arr.size)
                        if got >= n_target:
                            break
                    if got < n_target:
                        try:
                            for rf in resampler.resample(None):
                                arr = rf.to_ndarray().reshape(-1)
                                if arr.size > 0 and got < n_target:
                                    arr = arr[: n_target - got]
                                    chunks.append(arr)
                                    got += int(arr.size)
                        except Exception:
                            pass
                    if chunks and got > 0:
                        w = np.concatenate(chunks)[:n_target].astype(np.float32, copy=False)
                        if w.size > 0:
                            wav[: w.size] = w
                            has_audio = True
        except Exception:
            pass

    frames = (
        torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 255.0
        if has_video
        else None
    )
    return frames, wav, has_audio


def build_finevideo_index(raw_dir: Path) -> List[dict]:
    """Index FineVideo parquet shards from footer metadata only (no row data loaded)."""
    if not raw_dir or not raw_dir.exists():
        return []
    shard_paths = sorted(raw_dir.glob("train-*.parquet"))
    if not shard_paths:
        shard_paths = sorted(raw_dir.glob("*.parquet"))
    if not shard_paths:
        return []
    try:
        import pyarrow.parquet as pq
    except Exception:
        return []
    shards: List[dict] = []
    for p in shard_paths:
        try:
            pf = pq.ParquetFile(str(p))
            n_rows = int(pf.metadata.num_rows)
            cols = set(pf.schema_arrow.names)
            del pf
            if n_rows > 0 and {"mp4", "json"}.issubset(cols):
                shards.append({"path": str(p), "n_rows": n_rows})
        except Exception:
            continue
    return shards


def align_finevideo_text(meta: dict, start_s: float, end_s: float, num_ticks: int, tok) -> List[List[int]]:
    """Assign FineVideo timecoded speech (or fallback full transcript) into 0.5s tick token lists."""
    T = num_ticks
    tick_text: List[List[int]] = [[] for _ in range(T)]
    segs = meta.get("timecoded_text_to_speech") or []
    if segs:
        for seg in segs:
            if not isinstance(seg, dict):
                continue
            s0 = _parse_hms_seconds(seg.get("start", 0.0))
            s1 = _parse_hms_seconds(seg.get("end", 0.0))
            if s1 <= start_s or s0 >= end_s or s1 <= s0:
                continue
            words = str(seg.get("text", "") or "").strip().split()
            if not words:
                continue
            seg_dur = max(0.05, s1 - s0)
            for wi, w in enumerate(words):
                wt = s0 + (wi + 0.5) * (seg_dur / len(words))
                if wt < start_s or wt >= end_s:
                    continue
                t_idx = int((wt - start_s) * 2.0)
                if 0 <= t_idx < T:
                    tick_text[t_idx].extend(tok.encode(" " + w, add_special_tokens=False))
        return tick_text

    # Fallback: untimed full transcript, distributed uniformly across full video duration.
    words = str(meta.get("text_to_speech", "") or "").strip().split()
    if not words:
        return tick_text
    duration = float(meta.get("duration_seconds") or 0.0)
    if duration <= 0.0:
        duration = end_s
    if duration <= 0.0:
        return tick_text
    word_dur = duration / len(words)
    for wi, w in enumerate(words):
        wt = (wi + 0.5) * word_dur
        if wt < start_s or wt >= end_s:
            continue
        t_idx = int((wt - start_s) * 2.0)
        if 0 <= t_idx < T:
            tick_text[t_idx].extend(tok.encode(" " + w, add_special_tokens=False))
    return tick_text


class FineVideoShardCache:
    """Worker-local lazy LRU cache of at most 2 open FineVideo parquet tables.

    Shards rotate every `rotate_every` samples so only 1-2 tables (~0.5-1 GB each)
    stay in a worker's RAM; open tables are never pickled across DataLoader workers.
    """

    def __init__(self, shards: List[dict], max_open_shards: int = 2, rotate_every: int = 64):
        self.shards = shards
        self.max_open_shards = max(1, int(max_open_shards))
        self.rotate_every = max(1, int(rotate_every))
        self._cache: "OrderedDict[str, object]" = OrderedDict()
        self._active: Optional[str] = None
        self._active_samples = 0
        self._pid = os.getpid()

    def __getstate__(self):
        return {
            "shards": self.shards,
            "max_open_shards": self.max_open_shards,
            "rotate_every": self.rotate_every,
        }

    def __setstate__(self, state):
        self.shards = state["shards"]
        self.max_open_shards = state["max_open_shards"]
        self.rotate_every = state["rotate_every"]
        self._cache = OrderedDict()
        self._active = None
        self._active_samples = 0
        self._pid = os.getpid()

    def _reset_after_fork(self):
        if self._pid != os.getpid():
            self._cache = OrderedDict()
            self._active = None
            self._active_samples = 0
            self._pid = os.getpid()

    def _load(self, path: str):
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        import pyarrow.parquet as pq
        while len(self._cache) >= self.max_open_shards:
            self._cache.popitem(last=False)
        table = pq.read_table(path, columns=["mp4", "json"])
        self._cache[path] = table
        return table

    def sample_table(self, rng: random.Random):
        self._reset_after_fork()
        if not self.shards:
            return None
        if self._active is None or self._active_samples >= self.rotate_every:
            candidates = [s for s in self.shards if s["path"] != self._active] or self.shards
            chosen = candidates[rng.randrange(len(candidates))]
            self._active = chosen["path"]
            self._active_samples = 0
            table = self._load(self._active)
        else:
            table = self._load(self._active)
        self._active_samples += 1
        return table


def build_realtalk_index(raw_dir: Path, heldout_only: bool = False) -> List[dict]:
    vid_dir = raw_dir / "videos_extracted"
    aud_dir = raw_dir / "audio_extracted" / "audio"
    asr_dir = raw_dir / "asr_extracted" / "asr"
    items = []
    for avi in sorted(vid_dir.glob("*.avi")):
        vid = avi.stem
        is_ho = vid in HELDOUT_REALTALK_VIDS
        if heldout_only and not is_ho:
            continue
        if (not heldout_only) and is_ho:
            continue
        mp3 = aud_dir / f"{vid}.mp3"
        asr = asr_dir / f"{vid}.json"
        if not mp3.exists() or not asr.exists():
            continue
        try:
            d = json.loads(asr.read_text())
            segs = d.get("segments", [])
            if not segs:
                continue
            dur = float(segs[-1].get("end", 0.0))
            if dur < 12.0:
                continue
            items.append({"vid": vid, "avi": str(avi), "mp3": str(mp3), "segs": segs, "dur": dur})
        except Exception:
            continue
    return items


def build_multidialog_index(raw_dir: Path) -> List[List[dict]]:
    """Index MultiDialog train split grouped by conv_id, sorted by utterance_id.

    Strictly only rows where audpath starts with 'train/' (zero val/test leakage).
    Audio resolves to raw_dir/data/<audpath> (16 kHz mono PCM_16 wav).
    """
    meta_path = raw_dir / "metadata.jsonl"
    data_root = raw_dir / "data"
    convs: Dict[str, List[dict]] = {}
    if not meta_path.exists():
        return []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            audpath = str(r.get("audpath", ""))
            if not audpath.startswith("train/"):
                continue
            conv_id = str(r.get("conv_id", ""))
            if not conv_id:
                continue
            try:
                utt_id = int(r.get("utterance_id", 0))
            except Exception:
                utt_id = 0
            convs.setdefault(conv_id, []).append({
                "utt_id": utt_id,
                "wav": str(data_root / audpath),
                "text": str(r.get("value", "") or ""),
            })
    out: List[List[dict]] = []
    for cid in sorted(convs):
        utts = sorted(convs[cid], key=lambda x: x["utt_id"])
        if utts:
            out.append(utts)
    return out


def build_stress17k_pool(eval_keys: set) -> List[dict]:
    ds = load_dataset("slprl/Stress-17K-raw", split="train_full")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    pool = []
    for i in range(len(ds)):
        s = ds[i]["intonation"].strip()
        s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"**\1**", s)
        plain = s.replace("**", "").strip()
        if plain.lower() in eval_keys or "**" not in s:
            continue
        pool.append({"idx": i, "plain": plain, "bold": s})
    return ds, pool


class LiveMultimodalDataset(Dataset):
    """Streams live raw FineVideo (35%) + RealTalk (30%) + MultiDialog (20%) + Stress-17K-raw (15%)."""

    def __init__(
        self,
        realtalk_items: List[dict],
        stress_ds,
        stress_pool: List[dict],
        tok,
        num_ticks: int = 20,
        stress_prob: float = 0.15,
        multidialog_convs: Optional[List[List[dict]]] = None,
        multidialog_prob: float = 0.20,
        finevideo_shards: Optional[List[dict]] = None,
        finevideo_prob: float = 0.35,
        length: int = 100000,
        deterministic_eval: bool = False,
    ):
        self.rt = realtalk_items
        self.st_ds = stress_ds
        self.st_pool = stress_pool
        self.md_convs = multidialog_convs or []
        self.fv_shards = finevideo_shards or []
        self.tok = tok
        self.num_ticks = num_ticks
        self.stress_prob = stress_prob
        self.multidialog_prob = multidialog_prob
        self.finevideo_prob = finevideo_prob
        self._fv_cache = FineVideoShardCache(self.fv_shards) if self.fv_shards else None
        self.length = length
        self.det = deterministic_eval
        self._md_dur_cache: Dict[str, float] = {}
        if deterministic_eval:
            self.eval_windows = []
            for it in self.rt:
                max_s = max(1.0, it["dur"] - (num_ticks * 0.5 + 1.0))
                for frac in np.linspace(0.05, 0.90, 12):
                    self.eval_windows.append((it, float(frac * max_s)))
            self.length = len(self.eval_windows)

    def __len__(self) -> int:
        return self.length

    def _sample_realtalk(self, it: dict, start_s: float) -> dict:
        T = self.num_ticks
        dur_s = T * 0.5
        frames = decode_video_frames_cv2(it["avi"], start_s, T)
        wav = decode_audio_window_pyav(it["mp3"], start_s, dur_s, 16000)

        # Assign ASR words/segments into 0.5s ticks
        tick_text: List[List[int]] = [[] for _ in range(T)]
        end_s = start_s + dur_s
        for seg in it["segs"]:
            s0 = float(seg.get("start", 0.0))
            s1 = float(seg.get("end", 0.0))
            if s1 <= start_s or s0 >= end_s:
                continue
            words = seg.get("text", "").strip().split()
            if not words:
                continue
            seg_dur = max(0.05, s1 - s0)
            for wi, w in enumerate(words):
                wt = s0 + (wi + 0.5) * (seg_dur / len(words))
                t_idx = int((wt - start_s) * 2.0)
                if 0 <= t_idx < T:
                    ids = self.tok.encode(" " + w, add_special_tokens=False)
                    tick_text[t_idx].extend(ids)
        return {"frames": frames, "wav": torch.from_numpy(wav), "num_ticks": T, "tick_text": tick_text, "is_rt": True, "drop_a": False}

    def _md_duration(self, wav_path: str) -> float:
        d = self._md_dur_cache.get(wav_path)
        if d is None:
            try:
                d = float(sf.info(wav_path).duration)
            except Exception:
                d = 0.0
            self._md_dur_cache[wav_path] = d
        return d

    def _sample_multidialog(self, rng: random.Random) -> dict:
        conv = self.md_convs[rng.randrange(len(self.md_convs))]
        T = self.num_ticks
        dur_s = T * 0.5
        n_target = T * 8000
        start_i = rng.randrange(len(conv))
        chosen = []
        total = 0.0
        # Gather consecutive utterances forward to fill the ~10s window.
        for i in range(start_i, len(conv)):
            d = self._md_duration(conv[i]["wav"])
            if d <= 0.0:
                continue
            chosen.append((conv[i], d))
            total += d
            if total >= dur_s or len(chosen) >= T:
                break
        # Near the end of a conversation, prepend earlier utterances to reach ~10s.
        if total < 4.0:
            for i in range(start_i - 1, -1, -1):
                d = self._md_duration(conv[i]["wav"])
                if d <= 0.0:
                    continue
                chosen.insert(0, (conv[i], d))
                total += d
                if total >= dur_s or len(chosen) >= T:
                    break

        wav_buf = np.zeros(n_target, dtype=np.float32)
        tick_text: List[List[int]] = [[] for _ in range(T)]
        if not chosen:
            return {"frames": None, "wav": torch.from_numpy(wav_buf), "num_ticks": T, "tick_text": tick_text, "is_rt": False, "drop_a": False}

        t_cur = 0.0
        pos = 0
        for utt, _ in chosen:
            if pos >= n_target:
                break
            try:
                arr, sr = sf.read(utt["wav"], dtype="float32", always_2d=False)
            except Exception:
                continue
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            if sr != 16000:
                t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
                arr = F.interpolate(t, size=max(1, int(round(len(arr) * 16000.0 / sr))), mode="linear", align_corners=False).squeeze(0).numpy()
            take = arr[: n_target - pos]
            seg_dur = take.shape[0] / 16000.0
            wav_buf[pos : pos + take.shape[0]] = take
            # Align transcript words evenly across this utterance's 0.5s ticks.
            words = utt["text"].strip().split()
            if words and seg_dur > 0.0:
                for wi, w in enumerate(words):
                    wt = t_cur + (wi + 0.5) * (seg_dur / len(words))
                    t_idx = int(wt * 2.0)
                    if 0 <= t_idx < T:
                        ids = self.tok.encode(" " + w, add_special_tokens=False)
                        tick_text[t_idx].extend(ids)
            pos += take.shape[0]
            t_cur += seg_dur
        return {"frames": None, "wav": torch.from_numpy(wav_buf), "num_ticks": T, "tick_text": tick_text, "is_rt": False, "drop_a": False}

    def _sample_finevideo(self, rng: random.Random) -> dict:
        T = self.num_ticks
        dur_s = T * 0.5
        n_target = T * 8000
        tick_text: List[List[int]] = [[] for _ in range(T)]
        fallback = {
            "frames": None,
            "wav": torch.zeros(n_target, dtype=torch.float32),
            "num_ticks": T,
            "tick_text": tick_text,
            "is_rt": False,
            "drop_a": True,
        }
        table = self._fv_cache.sample_table(rng) if self._fv_cache is not None else None
        n_rows = int(table.num_rows) if table is not None else 0

        mp4_bytes = None
        meta = None
        for _ in range(3):
            if n_rows <= 0:
                break
            row_idx = rng.randrange(n_rows)
            try:
                cand_mp4 = table.column("mp4")[row_idx].as_py()
                cand_meta = table.column("json")[row_idx].as_py()
            except Exception:
                continue
            if not cand_mp4:
                continue
            mp4_bytes = cand_mp4
            meta = cand_meta or {}
            break
        if mp4_bytes is None:
            return fallback
        if isinstance(mp4_bytes, memoryview):
            mp4_bytes = mp4_bytes.tobytes()
        elif not isinstance(mp4_bytes, (bytes, bytearray)):
            mp4_bytes = bytes(mp4_bytes)
        meta = meta or {}

        duration = float(meta.get("duration_seconds") or 0.0)
        if duration <= 0.0:
            try:
                with av.open(io.BytesIO(mp4_bytes)) as c:
                    duration = float(c.duration / av.time_base) if c.duration else float(dur_s)
            except Exception:
                duration = float(dur_s)
        max_start = max(0.0, duration - dur_s - 0.05)
        start_s = rng.uniform(0.0, max_start) if max_start > 0.0 else 0.0

        frames, wav, has_audio = decode_mp4_window_pyav(mp4_bytes, start_s, T, 16000)
        tick_text = align_finevideo_text(meta, start_s, start_s + dur_s, T, self.tok)
        return {
            "frames": frames,
            "wav": torch.from_numpy(wav),
            "num_ticks": T,
            "tick_text": tick_text,
            "is_rt": frames is not None,
            "drop_a": not has_audio,
        }

    def _sample_stress(self, rng: random.Random) -> dict:
        item = self.st_pool[rng.randrange(len(self.st_pool))]
        aud = self.st_ds[item["idx"]]["audio"]
        arr, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != 16000:
            t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
            arr = F.interpolate(t, size=max(1, int(round(len(arr) * 16000.0 / sr))), mode="linear", align_corners=False).squeeze().numpy()
        dur_s = min(8.0, max(1.0, len(arr) / 16000.0))
        T_aud = max(2, int(math.ceil(dur_s * 2.0)))
        n_samp = T_aud * 8000
        if len(arr) < n_samp:
            arr = np.pad(arr, (0, n_samp - len(arr)))
        else:
            arr = arr[:n_samp]

        # Put prompt at end of audio, bolded target on next ticks
        p_ids = self.tok.encode(f"Highlight stressed word: {item['plain']} ->", add_special_tokens=False)
        t_ids = self.tok.encode(f" {item['bold']}", add_special_tokens=False)
        p_chunks = [p_ids[i : i + 12] for i in range(0, len(p_ids), 12)]
        t_chunks = [t_ids[i : i + 12] for i in range(0, len(t_ids), 12)]
        T_tot = min(self.num_ticks, max(T_aud, len(p_chunks)) + len(t_chunks))
        tick_text: List[List[int]] = [[] for _ in range(T_tot)]
        p_start = max(0, T_aud - len(p_chunks))
        for k, pc in enumerate(p_chunks):
            if p_start + k < T_tot:
                tick_text[p_start + k] = pc
        t_start = max(T_aud, len(p_chunks))
        for k, tc in enumerate(t_chunks):
            if t_start + k < T_tot:
                tick_text[t_start + k] = tc
        # Pad wav to T_tot * 8000
        wav_full = np.zeros(T_tot * 8000, dtype=np.float32)
        wav_full[: min(len(arr), len(wav_full))] = arr[: min(len(arr), len(wav_full))]
        return {"frames": None, "wav": torch.from_numpy(wav_full), "num_ticks": T_tot, "tick_text": tick_text, "is_rt": False, "drop_a": False}

    def __getitem__(self, idx: int) -> dict:
        if self.det:
            it, start_s = self.eval_windows[idx]
            return self._sample_realtalk(it, start_s)
        rng = random.Random(idx * 1000003 + os.getpid() + int(time.time() * 1000) % 100000)
        u = rng.random()
        p = 0.0
        if self._fv_cache is not None:
            p += self.finevideo_prob
            if u < p:
                return self._sample_finevideo(rng)
        if self.md_convs:
            p += self.multidialog_prob
            if u < p:
                return self._sample_multidialog(rng)
        if self.st_pool:
            p += self.stress_prob
            if u < p:
                return self._sample_stress(rng)
        it = self.rt[rng.randrange(len(self.rt))]
        max_s = max(0.5, it["dur"] - (self.num_ticks * 0.5 + 1.0))
        start_s = rng.uniform(0.0, max_s)
        return self._sample_realtalk(it, start_s)


def collate_live(batch: List[dict]) -> dict:
    max_t = max(b["num_ticks"] for b in batch)
    max_wav = max_t * 8000
    wavs = torch.zeros(len(batch), max_wav, dtype=torch.float32)
    for i, b in enumerate(batch):
        w = b.get("wav")
        if w is not None and len(w) > 0:
            wavs[i, : min(w.shape[0], max_wav)] = w[: min(w.shape[0], max_wav)]
    return {
        "frames_list": [b.get("frames") for b in batch],
        "wavs": wavs,
        "ticks_per_clip": [b["num_ticks"] for b in batch],
        "tick_text_ids": [b["tick_text"] for b in batch],
        "is_rt": torch.tensor([b["is_rt"] for b in batch], dtype=torch.bool),
        "drop_a": torch.tensor([bool(b.get("drop_a", False)) for b in batch], dtype=torch.bool),
        "pure_text_mask": [bool(b.get("pure_text", False)) for b in batch],
    }


def sample_modality_dropout(
    is_rt: torch.Tensor,
    base_drop_a: torch.Tensor,
    p_drop_audio: float = 0.0,
    p_drop_vision: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sample training-only modality dropout masks (drop_v, drop_a).

    Baseline behavior (unchanged at p_drop_audio=p_drop_vision=0.0):
      15% Blind + 15% Deaf mutually-exclusive dropout on A/V clips (is_rt),
      preserved alongside the dataset's intrinsic missing-audio mask
      (base_drop_a, e.g. silent FineVideo clips).

    When either probability is positive, parameterized independent dropout
    replaces the fixed legacy schedule: each A+V sample draws independent
    audio/vision drops, with a symmetric conflict tie-break so a single sample
    never loses both modalities simultaneously. Samples missing one modality
    are never stripped of the other (e.g. audio-only Stress-17K clips keep
    audio even at p_drop_audio=1.0).
    """
    n = is_rt.shape[0]
    device = is_rt.device
    avail_v = is_rt.bool()
    avail_a = ~base_drop_a.bool()

    if p_drop_audio <= 0.0 and p_drop_vision <= 0.0:
        # Legacy 15% Blind + 15% Deaf (kept byte-for-byte in RNG usage at p=0).
        u = torch.rand(n, device=device)
        drop_v = avail_v & (u < 0.15)
        drop_a = base_drop_a.bool() | (avail_v & (u >= 0.15) & (u < 0.30))
        return drop_v, drop_a

    # Parameterized dropout replaces the fixed legacy 15/15 schedule.
    both_avail = avail_a & avail_v
    ra = (torch.rand(n, device=device) < p_drop_audio) & both_avail
    rv = (torch.rand(n, device=device) < p_drop_vision) & both_avail
    conflict = ra & rv
    tie = torch.rand(n, device=device) < 0.5
    new_drop_a = (ra & ~rv) | (conflict & tie)
    new_drop_v = (rv & ~ra) | (conflict & ~tie)
    drop_a = base_drop_a.bool() | new_drop_a
    drop_v = new_drop_v
    return drop_v, drop_a


KNOWN_CACHE_DATASETS = ("finevideo", "realtalk", "multidialog", "stress17k", "seamless_interaction")


def parse_mix(mix_str: str) -> "OrderedDict[str, float]":
    """Parse --mix 'finevideo:0.35,realtalk:0.30,...' into ordered {dataset: weight}.

    Supported cache datasets (produced by scripts/produce_v12_cache_a4000.py):
    finevideo, realtalk, multidialog, stress17k, seamless_interaction.
    """
    mix: "OrderedDict[str, float]" = OrderedDict()
    for part in (mix_str or "").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid --mix entry (expected name:weight): {part!r}")
        name, w = part.rsplit(":", 1)
        name = name.strip()
        weight = float(w)
        if not name or weight < 0.0:
            raise ValueError(f"Invalid --mix entry: {part!r}")
        if name not in KNOWN_CACHE_DATASETS:
            raise ValueError(
                f"Unknown dataset in --mix: {name!r} (known: {list(KNOWN_CACHE_DATASETS)})"
            )
        mix[name] = weight
    if not mix or sum(v for v in mix.values() if v > 0.0) <= 0.0:
        raise ValueError(f"--mix must contain at least one positive weight: {mix_str!r}")
    return mix


def _cache_clip_to_sample(clip: dict) -> dict:
    """Convert one full-res cached clip record into the collate_cache sample format."""
    vp = clip.get("v_patches")
    if vp is not None and (not torch.is_tensor(vp) or vp.numel() == 0):
        vp = None
    af = clip.get("a_feats")
    if af is not None and (not torch.is_tensor(af) or af.numel() == 0):
        af = None
    aml = clip.get("a_ml13_12hz")
    if aml is not None and (not torch.is_tensor(aml) or aml.numel() == 0):
        aml = None
    tick_text = clip.get("tick_text") or []
    T = int(clip.get("num_ticks", len(tick_text)) or 1)
    if len(tick_text) < T:
        tick_text = list(tick_text) + [[] for _ in range(T - len(tick_text))]
    has_vision = bool(clip.get("has_vision", vp is not None))
    has_audio = bool(clip.get("has_audio", (af is not None) or (aml is not None))) and ((af is not None) or (aml is not None))
    drop_a = bool(clip.get("drop_a", not has_audio)) or ((af is None) and (aml is None))
    return {
        "v_patches": vp,
        "a_feats": af,
        "a_ml13": aml,
        "num_ticks": T,
        "tick_text": tick_text,
        "is_rt": has_vision,
        "drop_a": drop_a,
        "clip_id": clip.get("clip_id", ""),
        "pure_text": bool(clip.get("pure_text", False)),
    }


def _extract_text_from_record(rec) -> str:
    """Extract a plain text string from a smol-smoltalk / jsonl / parquet row."""
    if rec is None:
        return ""
    if isinstance(rec, str):
        return rec
    if not isinstance(rec, dict):
        return str(rec)
    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs:
        parts = []
        for m in msgs:
            if isinstance(m, dict):
                role = str(m.get("role", "")).strip()
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(str(c.get("text", c) if isinstance(c, dict) else c) for c in content)
                parts.append((f"{role}: " if role else "") + str(content))
            else:
                parts.append(str(m))
        return "\n".join(parts)
    for k in ("text", "content", "instruction", "question"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v
    if rec.get("prompt") or rec.get("completion"):
        return f"{rec.get('prompt', '')} {rec.get('completion', '')}".strip()
    for v in rec.values():
        if isinstance(v, str) and v.strip():
            return v
    return ""


class TextRecordStore:
    """Lazy random-access reader for .jsonl, .parquet, or a directory of either."""

    def __init__(self, path: str):
        p = Path(path)
        self.parquet_shards: List[dict] = []
        self.jsonl_files: List[str] = []
        self._cache: "OrderedDict[str, object]" = OrderedDict()
        self._max_cache = 1
        if p.is_dir():
            pq_files = sorted(p.glob("*.parquet")) + sorted(p.glob("*.pq"))
            json_files = sorted(p.glob("*.jsonl")) + sorted(p.glob("*.jsonl.gz"))
            if not pq_files and not json_files:
                # nested data/ style directories
                pq_files = sorted(p.rglob("*.parquet"))
                json_files = sorted(p.rglob("*.jsonl"))
            if not pq_files and not json_files:
                raise FileNotFoundError(f"No .parquet or .jsonl files found under {path}")
        elif p.suffix.lower() in (".parquet", ".pq"):
            pq_files = [p]; json_files = []
        else:
            pq_files = []; json_files = [p]
        if pq_files:
            drop = []
            for f in pq_files:
                try:
                    import pyarrow.parquet as pq
                    n = int(pq.ParquetFile(str(f)).metadata.num_rows)
                    if n > 0:
                        self.parquet_shards.append({"path": str(f), "n_rows": n})
                except Exception:
                    drop.append(f)
            if not self.parquet_shards and not json_files:
                raise RuntimeError(f"Failed to read parquet metadata from {path} (invalid files: {drop})")
        self.jsonl_files = [str(f) for f in json_files]
        if not self.parquet_shards and not self.jsonl_files:
            raise FileNotFoundError(f"No readable text records in {path}")

    def __getstate__(self):
        return {"parquet_shards": self.parquet_shards, "jsonl_files": self.jsonl_files, "_max_cache": self._max_cache}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache = OrderedDict()

    def _load_parquet(self, path: str):
        import pyarrow.parquet as pq
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        while len(self._cache) >= self._max_cache:
            self._cache.popitem(last=False)
        table = pq.read_table(path)
        self._cache[path] = table
        return table

    def sample_text(self, rng: random.Random) -> str:
        total_pq = sum(s["n_rows"] for s in self.parquet_shards)
        if self.parquet_shards and (not self.jsonl_files or rng.random() < 0.95):
            u = rng.randrange(max(1, total_pq))
            for sh in self.parquet_shards:
                if u < sh["n_rows"]:
                    table = self._load_parquet(sh["path"])
                    row = table.slice(int(u), 1).to_pylist()[0]
                    return _extract_text_from_record(row)
                u -= sh["n_rows"]
        jf = self.jsonl_files[rng.randrange(len(self.jsonl_files))]
        key = f"jsonl::{jf}"
        lines = self._cache.get(key)
        if lines is None:
            while len(self._cache) >= self._max_cache:
                self._cache.popitem(last=False)
            with open(jf, "r", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
            self._cache[key] = lines
        else:
            self._cache.move_to_end(key)
        if not lines:
            return ""
        line = lines[rng.randrange(len(lines))]
        try:
            rec = json.loads(line)
            return _extract_text_from_record(rec)
        except Exception:
            return line


class TextMixDataset(Dataset):
    """Pure-text sequences (zero sensory tokens) from smol-smoltalk jsonl/parquet."""

    def __init__(self, text_path: str, tok, num_ticks: int = 20, max_w_per_tick: int = 12, length: int = 100000):
        self.store = TextRecordStore(text_path)
        self.tok = tok
        self.num_ticks = int(num_ticks)
        self.max_w_per_tick = max(1, int(max_w_per_tick))
        self.length = int(length)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        rng = random.Random((int(idx) * 1000003) ^ (os.getpid() * 9176) ^ (time.time_ns() & 0xFFFFFFFF))
        text = ""
        for _ in range(4):
            try:
                text = self.store.sample_text(rng)
                if text.strip():
                    break
            except Exception:
                text = ""
        ids = self.tok.encode(text, add_special_tokens=False) if text else []
        if not ids:
            ids = [int(getattr(self.tok, "eos_token_id", 0) or 0)]
        cap = self.num_ticks * self.max_w_per_tick
        ids = ids[:cap]
        chunks = [ids[i : i + self.max_w_per_tick] for i in range(0, len(ids), self.max_w_per_tick)]
        if not chunks:
            chunks = [[int(getattr(self.tok, "eos_token_id", 0) or 0)]]
        return {
            "v_patches": None,
            "a_feats": None,
            "frames": None,
            "wav": None,
            "num_ticks": len(chunks),
            "tick_text": chunks,
            "is_rt": False,
            "drop_a": True,
            "clip_id": "text",
            "pure_text": True,
        }


class MixedTextDataset(Dataset):
    """Mix ~text_ratio pure-text samples into any media pretraining dataset."""

    def __init__(self, media_ds: Dataset, text_ds: Optional[Dataset], text_ratio: float):
        self.media_ds = media_ds
        self.text_ds = text_ds
        self.text_ratio = float(text_ratio)

    def __len__(self) -> int:
        return len(self.media_ds)

    def __getitem__(self, idx: int) -> dict:
        if self.text_ds is not None and self.text_ratio > 0.0:
            # Deterministic permutation over 0..99 gives exact ratio over sequential idx.
            u = ((int(idx) * 37) % 100) / 100.0
            if u < self.text_ratio:
                return self.text_ds[idx]
        return self.media_ds[idx]


class DynamicShardDataset(Dataset):
    """Live-discovering disk-shard consumer dataset.

    Scans <cache-dir>/<dataset>/shard_*.pt every refresh_interval_s (default 30s),
    samples datasets according to --mix renormalized over currently available
    datasets (warm-up safe), and keeps worker-local shard affinity + an mmap-backed
    LRU cache so 1 GB shards are never reloaded per sample.
    """

    def __init__(
        self,
        cache_dir,
        mix: "OrderedDict[str, float]",
        num_ticks: int = 20,
        refresh_interval_s: float = 30.0,
        rotate_every: int = 128,
        max_open_shards: int = 8,
        length: int = 1000000,
    ):
        self.cache_dir = Path(cache_dir)
        self.mix = OrderedDict(mix)
        self.num_ticks = int(num_ticks)
        self.refresh_interval_s = float(refresh_interval_s)
        self.rotate_every = max(1, int(rotate_every))
        self.max_open_shards = max(1, int(max_open_shards))
        self.length = int(length)
        self._shards: Dict[str, List[str]] = {k: [] for k in self.mix}
        self._last_scan = 0.0
        self._cache: "OrderedDict[str, dict]" = OrderedDict()
        self._active_shard: Dict[str, str] = {}
        self._active_count: Dict[str, int] = {}
        self._pid = os.getpid()

    def __getstate__(self):
        return {
            "cache_dir": str(self.cache_dir),
            "mix": self.mix,
            "num_ticks": self.num_ticks,
            "refresh_interval_s": self.refresh_interval_s,
            "rotate_every": self.rotate_every,
            "max_open_shards": self.max_open_shards,
            "length": self.length,
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.cache_dir = Path(self.cache_dir)
        self.mix = OrderedDict(self.mix)
        self._shards = {k: [] for k in self.mix}
        self._last_scan = 0.0
        self._cache = OrderedDict()
        self._active_shard = {}
        self._active_count = {}
        self._pid = os.getpid()

    def _reset_after_fork(self):
        if self._pid != os.getpid():
            self._cache = OrderedDict()
            self._active_shard = {}
            self._active_count = {}
            self._shards = {k: [] for k in self.mix}
            self._last_scan = 0.0
            self._pid = os.getpid()

    def refresh(self, force: bool = False):
        now = time.time()
        if not force and (now - self._last_scan) < self.refresh_interval_s:
            return
        for ds in self.mix.keys():
            d = self.cache_dir / ds
            self._shards[ds] = sorted(str(p) for p in d.glob("shard_*.pt")) if d.is_dir() else []
        self._last_scan = now

    def available_datasets(self) -> List[str]:
        return [ds for ds in self.mix.keys() if self.mix[ds] > 0.0 and self._shards.get(ds)]

    def wait_for_shards(self, timeout: Optional[float] = None, poll_s: float = 5.0, verbose: bool = True) -> bool:
        t0 = time.time()
        last_log = -1e9
        self.refresh(force=True)
        while not self.available_datasets():
            now = time.time()
            if timeout is not None and timeout > 0 and (now - t0) >= timeout:
                if verbose:
                    print(f"[cache] timed out after {timeout:.0f}s waiting for first shard in {self.cache_dir}", flush=True)
                return False
            if verbose and (now - last_log) >= 30.0:
                print(f"[cache] waiting for first training shard under {self.cache_dir}/ ({'/'.join(self.mix.keys())}) ... elapsed={now - t0:.0f}s", flush=True)
                last_log = now
            time.sleep(poll_s)
            self.refresh(force=True)
        if verbose:
            counts = {ds: len(self._shards[ds]) for ds in self.mix}
            print(f"[cache] found training shards after {time.time() - t0:.0f}s: {counts}", flush=True)
        return True

    def __len__(self) -> int:
        return self.length

    def _load_shard(self, path: str) -> dict:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        while len(self._cache) >= self.max_open_shards:
            self._cache.popitem(last=False)
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        self._cache[path] = obj
        return obj

    def _pick_shard(self, ds: str, rng: random.Random) -> str:
        shard_list = self._shards[ds]
        active = self._active_shard.get(ds)
        count = self._active_count.get(ds, 0)
        if active is not None and active in shard_list and count < self.rotate_every:
            self._active_count[ds] = count + 1
            return active
        candidates = [p for p in shard_list if p != active] or shard_list
        chosen = candidates[rng.randrange(len(candidates))]
        self._active_shard[ds] = chosen
        self._active_count[ds] = 1
        return chosen

    def __getitem__(self, idx: int) -> dict:
        self._reset_after_fork()
        self.refresh()
        avail = self.available_datasets()
        while not avail:
            time.sleep(1.0)
            self.refresh(force=True)
            avail = self.available_datasets()
        weighted = [(ds, self.mix[ds]) for ds in avail if self.mix.get(ds, 0.0) > 0.0]
        if not weighted:
            weighted = [(ds, 1.0) for ds in avail]
        total_w = sum(w for _, w in weighted)
        rng = random.Random((int(idx) * 1000003) ^ (os.getpid() * 9176) ^ (int(time.time() * 1000000) & 0xFFFFFFFF))
        u = rng.random() * total_w
        acc = 0.0
        chosen_ds = weighted[-1][0]
        for ds, w in weighted:
            acc += w
            if u <= acc:
                chosen_ds = ds
                break
        last_err = None
        for _ in range(8):
            try:
                path = self._pick_shard(chosen_ds, rng)
                shard = self._load_shard(path)
                clips = shard.get("clips") or []
                if not clips:
                    self._shards[chosen_ds] = [p for p in self._shards[chosen_ds] if p != path]
                    if not self._shards[chosen_ds]:
                        break
                    continue
                clip = clips[rng.randrange(len(clips))]
                return _cache_clip_to_sample(clip)
            except Exception as e:
                last_err = e
                self._shards[chosen_ds] = [p for p in self._shards[chosen_ds] if p != path]
                if not self._shards[chosen_ds]:
                    break
        # Fall back to any other available dataset if chosen one failed/emptied.
        for ds in self.available_datasets():
            try:
                path = self._shards[ds][rng.randrange(len(self._shards[ds]))]
                clips = self._load_shard(path).get("clips") or []
                if clips:
                    return _cache_clip_to_sample(clips[rng.randrange(len(clips))])
            except Exception as e:
                last_err = e
        raise RuntimeError(f"No readable cached clip in {self.cache_dir} (mix={dict(self.mix)}): {last_err}")


class CacheValDataset(Dataset):
    """Held-out validation dataset reading <cache-dir>/realtalk_val/shard_*.pt (mmap)."""

    def __init__(self, dataset_dir, num_ticks: int = 20):
        self.dataset_dir = Path(dataset_dir)
        self.num_ticks = int(num_ticks)
        self._shards: List[dict] = []
        self._index: List[Tuple[int, int]] = []
        self._paths: List[str] = []
        shard_paths = sorted(str(p) for p in self.dataset_dir.glob("shard_*.pt")) if self.dataset_dir.is_dir() else []
        for p in shard_paths:
            try:
                try:
                    shard = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
                except Exception:
                    shard = torch.load(p, map_location="cpu", weights_only=False)
            except Exception:
                continue
            clips = shard.get("clips") or []
            if not clips:
                continue
            si = len(self._shards)
            self._shards.append(shard)
            self._paths.append(p)
            for ci in range(len(clips)):
                self._index.append((si, ci))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        si, ci = self._index[idx]
        clip = self._shards[si]["clips"][ci]
        return _cache_clip_to_sample(clip)


def collate_cache(batch: List[dict], audio_num_layers: int = 1, n_a: int = 6) -> dict:
    max_t = max(b["num_ticks"] for b in batch)
    max_wav = max_t * 24
    a_feats = torch.zeros(len(batch), max_wav, 768, dtype=torch.float16)
    for i, b in enumerate(batch):
        af = b.get("a_feats")
        if af is not None and af.numel() > 0:
            n = min(int(af.shape[0]), max_wav)
            a_feats[i, :n] = af[:n].to(torch.float16)
    v_patches_list = []
    for b in batch:
        vp = b.get("v_patches")
        v_patches_list.append(vp.to(torch.float16) if (vp is not None and vp.numel() > 0) else None)
    out = {
        "v_patches_list": v_patches_list,
        "a_feats": a_feats,
        "ticks_per_clip": [b["num_ticks"] for b in batch],
        "tick_text_ids": [b["tick_text"] for b in batch],
        "is_rt": torch.tensor([b["is_rt"] for b in batch], dtype=torch.bool),
        "drop_a": torch.tensor([bool(b.get("drop_a", False)) for b in batch], dtype=torch.bool),
        "pure_text_mask": [bool(b.get("pure_text", False)) for b in batch],
    }
    if int(audio_num_layers) > 1:
        L = int(audio_num_layers)
        n_a = max(1, int(n_a))
        max_frames = max_t * n_a
        a_ml13 = torch.zeros(len(batch), max_frames, L, 768, dtype=torch.float16)
        for i, b in enumerate(batch):
            aml = b.get("a_ml13")
            if aml is None or (not torch.is_tensor(aml)) or aml.numel() == 0:
                continue
            aml = aml.to(torch.float16)
            if aml.ndim == 2 and aml.shape[1] == L * 768:
                aml = aml.reshape(aml.shape[0], L, 768)
            if aml.ndim != 3 or aml.shape[1] != L or aml.shape[2] != 768:
                continue
            n = min(int(aml.shape[0]), max_frames)
            a_ml13[i, :n] = aml[:n]
        out["a_ml13"] = a_ml13
    return out


@torch.inference_mode()
def eval_heldout_realtalk(model: MimirV12Live, loader: DataLoader, eot_id: int, device: torch.device, max_seq_len: int, v_cut_cos_thresh: float = 0.50, v_flow_huber_beta: float = 1.0, xmodal_a2v_centered: bool = False) -> dict:
    model.eval()
    results = {}
    for name, drop_v, drop_a in [("full_VA", False, False), ("blind_A", True, False), ("deaf_V", False, True), ("text_only", True, True)]:
        sum_lm = 0.0; sum_v = 0.0; sum_a = 0.0
        sum_vc = 0.0; sum_ac = 0.0; sum_ar = 0.0; nb = 0; nv = 0; na = 0; nar = 0
        for b in loader:
            B = len(b["ticks_per_clip"])
            dv = torch.full((B,), drop_v, dtype=torch.bool, device=device)
            da = torch.full((B,), drop_a, dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if "v_patches_list" in b:
                    out = model.forward_batch(
                        None, None, b["ticks_per_clip"], b["tick_text_ids"], eot_id,
                        drop_v_mask=dv, drop_a_mask=da, max_seq_len=max_seq_len,
                        v_patches_list=b["v_patches_list"], a_feats=b["a_feats"].to(device),
                        a_ml13=b.get("a_ml13").to(device) if b.get("a_ml13") is not None else None,
                        v_cut_cos_thresh=v_cut_cos_thresh, v_flow_huber_beta=v_flow_huber_beta,
                        pure_text_mask=b.get("pure_text_mask"),
                        xmodal_a2v_centered=xmodal_a2v_centered,
                    )
                else:
                    out = model.forward_batch(b["frames_list"], b["wavs"].to(device), b["ticks_per_clip"], b["tick_text_ids"], eot_id, drop_v_mask=dv, drop_a_mask=da, max_seq_len=max_seq_len, v_cut_cos_thresh=v_cut_cos_thresh, v_flow_huber_beta=v_flow_huber_beta, pure_text_mask=b.get("pure_text_mask"), xmodal_a2v_centered=xmodal_a2v_centered)
            sum_lm += float(out["l_lm"].item()); nb += 1
            if bool(out["has_v"].item()):
                sum_v += float(out["l_v"].item()); nv += 1
                sum_vc += float(out.get("l_v_copy", torch.zeros((), device=device)).item())
            if bool(out["has_a"].item()):
                sum_a += float(out["l_a"].item()); na += 1
                sum_ac += float(out.get("l_a_copy", torch.zeros((), device=device)).item())
                if "l_a_recon" in out:
                    sum_ar += float(out["l_a_recon"].item()); nar += 1
        avg_lm = sum_lm / max(1, nb)
        avg_v = sum_v / max(1, nv) if nv else 0.0
        avg_a = sum_a / max(1, na) if na else 0.0
        avg_vc = sum_vc / max(1, nv) if nv else 0.0
        avg_ac = sum_ac / max(1, na) if na else 0.0
        avg_ar = sum_ar / max(1, nar) if nar else 0.0
        v_skill = (1.0 - avg_v / max(avg_vc, 1e-8)) if (nv and avg_vc > 0.0) else 0.0
        a_skill = (1.0 - avg_a / max(avg_ac, 1e-8)) if (na and avg_ac > 0.0) else 0.0
        results[name] = {
            "ppl": round(math.exp(min(20.0, avg_lm)), 3),
            "lm_loss": round(avg_lm, 4),
            "v_flow": round(avg_v, 4),
            "a_flow": round(avg_a, 4),
            "a_recon": round(avg_ar, 4),
            "v_skill": round(float(v_skill), 4),
            "a_skill": round(float(a_skill), 4),
        }
    return results


def _xmodal_auroc_pairwise(pos_err: np.ndarray, neg_err: np.ndarray) -> Tuple[float, float]:
    """Pairwise accuracy + AUROC where lower error means 'more matched'."""
    pos = np.asarray(pos_err, dtype=np.float64)
    neg = np.asarray(neg_err, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.0, 0.0
    pair_acc = float(np.mean(pos < neg))
    scores = np.concatenate([-pos, -neg])
    labels = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    sum_pos_ranks = float(ranks[labels == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / max(1.0, n_pos * n_neg)
    return pair_acc, float(auc)


def _xmodal_tick_r1(pred: np.ndarray, tgt: np.ndarray) -> Tuple[int, int, int]:
    """Within-clip tick retrieval: returns (r1_hits, r5_hits, n_ticks)."""
    if pred.shape[0] == 0:
        return 0, 0, 0
    pn = pred / np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-8)
    tn = tgt / np.maximum(np.linalg.norm(tgt, axis=-1, keepdims=True), 1e-8)
    sims = pn @ tn.T
    n = int(pn.shape[0])
    r1_hits = 0
    r5_hits = 0
    for t in range(n):
        row = sims[t]
        rank = int((row > row[t] + 1e-12).sum()) + 1
        r1_hits += int(rank <= 1)
        r5_hits += int(rank <= min(5, n))
    return r1_hits, r5_hits, n


def _xmodal_mse_cos(pred: np.ndarray, tgt: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[float, float]:
    if mask is None:
        mask = np.ones(pred.shape[0], dtype=bool)
    if pred.shape[0] == 0 or not bool(mask.any()):
        return 0.0, 0.0
    p = pred[mask].astype(np.float64)
    t = tgt[mask].astype(np.float64)
    mse = float(np.mean((p - t) ** 2))
    pn = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-12)
    tn = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
    cos = float(np.mean(np.sum(pn * tn, axis=-1)))
    return mse, cos


@torch.inference_mode()
def evaluate_xmodal_surprise(
    model: MimirV12Live,
    loader: DataLoader,
    eot_id: int,
    device: torch.device,
    max_seq_len: int,
    max_clips: int = 64,
    shift_seconds: float = 2.5,
    xmodal_a2v_centered: bool = False,
    nce_temp: float = 0.07,
) -> dict:
    """Zero-leakage live zero-shot cross-modal state surprise + within-clip tick R@1.

    Strictly masks target modality input AND text input on held-out realtalk_val,
    using deterministic +-2.5s shift (even=+2.5s, odd=-2.5s) and swap=(i+17)%N.
    """
    model.eval()
    shift_ticks_mag = int(round(float(shift_seconds) / 0.5))
    shift_samples_mag = int(round(float(shift_seconds) * 16000.0))
    clips: List[dict] = []
    for b in loader:
        ticks_b = b["ticks_per_clip"]
        B = len(ticks_b)
        for i in range(B):
            if len(clips) >= max_clips:
                break
            T = int(ticks_b[i])
            if T <= 0:
                continue
            idx = len(clips)
            shift_ticks = shift_ticks_mag if (idx % 2 == 0) else -shift_ticks_mag
            shift_samples = shift_samples_mag if (idx % 2 == 0) else -shift_samples_mag
            text_ids = b["tick_text_ids"][i]
            if "v_patches_list" in b:
                vp = b["v_patches_list"][i]
                aml_all = b.get("a_ml13")
                if vp is None or aml_all is None:
                    continue
                vp = vp[:T]
                aml = aml_all[i][: T * model.N_A]
                if vp.shape[0] < T or aml.shape[0] < T * model.N_A:
                    continue
                vp_c = vp.to(torch.float16).cpu().contiguous()
                aml_c = aml.to(torch.float16).cpu().contiguous()
                aml_shift_c = torch.roll(aml_c, shifts=shift_ticks * model.N_A, dims=0).contiguous()
            else:
                fr = b["frames_list"][i]
                wav = b["wavs"][i][: T * 8000].to(device)
                if fr is None or fr.shape[0] < T:
                    continue
                with torch.no_grad():
                    vp, _ = model.extract_live_vision(fr[:T].to(device))
                    aml = model.extract_live_audio_ml13(wav.unsqueeze(0), T)[0]
                    wav_shift = torch.roll(wav, shifts=shift_samples, dims=0)
                    aml_shift = model.extract_live_audio_ml13(wav_shift.unsqueeze(0), T)[0]
                vp_c = vp.to(torch.float16).cpu().contiguous()
                aml_c = aml.to(torch.float16).cpu().contiguous()
                aml_shift_c = aml_shift.to(torch.float16).cpu().contiguous()
            clips.append({
                "T": T,
                "tick_text_ids": text_ids,
                "v_patches": vp_c,
                "a_ml13": aml_c,
                "a_ml13_shift": aml_shift_c,
                "shift_ticks": shift_ticks,
            })
        if len(clips) >= max_clips:
            break
    n_val = len(clips)
    empty_dir = {
        "sync_acc": 0.0, "sync_auroc": 0.0, "swap_auroc": 0.0, "swap_acc": 0.0,
        "tick_r1": 0.0, "tick_r5": 0.0, "n_clips": 0,
    }
    result = {"v2a": dict(empty_dir), "a2v": dict(empty_dir)}
    if n_val < 2:
        return result

    def _audio_targets(a_ml13: torch.Tensor, T: int) -> np.ndarray:
        normed = model.normalize_audio_ml13(a_ml13.to(device).unsqueeze(0), T)
        # [1, T, N_A, L, 768] -> mean over N_A and all 13 layers -> [T, 768]
        return normed[0].float().mean(dim=(1, 2)).detach().cpu().numpy()

    def _vision_targets(vp: torch.Tensor, T: int) -> Tuple[np.ndarray, np.ndarray]:
        vt = model.patches_to_flow_target(vp[:T].to(device))
        vstate = F.layer_norm(vt.float().mean(dim=1), (768,))
        if xmodal_a2v_centered:
            dyn = vstate - vstate.mean(dim=0, keepdim=True)
            norms = torch.linalg.vector_norm(dyn, dim=-1)
            active = norms >= 1e-4
            unit = F.normalize(dyn, dim=-1, eps=1e-6) * active.to(dyn.dtype).unsqueeze(-1)
            return unit.detach().cpu().numpy(), active.detach().cpu().numpy()
        active = torch.ones(T, dtype=torch.bool, device=device)
        return vstate.detach().cpu().numpy(), active.cpu().numpy()

    def _run_pred(clip: dict, drop_v: bool, drop_a: bool):
        T = int(clip["T"])
        dv = torch.full((1,), bool(drop_v), dtype=torch.bool, device=device)
        da = torch.full((1,), bool(drop_a), dtype=torch.bool, device=device)
        dt = torch.full((1,), True, dtype=torch.bool, device=device)
        av = torch.ones((1,), dtype=torch.bool, device=device)
        aa = torch.ones((1,), dtype=torch.bool, device=device)
        vp = clip["v_patches"].to(device)
        aml = clip["a_ml13"].to(device).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.forward_batch(
                None, None, [T], [clip["tick_text_ids"]], eot_id,
                drop_v_mask=dv, drop_a_mask=da, max_seq_len=max_seq_len,
                v_patches_list=[vp], a_ml13=aml,
                v_cut_cos_thresh=0.50, v_flow_huber_beta=1.0,
                v_query_div_weight=0.0,
                cross_modal_masked_flow=False,
                cross_modal_masked_state=True,
                cross_modal_state_nce_weight=0.0,
                cross_modal_state_nce_temp=float(nce_temp),
                xmodal_a2v_centered=False,
                return_xmodal_state_preds=True,
                avail_v_mask=av, avail_a_mask=aa, drop_text_in_mask=dt,
            )
        return out["xmodal_state_preds"]

    def _pred_by_tick(preds: dict, key_pred: str, key_meta: str, T: int) -> np.ndarray:
        arr = np.full((T, 768), np.nan, dtype=np.float32)
        p = preds[key_pred].float().detach().cpu().numpy()
        meta = preds[key_meta].detach().cpu().numpy()
        for row, (m, t) in enumerate(meta.reshape(-1, 2)):
            tt = int(t)
            if 0 <= tt < T and row < p.shape[0]:
                arr[tt] = p[row]
        return arr

    v2a_entries: List[dict] = []
    a2v_entries: List[dict] = []
    preds_v2a = [_run_pred(c, False, True) for c in clips]
    preds_a2v = [_run_pred(c, True, False) for c in clips]

    for i, clip in enumerate(clips):
        T = int(clip["T"])
        j = (i + 17) % n_val
        partner = clips[j]
        # ---- V -> A_t (no audio input, no text input; targets are WavLM states) ----
        p_v2a = _pred_by_tick(preds_v2a[i], "v2a_pred_tick", "v2a_meta", T)
        p_mask = ~np.isnan(p_v2a[:, 0])
        if bool(p_mask.any()):
            tgt_a_m = _audio_targets(clip["a_ml13"], T)
            tgt_a_s = _audio_targets(partner["a_ml13"], T)
            tgt_a_sh = _audio_targets(clip["a_ml13_shift"], T)
            e_v2a = {"mse": {}, "cos": {}}
            for tag, tgt in (("matched", tgt_a_m), ("swapped", tgt_a_s), ("shifted", tgt_a_sh)):
                mse, cos = _xmodal_mse_cos(p_v2a, tgt, p_mask)
                e_v2a["mse"][tag] = mse
                e_v2a["cos"][tag] = cos
            r1, r5, nt = _xmodal_tick_r1(p_v2a[p_mask], tgt_a_m[p_mask])
            v2a_entries.append({
                "err": e_v2a,
                "tick_pred": p_v2a[p_mask],
                "tick_tgt": tgt_a_m[p_mask],
                "r1": r1, "r5": r5, "nt": nt,
            })
        # ---- A -> V_t (no vision input, no text input; targets are DINOv2 states) ----
        p_a2v = _pred_by_tick(preds_a2v[i], "a2v_pred_tick", "a2v_meta", T)
        p_mask_v = ~np.isnan(p_a2v[:, 0])
        if bool(p_mask_v.any()):
            v_shift = torch.roll(clip["v_patches"], shifts=int(clip["shift_ticks"]), dims=0)
            tgt_v = {}
            act_v = {}
            valid_all = True
            for tag, vp_tag in (("matched", clip["v_patches"]), ("swapped", partner["v_patches"]), ("shifted", v_shift)):
                tv, av = _vision_targets(vp_tag, T)
                mask_tag = p_mask_v & av.astype(bool)
                if not bool(mask_tag.any()):
                    valid_all = False
                    break
                mse, cos = _xmodal_mse_cos(p_a2v, tv, mask_tag)
                tgt_v[tag] = (tv, av, mask_tag, mse, cos)
            if valid_all:
                e_a2v = {"mse": {}, "cos": {}}
                for tag in ("matched", "swapped", "shifted"):
                    tv, av, mask_tag, mse, cos = tgt_v[tag]
                    e_a2v["mse"][tag] = mse
                    e_a2v["cos"][tag] = cos
                tv_m, av_m, mask_m, _, _ = tgt_v["matched"]
                r1, r5, nt = _xmodal_tick_r1(p_a2v[mask_m], tv_m[mask_m])
                a2v_entries.append({
                    "err": e_a2v,
                    "tick_pred": p_a2v[mask_m],
                    "tick_tgt": tv_m[mask_m],
                    "r1": r1, "r5": r5, "nt": nt,
                })

    def _summarize(entries: List[dict], metric_key: str) -> dict:
        if not entries:
            return dict(empty_dir)
        m_mse = np.array([e["err"]["mse"]["matched"] for e in entries], dtype=np.float64)
        m_cos = np.array([e["err"]["cos"]["matched"] for e in entries], dtype=np.float64)
        s_mse = np.array([e["err"]["mse"]["swapped"] for e in entries], dtype=np.float64)
        s_cos = np.array([e["err"]["cos"]["swapped"] for e in entries], dtype=np.float64)
        sh_mse = np.array([e["err"]["mse"]["shifted"] for e in entries], dtype=np.float64)
        sh_cos = np.array([e["err"]["cos"]["shifted"] for e in entries], dtype=np.float64)
        if metric_key == "cos":
            swap_acc, swap_auc = _xmodal_auroc_pairwise(1.0 - m_cos, 1.0 - s_cos)
            sync_acc, sync_auc = _xmodal_auroc_pairwise(1.0 - m_cos, 1.0 - sh_cos)
        else:
            swap_acc, swap_auc = _xmodal_auroc_pairwise(m_mse, s_mse)
            sync_acc, sync_auc = _xmodal_auroc_pairwise(m_mse, sh_mse)
        n_ticks = sum(int(e["nt"]) for e in entries)
        r1 = sum(int(e["r1"]) for e in entries) / max(1, n_ticks)
        r5 = sum(int(e["r5"]) for e in entries) / max(1, n_ticks)
        return {
            "sync_acc": round(float(sync_acc), 4),
            "sync_auroc": round(float(sync_auc), 4),
            "swap_acc": round(float(swap_acc), 4),
            "swap_auroc": round(float(swap_auc), 4),
            "tick_r1": round(float(r1), 4),
            "tick_r5": round(float(r5), 4),
            "n_clips": len(entries),
            "n_ticks": n_ticks,
        }

    result["v2a"] = _summarize(v2a_entries, "cos")
    result["a2v"] = _summarize(a2v_entries, "cos")
    return result


def compute_lr_scale(
    step: int,
    total_steps: int,
    start_step: int = 0,
    reset_lr_schedule: bool = False,
    warmup_steps: int = 200,
    resume_warmup_steps: int = 100,
) -> float:
    """LR multiplier schedule.

    Legacy behavior (reset_lr_schedule=False) is preserved exactly:
      warm up linearly 0 -> 1 over steps [0..warmup_steps], then cosine decay 1 -> 0.1.
    On resume with reset_lr_schedule=True, the schedule is re-anchored at start_step:
      fast linear warmup 0.1 -> 1.0 over rel in [1..wu], then cosine decay 1.0 -> 0.1
      over rel in [wu..span], where rel = step - start_step, span = total_steps - start_step.
    """
    if not reset_lr_schedule:
        if step <= warmup_steps:
            return step / float(warmup_steps)
        return 0.1 + 0.9 * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))
        )
    rel = step - start_step
    span = max(1, total_steps - start_step)
    wu = min(resume_warmup_steps, max(1, span // 4))
    if rel <= 0:
        return 0.1
    if rel >= span:
        return 0.1
    if rel <= wu:
        return 0.1 + 0.9 * (rel / float(max(1, wu)))
    frac = (rel - wu) / float(max(1, span - wu))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--realtalk-dir", default="data/raw_realtalk")
    ap.add_argument("--multidialog-dir", default="data/raw_multidialog")
    ap.add_argument("--multidialog-prob", type=float, default=0.20)
    ap.add_argument("--finevideo-dir", default="data/raw_finevideo")
    ap.add_argument("--finevideo-prob", type=float, default=0.35)
    ap.add_argument("--stress-prob", type=float, default=0.15)
    ap.add_argument("--resume", default=None, help="Path to checkpoint .pt to resume trainable weights + step counter")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--num-ticks", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--freeze-backbone-steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--out-dir", default="checkpoints/v12_smollm2_360m_live")
    ap.add_argument("--wandb-name", default="v12-360m-live-fovea16-wavlm24hz")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--cache-dir", default=None, help="Consumer mode: read full-res pre-extracted shards from <cache-dir>/<dataset>/shard_*.pt (no DINOv2/WavLM on GPU)")
    ap.add_argument("--mix", default="finevideo:0.35,realtalk:0.30,multidialog:0.20,stress17k:0.15", help="Consumer dataset mix name:weight,...")
    ap.add_argument("--cache-refresh-s", type=float, default=30.0, help="Seconds between dynamic shard directory rescans")
    ap.add_argument("--cache-rotate", type=int, default=128, help="Samples per worker shard before rotating to a fresh shard")
    ap.add_argument("--cache-max-open-shards", type=int, default=8, help="Worker-local mmap shard LRU capacity")
    ap.add_argument("--cache-wait-timeout", type=float, default=0.0, help="Startup wait timeout (s) for first shard; 0 = wait indefinitely")
    ap.add_argument("--v-cut-cos-thresh", type=float, default=0.50, help="Mask vision flow t->t+1 target on hard scene cuts (frame-level DINOv2 cosine sim < thresh); -1.0 disables")
    ap.add_argument("--v-flow-huber-beta", type=float, default=1.0, help="Smooth-L1/Huber beta for vision flow loss; 0.0 uses raw MSE")
    ap.add_argument("--p-drop-audio", type=float, default=0.0, help="Training-only per-sample probability to drop audio on A+V clips (keeps vision; mutually exclusive with vision drop)")
    ap.add_argument("--p-drop-vision", type=float, default=0.0, help="Training-only per-sample probability to drop vision on A+V clips (keeps audio; mutually exclusive with audio drop)")
    ap.add_argument("--vision-resampler", choices=["v1", "v2"], default="v1", help="Vision resampler architecture: v1 (legacy default) or v2 (anchored anti-collapse)")
    ap.add_argument("--v-query-div-weight", type=float, default=None, help="Weight for v2 xattn2 query diversity regularizer (default 0.02 when --vision-resampler v2, else 0.0)")
    ap.add_argument("--warmup-adapter-steps", type=int, default=0, help="On resume, freeze llm.* for this many steps after start_step while new adapters warm up")
    ap.add_argument("--a-flow-weight", type=float, default=1.0, help="Multiplies the audio flow-matching loss (a_flow) in total loss (default 1.0; 2.0 to prevent Layer-31 prosody stripping)")
    ap.add_argument("--a-flow-horizon-ticks", type=int, default=0, help="Auxiliary audio flow horizon in extra ticks: 0=legacy next-tick only; 1=+0.5s shifted target (t+2) via existing audio flow head (zero new params)")
    ap.add_argument("--reset-lr-schedule", action="store_true", default=False, help="On resume, re-anchor LR schedule at start_step (0.1->1.0 resume warmup, then cosine 1.0->0.1)")
    ap.add_argument("--resume-warmup-steps", type=int, default=100, help="Steps for resume LR warmup when --reset-lr-schedule is set")
    # ---- Mimir v13 Step 1 flags (all default OFF => 100% v12 backward compatible) ----
    ap.add_argument("--audio-target-hz", type=float, default=0.0, help="On-the-fly audio token rate: 0=keep native 24 Hz (12 tokens/tick), 12.0=2x avg-pool (6/tick), 8.0=3x avg-pool (4/tick)")
    ap.add_argument("--vision-num-queries", type=int, default=16, help="Vision tokens per 0.5s tick (default 16; e.g. 4 for 4-vis Foveal/pool2x2)")
    ap.add_argument("--vision-pool-mode", choices=["fovea", "pool2x2"], default="fovea", help="Vision front-end: fovea resampler (default) or direct 2x2 spatial avg pool -> 4 tokens")
    ap.add_argument("--delta-flow-target", action="store_true", default=False, help="Predict normalized change (x_{t+h}-x_t)/(rms+eps); input stays 100%% full real observations")
    ap.add_argument("--flow-horizons", type=str, default="1", help="Comma-separated flow horizons in ticks for BOTH v_flow and a_flow (default '1'; e.g. '1,2')")
    ap.add_argument("--cross-modal-infonce-weight", type=float, default=0.0, help="Bidirectional future in-clip hard-negative InfoNCE auxiliary loss weight (0=off)")
    ap.add_argument("--pair-swap-weight", type=float, default=0.0, help="In-batch A/V pair-swap auxiliary discrimination loss weight (0=off)")
    ap.add_argument("--text-mix-ratio", type=float, default=0.0, help="Fraction of pure-text steps mixed from --text-jsonl (e.g. 0.10 for 10%% smol-smoltalk retention)")
    ap.add_argument("--text-jsonl", "--text-path", dest="text_jsonl", default=None, help="Path to text .jsonl, .parquet file, or directory of parquet/jsonl (e.g. smol-smoltalk data dir)")
    ap.add_argument("--modality-decoupled-norm", action="store_true", default=False, help="Per-modality input LayerNorm pathways (V/A/W separate; default OFF)")
    ap.add_argument("--modality-lora-rank", type=int, default=0, help="Lightweight per-modality input LoRA rank (0=off)")
    ap.add_argument("--audio-num-layers", type=int, default=1, help="WavLM hidden-state layers: 1=legacy L12; 13=all L0..L12 (SALMONN-2 MLF)")
    ap.add_argument("--audio-ml-target-mode", choices=["l12", "all"], default="l12", help="Audio delta-flow target: l12 (legacy) or all layers via layer-conditioned flow head")
    ap.add_argument("--audio-ml-sample-layers", type=int, default=3, help="Layers sampled per step for --audio-ml-target-mode all (default 3)")
    ap.add_argument("--audio-ml-recon-weight", type=float, default=0.0, help="Weight for current-tick 13-layer WavLM reconstruction MSE (0=off)")
    ap.add_argument("--audio-ml-residual-skip", action="store_true", default=False, help="Learned residual skip wire around LLM for audio tokens")
    ap.add_argument("--audio-skip-inject-layer", type=int, default=-1, help="Inject audio residual skip mid-stack after this LLM layer (-1=legacy post-L31)")
    ap.add_argument("--cross-modal-masked-flow", action="store_true", default=False, help="v15: train masked V->dA and A->dV cross-modal predictive flow (default OFF)")
    ap.add_argument("--xmodal-flow-weight", type=float, default=0.5, help="Weight for v15 cross-modal masked flow losses (default 0.5)")
    ap.add_argument("--drop-text-input-prob", type=float, default=0.0, help="v15: probability to mask prior word input embeddings on A/V-dropped clips (default 0.0)")
    ap.add_argument("--vision-state-recon", action="store_true", default=False, help="v15b: add MLP head predicting current normalized DINOv2 pooled visual state V_t from masked vision hidden states (default OFF)")
    ap.add_argument("--cross-modal-masked-state", action="store_true", default=False, help="v15b: train masked V->A_t and A->V_t current-state reconstruction + optional tick InfoNCE (default OFF)")
    ap.add_argument("--xmodal-state-weight", type=float, default=0.5, help="Weight for v15b cross-modal masked state MSE+cos losses (default 0.5)")
    ap.add_argument("--xmodal-state-nce-weight", type=float, default=0.0, help="Weight for v15b within+cross-clip tick-level InfoNCE (default 0.0)")
    ap.add_argument("--xmodal-state-nce-temp", type=float, default=0.07, help="Temperature for v15b cross-modal state tick InfoNCE (default 0.07)")
    ap.add_argument("--xmodal-v2a-separate-head", action="store_true", default=False, help="v15: decouple Deaf-mode V->A_t state prediction + InfoNCE into dedicated xmodal_v2a_state_head MLP (never touches Full-mode audio_ml_recon_head; default OFF)")
    ap.add_argument("--xmodal-a2v-centered", action="store_true", default=False, help="v15: center A->V_t visual state targets per clip (subtract clip mean, L2-normalize, skip frozen ticks; default OFF)")
    ap.add_argument("--xmodal-v2a-nce-weight", type=float, default=None, help="v15: independent V->A_t tick InfoNCE weight (default None -> falls back to --xmodal-state-nce-weight)")
    ap.add_argument("--xmodal-val-max-clips", type=int, default=64, help="Max realtalk_val clips for live zero-shot cross-modal val (default 64)")
    ap.add_argument("--xmodal-a2v-nce-weight", type=float, default=None, help="v15: independent A->V_t tick InfoNCE weight (default None -> falls back to --xmodal-state-nce-weight)")
    ap.add_argument("--leading-space-text", action="store_true", default=False, help="v15: WDS tokenize_tick_text prepends natural BPE leading spaces to non-first ticks (default OFF for v14/v14.5 bit-identical compat)")
    ap.add_argument("--log-every", type=int, default=25, help="Log train running averages every N steps (default 25)")
    ap.add_argument("--save-every", type=int, default=0, help="Also save checkpoint every N steps (0=save only on --eval-every / final step)")
    # ---- Standardized Mimir WebDataset (raw MP4+FLAC+JSON, live frozen encoders) ----
    ap.add_argument("--wds-dir", default=None, help="Local mimir_wds root (raw WebDataset streaming; enables live DINOv2+WavLM)")
    ap.add_argument("--wds-hf-repo", default=None, help="Private HF dataset repo id for direct WebDataset HTTPS tar streaming")
    ap.add_argument("--wds-val-dir", default=None, help="Local WDS root/dir for held-out realtalk_val validation")
    ap.add_argument("--wds-val-hf-repo", default=None, help="HF dataset repo id for held-out realtalk_val validation")
    ap.add_argument("--wds-shuffle-buf", type=int, default=256, help="Per-worker raw-sample shuffle buffer size for WDS streaming")
    ap.add_argument("--wds-refresh-s", type=float, default=60.0, help="Seconds between rolling local WDS shard rescans (0 disables; default 60)")
    ap.add_argument("--wds-mix", default=None, help="Optional WDS dataset mix name:weight,... (default: all pretrain datasets in --wds-dir/--wds-hf-repo)")
    args = ap.parse_args()
    if args.v_query_div_weight is None:
        args.v_query_div_weight = 0.02 if args.vision_resampler == "v2" else 0.0
    if args.a_flow_weight < 0.0:
        raise ValueError(f"--a-flow-weight must be >= 0.0, got {args.a_flow_weight}")
    if args.a_flow_horizon_ticks < 0:
        raise ValueError(f"--a-flow-horizon-ticks must be >= 0, got {args.a_flow_horizon_ticks}")
    if not (0.0 <= args.audio_target_hz <= 24.0):
        raise ValueError(f"--audio-target-hz must be in [0, 24], got {args.audio_target_hz}")
    if args.vision_num_queries not in (1, 4, 16):
        raise ValueError(f"--vision-num-queries must be 1, 4 or 16, got {args.vision_num_queries}")
    if args.vision_pool_mode == "pool2x2" and args.vision_num_queries != 4:
        raise ValueError("--vision-pool-mode pool2x2 requires --vision-num-queries 4")
    if args.cross_modal_infonce_weight < 0.0:
        raise ValueError("--cross-modal-infonce-weight must be >= 0")
    if args.pair_swap_weight < 0.0:
        raise ValueError("--pair-swap-weight must be >= 0")
    if not (0.0 <= args.text_mix_ratio <= 1.0):
        raise ValueError("--text-mix-ratio must be in [0, 1]")
    if args.text_mix_ratio > 0.0:
        if not args.text_jsonl:
            raise ValueError("--text-mix-ratio > 0 requires --text-jsonl/--text-path")
        if not Path(args.text_jsonl).exists():
            raise FileNotFoundError(f"--text-jsonl path does not exist: {args.text_jsonl}")
    if args.modality_lora_rank < 0:
        raise ValueError("--modality-lora-rank must be >= 0")
    if args.audio_num_layers < 1:
        raise ValueError("--audio-num-layers must be >= 1")
    if args.audio_ml_target_mode == "all" and args.audio_num_layers < 2:
        raise ValueError("--audio-ml-target-mode all requires --audio-num-layers >= 2")
    if args.audio_ml_sample_layers < 1:
        raise ValueError("--audio-ml-sample-layers must be >= 1")
    if args.audio_ml_recon_weight < 0.0:
        raise ValueError("--audio-ml-recon-weight must be >= 0")
    if args.audio_ml_residual_skip and args.audio_num_layers < 2:
        raise ValueError("--audio-ml-residual-skip requires --audio-num-layers >= 2")
    if args.audio_skip_inject_layer < -1:
        raise ValueError("--audio-skip-inject-layer must be -1 or >= 0")
    if args.xmodal_flow_weight < 0.0:
        raise ValueError("--xmodal-flow-weight must be >= 0")
    if args.xmodal_state_weight < 0.0:
        raise ValueError("--xmodal-state-weight must be >= 0")
    if args.xmodal_state_nce_weight < 0.0:
        raise ValueError("--xmodal-state-nce-weight must be >= 0")
    if args.xmodal_v2a_nce_weight is None:
        args.xmodal_v2a_nce_weight = args.xmodal_state_nce_weight
    if args.xmodal_a2v_nce_weight is None:
        args.xmodal_a2v_nce_weight = args.xmodal_state_nce_weight
    if args.xmodal_v2a_nce_weight < 0.0:
        raise ValueError("--xmodal-v2a-nce-weight must be >= 0")
    if args.xmodal_a2v_nce_weight < 0.0:
        raise ValueError("--xmodal-a2v-nce-weight must be >= 0")
    if args.xmodal_state_nce_temp <= 0.0:
        raise ValueError("--xmodal-state-nce-temp must be > 0")
    if args.vision_state_recon and not args.cross_modal_masked_state:
        print("[MIMIR v12 LIVE] NOTE: --vision-state-recon enabled without --cross-modal-masked-state; head will exist but receive only zero (unused) loss unless cross-modal state is enabled", flush=True)
    if not (0.0 <= args.drop_text_input_prob <= 1.0):
        raise ValueError("--drop-text-input-prob must be in [0, 1]")
    if args.log_every < 1:
        raise ValueError("--log-every must be >= 1")
    if args.save_every < 0:
        raise ValueError("--save-every must be >= 0")
    if args.wds_refresh_s < 0.0:
        raise ValueError(f"--wds-refresh-s must be >= 0, got {args.wds_refresh_s}")
    if args.eval_every < 1:
        raise ValueError("--eval-every must be >= 1")
    try:
        flow_horizons_list = sorted(set(int(x.strip()) for x in args.flow_horizons.split(",") if x.strip()))
    except Exception as e:
        raise ValueError(f"Invalid --flow-horizons {args.flow_horizons!r}: {e}")
    if not flow_horizons_list or any(h < 1 for h in flow_horizons_list):
        raise ValueError(f"--flow-horizons must contain positive integers, got {args.flow_horizons!r}")
    args.flow_horizons = ",".join(str(h) for h in flow_horizons_list)

    rank, world_size, _, device = setup_ddp()
    is_main = rank == 0
    torch.manual_seed(42 + rank); random.seed(42 + rank); np.random.seed(42 + rank)

    wb = None
    if is_main and not args.no_wandb:
        import wandb
        wb = wandb.init(project="mimir", name=args.wandb_name, config=vars(args), tags=["v12-live", "fovea-16", "wavlm-24hz"])

    tok = AutoTokenizer.from_pretrained(args.llm)
    eot_id = tok.eos_token_id

    wds_mode = bool(args.wds_dir or args.wds_hf_repo)
    cache_mode = bool(args.cache_dir) and not wds_mode
    if bool(args.cache_dir) and wds_mode and is_main:
        print("[MIMIR v12 LIVE] NOTE: --wds-dir/--wds-hf-repo set; using WDS mode (ignoring --cache-dir)", flush=True)
    cache_root = Path(args.cache_dir) if cache_mode else None
    effective_audio_hz = args.audio_target_hz if args.audio_target_hz > 0.0 else (12.0 if args.audio_num_layers > 1 else 24.0)
    n_a_per_tick = max(1, int(round(effective_audio_hz * 0.5)))
    cache_collate = functools.partial(
        collate_cache, audio_num_layers=args.audio_num_layers, n_a=n_a_per_tick
    )
    train_ds = None
    val_ds = None
    train_loader = None
    val_loader = None

    if cache_mode:
        mix = parse_mix(args.mix)
        if is_main:
            print(f"[MIMIR v12 LIVE] CONSUMER cache mode: dir={cache_root} mix={dict(mix)} refresh={args.cache_refresh_s}s rotate={args.cache_rotate} | NO frozen DINOv2/WavLM | world={world_size}", flush=True)
        train_ds = DynamicShardDataset(
            cache_root,
            mix,
            num_ticks=args.num_ticks,
            refresh_interval_s=args.cache_refresh_s,
            rotate_every=args.cache_rotate,
            max_open_shards=args.cache_max_open_shards,
            length=args.steps * args.micro_bs * args.grad_accum + 1024,
        )
        if not train_ds.wait_for_shards(timeout=args.cache_wait_timeout, verbose=is_main):
            if is_main:
                print("[MIMIR v12 LIVE] ERROR: no cache shards available; aborting.", flush=True)
            if world_size > 1:
                dist.destroy_process_group()
            return
        if args.text_mix_ratio > 0.0:
            text_ds = TextMixDataset(args.text_jsonl, tok, num_ticks=args.num_ticks, max_w_per_tick=12, length=len(train_ds))
            train_ds = MixedTextDataset(train_ds, text_ds, args.text_mix_ratio)
            if is_main:
                print(f"[MIMIR v12 LIVE] text retention ON: ratio={args.text_mix_ratio:.2f} source={args.text_jsonl}", flush=True)
        train_loader = DataLoader(train_ds, batch_size=args.micro_bs, shuffle=True, num_workers=args.num_workers, pin_memory=True, collate_fn=cache_collate, persistent_workers=(args.num_workers > 0), prefetch_factor=(4 if args.num_workers > 0 else None))
    elif wds_mode:
        from mimir.wds_dataset import (
            DEFAULT_PRETRAIN_DATASETS,
            MimirWdsPretrainDataset,
            MimirWdsValDataset,
        )
        if is_main:
            print(f"[MIMIR v12 LIVE] STANDARDIZED WDS mode: dir={args.wds_dir} hf_repo={args.wds_hf_repo} | live DINOv2+WavLM | world={world_size}", flush=True)
        train_ds = MimirWdsPretrainDataset(
            wds_dir=args.wds_dir,
            hf_repo=args.wds_hf_repo,
            datasets=None if args.wds_mix else list(DEFAULT_PRETRAIN_DATASETS),
            mix=args.wds_mix,
            split="train",
            tokenizer=tok,
            num_ticks=args.num_ticks,
            shuffle_buf=args.wds_shuffle_buf,
            rank=rank,
            world_size=world_size,
            seed=42,
            refresh_interval_s=args.wds_refresh_s,
            preserve_leading_space=args.leading_space_text,
        )
        if is_main:
            print(f"[MIMIR v12 LIVE] WDS train datasets={dict(train_ds.weights)} samples~{len(train_ds)} refresh={train_ds.refresh_interval_s}s leading_space={args.leading_space_text}", flush=True)
        # Validation: explicit --wds-val-dir / --wds-val-hf-repo, else realtalk_val from the same source.
        val_wds_dir = args.wds_val_dir or (args.wds_dir if args.wds_dir else None)
        val_wds_hf = args.wds_val_hf_repo or (args.wds_hf_repo if not args.wds_val_dir else None)
        if val_wds_dir or val_wds_hf:
            try:
                val_ds = MimirWdsValDataset(
                    wds_dir=val_wds_dir,
                    hf_repo=val_wds_hf,
                    datasets=["realtalk_val"],
                    tokenizer=tok,
                    num_ticks=args.num_ticks,
                    shuffle_buf=0,
                    rank=0,
                    world_size=1,
                    seed=42,
                    refresh_interval_s=0.0,
                    preserve_leading_space=args.leading_space_text,
                )
                if is_main:
                    print(f"[MIMIR v12 LIVE] WDS val realtalk_val samples~{len(val_ds)}", flush=True)
            except Exception as e:
                val_ds = None
                if is_main:
                    print(f"[MIMIR v12 LIVE] WDS WARNING: realtalk_val unavailable ({e}); skipping validation", flush=True)
        if args.text_mix_ratio > 0.0:
            text_ds = TextMixDataset(args.text_jsonl, tok, num_ticks=args.num_ticks, max_w_per_tick=12, length=len(train_ds))
            train_ds = MixedTextDataset(train_ds, text_ds, args.text_mix_ratio)
            if is_main:
                print(f"[MIMIR v12 LIVE] text retention ON: ratio={args.text_mix_ratio:.2f} source={args.text_jsonl}", flush=True)
        train_loader = DataLoader(
            train_ds, batch_size=args.micro_bs, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_live,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=(4 if args.num_workers > 0 else None),
        )
        if val_ds is not None:
            val_loader = DataLoader(
                val_ds, batch_size=args.micro_bs, shuffle=False,
                num_workers=0, pin_memory=True, collate_fn=collate_live,
            )
    else:
        # Build strict zero-leakage train/eval datasets
        rt_train = build_realtalk_index(Path(args.realtalk_dir), heldout_only=False)
        rt_val = build_realtalk_index(Path(args.realtalk_dir), heldout_only=True)

        # Exclude StressTest & StressPresso sentences strictly from Stress-17K
        ev_keys = set()
        for hf_ev in ["slprl/StressTest", "slprl/StressPresso"]:
            ds_e = load_dataset(hf_ev, split="test")
            for col, feat in ds_e.features.items():
                if isinstance(feat, Audio): ds_e = ds_e.cast_column(col, Audio(decode=False))
            for r in ds_e:
                ev_keys.add(r["intonation"].replace("*", "").strip().lower())
        st_ds, st_pool = build_stress17k_pool(ev_keys)
        md_convs = build_multidialog_index(Path(args.multidialog_dir)) if args.multidialog_dir else []
        fv_shards = build_finevideo_index(Path(args.finevideo_dir)) if args.finevideo_dir else []

        rt_prob = max(0.0, 1.0 - args.stress_prob - args.multidialog_prob - args.finevideo_prob)
        if is_main:
            n_md_utts = sum(len(c) for c in md_convs)
            n_fv_rows = sum(int(s["n_rows"]) for s in fv_shards)
            print(f"[MIMIR v12 LIVE] FineVideo shards={len(fv_shards)} rows={n_fv_rows} | RealTalk train_vids={len(rt_train)}, val_vids={len(rt_val)} (0 overlap) | MultiDialog train_convs={len(md_convs)} utts={n_md_utts} (train/ only) | Stress-17K={len(st_pool)} (0 overlap) | mix=FV {args.finevideo_prob:.2f}/RT {rt_prob:.2f}/MD {args.multidialog_prob:.2f}/ST {args.stress_prob:.2f} | world={world_size}", flush=True)
            if args.finevideo_dir and not fv_shards:
                print(f"[MIMIR v12 LIVE] WARNING: no FineVideo parquet shards found in {args.finevideo_dir}; FineVideo share falls back to RealTalk", flush=True)

        train_ds = LiveMultimodalDataset(rt_train, st_ds, st_pool, tok, num_ticks=args.num_ticks, stress_prob=args.stress_prob, multidialog_convs=md_convs, multidialog_prob=args.multidialog_prob, finevideo_shards=fv_shards, finevideo_prob=args.finevideo_prob, length=args.steps * args.micro_bs * args.grad_accum + 1024)
        val_ds = LiveMultimodalDataset(rt_val, None, [], tok, num_ticks=args.num_ticks, deterministic_eval=True)

        if args.text_mix_ratio > 0.0:
            text_ds = TextMixDataset(args.text_jsonl, tok, num_ticks=args.num_ticks, max_w_per_tick=12, length=len(train_ds))
            train_ds = MixedTextDataset(train_ds, text_ds, args.text_mix_ratio)
            if is_main:
                print(f"[MIMIR v12 LIVE] text retention ON: ratio={args.text_mix_ratio:.2f} source={args.text_jsonl}", flush=True)
        train_loader = DataLoader(train_ds, batch_size=args.micro_bs, shuffle=True, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_live, persistent_workers=(args.num_workers > 0), prefetch_factor=(4 if args.num_workers > 0 else None))
        val_loader = DataLoader(val_ds, batch_size=args.micro_bs, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_live)

    model = MimirV12Live(
        hf_model_name=args.llm,
        grad_checkpoint=args.grad_checkpoint,
        load_frozen_encoders=not cache_mode,
        vision_resampler=args.vision_resampler,
        audio_target_hz=args.audio_target_hz,
        vision_num_queries=args.vision_num_queries,
        vision_pool_mode=args.vision_pool_mode,
        modality_decoupled_norm=args.modality_decoupled_norm,
        modality_lora_rank=args.modality_lora_rank,
        cross_modal_infonce_weight=args.cross_modal_infonce_weight,
        pair_swap_weight=args.pair_swap_weight,
        delta_flow_target=args.delta_flow_target,
        flow_horizons=args.flow_horizons,
        audio_num_layers=args.audio_num_layers,
        audio_ml_target_mode=args.audio_ml_target_mode,
        audio_ml_sample_layers=args.audio_ml_sample_layers,
        audio_ml_recon_weight=args.audio_ml_recon_weight,
        audio_ml_residual_skip=args.audio_ml_residual_skip,
        audio_skip_inject_layer=args.audio_skip_inject_layer,
        vision_state_recon=args.vision_state_recon,
        xmodal_v2a_separate_head=args.xmodal_v2a_separate_head,
        encoder_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    if device.type == "cpu":
        model.float()
    if world_size > 1:
        for p in model.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)

    # Optional resume: restore trainable weights + global step counter cleanly.
    start_step = 0
    best_val_ppl = 1e9
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        state = ckpt.get("state", ckpt)
        ckpt_resampler_version = resolve_resampler_version(ckpt)
        load_info = load_checkpoint_state_safe(model, state, ckpt_resampler_version=ckpt_resampler_version)
        start_step = int(ckpt.get("step", 0))
        prev_val = ckpt.get("val") or {}
        if isinstance(prev_val, dict) and isinstance(prev_val.get("full_VA"), dict):
            best_val_ppl = float(prev_val["full_VA"].get("ppl", 1e9))
        if is_main:
            warm_label = (
                f"{args.warmup_adapter_steps} steps after step {start_step}"
                if args.warmup_adapter_steps > 0 else "OFF"
            )
            print(
                f"[MIMIR v12 LIVE] resumed from {args.resume} at step={start_step} | "
                f"resampler {load_info['src_resampler_version']}->{load_info['target_resampler_version']} | "
                f"loaded={load_info['loaded']} (non_resampler={load_info['loaded_non_resampler']}) | "
                f"skipped_resampler={load_info['skipped_resampler_count']} "
                f"skipped_shape={load_info['skipped_shape_count']} "
                f"skipped_unexpected={load_info['skipped_unexpected_count']} | "
                f"missing_required={load_info['missing_required_count']} "
                f"missing_resampler={load_info['missing_resampler_count']} "
                f"missing_frozen={load_info['missing_frozen_encoder_count']} | "
                f"freeze_warmup={'SKIP' if start_step > args.freeze_backbone_steps else 'ACTIVE'} | "
                f"adapter_warmup={warm_label}",
                flush=True,
            )
            if load_info["skipped_resampler_keys"]:
                print(
                    f"[MIMIR v12 LIVE] skipped vision_resampler keys ({load_info['skipped_resampler_count']}): "
                    f"{load_info['skipped_resampler_keys']}",
                    flush=True,
                )
            if load_info["skipped_shape_keys"]:
                print(
                    f"[MIMIR v12 LIVE] skipped shape-mismatched keys ({load_info['skipped_shape_count']}): "
                    f"{load_info['skipped_shape_keys']}",
                    flush=True,
                )

    # Separate adapter/flow params (1.0x LR) vs LLM backbone (0.3x LR)
    llm_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("llm.")]
    new_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("llm.")]
    opt = torch.optim.AdamW([{"params": llm_p, "lr": 0.0}, {"params": new_p, "lr": args.lr}], weight_decay=0.01, betas=(0.9, 0.95))

    if is_main:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        n_tot = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[MIMIR v12 LIVE] trainable={n_train:.2f}M / total={n_tot:.2f}M | micro_bs={args.micro_bs} x accum={args.grad_accum} x gpus={world_size} = global_bs={args.micro_bs*args.grad_accum*world_size}", flush=True)

    it = iter(train_loader)
    t0 = time.time()
    steps_at_start = start_step
    out_dir = Path(args.out_dir)
    win_lm = deque(maxlen=25)
    win_v = deque(maxlen=25)
    win_a = deque(maxlen=25)
    win_v_cut = deque(maxlen=25)
    win_v_div = deque(maxlen=25)
    win_drop_a = deque(maxlen=25)
    win_drop_v = deque(maxlen=25)
    win_a_h = deque(maxlen=25)
    win_inf = deque(maxlen=25)
    win_pair = deque(maxlen=25)
    win_ar = deque(maxlen=25)
    win_v2a = deque(maxlen=25)
    win_a2v = deque(maxlen=25)
    win_v2a_state = deque(maxlen=25)
    win_a2v_state = deque(maxlen=25)
    win_v2a_nce = deque(maxlen=25)
    win_a2v_nce = deque(maxlen=25)
    last_ev = None

    for step in range(start_step + 1, args.steps + 1):
        model.train()
        if model.dino is not None:
            model.dino.eval()
        if model.wavlm is not None:
            model.wavlm.eval()
        # Backbone freeze warmup (absolute freeze-backbone-steps + relative adapter warmup after resume)
        adapter_warmup_active = (
            args.warmup_adapter_steps > 0 and step <= start_step + args.warmup_adapter_steps
        )
        bb_active = is_backbone_active(
            step, start_step=start_step,
            freeze_backbone_steps=args.freeze_backbone_steps,
            warmup_adapter_steps=args.warmup_adapter_steps,
        )
        bb_status = "ON" if bb_active else (
            "WRM" if (adapter_warmup_active and step > args.freeze_backbone_steps) else "FRZ"
        )
        for p in llm_p:
            p.requires_grad = bb_active

        scale = compute_lr_scale(
            step,
            args.steps,
            start_step=start_step,
            reset_lr_schedule=args.reset_lr_schedule,
            warmup_steps=200,
            resume_warmup_steps=args.resume_warmup_steps,
        )
        lr_bb = (args.lr * 0.3 * scale) if bb_active else 0.0
        lr_adapter = args.lr * scale
        opt.param_groups[0]["lr"] = lr_bb
        opt.param_groups[1]["lr"] = lr_adapter

        opt.zero_grad(set_to_none=True)
        acc = {"lm": 0.0, "v": 0.0, "a": 0.0, "a_h": 0.0, "a_recon": 0.0, "v_cut": 0.0, "v_div": 0.0, "inf": 0.0, "pair": 0.0, "v2a": 0.0, "a2v": 0.0, "v2a_state": 0.0, "a2v_state": 0.0, "v2a_nce": 0.0, "a2v_nce": 0.0}
        n_lm = 0; n_v = 0; n_a = 0; n_a_h = 0; n_a_recon = 0; n_v_cut = 0
        n_drop_a = 0; n_drop_v = 0; n_samples = 0; n_v2a = 0; n_a2v = 0
        n_v2a_state = 0; n_a2v_state = 0; n_v2a_nce = 0; n_a2v_nce = 0
        for _ in range(args.grad_accum):
            try:
                b = next(it)
            except StopIteration:
                it = iter(train_loader)
                b = next(it)
            B = len(b["ticks_per_clip"])
            is_rt = b["is_rt"].to(device)
            # 15% Blind + 15% Deaf baseline + optional --p-drop-audio/--p-drop-vision
            # training-only modality dropout (never applied in eval_heldout_realtalk).
            drop_v, drop_a = sample_modality_dropout(
                is_rt, b["drop_a"].to(device), args.p_drop_audio, args.p_drop_vision
            )
            n_drop_a += int(drop_a.sum().item())
            n_drop_v += int(drop_v.sum().item())
            n_samples += B
            drop_text_in = None
            if args.drop_text_input_prob > 0.0:
                dropped_av = is_rt & (drop_a | drop_v)
                drop_text_in = dropped_av & (torch.rand(B, device=device) < args.drop_text_input_prob)
            avail_v_mask = is_rt
            avail_a_mask = (~b["drop_a"].to(device)).bool()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if cache_mode:
                    out = model.forward_batch(
                        None, None, b["ticks_per_clip"], b["tick_text_ids"], eot_id,
                        drop_v_mask=drop_v, drop_a_mask=drop_a, max_seq_len=args.max_seq_len,
                        v_patches_list=b["v_patches_list"],
                        a_feats=b["a_feats"].to(device, non_blocking=True),
                        a_ml13=b.get("a_ml13").to(device, non_blocking=True) if b.get("a_ml13") is not None else None,
                        v_cut_cos_thresh=args.v_cut_cos_thresh,
                        v_flow_huber_beta=args.v_flow_huber_beta,
                        v_query_div_weight=args.v_query_div_weight,
                        a_flow_horizon_ticks=args.a_flow_horizon_ticks,
                        pure_text_mask=b.get("pure_text_mask"),
                        cross_modal_masked_flow=args.cross_modal_masked_flow,
                        avail_v_mask=avail_v_mask,
                        avail_a_mask=avail_a_mask,
                        drop_text_in_mask=drop_text_in,
                        cross_modal_masked_state=args.cross_modal_masked_state,
                        cross_modal_state_nce_weight=args.xmodal_state_nce_weight,
                        cross_modal_state_nce_temp=args.xmodal_state_nce_temp,
                        xmodal_a2v_centered=args.xmodal_a2v_centered,
                    )
                else:
                    out = model.forward_batch(
                        b["frames_list"], b["wavs"].to(device, non_blocking=True),
                        b["ticks_per_clip"], b["tick_text_ids"], eot_id,
                        drop_v_mask=drop_v, drop_a_mask=drop_a, max_seq_len=args.max_seq_len,
                        v_cut_cos_thresh=args.v_cut_cos_thresh,
                        v_flow_huber_beta=args.v_flow_huber_beta,
                        v_query_div_weight=args.v_query_div_weight,
                        a_flow_horizon_ticks=args.a_flow_horizon_ticks,
                        pure_text_mask=b.get("pure_text_mask"),
                        cross_modal_masked_flow=args.cross_modal_masked_flow,
                        avail_v_mask=avail_v_mask,
                        avail_a_mask=avail_a_mask,
                        drop_text_in_mask=drop_text_in,
                        cross_modal_masked_state=args.cross_modal_masked_state,
                        cross_modal_state_nce_weight=args.xmodal_state_nce_weight,
                        cross_modal_state_nce_temp=args.xmodal_state_nce_temp,
                        xmodal_a2v_centered=args.xmodal_a2v_centered,
                    )
                a_flow_total = out["l_a"]
                if args.a_flow_horizon_ticks > 0:
                    a_flow_total = a_flow_total + out["l_a_horizon"]
                loss = 1.0 * out["l_lm"] + 0.5 * out["l_v"] + 0.5 * args.a_flow_weight * a_flow_total + args.v_query_div_weight * out["l_v_div"]
                if args.audio_ml_recon_weight > 0.0:
                    loss = loss + args.audio_ml_recon_weight * out["l_a_recon"]
                if args.cross_modal_infonce_weight > 0.0:
                    loss = loss + args.cross_modal_infonce_weight * out["l_infonce"]
                if args.pair_swap_weight > 0.0:
                    loss = loss + args.pair_swap_weight * out["l_pair_swap"]
                if args.cross_modal_masked_flow:
                    xm_terms = []
                    if bool(out["has_v2a"].item()):
                        xm_terms.append(out["l_v2a"])
                    if bool(out["has_a2v"].item()):
                        xm_terms.append(out["l_a2v"])
                    if xm_terms:
                        loss = loss + args.xmodal_flow_weight * (sum(xm_terms) / len(xm_terms))
                if args.cross_modal_masked_state:
                    xms_terms = []
                    if bool(out["has_v2a_state"].item()):
                        xms_terms.append(out["l_v2a_state"])
                    if bool(out["has_a2v_state"].item()):
                        xms_terms.append(out["l_a2v_state"])
                    if xms_terms:
                        loss = loss + args.xmodal_state_weight * (sum(xms_terms) / len(xms_terms))
                    if (
                        args.xmodal_v2a_nce_weight == args.xmodal_state_nce_weight
                        and args.xmodal_a2v_nce_weight == args.xmodal_state_nce_weight
                    ):
                        # Legacy combined path (bit-identical when both flags fall back).
                        if args.xmodal_state_nce_weight > 0.0:
                            xmn_terms = []
                            if bool(out["has_v2a_nce"].item()):
                                xmn_terms.append(out["l_v2a_nce"])
                            if bool(out["has_a2v_nce"].item()):
                                xmn_terms.append(out["l_a2v_nce"])
                            if xmn_terms:
                                loss = loss + args.xmodal_state_nce_weight * (sum(xmn_terms) / len(xmn_terms))
                    else:
                        if args.xmodal_v2a_nce_weight > 0.0 and bool(out["has_v2a_nce"].item()):
                            loss = loss + args.xmodal_v2a_nce_weight * out["l_v2a_nce"]
                        if args.xmodal_a2v_nce_weight > 0.0 and bool(out["has_a2v_nce"].item()):
                            loss = loss + args.xmodal_a2v_nce_weight * out["l_a2v_nce"]
                # DDP unused-param safety guard
                if world_size > 1:
                    loss = loss + 0.0 * sum(p.sum() for p in model.parameters() if p.requires_grad)
                (loss / args.grad_accum).backward()
            acc["lm"] += float(out["l_lm"].item()); n_lm += 1
            if bool(out["has_v"].item()):
                acc["v"] += float(out["l_v"].item()); n_v += 1
            if bool(out["has_a"].item()):
                acc["a"] += float(out["l_a"].item()); n_a += 1
            if args.a_flow_horizon_ticks > 0 and bool(out["has_a_horizon"].item()):
                acc["a_h"] += float(out["l_a_horizon"].item()); n_a_h += 1
            if args.audio_ml_recon_weight > 0.0 and bool(out["has_a"].item()):
                acc["a_recon"] += float(out["l_a_recon"].item()); n_a_recon += 1
            acc["v_cut"] += float(out["v_cut_frac"].item()) if torch.is_tensor(out["v_cut_frac"]) else float(out["v_cut_frac"]); n_v_cut += 1
            if "l_v_div" in out:
                acc["v_div"] += float(out["l_v_div"].item())
            if args.cross_modal_infonce_weight > 0.0:
                acc["inf"] += float(out["l_infonce"].item())
            if args.pair_swap_weight > 0.0:
                acc["pair"] += float(out["l_pair_swap"].item())
            if args.cross_modal_masked_flow:
                if bool(out["has_v2a"].item()):
                    acc["v2a"] += float(out["l_v2a"].item()); n_v2a += 1
                if bool(out["has_a2v"].item()):
                    acc["a2v"] += float(out["l_a2v"].item()); n_a2v += 1
            if args.cross_modal_masked_state:
                if bool(out["has_v2a_state"].item()):
                    acc["v2a_state"] += float(out["l_v2a_state"].item()); n_v2a_state += 1
                if bool(out["has_a2v_state"].item()):
                    acc["a2v_state"] += float(out["l_a2v_state"].item()); n_a2v_state += 1
                if bool(out["has_v2a_nce"].item()):
                    acc["v2a_nce"] += float(out["l_v2a_nce"].item()); n_v2a_nce += 1
                if bool(out["has_a2v_nce"].item()):
                    acc["a2v_nce"] += float(out["l_a2v_nce"].item()); n_a2v_nce += 1

        if world_size > 1:
            for p in model.parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        # 25-step running averages (v_flow only over steps with vision targets; v_cut on every step).
        win_lm.append(acc["lm"] / max(1, n_lm))
        if n_v:
            win_v.append(acc["v"] / n_v)
        if n_a:
            win_a.append(acc["a"] / n_a)
        if n_a_h:
            win_a_h.append(acc["a_h"] / n_a_h)
        if n_a_recon:
            win_ar.append(acc["a_recon"] / n_a_recon)
        win_v_cut.append(acc["v_cut"] / max(1, n_v_cut))
        win_v_div.append(acc["v_div"] / max(1, n_lm))
        win_drop_a.append(n_drop_a / max(1, n_samples))
        win_drop_v.append(n_drop_v / max(1, n_samples))
        win_inf.append(acc["inf"] / max(1, n_lm))
        win_pair.append(acc["pair"] / max(1, n_lm))
        if n_v2a:
            win_v2a.append(acc["v2a"] / n_v2a)
        if n_a2v:
            win_a2v.append(acc["a2v"] / n_a2v)
        if n_v2a_state:
            win_v2a_state.append(acc["v2a_state"] / n_v2a_state)
        if n_a2v_state:
            win_a2v_state.append(acc["a2v_state"] / n_a2v_state)
        if n_v2a_nce:
            win_v2a_nce.append(acc["v2a_nce"] / n_v2a_nce)
        if n_a2v_nce:
            win_a2v_nce.append(acc["a2v_nce"] / n_a2v_nce)
        if is_main and args.log_every > 0 and step % args.log_every == 0:
            el = time.time() - t0
            log_lm = sum(win_lm) / max(1, len(win_lm))
            log_v = sum(win_v) / max(1, len(win_v))
            log_a = sum(win_a) / max(1, len(win_a))
            log_a_h = sum(win_a_h) / max(1, len(win_a_h)) if win_a_h else 0.0
            log_a_recon = sum(win_ar) / max(1, len(win_ar)) if win_ar else 0.0
            log_v_cut = sum(win_v_cut) / max(1, len(win_v_cut))
            log_v_div = sum(win_v_div) / max(1, len(win_v_div))
            log_drop_a = sum(win_drop_a) / max(1, len(win_drop_a))
            log_drop_v = sum(win_drop_v) / max(1, len(win_drop_v))
            log_inf = sum(win_inf) / max(1, len(win_inf))
            log_pair = sum(win_pair) / max(1, len(win_pair))
            log_v2a = sum(win_v2a) / max(1, len(win_v2a)) if win_v2a else 0.0
            log_a2v = sum(win_a2v) / max(1, len(win_a2v)) if win_a2v else 0.0
            log_v2a_state = sum(win_v2a_state) / max(1, len(win_v2a_state)) if win_v2a_state else 0.0
            log_a2v_state = sum(win_a2v_state) / max(1, len(win_a2v_state)) if win_a2v_state else 0.0
            log_v2a_nce = sum(win_v2a_nce) / max(1, len(win_v2a_nce)) if win_v2a_nce else 0.0
            log_a2v_nce = sum(win_a2v_nce) / max(1, len(win_a2v_nce)) if win_a2v_nce else 0.0
            horizon_s = f" | a_flow_h={log_a_h:.4f}" if args.a_flow_horizon_ticks > 0 else ""
            recon_s = f" | a_recon={log_a_recon:.4f}" if args.audio_ml_recon_weight > 0.0 else ""
            aux_s = ""
            if args.cross_modal_infonce_weight > 0.0:
                aux_s += f" | infonce={log_inf:.4f}"
            if args.pair_swap_weight > 0.0:
                aux_s += f" | pair_swap={log_pair:.4f}"
            if args.cross_modal_masked_flow:
                aux_s += f" | v2a_flow={log_v2a:.4f} | a2v_flow={log_a2v:.4f}"
            if args.cross_modal_masked_state:
                aux_s += f" | v2a_state={log_v2a_state:.4f} | a2v_state={log_a2v_state:.4f}"
                if args.xmodal_state_nce_weight > 0.0:
                    aux_s += f" | v2a_nce={log_v2a_nce:.4f} | a2v_nce={log_a2v_nce:.4f}"
            print(f"[v12] step={step:4d}/{args.steps} | lm={log_lm:.4f} | v_flow={log_v:.4f} | a_flow={log_a:.4f}{horizon_s}{recon_s} | v_cut={log_v_cut:.4f} | v_div={log_v_div:.4f}{aux_s} | drop_a={log_drop_a:.3f} | drop_v={log_drop_v:.3f} | lr_bb={lr_bb:.2e} | lr_adapter={lr_adapter:.2e} | bb={bb_status} | {el:.1f}s ({el/max(1, step - steps_at_start):.2f}s/st)", flush=True)
            if wb is not None:
                log_obj = {"train/lm_loss": log_lm, "train/v_flow": log_v, "train/a_flow": log_a, "train/v_cut_frac": log_v_cut, "train/v_query_div": log_v_div, "train/drop_audio_frac": log_drop_a, "train/drop_vision_frac": log_drop_v, "train/lr": lr_adapter, "train/lr_bb": lr_bb, "train/lr_adapter": lr_adapter}
                if args.a_flow_horizon_ticks > 0:
                    log_obj["train/a_flow_horizon"] = log_a_h
                if args.audio_ml_recon_weight > 0.0:
                    log_obj["train/a_recon"] = log_a_recon
                if args.cross_modal_infonce_weight > 0.0:
                    log_obj["train/infonce"] = log_inf
                if args.pair_swap_weight > 0.0:
                    log_obj["train/pair_swap"] = log_pair
                if args.cross_modal_masked_flow:
                    log_obj["train/v2a_flow"] = log_v2a
                    log_obj["train/a2v_flow"] = log_a2v
                if args.cross_modal_masked_state:
                    log_obj["train/v2a_state"] = log_v2a_state
                    log_obj["train/a2v_state"] = log_a2v_state
                    if args.xmodal_state_nce_weight > 0.0:
                        log_obj["train/v2a_nce"] = log_v2a_nce
                        log_obj["train/a2v_nce"] = log_a2v_nce
                wb.log(log_obj, step=step)

        do_eval = (step % args.eval_every == 0 or step == args.steps)
        do_save = do_eval or (args.save_every > 0 and step % args.save_every == 0)
        ev = None
        xmodal_ev = None
        if do_eval and is_main:
            xmodal_loader = None
            if cache_mode:
                val_root = cache_root / "realtalk_val"
                vds = CacheValDataset(val_root, num_ticks=args.num_ticks)
                if len(vds) > 0:
                    vloader = DataLoader(vds, batch_size=args.micro_bs, shuffle=False, num_workers=0, pin_memory=True, collate_fn=cache_collate)
                    ev = eval_heldout_realtalk(model, vloader, eot_id, device, args.max_seq_len, v_cut_cos_thresh=args.v_cut_cos_thresh, v_flow_huber_beta=args.v_flow_huber_beta, xmodal_a2v_centered=args.xmodal_a2v_centered)
                    xmodal_loader = vloader
                else:
                    print(f"[v12 VAL step={step}] WARNING: no realtalk_val shards in {val_root} yet; skipping validation", flush=True)
            elif val_ds is not None and len(val_ds) > 0:
                ev = eval_heldout_realtalk(model, val_loader, eot_id, device, args.max_seq_len, v_cut_cos_thresh=args.v_cut_cos_thresh, v_flow_huber_beta=args.v_flow_huber_beta, xmodal_a2v_centered=args.xmodal_a2v_centered)
                xmodal_loader = val_loader
            if args.cross_modal_masked_state and xmodal_loader is not None:
                try:
                    t_xm = time.time()
                    xmodal_ev = evaluate_xmodal_surprise(
                        model, xmodal_loader, eot_id, device, args.max_seq_len,
                        max_clips=min(64, int(args.xmodal_val_max_clips)),
                        shift_seconds=2.5,
                        xmodal_a2v_centered=args.xmodal_a2v_centered,
                        nce_temp=args.xmodal_state_nce_temp,
                    )
                    print(
                        f"[v12 XMODAL VAL step={step}] ({time.time()-t_xm:.1f}s, n={xmodal_ev['v2a'].get('n_clips', 0)}) | "
                        f"V2A sync_acc={xmodal_ev['v2a']['sync_acc']:.4f} swap_auroc={xmodal_ev['v2a']['swap_auroc']:.4f} tick_r1={xmodal_ev['v2a']['tick_r1']:.4f} | "
                        f"A2V sync_acc={xmodal_ev['a2v']['sync_acc']:.4f} tick_r1={xmodal_ev['a2v']['tick_r1']:.4f}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"[v12 XMODAL VAL step={step}] WARNING: cross-modal live validation failed: {e}", flush=True)
                    xmodal_ev = None
        if is_main and ev is not None:
            last_ev = ev
            print(f"\n[v12 VAL step={step}] Full={ev['full_VA']} | Blind={ev['blind_A']} | Deaf={ev['deaf_V']} | Text={ev['text_only']}\n", flush=True)
            if wb is not None:
                val_log = {
                    "val/realtalk_full_ppl": ev["full_VA"]["ppl"],
                    "val/realtalk_blind_ppl": ev["blind_A"]["ppl"],
                    "val/realtalk_deaf_ppl": ev["deaf_V"]["ppl"],
                    "val/realtalk_text_ppl": ev["text_only"]["ppl"],
                    "val/v_flow": ev["full_VA"]["v_flow"],
                    "val/a_flow": ev["full_VA"]["a_flow"],
                    "val/v_skill": ev["full_VA"]["v_skill"],
                    "val/a_skill": ev["full_VA"]["a_skill"],
                }
                if "a_recon" in ev["full_VA"]:
                    val_log["val/a_recon"] = ev["full_VA"]["a_recon"]
                if xmodal_ev is not None:
                    val_log.update({
                        "val/xmodal_v2a_sync_acc": xmodal_ev["v2a"]["sync_acc"],
                        "val/xmodal_v2a_swap_auroc": xmodal_ev["v2a"]["swap_auroc"],
                        "val/xmodal_v2a_tick_r1": xmodal_ev["v2a"]["tick_r1"],
                        "val/xmodal_v2a_tick_r5": xmodal_ev["v2a"]["tick_r5"],
                        "val/xmodal_v2a_sync_auroc": xmodal_ev["v2a"]["sync_auroc"],
                        "val/xmodal_v2a_swap_acc": xmodal_ev["v2a"]["swap_acc"],
                        "val/xmodal_a2v_sync_acc": xmodal_ev["a2v"]["sync_acc"],
                        "val/xmodal_a2v_swap_auroc": xmodal_ev["a2v"]["swap_auroc"],
                        "val/xmodal_a2v_tick_r1": xmodal_ev["a2v"]["tick_r1"],
                        "val/xmodal_a2v_tick_r5": xmodal_ev["a2v"]["tick_r5"],
                    })
                wb.log(val_log, step=step)
        if is_main and do_save:
            out_dir.mkdir(parents=True, exist_ok=True)
            # Save trainable weights only (skip frozen DINOv2 + WavLM to keep ckpt compact ~800 MB!)
            trainable_state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith(("dino.", "wavlm."))}
            ckpt_obj = {
                "step": step,
                "args": vars(args),
                "config": {
                    "llm": args.llm,
                    "vision_resampler": args.vision_resampler,
                    "audio_target_hz": args.audio_target_hz,
                    "vision_num_queries": args.vision_num_queries,
                    "vision_pool_mode": args.vision_pool_mode,
                    "delta_flow_target": args.delta_flow_target,
                    "flow_horizons": args.flow_horizons,
                    "modality_decoupled_norm": args.modality_decoupled_norm,
                    "modality_lora_rank": args.modality_lora_rank,
                    "cross_modal_infonce_weight": args.cross_modal_infonce_weight,
                    "pair_swap_weight": args.pair_swap_weight,
                    "audio_num_layers": args.audio_num_layers,
                    "audio_ml_target_mode": args.audio_ml_target_mode,
                    "audio_ml_sample_layers": args.audio_ml_sample_layers,
                    "audio_ml_recon_weight": args.audio_ml_recon_weight,
                    "audio_ml_residual_skip": args.audio_ml_residual_skip,
                    "audio_skip_inject_layer": args.audio_skip_inject_layer,
                    "cross_modal_masked_flow": args.cross_modal_masked_flow,
                    "xmodal_flow_weight": args.xmodal_flow_weight,
                    "drop_text_input_prob": args.drop_text_input_prob,
                    "vision_state_recon": args.vision_state_recon,
                    "cross_modal_masked_state": args.cross_modal_masked_state,
                    "xmodal_state_weight": args.xmodal_state_weight,
                    "xmodal_state_nce_weight": args.xmodal_state_nce_weight,
                    "xmodal_state_nce_temp": args.xmodal_state_nce_temp,
                    "xmodal_v2a_separate_head": args.xmodal_v2a_separate_head,
                    "xmodal_a2v_centered": args.xmodal_a2v_centered,
                    "xmodal_v2a_nce_weight": args.xmodal_v2a_nce_weight,
                    "xmodal_a2v_nce_weight": args.xmodal_a2v_nce_weight,
                    "leading_space_text": args.leading_space_text,
                    "audio_tokens_per_tick": model.N_A,
                    "vision_tokens_per_tick": model.N_V,
                    "sensory_tokens_per_tick": model.N_SENSORY,
                },
                "val": ev if ev is not None else last_ev,
                "resampler_version": args.vision_resampler,
                "state": trainable_state,
            }
            torch.save(ckpt_obj, out_dir / f"step_{step:05d}.pt")
            if ev is not None and ev["full_VA"]["ppl"] < best_val_ppl:
                best_val_ppl = ev["full_VA"]["ppl"]
                torch.save(ckpt_obj, out_dir / "best.pt")
        if world_size > 1 and (do_eval or do_save):
            dist.barrier()

    if is_main and wb is not None:
        wb.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
