#!/usr/bin/env python3
"""Mimir v12 Full-Res Disk-Shard Producer (GPU 3 / RTX A4000 16GB, 24/7).

Decouples feature extraction from training:
  - Encodes raw media with frozen DINOv2-base L12 (256 patches @ 2 Hz -> v_patches
    [T, 256, 768] fp16) and frozen WavLM-base-plus L12 (48 Hz -> a_feats
    [T*24, 768] fp16) into atomic full-res shards:
        data/v12_fullres_cache/<dataset>/shard_XXXX.pt
  - Priority 0: encodes the 8 held-out RealTalk validation videos into
    data/v12_fullres_cache/realtalk_val/shard_0000.pt so the 4x RTX 3090
    consumer trainer never loads DINOv2 or WavLM.
  - Interleaves/round-robins FineVideo, RealTalk (train only), MultiDialog
    (train/ only), and Stress-17K-raw (0 overlap with StressTest/StressPresso)
    in chunks so every training dataset gets initial shards quickly.
  - Resumable via per-dataset index.json (completed clip IDs + shard index).
    Shard publish order: write shard_XXXX.pt.tmp -> fsync -> atomically update
    index.json -> os.replace(tmp, final). A crash at any point cannot duplicate
    published clips.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, WavLMModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_v12_pretrain_live as live  # exact same zero-leakage splits & decoders/alignment

CACHE_VERSION = 1


def parse_args():
    ap = argparse.ArgumentParser(description="Mimir v12 GPU 3 full-res cache producer")
    ap.add_argument("--cache-dir", default="data/v12_fullres_cache")
    ap.add_argument("--device", default="cuda:0", help="e.g. cuda:0 (use CUDA_VISIBLE_DEVICES=3 on hanoi) or cpu")
    ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M", help="Tokenizer matching the consumer LLM")
    ap.add_argument("--dino-name", default="facebook/dinov2-with-registers-base")
    ap.add_argument("--wavlm-name", default="microsoft/wavlm-base-plus")

    ap.add_argument("--realtalk-dir", default="data/raw_realtalk")
    ap.add_argument("--finevideo-dir", default="data/raw_finevideo")
    ap.add_argument("--multidialog-dir", default="data/raw_multidialog")
    ap.add_argument("--datasets", default="finevideo,realtalk,multidialog,stress17k")
    ap.add_argument("--num-ticks", type=int, default=20, help="0.5s ticks per clip (default 20 = 10s)")
    ap.add_argument("--no-val", action="store_true", help="Skip Priority-0 held-out RealTalk val shard")

    ap.add_argument("--clips-per-shard", type=int, default=0, help="Override clips/shard for all datasets (0=auto)")
    ap.add_argument("--clips-per-shard-va", type=int, default=128, help="V+A clips/shard (~1.1GB)")
    ap.add_argument("--clips-per-shard-audio", type=int, default=1024, help="A-only clips/shard (~0.76GB)")
    ap.add_argument("--val-clips-per-shard", type=int, default=256, help="Held-out val clips/shard (all 96 windows fit in shard_0000.pt)")
    ap.add_argument("--turns-per-shard", type=int, default=8, help="Round-robin turns needed to fill one shard")

    ap.add_argument("--finevideo-windows-per-video", type=int, default=4)
    ap.add_argument("--realtalk-stride-s", type=float, default=10.0)
    ap.add_argument("--realtalk-windows-per-video", type=int, default=0, help="0=all non-overlapping windows")
    ap.add_argument("--max-clips-per-dataset", type=int, default=0, help="Debug/testing cap (0=unlimited)")

    ap.add_argument("--encode-batch-va", type=int, default=4, help="Clips per encode batch for V+A datasets")
    ap.add_argument("--encode-batch-audio", type=int, default=16, help="Clips per encode batch for A-only datasets")
    ap.add_argument("--frame-batch", type=int, default=16, help="DINOv2 frames per forward (A4000 VRAM-safe <12GB)")
    ap.add_argument("--audio-batch", type=int, default=4, help="WavLM clips per forward")
    ap.add_argument("--log-every-s", type=float, default=15.0)
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Atomic resumable shard + index writer
# ---------------------------------------------------------------------------
class ShardWriter:
    def __init__(self, cache_dir: Path, dataset: str, clips_per_shard: int):
        self.cache_dir = Path(cache_dir)
        self.dataset = dataset
        self.dir = self.cache_dir / dataset
        self.dir.mkdir(parents=True, exist_ok=True)
        self.clips_per_shard = max(1, int(clips_per_shard))
        self.index_path = self.dir / "index.json"
        self.pending: List[dict] = []
        self.shards: List[dict] = []
        self.skipped: set = set()
        self.next_shard = 0
        self.created_shards = 0
        self.skipped_dirty = False
        self._completed: set = set()
        self._cleanup_tmp()
        self._load_state()

    def _cleanup_tmp(self):
        for tmp in self.dir.glob("shard_*.pt.tmp"):
            try:
                tmp.unlink()
            except Exception:
                pass
        idx_tmp = self.dir / "index.json.tmp"
        if idx_tmp.exists():
            try:
                idx_tmp.unlink()
            except Exception:
                pass

    def _load_state(self):
        entries: List[dict] = []
        skipped: List[str] = []
        if self.index_path.exists():
            try:
                obj = json.loads(self.index_path.read_text(encoding="utf-8"))
                entries = list(obj.get("shards", []))
                skipped = list(obj.get("skipped_clip_ids", []))
            except Exception as e:
                print(f"[produce] WARNING: could not parse {self.index_path}: {e}; rebuilding", flush=True)
                entries = []
                skipped = []
        valid: List[dict] = []
        for e in entries:
            fname = str(e.get("file", ""))
            if fname and (self.dir / fname).exists():
                valid.append(e)
        # Recovery: pick up any shard_*.pt not listed in index (e.g. index lost mid-crash).
        listed = {str(e.get("file", "")) for e in valid}
        for p in sorted(self.dir.glob("shard_*.pt")):
            if p.name in listed:
                continue
            try:
                try:
                    shard = torch.load(str(p), map_location="cpu", weights_only=False, mmap=True)
                except Exception:
                    shard = torch.load(str(p), map_location="cpu", weights_only=False)
                clips = shard.get("clips", [])
                m = re.search(r"shard_(\d+)\.pt$", p.name)
                sidx = int(m.group(1)) if m else int(shard.get("shard_id", -1))
                valid.append({
                    "file": p.name,
                    "shard": sidx,
                    "n_clips": len(clips),
                    "clip_ids": [str(c.get("clip_id", "")) for c in clips],
                    "size_bytes": p.stat().st_size,
                    "created_at": shard.get("created_at", 0.0),
                })
            except Exception:
                continue
        valid.sort(key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))))
        max_idx = -1
        for e in valid:
            m = re.search(r"shard_(\d+)\.pt$", str(e.get("file", "")))
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        for p in self.dir.glob("shard_*.pt"):
            m = re.search(r"shard_(\d+)\.pt$", p.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        self.shards = valid
        self.skipped = {str(x) for x in skipped}
        self.next_shard = max_idx + 1
        self._completed = set()
        for e in valid:
            self._completed.update(str(x) for x in e.get("clip_ids", []))
        self._completed.update(self.skipped)
        if valid != entries:
            self.persist_index()

    def is_done(self, clip_id: str) -> bool:
        return str(clip_id) in self._completed

    def mark_skipped(self, clip_id: str, reason: str = ""):
        cid = str(clip_id)
        if cid not in self._completed:
            self.skipped.add(cid)
            self._completed.add(cid)
            self.skipped_dirty = True

    def persist_index(self):
        obj = {
            "version": CACHE_VERSION,
            "dataset": self.dataset,
            "next_shard": self.next_shard,
            "shards": self.shards,
            "skipped_clip_ids": sorted(self.skipped),
        }
        tmp = self.dir / "index.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except Exception:
                pass
        os.replace(tmp, self.index_path)
        self.skipped_dirty = False

    def add_clip(self, clip: dict) -> Optional[dict]:
        self.pending.append(clip)
        if len(self.pending) >= self.clips_per_shard:
            return self.flush()
        return None

    def flush(self) -> Optional[dict]:
        if not self.pending:
            if self.skipped_dirty:
                self.persist_index()
            return None
        shard_idx = self.next_shard
        while (self.dir / f"shard_{shard_idx:04d}.pt").exists():
            shard_idx += 1
        self.next_shard = shard_idx + 1
        filename = f"shard_{shard_idx:04d}.pt"
        final = self.dir / filename
        tmp = self.dir / (filename + ".tmp")
        clips = list(self.pending)
        now = time.time()
        payload = {
            "version": CACHE_VERSION,
            "dataset": self.dataset,
            "shard_id": shard_idx,
            "created_at": now,
            "num_clips": len(clips),
            "clips": clips,
        }
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except Exception:
                pass
        size_bytes = tmp.stat().st_size
        entry = {
            "file": filename,
            "shard": shard_idx,
            "n_clips": len(clips),
            "clip_ids": [str(c.get("clip_id", "")) for c in clips],
            "size_bytes": size_bytes,
            "created_at": now,
        }
        self.shards.append(entry)
        # Persist index BEFORE publishing shard. Crash before os.replace => missing
        # shard entry is dropped on restart and clips re-encoded; never duplicated.
        self.persist_index()
        os.replace(tmp, final)
        self._completed.update(entry["clip_ids"])
        self.pending.clear()
        self.created_shards += 1
        return entry


# ---------------------------------------------------------------------------
# Frozen feature encoder (A4000, batched bf16/fp16, <12GB VRAM)
# ---------------------------------------------------------------------------
class FeatureEncoder:
    def __init__(self, device: torch.device, dino_name: str, wavlm_name: str,
                 frame_batch: int = 16, audio_batch: int = 4):
        self.device = device
        self.frame_batch = max(1, int(frame_batch))
        self.audio_batch = max(1, int(audio_batch))
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.v_mod = AutoModel.from_pretrained(dino_name, dtype=self.dtype).to(device).eval()
        for p in self.v_mod.parameters():
            p.requires_grad = False
        self.a_mod = WavLMModel.from_pretrained(wavlm_name, dtype=self.dtype).to(device).eval()
        for p in self.a_mod.parameters():
            p.requires_grad = False
        self.img_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.img_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _amp(self):
        if self.device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    @torch.inference_mode()
    def encode_vision(self, frame_tensors: List[Optional[torch.Tensor]]) -> List[Optional[torch.Tensor]]:
        """frames_list: [T_i,3,224,224] float [0,1] -> v_patches [T_i,256,768] fp16."""
        flat = [f for f in frame_tensors if f is not None and torch.is_tensor(f) and f.numel() > 0]
        if not flat:
            return [None] * len(frame_tensors)
        all_frames = torch.cat(flat, dim=0)  # CPU
        chunks = []
        for i in range(0, all_frames.shape[0], self.frame_batch):
            batch = all_frames[i : i + self.frame_batch].to(self.device, non_blocking=True).float()
            x = (batch - self.img_mean) / self.img_std
            with self._amp():
                out = self.v_mod(pixel_values=x.to(self.dtype)).last_hidden_state
            chunks.append(out[:, 5:, :].to(torch.float16).cpu())
        all_patches = torch.cat(chunks, dim=0)
        results: List[Optional[torch.Tensor]] = []
        off = 0
        for f in frame_tensors:
            if f is None or (not torch.is_tensor(f)) or f.numel() == 0:
                results.append(None)
            else:
                n_f = int(f.shape[0])
                results.append(all_patches[off : off + n_f].contiguous())
                off += n_f
        return results

    @torch.inference_mode()
    def encode_audio(self, wavs: List[Optional[np.ndarray]], ticks_list: List[int]) -> List[Optional[torch.Tensor]]:
        """wavs @ 16kHz float32 -> a_feats [T*24, 768] fp16 (exact T_max-free per-T interpolation)."""
        results: List[Optional[torch.Tensor]] = [None] * len(wavs)
        groups: Dict[int, List[int]] = {}
        for i, (w, T) in enumerate(zip(wavs, ticks_list)):
            if w is None:
                continue
            groups.setdefault(int(T), []).append(i)
        for T, idxs in groups.items():
            n_samp = int(T) * 8000
            for j in range(0, len(idxs), self.audio_batch):
                sub = idxs[j : j + self.audio_batch]
                wav_t = torch.zeros(len(sub), n_samp, dtype=torch.float32)
                for k, ci in enumerate(sub):
                    arr = np.asarray(wavs[ci], dtype=np.float32).reshape(-1)
                    m = min(int(arr.size), n_samp)
                    if m > 0:
                        wav_t[k, :m] = torch.from_numpy(arr[:m].copy())
                wav_t = wav_t.to(self.device, non_blocking=True)
                with self._amp():
                    h50 = self.a_mod(wav_t.to(self.dtype)).last_hidden_state
                h48 = F.interpolate(
                    h50.float().transpose(1, 2),
                    size=int(T) * 24,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)
                h48 = h48.to(torch.float16).cpu()
                for k, ci in enumerate(sub):
                    results[ci] = h48[k].contiguous()
        return results


# ---------------------------------------------------------------------------
# Task generators (exact same split logic + decoding/alignment as training)
# ---------------------------------------------------------------------------
def _parse_meta_dict(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="ignore")
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _safe_float(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _align_realtalk_text(segs: List[dict], start_s: float, T: int, tok) -> List[List[int]]:
    tick_text: List[List[int]] = [[] for _ in range(T)]
    end_s = start_s + T * 0.5
    for seg in segs:
        s0 = float(seg.get("start", 0.0))
        s1 = float(seg.get("end", 0.0))
        if s1 <= start_s or s0 >= end_s:
            continue
        words = str(seg.get("text", "") or "").strip().split()
        if not words:
            continue
        seg_dur = max(0.05, s1 - s0)
        for wi, w in enumerate(words):
            wt = s0 + (wi + 0.5) * (seg_dur / len(words))
            t_idx = int((wt - start_s) * 2.0)
            if 0 <= t_idx < T:
                tick_text[t_idx].extend(tok.encode(" " + w, add_special_tokens=False))
    return tick_text


def iter_realtalk_tasks(
    raw_dir: Path,
    tok,
    num_ticks: int,
    stride_s: float,
    windows_per_video: int,
    completed_fn: Callable[[str], bool],
    heldout_only: bool,
    dataset_name: str,
    max_clips: int = 0,
):
    items = live.build_realtalk_index(Path(raw_dir), heldout_only=heldout_only)
    dur_s = num_ticks * 0.5
    emitted = 0
    for it in items:
        vid = it["vid"]
        segs = it["segs"]
        dur = float(it["dur"])
        if heldout_only:
            # Exact deterministic eval windows used by LiveMultimodalDataset(deterministic_eval=True).
            max_s = max(1.0, dur - (dur_s + 1.0))
            fracs = np.linspace(0.05, 0.90, 12)
            for wi, frac in enumerate(fracs):
                start_s = float(frac * max_s)
                cid = f"{dataset_name}:{vid}:w{wi:02d}"
                if completed_fn(cid):
                    continue
                yield {
                    "clip_id": cid, "source": dataset_name, "dataset": dataset_name,
                    "kind": "realtalk", "vid": vid, "avi": it["avi"], "mp3": it["mp3"],
                    "segs": segs, "start_s": start_s, "num_ticks": num_ticks,
                }
                emitted += 1
                if max_clips and emitted >= max_clips:
                    return
        else:
            max_s = max(0.5, dur - (dur_s + 1.0))
            step = max(0.5, float(stride_s))
            n_win = int(math.floor(max_s / step)) + 1
            starts = [min(max_s, wi * step) for wi in range(n_win)]
            if windows_per_video > 0 and len(starts) > windows_per_video:
                if windows_per_video == 1:
                    idxs = [len(starts) // 2]
                else:
                    idxs = sorted({int(round(k * (len(starts) - 1) / (windows_per_video - 1))) for k in range(windows_per_video)})
                starts = [starts[i] for i in idxs]
            for wi, start_s in enumerate(starts):
                cid = f"realtalk:{vid}:t{int(round(start_s * 2.0)):05d}"
                if completed_fn(cid):
                    continue
                yield {
                    "clip_id": cid, "source": dataset_name, "dataset": dataset_name,
                    "kind": "realtalk", "vid": vid, "avi": it["avi"], "mp3": it["mp3"],
                    "segs": segs, "start_s": start_s, "num_ticks": num_ticks,
                }
                emitted += 1
                if max_clips and emitted >= max_clips:
                    return


def _decode_realtalk(task: dict, tok, num_ticks: int) -> dict:
    T = int(task["num_ticks"])
    start_s = float(task["start_s"])
    frames = live.decode_video_frames_cv2(task["avi"], start_s, T)
    wav = live.decode_audio_window_pyav(task["mp3"], start_s, T * 0.5, 16000)
    tick_text = _align_realtalk_text(task["segs"], start_s, T, tok)
    transcript = " ".join(str(s.get("text", "") or "").strip() for s in task["segs"] if s.get("text"))
    return {
        "clip_id": task["clip_id"], "source": task["source"], "video_id": task.get("vid"),
        "frames": frames, "wav": wav, "has_vision": True, "has_audio": True, "drop_a": False,
        "tick_text": tick_text, "num_ticks": T, "transcript": transcript.strip(),
    }


def iter_finevideo_tasks(
    raw_dir: Path,
    tok,
    num_ticks: int,
    windows_per_video: int,
    completed_fn: Callable[[str], bool],
    max_clips: int = 0,
):
    shards = live.build_finevideo_index(Path(raw_dir))
    if not shards:
        print(f"[produce] WARNING: no FineVideo parquet shards in {raw_dir}", flush=True)
        return
    try:
        import pyarrow.parquet as pq
    except Exception as e:
        print(f"[produce] WARNING: pyarrow unavailable: {e}", flush=True)
        return
    W = max(1, int(windows_per_video))
    dur_s = num_ticks * 0.5
    emitted = 0
    for s in shards:
        p = Path(s["path"])
        stem = p.stem
        n_rows = int(s["n_rows"])
        if n_rows > 0 and W > 0:
            if all(completed_fn(f"finevideo:{stem}:{r}:{w}") for r in range(n_rows) for w in range(W)):
                continue
        try:
            pf = pq.ParquetFile(str(p))
        except Exception:
            continue
        row_idx = 0
        try:
            batches = pf.iter_batches(batch_size=8, columns=["mp4", "json"])
            for batch in batches:
                bnames = list(batch.schema.names)
                if "mp4" not in bnames:
                    row_idx += int(batch.num_rows)
                    continue
                mp4_col = batch.column(bnames.index("mp4"))
                json_col = batch.column(bnames.index("json")) if "json" in bnames else None
                for r in range(batch.num_rows):
                    local_idx = row_idx
                    row_idx += 1
                    ids = [f"finevideo:{stem}:{local_idx}:{w}" for w in range(W)]
                    if all(completed_fn(cid) for cid in ids):
                        continue
                    try:
                        raw_mp4 = mp4_col[r].as_py()
                        raw_json = json_col[r].as_py() if json_col is not None else None
                    except Exception:
                        continue
                    if not raw_mp4:
                        continue
                    if isinstance(raw_mp4, memoryview):
                        mp4_bytes = raw_mp4.tobytes()
                    elif isinstance(raw_mp4, (bytes, bytearray)):
                        mp4_bytes = bytes(raw_mp4)
                    else:
                        try:
                            mp4_bytes = bytes(raw_mp4)
                        except Exception:
                            continue
                    meta = _parse_meta_dict(raw_json)
                    duration = _safe_float(meta.get("duration_seconds"), 0.0)
                    if duration <= 0.0:
                        try:
                            with live.av.open(io.BytesIO(mp4_bytes)) as c:
                                duration = float(c.duration / live.av.time_base) if c.duration else float(dur_s)
                        except Exception:
                            duration = float(dur_s)
                    max_start = max(0.0, duration - dur_s - 0.05)
                    for w in range(W):
                        cid = ids[w]
                        if completed_fn(cid):
                            continue
                        frac = ((w + 0.5) / W) if W > 1 else 0.5
                        start_s = (frac * max_start) if max_start > 0.0 else 0.0
                        yield {
                            "clip_id": cid, "source": "finevideo", "dataset": "finevideo",
                            "kind": "finevideo", "mp4_bytes": mp4_bytes, "meta": meta,
                            "start_s": float(start_s), "num_ticks": num_ticks,
                        }
                        emitted += 1
                        if max_clips and emitted >= max_clips:
                            return
        except Exception as e:
            print(f"[produce] WARNING: FineVideo shard {p.name} read error: {e}", flush=True)
            continue


def _decode_finevideo(task: dict, tok, num_ticks: int) -> Optional[dict]:
    T = int(task["num_ticks"])
    start_s = float(task["start_s"])
    meta = task.get("meta") or {}
    frames, wav, has_audio = live.decode_mp4_window_pyav(task["mp4_bytes"], start_s, T, 16000)
    tick_text = live.align_finevideo_text(meta, start_s, start_s + T * 0.5, T, tok)
    if frames is None and not has_audio:
        return None
    transcript = str(meta.get("text_to_speech", "") or "").strip()
    if not transcript and meta.get("timecoded_text_to_speech"):
        try:
            transcript = " ".join(str(s.get("text", "") or "") for s in meta["timecoded_text_to_speech"] if isinstance(s, dict)).strip()
        except Exception:
            transcript = ""
    return {
        "clip_id": task["clip_id"], "source": "finevideo", "video_id": None,
        "frames": frames, "wav": wav, "has_vision": frames is not None,
        "has_audio": bool(has_audio), "drop_a": not bool(has_audio),
        "tick_text": tick_text, "num_ticks": T, "transcript": transcript,
    }


def iter_multidialog_tasks(
    raw_dir: Path,
    num_ticks: int,
    completed_fn: Callable[[str], bool],
    max_clips: int = 0,
):
    convs = live.build_multidialog_index(Path(raw_dir))
    dur_s = num_ticks * 0.5
    dur_cache: Dict[str, float] = {}

    def _dur(path: str) -> float:
        d = dur_cache.get(path)
        if d is None:
            try:
                d = float(sf.info(path).duration)
            except Exception:
                d = 0.0
            dur_cache[path] = d
        return d

    emitted = 0
    for ci, conv in enumerate(convs):
        if not conv:
            continue
        start_i = 0
        while start_i < len(conv):
            forward_chosen: List[Tuple[dict, float]] = []
            total = 0.0
            last_fwd_i = start_i - 1
            for i in range(start_i, len(conv)):
                d = _dur(conv[i]["wav"])
                if d <= 0.0:
                    continue
                forward_chosen.append((conv[i], d))
                total += d
                last_fwd_i = i
                if total >= dur_s or len(forward_chosen) >= num_ticks:
                    break
            chosen = list(forward_chosen)
            if total < 4.0:
                for i in range(start_i - 1, -1, -1):
                    d = _dur(conv[i]["wav"])
                    if d <= 0.0:
                        continue
                    chosen.insert(0, (conv[i], d))
                    total += d
                    if total >= dur_s or len(chosen) >= num_ticks:
                        break
            advance = max(start_i + 1, last_fwd_i + 1)
            if not chosen:
                start_i = max(start_i + 1, advance)
                continue
            cid = f"multidialog:c{ci:05d}:s{start_i:04d}"
            if not completed_fn(cid):
                yield {
                    "clip_id": cid, "source": "multidialog", "dataset": "multidialog",
                    "kind": "multidialog", "chosen": chosen, "num_ticks": num_ticks,
                }
                emitted += 1
                if max_clips and emitted >= max_clips:
                    return
            start_i = max(start_i + 1, advance)


def _decode_multidialog(task: dict, tok, num_ticks: int) -> dict:
    T = int(task["num_ticks"])
    n_target = T * 8000
    wav_buf = np.zeros(n_target, dtype=np.float32)
    tick_text: List[List[int]] = [[] for _ in range(T)]
    t_cur = 0.0
    pos = 0
    texts: List[str] = []
    for utt, _d in task["chosen"]:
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
            arr = F.interpolate(
                t,
                size=max(1, int(round(len(arr) * 16000.0 / sr))),
                mode="linear",
                align_corners=False,
            ).squeeze(0).numpy()
        take = arr[: n_target - pos]
        seg_dur = take.shape[0] / 16000.0
        wav_buf[pos : pos + take.shape[0]] = take
        words = str(utt.get("text", "") or "").strip().split()
        if words:
            texts.append(" ".join(words))
        if words and seg_dur > 0.0:
            for wi, w in enumerate(words):
                wt = t_cur + (wi + 0.5) * (seg_dur / len(words))
                t_idx = int(wt * 2.0)
                if 0 <= t_idx < T:
                    tick_text[t_idx].extend(tok.encode(" " + w, add_special_tokens=False))
        pos += int(take.shape[0])
        t_cur += seg_dur
    return {
        "clip_id": task["clip_id"], "source": "multidialog", "video_id": None,
        "frames": None, "wav": wav_buf, "has_vision": False, "has_audio": True,
        "drop_a": False, "tick_text": tick_text, "num_ticks": T,
        "transcript": " ".join(texts).strip(),
    }


def build_stress_zero_overlap():
    """Load StressTest & StressPresso eval sentences and build 0-overlap Stress-17K pool."""
    ev_keys = set()
    for hf_ev in ["slprl/StressTest", "slprl/StressPresso"]:
        ds_e = live.load_dataset(hf_ev, split="test")
        for col, feat in ds_e.features.items():
            if isinstance(feat, live.Audio):
                ds_e = ds_e.cast_column(col, live.Audio(decode=False))
        for r in ds_e:
            ev_keys.add(r["intonation"].replace("*", "").strip().lower())
    st_ds, st_pool = live.build_stress17k_pool(ev_keys)
    print(f"[produce] Stress-17K-raw zero-overlap pool={len(st_pool)} (eval_keys={len(ev_keys)})", flush=True)
    return st_ds, st_pool


def iter_stress_tasks(
    st_pool: List[dict],
    completed_fn: Callable[[str], bool],
    max_clips: int = 0,
):
    emitted = 0
    for item in st_pool:
        cid = f"stress17k:{item['idx']}"
        if completed_fn(cid):
            continue
        yield {
            "clip_id": cid, "source": "stress17k", "dataset": "stress17k",
            "kind": "stress", "idx": item["idx"], "plain": item["plain"], "bold": item["bold"],
        }
        emitted += 1
        if max_clips and emitted >= max_clips:
            return


def _decode_stress(task: dict, st_ds, tok, num_ticks: int) -> dict:
    aud = st_ds[task["idx"]]["audio"]
    arr, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        arr = F.interpolate(
            t,
            size=max(1, int(round(len(arr) * 16000.0 / sr))),
            mode="linear",
            align_corners=False,
        ).squeeze().numpy()
    dur_s = min(8.0, max(1.0, len(arr) / 16000.0))
    T_aud = max(2, int(math.ceil(dur_s * 2.0)))
    n_samp = T_aud * 8000
    if len(arr) < n_samp:
        arr = np.pad(arr, (0, n_samp - len(arr)))
    else:
        arr = arr[:n_samp]

    p_ids = tok.encode(f"Highlight stressed word: {task['plain']} ->", add_special_tokens=False)
    t_ids = tok.encode(f" {task['bold']}", add_special_tokens=False)
    p_chunks = [p_ids[i : i + 12] for i in range(0, len(p_ids), 12)]
    t_chunks = [t_ids[i : i + 12] for i in range(0, len(t_ids), 12)]
    T_tot = min(int(num_ticks), max(T_aud, len(p_chunks)) + len(t_chunks))
    tick_text: List[List[int]] = [[] for _ in range(T_tot)]
    p_start = max(0, T_aud - len(p_chunks))
    for k, pc in enumerate(p_chunks):
        if p_start + k < T_tot:
            tick_text[p_start + k] = pc
    t_start = max(T_aud, len(p_chunks))
    for k, tc in enumerate(t_chunks):
        if t_start + k < T_tot:
            tick_text[t_start + k] = tc
    wav_full = np.zeros(T_tot * 8000, dtype=np.float32)
    wav_full[: min(len(arr), len(wav_full))] = arr[: min(len(arr), len(wav_full))]
    return {
        "clip_id": task["clip_id"], "source": "stress17k", "video_id": None,
        "frames": None, "wav": wav_full, "has_vision": False, "has_audio": True,
        "drop_a": False, "tick_text": tick_text, "num_ticks": T_tot,
        "transcript": f"Highlight stressed word: {task['plain']} -> {task['bold']}",
    }


# ---------------------------------------------------------------------------
# Producer runner
# ---------------------------------------------------------------------------
class Stats:
    def __init__(self, names: List[str]):
        self.t0 = time.time()
        self.last_log = self.t0
        self.clips_encoded = {n: 0 for n in names}
        self.clips_published = {n: 0 for n in names}
        self.shards = {n: 0 for n in names}
        self.bytes = {n: 0 for n in names}
        self.skipped = {n: 0 for n in names}

    def total_encoded(self) -> int:
        return sum(self.clips_encoded.values())

    def total_published(self) -> int:
        return sum(self.clips_published.values())

    def format_rate(self) -> str:
        el = max(1e-6, time.time() - self.t0)
        per = " ".join(
            f"{n}={self.clips_encoded[n]}c/{self.shards[n]}s" for n in self.clips_encoded if self.clips_encoded[n] > 0 or self.shards[n] > 0
        )
        return (
            f"elapsed={el:.0f}s encoded={self.total_encoded()} ({self.total_encoded()/el:.2f} clips/s) "
            f"published={self.total_published()} | {per}"
        )


def _log_shard(ds: str, entry: dict, stats: Stats, device: torch.device):
    stats.shards[ds] += 1
    stats.clips_published[ds] += int(entry["n_clips"])
    stats.bytes[ds] += int(entry["size_bytes"])
    gpu_peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(
        f"[produce] SHARD {ds}/{entry['file']} clips={entry['n_clips']} "
        f"size={entry['size_bytes']/1e6:.1f}MB | {stats.format_rate()} | gpu_peak={gpu_peak:.2f}GB",
        flush=True,
    )


def _encode_and_add(buffer: List[dict], writer: ShardWriter, encoder: FeatureEncoder,
                    stats: Stats, device: torch.device):
    if not buffer:
        return
    frames_list = [c.get("frames") for c in buffer]
    wavs_list = [c.get("wav") if c.get("has_audio") else None for c in buffer]
    ticks_list = [int(c["num_ticks"]) for c in buffer]
    patches_list = encoder.encode_vision(frames_list)
    a_feats_list = encoder.encode_audio(wavs_list, ticks_list)
    for i, c in enumerate(buffer):
        vp = patches_list[i] if (c.get("has_vision") and patches_list[i] is not None) else None
        af = a_feats_list[i] if (c.get("has_audio") and a_feats_list[i] is not None) else None
        if vp is not None and vp.dtype != torch.float16:
            vp = vp.to(torch.float16)
        if af is not None and af.dtype != torch.float16:
            af = af.to(torch.float16)
        rec = {
            "clip_id": c["clip_id"],
            "source": c["source"],
            "video_id": c.get("video_id"),
            "has_vision": bool(vp is not None),
            "has_audio": bool(af is not None),
            "drop_a": bool(c.get("drop_a", af is None)) or (af is None),
            "num_ticks": int(c["num_ticks"]),
            "tick_text": c["tick_text"],
            "transcript": c.get("transcript", ""),
            "v_patches": vp,
            "a_feats": af,
        }
        entry = writer.add_clip(rec)
        stats.clips_encoded[writer.dataset] += 1
        if entry is not None:
            _log_shard(writer.dataset, entry, stats, device)


def _decode_task(task: dict, tok, num_ticks: int, ctx: dict) -> Optional[dict]:
    kind = task["kind"]
    if kind == "realtalk":
        return _decode_realtalk(task, tok, num_ticks)
    if kind == "finevideo":
        return _decode_finevideo(task, tok, num_ticks)
    if kind == "multidialog":
        return _decode_multidialog(task, tok, num_ticks)
    if kind == "stress":
        return _decode_stress(task, ctx["st_ds"], tok, num_ticks)
    raise ValueError(f"Unknown task kind: {kind}")


def _run_turn(st: dict, n_budget: int, tok, encoder: FeatureEncoder, stats: Stats,
              device: torch.device, args, ctx: dict):
    writer: ShardWriter = st["writer"]
    gen = st["gen"]
    buffer: List[dict] = []
    attempted = 0
    while attempted < n_budget and not st["exhausted"]:
        try:
            task = next(gen)
        except StopIteration:
            st["exhausted"] = True
            break
        if writer.is_done(task["clip_id"]):
            continue
        if args.max_clips_per_dataset and st["attempted"] >= args.max_clips_per_dataset:
            st["exhausted"] = True
            break
        attempted += 1
        st["attempted"] += 1
        try:
            decoded = _decode_task(task, tok, args.num_ticks, ctx)
        except Exception as e:
            print(f"[produce] WARNING: decode failed for {task['clip_id']}: {e}", flush=True)
            decoded = None
        if decoded is None:
            writer.mark_skipped(task["clip_id"], "decode_failed")
            stats.skipped[writer.dataset] += 1
            continue
        buffer.append(decoded)
        if len(buffer) >= st["encode_batch"]:
            _encode_and_add(buffer, writer, encoder, stats, device)
            buffer.clear()
    if buffer:
        _encode_and_add(buffer, writer, encoder, stats, device)
        buffer.clear()
    if writer.skipped_dirty:
        writer.persist_index()
    if st["exhausted"]:
        entry = writer.flush()
        if entry is not None:
            _log_shard(writer.dataset, entry, stats, device)
        print(f"[produce] dataset={writer.dataset} EXHAUSTED | {stats.format_rate()}", flush=True)


def process_val_priority(cache_dir: Path, tok, encoder: FeatureEncoder, stats: Stats,
                         device: torch.device, args, ctx: dict):
    val_writer = ShardWriter(cache_dir, "realtalk_val", args.val_clips_per_shard)
    gen = iter_realtalk_tasks(
        Path(args.realtalk_dir), tok, args.num_ticks, args.realtalk_stride_s, 0,
        val_writer.is_done, heldout_only=True, dataset_name="realtalk_val",
        max_clips=args.max_clips_per_dataset,
    )
    print(f"[produce] Priority 0: encoding held-out RealTalk val videos -> {val_writer.dir}/shard_*.pt", flush=True)
    t0 = time.time()
    buffer: List[dict] = []
    n = 0
    for task in gen:
        if val_writer.is_done(task["clip_id"]):
            continue
        try:
            decoded = _decode_realtalk(task, tok, args.num_ticks)
        except Exception as e:
            print(f"[produce] WARNING: val decode failed for {task['clip_id']}: {e}", flush=True)
            val_writer.mark_skipped(task["clip_id"], "decode_failed")
            continue
        buffer.append(decoded)
        if len(buffer) >= max(1, args.encode_batch_va):
            _encode_and_add(buffer, val_writer, encoder, stats, device)
            buffer.clear()
        n += 1
    if buffer:
        _encode_and_add(buffer, val_writer, encoder, stats, device)
    entry = val_writer.flush()
    if entry is not None:
        _log_shard("realtalk_val", entry, stats, device)
    if val_writer.skipped_dirty:
        val_writer.persist_index()
    print(
        f"[produce] Priority 0 val DONE in {time.time()-t0:.1f}s | "
        f"shards={val_writer.created_shards} clips_pending_processed={n} "
        f"clips_total={len(val_writer._completed)}",
        flush=True,
    )


def main():
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"--device {args.device} requested but CUDA is not available")
    device = torch.device(args.device)
    if device.type == "cuda":
        try:
            torch.cuda.set_device(device)
        except Exception:
            pass
        torch.backends.cuda.matmul.allow_tf32 = True

    tok = AutoTokenizer.from_pretrained(args.llm)
    print(
        f"[produce] Mimir v12 cache producer | cache={cache_dir} device={device} "
        f"llm_tok={args.llm} datasets={args.datasets} | clips/shard va={args.clips_per_shard_va} "
        f"a-only={args.clips_per_shard_audio} (override={args.clips_per_shard})",
        flush=True,
    )

    encoder = FeatureEncoder(device, args.dino_name, args.wavlm_name,
                             frame_batch=args.frame_batch, audio_batch=args.audio_batch)

    selected = [d.strip() for d in args.datasets.split(",") if d.strip()]
    valid_known = {"finevideo", "realtalk", "multidialog", "stress17k"}
    for d in selected:
        if d not in valid_known:
            raise ValueError(f"Unknown dataset in --datasets: {d} (valid: {sorted(valid_known)})")

    stats = Stats(["realtalk_val"] + selected)
    ctx: dict = {}

    # -------- Priority 0: held-out RealTalk validation shard --------
    if not args.no_val:
        process_val_priority(cache_dir, tok, encoder, stats, device, args, ctx)

    # -------- Training datasets (interleaved round-robin chunks) --------
    states: List[dict] = []
    for ds in selected:
        if args.clips_per_shard > 0:
            per = int(args.clips_per_shard)
        else:
            per = int(args.clips_per_shard_va if ds in ("finevideo", "realtalk") else args.clips_per_shard_audio)
        writer = ShardWriter(cache_dir, ds, per)
        if ds == "finevideo":
            gen = iter_finevideo_tasks(
                Path(args.finevideo_dir), tok, args.num_ticks,
                args.finevideo_windows_per_video, writer.is_done,
                max_clips=args.max_clips_per_dataset,
            )
            encode_batch = args.encode_batch_va
        elif ds == "realtalk":
            gen = iter_realtalk_tasks(
                Path(args.realtalk_dir), tok, args.num_ticks, args.realtalk_stride_s,
                args.realtalk_windows_per_video, writer.is_done, heldout_only=False,
                dataset_name="realtalk", max_clips=args.max_clips_per_dataset,
            )
            encode_batch = args.encode_batch_va
        elif ds == "multidialog":
            gen = iter_multidialog_tasks(
                Path(args.multidialog_dir), args.num_ticks, writer.is_done,
                max_clips=args.max_clips_per_dataset,
            )
            encode_batch = args.encode_batch_audio
        elif ds == "stress17k":
            st_ds, st_pool = build_stress_zero_overlap()
            ctx["st_ds"] = st_ds
            gen = iter_stress_tasks(st_pool, writer.is_done, max_clips=args.max_clips_per_dataset)
            encode_batch = args.encode_batch_audio
        else:
            continue
        chunk = max(1, per // max(1, args.turns_per_shard))
        states.append({
            "name": ds, "writer": writer, "gen": gen, "exhausted": False,
            "attempted": 0, "encode_batch": max(1, int(encode_batch)), "chunk": chunk,
        })
        print(
            f"[produce] queued dataset={ds} clips_per_shard={per} chunk={chunk} "
            f"encode_batch={encode_batch} existing_shards={len(writer.shards)}",
            flush=True,
        )

    active = [st for st in states]
    round_idx = 0
    while active:
        round_idx += 1
        for st in list(active):
            if st["exhausted"]:
                continue
            _run_turn(st, st["chunk"], tok, encoder, stats, device, args, ctx)
            now = time.time()
            if now - stats.last_log >= args.log_every_s:
                gpu_peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                print(
                    f"[produce] round={round_idx} {stats.format_rate()} | pending="
                    f"{ {s['name']: len(s['writer'].pending) for s in active} } | gpu_peak={gpu_peak:.2f}GB",
                    flush=True,
                )
                stats.last_log = now
        active = [st for st in active if not st["exhausted"]]

    # Final flush safety (should already be flushed on exhaustion)
    for st in states:
        entry = st["writer"].flush()
        if entry is not None:
            _log_shard(st["writer"].dataset, entry, stats, device)
        if st["writer"].skipped_dirty:
            st["writer"].persist_index()

    print(f"[produce] ALL DONE | {stats.format_rate()} | shards={dict(stats.shards)} bytes={ {k: round(v/1e6,1) for k,v in stats.bytes.items()} }", flush=True)


if __name__ == "__main__":
    main()
