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
  - Optional rolling FineVideo pipeline (--finevideo-auto-download,
    --finevideo-shard-range START:END [half-open], --finevideo-prefetch-window N,
    --delete-raw-after-extract): prefetches bounded FineVideo parquet shards,
    flushes + verifies each shard in finevideo/index.json (completed_parquets),
    and ONLY then unlinks raw FineVideo train-*-of-01357.parquet files.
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
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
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
    ap.add_argument("--seamless-dir", default="data/raw_seamless_interaction")
    ap.add_argument("--datasets", default="finevideo,realtalk,multidialog,stress17k")
    ap.add_argument("--num-ticks", type=int, default=20, help="0.5s ticks per clip (default 20 = 10s)")
    ap.add_argument("--no-val", action="store_true", help="Skip Priority-0 held-out RealTalk val shard")

    ap.add_argument("--clips-per-shard", type=int, default=0, help="Override clips/shard for all datasets (0=auto)")
    ap.add_argument("--clips-per-shard-va", type=int, default=128, help="V+A clips/shard (~1.1GB)")
    ap.add_argument("--clips-per-shard-audio", type=int, default=1024, help="A-only clips/shard (~0.76GB)")
    ap.add_argument("--val-clips-per-shard", type=int, default=256, help="Held-out val clips/shard (all 96 windows fit in shard_0000.pt)")
    ap.add_argument("--turns-per-shard", type=int, default=8, help="Round-robin turns needed to fill one shard")

    ap.add_argument("--finevideo-windows-per-video", type=int, default=4)
    ap.add_argument("--finevideo-auto-download", action="store_true",
                    help="Rolling FineVideo: download selected parquet shards from HuggingFaceFV/finevideo")
    ap.add_argument("--finevideo-shard-range", default="",
                    help="FineVideo shard range START:END (half-open, e.g. 100:400; empty=all 0:1357)")
    ap.add_argument("--finevideo-prefetch-window", type=int, default=10,
                    help="Rolling FineVideo: max raw parquet shards prefetched/kept on disk (default 10)")
    ap.add_argument("--delete-raw-after-extract", action="store_true",
                    help="Rolling FineVideo/Seamless: delete raw parquet/.tar only after all clips are committed to index.json")
    ap.add_argument("--seamless-split", default="naturalistic", choices=["naturalistic", "improvised"],
                    help="Seamless Interaction config/split (default naturalistic)")
    ap.add_argument("--seamless-batch-range", default="0:10",
                    help="Seamless batch range START:END (half-open, e.g. 0:10)")
    ap.add_argument("--seamless-max-shards-per-batch", type=int, default=40,
                    help="Seamless max archive_idx tars per batch (e.g. 40 -> 0000..0039.tar)")
    ap.add_argument("--seamless-prefetch-window", type=int, default=2,
                    help="Seamless rolling max raw .tar files kept on disk (~1GB each; default 2 keeps raw <10GB)")
    ap.add_argument("--seamless-stride-s", type=float, default=10.0)
    ap.add_argument("--seamless-windows-per-interaction", type=int, default=0,
                    help="0=all non-overlapping speech windows; >0 caps deterministic windows per interaction")
    ap.add_argument("--realtalk-stride-s", type=float, default=10.0)
    ap.add_argument("--realtalk-windows-per-video", type=int, default=0, help="0=all non-overlapping windows")
    ap.add_argument("--max-clips-per-dataset", type=int, default=0, help="Debug/testing cap (0=unlimited)")

    ap.add_argument("--encode-batch-va", type=int, default=None,
                    help="Clips per encode batch for V+A datasets (default 4; 16 with --fast-a4000)")
    ap.add_argument("--encode-batch-audio", type=int, default=None,
                    help="Clips per encode batch for A-only datasets (default 16; 32 with --fast-a4000)")
    ap.add_argument("--frame-batch", type=int, default=None,
                    help="DINOv2 frames per forward (default 16; 128 with --fast-a4000)")
    ap.add_argument("--audio-batch", type=int, default=None,
                    help="WavLM clips per forward (default 4; 32 with --fast-a4000)")
    ap.add_argument("--fast-a4000", action="store_true",
                    help="Hardware-saturation preset for RTX A4000 (batched encode + threaded CPU decode prefetch)")
    ap.add_argument("--decode-workers", type=int, default=None,
                    help="Threaded CPU decode prefetch workers (default 0; 4 with --fast-a4000; 0=disabled)")
    ap.add_argument("--decode-prefetch", type=int, default=None,
                    help="Max in-flight prefetched decodes (default 0; 8 with --fast-a4000; 0=disabled)")
    ap.add_argument("--log-every-s", type=float, default=15.0)
    args = ap.parse_args()
    if args.fast_a4000:
        defaults = {
            "frame_batch": 128,
            "encode_batch_va": 16,
            "encode_batch_audio": 32,
            "audio_batch": 32,
            "decode_workers": 4,
            "decode_prefetch": 8,
        }
    else:
        defaults = {
            "frame_batch": 16,
            "encode_batch_va": 4,
            "encode_batch_audio": 16,
            "audio_batch": 4,
            "decode_workers": 0,
            "decode_prefetch": 0,
        }
    for key, val in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, val)
    return args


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
        self.completed_parquets: set = set()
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
        completed_parquets: List[str] = []
        if self.index_path.exists():
            try:
                obj = json.loads(self.index_path.read_text(encoding="utf-8"))
                entries = list(obj.get("shards", []))
                skipped = list(obj.get("skipped_clip_ids", []))
                completed_parquets = list(obj.get("completed_parquets", []))
            except Exception as e:
                print(f"[produce] WARNING: could not parse {self.index_path}: {e}; rebuilding", flush=True)
                entries = []
                skipped = []
                completed_parquets = []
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
        self.completed_parquets = {str(x) for x in completed_parquets}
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

    def is_parquet_completed(self, parquet_name: str) -> bool:
        name = str(parquet_name)
        return name in self.completed_parquets or Path(name).name in self.completed_parquets

    def mark_parquet_completed(self, parquet_name: str):
        name = Path(str(parquet_name)).name
        if name not in self.completed_parquets:
            self.completed_parquets.add(name)
            self.persist_index()

    def verify_clips_committed(self, clip_ids: Iterable[str]) -> bool:
        """True iff every clip is in a published non-empty shard (or recorded skipped)
        and finevideo/index.json exists and was committed atomically."""
        ids = [str(c) for c in clip_ids]
        idset = set(ids)
        if not idset:
            return True
        if self.pending:
            pending_ids = {str(c.get("clip_id", "")) for c in self.pending}
            if pending_ids & idset:
                return False
        if not idset.issubset(self._completed):
            return False
        try:
            if not self.index_path.exists() or self.index_path.stat().st_size <= 0:
                return False
        except OSError:
            return False
        covered = set()
        for e in self.shards:
            eids = {str(x) for x in e.get("clip_ids", [])}
            inter = eids & idset
            if not inter:
                continue
            fp = self.dir / str(e.get("file", ""))
            try:
                if not fp.exists() or fp.stat().st_size <= 0:
                    return False
            except OSError:
                return False
            covered.update(inter)
        if idset - covered - self.skipped:
            return False
        return True

    def persist_index(self):
        obj = {
            "version": CACHE_VERSION,
            "dataset": self.dataset,
            "next_shard": self.next_shard,
            "shards": self.shards,
            "skipped_clip_ids": sorted(self.skipped),
            "completed_parquets": sorted(self.completed_parquets),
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


FINEVIDEO_TOTAL_SHARDS = 1357
FINEVIDEO_HF_REPO = "HuggingFaceFV/finevideo"
FINEVIDEO_PARQUET_RE = re.compile(r"^train-(\d{5})-of-01357\.parquet$")


def _finevideo_parquet_filename(idx: int) -> str:
    return f"train-{int(idx):05d}-of-01357.parquet"


def _parse_finevideo_shard_range(spec: str, total: int = FINEVIDEO_TOTAL_SHARDS) -> List[int]:
    spec = str(spec or "").strip()
    if not spec:
        return list(range(total))
    if ":" not in spec:
        raise ValueError(f"--finevideo-shard-range must be START:END (e.g. 100:400), got {spec!r}")
    a, b = spec.split(":", 1)
    start = int(a) if a.strip() else 0
    end = int(b) if b.strip() else total
    if start < 0 or end < start or end > total:
        raise ValueError(
            f"Invalid FineVideo shard range {spec!r}: need 0 <= START <= END <= {total} (half-open [START, END))"
        )
    return list(range(start, end))


def _is_safe_finevideo_raw_parquet(path: Path, raw_dir: Path) -> bool:
    """Safety guard: ONLY exact raw FineVideo train-NNNNN-of-01357.parquet under raw_dir."""
    try:
        p = Path(path).resolve()
        root = Path(raw_dir).resolve()
        p.relative_to(root)
    except Exception:
        return False
    if not FINEVIDEO_PARQUET_RE.match(p.name):
        return False
    if p.parent not in (root, root / "data"):
        return False
    return p.is_file()


def _list_raw_finevideo_parquets(raw_dir: Path) -> List[Path]:
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return []
    found: Dict[str, Path] = {}
    for p in raw_dir.glob("train-*-of-01357.parquet"):
        if p.is_file() and FINEVIDEO_PARQUET_RE.match(p.name):
            found[p.name] = p
    nested = raw_dir / "data"
    if nested.exists():
        for p in nested.glob("train-*-of-01357.parquet"):
            if p.is_file() and FINEVIDEO_PARQUET_RE.match(p.name) and p.name not in found:
                found[p.name] = p
    return [found[k] for k in sorted(found)]


def _delete_raw_finevideo_parquet(path: Path, raw_dir: Path) -> bool:
    p = Path(path)
    if not _is_safe_finevideo_raw_parquet(p, raw_dir):
        print(f"[produce] WARNING: refusing to delete non-FineVideo raw file {p}", flush=True)
        return False
    try:
        size_bytes = p.stat().st_size
        os.unlink(p)
    except FileNotFoundError:
        return False
    except Exception as e:
        print(f"[produce] WARNING: failed to delete raw parquet {p}: {e}", flush=True)
        return False
    print(
        f"[produce] CLEANUP deleted raw parquet {p} (freed {size_bytes / (1024.0 * 1024.0):.1f} MB)",
        flush=True,
    )
    return True


def _download_finevideo_parquet(raw_dir: Path, idx: int) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    fname = _finevideo_parquet_filename(idx)
    flat = raw_dir / fname
    if flat.exists() and flat.stat().st_size > 0:
        return flat
    nested = raw_dir / "data" / fname
    if nested.exists() and nested.stat().st_size > 0:
        try:
            os.replace(nested, flat)
        except OSError:
            import shutil
            shutil.move(str(nested), str(flat))
        return flat
    from huggingface_hub import hf_hub_download
    print(f"[produce] FINVIDEO downloading shard {int(idx):05d} ({fname}) -> {raw_dir}", flush=True)
    path = Path(
        hf_hub_download(
            repo_id=FINEVIDEO_HF_REPO,
            repo_type="dataset",
            filename=f"data/{fname}",
            local_dir=str(raw_dir),
        )
    )
    if not path.exists() or path.stat().st_size <= 0:
        raise RuntimeError(f"hf_hub_download returned empty/missing file for {fname}: {path}")
    if path.resolve() != flat.resolve():
        try:
            os.replace(path, flat)
        except OSError:
            import shutil
            shutil.move(str(path), str(flat))
    if not flat.exists() or flat.stat().st_size <= 0:
        raise RuntimeError(f"failed to stage FineVideo parquet at {flat}")
    return flat


def _iter_finevideo_parquet_tasks(
    p: Path,
    n_rows: int,
    tok,
    num_ticks: int,
    windows_per_video: int,
    completed_fn: Callable[[str], bool],
    max_clips: int = 0,
    skip_missing_fn: Optional[Callable[[str, str], None]] = None,
):
    try:
        import pyarrow.parquet as pq
    except Exception as e:
        print(f"[produce] WARNING: pyarrow unavailable: {e}", flush=True)
        return
    W = max(1, int(windows_per_video))
    dur_s = num_ticks * 0.5
    stem = p.stem
    try:
        pf = pq.ParquetFile(str(p))
        if n_rows <= 0:
            n_rows = int(pf.metadata.num_rows)
    except Exception as e:
        print(f"[produce] WARNING: FineVideo shard {p.name} open error: {e}", flush=True)
        return
    if n_rows > 0 and W > 0:
        if all(completed_fn(f"finevideo:{stem}:{r}:{w}") for r in range(n_rows) for w in range(W)):
            return
    row_idx = 0
    emitted = 0
    try:
        batches = pf.iter_batches(batch_size=8, columns=["mp4", "json"])
        for batch in batches:
            bnames = list(batch.schema.names)
            if "mp4" not in bnames:
                if skip_missing_fn is not None:
                    for r in range(int(batch.num_rows)):
                        local_idx = row_idx + r
                        for w in range(W):
                            skip_missing_fn(f"finevideo:{stem}:{local_idx}:{w}", "missing_mp4_column")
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
                    if skip_missing_fn is not None:
                        for cid in ids:
                            skip_missing_fn(cid, "row_read_error")
                    continue
                if not raw_mp4:
                    if skip_missing_fn is not None:
                        for cid in ids:
                            skip_missing_fn(cid, "missing_mp4")
                    continue
                if isinstance(raw_mp4, memoryview):
                    mp4_bytes = raw_mp4.tobytes()
                elif isinstance(raw_mp4, (bytes, bytearray)):
                    mp4_bytes = bytes(raw_mp4)
                else:
                    try:
                        mp4_bytes = bytes(raw_mp4)
                    except Exception:
                        if skip_missing_fn is not None:
                            for cid in ids:
                                skip_missing_fn(cid, "bad_mp4_bytes")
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
        return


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
    emitted = 0
    for s in shards:
        p = Path(s["path"])
        rem = (max_clips - emitted) if max_clips else 0
        if max_clips and rem <= 0:
            return
        for task in _iter_finevideo_parquet_tasks(
            p, int(s["n_rows"]), tok, num_ticks, windows_per_video,
            completed_fn, max_clips=rem,
        ):
            yield task
            emitted += 1
            if max_clips and emitted >= max_clips:
                return


class FineVideoRollingSource:
    """Rolling FineVideo parquet download -> extract -> verify -> cleanup pipeline."""

    def __init__(
        self,
        raw_dir: Path,
        tok,
        num_ticks: int,
        windows_per_video: int,
        writer: ShardWriter,
        auto_download: bool = False,
        shard_range: str = "",
        prefetch_window: int = 10,
        delete_raw: bool = False,
        max_clips: int = 0,
        download_fn: Optional[Callable[[Path, int], Path]] = None,
    ):
        self.raw_dir = Path(raw_dir)
        self.tok = tok
        self.num_ticks = int(num_ticks)
        self.windows_per_video = max(1, int(windows_per_video))
        self.writer = writer
        self.auto_download = bool(auto_download)
        self.selected = _parse_finevideo_shard_range(shard_range)
        self._selected_names = {_finevideo_parquet_filename(i) for i in self.selected}
        self.prefetch_window = max(1, int(prefetch_window))
        self.delete_raw = bool(delete_raw)
        self.max_clips = int(max_clips)
        self._emitted = 0
        self._download_fn = download_fn or _download_finevideo_parquet
        self._skip_missing = self._make_skip_missing()
        self._cleanup_completed_leftovers()
        self._reconcile_existing()

    def _make_skip_missing(self):
        def _skip(cid: str, reason: str = ""):
            self.writer.mark_skipped(cid, reason)
        return _skip

    def _cleanup_completed_leftovers(self):
        if not self.delete_raw:
            return
        by_name = {p.name: p for p in _list_raw_finevideo_parquets(self.raw_dir)}
        for name in sorted(self.writer.completed_parquets):
            p = by_name.get(name)
            if p is not None:
                _delete_raw_finevideo_parquet(p, self.raw_dir)

    def _reconcile_existing(self):
        """Mark/clean raw FineVideo parquets whose clips are already fully committed."""
        if not self.raw_dir.exists():
            return
        try:
            import pyarrow.parquet as pq
        except Exception:
            return
        W = self.windows_per_video
        for p in _list_raw_finevideo_parquets(self.raw_dir):
            name = p.name
            if self.writer.is_parquet_completed(name):
                continue
            try:
                pf = pq.ParquetFile(str(p))
                n_rows = int(pf.metadata.num_rows)
                del pf
            except Exception:
                continue
            if n_rows <= 0:
                continue
            stem = p.stem
            expected = [f"finevideo:{stem}:{r}:{w}" for r in range(n_rows) for w in range(W)]
            if self.writer.verify_clips_committed(expected):
                try:
                    self.writer.mark_parquet_completed(name)
                except Exception as e:
                    print(f"[produce] WARNING: failed to record completed_parquets {name}: {e}", flush=True)
                    continue
                print(f"[produce] PARQUET already fully committed in index: {name}", flush=True)
                if self.delete_raw:
                    _delete_raw_finevideo_parquet(p, self.raw_dir)

    def _raw_count(self) -> int:
        # Count raw parquet shards managed by the selected rolling range; existing
        # out-of-range Wave-1 files are handled separately by _cleanup/_reconcile.
        return sum(
            1 for p in _list_raw_finevideo_parquets(self.raw_dir)
            if p.name in self._selected_names
        )

    def _maintain_prefetch(self, start_pos: int):
        if not self.auto_download:
            return
        N = self.prefetch_window
        ahead = 0
        for pos in range(start_pos, len(self.selected)):
            idx = self.selected[pos]
            name = _finevideo_parquet_filename(idx)
            if self.writer.is_parquet_completed(name):
                continue
            flat = self.raw_dir / name
            nested = self.raw_dir / "data" / name
            if (flat.exists() and flat.stat().st_size > 0) or (nested.exists() and nested.stat().st_size > 0):
                ahead += 1
            else:
                if self.delete_raw:
                    if self._raw_count() >= N:
                        break
                else:
                    if ahead >= N:
                        break
                try:
                    self._download_fn(self.raw_dir, idx)
                except Exception as e:
                    print(f"[produce] WARNING: FineVideo shard {idx:05d} download failed: {e}", flush=True)
                    break
                if nested.exists() and not flat.exists():
                    try:
                        os.replace(nested, flat)
                    except OSError:
                        pass
                if not flat.exists() or flat.stat().st_size <= 0:
                    print(f"[produce] WARNING: FineVideo shard {idx:05d} missing after download", flush=True)
                    break
                ahead += 1
            if ahead >= N:
                break

    def finalize_parquet(self, event: dict) -> bool:
        p = Path(event["path"])
        name = p.name
        expected = event.get("expected_ids", [])
        if not self.writer.verify_clips_committed(expected):
            print(
                f"[produce] WARNING: FineVideo parquet {name} not fully committed "
                f"(shards/index check failed); keeping raw file",
                flush=True,
            )
            return False
        try:
            self.writer.mark_parquet_completed(name)
        except Exception as e:
            print(f"[produce] WARNING: failed to record completed_parquets {name}: {e}", flush=True)
            return False
        print(f"[produce] PARQUET completed {name} -> {self.writer.index_path}", flush=True)
        if self.delete_raw:
            _delete_raw_finevideo_parquet(p, self.raw_dir)
        return True

    def iter_tasks(self):
        self._maintain_prefetch(0)
        for pos, idx in enumerate(self.selected):
            if self.max_clips and self._emitted >= self.max_clips:
                return
            name = _finevideo_parquet_filename(idx)
            if self.writer.is_parquet_completed(name):
                continue
            flat = self.raw_dir / name
            nested = self.raw_dir / "data" / name
            p: Optional[Path] = None
            if flat.exists() and flat.stat().st_size > 0:
                p = flat
            elif nested.exists() and nested.stat().st_size > 0:
                try:
                    os.replace(nested, flat)
                    p = flat
                except OSError:
                    p = nested
            if p is None:
                if self.auto_download:
                    self._maintain_prefetch(pos)
                    if flat.exists() and flat.stat().st_size > 0:
                        p = flat
                    else:
                        print(
                            f"[produce] WARNING: cannot acquire FineVideo shard {idx:05d} "
                            f"(prefetch budget={self.prefetch_window}, raw_on_disk={self._raw_count()}); stopping FineVideo",
                            flush=True,
                        )
                        return
                else:
                    continue
            if self.writer.is_parquet_completed(name):
                if self.delete_raw:
                    _delete_raw_finevideo_parquet(p, self.raw_dir)
                continue
            try:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(str(p))
                n_rows = int(pf.metadata.num_rows)
                del pf
            except Exception as e:
                print(f"[produce] WARNING: FineVideo shard {name} unreadable: {e}", flush=True)
                continue
            W = self.windows_per_video
            stem = p.stem
            expected = [f"finevideo:{stem}:{r}:{w}" for r in range(n_rows) for w in range(W)]
            rem = (self.max_clips - self._emitted) if self.max_clips else 0
            for task in _iter_finevideo_parquet_tasks(
                p, n_rows, self.tok, self.num_ticks, W,
                self.writer.is_done, max_clips=rem,
                skip_missing_fn=self._skip_missing,
            ):
                yield task
                self._emitted += 1
                if self.max_clips and self._emitted >= self.max_clips:
                    return
            yield {
                "_event": "finevideo_parquet_done",
                "path": str(p),
                "name": name,
                "stem": stem,
                "shard_index": idx,
                "expected_ids": expected,
            }
            self._maintain_prefetch(pos + 1)


# ---------------------------------------------------------------------------
# Seamless Interaction rolling WebDataset .tar pipeline (facebook/seamless-interaction)
# ---------------------------------------------------------------------------
SEAMLESS_HF_REPO = "facebook/seamless-interaction"
SEAMLESS_TAR_RE = re.compile(r"^(naturalistic|improvised)_train_(\d{4})_(\d{4})\.tar$")


def _seamless_tar_key(split: str, batch: int, archive: int) -> str:
    return f"{split}_train_{int(batch):04d}_{int(archive):04d}.tar"


def seamless_tar_url(split: str, batch: int, archive: int) -> str:
    return (
        f"https://huggingface.co/datasets/{SEAMLESS_HF_REPO}/resolve/main/"
        f"{split}/train/{int(batch):04d}/{int(archive):04d}.tar"
    )


def _parse_seamless_batch_range(spec: str) -> List[int]:
    spec = str(spec or "").strip()
    if ":" not in spec:
        raise ValueError(f"--seamless-batch-range must be START:END (e.g. 0:10), got {spec!r}")
    a, b = spec.split(":", 1)
    start = int(a) if a.strip() else 0
    end = int(b)
    if start < 0 or end < start:
        raise ValueError(f"Invalid --seamless-batch-range {spec!r}: need 0 <= START <= END")
    return list(range(start, end))


def _is_safe_seamless_raw_tar(path: Path, raw_dir: Path) -> bool:
    try:
        p = Path(path).resolve()
        root = Path(raw_dir).resolve()
        p.relative_to(root)
    except Exception:
        return False
    if p.parent != root:
        return False
    if not SEAMLESS_TAR_RE.match(p.name):
        return False
    return p.is_file()


def _list_raw_seamless_tars(raw_dir: Path) -> List[Path]:
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return []
    return sorted(
        p for p in raw_dir.glob("*.tar")
        if p.is_file() and SEAMLESS_TAR_RE.match(p.name)
    )


def _delete_raw_seamless_tar(path: Path, raw_dir: Path) -> bool:
    p = Path(path)
    if not _is_safe_seamless_raw_tar(p, raw_dir):
        print(f"[produce] WARNING: refusing to delete non-Seamless raw file {p}", flush=True)
        return False
    try:
        size_bytes = p.stat().st_size
        os.unlink(p)
    except FileNotFoundError:
        return False
    except Exception as e:
        print(f"[produce] WARNING: failed to delete raw seamless tar {p}: {e}", flush=True)
        return False
    print(
        f"[produce] CLEANUP deleted raw tar {p} (freed {size_bytes / (1024.0 * 1024.0):.1f} MB)",
        flush=True,
    )
    return True


class SeamlessNotFound(RuntimeError):
    pass


class SeamlessDownloadError(RuntimeError):
    pass


def _download_seamless_tar(
    raw_dir: Path,
    split: str,
    batch: int,
    archive: int,
    timeout: float = 120.0,
) -> Path:
    """Public ungated HF WebDataset tar download with .part staging + atomic replace."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    key = _seamless_tar_key(split, batch, archive)
    dest = raw_dir / key
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = raw_dir / (key + ".part")
    if part.exists():
        try:
            part.unlink()
        except OSError:
            pass
    url = seamless_tar_url(split, batch, archive)
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    req = urllib.request.Request(url, headers={"User-Agent": "mimir-v12-producer"})
    print(f"[produce] SEAMLESS downloading {split} batch={batch:04d} archive={archive:04d} -> {dest}", flush=True)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as f:
            total = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
    except urllib.error.HTTPError as e:
        try:
            part.unlink()
        except OSError:
            pass
        if e.code in (401, 403, 404):
            raise SeamlessNotFound(f"HTTP {e.code} for {url}") from e
        raise SeamlessDownloadError(f"HTTP {e.code} for {url}") from e
    except Exception as e:
        try:
            part.unlink()
        except OSError:
            pass
        raise SeamlessDownloadError(f"download failed for {url}: {e}") from e
    if part.stat().st_size <= 0:
        try:
            part.unlink()
        except OSError:
            pass
        raise SeamlessDownloadError(f"empty download for {url}")
    os.replace(part, dest)
    print(f"[produce] SEAMLESS downloaded {key} ({total / (1024 * 1024):.1f} MB)", flush=True)
    return dest


def _seamless_metadata_words_and_vad(meta: dict) -> Tuple[List[dict], List[dict]]:
    """Extract aligned word timestamps and VAD intervals from Seamless Interaction JSON."""
    words: List[dict] = []
    vad: List[dict] = []
    tr = meta.get("metadata:transcript")
    if isinstance(tr, dict):
        tr = [tr]
    if isinstance(tr, list):
        for utt in tr:
            if not isinstance(utt, dict):
                continue
            ws = utt.get("words")
            if isinstance(ws, list) and ws:
                for w in ws:
                    if not isinstance(w, dict):
                        continue
                    text = str(w.get("word", w.get("text", "")) or "").strip()
                    if not text:
                        continue
                    st = _safe_float(w.get("start"), _safe_float(utt.get("start"), 0.0))
                    en = _safe_float(w.get("end"), st + 0.1)
                    words.append({"word": text, "start": st, "end": max(st, en)})
            else:
                utt_words = str(utt.get("transcript", "") or "").strip().split()
                s0 = _safe_float(utt.get("start"), 0.0)
                s1 = _safe_float(utt.get("end"), s0 + 0.5)
                if utt_words and s1 > s0:
                    for wi, w in enumerate(utt_words):
                        st = s0 + wi * (s1 - s0) / len(utt_words)
                        en = s0 + (wi + 1) * (s1 - s0) / len(utt_words)
                        words.append({"word": w, "start": st, "end": max(st, en)})
    vad_raw = meta.get("metadata:vad")
    if isinstance(vad_raw, dict):
        vad_raw = [vad_raw]
    if isinstance(vad_raw, list):
        for seg in vad_raw:
            if not isinstance(seg, dict):
                continue
            s0 = _safe_float(seg.get("start"), 0.0)
            s1 = _safe_float(seg.get("end"), s0)
            if s1 > s0:
                vad.append({"start": s0, "end": s1})
    return words, vad


def _align_seamless_text(words: List[dict], start_s: float, T: int, tok) -> List[List[int]]:
    tick_text: List[List[int]] = [[] for _ in range(T)]
    end_s = start_s + T * 0.5
    for w in words:
        st = float(w["start"])
        en = float(w["end"])
        if en <= start_s or st >= end_s:
            continue
        wt = 0.5 * (st + en)
        t_idx = int((wt - start_s) * 2.0)
        if 0 <= t_idx < T:
            tick_text[t_idx].extend(tok.encode(" " + w["word"], add_special_tokens=False))
    return tick_text


def _seamless_window_starts(
    words: List[dict],
    vad: List[dict],
    dur_s: float,
    clip_s: float,
    stride_s: float,
    windows_per_interaction: int = 0,
) -> List[float]:
    if dur_s <= 0.0:
        return []
    max_start = max(0.0, dur_s - clip_s - 0.05)
    step = max(0.5, float(stride_s))
    n = int(math.floor(max_start / step)) + 1 if max_start > 0.0 else 1
    starts = sorted({round(min(max_start, wi * step), 3) for wi in range(max(1, n))})
    if starts and dur_s >= clip_s and starts[-1] + clip_s < dur_s - 0.5:
        starts = sorted(set(starts + [round(max_start, 3)]))
    kept: List[float] = []
    for s in starts:
        e = s + clip_s
        has_speech = any(not (w["end"] <= s or w["start"] >= e) for w in words)
        if not has_speech:
            has_speech = any(not (v["end"] <= s or v["start"] >= e) for v in vad)
        if has_speech or (not words and not vad):
            kept.append(float(s))
    W = int(windows_per_interaction or 0)
    if W > 0 and len(kept) > W:
        if W == 1:
            idxs = [len(kept) // 2]
        else:
            idxs = sorted({int(round(k * (len(kept) - 1) / (W - 1))) for k in range(W)})
        kept = [kept[i] for i in idxs]
    return kept


def _seamless_interaction_windows(
    stem: str,
    meta: dict,
    dur_hint_s: float,
    num_ticks: int,
    stride_s: float,
    windows_per_interaction: int,
    cid_prefix: str,
) -> List[dict]:
    clip_s = num_ticks * 0.5
    words, vad = _seamless_metadata_words_and_vad(meta)
    dur_s = max(
        [dur_hint_s]
        + [w["end"] for w in words]
        + [v["end"] for v in vad]
    )
    starts = _seamless_window_starts(
        words, vad, dur_s, clip_s, stride_s, windows_per_interaction
    )
    out = []
    for start_s in starts:
        cid = f"{cid_prefix}:{stem}:t{int(round(start_s * 2.0)):05d}"
        out.append({
            "clip_id": cid,
            "start_s": start_s,
            "words": words,
            "transcript": " ".join(w["word"] for w in words).strip(),
        })
    return out


def _iter_seamless_tar_tasks(
    tar_path: Path,
    tok,
    num_ticks: int,
    stride_s: float,
    windows_per_interaction: int,
    completed_fn: Callable[[str], bool],
    cid_prefix: str,
    expected_ids: Optional[List[str]] = None,
    max_clips: int = 0,
):
    """Stream a downloaded Seamless .tar and yield 10s V+A clip tasks.

    Each tar bundles ~4 files per interaction: .json (metadata:transcript words +
    metadata:vad), .mp4 (1080x1920 H.264 + 48kHz AAC), .npz (ignored), .wav (ignored;
    audio is decoded from mp4 by PyAV to stay synchronized with video).
    """
    emitted = 0
    pending_json: Dict[str, dict] = {}
    pending_mp4: Dict[str, bytes] = {}

    def _make_tasks(stem: str, meta: dict, mp4_bytes: bytes):
        dur_hint = 0.0
        if mp4_bytes:
            try:
                with live.av.open(io.BytesIO(mp4_bytes)) as c:
                    if c.duration:
                        dur_hint = float(c.duration / live.av.time_base)
            except Exception:
                dur_hint = 0.0
        return _seamless_interaction_windows(
            stem, meta, dur_hint, num_ticks, stride_s, windows_per_interaction, cid_prefix
        )

    with tarfile.open(str(tar_path), mode="r:") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = Path(member.name).name
            stem, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext == ".json":
                f = tf.extractfile(member)
                meta = _parse_meta_dict(f.read() if f is not None else b"")
                if stem in pending_mp4:
                    mp4_bytes = pending_mp4.pop(stem)
                    wins = _make_tasks(stem, meta, mp4_bytes)
                    for w in wins:
                        if expected_ids is not None:
                            expected_ids.append(w["clip_id"])
                        if completed_fn(w["clip_id"]):
                            continue
                        yield {
                            "clip_id": w["clip_id"], "source": "seamless_interaction",
                            "dataset": "seamless_interaction", "kind": "seamless",
                            "mp4_bytes": mp4_bytes, "meta": meta, "words": w["words"],
                            "start_s": w["start_s"], "num_ticks": num_ticks,
                            "transcript": w["transcript"],
                        }
                        emitted += 1
                        if max_clips and emitted >= max_clips:
                            return
                else:
                    pending_json[stem] = meta
            elif ext == ".mp4":
                meta = pending_json.pop(stem, None)
                f = tf.extractfile(member)
                mp4_bytes = f.read() if f is not None else b""
                if not mp4_bytes:
                    continue
                if meta is None:
                    pending_mp4[stem] = mp4_bytes
                    continue
                wins = _make_tasks(stem, meta, mp4_bytes)
                for w in wins:
                    if expected_ids is not None:
                        expected_ids.append(w["clip_id"])
                    if completed_fn(w["clip_id"]):
                        continue
                    yield {
                        "clip_id": w["clip_id"], "source": "seamless_interaction",
                        "dataset": "seamless_interaction", "kind": "seamless",
                        "mp4_bytes": mp4_bytes, "meta": meta, "words": w["words"],
                        "start_s": w["start_s"], "num_ticks": num_ticks,
                        "transcript": w["transcript"],
                    }
                    emitted += 1
                    if max_clips and emitted >= max_clips:
                        return


def _compute_seamless_tar_clip_ids(
    tar_path: Path,
    num_ticks: int,
    stride_s: float,
    windows_per_interaction: int,
    cid_prefix: str,
) -> List[str]:
    """Compute deterministic clip IDs from tar metadata only (no media decode)."""
    ids: List[str] = []
    pending_json: Dict[str, dict] = {}
    with tarfile.open(str(tar_path), mode="r:") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = Path(member.name).name
            stem, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext == ".json":
                f = tf.extractfile(member)
                meta = _parse_meta_dict(f.read() if f is not None else b"")
                pending_json[stem] = meta
            elif ext == ".mp4":
                meta = pending_json.pop(stem, None)
                if meta is None:
                    continue
                wins = _seamless_interaction_windows(
                    stem, meta, 0.0, num_ticks, stride_s, windows_per_interaction, cid_prefix
                )
                ids.extend(w["clip_id"] for w in wins)
    return ids


def _decode_seamless(task: dict, tok, num_ticks: int) -> Optional[dict]:
    T = int(task["num_ticks"])
    start_s = float(task["start_s"])
    frames, wav, has_audio = live.decode_mp4_window_pyav(task["mp4_bytes"], start_s, T, 16000)
    if frames is None and not has_audio:
        return None
    tick_text = _align_seamless_text(task.get("words") or [], start_s, T, tok)
    return {
        "clip_id": task["clip_id"], "source": "seamless_interaction", "video_id": None,
        "frames": frames, "wav": wav, "has_vision": frames is not None,
        "has_audio": bool(has_audio), "drop_a": not bool(has_audio),
        "tick_text": tick_text, "num_ticks": T,
        "transcript": str(task.get("transcript", "") or "").strip(),
    }


class SeamlessRollingSource:
    """Rolling facebook/seamless-interaction tar download -> extract -> verify -> delete."""

    def __init__(
        self,
        raw_dir: Path,
        tok,
        num_ticks: int,
        stride_s: float,
        windows_per_interaction: int,
        writer: ShardWriter,
        split: str = "naturalistic",
        batch_range: str = "0:10",
        max_shards_per_batch: int = 40,
        prefetch_window: int = 2,
        delete_raw: bool = False,
        max_clips: int = 0,
        download_fn: Optional[Callable[[Path, str, int, int], Path]] = None,
    ):
        self.raw_dir = Path(raw_dir)
        self.tok = tok
        self.num_ticks = int(num_ticks)
        self.stride_s = float(stride_s)
        self.windows_per_interaction = int(windows_per_interaction or 0)
        self.writer = writer
        self.split = str(split)
        self.batches = _parse_seamless_batch_range(batch_range)
        self.max_shards_per_batch = max(0, int(max_shards_per_batch))
        self.selected: List[Tuple[int, int]] = [
            (b, a) for b in self.batches for a in range(self.max_shards_per_batch)
        ]
        self._selected_keys = {
            _seamless_tar_key(self.split, b, a) for b, a in self.selected
        }
        self.prefetch_window = max(1, int(prefetch_window))
        self.delete_raw = bool(delete_raw)
        self.max_clips = int(max_clips)
        self._emitted = 0
        self._dead_batches: set = set()
        self._download_fn = download_fn or _download_seamless_tar
        self._cleanup_completed_leftovers()
        self._reconcile_existing()

    def _cid_prefix(self, batch: int, archive: int) -> str:
        return (
            f"seamless_interaction:{self.split}_train_"
            f"{int(batch):04d}_{int(archive):04d}"
        )

    def _parse_key(self, key: str) -> Optional[Tuple[int, int]]:
        m = SEAMLESS_TAR_RE.match(Path(key).name)
        if not m:
            return None
        return int(m.group(2)), int(m.group(3))

    def _cleanup_completed_leftovers(self):
        if not self.delete_raw:
            return
        by_name = {p.name: p for p in _list_raw_seamless_tars(self.raw_dir)}
        for name in sorted(self.writer.completed_parquets):
            p = by_name.get(name)
            if p is not None:
                _delete_raw_seamless_tar(p, self.raw_dir)

    def _reconcile_existing(self):
        if not self.raw_dir.exists():
            return
        for p in _list_raw_seamless_tars(self.raw_dir):
            name = p.name
            if name not in self._selected_keys:
                continue
            if self.writer.is_parquet_completed(name):
                if self.delete_raw:
                    _delete_raw_seamless_tar(p, self.raw_dir)
                continue
            ba = self._parse_key(name)
            if ba is None:
                continue
            batch, archive = ba
            try:
                expected = _compute_seamless_tar_clip_ids(
                    p, self.num_ticks, self.stride_s, self.windows_per_interaction,
                    self._cid_prefix(batch, archive),
                )
            except Exception:
                continue
            if self.writer.verify_clips_committed(expected):
                try:
                    self.writer.mark_parquet_completed(name)
                except Exception as e:
                    print(f"[produce] WARNING: failed to record completed_parquets {name}: {e}", flush=True)
                    continue
                print(f"[produce] TAR already fully committed in index: {name}", flush=True)
                if self.delete_raw:
                    _delete_raw_seamless_tar(p, self.raw_dir)

    def _raw_count(self) -> int:
        return sum(
            1 for p in _list_raw_seamless_tars(self.raw_dir)
            if p.name in self._selected_keys
        )

    def _maintain_prefetch(self, start_pos: int):
        N = self.prefetch_window
        ahead = 0
        for pos in range(start_pos, len(self.selected)):
            batch, archive = self.selected[pos]
            if batch in self._dead_batches:
                continue
            name = _seamless_tar_key(self.split, batch, archive)
            if self.writer.is_parquet_completed(name):
                continue
            dest = self.raw_dir / name
            if dest.exists() and dest.stat().st_size > 0:
                ahead += 1
            else:
                if self.delete_raw:
                    if self._raw_count() >= N:
                        break
                else:
                    if ahead >= N:
                        break
                try:
                    self._download_fn(self.raw_dir, self.split, batch, archive)
                except SeamlessNotFound as e:
                    print(f"[produce] SEAMLESS not found {name}: {e}; stopping this batch", flush=True)
                    self._dead_batches.add(batch)
                    continue
                except Exception as e:
                    print(f"[produce] WARNING: Seamless tar {name} download failed: {e}", flush=True)
                    break
                if not dest.exists() or dest.stat().st_size <= 0:
                    print(f"[produce] WARNING: Seamless tar {name} missing after download", flush=True)
                    break
                ahead += 1
            if ahead >= N:
                break

    def finalize_tar(self, event: dict) -> bool:
        p = Path(event["path"])
        name = p.name
        expected = event.get("expected_ids", [])
        if not self.writer.verify_clips_committed(expected):
            print(
                f"[produce] WARNING: Seamless tar {name} not fully committed "
                f"(shards/index check failed); keeping raw file",
                flush=True,
            )
            return False
        try:
            self.writer.mark_parquet_completed(name)
        except Exception as e:
            print(f"[produce] WARNING: failed to record completed_parquets {name}: {e}", flush=True)
            return False
        print(f"[produce] TAR completed {name} -> {self.writer.index_path}", flush=True)
        if self.delete_raw:
            _delete_raw_seamless_tar(p, self.raw_dir)
        return True

    def iter_tasks(self):
        self._maintain_prefetch(0)
        for pos, (batch, archive) in enumerate(self.selected):
            if self.max_clips and self._emitted >= self.max_clips:
                return
            if batch in self._dead_batches:
                continue
            name = _seamless_tar_key(self.split, batch, archive)
            if self.writer.is_parquet_completed(name):
                continue
            dest = self.raw_dir / name
            if not (dest.exists() and dest.stat().st_size > 0):
                self._maintain_prefetch(pos)
                if not (dest.exists() and dest.stat().st_size > 0):
                    try:
                        self._download_fn(self.raw_dir, self.split, batch, archive)
                    except SeamlessNotFound as e:
                        print(f"[produce] SEAMLESS not found {name}: {e}", flush=True)
                        self._dead_batches.add(batch)
                        continue
                    except Exception as e:
                        print(f"[produce] WARNING: Seamless tar {name} download failed: {e}", flush=True)
                        continue
                if not (dest.exists() and dest.stat().st_size > 0):
                    continue
            if self.writer.is_parquet_completed(name):
                if self.delete_raw:
                    _delete_raw_seamless_tar(dest, self.raw_dir)
                continue
            expected: List[str] = []
            rem = (self.max_clips - self._emitted) if self.max_clips else 0
            cid_prefix = self._cid_prefix(batch, archive)
            for task in _iter_seamless_tar_tasks(
                dest, self.tok, self.num_ticks, self.stride_s,
                self.windows_per_interaction, self.writer.is_done,
                cid_prefix=cid_prefix, expected_ids=expected, max_clips=rem,
            ):
                yield task
                self._emitted += 1
                if self.max_clips and self._emitted >= self.max_clips:
                    return
            yield {
                "_event": "seamless_tar_done",
                "path": str(dest),
                "name": name,
                "batch": batch,
                "archive": archive,
                "expected_ids": expected,
            }
            self._maintain_prefetch(pos + 1)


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
    if kind == "seamless":
        return _decode_seamless(task, tok, num_ticks)
    if kind == "stress":
        lock = ctx.get("st_ds_lock")
        if lock is None:
            return _decode_stress(task, ctx["st_ds"], tok, num_ticks)
        with lock:
            return _decode_stress(task, ctx["st_ds"], tok, num_ticks)
    raise ValueError(f"Unknown task kind: {kind}")


class OrderedDecodePrefetcher:
    """Bounded ordered CPU decode prefetch with FineVideo event barriers."""

    def __init__(self, gen, decode_fn, max_workers: int = 0, max_prefetch: int = 0):
        self.gen = iter(gen)
        self.decode_fn = decode_fn
        self.max_workers = max(0, int(max_workers))
        self.max_prefetch = max(0, int(max_prefetch))
        self.enabled = self.max_workers > 1 and self.max_prefetch > 0
        self.can_fetch: Optional[Callable[[], bool]] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        if self.enabled:
            self._executor = ThreadPoolExecutor(
                max_workers=self.max_workers, thread_name_prefix="v12-decode"
            )
        self._pending: deque = deque()
        self._gen_done = False
        self._event_barrier = False
        self._returned_event = False
        self._closed = False

    def pending_clip_count(self) -> int:
        return sum(1 for _task, _fut, is_event in self._pending if not is_event)

    def has_pending_event(self) -> bool:
        return any(is_event for _task, _fut, is_event in self._pending)

    def _fill(self):
        if self._closed:
            return
        limit = self.max_prefetch if self.enabled else 1
        while not self._gen_done and not self._event_barrier and len(self._pending) < limit:
            if self.can_fetch is not None and not self.can_fetch():
                break
            try:
                task = next(self.gen)
            except StopIteration:
                self._gen_done = True
                break
            if isinstance(task, dict) and task.get("_event"):
                self._pending.append((task, None, True))
                self._event_barrier = True
                break
            if self.enabled:
                fut = self._executor.submit(self.decode_fn, task)
                self._pending.append((task, fut, False))
            else:
                self._pending.append((task, None, False))
                break

    def next_item(self):
        if self._returned_event:
            self._returned_event = False
            self._event_barrier = False
        self._fill()
        if not self._pending:
            raise StopIteration
        task, fut, is_event = self._pending.popleft()
        if is_event:
            # Keep the barrier armed until the next call so the consumer can
            # process (finalize/delete) the event before later tasks decode.
            self._returned_event = True
            return ("event", task, None)
        if fut is None:
            try:
                decoded = self.decode_fn(task)
            except Exception as e:
                return ("error", task, e)
            return ("clip", task, decoded)
        try:
            decoded = fut.result()
        except Exception as e:
            return ("error", task, e)
        return ("clip", task, decoded)

    def close(self, cancel: bool = False):
        if self._closed:
            return
        self._closed = True
        self._pending.clear()
        ex = self._executor
        self._executor = None
        if ex is not None:
            try:
                ex.shutdown(wait=True, cancel_futures=bool(cancel))
            except TypeError:
                ex.shutdown(wait=True)


def _close_prefetcher(st: dict, cancel: bool = False):
    prefetcher = st.pop("prefetcher", None)
    if prefetcher is not None:
        prefetcher.close(cancel=cancel)


def _run_turn(st: dict, n_budget: int, tok, encoder: FeatureEncoder, stats: Stats,
              device: torch.device, args, ctx: dict):
    writer: ShardWriter = st["writer"]
    gen = st["gen"]
    buffer: List[dict] = []
    attempted = 0
    prefetcher = st.get("prefetcher")
    if prefetcher is None:
        def _decode(task):
            return _decode_task(task, tok, args.num_ticks, ctx)
        prefetcher = OrderedDecodePrefetcher(
            gen, _decode,
            max_workers=getattr(args, "decode_workers", 0),
            max_prefetch=getattr(args, "decode_prefetch", 0),
        )
        if args.max_clips_per_dataset:
            prefetcher.can_fetch = (
                lambda: st["attempted"] + prefetcher.pending_clip_count() < args.max_clips_per_dataset
            )
        st["prefetcher"] = prefetcher
    try:
        while attempted < n_budget and not st["exhausted"]:
            if (args.max_clips_per_dataset
                    and st["attempted"] >= args.max_clips_per_dataset
                    and not prefetcher.has_pending_event()):
                st["exhausted"] = True
                break
            try:
                kind, task, payload = prefetcher.next_item()
            except StopIteration:
                st["exhausted"] = True
                break
            if kind == "event":
                # Drain pending decoded clips + flush writer so every clip from this
                # parquet is atomically published before we verify & delete raw.
                if buffer:
                    _encode_and_add(buffer, writer, encoder, stats, device)
                    buffer.clear()
                entry = writer.flush()
                if entry is not None:
                    _log_shard(writer.dataset, entry, stats, device)
                finalizer = st.get("finalize_parquet")
                ok = True
                if finalizer is not None:
                    try:
                        ok = bool(finalizer(task))
                    except Exception as e:
                        ok = False
                        print(f"[produce] WARNING: FineVideo finalize failed for {task.get('name')}: {e}", flush=True)
                task["_finalized_ok"] = ok
                continue
            if writer.is_done(task["clip_id"]):
                continue
            if args.max_clips_per_dataset and st["attempted"] >= args.max_clips_per_dataset:
                st["exhausted"] = True
                break
            attempted += 1
            st["attempted"] += 1
            if kind == "error":
                print(f"[produce] WARNING: decode failed for {task['clip_id']}: {payload}", flush=True)
                decoded = None
            else:
                decoded = payload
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
            _close_prefetcher(st, cancel=True)
            entry = writer.flush()
            if entry is not None:
                _log_shard(writer.dataset, entry, stats, device)
            print(f"[produce] dataset={writer.dataset} EXHAUSTED | {stats.format_rate()}", flush=True)
    except BaseException:
        _close_prefetcher(st, cancel=True)
        raise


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
        f"a-only={args.clips_per_shard_audio} (override={args.clips_per_shard}) | "
        f"fast_a4000={args.fast_a4000} frame_batch={args.frame_batch} "
        f"audio_batch={args.audio_batch} encode_batch_va={args.encode_batch_va} "
        f"encode_batch_audio={args.encode_batch_audio} decode_workers={args.decode_workers} "
        f"decode_prefetch={args.decode_prefetch}",
        flush=True,
    )

    encoder = FeatureEncoder(device, args.dino_name, args.wavlm_name,
                             frame_batch=args.frame_batch, audio_batch=args.audio_batch)

    selected = [d.strip() for d in args.datasets.split(",") if d.strip()]
    valid_known = {"finevideo", "realtalk", "multidialog", "stress17k", "seamless_interaction"}
    for d in selected:
        if d not in valid_known:
            raise ValueError(f"Unknown dataset in --datasets: {d} (valid: {sorted(valid_known)})")

    stats = Stats(["realtalk_val"] + selected)
    ctx: dict = {"st_ds_lock": threading.Lock()}

    # -------- Priority 0: held-out RealTalk validation shard --------
    if not args.no_val:
        process_val_priority(cache_dir, tok, encoder, stats, device, args, ctx)

    # -------- Training datasets (interleaved round-robin chunks) --------
    states: List[dict] = []
    for ds in selected:
        if args.clips_per_shard > 0:
            per = int(args.clips_per_shard)
        else:
            per = int(args.clips_per_shard_va if ds in ("finevideo", "realtalk", "seamless_interaction") else args.clips_per_shard_audio)
        writer = ShardWriter(cache_dir, ds, per)
        extra_state: dict = {}
        if ds == "finevideo":
            if args.finevideo_auto_download or args.delete_raw_after_extract or args.finevideo_shard_range:
                rolling = FineVideoRollingSource(
                    Path(args.finevideo_dir), tok, args.num_ticks,
                    args.finevideo_windows_per_video, writer,
                    auto_download=args.finevideo_auto_download,
                    shard_range=args.finevideo_shard_range,
                    prefetch_window=args.finevideo_prefetch_window,
                    delete_raw=args.delete_raw_after_extract,
                    max_clips=args.max_clips_per_dataset,
                )
                gen = rolling.iter_tasks()
                extra_state["finalize_parquet"] = rolling.finalize_parquet
                print(
                    f"[produce] FineVideo rolling pipeline: auto_download={args.finevideo_auto_download} "
                    f"shard_range={args.finevideo_shard_range or '0:1357'} "
                    f"prefetch_window={args.finevideo_prefetch_window} "
                    f"delete_raw_after_extract={args.delete_raw_after_extract} "
                    f"completed_parquets={len(writer.completed_parquets)}",
                    flush=True,
                )
            else:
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
        elif ds == "seamless_interaction":
            rolling = SeamlessRollingSource(
                Path(args.seamless_dir), tok, args.num_ticks,
                args.seamless_stride_s, args.seamless_windows_per_interaction,
                writer,
                split=args.seamless_split,
                batch_range=args.seamless_batch_range,
                max_shards_per_batch=args.seamless_max_shards_per_batch,
                prefetch_window=args.seamless_prefetch_window,
                delete_raw=args.delete_raw_after_extract,
                max_clips=args.max_clips_per_dataset,
            )
            gen = rolling.iter_tasks()
            extra_state["finalize_parquet"] = rolling.finalize_tar
            print(
                f"[produce] Seamless Interaction rolling pipeline: split={args.seamless_split} "
                f"batch_range={args.seamless_batch_range} max_shards_per_batch={args.seamless_max_shards_per_batch} "
                f"prefetch_window={args.seamless_prefetch_window} "
                f"delete_raw_after_extract={args.delete_raw_after_extract} "
                f"stride={args.seamless_stride_s}s windows_per_interaction={args.seamless_windows_per_interaction} "
                f"completed_tars={len(writer.completed_parquets)}",
                flush=True,
            )
            encode_batch = args.encode_batch_va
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
            **extra_state,
        })
        print(
            f"[produce] queued dataset={ds} clips_per_shard={per} chunk={chunk} "
            f"encode_batch={encode_batch} existing_shards={len(writer.shards)}",
            flush=True,
        )

    active = [st for st in states]
    round_idx = 0
    try:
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
    finally:
        for st in states:
            _close_prefetcher(st, cancel=True)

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
