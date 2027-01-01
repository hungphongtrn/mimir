#!/usr/bin/env python3
"""Pre-cache frozen DINOv2 L12 + WavLM features for Mimir v12/v14 Stage 1.5 SFT.

Stage 1.5 SFT normally decodes live MP4/WAV media and runs frozen DINOv2 + WavLM
for every QA pair. OmniVideo-100K has ~100k QA rows over only ~5.2k unique mp4s,
so the same clip is redundantly encoded ~19x. This producer encodes each unique
media clip ONCE, using the EXACT same adaptive temporal sampling (num_ticks=20)
and feature contract as train_v12_sft_stage15.py:

  - frames: decode_video_frames_adaptive(spec_media, num_ticks=20)
            -> DINOv2-base L12 patches [T, 256, 768] fp16
  - audio legacy (default --audio-num-layers 1 --audio-target-hz 24.0):
            -> WavLM-base-plus L12 h48 [T*24, 768] fp16 (CACHE_VERSION=1)
  - audio Mimir v14 (--audio-num-layers 13 --audio-target-hz 12.0):
            -> WavLM-base-plus all 13 hidden states L0..L12, exact parity with
               MimirV12Live.extract_live_audio_ml13 & produce_v14_ml13_a4000.py
            -> Float16[T*6, 13, 768] (12 Hz = 6 audio tokens/tick, CACHE_VERSION=2)

Output layout (<out-dir>/<dataset>/shard_*.pt):

  {
    "version": 1, "dataset": "omnivideo", "shard_id": 0, "clips": [
      {"media_key": "...", "dataset": "omnivideo", "group": "...",
       "v_patches": Float16[T,256,768], "a_feats": Float16[T*24,768],
       "qas": [{"clip_id": ..., "prompt": ..., "answer": ..., "group": ...}, ...]}
    ]
  }

When --audio-num-layers > 1 or --audio-target-hz != 24.0, shard payloads and
index*.json additionally store "version": 2, "audio_num_layers",
"audio_target_hz" and "audio_tokens_per_tick". Legacy 1-layer 24 Hz caches stay
byte/schema-compatible with CACHE_VERSION = 1.

QA rows sharing one media clip are stored as a list of qas on that single clip
entry, so features are never duplicated on disk. Per-dataset index files hold
completed media_keys for O(1) resume. --shard-index / --num-shards deterministically
partition unique media keys by hash so multiple GPUs (e.g. 4x3090 + A4000 on
hanoi) can pre-cache in parallel without collisions.

Example (hanoi, GPU 3 / A4000, Mimir v14 all-13-layer @ 12 Hz):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 \
  /data/extrahome/miniconda3/envs/JP310/bin/python3 \
      scripts/precache_v12_sft.py --device cuda:0 --datasets omnivideo,meld,ssb_human \
      --audio-num-layers 13 --audio-target-hz 12.0 --clips-per-shard 32 \
      --decode-workers 4 --batch-size 16 --out-dir data/v14_sft_ml13_cache

Legacy v12 (L12 @ 24 Hz, exact default behavior):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=3 ... scripts/precache_v12_sft.py \
      --device cuda:0 --datasets omnivideo,meld,ssb_human --out-dir data/v12_sft_cache

Optional 4-GPU parallel pre-cache on 4x3090 (shard k of 4 on GPU k):
  for k in 0 1 2 3; do
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$k ... scripts/precache_v12_sft.py \
      --device cuda:0 --shard-index $k --num-shards 4 &
  done; wait

Notes:
  - Set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 when running multiple decode
    workers or parallel shard processes to avoid CPU thread oversubscription.
  - Set CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA_VISIBLE_DEVICES indices match nvidia-smi.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_v12_sft_stage15 as sft  # noqa: E402

CACHE_VERSION = 1
CACHE_VERSION_ML = 2


def audio_tokens_per_tick_for(audio_target_hz: float) -> int:
    return max(1, int(round(float(audio_target_hz) * 0.5)))


def build_audio_cache_meta(audio_num_layers: int = 1, audio_target_hz: float = 24.0) -> dict:
    """Return cache-contract metadata; legacy 1-layer 24 Hz keeps version 1 schema."""
    L = int(audio_num_layers or 1)
    hz = float(audio_target_hz if audio_target_hz is not None else 24.0)
    if L > 1 or abs(hz - 24.0) > 1e-6:
        return {
            "version": CACHE_VERSION_ML,
            "audio_num_layers": L,
            "audio_target_hz": hz,
            "audio_tokens_per_tick": audio_tokens_per_tick_for(hz),
        }
    return {"version": CACHE_VERSION}
DEFAULT_DINO = "facebook/dinov2-with-registers-base"
DEFAULT_WAVLM = "microsoft/wavlm-base-plus"


def parse_args(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(description="Mimir v12 Stage 1.5 SFT feature pre-cacher")
    ap.add_argument("--data-root", default="data/raw_sft")
    ap.add_argument("--omnivideo-dir", default=None)
    ap.add_argument("--meld-dir", default=None)
    ap.add_argument("--out-dir", default="data/v12_sft_cache")
    ap.add_argument("--datasets", default="omnivideo,meld,ssb_human",
                    help="Comma-separated subset of: omnivideo,meld,ssb_human")
    ap.add_argument("--num-ticks", type=int, default=20)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--decode-workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16, help="Unique clips per GPU encode batch")
    ap.add_argument("--frame-batch", type=int, default=128, help="Frames per frozen DINOv2 forward")
    ap.add_argument("--audio-batch", type=int, default=16, help="Clips per frozen WavLM forward")
    ap.add_argument("--mosei-dir", default=None)
    ap.add_argument("--clips-per-shard", type=int, default=64,
                    help="Clips per shard (default 64 for legacy; 32 recommended for v14 13-layer NFS reads)")
    ap.add_argument("--audio-num-layers", type=int, default=1,
                    help="WavLM layers to cache: 1 = legacy L12 (default), 13 = Mimir v14 L0..L12")
    ap.add_argument("--audio-target-hz", type=float, default=24.0,
                    help="Cached multi-layer audio rate (default 24.0 legacy; pass 12.0 for Mimir v14 -> 6/tick)")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-clips", type=int, default=0, help="Debug/testing cap per dataset (0=unlimited)")
    ap.add_argument("--auto-download", action="store_true")
    ap.add_argument("--dino-name", default=DEFAULT_DINO)
    ap.add_argument("--wavlm-name", default=DEFAULT_WAVLM)
    ap.add_argument("--log-every-s", type=float, default=15.0)
    args = ap.parse_args(argv)
    if args.num_shards < 1 or args.shard_index < 0 or args.shard_index >= args.num_shards:
        ap.error("require 0 <= --shard-index < --num-shards and --num-shards >= 1")
    if args.batch_size < 1 or args.num_ticks < 1:
        ap.error("--batch-size and --num-ticks must be >= 1")
    if args.audio_num_layers < 1:
        ap.error("--audio-num-layers must be >= 1")
    if not (0.0 < args.audio_target_hz <= 24.0):
        ap.error("--audio-target-hz must be in (0, 24]")
    return args


# ---------------------------------------------------------------------------
# Media deduplication (unique clip features, QA rows stored once per clip)
# ---------------------------------------------------------------------------
def _norm_path(p: object) -> str:
    try:
        return str(Path(str(p)).expanduser().resolve())
    except Exception:
        return str(p)


def media_key_for_spec(spec: dict) -> Optional[str]:
    """Deterministic unique-clip key for an SFT media spec (None for text-only)."""
    if spec.get("text_only"):
        return None
    key = spec.get("media_key")
    if key:
        return str(key)
    vbytes = spec.get("video_bytes")
    abytes = spec.get("audio_bytes")
    if vbytes is not None or abytes is not None:
        h = hashlib.sha1()
        if vbytes is not None:
            h.update(b"v:")
            h.update(bytes(vbytes))
        if abytes is not None:
            h.update(b"a:")
            h.update(bytes(abytes))
        return "bytes:" + h.hexdigest()
    vp = spec.get("video_path")
    ap = spec.get("audio_path")
    if vp is None and ap is None:
        return None
    if vp is not None and ap is not None:
        nvp, nap = _norm_path(vp), _norm_path(ap)
        if nvp == nap:
            return "path:" + nvp
        return f"path:{nvp}|audio:{nap}"
    if vp is not None:
        return "path:" + _norm_path(vp)
    return "audio:" + _norm_path(ap)


def group_specs_by_media(specs: Iterable[dict]) -> "OrderedDict[str, dict]":
    """Group QA specs by unique media clip, preserving first-seen order."""
    groups: "OrderedDict[str, dict]" = OrderedDict()
    for sp in specs:
        key = media_key_for_spec(sp)
        if key is None:
            continue
        qa = {
            "clip_id": str(sp.get("clip_id", "")),
            "prompt": str(sp.get("prompt", "")),
            "answer": str(sp.get("answer", "")),
            "group": str(sp.get("group", sp.get("clip_id", ""))),
        }
        if not qa["answer"].strip():
            continue
        if key not in groups:
            media_spec = {
                "text_only": False,
                "video_path": sp.get("video_path"),
                "audio_path": sp.get("audio_path"),
                "video_bytes": sp.get("video_bytes"),
                "audio_bytes": sp.get("audio_bytes"),
                "video_is_av": sp.get("video_is_av", True),
                "duration": float(sp.get("duration") or 0.0),
            }
            groups[key] = {
                "media_key": key,
                "dataset": str(sp.get("dataset", "")),
                "group": qa["group"],
                "media_spec": media_spec,
                "qas": [],
            }
        else:
            # Keep the longest duration hint for adaptive audio sampling.
            dur = float(sp.get("duration") or 0.0)
            if dur > float(groups[key]["media_spec"].get("duration") or 0.0):
                groups[key]["media_spec"]["duration"] = dur
        groups[key]["qas"].append(qa)
    return groups


# ---------------------------------------------------------------------------
# Resume / deterministic sharding state
# ---------------------------------------------------------------------------
def partition_of_media_key(media_key: str, num_shards: int) -> int:
    if num_shards <= 1:
        return 0
    return int(sft.stable_u64(str(media_key))) % int(num_shards)


def select_partition(entries: Iterable[dict], shard_index: int, num_shards: int) -> Iterator[dict]:
    for e in entries:
        if partition_of_media_key(str(e["media_key"]), num_shards) == int(shard_index):
            yield e


def _partition_prefix(shard_index: int, num_shards: int) -> str:
    if num_shards <= 1:
        return "shard_"
    return f"shard_p{int(shard_index):02d}_"


class SftCacheShardWriter:
    """Atomic sharded writer with resume-by-media_key support."""

    def __init__(self, out_dir: Path, dataset: str, clips_per_shard: int = 64,
                 shard_index: int = 0, num_shards: int = 1,
                 audio_num_layers: int = 1, audio_target_hz: float = 24.0,
                 cache_meta: Optional[dict] = None):
        self.out_dir = Path(out_dir)
        self.dataset = str(dataset)
        self.dir = self.out_dir / self.dataset
        self.dir.mkdir(parents=True, exist_ok=True)
        self.clips_per_shard = max(1, int(clips_per_shard))
        self.cache_meta = dict(cache_meta) if cache_meta is not None else build_audio_cache_meta(
            audio_num_layers, audio_target_hz
        )
        self.version = int(self.cache_meta.get("version", CACHE_VERSION))
        self.shard_index = int(shard_index)
        self.num_shards = int(num_shards)
        if self.num_shards <= 1:
            self.index_path = self.dir / "index.json"
        else:
            self.index_path = self.dir / f"index_shard_{self.shard_index:02d}_of_{self.num_shards:02d}.json"
        self.prefix = _partition_prefix(self.shard_index, self.num_shards)
        self.pending: List[dict] = []
        self.shards: List[dict] = []
        self.done: set = set()
        self.created_shards = 0
        self._cleanup_tmp()
        self._load_state()

    def _cleanup_tmp(self):
        for tmp in self.dir.glob("shard_*.pt.tmp"):
            try:
                tmp.unlink()
            except Exception:
                pass
        for tmp in self.dir.glob("index*.json.tmp"):
            try:
                tmp.unlink()
            except Exception:
                pass

    def _index_keys(self, entry: dict) -> List[str]:
        keys = entry.get("media_keys")
        if keys is None:
            keys = entry.get("clip_ids", [])
        return [str(k) for k in keys]

    def _load_state(self):
        # Load all partition indexes so parallel workers see each other's work.
        for idx in sorted(self.dir.glob("index*.json")):
            try:
                obj = json.loads(idx.read_text(encoding="utf-8"))
            except Exception:
                continue
            for e in obj.get("shards", []):
                fname = str(e.get("file", ""))
                if not fname or not (self.dir / fname).exists():
                    continue
                if fname not in {str(x.get("file")) for x in self.shards}:
                    self.shards.append(e)
        for e in self.shards:
            if self.num_shards > 1 and not str(e.get("file", "")).startswith(self.prefix):
                # Only this worker owns its partition index; still union keys for resume.
                pass
            self.done.update(self._index_keys(e))
        # Recover any shard files not listed in an index (crash between rename and index).
        listed = {str(e.get("file", "")) for e in self.shards}
        for p in sorted(self.dir.glob("shard_*.pt")):
            if p.name in listed:
                continue
            if self.num_shards > 1 and not p.name.startswith(self.prefix):
                continue
            try:
                try:
                    obj = torch.load(str(p), map_location="cpu", weights_only=False, mmap=True)
                except Exception:
                    obj = torch.load(str(p), map_location="cpu", weights_only=False)
            except Exception:
                continue
            clips = obj.get("clips") or []
            mkeys = [str(c.get("media_key", "")) for c in clips if c.get("media_key") is not None]
            if not mkeys:
                continue
            shard_id = int(obj.get("shard_id", self._next_seq_from_name(p.name)))
            e = {
                "file": p.name,
                "shard": shard_id,
                "n_clips": len(clips),
                "media_keys": mkeys,
                "size_bytes": p.stat().st_size,
                "created_at": float(obj.get("created_at", 0.0)),
            }
            self.shards.append(e)
            self.done.update(mkeys)
        # Avoid filename collision with pre-existing shards from this partition.
        self._next_seq = self._next_seq_number()
        self.shards.sort(key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))))

    @staticmethod
    def _next_seq_from_name(name: str) -> int:
        stem = name.rsplit(".", 1)[0]
        tail = stem.rsplit("_", 1)[-1]
        try:
            return int(tail)
        except Exception:
            return 0

    def _next_seq_number(self) -> int:
        max_seq = -1
        for p in self.dir.glob(self.prefix + "*.pt"):
            max_seq = max(max_seq, self._next_seq_from_name(p.name))
        for e in self.shards:
            fname = str(e.get("file", ""))
            if fname.startswith(self.prefix):
                max_seq = max(max_seq, self._next_seq_from_name(fname))
        return max_seq + 1

    def is_done(self, media_key: str) -> bool:
        return str(media_key) in self.done

    def _persist_index(self):
        own_shards = [e for e in self.shards if str(e.get("file", "")).startswith(self.prefix)]
        obj = {
            **self.cache_meta,
            "version": self.version,
            "dataset": self.dataset,
            "shard_index": self.shard_index,
            "num_shards": self.num_shards,
            "shards": own_shards,
        }
        tmp = self.dir / (self.index_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except Exception:
                pass
        os.replace(tmp, self.index_path)

    def add_clip(self, clip: dict) -> Optional[dict]:
        self.pending.append(clip)
        if len(self.pending) >= self.clips_per_shard:
            return self.flush()
        return None

    def flush(self) -> Optional[dict]:
        if not self.pending:
            return None
        seq = self._next_seq
        while (self.dir / f"{self.prefix}{seq:04d}.pt").exists():
            seq += 1
        self._next_seq = seq + 1
        filename = f"{self.prefix}{seq:04d}.pt"
        final = self.dir / filename
        tmp = self.dir / (filename + ".tmp")
        clips = list(self.pending)
        now = time.time()
        payload = {
            **self.cache_meta,
            "version": self.version,
            "dataset": self.dataset,
            "shard_id": seq,
            "shard_index": self.shard_index,
            "num_shards": self.num_shards,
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
        media_keys = [str(c.get("media_key", "")) for c in clips]
        entry = {
            "file": filename,
            "shard": seq,
            "n_clips": len(clips),
            "n_qas": int(sum(len(c.get("qas") or []) for c in clips)),
            "media_keys": media_keys,
            "size_bytes": size_bytes,
            "created_at": now,
        }
        self.shards.append(entry)
        # Index first, shard rename second: on crash, load validates file existence
        # and drops missing entries so nothing is lost or duplicated.
        self._persist_index()
        os.replace(tmp, final)
        self.done.update(media_keys)
        self.pending.clear()
        self.created_shards += 1
        return entry

    def close(self):
        self.flush()
        if not self.index_path.exists():
            self._persist_index()


# ---------------------------------------------------------------------------
# Frozen feature encoder (matches MimirV12Live.extract_live_vision/audio math)
# ---------------------------------------------------------------------------
class FeatureEncoder:
    def __init__(self, device: torch.device, dino_name: str = DEFAULT_DINO,
                 wavlm_name: str = DEFAULT_WAVLM,
                 dino_model=None, wavlm_model=None,
                 audio_num_layers: int = 1, audio_target_hz: float = 24.0):
        from transformers import AutoModel, WavLMModel

        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.audio_num_layers = max(1, int(audio_num_layers or 1))
        self.audio_target_hz = float(audio_target_hz if audio_target_hz is not None else 24.0)
        if dino_model is None:
            dino_model = AutoModel.from_pretrained(dino_name, dtype=self.dtype)
        if wavlm_model is None:
            wavlm_model = WavLMModel.from_pretrained(wavlm_name, dtype=self.dtype)
        self.v_mod = dino_model.to(self.device).eval()
        for p in self.v_mod.parameters():
            p.requires_grad = False
        self.a_mod = wavlm_model.to(self.device).eval()
        for p in self.a_mod.parameters():
            p.requires_grad = False
        self.img_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.img_std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

    def _amp(self):
        if self.device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _to_cache_fp16(self, x: torch.Tensor) -> torch.Tensor:
        # Round through bf16 on CUDA exactly like MimirV12Live.extract_live_*
        # returns bf16, so fp16 storage is lossless for bf16-valued features.
        if self.device.type == "cuda":
            x = x.to(torch.bfloat16)
        return x.to(torch.float16)

    @torch.inference_mode()
    def encode_vision(self, frames_list: List[Optional[torch.Tensor]], frame_batch: int = 128) -> List[Optional[torch.Tensor]]:
        flat = [f for f in frames_list if f is not None and torch.is_tensor(f) and f.numel() > 0]
        if not flat:
            return [None] * len(frames_list)
        all_frames = torch.cat(flat, dim=0)
        chunks = []
        for i in range(0, all_frames.shape[0], max(1, int(frame_batch))):
            batch = all_frames[i : i + max(1, int(frame_batch))].to(self.device, non_blocking=True).float()
            x = (batch - self.img_mean) / self.img_std
            with self._amp():
                out = self.v_mod(pixel_values=x.to(self.dtype)).last_hidden_state
            chunks.append(self._to_cache_fp16(out[:, 5:, :]).cpu())
        all_patches = torch.cat(chunks, dim=0)
        results: List[Optional[torch.Tensor]] = []
        off = 0
        for f in frames_list:
            if f is None or (not torch.is_tensor(f)) or f.numel() == 0:
                results.append(None)
            else:
                n_f = int(f.shape[0])
                results.append(all_patches[off : off + n_f].contiguous())
                off += n_f
        return results

    @staticmethod
    def _pool_h48_time_like_model(h48: torch.Tensor, factor: float, target_len: int) -> torch.Tensor:
        """Match MimirV12Live._pool_h48_time exactly (avg_pool exact or area)."""
        x = h48.transpose(1, 2).float()
        r = float(factor)
        if r >= 1.0 and abs(r - round(r)) < 1e-6:
            k = int(round(r))
            if x.shape[-1] >= target_len * k:
                x = x[..., : target_len * k]
                x = F.avg_pool1d(x, kernel_size=k, stride=k)
                if x.shape[-1] == target_len:
                    return x.transpose(1, 2)
        x = F.interpolate(x, size=target_len, mode="area")
        return x.transpose(1, 2)

    @torch.inference_mode()
    def encode_audio(self, wavs: List[Optional[torch.Tensor]], ticks_list: List[int],
                     audio_batch: int = 16,
                     audio_num_layers: Optional[int] = None,
                     audio_target_hz: Optional[float] = None) -> List[Optional[torch.Tensor]]:
        """Encode wavs with frozen WavLM.

        Legacy path (audio_num_layers == 1): last_hidden_state -> h48 [T*24, 768]
        (CACHE_VERSION=1 contract, exact legacy behavior).

        Multi-layer path (audio_num_layers > 1): output_hidden_states=True -> stack
        all L hidden states L0..L_{L-1} -> linear time-interpolate to T*24 (48 Hz)
        -> pool to audio_target_hz frames/tick -> Float16[T*tokens_per_tick, L, 768].
        Matches MimirV12Live.extract_live_audio_ml13 and
        produce_v14_ml13_a4000.FeatureEncoder.encode_audio_ml13.
        """
        L = int(audio_num_layers if audio_num_layers is not None else self.audio_num_layers)
        hz = float(audio_target_hz if audio_target_hz is not None else self.audio_target_hz)
        L = max(1, L)
        results: List[Optional[torch.Tensor]] = [None] * len(wavs)
        groups: Dict[int, List[int]] = {}
        for i, (w, T) in enumerate(zip(wavs, ticks_list)):
            if w is None:
                continue
            groups.setdefault(int(T), []).append(i)
        for T, idxs in groups.items():
            n_samp = int(T) * 8000
            for j in range(0, len(idxs), max(1, int(audio_batch))):
                sub = idxs[j : j + max(1, int(audio_batch))]
                wav_t = torch.zeros(len(sub), n_samp, dtype=torch.float32)
                for k, ci in enumerate(sub):
                    arr = wavs[ci]
                    if torch.is_tensor(arr):
                        arr = arr.detach().reshape(-1).float().cpu().numpy()
                    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
                    m = min(int(arr.size), n_samp)
                    if m > 0:
                        wav_t[k, :m] = torch.from_numpy(arr[:m].copy())
                wav_t = wav_t.to(self.device, non_blocking=True)
                if L > 1:
                    with self._amp():
                        out = self.a_mod(wav_t.to(self.dtype), output_hidden_states=True)
                    hs = out.hidden_states
                    if hs is None or len(hs) != L:
                        raise RuntimeError(
                            f"Expected {L} WavLM hidden states, got {0 if hs is None else len(hs)}"
                        )
                    st = torch.stack([h.float() for h in hs], dim=-2)  # [B,T50,L,768]
                    B, T50, L2, D = st.shape
                    h48 = F.interpolate(
                        st.reshape(B, T50, L2 * D).transpose(1, 2),
                        size=int(T) * 24,
                        mode="linear",
                        align_corners=False,
                    ).transpose(1, 2)  # [B,T*24,L*768]
                    tpt = audio_tokens_per_tick_for(hz)
                    pooled = self._pool_h48_time_like_model(h48, 24.0 / float(tpt), int(T) * tpt)
                    pooled = pooled.reshape(B, int(T) * tpt, L2, D)
                    pooled = self._to_cache_fp16(pooled).cpu()
                    for k, ci in enumerate(sub):
                        results[ci] = pooled[k].contiguous()
                else:
                    with self._amp():
                        h50 = self.a_mod(wav_t.to(self.dtype)).last_hidden_state
                    h48 = F.interpolate(
                        h50.float().transpose(1, 2),
                        size=int(T) * 24,
                        mode="linear",
                        align_corners=False,
                    ).transpose(1, 2)
                    h48 = self._to_cache_fp16(h48).cpu()
                    for k, ci in enumerate(sub):
                        results[ci] = h48[k].contiguous()
        return results


# ---------------------------------------------------------------------------
# Dataset entry iterators (reuse exact trainer spec builders)
# ---------------------------------------------------------------------------
def _dataset_dir(args, key: str) -> Path:
    if key == "omnivideo":
        return Path(args.omnivideo_dir) if args.omnivideo_dir else Path(args.data_root) / "omnivideo"
    if key == "meld":
        return Path(args.meld_dir) if args.meld_dir else Path(args.data_root) / "meld"
    if key == "mosei":
        mosei_dir = getattr(args, "mosei_dir", None)
        return Path(mosei_dir) if mosei_dir else Path(args.data_root) / "mosei"
    return Path(args.data_root) / key


def iter_dataset_entries(dataset: str, args) -> Iterator[dict]:
    if dataset == "omnivideo":
        specs = sft.build_omnivideo_specs(_dataset_dir(args, "omnivideo"), auto_download=args.auto_download)
        if not specs:
            return
        yield from group_specs_by_media(specs).values()
    elif dataset == "meld":
        specs = sft.build_meld_specs(_dataset_dir(args, "meld"), auto_download=args.auto_download)
        if not specs:
            return
        yield from group_specs_by_media(specs).values()
    elif dataset == "mosei":
        specs = sft.build_mosei_specs(_dataset_dir(args, "mosei"), auto_download=args.auto_download)
        if not specs:
            return
        yield from group_specs_by_media(specs).values()
    elif dataset == "ssb_human":
        src = sft.build_ssb_source(val_frac=0.0)
        if src is None:
            return
        seen = set()
        idxs = list(src.train_ids) + list(src.val_ids)
        for idx in idxs:
            sp = src._row_to_spec(idx)
            if sp is None:
                continue
            key = media_key_for_spec(sp)
            if key is None or key in seen:
                continue
            seen.add(key)
            groups = group_specs_by_media([sp])
            if not groups:
                continue
            e = next(iter(groups.values()))
            e["dataset"] = "ssb_human"
            yield e
    else:
        raise ValueError(f"unsupported dataset {dataset!r} (expected omnivideo,meld,ssb_human,mosei)")


# ---------------------------------------------------------------------------
# Main encode loop
# ---------------------------------------------------------------------------
def _decode_one(entry: dict, num_ticks: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    media = sft.decode_spec_media(entry["media_spec"], num_ticks)
    return media.get("frames"), media.get("wav")


def precache_dataset(dataset: str, args, encoder: Optional[FeatureEncoder] = None) -> dict:
    device = torch.device(args.device)
    audio_num_layers = int(getattr(args, "audio_num_layers", 1) or 1)
    audio_target_hz = float(getattr(args, "audio_target_hz", 24.0) if getattr(args, "audio_target_hz", 24.0) is not None else 24.0)
    if encoder is None:
        encoder = FeatureEncoder(
            device, dino_name=args.dino_name, wavlm_name=args.wavlm_name,
            audio_num_layers=audio_num_layers, audio_target_hz=audio_target_hz,
        )
    writer = SftCacheShardWriter(
        Path(args.out_dir), dataset,
        clips_per_shard=args.clips_per_shard,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        audio_num_layers=audio_num_layers,
        audio_target_hz=audio_target_hz,
    )
    entries = select_partition(iter_dataset_entries(dataset, args), args.shard_index, args.num_shards)
    pending_entries: List[dict] = []
    n_encoded = n_skipped = n_bad = 0
    t0 = time.time()
    last_log = t0
    pool = ThreadPoolExecutor(max_workers=int(args.decode_workers)) if int(args.decode_workers) > 0 else None

    def process_batch(batch_entries: List[dict]):
        nonlocal n_encoded, n_bad, last_log
        if not batch_entries:
            return
        if pool is not None:
            decoded = list(pool.map(lambda e: _decode_one(e, args.num_ticks), batch_entries))
        else:
            decoded = [_decode_one(e, args.num_ticks) for e in batch_entries]
        frames_list = [d[0] for d in decoded]
        wavs_list = [d[1] for d in decoded]
        ticks_list = [int(args.num_ticks) if w is not None else int(args.num_ticks) for w in wavs_list]
        v_ps = encoder.encode_vision(frames_list, frame_batch=args.frame_batch)
        a_fs = encoder.encode_audio(
            wavs_list, ticks_list, audio_batch=args.audio_batch,
            audio_num_layers=audio_num_layers, audio_target_hz=audio_target_hz,
        )
        for entry, vp, af in zip(batch_entries, v_ps, a_fs):
            if vp is None and af is None:
                n_bad += 1
                continue
            if vp is not None:
                vp = vp.to(torch.float16).contiguous()
            if af is not None:
                af = af.to(torch.float16).contiguous()
            clip = {
                "media_key": str(entry["media_key"]),
                "dataset": dataset,
                "group": str(entry.get("group", "")),
                "clip_id": str(entry["media_key"]),
                "v_patches": vp,
                "a_feats": af,
                "has_v": vp is not None,
                "has_a": af is not None,
                "qas": list(entry.get("qas") or []),
            }
            writer.add_clip(clip)
            n_encoded += 1
        now = time.time()
        if now - last_log >= max(1.0, float(args.log_every_s)):
            last_log = now
            print(
                f"[precache:{dataset}] encoded={n_encoded} skipped(resume)={n_skipped} bad={n_bad} "
                f"shards={writer.created_shards} elapsed={now - t0:.1f}s",
                flush=True,
            )

    try:
        for entry in entries:
            if writer.is_done(str(entry["media_key"])):
                n_skipped += 1
                continue
            pending_entries.append(entry)
            if len(pending_entries) >= int(args.batch_size):
                process_batch(pending_entries)
                pending_entries = []
            if args.max_clips and n_encoded >= int(args.max_clips):
                break
        process_batch(pending_entries)
        writer.close()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    elapsed = time.time() - t0
    summary = {
        "dataset": dataset,
        "encoded": n_encoded,
        "skipped_resume": n_skipped,
        "bad": n_bad,
        "shards_created": writer.created_shards,
        "elapsed_s": round(elapsed, 2),
        "out_dir": str(writer.dir),
    }
    print(f"[precache:{dataset}] DONE {summary}", flush=True)
    return summary


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    datasets = [d.strip() for d in str(args.datasets).split(",") if d.strip()]
    valid = {"omnivideo", "meld", "ssb_human", "mosei"}
    bad = [d for d in datasets if d not in valid]
    if bad:
        raise SystemExit(f"Unsupported --datasets entries: {bad}; expected subset of {sorted(valid)}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"--device {args.device} requested but CUDA is unavailable")
    encoder = FeatureEncoder(
        device, dino_name=args.dino_name, wavlm_name=args.wavlm_name,
        audio_num_layers=args.audio_num_layers,
        audio_target_hz=args.audio_target_hz,
    )
    results = []
    for ds in datasets:
        results.append(precache_dataset(ds, args, encoder=encoder))
    print(f"[precache] ALL DONE {json.dumps(results)}", flush=True)


if __name__ == "__main__":
    main()
