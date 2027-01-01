"""Mimir Standardized WebDataset format (schema_version = 1).

A single, encoder-agnostic and tokenizer-agnostic archive format shared by all
Mimir pretraining and SFT datasets:

  mimir_wds/
    manifest.json
    pretrain/
      realtalk/train-000000.tar ...
      realtalk_val/val-000000.tar
      multidialog/train-000000.tar ...
      seamless_interaction/train-000000.tar ...
      finevideo/train-000000.tar ...
    sft/
      omnivideo/train-000000.tar ...
      meld/train-000000.tar ...
      smol_smoltalk/train-000000.tar ...

Each tar shard stores complete, self-contained samples keyed by `<key>`:

  <key>.mp4   (iff has_vision) 256x256 RGB @ 2 fps, exact num_ticks frames,
              H.264 libx264 yuv420p CRF=20 fast preset GOP=20, no audio track
  <key>.flac  (iff has_audio) 16 kHz mono 16-bit lossless FLAC,
              exact num_ticks * 8000 samples
  <key>.json  (always) schema_version=1 metadata with raw UTF-8 tick_text
              strings (never token IDs) and optional SFT qas list

The writer is crash-safe: shard tars are written to `.tar.tmp`, fsynced,
os.replace()d into place, then the per-dataset index.json is replaced
atomically. Unindexed completed tars are recovered by scanning tar metadata on
load, so no clip is ever duplicated or lost on a crash.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCHEMA_VERSION = 1
WDS_FPS = 2.0
WDS_VIDEO_SIZE = 256
WDS_AUDIO_SR = 16000
WDS_SAMPLES_PER_TICK = 8000  # 0.5s @ 16 kHz


# ---------------------------------------------------------------------------
# Metadata schema builders / validation
# ---------------------------------------------------------------------------
def build_sample_meta(
    *,
    clip_id: str,
    dataset: str,
    split: str = "train",
    task: str = "pretrain",
    group_id: Optional[str] = None,
    source_video_id: Optional[str] = None,
    duration_s: Optional[float] = None,
    num_ticks: int = 20,
    fps: float = WDS_FPS,
    audio_sr: int = WDS_AUDIO_SR,
    has_vision: bool = False,
    has_audio: bool = False,
    has_text: Optional[bool] = None,
    sampling_mode: Optional[str] = None,
    transcript: str = "",
    tick_text: Optional[Sequence[str]] = None,
    qas: Optional[Sequence[dict]] = None,
    meta: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Build and validate one schema_version=1 sample metadata dict."""
    n_ticks = int(num_ticks)
    if tick_text is None:
        tt: List[str] = [""] * max(0, n_ticks)
    else:
        tt = ["" if x is None else str(x) for x in tick_text]
    if has_text is None:
        any_tick_text = any(s.strip() for s in tt)
        any_qa = bool(qas and any(str(q.get("answer", "")).strip() for q in qas if isinstance(q, dict)))
        has_text = bool(str(transcript or "").strip() or any_tick_text or any_qa)
    if sampling_mode is None:
        if task == "text_sft":
            sampling_mode = "text_only"
        elif task == "sft":
            sampling_mode = "adaptive_full_clip"
        else:
            sampling_mode = "contiguous_2hz"
    if duration_s is None:
        duration_s = float(max(0, n_ticks)) * 0.5
    gid = str(group_id if group_id is not None else clip_id)
    out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "clip_id": str(clip_id),
        "dataset": str(dataset),
        "split": str(split),
        "task": str(task),
        "group_id": gid,
        "source_video_id": str(source_video_id) if source_video_id is not None else None,
        "duration_s": float(duration_s),
        "num_ticks": n_ticks,
        "fps": float(fps),
        "audio_sr": int(audio_sr),
        "has_vision": bool(has_vision),
        "has_audio": bool(has_audio),
        "has_text": bool(has_text),
        "sampling_mode": str(sampling_mode),
        "transcript": str(transcript or ""),
        "tick_text": tt,
        "qas": [dict(q) for q in (qas or [])],
        "meta": dict(meta or {}),
    }
    if extra:
        for k, v in extra.items():
            if k not in out:
                out[k] = v
    validate_sample_meta(out)
    return out


def validate_sample_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one sample metadata dict; raises ValueError on schema errors."""
    if not isinstance(meta, dict):
        raise ValueError(f"sample meta must be a dict, got {type(meta).__name__}")
    if int(meta.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version={meta.get('schema_version')!r} (expected {SCHEMA_VERSION})"
        )
    for key in ("clip_id", "dataset", "split", "task"):
        val = meta.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"sample meta missing non-empty {key!r}")
    n_ticks = meta.get("num_ticks")
    if not isinstance(n_ticks, int) or isinstance(n_ticks, bool) or n_ticks < 0:
        raise ValueError(f"num_ticks must be a non-negative int, got {n_ticks!r}")
    tt = meta.get("tick_text")
    if not isinstance(tt, list) or len(tt) != n_ticks:
        raise ValueError(
            f"tick_text must be List[str] of length num_ticks={n_ticks}, "
            f"got {type(tt).__name__} len={len(tt) if isinstance(tt, list) else 'n/a'}"
        )
    if not all(isinstance(x, str) for x in tt):
        raise ValueError("tick_text entries must be raw UTF-8 strings (never token IDs)")
    for key in ("has_vision", "has_audio", "has_text"):
        if key in meta and not isinstance(meta.get(key), bool):
            raise ValueError(f"{key} must be bool, got {type(meta.get(key)).__name__}")
    qas = meta.get("qas", [])
    if not isinstance(qas, list):
        raise ValueError(f"qas must be a list, got {type(qas).__name__}")
    for i, qa in enumerate(qas):
        if not isinstance(qa, dict):
            raise ValueError(f"qas[{i}] must be a dict")
        if not str(qa.get("prompt", "")).strip() or not str(qa.get("answer", "")).strip():
            raise ValueError(f"qas[{i}] must have non-empty prompt and answer")
    return meta


# ---------------------------------------------------------------------------
# Codec helpers: 256x256 @ 2fps H.264 MP4 and 16 kHz lossless FLAC
# ---------------------------------------------------------------------------
def _frames_to_uint8_nhwc(frames: Any) -> np.ndarray:
    """Convert [T,3,H,W] / [T,H,W,3] tensor/ndarray/list to uint8 [T,H,W,3]."""
    if isinstance(frames, torch.Tensor):
        arr = frames.detach().cpu()
        if arr.ndim != 4:
            raise ValueError(f"frames must be 4D [T,3,H,W] or [T,H,W,3], got {tuple(arr.shape)}")
        if arr.shape[1] == 3 and arr.shape[-1] != 3:
            arr = arr.permute(0, 2, 3, 1)
        if arr.dtype != torch.uint8:
            if arr.is_floating_point():
                arr = (arr.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            else:
                arr = arr.clamp(0, 255).to(torch.uint8)
        return np.ascontiguousarray(arr.numpy())
    if isinstance(frames, np.ndarray):
        arr = frames
        if arr.ndim != 4:
            raise ValueError(f"frames must be 4D, got {arr.shape}")
        if arr.shape[1] == 3 and arr.shape[-1] != 3 and arr.shape[1] == 3:
            arr = np.transpose(arr, (0, 2, 3, 1))
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)
    if isinstance(frames, (list, tuple)):
        if not frames:
            raise ValueError("frames list is empty")
        return _frames_to_uint8_nhwc(np.stack([np.asarray(f) for f in frames], axis=0))
    raise TypeError(f"unsupported frames type {type(frames).__name__}")


def encode_mp4_256_2fps(
    frames: Any,
    *,
    size: int = WDS_VIDEO_SIZE,
    fps: float = WDS_FPS,
    crf: int = 20,
    preset: str = "fast",
    gop: int = 20,
) -> bytes:
    """Encode exact frames into an H.264 MP4: size x size RGB @ fps, no audio.

    Accepts torch.Tensor/ndarray [T,3,H,W] in [0,1] (or uint8) or [T,H,W,3].
    The output is a self-contained MP4 byte string decodable sequentially with
    zero seeking (PyAV/libx264, yuv420p, CRF 20, fast preset, GOP 20).
    """
    import av
    from fractions import Fraction
    from PIL import Image

    arr = _frames_to_uint8_nhwc(frames)
    if arr.shape[0] <= 0:
        raise ValueError("cannot encode an empty frame sequence")
    if arr.shape[1] != size or arr.shape[2] != size:
        resized = []
        for i in range(arr.shape[0]):
            img = Image.fromarray(arr[i]).resize((size, size), resample=Image.BILINEAR)
            resized.append(np.asarray(img, dtype=np.uint8))
        arr = np.stack(resized, axis=0)

    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="mp4")
    try:
        rate = Fraction(int(round(float(fps) * 1000)), 1000)
        stream = container.add_stream("libx264", rate=rate)
        stream.width = int(size)
        stream.height = int(size)
        stream.pix_fmt = "yuv420p"
        # Deterministic, fast, small GOP=20 (one keyframe per 10s clip at 2 fps).
        opts = {
            "crf": str(int(crf)),
            "preset": str(preset),
            "g": str(int(gop)),
            "keyint_min": str(int(gop)),
            "sc_threshold": "0",
            "bf": "0",
        }
        try:
            stream.options = dict(opts)
        except Exception:
            pass
        try:
            stream.codec_context.options = dict(opts)
        except Exception:
            pass
        for i in range(arr.shape[0]):
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr[i]), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    except Exception:
        try:
            container.close()
        except Exception:
            pass
        raise
    data = buf.getvalue()
    if not data:
        raise RuntimeError("MP4 encoder produced empty output")
    return data


def decode_mp4_frames(
    mp4_bytes: bytes,
    target_size: Optional[int] = 224,
    *,
    return_torch: bool = True,
) -> Any:
    """Decode all frames sequentially from MP4 bytes.

    Returns float32 [T, 3, target_size, target_size] in [0, 1] (torch by
    default, or numpy if return_torch=False). No frame seeking is performed.
    """
    import av

    frames: List[torch.Tensor] = []
    with av.open(io.BytesIO(bytes(mp4_bytes))) as container:
        if not container.streams.video:
            raise ValueError("mp4 has no video stream")
        for frame in container.decode(container.streams.video[0]):
            arr = frame.to_ndarray(format="rgb24")
            t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            if target_size is not None and int(target_size) > 0:
                sz = int(target_size)
                if t.shape[-2] != sz or t.shape[-1] != sz:
                    t = F.interpolate(t, size=(sz, sz), mode="bilinear", align_corners=False)
            frames.append(t.squeeze(0))
    if not frames:
        raise ValueError("mp4 decoded zero frames")
    out = torch.stack(frames, dim=0).contiguous()
    if return_torch:
        return out
    return out.permute(0, 2, 3, 1).numpy()


def _wav_to_float32_1d(wav: Any) -> np.ndarray:
    if torch.is_tensor(wav):
        arr = wav.detach().cpu().float().reshape(-1).numpy()
    else:
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def encode_flac_16k(wav: Any) -> bytes:
    """Encode mono 16 kHz audio as 16-bit lossless FLAC bytes.

    Accepts 1-D float32/float64 numpy array or torch tensor in [-1, 1].
    `num_ticks` clips are stored as exact `num_ticks * 8000` samples; callers
    are responsible for padding/trimming to the exact expected sample count.
    """
    import soundfile as sf

    arr = _wav_to_float32_1d(wav)
    arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    buf = io.BytesIO()
    try:
        sf.write(buf, arr, WDS_AUDIO_SR, format="FLAC", subtype="PCM_16")
    except Exception:
        # Fallback: PyAV flac encoder if libsndfile lacks FLAC support.
        import av

        buf = io.BytesIO()
        container = av.open(buf, mode="w", format="flac")
        stream = container.add_stream("flac", rate=WDS_AUDIO_SR)
        stream.layout = "mono"
        try:
            stream.format = "s16"
        except Exception:
            pass
        # PyAV flac expects packed int16 samples in a 1-channel AudioFrame.
        pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = WDS_AUDIO_SR
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    data = buf.getvalue()
    if not data:
        raise RuntimeError("FLAC encoder produced empty output")
    return data


def decode_flac_16k(
    flac_bytes: bytes,
    target_samples: Optional[int] = None,
    *,
    return_torch: bool = False,
) -> Any:
    """Decode 16 kHz mono lossless FLAC to float32 samples.

    If target_samples is given, the waveform is zero-padded or truncated to
    exactly that many samples. Returns a float32 numpy array by default (or
    torch tensor if return_torch=True).
    """
    import soundfile as sf

    try:
        arr, sr = sf.read(io.BytesIO(bytes(flac_bytes)), dtype="float32", always_2d=False)
    except Exception:
        import av

        chunks: List[np.ndarray] = []
        with av.open(io.BytesIO(bytes(flac_bytes))) as container:
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=WDS_AUDIO_SR)
            stream = container.streams.audio[0]
            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().reshape(-1).astype(np.float32))
            try:
                for rf in resampler.resample(None):
                    chunks.append(rf.to_ndarray().reshape(-1).astype(np.float32))
            except Exception:
                pass
        if not chunks:
            raise ValueError("FLAC decoded zero samples")
        arr = np.concatenate(chunks).astype(np.float32, copy=False)
        sr = WDS_AUDIO_SR
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if int(sr) != WDS_AUDIO_SR:
        raise ValueError(f"FLAC sample rate {sr} != expected {WDS_AUDIO_SR}")
    if target_samples is not None:
        n = int(target_samples)
        if arr.size < n:
            arr = np.pad(arr, (0, n - arr.size))
        elif arr.size > n:
            arr = arr[:n]
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if return_torch:
        return torch.from_numpy(arr.copy())
    return arr


# ---------------------------------------------------------------------------
# Tar streaming helpers (shared by writer recovery, datasets, tests)
# ---------------------------------------------------------------------------
def _split_member_name(name: str) -> Tuple[str, str]:
    base = os.path.basename(str(name).replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    return stem, ext.lower()


def iter_tar_samples_fileobj(fileobj, mode: str = "r|") -> Iterator[dict]:
    """Yield self-contained samples from an open tar stream.

    Supports both seekable local file objects (mode="r:") and non-seekable
    HTTP streams (mode="r|"). Each sample dict has keys: key, meta,
    mp4 (bytes|None), flac (bytes|None).
    """
    pending: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def _emit_if_ready(key: str, force: bool = False):
        ent = pending.get(key)
        if ent is None:
            return None
        meta = ent.get("meta")
        if meta is None:
            if not force:
                return None
        else:
            need_v = bool(meta.get("has_vision", False))
            need_a = bool(meta.get("has_audio", False))
            if (not need_v or ent.get("mp4") is not None) and (not need_a or ent.get("flac") is not None):
                pending.pop(key, None)
                return {
                    "key": key,
                    "meta": meta,
                    "mp4": ent.get("mp4"),
                    "flac": ent.get("flac"),
                }
            if not force:
                return None
        if force and meta is not None:
            pending.pop(key, None)
            return {"key": key, "meta": meta, "mp4": ent.get("mp4"), "flac": ent.get("flac")}
        return None

    with tarfile.open(fileobj=fileobj, mode=mode) as tf:
        for member in tf:
            if not member.isfile():
                continue
            key, ext = _split_member_name(member.name)
            if not key or ext not in (".mp4", ".flac", ".json"):
                continue
            ent = pending.get(key)
            if ent is None:
                ent = {"mp4": None, "flac": None, "meta": None}
                pending[key] = ent
                order.append(key)
            f = tf.extractfile(member)
            data = f.read() if f is not None else b""
            if ext == ".mp4":
                ent["mp4"] = data
            elif ext == ".flac":
                ent["flac"] = data
            else:
                try:
                    ent["meta"] = json.loads(data.decode("utf-8"))
                except Exception:
                    ent["meta"] = None
            out = _emit_if_ready(key)
            if out is not None:
                yield out
                if key in order:
                    order.remove(key)
        for key in list(order):
            ent = pending.get(key)
            if ent is None:
                continue
            meta = ent.get("meta")
            if meta is not None:
                pending.pop(key, None)
                yield {
                    "key": key,
                    "meta": meta,
                    "mp4": ent.get("mp4"),
                    "flac": ent.get("flac"),
                }
            else:
                pending.pop(key, None)


def iter_tar_samples(path_or_fileobj) -> Iterator[dict]:
    """Yield samples from a local tar path (or open binary file object)."""
    if isinstance(path_or_fileobj, (str, os.PathLike)):
        with open(path_or_fileobj, "rb") as f:
            yield from iter_tar_samples_fileobj(f, mode="r|")
    else:
        yield from iter_tar_samples_fileobj(path_or_fileobj, mode="r|")


# ---------------------------------------------------------------------------
# Atomic, resumable WebDataset shard writer
# ---------------------------------------------------------------------------
def _atomic_write_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _combined_sha256(shards: Sequence[dict]) -> str:
    h = hashlib.sha256()
    for e in sorted(shards, key=lambda x: (int(x.get("shard", 0)), str(x.get("file", "")))):
        h.update(str(e.get("sha256", "")).encode("ascii"))
    return h.hexdigest()


class WdsShardWriter:
    """Crash-safe atomic writer for standardized Mimir WebDataset tar shards.

    Layout: <wds_root>/<task>/<dataset>/<split>-<seq:06d>.tar.
    Resume state lives in index.json (single writer) or per-partition
    index_pXX_ofYY.json files when --num-shards > 1. On construction any
    `.tar.tmp` leftovers are removed, the index is loaded, and any complete
    unindexed tar files are recovered from their JSON metadata.
    """

    def __init__(
        self,
        wds_root: os.PathLike | str,
        dataset: str,
        task: str = "pretrain",
        split: str = "train",
        clips_per_shard: int = 1000,
        shard_index: int = 0,
        num_shards: int = 1,
        *,
        schema_version: int = SCHEMA_VERSION,
    ):
        self.wds_root = Path(wds_root)
        self.dataset = str(dataset)
        self.task = str(task)
        self.split = str(split)
        self.dir = self.wds_root / self.task / self.dataset
        self.dir.mkdir(parents=True, exist_ok=True)
        self.clips_per_shard = max(1, int(clips_per_shard))
        self.shard_index = int(shard_index)
        self.num_shards = max(1, int(num_shards))
        if not (0 <= self.shard_index < self.num_shards):
            raise ValueError("require 0 <= shard_index < num_shards")
        if self.num_shards <= 1:
            self.index_path = self.dir / "index.json"
        else:
            self.index_path = self.dir / f"index_p{self.shard_index:02d}_of{self.num_shards:02d}.json"
        self.schema_version = int(schema_version)
        self.pending: List[Tuple[dict, Optional[bytes], Optional[bytes]]] = []
        self.shards: List[dict] = []
        self._completed: set = set()
        self.skipped: set = set()
        self.completed_sources: set = set()
        self.created_shards = 0
        self._start_seq = self.shard_index * 100000 if self.num_shards > 1 else 0
        self._next_seq = self._start_seq
        self._cleanup_tmp()
        self._load_state()

    # -- producer compat aliases -------------------------------------------
    @property
    def completed_clip_ids(self) -> List[str]:
        return sorted(self._completed)

    @property
    def completed_parquets(self) -> set:
        return set(self.completed_sources)

    @property
    def index_keys(self) -> set:
        return set(self._completed)

    # -- loading / recovery ------------------------------------------------
    def _cleanup_tmp(self):
        for tmp in self.dir.glob("*.tar.tmp"):
            try:
                tmp.unlink()
            except OSError:
                pass
        for tmp in self.dir.glob("index*.json.tmp"):
            try:
                tmp.unlink()
            except OSError:
                pass

    def _collect_existing_indexes(self) -> Tuple[List[dict], List[str], List[str], List[str]]:
        entries: List[dict] = []
        seen_files = set()
        skipped: List[str] = []
        sources: List[str] = []
        for idx in sorted(self.dir.glob("index*.json")):
            try:
                obj = json.loads(idx.read_text(encoding="utf-8"))
            except Exception:
                continue
            for e in obj.get("shards", []):
                fname = str(e.get("file", ""))
                if not fname or fname in seen_files:
                    continue
                if not (self.dir / fname).exists():
                    continue
                if self.num_shards > 1 and not self._owns_shard(fname):
                    # Other partition's shards are read for resume union only.
                    seen_files.add(fname)
                    entries.append(e)
                    continue
                seen_files.add(fname)
                entries.append(e)
            skipped.extend(str(x) for x in obj.get("skipped_clip_ids", []))
            skipped.extend(str(x) for x in obj.get("completed_clip_ids", []))
            sources.extend(str(x) for x in obj.get("completed_sources", []))
            sources.extend(str(x) for x in obj.get("completed_parquets", []))
        return entries, skipped, sources, sorted(seen_files)

    def _owns_shard(self, fname: str) -> bool:
        if self.num_shards <= 1:
            return True
        # Partition sequence ranges: part i owns [i*100000, (i+1)*100000).
        m = re.search(r"-(\d+)\.tar$", fname)
        if not m:
            return False
        seq = int(m.group(1))
        return (seq // 100000) == self.shard_index

    def _recover_unindexed_tars(self, listed: set) -> List[dict]:
        recovered: List[dict] = []
        for p in sorted(self.dir.glob(f"{self.split}-*.tar")):
            if p.name in listed:
                continue
            if self.num_shards > 1 and not self._owns_shard(p.name):
                continue
            try:
                tl = self._read_tar_metadata(p)
            except Exception:
                continue
            recovered.append(tl)
        return recovered

    def _read_tar_metadata(self, p: Path) -> dict:
        clip_ids: List[str] = []
        groups: List[str] = []
        sources: List[str] = []
        n_qas = 0
        try:
            with tarfile.open(str(p), mode="r:") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    key, ext = _split_member_name(m.name)
                    if ext != ".json":
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    try:
                        meta = json.loads(f.read().decode("utf-8"))
                    except Exception:
                        continue
                    cid = str(meta.get("clip_id", key))
                    clip_ids.append(cid)
                    groups.append(str(meta.get("group_id", cid)))
                    src = meta.get("meta", {}).get("source") if isinstance(meta.get("meta"), dict) else None
                    if src:
                        sources.append(str(src))
                    n_qas += len(meta.get("qas") or [])
        except Exception:
            pass
        m = re.search(r"-(\d+)\.tar$", p.name)
        seq = int(m.group(1)) if m else 0
        return {
            "file": p.name,
            "shard": seq,
            "split": self.split,
            "n_clips": len(clip_ids),
            "n_qas": int(n_qas),
            "clip_ids": clip_ids,
            "groups": groups,
            "sources": sorted(set(sources)),
            "size_bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
            "created_at": p.stat().st_mtime,
        }

    def _load_state(self):
        entries, skipped, sources, listed_set = self._collect_existing_indexes()
        valid_by_file: Dict[str, dict] = {}
        for e in entries:
            fname = str(e.get("file", ""))
            if fname and (self.dir / fname).exists():
                valid_by_file[fname] = e
        for rec in self._recover_unindexed_tars(set(valid_by_file)):
            valid_by_file.setdefault(rec["file"], rec)
        self.shards = sorted(
            valid_by_file.values(),
            key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))),
        )
        self.skipped = set(str(x) for x in skipped)
        self.completed_sources = set(str(x) for x in sources)
        self._completed = set()
        for e in self.shards:
            self._completed.update(str(x) for x in e.get("clip_ids", []))
        self._completed.update(self.skipped)
        max_seq = self._start_seq - 1
        for p in self.dir.glob(f"{self.split}-*.tar"):
            if self.num_shards > 1 and not self._owns_shard(p.name):
                continue
            m = re.search(r"-(\d+)\.tar$", p.name)
            if m:
                max_seq = max(max_seq, int(m.group(1)))
        for e in self.shards:
            fname = str(e.get("file", ""))
            if self.num_shards > 1 and not self._owns_shard(fname):
                continue
            m = re.search(r"-(\d+)\.tar$", fname)
            if m:
                max_seq = max(max_seq, int(m.group(1)))
        self._next_seq = max_seq + 1
        # Re-materialize index.json if it was missing or recovered from unindexed tars.
        if not self.index_path.exists() and self.shards:
            self._write_index()

    # -- public API --------------------------------------------------------
    def is_done(self, clip_id: str) -> bool:
        return str(clip_id) in self._completed

    def mark_skipped(self, clip_id: str, reason: str = ""):
        cid = str(clip_id)
        if cid and cid not in self._completed:
            self.skipped.add(cid)
            self._completed.add(cid)

    def is_parquet_completed(self, parquet_name: str) -> bool:
        name = str(parquet_name)
        return name in self.completed_sources or Path(name).name in self.completed_sources

    def mark_parquet_completed(self, parquet_name: str):
        name = Path(str(parquet_name)).name
        if name not in self.completed_sources:
            self.completed_sources.add(name)
            self._persist_index()

    def verify_clips_committed(self, clip_ids: Iterable[str]) -> bool:
        idset = {str(c) for c in clip_ids}
        if not idset:
            return True
        pending_ids = {str(m.get("clip_id", "")) for m, _, _ in self.pending}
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
        return not (idset - covered - self.skipped)

    def add_clip(
        self,
        clip: Dict[str, Any],
        mp4_bytes: Optional[bytes] = None,
        flac_bytes: Optional[bytes] = None,
    ) -> Optional[dict]:
        """Append one sample; flushes when clips_per_shard is reached.

        `clip` may be the metadata dict itself, or a container dict with
        `json`/`meta` plus `mp4`/`flac` byte entries.
        """
        if not isinstance(clip, dict):
            raise TypeError("clip must be a dict")
        if isinstance(clip.get("json"), dict):
            meta = clip["json"]
        elif "schema_version" in clip:
            meta = clip
        elif isinstance(clip.get("meta"), dict) and "schema_version" in clip["meta"]:
            meta = clip["meta"]
        else:
            meta = clip
        if mp4_bytes is None:
            mp4_bytes = clip.get("mp4_bytes", clip.get("mp4"))
        if flac_bytes is None:
            flac_bytes = clip.get("flac_bytes", clip.get("flac"))
        validate_sample_meta(meta)
        cid = str(meta["clip_id"])
        if cid in self._completed:
            return None
        if bool(meta.get("has_vision", False)):
            if mp4_bytes is None or len(mp4_bytes) <= 0:
                raise ValueError(f"clip {cid!r} has_vision=True but no mp4 bytes")
            mp4_bytes = bytes(mp4_bytes)
        else:
            mp4_bytes = None
        if bool(meta.get("has_audio", False)):
            if flac_bytes is None or len(flac_bytes) <= 0:
                raise ValueError(f"clip {cid!r} has_audio=True but no flac bytes")
            flac_bytes = bytes(flac_bytes)
        else:
            flac_bytes = None
        meta = dict(meta)
        meta.setdefault("schema_version", self.schema_version)
        self.pending.append((meta, mp4_bytes, flac_bytes))
        if len(self.pending) >= self.clips_per_shard:
            return self.flush()
        return None

    def add_sample(self, meta: dict, mp4_bytes: Optional[bytes] = None, flac_bytes: Optional[bytes] = None) -> Optional[dict]:
        return self.add_clip(meta, mp4_bytes=mp4_bytes, flac_bytes=flac_bytes)

    def _write_index(self):
        own_shards = [e for e in self.shards if self._owns_shard(str(e.get("file", "")))]
        obj = {
            "schema_version": self.schema_version,
            "dataset": self.dataset,
            "task": self.task,
            "split": self.split,
            "shard_index": self.shard_index,
            "num_shards": self.num_shards,
            "shards": own_shards,
            "completed_clip_ids": sorted(
                {str(c) for e in own_shards for c in e.get("clip_ids", [])} | set(self.skipped)
            ),
            "skipped_clip_ids": sorted(self.skipped),
            "completed_sources": sorted(self.completed_sources),
            "n_clips": int(sum(int(e.get("n_clips", 0)) for e in own_shards)),
            "n_qas": int(sum(int(e.get("n_qas", 0)) for e in own_shards)),
            "size_bytes": int(sum(int(e.get("size_bytes", 0)) for e in own_shards)),
            "sha256": _combined_sha256(own_shards),
            "updated_at": time.time(),
        }
        _atomic_write_json(self.index_path, obj)

    def _persist_index(self):
        # Update only this writer's partition (union state stays in memory).
        self._write_index()

    def flush(self) -> Optional[dict]:
        if not self.pending:
            return None
        seq = self._next_seq
        while (self.dir / f"{self.split}-{seq:06d}.tar").exists():
            seq += 1
        self._next_seq = seq + 1
        filename = f"{self.split}-{seq:06d}.tar"
        final = self.dir / filename
        tmp = self.dir / (filename + ".tmp")
        clip_ids: List[str] = []
        groups: List[str] = []
        sources: List[str] = []
        n_qas = 0
        try:
            with tarfile.open(str(tmp), mode="w", format=tarfile.PAX_FORMAT) as tf:
                for local_i, (meta, mp4_bytes, flac_bytes) in enumerate(self.pending):
                    key = str(meta.get("key") or f"{local_i:06d}")
                    if not key or "/" in key:
                        raise ValueError(f"invalid sample key {key!r}")
                    parts: List[Tuple[str, bytes]] = []
                    if mp4_bytes is not None:
                        parts.append((f"{key}.mp4", mp4_bytes))
                    if flac_bytes is not None:
                        parts.append((f"{key}.flac", flac_bytes))
                    meta_bytes = json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
                    parts.append((f"{key}.json", meta_bytes))
                    for name, data in parts:
                        ti = tarfile.TarInfo(name=name)
                        ti.size = len(data)
                        ti.mtime = 0
                        ti.mode = 0o644
                        ti.uid = 0
                        ti.gid = 0
                        ti.uname = ""
                        ti.gname = ""
                        tf.addfile(ti, io.BytesIO(data))
                    clip_ids.append(str(meta["clip_id"]))
                    groups.append(str(meta.get("group_id", meta["clip_id"])))
                    src = meta.get("meta", {}).get("source") if isinstance(meta.get("meta"), dict) else None
                    if src:
                        sources.append(str(src))
                    n_qas += len(meta.get("qas") or [])
                tf.fileobj.flush()
                try:
                    os.fsync(tf.fileobj.fileno())
                except Exception:
                    pass
            size_bytes = tmp.stat().st_size
            sha256 = _sha256_file(tmp)
            os.replace(tmp, final)
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        entry = {
            "file": filename,
            "shard": int(seq),
            "split": self.split,
            "n_clips": len(clip_ids),
            "n_qas": int(n_qas),
            "clip_ids": clip_ids,
            "groups": groups,
            "sources": sorted(set(sources)),
            "size_bytes": int(size_bytes),
            "sha256": sha256,
            "created_at": time.time(),
        }
        self.shards.append(entry)
        self.shards.sort(key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))))
        self._completed.update(clip_ids)
        self.pending.clear()
        self.created_shards += 1
        # Shard tar is already atomically published; update index atomically now.
        self._persist_index()
        return entry

    def close(self) -> Optional[dict]:
        entry = self.flush()
        if not self.index_path.exists() or self.pending:
            self._persist_index()
        return entry


# ---------------------------------------------------------------------------
# Merge helper + manifest writer
# ---------------------------------------------------------------------------
def _load_indexes_for_dir(d: Path) -> Tuple[List[dict], List[str], List[str], List[str]]:
    entries: List[dict] = []
    seen = set()
    skipped: List[str] = []
    sources: List[str] = []
    for idx in sorted(d.glob("index*.json")):
        try:
            obj = json.loads(idx.read_text(encoding="utf-8"))
        except Exception:
            continue
        for e in obj.get("shards", []):
            fname = str(e.get("file", ""))
            if not fname or fname in seen or not (d / fname).exists():
                continue
            seen.add(fname)
            entries.append(e)
        skipped.extend(str(x) for x in obj.get("skipped_clip_ids", []))
        skipped.extend(str(x) for x in obj.get("completed_clip_ids", []))
        sources.extend(str(x) for x in obj.get("completed_sources", []))
        sources.extend(str(x) for x in obj.get("completed_parquets", []))
    return entries, skipped, sources, sorted(seen)


def merge_wds_part2(
    primary_dir: os.PathLike | str,
    part2_dir: Optional[os.PathLike | str] = None,
    *,
    delete_part2: bool = False,
) -> dict:
    """Merge WebDataset shard partitions into one canonical index.json.

    - If part2_dir is None: merge all index*.json partitions already present in
      primary_dir into a single index.json (no shard files are moved).
    - If part2_dir is given: merge every shard from part2_dir into primary_dir,
      collision-safe renaming conflicting files, then atomically write
      primary_dir/index.json. Optionally delete part2_dir's copied shard files.

    Returns the merged index dict.
    """
    import shutil

    pdir = Path(primary_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    p_entries, p_skipped, p_sources, p_files = _load_indexes_for_dir(pdir)
    by_file: Dict[str, dict] = {str(e["file"]): e for e in p_entries}
    skipped_all = set(p_skipped)
    sources_all = set(p_sources)
    if part2_dir is not None:
        qdir = Path(part2_dir)
        q_entries, q_skipped, q_sources, _ = _load_indexes_for_dir(qdir)
        skipped_all.update(q_skipped)
        sources_all.update(q_sources)
        for e in q_entries:
            e2 = dict(e)
            fname = str(e2["file"])
            src = qdir / fname
            if not src.exists():
                continue
            if fname in by_file or (pdir / fname).exists():
                stem, ext = os.path.splitext(fname)
                k = 2
                while (pdir / f"{stem}-p{k}{ext}").exists() or f"{stem}-p{k}{ext}" in by_file:
                    k += 1
                new_name = f"{stem}-p{k}{ext}"
                e2["file"] = new_name
                e2["merged_from"] = str(qdir)
            else:
                new_name = fname
            dst = pdir / new_name
            if str(src.resolve()) != str(dst.resolve()):
                tmp_dst = pdir / (new_name + ".merge.tmp")
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, dst)
            if "sha256" not in e2 or not e2["sha256"]:
                e2["sha256"] = _sha256_file(dst)
            if "size_bytes" not in e2:
                e2["size_bytes"] = dst.stat().st_size
            by_file[new_name] = e2
            if delete_part2:
                try:
                    src.unlink()
                except OSError:
                    pass
    entries = sorted(by_file.values(), key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))))
    # Rebuild completed clip ids from shards + skipped only.
    clip_ids = sorted({str(c) for e in entries for c in e.get("clip_ids", [])} | skipped_all)
    obj = {
        "schema_version": SCHEMA_VERSION,
        "dataset": entries[0].get("dataset", "") if entries else "",
        "task": entries[0].get("task", "") if entries else "",
        "split": entries[0].get("split", "") if entries else "",
        "shards": entries,
        "completed_clip_ids": clip_ids,
        "skipped_clip_ids": sorted(skipped_all),
        "completed_sources": sorted(sources_all),
        "n_clips": int(sum(int(e.get("n_clips", 0)) for e in entries)),
        "n_qas": int(sum(int(e.get("n_qas", 0)) for e in entries)),
        "size_bytes": int(sum(int(e.get("size_bytes", 0)) for e in entries)),
        "sha256": _combined_sha256(entries),
        "updated_at": time.time(),
    }
    _atomic_write_json(pdir / "index.json", obj)
    return obj


def _dataset_dirs_from_root(wds_root: Path) -> List[Path]:
    dirs: List[Path] = []
    for task in ("pretrain", "sft"):
        tdir = wds_root / task
        if not tdir.is_dir():
            continue
        for d in sorted(p for p in tdir.iterdir() if p.is_dir()):
            if list(d.glob("*.tar")) or list(d.glob("index*.json")):
                dirs.append(d)
    return dirs


def write_manifest(wds_root: os.PathLike | str) -> dict:
    """Scan `wds_root` and write an atomic manifest.json describing all datasets."""
    wds_root = Path(wds_root)
    wds_root.mkdir(parents=True, exist_ok=True)
    datasets: Dict[str, dict] = {}
    total_shards = total_clips = total_qas = total_size = 0
    for d in _dataset_dirs_from_root(wds_root):
        task = d.parent.name
        dataset = d.name
        entries, skipped, sources, _ = _load_indexes_for_dir(d)
        # Include any unindexed tars as metadata-only entries.
        listed = {str(e.get("file", "")) for e in entries}
        for p in sorted(d.glob("*.tar")):
            if p.name in listed:
                continue
            try:
                with tarfile.open(str(p), mode="r:") as tf:
                    clip_ids: List[str] = []
                    n_qas = 0
                    for m in tf:
                        if not m.isfile():
                            continue
                        _, ext = _split_member_name(m.name)
                        if ext != ".json":
                            continue
                        f = tf.extractfile(m)
                        if f is None:
                            continue
                        try:
                            meta = json.loads(f.read().decode("utf-8"))
                        except Exception:
                            continue
                        clip_ids.append(str(meta.get("clip_id", "")))
                        n_qas += len(meta.get("qas") or [])
                mseq = re.search(r"-(\d+)\.tar$", p.name)
                entries.append({
                    "file": p.name,
                    "shard": int(mseq.group(1)) if mseq else 0,
                    "n_clips": len(clip_ids),
                    "n_qas": int(n_qas),
                    "clip_ids": clip_ids,
                    "size_bytes": p.stat().st_size,
                    "sha256": _sha256_file(p),
                })
            except Exception:
                continue
        entries.sort(key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))))
        split = "val" if dataset.endswith("_val") or any(str(e.get("file", "")).startswith("val-") for e in entries) else "train"
        d_obj = {
            "task": task,
            "dataset": dataset,
            "split": split,
            "n_shards": len(entries),
            "n_clips": int(sum(int(e.get("n_clips", 0)) for e in entries)),
            "n_qas": int(sum(int(e.get("n_qas", 0)) for e in entries)),
            "size_bytes": int(sum(int(e.get("size_bytes", 0)) for e in entries)),
            "sha256": _combined_sha256(entries),
            "completed_sources": sorted(sources),
            "shards": [
                {
                    "file": str(e.get("file", "")),
                    "shard": int(e.get("shard", 0)),
                    "n_clips": int(e.get("n_clips", 0)),
                    "n_qas": int(e.get("n_qas", 0)),
                    "size_bytes": int(e.get("size_bytes", 0)),
                    "sha256": str(e.get("sha256", "")),
                }
                for e in entries
            ],
        }
        key = f"{task}/{dataset}"
        datasets[key] = d_obj
        total_shards += d_obj["n_shards"]
        total_clips += d_obj["n_clips"]
        total_qas += d_obj["n_qas"]
        total_size += d_obj["size_bytes"]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "format": "mimir_wds",
        "created_at": time.time(),
        "datasets": datasets,
        "totals": {
            "n_datasets": len(datasets),
            "n_shards": total_shards,
            "n_clips": total_clips,
            "n_qas": total_qas,
            "size_bytes": total_size,
        },
    }
    _atomic_write_json(wds_root / "manifest.json", manifest)
    return manifest
