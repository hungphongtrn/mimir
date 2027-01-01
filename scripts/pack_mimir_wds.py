#!/usr/bin/env python3
"""Pure-CPU multi-worker packer for the Standardized Mimir WebDataset (schema v1).

Reads all Mimir raw pretraining + SFT datasets and writes:
  <out-dir>/pretrain/<dataset>/<split>-NNNNNN.tar
  <out-dir>/sft/<dataset>/train-NNNNNN.tar
  <out-dir>/manifest.json

Each tar sample stores 256x256 @ 2fps H.264 .mp4 (if has_vision), 16 kHz mono
16-bit lossless .flac (if has_audio), and a tokenizer-agnostic .json metadata
entry with raw UTF-8 per-tick strings (tick_text: List[str], never token IDs).

Zero-leakage split / decode logic is imported and reused directly from
scripts/produce_v12_cache_a4000.py and scripts/train_v12_sft_stage15.py:

  - realtalk / realtalk_val: exact HELDOUT_REALTALK_VIDS 8-video VAL split and
    exact 12 eval windows (np.linspace(0.05, 0.90, 12)) from the producer.
  - multidialog: train/ audpaths only (zero val/test leakage).
  - seamless_interaction / finevideo: rolling tar/parquet sources with optional
    auto-download, range selection, atomic completion tracking and safe raw
    cleanup after every clip is committed.
  - omnivideo / meld / smol_smoltalk: exact SFT spec builders + adaptive media
    decode from train_v12_sft_stage15.py; unique clips stored ONCE with all QAs
    attached; smol_smoltalk is text-only (.json only).

No GPU, no frozen encoders, no tokenizer are required at pack time.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir import wds_format as wf  # noqa: E402
import train_v12_pretrain_live as live  # noqa: E402
import produce_v12_cache_a4000 as prod  # noqa: E402
import train_v12_sft_stage15 as sft  # noqa: E402
import precache_v12_sft as pre  # noqa: E402

ALL_DATASETS = (
    "realtalk",
    "realtalk_val",
    "multidialog",
    "seamless_interaction",
    "finevideo",
    "omnivideo",
    "meld",
    "smol_smoltalk",
)


def parse_args(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description="Pack Mimir raw datasets into standardized WebDataset shards (CPU-only)")
    ap.add_argument("--out-dir", "--wds-dir", dest="out_dir", default="data/mimir_wds",
                    help="Output mimir_wds root directory (default: data/mimir_wds)")
    ap.add_argument("--datasets", default=",".join(ALL_DATASETS),
                    help="Comma-separated subset of: " + ",".join(ALL_DATASETS))
    ap.add_argument("--num-ticks", type=int, default=20, help="0.5s ticks per clip (default 20 = 10s)")
    ap.add_argument("--workers", type=int, default=4, help="CPU decode/encode worker threads (0/1=sequential)")
    ap.add_argument("--clips-per-shard", type=int, default=0,
                    help="Override clips per tar shard (0=auto: 1000 media / 100000 text-only)")
    ap.add_argument("--shard-index", type=int, default=0, help="Deterministic SFT shard partition index")
    ap.add_argument("--num-shards", type=int, default=1, help="Deterministic SFT shard partition count")
    ap.add_argument("--max-clips", type=int, default=0, help="Debug/testing cap per dataset (0=unlimited)")
    ap.add_argument("--smoke-test", action="store_true", help="Run offline synthetic pack/round-trip smoke test and exit")

    # Pretrain raw dirs / producer flags
    ap.add_argument("--realtalk-dir", default="data/raw_realtalk")
    ap.add_argument("--realtalk-stride-s", type=float, default=10.0)
    ap.add_argument("--realtalk-windows-per-video", type=int, default=0)
    ap.add_argument("--multidialog-dir", default="data/raw_multidialog")
    ap.add_argument("--finevideo-dir", default="data/raw_finevideo")
    ap.add_argument("--finevideo-windows-per-video", type=int, default=4)
    ap.add_argument("--finevideo-auto-download", action="store_true")
    ap.add_argument("--finevideo-shard-range", default="")
    ap.add_argument("--finevideo-prefetch-window", type=int, default=10)
    ap.add_argument("--seamless-dir", default="data/raw_seamless_interaction")
    ap.add_argument("--seamless-split", default="naturalistic", choices=["naturalistic", "improvised"])
    ap.add_argument("--seamless-batch-range", default="0:10")
    ap.add_argument("--seamless-max-shards-per-batch", type=int, default=40)
    ap.add_argument("--seamless-prefetch-window", type=int, default=2)
    ap.add_argument("--seamless-stride-s", type=float, default=10.0)
    ap.add_argument("--seamless-windows-per-interaction", type=int, default=0)
    ap.add_argument("--delete-raw-after-extract", action="store_true")

    # SFT raw dirs / flags
    ap.add_argument("--data-root", default="data/raw_sft")
    ap.add_argument("--omnivideo-dir", default=None)
    ap.add_argument("--meld-dir", default=None)
    ap.add_argument("--auto-download", action="store_true")
    ap.add_argument("--text-max-samples", type=int, default=0, help="smol_smoltalk max rows (0=all)")

    ap.add_argument("--log-every", type=int, default=100, help="Log progress every N clips")
    args = ap.parse_args(argv)
    if args.num_shards < 1 or args.shard_index < 0 or args.shard_index >= args.num_shards:
        ap.error("require 0 <= --shard-index < --num-shards and --num-shards >= 1")
    if args.num_ticks < 1:
        ap.error("--num-ticks must be >= 1")
    if args.workers < 0:
        ap.error("--workers must be >= 0")
    return args


# ---------------------------------------------------------------------------
# Raw (tokenizer-agnostic) alignment helpers (mirror producer/trainer math)
# ---------------------------------------------------------------------------
def _words_to_tick_strings(tick_words: List[List[str]]) -> List[str]:
    return [" ".join(w for w in ws if w) for ws in tick_words]


def _align_realtalk_text_raw(segs: List[dict], start_s: float, T: int) -> List[str]:
    tick_text: List[List[str]] = [[] for _ in range(T)]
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
                tick_text[t_idx].append(w)
    return _words_to_tick_strings(tick_text)


def _align_finevideo_text_raw(meta: dict, start_s: float, end_s: float, T: int) -> List[str]:
    tick_text: List[List[str]] = [[] for _ in range(T)]
    segs = meta.get("timecoded_text_to_speech") or []
    if segs:
        for seg in segs:
            if not isinstance(seg, dict):
                continue
            s0 = live._parse_hms_seconds(seg.get("start", 0.0))
            s1 = live._parse_hms_seconds(seg.get("end", 0.0))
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
                    tick_text[t_idx].append(w)
        return _words_to_tick_strings(tick_text)
    words = str(meta.get("text_to_speech", "") or "").strip().split()
    if not words:
        return _words_to_tick_strings(tick_text)
    duration = float(meta.get("duration_seconds") or 0.0)
    if duration <= 0.0:
        duration = end_s
    if duration <= 0.0:
        return _words_to_tick_strings(tick_text)
    word_dur = duration / len(words)
    for wi, w in enumerate(words):
        wt = (wi + 0.5) * word_dur
        if wt < start_s or wt >= end_s:
            continue
        t_idx = int((wt - start_s) * 2.0)
        if 0 <= t_idx < T:
            tick_text[t_idx].append(w)
    return _words_to_tick_strings(tick_text)


def _align_seamless_text_raw(words: List[dict], start_s: float, T: int) -> List[str]:
    tick_text: List[List[str]] = [[] for _ in range(T)]
    end_s = start_s + T * 0.5
    for w in words:
        st = float(w["start"])
        en = float(w["end"])
        if en <= start_s or st >= end_s:
            continue
        wt = 0.5 * (st + en)
        t_idx = int((wt - start_s) * 2.0)
        if 0 <= t_idx < T:
            tick_text[t_idx].append(str(w["word"]))
    return _words_to_tick_strings(tick_text)


# ---------------------------------------------------------------------------
# Media + metadata packing helpers
# ---------------------------------------------------------------------------
def _pad_or_trim_wav(wav: Any, num_ticks: int) -> Optional[np.ndarray]:
    if wav is None:
        return None
    if torch.is_tensor(wav):
        arr = wav.detach().cpu().float().reshape(-1).numpy()
    else:
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = int(num_ticks) * wf.WDS_SAMPLES_PER_TICK
    if n <= 0:
        return None
    if arr.size < n:
        arr = np.pad(arr, (0, n - arr.size))
    elif arr.size > n:
        arr = arr[:n]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _encode_media(frames: Any, wav: Any, num_ticks: int) -> Tuple[Optional[bytes], Optional[bytes]]:
    mp4 = None
    flac = None
    if frames is not None:
        fr = frames
        if torch.is_tensor(fr):
            fr = fr.detach().cpu()
        elif isinstance(fr, np.ndarray):
            fr = torch.from_numpy(fr)
        if fr is not None and int(fr.shape[0]) > 0:
            if int(fr.shape[0]) != int(num_ticks):
                if int(fr.shape[0]) > int(num_ticks):
                    fr = fr[: int(num_ticks)]
                else:
                    pad = torch.zeros((int(num_ticks) - int(fr.shape[0]),) + tuple(fr.shape[1:]), dtype=fr.dtype)
                    fr = torch.cat([fr, pad], dim=0)
            mp4 = wf.encode_mp4_256_2fps(fr)
    wav_arr = _pad_or_trim_wav(wav, num_ticks)
    if wav_arr is not None and wav_arr.size > 0 and not np.allclose(wav_arr, 0.0, atol=0.0):
        flac = wf.encode_flac_16k(wav_arr)
    elif wav_arr is not None and wav is not None:
        # Preserve intentional silence as valid lossless audio.
        flac = wf.encode_flac_16k(wav_arr)
    return mp4, flac


def _pack_pretrain_media(
    *,
    clip_id: str,
    dataset: str,
    split: str,
    frames: Any,
    wav: Any,
    tick_text: List[str],
    transcript: str,
    video_id: Optional[str],
    group_id: Optional[str],
    num_ticks: int,
    meta_extra: Optional[dict] = None,
    has_audio_override: Optional[bool] = None,
) -> Optional[dict]:
    has_vision = frames is not None and (int(frames.shape[0]) > 0 if hasattr(frames, "shape") else True)
    if has_audio_override is False:
        wav = None
    has_audio = wav is not None
    if not has_vision and not has_audio:
        return None
    if len(tick_text) != num_ticks:
        tick_text = list(tick_text)[:num_ticks] + [""] * max(0, num_ticks - len(tick_text))
    mp4, flac = _encode_media(frames if has_vision else None, wav if has_audio else None, num_ticks)
    has_vision = mp4 is not None
    has_audio = flac is not None
    if not has_vision and not has_audio:
        return None
    extra_meta = {"source": dataset}
    if meta_extra:
        extra_meta.update(meta_extra)
    meta = wf.build_sample_meta(
        clip_id=clip_id,
        dataset=dataset,
        split=split,
        task="pretrain",
        group_id=group_id or video_id or clip_id,
        source_video_id=video_id,
        duration_s=num_ticks * 0.5,
        num_ticks=num_ticks,
        has_vision=has_vision,
        has_audio=has_audio,
        sampling_mode="contiguous_2hz",
        transcript=transcript,
        tick_text=tick_text,
        qas=[],
        meta=extra_meta,
    )
    return {"meta": meta, "mp4": mp4, "flac": flac}


# ---- pretrain raw decoders (reuse producer/live decode logic) ----
def _decode_realtalk_raw(task: dict) -> Optional[dict]:
    T = int(task["num_ticks"])
    start_s = float(task["start_s"])
    frames = live.decode_video_frames_cv2(task["avi"], start_s, T)
    wav = live.decode_audio_window_pyav(task["mp3"], start_s, T * 0.5, 16000)
    tick_text = _align_realtalk_text_raw(task.get("segs") or [], start_s, T)
    transcript = " ".join(
        str(s.get("text", "") or "").strip() for s in (task.get("segs") or []) if s.get("text")
    ).strip()
    dataset = str(task.get("dataset", task.get("source", "realtalk")))
    split = "val" if dataset == "realtalk_val" else "train"
    return _pack_pretrain_media(
        clip_id=str(task["clip_id"]),
        dataset=dataset,
        split=split,
        frames=frames,
        wav=wav,
        tick_text=tick_text,
        transcript=transcript,
        video_id=task.get("vid"),
        group_id=task.get("vid"),
        num_ticks=T,
        meta_extra={"start_s": start_s, "source": dataset},
    )


def _decode_multidialog_raw(task: dict) -> Optional[dict]:
    T = int(task["num_ticks"])
    wav_buf = np.zeros(T * wf.WDS_SAMPLES_PER_TICK, dtype=np.float32)
    tick_words: List[List[str]] = [[] for _ in range(T)]
    t_cur = 0.0
    pos = 0
    texts: List[str] = []
    for utt, _d in task["chosen"]:
        if pos >= wav_buf.size:
            break
        try:
            arr, sr = prod.sf.read(utt["wav"], dtype="float32", always_2d=False)
        except Exception:
            continue
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != 16000:
            t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
            arr = torch.nn.functional.interpolate(
                t,
                size=max(1, int(round(len(arr) * 16000.0 / sr))),
                mode="linear",
                align_corners=False,
            ).squeeze(0).numpy()
        take = arr[: wav_buf.size - pos]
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
                    tick_words[t_idx].append(w)
        pos += int(take.shape[0])
        t_cur += seg_dur
    cid = str(task["clip_id"])
    conv_gid = cid.split(":")[1] if ":" in cid else cid
    return _pack_pretrain_media(
        clip_id=cid,
        dataset="multidialog",
        split="train",
        frames=None,
        wav=wav_buf,
        tick_text=_words_to_tick_strings(tick_words),
        transcript=" ".join(texts).strip(),
        video_id=None,
        group_id=conv_gid,
        num_ticks=T,
        meta_extra={"source": "multidialog"},
    )


def _decode_finevideo_raw(task: dict) -> Optional[dict]:
    T = int(task["num_ticks"])
    start_s = float(task["start_s"])
    meta_in = task.get("meta") or {}
    frames, wav, has_audio = live.decode_mp4_window_pyav(
        task["mp4_bytes"], start_s, T, 16000
    )
    tick_text = _align_finevideo_text_raw(meta_in, start_s, start_s + T * 0.5, T)
    transcript = str(meta_in.get("text_to_speech", "") or "").strip()
    if not transcript and meta_in.get("timecoded_text_to_speech"):
        try:
            transcript = " ".join(
                str(s.get("text", "") or "") for s in meta_in["timecoded_text_to_speech"] if isinstance(s, dict)
            ).strip()
        except Exception:
            transcript = ""
    cid = str(task["clip_id"])
    parts = cid.split(":")
    video_id = parts[1] if len(parts) > 1 else None
    group_id = f"{parts[1]}:{parts[2]}" if len(parts) > 2 else video_id
    return _pack_pretrain_media(
        clip_id=cid,
        dataset="finevideo",
        split="train",
        frames=frames,
        wav=wav if has_audio else None,
        tick_text=tick_text,
        transcript=transcript,
        video_id=video_id,
        group_id=group_id,
        num_ticks=T,
        has_audio_override=bool(has_audio),
        meta_extra={"source": "finevideo", "start_s": start_s},
    )


def _decode_seamless_raw(task: dict) -> Optional[dict]:
    T = int(task["num_ticks"])
    start_s = float(task["start_s"])
    frames, wav, has_audio = live.decode_mp4_window_pyav(
        task["mp4_bytes"], start_s, T, 16000
    )
    tick_text = _align_seamless_text_raw(task.get("words") or [], start_s, T)
    cid = str(task["clip_id"])
    parts = cid.split(":")
    video_id = parts[1] if len(parts) > 1 else f"seamless:{start_s}"
    return _pack_pretrain_media(
        clip_id=cid,
        dataset="seamless_interaction",
        split="train",
        frames=frames,
        wav=wav if has_audio else None,
        tick_text=tick_text,
        transcript=str(task.get("transcript", "") or "").strip(),
        video_id=video_id,
        group_id=video_id,
        num_ticks=T,
        has_audio_override=bool(has_audio),
        meta_extra={"source": "seamless_interaction", "start_s": start_s},
    )


# ---- SFT raw encoders ----
def _pack_sft_clip(
    *,
    dataset: str,
    clip_id: str,
    group_id: str,
    media_key: str,
    frames: Any,
    wav: Any,
    qas: List[dict],
    num_ticks: int,
    qa_type: str = "qa",
    extra_meta: Optional[dict] = None,
) -> Optional[dict]:
    if not qas:
        return None
    has_vision = frames is not None and (int(frames.shape[0]) > 0 if hasattr(frames, "shape") else True)
    has_audio = wav is not None and _pad_or_trim_wav(wav, num_ticks) is not None
    if not has_vision and not has_audio:
        return None
    mp4, flac = _encode_media(frames if has_vision else None, wav if has_audio else None, num_ticks)
    has_vision = mp4 is not None
    has_audio = flac is not None
    if not has_vision and not has_audio:
        return None
    clean_qas: List[dict] = []
    for i, qa in enumerate(qas):
        prompt = str(qa.get("prompt", "") or "")
        answer = str(qa.get("answer", "") or "")
        if not prompt.strip() or not answer.strip():
            continue
        clean_qas.append({
            "id": str(qa.get("id") or qa.get("clip_id") or f"{clip_id}:q{i}"),
            "type": str(qa.get("type") or qa_type),
            "prompt": prompt,
            "answer": answer,
        })
    if not clean_qas:
        return None
    extra = {"source": dataset, "media_key": media_key}
    if extra_meta:
        extra.update(extra_meta)
    meta = wf.build_sample_meta(
        clip_id=clip_id,
        dataset=dataset,
        split="train",
        task="sft",
        group_id=group_id or clip_id,
        source_video_id=group_id or None,
        duration_s=num_ticks * 0.5,
        num_ticks=num_ticks,
        has_vision=has_vision,
        has_audio=has_audio,
        has_text=True,
        sampling_mode="adaptive_full_clip",
        transcript="",
        tick_text=[""] * num_ticks,
        qas=clean_qas,
        meta=extra,
    )
    return {"meta": meta, "mp4": mp4, "flac": flac}


def _decode_sft_entry(entry: dict, num_ticks: int) -> Optional[dict]:
    dataset = str(entry.get("dataset", ""))
    media = sft.decode_spec_media(entry["media_spec"], num_ticks)
    frames = media.get("frames")
    wav = media.get("wav")
    qas_in = []
    for qa in entry.get("qas") or []:
        q = dict(qa)
        if "prompt" not in q and q.get("clip_id"):
            # Builders already store prompt/answer; defensive fallback.
            q["prompt"] = str(q.get("question", ""))
        qas_in.append(q)
    qtype = "emotion_sentiment" if dataset == "meld" else "vqa"
    clip_id = f"{dataset}:{entry.get('media_key', entry.get('group', ''))}"
    return _pack_sft_clip(
        dataset=dataset,
        clip_id=clip_id,
        group_id=str(entry.get("group", entry.get("media_key", clip_id))),
        media_key=str(entry.get("media_key", "")),
        frames=frames,
        wav=wav,
        qas=qas_in,
        num_ticks=num_ticks,
        qa_type=qtype,
        extra_meta={"dataset": dataset},
    )


def _pack_text_spec(spec: dict) -> Optional[dict]:
    prompt = str(spec.get("prompt", "") or "")
    answer = str(spec.get("answer", "") or "")
    if not prompt.strip() or not answer.strip():
        return None
    cid = str(spec.get("clip_id") or f"smol_smoltalk:{spec.get('group', '')}")
    qas = [{
        "id": cid,
        "type": "instruction",
        "prompt": prompt,
        "answer": answer,
    }]
    meta = wf.build_sample_meta(
        clip_id=cid,
        dataset="smol_smoltalk",
        split="train",
        task="text_sft",
        group_id=str(spec.get("group") or cid),
        source_video_id=None,
        duration_s=0.0,
        num_ticks=0,
        has_vision=False,
        has_audio=False,
        has_text=True,
        sampling_mode="text_only",
        transcript="",
        tick_text=[],
        qas=qas,
        meta={"source": "smol_smoltalk"},
    )
    return {"meta": meta, "mp4": None, "flac": None}


# ---------------------------------------------------------------------------
# Generic batch processing / rolling event handling
# ---------------------------------------------------------------------------
def _write_packed(writer: wf.WdsShardWriter, result: Optional[dict]) -> bool:
    if not result:
        return False
    meta = result["meta"]
    if writer.is_done(str(meta["clip_id"])):
        return False
    writer.add_clip(meta, mp4_bytes=result.get("mp4"), flac_bytes=result.get("flac"))
    return True


def _process_stream(
    dataset: str,
    tasks: Iterable[dict],
    decode_fn: Callable[[dict], Optional[dict]],
    writer: wf.WdsShardWriter,
    args,
    event_fn: Optional[Callable[[dict], None]] = None,
    pool: Optional[ThreadPoolExecutor] = None,
    progress: Optional[dict] = None,
) -> dict:
    t0 = time.time()
    stats = progress if progress is not None else {"encoded": 0, "written": 0, "bad": 0, "events": 0}
    last_log = t0
    buf: List[dict] = []
    max_batch = max(1, int(args.workers))
    emitted = 0

    def _safe_decode(item: dict):
        try:
            return decode_fn(item)
        except Exception as e:
            print(f"[wds-pack:{dataset}] WARN skip {item.get('clip_id', '?')}: {type(e).__name__}: {e}", flush=True)
            return None

    def flush_batch():
        nonlocal buf, last_log
        if not buf:
            return
        if pool is not None and len(buf) > 1:
            results = list(pool.map(_safe_decode, buf))
        else:
            results = [_safe_decode(t) for t in buf]
        buf = []
        for res in results:
            if not res:
                stats["bad"] += 1
                continue
            stats["encoded"] += 1
            if _write_packed(writer, res):
                stats["written"] += 1
            now = time.time()
            if args.log_every > 0 and stats["written"] and stats["written"] % int(args.log_every) == 0:
                print(
                    f"[wds-pack:{dataset}] written={stats['written']} encoded={stats['encoded']} "
                    f"bad={stats['bad']} shards={writer.created_shards} elapsed={now - t0:.1f}s",
                    flush=True,
                )
                last_log = now

    for item in tasks:
        if isinstance(item, dict) and item.get("_event"):
            flush_batch()
            stats["events"] += 1
            if event_fn is not None:
                event_fn(item)
            continue
        buf.append(item)
        if len(buf) >= max_batch:
            flush_batch()
        emitted += 1
        if args.max_clips and emitted >= int(args.max_clips):
            break
    flush_batch()
    writer.close()
    stats["elapsed_s"] = round(time.time() - t0, 2)
    print(f"[wds-pack:{dataset}] DONE {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Dataset packers
# ---------------------------------------------------------------------------
def pack_realtalk(args, writer: wf.WdsShardWriter, pool, heldout: bool = False):
    dataset = "realtalk_val" if heldout else "realtalk"
    tasks = prod.iter_realtalk_tasks(
        Path(args.realtalk_dir),
        None,
        int(args.num_ticks),
        float(args.realtalk_stride_s),
        int(args.realtalk_windows_per_video),
        writer.is_done,
        heldout_only=bool(heldout),
        dataset_name=dataset,
        max_clips=int(args.max_clips),
    )
    return _process_stream(dataset, tasks, _decode_realtalk_raw, writer, args, pool=pool)


def pack_multidialog(args, writer: wf.WdsShardWriter, pool):
    tasks = prod.iter_multidialog_tasks(
        Path(args.multidialog_dir),
        int(args.num_ticks),
        writer.is_done,
        max_clips=int(args.max_clips),
    )
    return _process_stream("multidialog", tasks, _decode_multidialog_raw, writer, args, pool=pool)


def pack_finevideo(args, writer: wf.WdsShardWriter, pool):
    src = prod.FineVideoRollingSource(
        Path(args.finevideo_dir),
        None,
        int(args.num_ticks),
        int(args.finevideo_windows_per_video),
        writer,
        auto_download=bool(args.finevideo_auto_download),
        shard_range=args.finevideo_shard_range,
        prefetch_window=int(args.finevideo_prefetch_window),
        delete_raw=bool(args.delete_raw_after_extract),
        max_clips=int(args.max_clips),
    )

    def _event(ev: dict):
        writer.flush()
        if not writer.index_path.exists():
            writer._persist_index()
        if ev.get("_event") == "finevideo_parquet_done":
            src.finalize_parquet(ev)

    return _process_stream("finevideo", src.iter_tasks(), _decode_finevideo_raw, writer, args, event_fn=_event, pool=pool)


def pack_seamless(args, writer: wf.WdsShardWriter, pool):
    src = prod.SeamlessRollingSource(
        Path(args.seamless_dir),
        None,
        int(args.num_ticks),
        float(args.seamless_stride_s),
        int(args.seamless_windows_per_interaction),
        writer,
        split=str(args.seamless_split),
        batch_range=str(args.seamless_batch_range),
        max_shards_per_batch=int(args.seamless_max_shards_per_batch),
        prefetch_window=int(args.seamless_prefetch_window),
        delete_raw=bool(args.delete_raw_after_extract),
        max_clips=int(args.max_clips),
    )

    def _event(ev: dict):
        writer.flush()
        if not writer.index_path.exists():
            writer._persist_index()
        if ev.get("_event") == "seamless_tar_done":
            src.finalize_tar(ev)

    return _process_stream(
        "seamless_interaction", src.iter_tasks(), _decode_seamless_raw, writer, args, event_fn=_event, pool=pool
    )


def _sft_selected(key: str, args) -> bool:
    if int(args.num_shards) <= 1:
        return True
    return (sft.stable_u64(key) % int(args.num_shards)) == int(args.shard_index)


def pack_sft_dataset(args, dataset: str, writer: wf.WdsShardWriter, pool):
    if dataset == "omnivideo":
        d = Path(args.omnivideo_dir) if args.omnivideo_dir else Path(args.data_root) / "omnivideo"
        specs = sft.build_omnivideo_specs(d, auto_download=bool(args.auto_download))
        if not specs:
            print(f"[wds-pack:{dataset}] no specs found; skipping", flush=True)
            return {"written": 0, "encoded": 0, "bad": 0}
        entries = list(pre.group_specs_by_media(specs).values())
        entries = [e for e in entries if _sft_selected(str(e.get("media_key", "")), args)]
        tasks = entries
        dec = lambda e: _decode_sft_entry(e, int(args.num_ticks))
        return _process_stream(dataset, tasks, dec, writer, args, pool=pool)
    if dataset == "meld":
        d = Path(args.meld_dir) if args.meld_dir else Path(args.data_root) / "meld"
        specs = sft.build_meld_specs(d, auto_download=bool(args.auto_download))
        if not specs:
            print(f"[wds-pack:{dataset}] no specs found; skipping", flush=True)
            return {"written": 0, "encoded": 0, "bad": 0}
        entries = list(pre.group_specs_by_media(specs).values())
        entries = [e for e in entries if _sft_selected(str(e.get("media_key", "")), args)]
        tasks = entries
        dec = lambda e: _decode_sft_entry(e, int(args.num_ticks))
        return _process_stream(dataset, tasks, dec, writer, args, pool=pool)
    if dataset == "smol_smoltalk":
        max_samples = int(args.text_max_samples) if int(args.text_max_samples) > 0 else 10 ** 9
        specs = sft.build_text_inst_specs(Path(args.data_root), auto_download=bool(args.auto_download), max_samples=max_samples)
        if not specs:
            print(f"[wds-pack:{dataset}] no specs found; skipping", flush=True)
            return {"written": 0, "encoded": 0, "bad": 0}
        selected = [sp for sp in specs if _sft_selected(str(sp.get("clip_id") or sp.get("group") or ""), args)]
        tasks = selected
        dec = _pack_text_spec
        return _process_stream(dataset, tasks, dec, writer, args, pool=pool)
    raise ValueError(f"unsupported SFT dataset {dataset!r}")


# ---------------------------------------------------------------------------
# Smoke test (offline synthetic round-trip)
# ---------------------------------------------------------------------------
def run_smoke_test() -> int:
    with tempfile.TemporaryDirectory(prefix="mimir_wds_smoke_") as td:
        root = Path(td)
        torch.manual_seed(0)
        T = 4
        frames = torch.rand(T, 3, 224, 224)
        # Smooth temporal variation to keep x264 output tiny.
        wav = (0.25 * np.sin(np.linspace(0, 2 * np.pi * 220 * (T * 0.5), T * 8000))).astype(np.float32)
        mp4 = wf.encode_mp4_256_2fps(frames)
        flac = wf.encode_flac_16k(wav)
        dec = wf.decode_mp4_frames(mp4, target_size=224)
        assert tuple(dec.shape) == (T, 3, 224, 224), dec.shape
        w2 = wf.decode_flac_16k(flac, target_samples=T * 8000)
        diff = float(np.abs(wav - w2).max())
        assert diff < 1e-4, diff

        w_av = wf.WdsShardWriter(root / "wds", "realtalk", task="pretrain", split="train", clips_per_shard=1)
        meta = wf.build_sample_meta(
            clip_id="smoke:av:0", dataset="realtalk", split="train", task="pretrain",
            has_vision=True, has_audio=True, num_ticks=T,
            tick_text=["hello", "world", "", ""], transcript="hello world",
        )
        w_av.add_clip(meta, mp4, flac)
        w_av.close()

        w_txt = wf.WdsShardWriter(root / "wds", "smol_smoltalk", task="sft", split="train", clips_per_shard=10)
        tmeta = wf.build_sample_meta(
            clip_id="smoke:text:0", dataset="smol_smoltalk", split="train", task="text_sft",
            has_vision=False, has_audio=False, num_ticks=0, tick_text=[],
            qas=[{"id": "q0", "type": "instruction", "prompt": "Question: Hi\nAnswer:", "answer": "Hello."}],
        )
        w_txt.add_clip(tmeta, None, None)
        w_txt.close()

        man = wf.write_manifest(root / "wds")
        assert man["totals"]["n_clips"] == 2 and man["totals"]["n_shards"] == 2, man["totals"]
        shards = list((root / "wds" / "pretrain" / "realtalk").glob("*.tar"))
        assert shards
        samples = list(wf.iter_tar_samples(shards[0]))
        assert len(samples) == 1 and samples[0]["meta"]["tick_text"][0] == "hello"
        print(f"[wds-smoke] OK clips=2 flac_diff={diff:.2e} mp4_bytes={len(mp4)}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke_test:
        return run_smoke_test()

    datasets = [d.strip() for d in str(args.datasets).split(",") if d.strip()]
    unknown = [d for d in datasets if d not in ALL_DATASETS]
    if unknown:
        raise SystemExit(f"Unknown datasets: {unknown} (known: {list(ALL_DATASETS)})")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[wds-pack] out={out_root} datasets={datasets} workers={args.workers} num_ticks={args.num_ticks}", flush=True)

    pool = ThreadPoolExecutor(max_workers=int(args.workers)) if int(args.workers) > 1 else None
    summaries: Dict[str, dict] = {}
    try:
        for ds in datasets:
            t0 = time.time()
            if ds in ("realtalk", "realtalk_val"):
                writer = wf.WdsShardWriter(
                    out_root, ds, task="pretrain",
                    split="val" if ds == "realtalk_val" else "train",
                    clips_per_shard=int(args.clips_per_shard) if int(args.clips_per_shard) > 0 else 1000,
                )
                summaries[ds] = pack_realtalk(args, writer, pool, heldout=(ds == "realtalk_val"))
            elif ds == "multidialog":
                writer = wf.WdsShardWriter(
                    out_root, ds, task="pretrain", split="train",
                    clips_per_shard=int(args.clips_per_shard) if int(args.clips_per_shard) > 0 else 1000,
                )
                summaries[ds] = pack_multidialog(args, writer, pool)
            elif ds == "seamless_interaction":
                writer = wf.WdsShardWriter(
                    out_root, ds, task="pretrain", split="train",
                    clips_per_shard=int(args.clips_per_shard) if int(args.clips_per_shard) > 0 else 1000,
                )
                summaries[ds] = pack_seamless(args, writer, pool)
            elif ds == "finevideo":
                writer = wf.WdsShardWriter(
                    out_root, ds, task="pretrain", split="train",
                    clips_per_shard=int(args.clips_per_shard) if int(args.clips_per_shard) > 0 else 1000,
                )
                summaries[ds] = pack_finevideo(args, writer, pool)
            elif ds in ("omnivideo", "meld"):
                writer = wf.WdsShardWriter(
                    out_root, ds, task="sft", split="train",
                    clips_per_shard=int(args.clips_per_shard) if int(args.clips_per_shard) > 0 else 1000,
                    shard_index=int(args.shard_index), num_shards=int(args.num_shards),
                )
                summaries[ds] = pack_sft_dataset(args, ds, writer, pool)
            elif ds == "smol_smoltalk":
                cps = int(args.clips_per_shard) if int(args.clips_per_shard) > 0 else 100000
                writer = wf.WdsShardWriter(
                    out_root, ds, task="sft", split="train", clips_per_shard=cps,
                    shard_index=int(args.shard_index), num_shards=int(args.num_shards),
                )
                summaries[ds] = pack_sft_dataset(args, ds, writer, pool)
            summaries[ds]["elapsed_total_s"] = round(time.time() - t0, 2)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    manifest = wf.write_manifest(out_root)
    print(f"[wds-pack] MANIFEST {json.dumps(manifest['totals'], sort_keys=True)}", flush=True)
    print(f"[wds-pack] SUMMARY {json.dumps(summaries, sort_keys=True)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
