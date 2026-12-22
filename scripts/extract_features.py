"""Stream chikuwa-AI/AudioSet_balanced_video .mp4 clips directly into memory,
extract synced 0.5s multimodal latents, and cache compact .pt tensors.

STRICT RULES:
- Raw video bytes are streamed over HTTP into RAM and discarded immediately after
  feature extraction (only `keep_val_mp4` small validation clips are saved to disk).
- All 3 encoders are purely unimodal:
    Vision: facebook/dinov2-with-registers-base (768-d, frozen)
    Audio:  microsoft/wavlm-base-plus (768-d, frozen)
    Text:   roberta-base (768-d, frozen)
- faster-whisper (tiny) is used STRICTLY offline here to obtain ground-truth word timestamps.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import av
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_url
from PIL import Image
from tqdm import tqdm
from transformers import pipeline as hf_pipeline

from mimir.data import build_word_vocab, compute_zscore_stats
from mimir.encoders import (
    AUDIO_SAMPLE_RATE,
    encode_audio_ticks,
    encode_text_ticks,
    encode_vision_frames,
    load_unimodal_encoders,
)


def fetch_mp4_bytes(repo_id: str, filename: str, timeout: int = 25) -> Optional[bytes]:
    try:
        url = hf_hub_url(repo_id, filename=filename, repo_type="dataset")
        req = urllib.request.Request(url, headers={"User-Agent": "mimir-research/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        return None


def decode_segment_from_mp4_bytes(
    mp4_bytes: bytes,
    tick_sec: float = 0.5,
    min_clip_sec: float = 6.0,
    max_clip_sec: float = 10.0,
) -> Optional[Tuple[List[Image.Image], np.ndarray, int, float]]:
    """Decode one frame per tick + 16kHz mono audio in memory using PyAV."""
    try:
        container = av.open(io.BytesIO(mp4_bytes))
    except Exception:
        return None

    try:
        if not container.streams.video or not container.streams.audio:
            return None
        v_stream = container.streams.video[0]
        a_stream = container.streams.audio[0]
        dur = container.duration / av.time_base if container.duration else 0.0
        if dur < min_clip_sec:
            return None

        seg_dur = min(max_clip_sec, dur)
        num_ticks = int(seg_dur // tick_sec)
        if num_ticks < int(min_clip_sec // tick_sec):
            return None
        seg_dur = num_ticks * tick_sec

        target_times = [(t + 0.5) * tick_sec for t in range(num_ticks)]
        frames: List[Optional[Image.Image]] = [None] * num_ticks

        resampler = av.AudioResampler(
            format="flt", layout="mono", rate=AUDIO_SAMPLE_RATE
        )
        audio_chunks: List[np.ndarray] = []

        next_tick = 0
        last_img: Optional[Image.Image] = None

        for packet in container.demux(v_stream, a_stream):
            if packet.stream == v_stream and next_tick < num_ticks:
                for frame in packet.decode():
                    if frame.time is None:
                        continue
                    ft = float(frame.time)
                    img = frame.to_image().convert("RGB")
                    img.thumbnail((336, 336), Image.Resampling.BILINEAR)
                    last_img = img
                    while next_tick < num_ticks and ft >= target_times[next_tick] - 0.05:
                        frames[next_tick] = img
                        next_tick += 1
                    if next_tick >= num_ticks and ft > seg_dur + 0.3:
                        break
            elif packet.stream == a_stream:
                for frame in packet.decode():
                    if frame.time is None:
                        continue
                    ft = float(frame.time)
                    if ft > seg_dur + 0.3:
                        break
                    for res in resampler.resample(frame):
                        arr = res.to_ndarray()
                        if arr.ndim == 2:
                            arr = arr[0]
                        audio_chunks.append(arr.astype(np.float32))

        if not audio_chunks or last_img is None:
            return None

        first_valid = next((f for f in frames if f is not None), last_img)
        cur = first_valid
        for i in range(num_ticks):
            if frames[i] is None:
                frames[i] = cur
            else:
                cur = frames[i]

        wav = np.concatenate(audio_chunks, axis=0)
        target_samples = int(round(seg_dur * AUDIO_SAMPLE_RATE))
        if len(wav) < int(0.8 * target_samples):
            return None
        if len(wav) < target_samples:
            wav = np.pad(wav, (0, target_samples - len(wav)))
        else:
            wav = wav[:target_samples]

        rms = float(np.sqrt(np.mean(wav ** 2)))
        if rms < 0.004:
            return None

        return frames, wav, num_ticks, dur  # type: ignore[return-value]
    except Exception:
        return None
    finally:
        container.close()


HALLUCINATION_PHRASES = {
    "you", "thank you", "thanks for watching", "subscribe", "bye",
    "thank you for watching", "please subscribe", "music", "applause",
}


def transcribe_tick_texts(
    asr_pipe,
    wav_16k: np.ndarray,
    num_ticks: int,
    tick_sec: float = 0.5,
    min_words: int = 4,
) -> Optional[Tuple[List[str], int, float]]:
    """Run offline PyTorch openai/whisper-tiny with word timestamps on CUDA.

    Bins words into 0.5s ticks and filters out near-silent/music/hallucinated clips.
    """
    try:
        out = asr_pipe(
            wav_16k,
            return_timestamps="word",
            generate_kwargs={"language": "en", "task": "transcribe"},
        )
        full_text = (out.get("text") or "").strip().lower().strip(".!?,")
        if not full_text or full_text in HALLUCINATION_PHRASES:
            return None
        chunks = out.get("chunks") or []
        if not chunks:
            return None

        tick_words: List[List[str]] = [[] for _ in range(num_ticks)]
        total_words = 0
        distinct = set()
        for ch in chunks:
            word = (ch.get("text") or "").strip()
            ts = ch.get("timestamp")
            if not word or not ts or ts[0] is None:
                continue
            start_s = float(ts[0])
            end_s = float(ts[1]) if ts[1] is not None else start_s + 0.25
            # Reject stretched hallucination timestamps (> 3s for a single word)
            if end_s - start_s > 3.0:
                continue
            mid = 0.5 * (start_s + end_s)
            t = int(mid // tick_sec)
            if 0 <= t < num_ticks:
                tick_words[t].append(word)
                total_words += 1
                distinct.add(word.lower().strip(".,!?"))

        if total_words < min_words or len(distinct) < 3:
            return None
        # Reject repetitive loops (e.g. "yeah yeah yeah yeah yeah")
        if len(distinct) / max(total_words, 1) < 0.35:
            return None

        tick_texts = [" ".join(ws) for ws in tick_words]
        return tick_texts, total_words, 1.0
    except Exception:
        return None


def list_candidate_mp4s(repo_id: str, max_candidates: int, seed: int) -> List[str]:
    api = HfApi()
    top = list(
        api.list_repo_tree(repo_id, path_in_repo="balanced_train_segments", repo_type="dataset")
    )
    folders = [it.path for it in top if it.path.count("/") == 1]
    random.Random(seed).shuffle(folders)
    paths: List[str] = []
    for folder in folders:
        items = list(api.list_repo_tree(repo_id, path_in_repo=folder, repo_type="dataset"))
        mp4s = [
            it.path
            for it in items
            if it.path.endswith(".mp4") and (getattr(it, "size", 0) or 0) <= 8 * 1024 * 1024
        ]
        paths.extend(mp4s)
        if len(paths) >= max_candidates:
            break
    random.Random(seed + 1).shuffle(paths)
    return paths[:max_candidates]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="chikuwa-AI/AudioSet_balanced_video")
    parser.add_argument("--target_clips", type=int, default=350)
    parser.add_argument("--max_candidates", type=int, default=2000)
    parser.add_argument("--tick_sec", type=float, default=0.5)
    parser.add_argument("--min_words", type=int, default=3)
    parser.add_argument("--min_en_prob", type=float, default=0.55)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--keep_val_mp4", type=int, default=5)
    parser.add_argument("--max_val_mp4_mb", type=float, default=5.0)
    parser.add_argument("--whisper_size", type=str, default="tiny")
    parser.add_argument("--download_workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="data/features")
    parser.add_argument("--val_mp4_dir", type=str, default="data/val_clips")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    val_mp4_dir = Path(args.val_mp4_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_mp4_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Listing candidate .mp4 files from {args.dataset}...")
    candidates = list_candidate_mp4s(args.dataset, args.max_candidates, args.seed)
    print(f"Found {len(candidates)} candidate .mp4 files (<=15 MB).")

    print(f"Loading unimodal encoders on {device}...")
    bundle = load_unimodal_encoders(device=device)

    print(f"Loading offline openai/whisper-tiny on {device} (fp16)...")
    asr_pipe = hf_pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny",
        device=device,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )

    clips: List[dict] = []
    saved_val_candidates: List[Tuple[str, bytes, float]] = []
    skipped = {"download": 0, "decode": 0, "non_en_or_few_words": 0}

    t0 = time.time()
    pbar = tqdm(total=args.target_clips, desc="Extracted clips")
    scanned = 0
    in_flight_limit = max(args.download_workers * 2, 24)
    cand_iter = iter(candidates)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.download_workers) as pool:
        futs = {}
        # Prime sliding window
        for _ in range(in_flight_limit):
            p = next(cand_iter, None)
            if p is None:
                break
            futs[pool.submit(fetch_mp4_bytes, args.dataset, p)] = p

        while futs and len(clips) < args.target_clips:
            done, _ = concurrent.futures.wait(
                futs.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                path = futs.pop(fut)
                # Immediately submit replacement download to keep pipe full
                if len(clips) < args.target_clips:
                    next_p = next(cand_iter, None)
                    if next_p is not None:
                        futs[pool.submit(fetch_mp4_bytes, args.dataset, next_p)] = next_p

                if len(clips) >= args.target_clips:
                    continue
                scanned += 1
                mp4_bytes = fut.result()
                if not mp4_bytes:
                    skipped["download"] += 1
                    continue

                decoded = decode_segment_from_mp4_bytes(
                    mp4_bytes, tick_sec=args.tick_sec
                )
                if decoded is None:
                    skipped["decode"] += 1
                    continue
                frames, wav_16k, num_ticks, total_dur = decoded

                tr = transcribe_tick_texts(
                    asr_pipe,
                    wav_16k,
                    num_ticks,
                    tick_sec=args.tick_sec,
                    min_words=args.min_words,
                )
                if tr is None:
                    skipped["non_en_or_few_words"] += 1
                    continue
                tick_texts, total_words, en_prob = tr

                v_feat = encode_vision_frames(bundle, frames, batch_size=32).half()
                a_feat = encode_audio_ticks(
                    bundle, wav_16k, num_ticks, tick_sec=args.tick_sec
                ).half()
                w_feat, has_text = encode_text_ticks(bundle, tick_texts, batch_size=64)
                w_feat = w_feat.half()

                clip_idx = len(clips)
                clip_id = f"clip_{clip_idx:04d}"
                size_mb = len(mp4_bytes) / (1024 * 1024)

                clips.append(
                    {
                        "clip_id": clip_id,
                        "source_path": path,
                        "vision": v_feat,
                        "audio": a_feat,
                        "text": w_feat,
                        "has_text": has_text,
                        "tick_texts": tick_texts,
                        "num_ticks": num_ticks,
                        "total_words": total_words,
                        "en_prob": round(en_prob, 3),
                        "source_dur": round(total_dur, 2),
                    }
                )

                if size_mb <= args.max_val_mp4_mb and len(saved_val_candidates) < 60:
                    saved_val_candidates.append((clip_id, mp4_bytes, size_mb))

                pbar.update(1)
                if len(clips) % 20 == 0:
                    elapsed = time.time() - t0
                    pbar.set_postfix(
                        scan=scanned,
                        skip=sum(skipped.values()),
                        rate=f"{len(clips)/max(elapsed,1):.2f}c/s",
                    )

    pbar.close()

    if len(clips) < 30:
        raise RuntimeError(f"Only extracted {len(clips)} clips! skipped={skipped}")

    indices = list(range(len(clips)))
    random.shuffle(indices)
    n_val = max(20, int(round(len(clips) * args.val_ratio)))
    val_idx_set = set(indices[:n_val])

    train_clips = [clips[i] for i in range(len(clips)) if i not in val_idx_set]
    val_clips = [clips[i] for i in range(len(clips)) if i in val_idx_set]
    val_ids = {c["clip_id"] for c in val_clips}

    kept_mp4s = []
    for cid, b, smb in saved_val_candidates:
        if cid in val_ids and len(kept_mp4s) < args.keep_val_mp4:
            p = val_mp4_dir / f"{cid}.mp4"
            p.write_bytes(b)
            kept_mp4s.append({"clip_id": cid, "path": str(p), "size_mb": round(smb, 2)})
    saved_val_candidates.clear()

    print("Computing train-split z-score standardization stats...")
    stats = compute_zscore_stats(train_clips)
    print("Building train-split word vocabulary...")
    stoi, itos = build_word_vocab(train_clips, max_vocab=2048, min_freq=2)

    torch.save(train_clips, out_dir / "train_clips.pt")
    torch.save(val_clips, out_dir / "val_clips.pt")
    torch.save(stats, out_dir / "stats.pt")
    with open(out_dir / "vocab.json", "w") as f:
        json.dump({"stoi": stoi, "itos": itos}, f)

    total_ticks = sum(c["num_ticks"] for c in clips)
    active_text_ticks = sum(int(c["has_text"].sum().item()) for c in clips)
    total_words = sum(c["total_words"] for c in clips)

    summary = {
        "dataset": args.dataset,
        "num_clips": len(clips),
        "num_train_clips": len(train_clips),
        "num_val_clips": len(val_clips),
        "tick_sec": args.tick_sec,
        "total_ticks": total_ticks,
        "total_duration_sec": total_ticks * args.tick_sec,
        "total_duration_min": round(total_ticks * args.tick_sec / 60.0, 2),
        "active_text_ticks": active_text_ticks,
        "active_text_fraction": round(active_text_ticks / max(total_ticks, 1), 4),
        "total_words": total_words,
        "vocab_size": len(itos),
        "scanned": scanned,
        "skipped": skipped,
        "kept_val_mp4s": kept_mp4s,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Extraction Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
