"""Mimir v2 feature extractor: stream AudioSet mp4s into RAM, extract decoder-aligned latents.

For each 0.5s (2 Hz) tick:
  - Vision: AutoencoderRAE (DINOv2-wReg-base) -> vision_pool [T, 768], vision_grid4 [T, 16, 768]
            (+ full vision_grid16 [T, 768, 16, 16] ONLY for `n_grid16_train` train clips + all val clips)
  - Audio:  kNN-VC WavLM-Large layer-6 (50 Hz) -> audio_pool [T, 1024], audio_frames [T, 25, 1024]
  - Text:   roberta-base per-tick (zero future leakage) -> text [T, 768] + BPE token IDs per tick

Offline Whisper-tiny (PyTorch CUDA fp16) is used strictly for word timestamps & English filtering.
All raw .mp4 bytes are discarded immediately from RAM (except `keep_val_mp4` small val clips).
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
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_url
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, pipeline as hf_pipeline

from mimir.decoders import load_knnvc, load_rae


AUDIO_SAMPLE_RATE = 16000
TEXT_MODEL_ID = "roberta-base"

HALLUCINATION_PHRASES = {
    "you", "thank you", "thanks for watching", "subscribe", "bye",
    "thank you for watching", "please subscribe", "music", "applause",
}


def fetch_mp4_bytes(repo_id: str, filename: str, timeout: int = 20) -> Optional[bytes]:
    try:
        url = hf_hub_url(repo_id, filename=filename, repo_type="dataset")
        req = urllib.request.Request(url, headers={"User-Agent": "mimir-v2/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        return None


def center_crop_256(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side)).resize(
        (256, 256), Image.Resampling.BICUBIC
    )


def decode_segment_from_mp4_bytes(
    mp4_bytes: bytes,
    tick_sec: float = 0.5,
    min_clip_sec: float = 6.0,
    max_clip_sec: float = 10.0,
) -> Optional[Tuple[List[Image.Image], np.ndarray, int, float]]:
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
                    img = center_crop_256(frame.to_image().convert("RGB"))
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
        if rms < 0.005:
            return None

        return frames, wav, num_ticks, dur  # type: ignore[return-value]
    except Exception:
        return None
    finally:
        container.close()


def transcribe_tick_texts(
    asr_pipe,
    wav_16k: np.ndarray,
    num_ticks: int,
    tick_sec: float = 0.5,
    min_words: int = 4,
) -> Optional[Tuple[List[str], int]]:
    try:
        out = asr_pipe(
            wav_16k,
            return_timestamps="word",
            generate_kwargs={"language": "en", "task": "transcribe", "max_new_tokens": 96},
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
        if len(distinct) / max(total_words, 1) < 0.35:
            return None
        return [" ".join(ws) for ws in tick_words], total_words
    except Exception:
        return None


@torch.inference_mode()
def encode_rae_vision(
    rae, frames: List[Image.Image], batch_size: int = 16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode 256x256 RGB frames in [0,1] via AutoencoderRAE.

    Returns:
      v_pool:   [T, 768] float16
      v_grid4:  [T, 16, 768] float16
      v_grid16: [T, 768, 16, 16] float16
    """
    dev = next(rae.parameters()).device
    dt = next(rae.parameters()).dtype
    arrs = [np.asarray(im, dtype=np.float32) / 255.0 for im in frames]
    x_all = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2)  # [T, 3, 256, 256]

    zs = []
    for i in range(0, x_all.shape[0], batch_size):
        xb = x_all[i : i + batch_size].to(device=dev, dtype=dt)
        enc = rae.encode(xb)
        z = enc.latents if hasattr(enc, "latents") else enc[0]  # [B, 768, 16, 16]
        zs.append(z.float().cpu())
    z_all = torch.cat(zs, dim=0)  # [T, 768, 16, 16]
    v_pool = z_all.mean(dim=(2, 3))  # [T, 768]
    v_g4 = F.adaptive_avg_pool2d(z_all, (4, 4)).flatten(2).transpose(1, 2)  # [T, 16, 768]
    return v_pool.half(), v_g4.half(), z_all.half()


@torch.inference_mode()
def encode_wavlm_large_ticks(
    knn_vc, wav_16k: np.ndarray, num_ticks: int, device: str = "cuda"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract WavLM-Large layer-6 features (50 Hz, 1024-d) aligned to exact 25 frames per 0.5s tick.

    Returns:
      a_pool:   [T, 1024] float16
      a_frames: [T, 25, 1024] float16
    """
    target_frames = num_ticks * 25
    # Pad slightly so WavLM conv stride always yields >= target_frames
    pad_wav = np.pad(wav_16k, (0, 640)).astype(np.float32)
    wav_t = torch.from_numpy(pad_wav).to(device).unsqueeze(0)
    feats = knn_vc.get_features(wav_t)  # [F, 1024] on device or cpu
    feats = feats.float().cpu()
    if feats.shape[0] < target_frames:
        feats = F.pad(feats, (0, 0, 0, target_frames - feats.shape[0]))
    else:
        feats = feats[:target_frames]
    a_frames = feats.view(num_ticks, 25, 1024)
    a_pool = a_frames.mean(dim=1)
    return a_pool.half(), a_frames.half()


@torch.inference_mode()
def encode_text_bpe_ticks(
    text_model, tokenizer, tick_texts: List[str], device: str = "cuda", max_bpe: int = 12
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    """Encode per-tick transcript strings with RoBERTa-base (zero future leakage).

    Returns:
      w_feat:   [T, 768] float16
      has_text: [T] bool
      bpe_ids:  List[List[int]] (exact RoBERTa BPE IDs per tick, <= max_bpe, empty if silent)
    """
    T = len(tick_texts)
    feats = torch.zeros(T, 768, dtype=torch.float32)
    has_text = torch.zeros(T, dtype=torch.bool)
    bpe_ids: List[List[int]] = [[] for _ in range(T)]

    active = [i for i, s in enumerate(tick_texts) if s.strip()]
    if not active:
        return feats.half(), has_text, bpe_ids

    txts = [tick_texts[i].strip() for i in active]
    enc = tokenizer(txts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)
    out = text_model(input_ids=input_ids, attention_mask=attn_mask)
    hidden = out.last_hidden_state.float()

    pool_mask = attn_mask.clone().bool()
    pool_mask[:, 0] = False
    lengths = attn_mask.sum(dim=1)
    for b in range(pool_mask.shape[0]):
        eos_pos = int(lengths[b].item()) - 1
        if eos_pos > 0:
            pool_mask[b, eos_pos] = False
        if not pool_mask[b].any():
            pool_mask[b, 0] = True
        # Store clean BPE IDs excluding <s> and </s>/<pad>
        raw_ids = enc["input_ids"][b, 1:eos_pos].tolist()
        bpe_ids[active[b]] = raw_ids[:max_bpe]

    mf = pool_mask.unsqueeze(-1).float()
    pooled = (hidden * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
    pooled = pooled.cpu()
    for j, orig_i in enumerate(active):
        feats[orig_i] = pooled[j]
        has_text[orig_i] = True

    return feats.half(), has_text, bpe_ids


def list_candidate_mp4s(
    repo_id: str, max_candidates: int, max_mb: float, seed: int
) -> List[str]:
    api = HfApi()
    top = list(
        api.list_repo_tree(repo_id, path_in_repo="balanced_train_segments", repo_type="dataset")
    )
    folders = [it.path for it in top if it.path.count("/") == 1]
    random.Random(seed).shuffle(folders)
    max_bytes = int(max_mb * 1024 * 1024)
    paths: List[str] = []
    for folder in folders:
        items = list(api.list_repo_tree(repo_id, path_in_repo=folder, repo_type="dataset"))
        mp4s = [
            it.path
            for it in items
            if it.path.endswith(".mp4") and (getattr(it, "size", 0) or 0) <= max_bytes
        ]
        paths.extend(mp4s)
        if len(paths) >= max_candidates:
            break
    random.Random(seed + 1).shuffle(paths)
    return paths[:max_candidates]


def compute_v2_stats(train_clips: List[dict]) -> dict:
    v_all = torch.cat([c["vision_pool"].float() for c in train_clips], dim=0)
    vg4_all = torch.cat([c["vision_grid4"].float() for c in train_clips], dim=0)
    a_all = torch.cat([c["audio_pool"].float() for c in train_clips], dim=0)
    w_list = [c["text"][c["has_text"]].float() for c in train_clips if c["has_text"].any()]
    w_all = torch.cat(w_list, dim=0)

    # For audio_frames, compute mean/std over frame dim using subsample to keep RAM tiny
    af_sub = torch.cat(
        [c["audio_frames"].float().reshape(-1, 1024) for c in train_clips[::4]], dim=0
    )

    def _s(x: torch.Tensor):
        return x.mean(dim=0), x.std(dim=0, unbiased=False).clamp(min=1e-4)

    vm, vs = _s(v_all)
    vg4m, vg4s = _s(vg4_all.reshape(-1, 768))
    am, ast = _s(a_all)
    afm, afs = _s(af_sub)
    wm, ws = _s(w_all)

    return {
        "vision_mean": vm,
        "vision_std": vs,
        "vision_grid4_mean": vg4m,
        "vision_grid4_std": vg4s,
        "audio_mean": am,
        "audio_std": ast,
        "audio_frames_mean": afm,
        "audio_frames_std": afs,
        "text_mean": wm,
        "text_std": ws,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="chikuwa-AI/AudioSet_balanced_video")
    parser.add_argument("--target_clips", type=int, default=1400)
    parser.add_argument("--max_candidates", type=int, default=5500)
    parser.add_argument("--max_mp4_mb", type=float, default=6.0)
    parser.add_argument("--tick_sec", type=float, default=0.5)
    parser.add_argument("--min_words", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.06)
    parser.add_argument("--n_grid16_train", type=int, default=120)
    parser.add_argument("--keep_val_mp4", type=int, default=8)
    parser.add_argument("--download_workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out_dir", type=str, default="data/features_v2")
    parser.add_argument("--val_mp4_dir", type=str, default="data/val_clips_v2")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    val_mp4_dir = Path(args.val_mp4_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_mp4_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    print(f"Listing candidate .mp4s (<= {args.max_mp4_mb} MB) from {args.dataset}...")
    candidates = list_candidate_mp4s(args.dataset, args.max_candidates, args.max_mp4_mb, args.seed)
    print(f"Found {len(candidates)} candidate .mp4s.")

    print("Loading frozen RAE, kNN-VC WavLM-Large, RoBERTa-base, and offline Whisper-tiny...")
    rae = load_rae(device=device, dtype=torch.bfloat16)
    knn_vc = load_knnvc(device=device)
    text_tok = AutoTokenizer.from_pretrained(TEXT_MODEL_ID)
    text_model = AutoModel.from_pretrained(TEXT_MODEL_ID, dtype=torch.float16).to(device).eval()
    for p in text_model.parameters():
        p.requires_grad_(False)
    asr_pipe = hf_pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny",
        device=device,
        dtype=torch.float16,
    )
    print(f"All models loaded. VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    clips: List[dict] = []
    # Keep grid16 temporarily for all val candidates and first n_grid16_train train clips
    grid16_map: Dict[str, torch.Tensor] = {}
    val_mp4_candidates: List[Tuple[str, bytes, float]] = []
    skipped = {"download": 0, "decode": 0, "whisper": 0}

    t0 = time.time()
    pbar = tqdm(total=args.target_clips, desc="Mimir v2 clips")
    scanned = 0
    in_flight = max(args.download_workers * 2, 32)
    cand_iter = iter(candidates)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.download_workers) as pool:
        futs = {}
        for _ in range(in_flight):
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
                if len(clips) < args.target_clips:
                    np_ = next(cand_iter, None)
                    if np_ is not None:
                        futs[pool.submit(fetch_mp4_bytes, args.dataset, np_)] = np_
                if len(clips) >= args.target_clips:
                    continue

                scanned += 1
                mp4_bytes = fut.result()
                if not mp4_bytes:
                    skipped["download"] += 1
                    continue

                decoded = decode_segment_from_mp4_bytes(mp4_bytes, tick_sec=args.tick_sec)
                if decoded is None:
                    skipped["decode"] += 1
                    continue
                frames, wav_16k, num_ticks, total_dur = decoded

                tr = transcribe_tick_texts(
                    asr_pipe, wav_16k, num_ticks, tick_sec=args.tick_sec, min_words=args.min_words
                )
                if tr is None:
                    skipped["whisper"] += 1
                    continue
                tick_texts, total_words = tr

                v_pool, v_g4, v_g16 = encode_rae_vision(rae, frames, batch_size=20)
                a_pool, a_frames = encode_wavlm_large_ticks(knn_vc, wav_16k, num_ticks, device=device)
                w_feat, has_text, bpe_ids = encode_text_bpe_ticks(text_model, text_tok, tick_texts, device=device)

                cid = f"v2_{len(clips):04d}"
                size_mb = len(mp4_bytes) / (1024 * 1024)

                # Store grid16 for first ~220 clips (covers n_grid16_train + val comfortably if we pick val from tail or first 220!)
                # Even cleaner: assign split deterministically on the fly with prob val_ratio!
                is_val = (random.random() < args.val_ratio) and (sum(1 for c in clips if c["is_val"]) < max(60, int(args.target_clips * args.val_ratio) + 10))
                if is_val or len(grid16_map) < args.n_grid16_train + 60:
                    if is_val:
                        grid16_map[cid] = v_g16
                    elif sum(1 for k, c in [(c["clip_id"], c) for c in clips] if (not c["is_val"]) and (k in grid16_map)) < args.n_grid16_train:
                        grid16_map[cid] = v_g16

                clips.append(
                    {
                        "clip_id": cid,
                        "source_path": path,
                        "is_val": is_val,
                        "vision_pool": v_pool,
                        "vision_grid4": v_g4,
                        "audio_pool": a_pool,
                        "audio_frames": a_frames,
                        "text": w_feat,
                        "has_text": has_text,
                        "bpe_ids": bpe_ids,
                        "tick_texts": tick_texts,
                        "num_ticks": num_ticks,
                        "total_words": total_words,
                        "source_dur": round(total_dur, 2),
                    }
                )

                if is_val and len(val_mp4_candidates) < args.keep_val_mp4 and size_mb <= 4.0:
                    val_mp4_candidates.append((cid, mp4_bytes, size_mb))

                pbar.update(1)
                if len(clips) % 50 == 0:
                    el = time.time() - t0
                    pbar.set_postfix(
                        scan=scanned,
                        skip=sum(skipped.values()),
                        rate=f"{len(clips)/max(el,1):.2f}c/s",
                    )

    pbar.close()

    train_clips = [c for c in clips if not c["is_val"]]
    val_clips = [c for c in clips if c["is_val"]]

    # Save small validation mp4s
    kept_mp4s = []
    for cid, b, smb in val_mp4_candidates:
        p = val_mp4_dir / f"{cid}.mp4"
        p.write_bytes(b)
        kept_mp4s.append({"clip_id": cid, "path": str(p), "size_mb": round(smb, 2)})
    val_mp4_candidates.clear()

    # Split grid16 into train (for upsampler) and val (for exact GT RAE decoding)
    g16_train = {c["clip_id"]: grid16_map[c["clip_id"]] for c in train_clips if c["clip_id"] in grid16_map}
    g16_val = {c["clip_id"]: grid16_map[c["clip_id"]] for c in val_clips if c["clip_id"] in grid16_map}

    print("Computing train-split z-score stats...")
    stats = compute_v2_stats(train_clips)

    print("Saving cached tensors...")
    torch.save(train_clips, out_dir / "train_clips.pt")
    torch.save(val_clips, out_dir / "val_clips.pt")
    torch.save(stats, out_dir / "stats.pt")
    torch.save(g16_train, out_dir / "rae_grid16_train.pt")
    torch.save(g16_val, out_dir / "rae_grid16_val.pt")

    total_ticks = sum(c["num_ticks"] for c in clips)
    active_ticks = sum(int(c["has_text"].sum().item()) for c in clips)
    total_words = sum(c["total_words"] for c in clips)
    summary = {
        "dataset": args.dataset,
        "num_clips": len(clips),
        "num_train_clips": len(train_clips),
        "num_val_clips": len(val_clips),
        "n_grid16_train": len(g16_train),
        "n_grid16_val": len(g16_val),
        "total_ticks": total_ticks,
        "total_duration_min": round(total_ticks * args.tick_sec / 60.0, 2),
        "active_text_ticks": active_ticks,
        "active_text_fraction": round(active_ticks / max(total_ticks, 1), 4),
        "total_words": total_words,
        "scanned": scanned,
        "skipped": skipped,
        "kept_val_mp4s": kept_mp4s,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== Mimir v2 Extraction Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
