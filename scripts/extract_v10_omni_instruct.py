#!/usr/bin/env python3
"""Phase 6: Unified Full-Duplex Omni-Instruction Extractor for Mimir v10.

Extracts 4 public, ungated HF instruction datasets into Mimir's native 2 Hz Full-Duplex
schema (`v_2x2`, `a_sub4`, `bpe_ids`, `has_text`, `bpe_ids_B`, `has_text_B`, `turn_labels`,
`_labels_remapped=True`) with ZERO architecture changes:

  1. VLM (V -> W, zero ffmpeg!): HuggingFaceM4/FineVision (natural-scene configs,
     filtered by visual_dependency >= 4 so text prior cannot cheat!)
  2. Spoken Q&A (A -> W): gpt-omni/VoiceAssistant-400K (HOLD while user speaks ->
     YIELD at end of speech -> streams <ASST> answer; drops user transcript 80% of time!)
  3. Non-Speech Audio (A -> W): OpenSound/AudioCaps ("What do you hear?" -> caption)
  4. Concise Chat (W, CPU-only!): HuggingFaceTB/smol-smoltalk (built for 135M-360M models)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model_v10_duplex import TURN_HOLD, TURN_LISTEN, TURN_YIELD

AUDIO_SR = 16000
MAX_TOKS_PER_TICK = 12
FINEVISION_NATURAL_CONFIGS = [
    "LLaVA_Instruct_150K",
    "sharegpt4v(coco)",
    "sharegpt4v(llava)",
    "coco_colors",
    "a_okvqa",
]
AUDIOCAPS_PROMPTS = [
    "What do you hear?",
    "Describe the sound in this clip.",
    "What is making this sound?",
    "Listen carefully and describe the audio.",
]


def chunk_tokens(ids: List[int], max_per_tick: int = MAX_TOKS_PER_TICK, max_ticks: int = 8) -> List[List[int]]:
    if not ids:
        return [[]]
    chunks = [ids[i : i + max_per_tick] for i in range(0, len(ids), max_per_tick)]
    return chunks[:max_ticks]


def save_shard(out_dir: Path, prefix: str, shard_idx: int, recs: List[dict]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{prefix}_s{shard_idx:04d}.pt"
    torch.save(recs, p)
    print(f"  [SAVED] {p.name} ({len(recs)} clips)", flush=True)
    return p


@torch.inference_mode()
def encode_images_2x2(v_proc, v_mod, images: List[Image.Image], device: torch.device) -> torch.Tensor:
    """Return [B, 4, 768] fp16 DINOv2 2x2 pooled patches (exact match to pretraining)."""
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    inp = v_proc(images=images, return_tensors="pt")
    pv = inp["pixel_values"].to(device, dtype=dtype)
    out = v_mod(pixel_values=pv).last_hidden_state.float()
    patches = out[:, 5:, :]  # drop CLS + 4 registers -> [B, 256, 768]
    B, N, D = patches.shape
    side = int(round(N ** 0.5))
    grid = patches.view(B, side, side, D).permute(0, 3, 1, 2)
    g2 = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)
    return g2.cpu().half()


@torch.inference_mode()
def encode_audio_sub4(a_proc, a_mod, wav: np.ndarray, num_ticks: int, device: torch.device) -> torch.Tensor:
    """Return [T, 4, 768] fp16 WavLM layer-12 4x125ms chunks (exact match to pretraining)."""
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    target_len = int(round(num_ticks * 0.5 * AUDIO_SR))
    w = np.asarray(wav, dtype=np.float32)
    if w.ndim > 1:
        w = w.mean(axis=-1)
    w = np.pad(w, (0, max(0, target_len - len(w))))[:target_len]
    inp = a_proc(w, sampling_rate=AUDIO_SR, return_tensors="pt", padding=False)
    hidden = a_mod(input_values=inp["input_values"].to(device, dtype=dtype)).last_hidden_state[0].float().cpu()
    F_tot = hidden.shape[0]
    sub_tot = num_ticks * 4
    subs = []
    for s in range(sub_tot):
        st = max(0, min(int(round(s / sub_tot * F_tot)), F_tot - 1))
        en = max(st + 1, min(int(round((s + 1) / sub_tot * F_tot)), F_tot))
        subs.append(hidden[st:en].mean(dim=0))
    return torch.stack(subs, dim=0).view(num_ticks, 4, 768).half()


def extract_finevision(
    out_dir: Path,
    tok,
    v_proc,
    v_mod,
    device: torch.device,
    target_clips: int = 80000,
    shard_size: int = 2000,
    min_vis_dep: int = 4,
    img_batch: int = 64,
):
    print(f"\n=== [VLM] FineVision (target={target_clips}, min_visual_dep>={min_vis_dep}) ===", flush=True)
    per_cfg = max(1, target_clips // len(FINEVISION_NATURAL_CONFIGS))
    buf_imgs: List[Image.Image] = []
    buf_qa: List[Tuple[str, str]] = []
    recs: List[dict] = []
    shard_idx = 0
    total = 0
    t0 = time.time()

    def flush_batch():
        nonlocal shard_idx, total
        if not buf_imgs:
            return
        v_batch = encode_images_2x2(v_proc, v_mod, buf_imgs, device)  # [B, 4, 768]
        for idx, (u_txt, a_txt) in enumerate(buf_qa):
            u_ids = tok.encode(u_txt.strip(), add_special_tokens=False)[:24]
            a_ids = tok.encode(a_txt.strip(), add_special_tokens=False)[:96]
            if not a_ids:
                continue
            u_chunks = chunk_tokens(u_ids, MAX_TOKS_PER_TICK, max_ticks=2)
            a_chunks = chunk_tokens(a_ids, MAX_TOKS_PER_TICK, max_ticks=8)
            # Build full-duplex timeline: user prompt ticks (HOLD -> YIELD on last) + assistant continuation ticks
            bpe_u, bpe_b, labels = [], [], []
            for ui, uc in enumerate(u_chunks):
                is_last_u = ui == len(u_chunks) - 1
                bpe_u.append(uc)
                bpe_b.append(a_chunks[0] if is_last_u else [])
                labels.append(TURN_YIELD if is_last_u else TURN_HOLD)
            for ac in a_chunks[1:]:
                bpe_u.append([])
                bpe_b.append(ac)
                labels.append(TURN_YIELD)
            T = len(bpe_u)
            v_rep = v_batch[idx : idx + 1].expand(T, 4, 768).clone()
            recs.append(
                {
                    "num_ticks": T,
                    "v_2x2": v_rep,
                    "a_sub4": None,
                    "bpe_ids": bpe_u,
                    "has_text": torch.tensor([len(x) > 0 for x in bpe_u], dtype=torch.bool),
                    "bpe_ids_B": bpe_b,
                    "has_text_B": torch.tensor([len(x) > 0 for x in bpe_b], dtype=torch.bool),
                    "turn_labels": torch.tensor(labels, dtype=torch.long),
                    "_labels_remapped": True,
                    "source": "omni_finevision",
                }
            )
            total += 1
            if len(recs) >= shard_size:
                save_shard(out_dir, "omni_vlm_finevision", shard_idx, recs)
                recs.clear()
                shard_idx += 1
        buf_imgs.clear()
        buf_qa.clear()

    for cfg in FINEVISION_NATURAL_CONFIGS:
        if total >= target_clips:
            break
        print(f"  Streaming FineVision/{cfg} (goal +{per_cfg})...", flush=True)
        try:
            ds = load_dataset("HuggingFaceM4/FineVision", cfg, split="train", streaming=True)
        except Exception as e:
            print(f"  [WARN] Skip {cfg}: {e}", flush=True)
            continue
        cfg_got = 0
        scanned = 0
        max_scan = max(200, per_cfg * 15)
        for row in ds:
            if cfg_got >= per_cfg or total >= target_clips or scanned >= max_scan:
                break
            scanned += 1
            imgs = row.get("images") or []
            txts = row.get("texts") or []
            vdeps = row.get("visual_dependency_ratings") or []
            if not imgs or not txts:
                continue
            img = imgs[0]
            if not isinstance(img, Image.Image):
                continue
            img_rgb = img.convert("RGB")
            # Pick first turn with high visual dependency (strictly anti-text-prior!)
            chosen = None
            for ti, turn in enumerate(txts):
                dep = vdeps[ti] if ti < len(vdeps) else 5
                u = (turn.get("user") or "").strip()
                a = (turn.get("assistant") or "").strip()
                if dep >= min_vis_dep and u and a:
                    chosen = (u, a)
                    break
            if chosen is None:
                continue
            buf_imgs.append(img_rgb)
            buf_qa.append(chosen)
            cfg_got += 1
            if len(buf_imgs) >= img_batch:
                flush_batch()
                if total % 10000 < img_batch:
                    print(f"  [VLM] {total}/{target_clips} clips ({time.time()-t0:.1f}s)", flush=True)
        flush_batch()
    if recs:
        save_shard(out_dir, "omni_vlm_finevision", shard_idx, recs)
    print(f"  [VLM DONE] {total} clips in {time.time()-t0:.1f}s", flush=True)


def decode_audio_dict(obj: Optional[dict], target_sr: int = AUDIO_SR) -> Optional[np.ndarray]:
    """Decode HF Audio(decode=False) bytes without torchcodec dependency."""
    if not obj:
        return None
    if obj.get("array") is not None:
        wav = np.asarray(obj["array"], dtype=np.float32)
        sr = int(obj.get("sampling_rate") or target_sr)
    else:
        raw = obj.get("bytes")
        path = obj.get("path")
        if raw is None and path:
            raw = Path(path).read_bytes()
        if not raw:
            return None
        try:
            import soundfile as sf
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        except Exception:
            import av
            with av.open(io.BytesIO(raw)) as container:
                stream = container.streams.audio[0]
                sr = int(stream.rate or target_sr)
                chunks = [f.to_ndarray().astype(np.float32) for f in container.decode(stream)]
                if not chunks:
                    return None
                arr = np.concatenate(chunks, axis=-1)
                wav = arr.mean(axis=0) if arr.ndim > 1 else arr
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != target_sr and len(wav) > 0:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav.astype(np.float32)


def extract_voiceassistant(
    out_dir: Path,
    tok,
    a_proc,
    a_mod,
    device: torch.device,
    target_clips: int = 40000,
    shard_size: int = 2000,
    drop_usr_text_prob: float = 0.80,
):
    print(f"\n=== [ALM] VoiceAssistant-400K (target={target_clips}, drop_usr_text={drop_usr_text_prob}) ===", flush=True)
    rng = random.Random(101)
    ds = load_dataset("gpt-omni/VoiceAssistant-400K", split="train", streaming=True)
    ds = ds.cast_column("question_audio", Audio(decode=False))
    recs: List[dict] = []
    shard_idx = 0
    total = 0
    t0 = time.time()

    for row in ds:
        if total >= target_clips:
            break
        if (row.get("split_name") or "").lower() == "identity":
            continue
        ans = (row.get("answer") or "").strip()
        q_txt = (row.get("question") or "").strip()
        wav = decode_audio_dict(row.get("question_audio"), AUDIO_SR)
        if not ans or wav is None or len(ans) > 500:
            continue
        dur = len(wav) / float(AUDIO_SR)
        if dur < 0.4 or dur > 14.0:
            continue
        T_q = max(1, min(28, int(round(dur / 0.5))))
        a_ids = tok.encode(ans, add_special_tokens=False)[:96]
        if not a_ids:
            continue
        a_chunks = chunk_tokens(a_ids, MAX_TOKS_PER_TICK, max_ticks=8)
        T_tot = T_q + max(0, len(a_chunks) - 1)
        if T_tot > 40:
            continue
        # Pad silence after user finishes speaking while assistant streams response
        a_sub4 = encode_audio_sub4(a_proc, a_mod, wav, T_tot, device)

        keep_usr = rng.random() >= drop_usr_text_prob and bool(q_txt)
        bpe_u = [[] for _ in range(T_tot)]
        if keep_usr:
            q_words = q_txt.split()
            for wi, w in enumerate(q_words):
                ti = min(T_q - 1, int(wi * T_q / max(1, len(q_words))))
                bpe_u[ti].extend(tok.encode((" " if bpe_u[ti] else "") + w, add_special_tokens=False)[:6])
        bpe_b = [[] for _ in range(T_tot)]
        labels = [TURN_HOLD] * (T_q - 1) + [TURN_YIELD] * (T_tot - T_q + 1)
        for ci, ac in enumerate(a_chunks):
            bpe_b[T_q - 1 + ci] = ac

        recs.append(
            {
                "num_ticks": T_tot,
                "v_2x2": None,
                "a_sub4": a_sub4,
                "bpe_ids": bpe_u,
                "has_text": torch.tensor([len(x) > 0 for x in bpe_u], dtype=torch.bool),
                "bpe_ids_B": bpe_b,
                "has_text_B": torch.tensor([len(x) > 0 for x in bpe_b], dtype=torch.bool),
                "turn_labels": torch.tensor(labels, dtype=torch.long),
                "_labels_remapped": True,
                "source": "omni_voiceassistant",
            }
        )
        total += 1
        if len(recs) >= shard_size:
            save_shard(out_dir, "omni_alm_voiceassist", shard_idx, recs)
            recs.clear()
            shard_idx += 1
            print(f"  [ALM] {total}/{target_clips} clips ({time.time()-t0:.1f}s)", flush=True)
    if recs:
        save_shard(out_dir, "omni_alm_voiceassist", shard_idx, recs)
    print(f"  [ALM DONE] {total} clips in {time.time()-t0:.1f}s", flush=True)


def extract_audiocaps(
    out_dir: Path,
    tok,
    a_proc,
    a_mod,
    device: torch.device,
    target_clips: int = 15000,
    shard_size: int = 2000,
):
    print(f"\n=== [AUDIOCAPS] OpenSound/AudioCaps (target={target_clips}) ===", flush=True)
    rng = random.Random(202)
    ds = load_dataset("OpenSound/AudioCaps", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    recs: List[dict] = []
    shard_idx = 0
    total = 0
    t0 = time.time()

    for row in ds:
        if total >= target_clips:
            break
        cap = (row.get("caption") or "").strip()
        wav = decode_audio_dict(row.get("audio"), AUDIO_SR)
        if not cap or wav is None:
            continue
        dur = len(wav) / float(AUDIO_SR)
        if dur < 1.0 or dur > 12.0:
            continue
        T_a = max(2, min(20, int(round(dur / 0.5))))
        a_ids = tok.encode(cap, add_special_tokens=False)[:48]
        a_chunks = chunk_tokens(a_ids, MAX_TOKS_PER_TICK, max_ticks=4)
        T_tot = T_a + max(0, len(a_chunks) - 1)
        a_sub4 = encode_audio_sub4(a_proc, a_mod, wav, T_tot, device)

        bpe_u = [[] for _ in range(T_tot)]
        bpe_u[T_a - 1] = tok.encode(rng.choice(AUDIOCAPS_PROMPTS), add_special_tokens=False)[:MAX_TOKS_PER_TICK]
        bpe_b = [[] for _ in range(T_tot)]
        for ci, ac in enumerate(a_chunks):
            bpe_b[T_a - 1 + ci] = ac
        labels = [TURN_LISTEN] * (T_a - 1) + [TURN_YIELD] * (T_tot - T_a + 1)

        recs.append(
            {
                "num_ticks": T_tot,
                "v_2x2": None,
                "a_sub4": a_sub4,
                "bpe_ids": bpe_u,
                "has_text": torch.tensor([len(x) > 0 for x in bpe_u], dtype=torch.bool),
                "bpe_ids_B": bpe_b,
                "has_text_B": torch.tensor([len(x) > 0 for x in bpe_b], dtype=torch.bool),
                "turn_labels": torch.tensor(labels, dtype=torch.long),
                "_labels_remapped": True,
                "source": "omni_audiocaps",
            }
        )
        total += 1
        if len(recs) >= shard_size:
            save_shard(out_dir, "omni_alm_audiocaps", shard_idx, recs)
            recs.clear()
            shard_idx += 1
            print(f"  [AUDIOCAPS] {total}/{target_clips} clips ({time.time()-t0:.1f}s)", flush=True)
    if recs:
        save_shard(out_dir, "omni_alm_audiocaps", shard_idx, recs)
    print(f"  [AUDIOCAPS DONE] {total} clips in {time.time()-t0:.1f}s", flush=True)


def extract_smoltalk(
    out_dir: Path,
    tok,
    target_clips: int = 50000,
    shard_size: int = 5000,
):
    print(f"\n=== [SLM] HuggingFaceTB/smol-smoltalk (target={target_clips}, CPU-only!) ===", flush=True)
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    recs: List[dict] = []
    shard_idx = 0
    total = 0
    t0 = time.time()

    for row in ds:
        if total >= target_clips:
            break
        msgs = row.get("messages") or []
        bpe_u, bpe_b, labels = [], [], []
        i = 0
        while i + 1 < len(msgs) and len(bpe_u) < 36:
            if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                u_ids = tok.encode((msgs[i].get("content") or "").strip(), add_special_tokens=False)[:36]
                a_ids = tok.encode((msgs[i + 1].get("content") or "").strip(), add_special_tokens=False)[:96]
                if u_ids and a_ids:
                    u_ch = chunk_tokens(u_ids, MAX_TOKS_PER_TICK, max_ticks=3)
                    a_ch = chunk_tokens(a_ids, MAX_TOKS_PER_TICK, max_ticks=8)
                    for ui, uc in enumerate(u_ch):
                        is_last = ui == len(u_ch) - 1
                        bpe_u.append(uc)
                        bpe_b.append(a_ch[0] if is_last else [])
                        labels.append(TURN_YIELD if is_last else TURN_HOLD)
                    for ac in a_ch[1:]:
                        bpe_u.append([])
                        bpe_b.append(ac)
                        labels.append(TURN_YIELD)
                i += 2
            else:
                i += 1
        if not bpe_u or len(bpe_u) > 48:
            continue
        T = len(bpe_u)
        recs.append(
            {
                "num_ticks": T,
                "v_2x2": None,
                "a_sub4": None,
                "bpe_ids": bpe_u,
                "has_text": torch.tensor([len(x) > 0 for x in bpe_u], dtype=torch.bool),
                "bpe_ids_B": bpe_b,
                "has_text_B": torch.tensor([len(x) > 0 for x in bpe_b], dtype=torch.bool),
                "turn_labels": torch.tensor(labels, dtype=torch.long),
                "_labels_remapped": True,
                "source": "omni_smoltalk",
            }
        )
        total += 1
        if len(recs) >= shard_size:
            save_shard(out_dir, "omni_slm_smoltalk", shard_idx, recs)
            recs.clear()
            shard_idx += 1
            print(f"  [SLM] {total}/{target_clips} clips ({time.time()-t0:.1f}s)", flush=True)
    if recs:
        save_shard(out_dir, "omni_slm_smoltalk", shard_idx, recs)
    print(f"  [SLM DONE] {total} clips in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="data/sft_omni_instruct_2hz")
    ap.add_argument("--n-vlm", type=int, default=80000, help="FineVision clips (visual_dependency>=4)")
    ap.add_argument("--n-alm", type=int, default=40000, help="VoiceAssistant-400K spoken Q&A clips")
    ap.add_argument("--n-audiocaps", type=int, default=15000, help="AudioCaps non-speech audio clips")
    ap.add_argument("--n-slm", type=int, default=50000, help="smol-smoltalk concise chat clips")
    ap.add_argument("--only", type=str, default="all", choices=["all", "vlm", "alm", "audiocaps", "slm"])
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.n_vlm = 8
        args.n_alm = 4
        args.n_audiocaps = 4
        args.n_slm = 8

    out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained("roberta-base")

    if args.only in ("all", "slm") and args.n_slm > 0:
        extract_smoltalk(out_dir, tok, target_clips=args.n_slm, shard_size=min(5000, max(4, args.n_slm)))

    if args.only in ("all", "vlm") and args.n_vlm > 0:
        v_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-with-registers-base")
        v_mod = AutoModel.from_pretrained("facebook/dinov2-with-registers-base", torch_dtype=dtype).to(device).eval()
        extract_finevision(out_dir, tok, v_proc, v_mod, device, target_clips=args.n_vlm, shard_size=min(2000, max(4, args.n_vlm)))
        del v_mod
        torch.cuda.empty_cache()

    if args.only in ("all", "alm", "audiocaps") and (args.n_alm > 0 or args.n_audiocaps > 0):
        a_proc = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
        a_mod = AutoModel.from_pretrained("microsoft/wavlm-base-plus", torch_dtype=dtype).to(device).eval()
        if args.only in ("all", "alm") and args.n_alm > 0:
            extract_voiceassistant(out_dir, tok, a_proc, a_mod, device, target_clips=args.n_alm, shard_size=min(2000, max(4, args.n_alm)))
        if args.only in ("all", "audiocaps") and args.n_audiocaps > 0:
            extract_audiocaps(out_dir, tok, a_proc, a_mod, device, target_clips=args.n_audiocaps, shard_size=min(2000, max(4, args.n_audiocaps)))
        del a_mod
        torch.cuda.empty_cache()

    print("\n[EXTRACT OMNI INSTRUCT COMPLETE]", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
