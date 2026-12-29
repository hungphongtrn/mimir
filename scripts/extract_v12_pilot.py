#!/usr/bin/env python3
"""Mimir v12 Small-Pilot Extractor: 4x4 Vision (DINOv2 L6+L12) + 8Hz Audio (WavLM L6+L12).

Extracts strictly zero-overlap train & held-out RealTalk clips with BOTH:
  - 4x4 Vision (`v_4x4`: [T, 16, 768] L12, `v_4x4_l6`: [T, 16, 768] L6) AND
    2x2 Vision (`v_2x2`: [T, 4, 768] exact 2x2 pool of v_4x4 for apples-to-apples A/B!)
  - 8Hz Audio (`a_sub4`: [T, 4, 768] L12, `a_l6`: [T, 4, 768] L6 speaker-invariant prosody!)

Supports --tar-name so multiple GPUs can extract different RealTalk tarballs in parallel!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor

VISION_MODEL_ID = "facebook/dinov2-with-registers-base"
AUDIO_MODEL_ID = "microsoft/wavlm-base-plus"
AUDIO_SR = 16000
MAX_TOKS_PER_TICK = 12
TURN_LISTEN = 0
TURN_HOLD = 1
TURN_BACKCHANNEL = 2
TURN_YIELD = 3


def decode_media_ffmpeg(vid_path: Path, aud_path: Optional[Path], fps: int = 2, size: int = 224) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    try:
        cmd_v = [
            "ffmpeg", "-v", "error", "-i", str(vid_path),
            "-vf", f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        raw_v = subprocess.check_output(cmd_v, timeout=60)
        n_f = len(raw_v) // (size * size * 3)
        if n_f < 4:
            return None, None
        frames = np.frombuffer(raw_v[: n_f * size * size * 3], dtype=np.uint8).reshape(n_f, size, size, 3)

        src_a = str(aud_path) if (aud_path is not None and aud_path.exists()) else str(vid_path)
        cmd_a = [
            "ffmpeg", "-v", "error", "-i", src_a,
            "-ac", "1", "-ar", str(AUDIO_SR), "-f", "f32le", "-",
        ]
        raw_a = subprocess.check_output(cmd_a, timeout=60)
        wav = np.frombuffer(raw_a, dtype=np.float32).copy()
        if len(wav) < AUDIO_SR * 2:
            return None, None
        return frames, wav
    except Exception:
        return None, None


@torch.inference_mode()
def encode_video_4x4_l6_l12(v_proc, v_mod, frames: np.ndarray, device: torch.device, bs: int = 64):
    """Returns (v_4x4_l12 [T,16,768], v_4x4_l6 [T,16,768], v_2x2_l12 [T,4,768]) in fp16."""
    out_4_12, out_4_6, out_2_12 = [], [], []
    T = frames.shape[0]
    for i in range(0, T, bs):
        imgs = [Image.fromarray(frames[j]) for j in range(i, min(T, i + bs))]
        inp = v_proc(images=imgs, return_tensors="pt")
        out = v_mod(pixel_values=inp.pixel_values.to(device, dtype=v_mod.dtype), output_hidden_states=True)
        p12 = out.hidden_states[12][:, 5:, :].float().cpu()  # [B, 256, 768]
        p6 = out.hidden_states[6][:, 5:, :].float().cpu()
        B, N, D = p12.shape
        g = int(round(N ** 0.5))
        g12 = p12[:, : g * g, :].reshape(B, g, g, D).permute(0, 3, 1, 2)  # [B, 768, 16, 16]
        g6 = p6[:, : g * g, :].reshape(B, g, g, D).permute(0, 3, 1, 2)
        p4_12 = F.adaptive_avg_pool2d(g12, (4, 4)).permute(0, 2, 3, 1).reshape(B, 16, D).to(torch.float16)
        p4_6 = F.adaptive_avg_pool2d(g6, (4, 4)).permute(0, 2, 3, 1).reshape(B, 16, D).to(torch.float16)
        p2_12 = F.adaptive_avg_pool2d(g12, (2, 2)).permute(0, 2, 3, 1).reshape(B, 4, D).to(torch.float16)
        out_4_12.append(p4_12); out_4_6.append(p4_6); out_2_12.append(p2_12)
    return torch.cat(out_4_12, 0), torch.cat(out_4_6, 0), torch.cat(out_2_12, 0)


@torch.inference_mode()
def encode_audio_l6_l12(a_proc, a_mod, wav: np.ndarray, T_tot: int, device: torch.device, chunk_ticks: int = 40):
    """Returns (a_l12 [T,4,768], a_l6 [T,4,768]) in fp16."""
    ticks_12, ticks_6 = [], []
    step_samples = int(0.5 * AUDIO_SR)
    for t0 in range(0, T_tot, chunk_ticks):
        t1 = min(T_tot, t0 + chunk_ticks)
        seg_w = wav[t0 * step_samples : t1 * step_samples]
        if len(seg_w) < 800:
            break
        inp = a_proc(seg_w, sampling_rate=AUDIO_SR, return_tensors="pt")
        out = a_mod(inp.input_values.to(device, dtype=a_mod.dtype), output_hidden_states=True)
        h12 = out.hidden_states[12][0].float().cpu()
        h6 = out.hidden_states[6][0].float().cpu()
        n_t = t1 - t0
        for dt in range(n_t):
            s0, s1 = dt * 25, (dt + 1) * 25
            for h_src, dst in [(h12, ticks_12), (h6, ticks_6)]:
                sub = h_src[s0:s1]
                if sub.shape[0] == 0:
                    dst.append(torch.zeros(4, 768, dtype=torch.float16))
                else:
                    if sub.shape[0] < 4:
                        sub = F.pad(sub, (0, 0, 0, 4 - sub.shape[0]))
                    chunks = torch.chunk(sub, 4, dim=0)
                    dst.append(torch.stack([c.mean(0) for c in chunks], 0).to(torch.float16))
    return torch.stack(ticks_12[:T_tot], 0), torch.stack(ticks_6[:T_tot], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw_realtalk")
    ap.add_argument("--tar-name", required=True, help="e.g. videos_00.tar")
    ap.add_argument("--out-dir", default="data/sft_v12_pilot_4x4_L6L12")
    ap.add_argument("--eval-out", default="", help="If set, ONLY extract held-out test_vids to this path")
    ap.add_argument("--holdout-ref", default="data/eval_entangled_cache/realtalk_test_vaw.pt")
    ap.add_argument("--max-videos", type=int, default=60)
    ap.add_argument("--win-ticks", type=int, default=32)
    ap.add_argument("--stride-ticks", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load strict held-out video IDs from cleaned realtalk_test_vaw.pt
    holdout_ids: Set[str] = set()
    if Path(args.holdout_ref).exists():
        for r in torch.load(args.holdout_ref, map_location="cpu", weights_only=False):
            if r.get("video_id"):
                holdout_ids.add(str(r["video_id"]))
    print(f"[V12 PILOT] tar={args.tar_name} | eval_only={bool(args.eval_out)} | holdout_vids={len(holdout_ids)} | device={device}", flush=True)

    v_proc = AutoImageProcessor.from_pretrained(VISION_MODEL_ID)
    v_mod = AutoModel.from_pretrained(VISION_MODEL_ID, dtype=torch.bfloat16).to(device).eval()
    a_proc = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL_ID)
    a_mod = AutoModel.from_pretrained(AUDIO_MODEL_ID, dtype=torch.bfloat16).to(device).eval()
    tok = AutoTokenizer.from_pretrained("roberta-base")

    asr_map: Dict[str, dict] = {}
    with tarfile.open(raw_dir / "asr.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".json"):
                asr_map[Path(m.name).stem] = json.loads(tf.extractfile(m).read().decode())

    ann_map: Dict[str, dict] = {}
    with tarfile.open(raw_dir / "annotations.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".json"):
                ann_map[Path(m.name).stem] = json.loads(tf.extractfile(m).read().decode())

    aud_dir = raw_dir / "audio_extracted"
    aud_lookup = {p.stem: p for p in aud_dir.rglob("*.mp3")} if aud_dir.exists() else {}

    vtar = raw_dir / "videos" / args.tar_name
    rng = random.Random(42)
    recs: List[dict] = []
    shard_idx = 0
    total_saved = 0
    n_vids = 0
    stem = Path(args.tar_name).stem

    with tempfile.TemporaryDirectory(prefix="v12_rt_") as tmpdir:
        tmp_p = Path(tmpdir)
        with tarfile.open(vtar, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith((".avi", ".mp4", ".mkv")):
                    continue
                vid = Path(m.name).stem
                if vid not in asr_map or vid not in ann_map:
                    continue
                if args.eval_out:
                    if vid not in holdout_ids:
                        continue
                else:
                    if vid in holdout_ids:
                        continue
                    if n_vids >= args.max_videos:
                        break

                out_vid = tmp_p / f"{vid}{Path(m.name).suffix}"
                with open(out_vid, "wb") as wf:
                    wf.write(tf.extractfile(m).read())
                frames, wav = decode_media_ffmpeg(out_vid, aud_lookup.get(vid), fps=2, size=224)
                out_vid.unlink(missing_ok=True)
                if frames is None or wav is None:
                    continue

                T_tot = min(frames.shape[0], int(len(wav) // int(0.5 * AUDIO_SR)))
                if T_tot < args.win_ticks:
                    continue

                v4_12, v4_6, v2_12 = encode_video_4x4_l6_l12(v_proc, v_mod, frames[:T_tot], device)
                a12, a6 = encode_audio_l6_l12(a_proc, a_mod, wav, T_tot, device)

                ann = ann_map[vid]
                spk_tick = [None] * T_tot
                for t in range(T_tot):
                    f0, f1 = int(t * 0.5 * 25), int((t + 1) * 0.5 * 25)
                    votes = Counter(ann.get(str(fr), {}).get("current_speaker") for fr in range(f0, f1) if ann.get(str(fr), {}).get("current_speaker") in ("p0", "p1"))
                    if votes:
                        spk_tick[t] = votes.most_common(1)[0][0]

                toks_p0 = [[] for _ in range(T_tot)]
                toks_p1 = [[] for _ in range(T_tot)]
                for seg in asr_map[vid].get("segments", []):
                    st_s = float(seg.get("start", 0.0))
                    en_s = float(seg.get("end", st_s + 0.5))
                    txt = (seg.get("text") or "").strip()
                    if not txt:
                        continue
                    t_st = max(0, min(T_tot - 1, int(st_s / 0.5)))
                    t_en = max(t_st + 1, min(T_tot, int(math.ceil(en_s / 0.5))))
                    sv = Counter(spk_tick[t] for t in range(t_st, t_en) if spk_tick[t] is not None)
                    if not sv:
                        continue
                    dst = toks_p0 if sv.most_common(1)[0][0] == "p0" else toks_p1
                    words = txt.split()
                    span = max(1, t_en - t_st)
                    for wi, w in enumerate(words):
                        ti = min(t_en - 1, t_st + int(wi * span / max(1, len(words))))
                        if len(dst[ti]) < MAX_TOKS_PER_TICK:
                            dst[ti].extend(tok.encode((" " if dst[ti] else "") + w, add_special_tokens=False)[:6])

                for w0 in range(0, T_tot - args.win_ticks + 1, args.stride_ticks):
                    w1 = w0 + args.win_ticks
                    for usr_spk, asst_spk, u_src, b_src in [
                        ("p0", "p1", toks_p0[w0:w1], toks_p1[w0:w1]),
                        ("p1", "p0", toks_p1[w0:w1], toks_p0[w0:w1]),
                    ]:
                        if sum(1 for x in u_src if x) < 2 or sum(1 for x in b_src if x) < 2:
                            continue
                        labels = []
                        for ti in range(args.win_ticks):
                            hu = bool(u_src[ti]) or (spk_tick[w0 + ti] == usr_spk)
                            hb = bool(b_src[ti]) or (spk_tick[w0 + ti] == asst_spk)
                            labels.append(TURN_YIELD if (hb and not hu) else TURN_BACKCHANNEL if (hb and hu) else TURN_HOLD if hu else TURN_LISTEN)
                        # Zero-ASR listening: drop user text 75% of time
                        drop_u = rng.random() < 0.75
                        u_ids = [[] for _ in range(args.win_ticks)] if drop_u else u_src
                        recs.append({
                            "num_ticks": args.win_ticks,
                            "v_2x2": v2_12[w0:w1],
                            "v_4x4": v4_12[w0:w1],
                            "v_4x4_l6": v4_6[w0:w1],
                            "a_sub4": a12[w0:w1],
                            "a_l6": a6[w0:w1],
                            "bpe_ids": u_ids,
                            "has_text": [len(x) > 0 for x in u_ids],
                            "bpe_ids_B": b_src,
                            "has_text_B": [len(x) > 0 for x in b_src],
                            "turn_labels": torch.tensor(labels, dtype=torch.long),
                            "_labels_remapped": True,
                            "source": "realtalk_v12_4x4_L6L12",
                            "video_id": vid,
                        })
                        if (not args.eval_out) and len(recs) >= 500:
                            out_p = out_dir / f"v12_{stem}_s{shard_idx:04d}.pt"
                            torch.save(recs, out_p)
                            total_saved += len(recs)
                            print(f"  [SAVED] {out_p} ({len(recs)} clips, total={total_saved}, vids={n_vids+1}) elapsed={time.time()-t0:.1f}s", flush=True)
                            recs = []; shard_idx += 1
                n_vids += 1
                if n_vids % 10 == 0:
                    print(f"  [{args.tar_name}] vids={n_vids} clips={total_saved + len(recs)} elapsed={time.time()-t0:.1f}s", flush=True)

    if args.eval_out:
        ep = Path(args.eval_out)
        ep.parent.mkdir(parents=True, exist_ok=True)
        torch.save(recs, ep)
        print(f"[SAVED EVAL] {ep} ({len(recs)} clips, {n_vids} held-out vids) in {time.time()-t0:.1f}s", flush=True)
    elif recs:
        out_p = out_dir / f"v12_{stem}_s{shard_idx:04d}.pt"
        torch.save(recs, out_p)
        total_saved += len(recs)
        print(f"  [SAVED] {out_p} ({len(recs)} clips, total={total_saved}, vids={n_vids}) elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"[V12 PILOT EXTRACT DONE] tar={args.tar_name} vids={n_vids} clips={total_saved if not args.eval_out else len(recs)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
