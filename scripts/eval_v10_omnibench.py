#!/usr/bin/env python3
"""Evaluate Mimir on Official m-a-p/OmniBench (Joint Image + Audio + Text MCQ).

Evaluates 4 strict ablation modes on the exact same MCQ items:
  1. Full (V + A + Text)  — true tri-modal reasoning
  2. Blind (A + Text)     — vision masked out
  3. Deaf (V + Text)      — audio masked out
  4. Text-Only            — both vision & audio masked out

Uses Mimir's exact frozen unimodal encoders (`facebook/dinov2-with-registers-base` 2x2
and `microsoft/wavlm-base-plus` 2Hz 4-subtoken) and caches extracted features so
multiple checkpoints (135M, 360M, v11 Reverse-MoE) evaluate in ~1 minute!
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_duplex import MimirV10Duplex

VISION_MODEL_ID = "facebook/dinov2-with-registers-base"
AUDIO_MODEL_ID = "microsoft/wavlm-base-plus"
AUDIO_SR = 16000


def decode_audio(obj) -> Optional[np.ndarray]:
    if not isinstance(obj, dict):
        return None
    if obj.get("array") is not None:
        wav = np.asarray(obj["array"], dtype=np.float32)
        sr = int(obj.get("sampling_rate") or AUDIO_SR)
    elif obj.get("bytes"):
        wav, sr = sf.read(io.BytesIO(obj["bytes"]), dtype="float32")
    elif obj.get("path"):
        wav, sr = sf.read(obj["path"], dtype="float32")
    else:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != AUDIO_SR:
        t = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)
        wav = F.interpolate(t, size=max(1, int(round(len(wav) * AUDIO_SR / sr))), mode="linear", align_corners=False).squeeze().numpy()
    return wav


@torch.inference_mode()
def encode_image_2x2(v_proc, v_mod, img: Image.Image, device: torch.device) -> torch.Tensor:
    img = img.convert("RGB")
    inp = v_proc(images=img, return_tensors="pt")
    out = v_mod(pixel_values=inp.pixel_values.to(device, dtype=v_mod.dtype)).last_hidden_state[0].float().cpu()
    # DINOv2-with-registers: [CLS, 4 registers, 256 patches] -> skip first 5 tokens
    patches = out[5:]
    g = int(round(patches.shape[0] ** 0.5))
    patches = patches[: g * g].reshape(g, g, -1).permute(2, 0, 1).unsqueeze(0)  # [1, 768, g, g]
    pooled = F.adaptive_avg_pool2d(patches, (2, 2))[0].permute(1, 2, 0).reshape(4, -1)  # [4, 768]
    return pooled.to(torch.float16)


@torch.inference_mode()
def encode_audio_sub4(a_proc, a_mod, wav: np.ndarray, device: torch.device) -> torch.Tensor:
    wav = wav[: AUDIO_SR * 14]
    inp = a_proc(wav, sampling_rate=AUDIO_SR, return_tensors="pt")
    out = a_mod(inp.input_values.to(device, dtype=a_mod.dtype)).last_hidden_state[0].float().cpu()
    n_ticks = max(1, out.shape[0] // 25)
    ticks = []
    for t in range(n_ticks):
        seg = out[t * 25 : (t + 1) * 25]
        if seg.shape[0] < 4:
            seg = F.pad(seg, (0, 0, 0, 4 - seg.shape[0]))
        chunks = torch.chunk(seg, 4, dim=0)
        ticks.append(torch.stack([c.mean(dim=0) for c in chunks], dim=0))
    return torch.stack(ticks, dim=0).to(torch.float16)  # [T, 4, 768]


def load_or_build_omnibench(cache_path: Path, device: torch.device, max_items: int = 500) -> List[dict]:
    if cache_path.exists():
        items = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"[CACHE] Loaded {len(items)} OmniBench items from {cache_path}", flush=True)
        return items[:max_items]

    print("[CACHE] Loading m-a-p/OmniBench from Hugging Face...", flush=True)
    ds = load_dataset("m-a-p/OmniBench", split="train")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))

    v_proc = AutoImageProcessor.from_pretrained(VISION_MODEL_ID)
    v_mod = AutoModel.from_pretrained(VISION_MODEL_ID, dtype=torch.bfloat16).to(device).eval()
    a_proc = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL_ID)
    a_mod = AutoModel.from_pretrained(AUDIO_MODEL_ID, dtype=torch.bfloat16).to(device).eval()

    items = []
    for idx, row in enumerate(ds):
        if len(items) >= max_items:
            break
        opts = list(row.get("options") or [])
        ans = str(row.get("answer") or "").strip()
        if len(opts) < 2 or ans not in [str(o).strip() for o in opts]:
            continue
        lbl = [str(o).strip() for o in opts].index(ans)
        img = row.get("image")
        wav = decode_audio(row.get("audio"))
        if img is None or wav is None or len(wav) < 1600:
            continue
        v_2x2 = encode_image_2x2(v_proc, v_mod, img, device)  # [4, 768]
        a_sub4 = encode_audio_sub4(a_proc, a_mod, wav, device)  # [T, 4, 768]
        items.append(
            {
                "index": row.get("index", str(idx)),
                "task_type": str(row.get("task type", "unknown")),
                "audio_type": str(row.get("audio type", "unknown")),
                "question": str(row.get("question", "")),
                "options": [str(o).strip() for o in opts],
                "label": lbl,
                "v_2x2": v_2x2,
                "a_sub4": a_sub4,
            }
        )
        if len(items) % 100 == 0:
            print(f"  Extracted {len(items)}/{max_items} OmniBench items...", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, cache_path)
    print(f"[SAVED CACHE] {len(items)} OmniBench items -> {cache_path}", flush=True)
    del v_proc, v_mod, a_proc, a_mod
    torch.cuda.empty_cache()
    return items


@torch.inference_mode()
def score_option(
    model: MimirV10Duplex,
    v_2x2: torch.Tensor,
    a_sub4: torch.Tensor,
    stats: dict,
    u_ids: List[int],
    c_ids: List[int],
    device: torch.device,
    keep_v: bool,
    keep_a: bool,
) -> float:
    vm, vs = stats["v_mean"].float(), stats["v_std"].float().clamp(min=1e-5)
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    v_norm = (v_2x2.float() - vm) / vs  # [4, 768]
    a_norm = (a_sub4.float() - am) / as_  # [T, 4, 768]
    T = int(a_norm.shape[0])
    nv, na = model.backbone.n_v, model.backbone.n_a
    zero_v = torch.zeros(768)

    vecs, mods, slots, bots, masks, ticks, wids = [], [], [], [], [], [], []

    def add_s(t_idx: int, has_v: bool, has_a: bool):
        for j in range(nv):
            uv = has_v and keep_v
            vecs.append(v_norm[j] if uv else zero_v); mods.append(CH_VISION); slots.append(j)
            bots.append(False); masks.append(not uv); ticks.append(t_idx); wids.append(0)
        for j in range(na):
            ua = has_a and keep_a
            vecs.append(a_norm[t_idx, j] if ua else zero_v); mods.append(CH_AUDIO); slots.append(nv + j)
            bots.append(False); masks.append(not ua); ticks.append(t_idx); wids.append(0)

    # Sensory ticks: repeat static image across audio listening ticks (or tick 0..T-1)
    for t in range(T):
        add_s(t, has_v=True, has_a=True)
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(0)
        bots.append(True); masks.append(False); ticks.append(t); wids.append(0)

    cur_t = T
    for i in range(0, len(u_ids), 12):
        ch = u_ids[i : i + 12]
        add_s(cur_t, has_v=False, has_a=False)
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(0)
        bots.append(True); masks.append(False); ticks.append(cur_t); wids.append(0)
        for k, tid in enumerate(ch, start=1):
            vecs.append(zero_v); mods.append(CH_TEXT); slots.append(k)
            bots.append(False); masks.append(False); ticks.append(cur_t); wids.append(int(tid))
        cur_t += 1

    pred_pos = []
    for i in range(0, len(c_ids), 11):
        ch = c_ids[i : i + 11]
        add_s(cur_t, has_v=False, has_a=False)
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(0)
        bots.append(True); masks.append(False); ticks.append(cur_t); wids.append(0)
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(1)
        bots.append(False); masks.append(False); ticks.append(cur_t); wids.append(int(model.asst_delim_id))
        for k, tid in enumerate(ch, start=2):
            pred_pos.append(len(vecs) - 1)
            vecs.append(zero_v); mods.append(CH_TEXT); slots.append(k)
            bots.append(False); masks.append(False); ticks.append(cur_t); wids.append(int(tid))
        cur_t += 1

    S = len(vecs)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        h, _ = model.forward_packed(
            torch.stack(vecs).unsqueeze(0).to(device),
            torch.tensor([mods], dtype=torch.long, device=device),
            torch.tensor([slots], dtype=torch.long, device=device),
            torch.tensor([bots], dtype=torch.bool, device=device),
            torch.tensor([masks], dtype=torch.bool, device=device),
            torch.tensor([ticks], dtype=torch.long, device=device),
            torch.ones((1, S), dtype=torch.bool, device=device),
            in_w_ids=torch.tensor([wids], dtype=torch.long, device=device),
        )
        logits = model.backbone.decode_lm_logits(h[0, torch.tensor(pred_pos, device=device)])
    logp = F.log_softmax(logits.float(), dim=-1)
    tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
    return float(logp.gather(1, tgt.unsqueeze(1)).squeeze(1).mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stats", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--cache", default="data/eval_entangled_cache/omnibench_500.pt")
    ap.add_argument("--max-items", type=int, default=400)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = load_or_build_omnibench(Path(args.cache), device, max_items=args.max_items)
    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    model, meta = MimirV10Duplex.from_pretrained(args.ckpt, device=device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model.hf_model_name)
    print(f"[OMNIBENCH] Evaluating {args.ckpt} ({model.hf_model_name}, step={meta.get('step')}) on {len(items)} items...", flush=True)

    modes = [
        ("full_VA", True, True),
        ("blind_Aonly", False, True),
        ("deaf_Vonly", True, False),
        ("text_only", False, False),
    ]
    correct = {m[0]: 0 for m in modes}
    pmi_ok = 0
    by_audio_type = defaultdict(lambda: {"n": 0, "full_VA": 0, "blind_Aonly": 0, "deaf_Vonly": 0, "text_only": 0})

    for idx, it in enumerate(items):
        opts = it["options"]
        lbl = it["label"]
        opts_str = "\n".join(f"{i+1}. {o}" for i, o in enumerate(opts))
        prompt = f"Watch the image and listen to the audio carefully. Answer the question:\n{it['question']}\nOptions:\n{opts_str}"
        u_ids = tok.encode(prompt, add_special_tokens=False)
        c_ids_list = [tok.encode(o, add_special_tokens=False) for o in opts]
        if any(len(c) == 0 for c in c_ids_list):
            continue

        scores = {}
        for mname, kv, ka in modes:
            scores[mname] = [
                score_option(model, it["v_2x2"], it["a_sub4"], stats, u_ids, c_ids, device, keep_v=kv, keep_a=ka)
                for c_ids in c_ids_list
            ]
            pred = int(np.argmax(scores[mname]))
            correct[mname] += int(pred == lbl)
            by_audio_type[it["audio_type"]][mname] += int(pred == lbl)
        by_audio_type[it["audio_type"]]["n"] += 1
        # PMI = Full(VA) - TextOnly
        pmi_pred = int(np.argmax([f - t for f, t in zip(scores["full_VA"], scores["text_only"])]))
        pmi_ok += int(pmi_pred == lbl)

        if (idx + 1) % 100 == 0:
            n_cur = idx + 1
            print(
                f"  [{n_cur}/{len(items)}] Full(VA)={100*correct['full_VA']/n_cur:.2f}% | "
                f"Blind(A)={100*correct['blind_Aonly']/n_cur:.2f}% | Deaf(V)={100*correct['deaf_Vonly']/n_cur:.2f}% | "
                f"TextOnly={100*correct['text_only']/n_cur:.2f}% | PMI={100*pmi_ok/n_cur:.2f}%",
                flush=True,
            )

    n = sum(v["n"] for v in by_audio_type.values())
    res = {
        "ckpt": args.ckpt,
        "hf_model": model.hf_model_name,
        "step": meta.get("step"),
        "n": n,
        "full_VA_acc": round(100.0 * correct["full_VA"] / max(1, n), 2),
        "blind_Aonly_acc": round(100.0 * correct["blind_Aonly"] / max(1, n), 2),
        "deaf_Vonly_acc": round(100.0 * correct["deaf_Vonly"] / max(1, n), 2),
        "text_only_acc": round(100.0 * correct["text_only"] / max(1, n), 2),
        "pmi_VA_minus_text_acc": round(100.0 * pmi_ok / max(1, n), 2),
        "by_audio_type": {
            k: {
                "n": v["n"],
                "full_VA": round(100.0 * v["full_VA"] / max(1, v["n"]), 2),
                "blind_A": round(100.0 * v["blind_Aonly"] / max(1, v["n"]), 2),
                "deaf_V": round(100.0 * v["deaf_Vonly"] / max(1, v["n"]), 2),
                "text_only": round(100.0 * v["text_only"] / max(1, v["n"]), 2),
            }
            for k, v in by_audio_type.items()
        },
    }
    print(f"\n[OMNIBENCH FINAL n={n}] {json.dumps(res, indent=2)}", flush=True)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"[SAVED] {args.out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
