#!/usr/bin/env python3
"""Decisive H1 vs H0 Showdown: CREMA-D 6-Class Emotion Probe + 3-Way Face/Voice Conflict
for `MimirV10LLMBackbone` (SmolLM2-135M + 2 Hz Continuous Flow-Matching).

Apples-to-apples with From-Scratch Mimir-115M (`69.67%` Acc | Face flip `44.0%`, Voice `72.3%`, Both `87.0%`).
Uses the exact same `data/cremad_mt_4v4a1w.pt` (1,200 train / 300 val clips).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_llm import MimirV10LLMBackbone
from train_and_eval_v7 import fit_probe_head


def pack_hf_cremad_clip(
    model: MimirV10LLMBackbone,
    r: dict,
    stats: dict,
    tokenizer,
    device: torch.device,
    residual_v: bool = True,
    residual_v_std: float = 0.44121,
    v_override: Optional[torch.Tensor] = None,
    a_override: Optional[torch.Tensor] = None,
    max_ticks: int = 32,
):
    vm, vs = stats["v_mean"].float(), stats["v_std"].float().clamp(min=1e-5)
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    T = min(int(r["num_ticks"]), max_ticks)
    nv, na = model.n_v, model.n_a
    max_w = model.max_w_per_tick

    def _fit(src: torch.Tensor) -> torch.Tensor:
        if src.shape[0] > T:
            return src[:T]
        if src.shape[0] < T:
            return torch.cat([src, src[-1:].expand(T - src.shape[0], -1, -1)], dim=0)
        return src

    v_src = _fit(v_override if v_override is not None else r["v_2x2"]).float()
    a_src = _fit(a_override if a_override is not None else r["a_sub4"]).float()
    v_norm = (v_src - vm) / vs
    if residual_v and T > 1:
        v_res = v_norm.clone()
        v_res[1:] = (v_norm[1:] - v_norm[:-1]) / max(residual_v_std, 1e-4)
        v_norm = v_res
    a_norm = (a_src - am) / as_

    words = (r.get("sentence") or "").split()
    vecs, mods, slots, bots, masks, ticks, wids = [], [], [], [], [], [], []
    zero_v = torch.zeros(768)

    for t in range(T):
        for j in range(nv):
            vecs.append(v_norm[t, j]); mods.append(CH_VISION); slots.append(j)
            bots.append(False); masks.append(False); ticks.append(t); wids.append(-1)
        for j in range(na):
            vecs.append(a_norm[t, j]); mods.append(CH_AUDIO); slots.append(nv + j)
            bots.append(False); masks.append(False); ticks.append(t); wids.append(-1)
        # <BOT>
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(0)
        bots.append(True); masks.append(False); ticks.append(t); wids.append(-1)

        if r.get("has_text") is not None and bool(r["has_text"][t]) and words:
            chunk = [w for wi, w in enumerate(words) if min(T - 1, int(wi / max(1, len(words)) * T)) == t]
            if chunk:
                ids = tokenizer.encode(" ".join(chunk), add_special_tokens=False)[:max_w]
                for k, tid in enumerate(ids, start=1):
                    vecs.append(zero_v); mods.append(CH_TEXT); slots.append(k)
                    bots.append(False); masks.append(False); ticks.append(t); wids.append(int(tid))

    S = len(vecs)
    return (
        torch.stack(vecs, dim=0).unsqueeze(0).to(device),
        torch.tensor([mods], dtype=torch.long, device=device),
        torch.tensor([slots], dtype=torch.long, device=device),
        torch.tensor([bots], dtype=torch.bool, device=device),
        torch.tensor([masks], dtype=torch.bool, device=device),
        torch.tensor([ticks], dtype=torch.long, device=device),
        torch.ones((1, S), dtype=torch.bool, device=device),
        torch.tensor([wids], dtype=torch.long, device=device),
    )


@torch.no_grad()
def extract_features(
    model: MimirV10LLMBackbone,
    recs: List[dict],
    stats: dict,
    tok,
    device: torch.device,
    residual_v: bool,
    residual_v_std: float,
    v_overrides: Optional[List[torch.Tensor]] = None,
    a_overrides: Optional[List[torch.Tensor]] = None,
) -> np.ndarray:
    feats = []
    for i, r in enumerate(recs):
        vo = v_overrides[i] if v_overrides is not None else None
        ao = a_overrides[i] if a_overrides is not None else None
        fv, mt, sl, bt, mk, tk, val, wid = pack_hf_cremad_clip(
            model, r, stats, tok, device,
            residual_v=residual_v, residual_v_std=residual_v_std,
            v_override=vo, a_override=ao,
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_packed(fv, mt, sl, bt, mk, tk, val, wid)
        # Mean-pool all hidden states (same representation summary used in v8/v9 CREMA-D probe)
        feats.append(h[0].float().mean(dim=0).cpu().numpy())
    return np.stack(feats, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v10_smollm2_135m_1200h_10k/best.pt")
    ap.add_argument("--cremad", default="data/cremad_mt_4v4a1w.pt")
    ap.add_argument("--stats", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--out-json", default="checkpoints/v10_smollm2_135m_1200h_10k/cremad_conflict_eval.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg") or {}
    hf_name = ck.get("hf_backbone") or cfg.get("hf_model_name") or "HuggingFaceTB/SmolLM2-135M"
    residual_v = bool(ck.get("residual_v", True))
    residual_v_std = float(ck.get("residual_v_std", 0.44121) or 0.44121)
    print(f"[LOAD] {args.ckpt} | hf={hf_name} | residual_v={residual_v} (std={residual_v_std:.4f})")

    model = MimirV10LLMBackbone(
        hf_model_name=hf_name,
        n_v=int(cfg.get("n_v", 4)),
        n_a=int(cfg.get("n_a", 4)),
        latent_dim=int(cfg.get("latent_dim", 768)),
        flow_hidden_dim=int(cfg.get("flow_hidden_dim", 640)),
        flow_layers=int(cfg.get("flow_layers", 3)),
        max_w_per_tick=int(cfg.get("max_w_per_tick", 12)),
    ).to(device)
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    print(f"  loaded state_dict (missing={len(miss)}, unexpected={len(unexp)})")
    model.eval()

    tok = AutoTokenizer.from_pretrained(hf_name)
    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    data = torch.load(args.cremad, map_location="cpu", weights_only=False)
    tr, va = data["train"], data["val"]
    y_tr = np.array([int(r["label"]) for r in tr], dtype=np.int64)
    y_va = np.array([int(r["label"]) for r in va], dtype=np.int64)

    print(f"[EXTRACT] train={len(tr)}, val={len(va)}...")
    X_tr = extract_features(model, tr, stats, tok, device, residual_v, residual_v_std)
    X_va = extract_features(model, va, stats, tok, device, residual_v, residual_v_std)

    # Fit exact same probe head as v7/v8/v9/v10 Mimir-115M
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.long)
    head, mu, sd, metrics = fit_probe_head(X_tr_t, y_tr_t, X_va_t, y_va_t, n_classes=6, head_type="mlp", device=device)
    head.eval()

    def _predict(X_np: np.ndarray) -> np.ndarray:
        Xt = ((torch.tensor(X_np, dtype=torch.float32) - mu) / sd).to(device)
        with torch.no_grad():
            return head(Xt).argmax(dim=-1).cpu().numpy()

    pred_orig = _predict(X_va)
    orig_acc = float((pred_orig == y_va).mean())
    print(f"\n[CREMA-D 6-CLASS ACC] SmolLM2-135M + 2Hz Flow: {orig_acc*100:.2f}% (metrics={metrics}) (vs From-Scratch Mimir-115M: 69.67%)")

    # Build deterministic different-emotion donor index for each val clip (3-way conflict!)
    rng = np.random.RandomState(42)
    donors = []
    for i in range(len(va)):
        cands = [j for j in range(len(va)) if y_va[j] != y_va[i]]
        donors.append(int(rng.choice(cands)))

    v_swap = [va[d]["v_2x2"] for d in donors]
    a_swap = [va[d]["a_sub4"] for d in donors]
    y_donor = np.array([y_va[d] for d in donors], dtype=np.int64)

    X_face = extract_features(model, va, stats, tok, device, residual_v, residual_v_std, v_overrides=v_swap)
    X_voice = extract_features(model, va, stats, tok, device, residual_v, residual_v_std, a_overrides=a_swap)
    X_both = extract_features(model, va, stats, tok, device, residual_v, residual_v_std, v_overrides=v_swap, a_overrides=a_swap)

    def _stats(X):
        p = _predict(X)
        flip = float((p != pred_orig).mean())
        to_donor = float((p == y_donor).mean())
        keep_orig = float((p == y_va).mean())
        return {"flip_rate": round(flip, 4), "follow_donor_acc": round(to_donor, 4), "keep_orig_acc": round(keep_orig, 4)}

    res = {
        "ckpt": args.ckpt,
        "cremad_6class_acc": round(orig_acc, 4),
        "face_swap": _stats(X_face),
        "voice_swap": _stats(X_voice),
        "both_swap": _stats(X_both),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(res, indent=2))
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"[SAVED] {args.out_json}")


if __name__ == "__main__":
    main()
