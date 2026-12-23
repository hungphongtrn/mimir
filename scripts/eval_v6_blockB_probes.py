"""Block B: Rigorous Temporal Probe Suite on Qualcomm real 3-class labels (Instruction/Success/Feedback).

1. Layer-Sweep Frozen Probe across [L/4, L/2, 3L/4, final] for:
   v5_small, v5_medium, v5_large, v6_det_mse, v6_rvq_ce (vs Raw Static [DINOv2, RoBERTa]).
2. Future Action Anticipation Probe: predict label at t + Δ (Δ = +1s, +2s, +3s = +2, +4, +6 ticks)
   from frozen hidden state h_t (best layer) vs Raw Static [DINOv2, RoBERTa] at tick t!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from eval_v5_extras import LABEL_MAP, build_qualcomm_probe_data, fit_linear_probe
from mimir.data_v5 import load_v5_all
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION, build_block_causal_mask
from mimir.model_v4 import MimirV4Config, MimirV4DenseModel
from mimir.model_v6 import MimirV6DetMSE, MimirV6RVQ
from mimir.rvq import ResidualVQ


@torch.inference_mode()
def get_layer_hidden_states(model, paradigm, rvqs, seqs, stats, layer_idxs: List[int], device: torch.device):
    """Run model once per sequence and return {layer_idx: [T, 3, d_model]} on CPU."""
    out = []
    for r, t_idxs, t_lbls in seqs:
        T = min(r["num_ticks"], 64)
        v = ((r["vision"][:T].float() - stats["vision_mean"]) / stats["vision_std"]).unsqueeze(0).to(device)
        a = torch.zeros(1, T, 768, device=device)
        ht = r["has_text"][:T].bool().unsqueeze(0).to(device)
        wn = (r["text"][:T].float() - stats["text_mean"]) / stats["text_std"]
        w = torch.where(ht[0].cpu().unsqueeze(-1), wn, torch.zeros_like(wn)).unsqueeze(0).to(device)
        if paradigm == "rvq_ce":
            _, v = rvqs[0].encode(v.reshape(-1, 768))
            _, w = rvqs[2].encode(w.reshape(-1, 768))
            v = v.view(1, T, 768)
            w = torch.where(ht.unsqueeze(-1), w.view(1, T, 768), torch.zeros_like(v))

        # Manual forward to capture intermediate layer outputs cleanly
        v_tok = model.in_projs[CH_VISION](v)
        a_tok = model.in_projs[CH_AUDIO](a)
        w_tok = model.in_projs[CH_TEXT](w)
        sil = model.silence_token.view(1, 1, -1).to(w_tok.dtype)
        w_tok = torch.where(ht.unsqueeze(-1), w_tok, sil)
        toks = torch.stack([v_tok, a_tok, w_tok], dim=2)
        cm = torch.zeros(1, T, 3, dtype=torch.bool, device=device)
        cm[:, :, CH_AUDIO] = True
        toks = torch.where(cm.unsqueeze(-1), model.mask_tokens.view(1, 1, 3, -1).to(toks.dtype), toks)
        toks = toks + model.channel_emb.view(1, 1, 3, -1).to(toks.dtype)
        x = toks.view(1, T * 3, model.cfg.d_model)
        mask = build_block_causal_mask(T, device)

        captured = {}
        L = len(model.blocks)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for li, blk in enumerate(model.blocks):
                x, _ = blk(x, mask)
                if li in layer_idxs:
                    captured[li] = x[0].view(T, 3, -1).float().cpu()
            if (L - 1) in layer_idxs:
                captured["final"] = model.final_norm(x)[0].view(T, 3, -1).float().cpu()
        out.append((r, T, t_idxs, t_lbls, captured))
    return out


def build_features_for_delta(cached, stats, layer_key, delta_ticks: int):
    """Build (X, y) predicting label at t + delta_ticks from feature at tick t."""
    xs, ys = [], []
    for r, T, t_idxs, t_lbls, cap in cached:
        h = cap[layer_key] if layer_key != "raw" else None
        for ti, lbl in zip(t_idxs, t_lbls):
            src_t = ti - delta_ticks
            if src_t < 0 or src_t >= T:
                continue
            if layer_key == "raw":
                vn = (r["vision"][src_t].float() - stats["vision_mean"]) / stats["vision_std"]
                wn = (r["text"][src_t].float() - stats["text_mean"]) / stats["text_std"] if r["has_text"][src_t] else torch.zeros(768)
                xs.append(torch.cat([vn, wn], dim=-1))
            else:
                xs.append(torch.cat([h[src_t, CH_VISION], h[src_t, CH_TEXT]], dim=-1))
            ys.append(lbl)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def main():
    device = torch.device("cuda")
    train_recs, val_recs, stats, _ = load_v5_all("data/features_v3", "data/features_v5")
    qc_all = [r for r in train_recs + val_recs if r["source"] == "qualcomm"]
    _, _, _, _, seq_tr, seq_va = build_qualcomm_probe_data(qc_all, stats, device)

    rvq_ckpt = torch.load("checkpoints/v6_rvq_codebooks.pt", map_location=device, weights_only=False)
    rvqs = []
    for nm in ("V", "A", "W"):
        q = ResidualVQ(n_levels=4, n_codes=1024, dim=768).to(device).eval()
        q.load_state_dict(rvq_ckpt["rvq"][nm])
        rvqs.append(q)

    # Raw static baseline for Δ = 0, +2 (+1s), +4 (+2s), +6 (+3s)
    raw_tr_dummy = [(r, min(r["num_ticks"], 64), ti, tl, {}) for r, ti, tl in seq_tr]
    raw_va_dummy = [(r, min(r["num_ticks"], 64), ti, tl, {}) for r, ti, tl in seq_va]
    raw_res = {}
    print("=== Raw Static [DINOv2, RoBERTa] Baseline ===")
    for d in (0, 2, 4, 6):
        Xtr, ytr = build_features_for_delta(raw_tr_dummy, stats, "raw", d)
        Xva, yva = build_features_for_delta(raw_va_dummy, stats, "raw", d)
        p = fit_linear_probe(Xtr, ytr, Xva, yva, device)
        raw_res[f"+{d*0.5:.1f}s"] = p
        print(f"  Δ=+{d*0.5:.1f}s: acc={p['acc']:.4f} f1={p['macro_f1']:.4f} (n_tr={p['n_tr']}, n_va={p['n_va']})")

    report = {"raw_static": raw_res, "models": {}}
    specs = [
        ("v5_small", "flow", "checkpoints/v5_small.pt"),
        ("v5_medium", "flow", "checkpoints/v5_medium.pt"),
        ("v5_large", "flow", "checkpoints/v5_large.pt"),
        ("v6_det_mse", "det_mse", "checkpoints/v6_det_mse.pt"),
        ("v6_rvq_ce", "rvq_ce", "checkpoints/v6_rvq_ce.pt"),
    ]
    for name, par, path in specs:
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = MimirV4Config(**ck["cfg"])
        if par == "flow":
            m = MimirV4DenseModel(cfg).to(device).eval()
        elif par == "det_mse":
            m = MimirV6DetMSE(cfg).to(device).eval()
        else:
            m = MimirV6RVQ(cfg).to(device).eval()
        m.load_state_dict(ck["model_state"])

        L = cfg.n_layers
        l_pts = sorted(set([max(0, L // 4 - 1), max(0, L // 2 - 1), max(0, (3 * L) // 4 - 1), L - 1]))
        cap_tr = get_layer_hidden_states(m, par, rvqs if par == "rvq_ce" else None, seq_tr, stats, l_pts, device)
        cap_va = get_layer_hidden_states(m, par, rvqs if par == "rvq_ce" else None, seq_va, stats, l_pts, device)

        # 1. Layer sweep at Δ=0
        sweep = {}
        best_key, best_f1 = "final", -1.0
        print(f"\n=== {name} Layer Sweep (Δ=0.0s) ===")
        for lk in l_pts + ["final"]:
            Xtr, ytr = build_features_for_delta(cap_tr, stats, lk, 0)
            Xva, yva = build_features_for_delta(cap_va, stats, lk, 0)
            p = fit_linear_probe(Xtr, ytr, Xva, yva, device)
            s_lbl = "final" if lk == "final" else f"L{lk+1}/{L}"
            sweep[s_lbl] = p
            print(f"  {s_lbl:8s}: acc={p['acc']:.4f} f1={p['macro_f1']:.4f}")
            if p["macro_f1"] > best_f1:
                best_f1 = p["macro_f1"]
                best_key = lk

        # 2. Future Action Anticipation Probe (Δ = 0, +1s, +2s, +3s) using best layer
        fut = {}
        b_lbl = "final" if best_key == "final" else f"L{best_key+1}/{L}"
        print(f"  Future Anticipation (best={b_lbl}):")
        for d in (0, 2, 4, 6):
            Xtr, ytr = build_features_for_delta(cap_tr, stats, best_key, d)
            Xva, yva = build_features_for_delta(cap_va, stats, best_key, d)
            p = fit_linear_probe(Xtr, ytr, Xva, yva, device)
            fut[f"+{d*0.5:.1f}s"] = p
            print(f"    Δ=+{d*0.5:.1f}s: acc={p['acc']:.4f} f1={p['macro_f1']:.4f} (vs raw {raw_res[f'+{d*0.5:.1f}s']['acc']:.4f})")

        report["models"][name] = {"layer_sweep": sweep, "best_layer": b_lbl, "future_anticipation": fut}

    out_p = Path("results/v6/blockB_probes.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
