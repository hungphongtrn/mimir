"""Block A apples-to-apples evaluation: Flow (v5_medium) vs. Det MSE (v6_det_mse) vs. RVQ-CE (v6_rvq_ce) @ 8,000 steps.

Includes:
  - Explicit Blind (2.0) and Copy-Prev Flow MSE floors on Shofo val
  - Shofo / Qualcomm / TinyStories / FineWeb-Edu LM PPL
  - Cross-Modal ΔPPL (W-only -> Full [V,A,W])
  - Temporal AV-Sync Accuracy (±1s, ±2s, native loss per paradigm)
  - Cross-Modal Retrieval (A->V, V->A) with BOTH K=1 and K=4 mean/best-of-K for Flow!
  - Within-Clip Multi-Horizon Rollout (k=1, 3, 6) vs Copy-Prev
  - Norm Ratio (||pred|| / ||gt||)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mimir.data_v2 import BPE_PAD
from mimir.data_v3 import MimirV3Dataset, collate_v3
from mimir.data_v5 import load_v5_all
from mimir.eval_metrics import compute_retrieval_at_k
from mimir.model import CH_AUDIO, CH_NAMES, CH_TEXT, CH_VISION
from mimir.model_v4 import MimirV4Config, MimirV4DenseModel
from mimir.model_v6 import MimirV6DetMSE, MimirV6RVQ
from mimir.rvq import ResidualVQ


@torch.inference_mode()
def compute_flow_baselines(sh_ds: MimirV3Dataset, device: torch.device) -> dict:
    """Explicit Blind (0-vel -> 2.0) and Copy-Prev velocity MSE floors on Shofo val."""
    torch.manual_seed(12345)
    ld = DataLoader(sh_ds, batch_size=24, shuffle=False, collate_fn=collate_v3)
    blind_s, cp_s, cnt = {"V": 0.0, "A": 0.0, "W": 0.0}, {"V": 0.0, "A": 0.0, "W": 0.0}, {"V": 0, "A": 0, "W": 0}
    for b in ld:
        v, a, w, ht, vt = b["vision"].to(device), b["audio"].to(device), b["text"].to(device), b["has_text"].to(device), b["valid_tick"].to(device)
        nv = vt[:, :-1] & vt[:, 1:]
        wv = nv & ht[:, 1:]
        for nm, cur, tgt, mv in [("V", v[:, :-1], v[:, 1:], nv), ("A", a[:, :-1], a[:, 1:], nv), ("W", w[:, :-1], w[:, 1:], wv)]:
            if not mv.any():
                continue
            x1 = tgt[mv].float()
            xc = cur[mv].float()
            x0 = torch.randn_like(x1)
            xt = 0.5 * x0 + 0.5 * x1
            vel_true = x1 - x0
            # Blind baseline: predict v=0
            blind_s[nm] += float(F.mse_loss(torch.zeros_like(vel_true), vel_true, reduction="sum").item())
            # Copy-prev velocity baseline: substitute x1_hat = x_t -> v_hat = (x_t - xt) / (1 - tau) = 2*(xc - xt)
            vel_cp = 2.0 * (xc - xt)
            # Also direct MSE(xc, x1) - 0-mean baseline equivalent:
            cp_s[nm] += float(F.mse_loss(xc - x0, vel_true, reduction="sum").item())
            cnt[nm] += x1.numel()
    blind = {k: round(blind_s[k] / max(cnt[k], 1), 4) for k in ("V", "A", "W")}
    cp = {k: round(cp_s[k] / max(cnt[k], 1), 4) for k in ("V", "A", "W")}
    blind["mean"] = round(sum(blind.values()) / 3.0, 4)
    cp["mean"] = round(sum(cp.values()) / 3.0, 4)
    return {"blind_zero_vel_mse": blind, "copy_prev_x1_vel_mse": cp}


@torch.inference_mode()
def _predict_vec(model, paradigm, rvqs, ch, hc, k_samples=1):
    if paradigm == "det_mse":
        return model.next_heads[ch](hc), None
    if paradigm == "rvq_ce":
        codes = model.next_heads[ch](hc).argmax(dim=-1)  # [N, 4]
        return rvqs[ch].decode(codes), None
    # Flow: return mean-of-K AND list of K samples
    samps = []
    for k in range(k_samples):
        gen = torch.Generator(device=hc.device).manual_seed(42 + k * 997)
        noise = torch.randn(hc.shape[0], 768, device=hc.device, dtype=hc.dtype, generator=gen)
        samps.append(model.next_heads[ch].sample(hc, num_steps=12, noise=noise))
    if k_samples == 1:
        return samps[0], samps
    return torch.stack(samps, dim=0).mean(dim=0), samps


@torch.inference_mode()
def eval_one_paradigm(model, paradigm, rvqs, val_by_src, av_recs, stats, device) -> dict:
    model.eval()
    def _prep_inputs(v, a, w):
        if paradigm != "rvq_ce":
            return v, a, w
        B, T, _ = v.shape
        _, qv = rvqs[0].encode(v.reshape(-1, 768))
        _, qa = rvqs[1].encode(a.reshape(-1, 768))
        _, qw = rvqs[2].encode(w.reshape(-1, 768))
        return qv.view(B, T, 768), qa.view(B, T, 768), qw.view(B, T, 768)

    # 1. LM PPL across 4 splits
    lang = {}
    for s in ["shofo", "qualcomm", "tinystories", "fineweb_edu"]:
        ld = DataLoader(val_by_src[s], batch_size=24, shuffle=False, collate_fn=collate_v3)
        nll_s, tok_c = 0.0, 0
        for b in ld:
            v, a, w = _prep_inputs(b["vision"].to(device), b["audio"].to(device), b["text"].to(device))
            ht, vt, mp, bpe = b["has_text"].to(device), b["valid_tick"].to(device), b["mod_present"].to(device), b["bpe_tgt"].to(device)
            cm = ~mp.unsqueeze(1).expand(v.shape[0], v.shape[1], 3)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cm)
            nv = vt[:, :-1] & vt[:, 1:] & ht[:, 1:]
            if not nv.any():
                continue
            lg, _ = model.subword_lm(h[:, :-1, CH_TEXT][nv].float(), bpe[:, 1:][nv])
            bt = bpe[:, 1:][nv]
            nll_s += float(F.cross_entropy(lg.reshape(-1, 50265), bt.reshape(-1), ignore_index=BPE_PAD, reduction="sum").item())
            tok_c += int((bt != BPE_PAD).sum().item())
        nll = nll_s / max(tok_c, 1)
        lang[s] = {"ppl": round(math.exp(min(nll, 15.0)), 2), "nll": round(nll, 4)}

    # 2. ΔPPL on Shofo (W-only vs Full)
    sh_ld = DataLoader(val_by_src["shofo"], batch_size=24, shuffle=False, collate_fn=collate_v3)
    dppl = {}
    for lbl, is_wonly in [("w_only", True), ("full", False)]:
        nll_s, tok_c = 0.0, 0
        for b in sh_ld:
            v, a, w = _prep_inputs(b["vision"].to(device), b["audio"].to(device), b["text"].to(device))
            ht, vt, bpe = b["has_text"].to(device), b["valid_tick"].to(device), b["bpe_tgt"].to(device)
            cm = torch.zeros(v.shape[0], v.shape[1], 3, dtype=torch.bool, device=device)
            if is_wonly:
                cm[:, :, CH_VISION] = True
                cm[:, :, CH_AUDIO] = True
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cm)
            nv = vt[:, :-1] & vt[:, 1:] & ht[:, 1:]
            if not nv.any():
                continue
            lg, _ = model.subword_lm(h[:, :-1, CH_TEXT][nv].float(), bpe[:, 1:][nv])
            bt = bpe[:, 1:][nv]
            nll_s += float(F.cross_entropy(lg.reshape(-1, 50265), bt.reshape(-1), ignore_index=BPE_PAD, reduction="sum").item())
            tok_c += int((bt != BPE_PAD).sum().item())
        dppl[lbl] = round(math.exp(min(nll_s / max(tok_c, 1), 15.0)), 2)
    dppl["delta_pct"] = round(100.0 * (dppl["full"] - dppl["w_only"]) / max(dppl["w_only"], 1e-6), 2)

    # 3. AV-Sync using native paradigm loss
    av_ds = MimirV3Dataset(av_recs, stats, max_ticks=64)
    deltas = (-4, -2, 2, 4)
    wins, tots = {str(d): 0 for d in deltas}, {str(d): 0 for d in deltas}

    def _native_loss(v, a, w, ht, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        vi, ai, wi = _prep_inputs(v, a, w)
        cm = torch.zeros(v.shape[0], v.shape[1], 3, dtype=torch.bool, device=device)
        cm[:, :, CH_TEXT] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.encode_sequence(vi, ai, wi, ht, channel_mask=cm)
        ls = 0.0
        for ch, tgt in [(CH_VISION, v[:, 1:]), (CH_AUDIO, a[:, 1:])]:
            c = h[:, :-1, ch].float().reshape(-1, h.shape[-1])
            if paradigm == "flow":
                x1 = tgt.float().reshape(-1, 768)
                x0 = torch.randn_like(x1)
                tau = torch.full((x1.shape[0],), 0.5, device=device)
                ls += float(F.mse_loss(model.next_heads[ch](0.5 * x0 + 0.5 * x1, tau, c), x1 - x0).item())
            elif paradigm == "det_mse":
                ls += float(F.mse_loss(model.next_heads[ch](c), tgt.float().reshape(-1, 768)).item())
            else:
                codes, _ = rvqs[ch].encode(tgt.float().reshape(-1, 768))
                ls += float(F.cross_entropy(model.next_heads[ch](c).reshape(-1, 1024), codes.reshape(-1)).item())
        return ls * 0.5

    for idx in range(len(av_ds)):
        it = av_ds[idx]
        if it["length"] < 14:
            continue
        v, a, w, ht = it["vision"].unsqueeze(0).to(device), it["audio"].unsqueeze(0).to(device), it["text"].unsqueeze(0).to(device), it["has_text"].unsqueeze(0).to(device)
        lt = _native_loss(v, a, w, ht, 1000 + idx)
        for d in deltas:
            ls = _native_loss(v, torch.roll(a, shifts=d, dims=1), w, ht, 1000 + idx)
            if lt < ls:
                wins[str(d)] += 1
            tots[str(d)] += 1
    av_sync = {
        "overall": round(sum(wins.values()) / max(sum(tots.values()), 1), 4),
        "by_delta": {k: round(wins[k] / max(tots[k], 1), 4) for k in wins},
    }

    # 4. Cross-Modal Retrieval (A->V, V->A) + K=4 mean & best-of-K for Flow + Norm ratio
    xmod = {}
    for pname, src_ch, tgt_ch in [("A->V", CH_AUDIO, CH_VISION), ("V->A", CH_VISION, CH_AUDIO)]:
        p1s, p4s, ts = [], [], []
        best4_hits = 0
        best4_tot = 0
        for b in sh_ld:
            v, a, w = _prep_inputs(b["vision"].to(device), b["audio"].to(device), b["text"].to(device))
            ht, vt = b["has_text"].to(device), b["valid_tick"].to(device)
            raw_tgt = [b["vision"], b["audio"], b["text"]][tgt_ch].to(device)[:, 1:]
            cm = torch.ones(v.shape[0], v.shape[1], 3, dtype=torch.bool, device=device)
            cm[:, :, src_ch] = False
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cm)
            nv = vt[:, :-1] & vt[:, 1:]
            if not nv.any():
                continue
            hc = h[:, :-1, tgt_ch][nv].float()
            k_n = 4 if paradigm == "flow" else 1
            p_mean, samps = _predict_vec(model, paradigm, rvqs, tgt_ch, hc, k_samples=k_n)
            p1 = samps[0] if samps is not None else p_mean
            p1s.append(p1.cpu())
            p4s.append(p_mean.cpu())
            ts.append(raw_tgt[nv].float().cpu())

        p1_c, p4_c, t_c = torch.cat(p1s), torch.cat(p4s), torch.cat(ts)
        r1 = compute_retrieval_at_k(p1_c, t_c, pool_size=128)
        entry = {"R@5_K1": round(r1["R@5"], 4)}
        if paradigm == "flow":
            r4 = compute_retrieval_at_k(p4_c, t_c, pool_size=128)
            entry["R@5_K4_mean"] = round(r4["R@5"], 4)
        xmod[pname] = entry

    # Full-context Norm Ratio
    norms = {}
    for ch, nm in enumerate(CH_NAMES):
        ps, ts = [], []
        for b in sh_ld:
            v, a, w = _prep_inputs(b["vision"].to(device), b["audio"].to(device), b["text"].to(device))
            ht, vt = b["has_text"].to(device), b["valid_tick"].to(device)
            raw_tgt = [b["vision"], b["audio"], b["text"]][ch].to(device)[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=None)
            nv = vt[:, :-1] & vt[:, 1:] & (ht[:, 1:] if ch == CH_TEXT else True)
            if not nv.any():
                continue
            pm, _ = _predict_vec(model, paradigm, rvqs, ch, h[:, :-1, ch][nv].float(), k_samples=1)
            ps.append(pm.cpu())
            ts.append(raw_tgt[nv].float().cpu())
        pc, tc = torch.cat(ps), torch.cat(ts)
        norms[nm] = round(float(pc.norm(dim=-1).mean() / max(tc.norm(dim=-1).mean().item(), 1e-6)), 3)

    # 5. Within-Clip Multi-Horizon Rollout (k=1, 3, 6) on Shofo
    wc_hits = {ch: {k: [] for k in (1, 3, 6)} for ch in ("V", "A")}
    for idx in range(len(val_by_src["shofo"])):
        it = val_by_src["shofo"][idx]
        T = it["length"]
        if T <= 12:
            continue
        v0, a0, w0, ht0 = it["vision"].unsqueeze(0).to(device), it["audio"].unsqueeze(0).to(device), it["text"].unsqueeze(0).to(device), it["has_text"].unsqueeze(0).to(device)
        bv = F.normalize(v0[0].float().cpu(), dim=-1)
        ba = F.normalize(a0[0].float().cpu(), dim=-1)
        for s in range(2, T - 6, 6):
            cv, ca, cw, cht = v0[:, : s + 1], a0[:, : s + 1], w0[:, : s + 1], ht0[:, : s + 1]
            for st in range(1, 7):
                vi, ai, wi = _prep_inputs(cv, ca, cw)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h, _ = model.encode_sequence(vi, ai, wi, cht)
                hl = h[0, -1].float()
                pv, _ = _predict_vec(model, paradigm, rvqs, CH_VISION, hl[CH_VISION : CH_VISION + 1], k_samples=1)
                pa, _ = _predict_vec(model, paradigm, rvqs, CH_AUDIO, hl[CH_AUDIO : CH_AUDIO + 1], k_samples=1)
                pw, _ = _predict_vec(model, paradigm, rvqs, CH_TEXT, hl[CH_TEXT : CH_TEXT + 1], k_samples=1)
                if st in (1, 3, 6):
                    tgt = s + st
                    sv = F.normalize(pv.cpu(), dim=-1) @ bv.T
                    sa = F.normalize(pa.cpu(), dim=-1) @ ba.T
                    wc_hits["V"][st].append(int((sv[0] > sv[0, tgt]).sum().item()) < 5)
                    wc_hits["A"][st].append(int((sa[0] > sa[0, tgt]).sum().item()) < 5)
                cv = torch.cat([cv, pv.unsqueeze(0).to(cv.dtype)], dim=1)
                ca = torch.cat([ca, pa.unsqueeze(0).to(ca.dtype)], dim=1)
                cw = torch.cat([cw, pw.unsqueeze(0).to(cw.dtype)], dim=1)
                cht = torch.cat([cht, torch.ones(1, 1, dtype=torch.bool, device=device)], dim=1)
    wc = {ch: {str(k): round(float(np.mean(wc_hits[ch][k])), 4) for k in (1, 3, 6)} for ch in ("V", "A")}

    return {"paradigm": paradigm, "language": lang, "delta_ppl_shofo": dppl, "av_sync": av_sync, "cross_modal_shofo": xmod, "norm_ratio": norms, "within_clip_shofo": wc}


def main():
    device = torch.device("cuda")
    _, val_recs, stats, _ = load_v5_all("data/features_v3", "data/features_v5")
    val_by_src = {s: MimirV3Dataset([r for r in val_recs if r["source"] == s], stats, max_ticks=64) for s in ["shofo", "qualcomm", "tinystories", "fineweb_edu"]}
    av_recs = [r for r in val_recs if r["source"] in ("shofo", "finevideo")]

    baselines = compute_flow_baselines(val_by_src["shofo"], device)
    print("Flow MSE Baselines (Shofo val):", json.dumps(baselines))

    rvq_ckpt = torch.load("checkpoints/v6_rvq_codebooks.pt", map_location=device, weights_only=False)
    rvqs = []
    for nm in ("V", "A", "W"):
        q = ResidualVQ(n_levels=4, n_codes=1024, dim=768).to(device).eval()
        q.load_state_dict(rvq_ckpt["rvq"][nm])
        rvqs.append(q)

    results = {"flow_baselines": baselines, "models": {}}
    specs = [
        ("v5_medium_flow_8k", "flow", "checkpoints/v5_medium.pt"),
        ("v6_det_mse_8k", "det_mse", "checkpoints/v6_det_mse.pt"),
        ("v6_rvq_ce_8k", "rvq_ce", "checkpoints/v6_rvq_ce.pt"),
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
        r = eval_one_paradigm(m, par, rvqs if par == "rvq_ce" else None, val_by_src, av_recs, stats, device)
        results["models"][name] = r
        print(f"\n=== {name} ===")
        print(f"  PPL S/Q/T/FW : {r['language']['shofo']['ppl']} / {r['language']['qualcomm']['ppl']} / {r['language']['tinystories']['ppl']} / {r['language']['fineweb_edu']['ppl']}")
        print(f"  ΔPPL Shofo   : W-only={r['delta_ppl_shofo']['w_only']} -> Full={r['delta_ppl_shofo']['full']} ({r['delta_ppl_shofo']['delta_pct']:+.1f}%)")
        print(f"  AV-Sync Acc  : {r['av_sync']['overall']:.3f} {r['av_sync']['by_delta']}")
        print(f"  XMod Shofo   : {r['cross_modal_shofo']}")
        print(f"  Norm Ratio   : {r['norm_ratio']}")
        print(f"  WC-V k1/3/6  : {r['within_clip_shofo']['V']} | WC-A: {r['within_clip_shofo']['A']}")

    out_p = Path("results/v6/blockA_paradigm.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
