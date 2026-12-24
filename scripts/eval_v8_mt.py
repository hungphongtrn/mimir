"""Mimir v8 comprehensive evaluation suite for 4V+4A+1W checkpoints (50k & 100k).

Evaluates:
  1. Held-out val_flow (V, A, W, mean), val_lm, val_ppl + power-law fit from train_log.jsonl.
  2. Same-clip Temporal AV-Sync accuracy (delta = +/-2, +/-4 ticks = +/-1s, +/-2s) on Shofo + FineVideo val.
  3. Cross-modal retrieval R@5 (A->V, V->A) using MAR Flow sampling (16 Euler steps) on val_mt.pt.
  4. Manifold norm ratios (||pred|| / ||gt||) for V, A, W.
  5. CREMA-D speaker-disjoint prosodic emotion (frozen backbone, MLP + linear probes) + Causal Audio-Swap
     using cached data/features_v7_prosody/cremad.pt (broadcasting 1->4 tokens if cremad_mt.pt absent).
  6. Generates combined scaling figure docs/results/v8/mimir_v8_scaling_100k.png when --plot is passed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v6 import MimirV6MultiToken, MultiTokenConfig
from train_a100_multitoken import collate_mt, evaluate_val, flow_loss_tokens
from train_and_eval_v7 import fit_probe_head


def fit_power_law(steps: List[int], vals: List[float]) -> dict:
    xs = np.log(np.array(steps, dtype=np.float64))
    ys = np.log(np.array(vals, dtype=np.float64))
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"alpha": round(float(slope), 4), "r2": round(float(r2), 4), "intercept": round(float(intercept), 4)}


@torch.no_grad()
def eval_av_sync(model: MimirV6MultiToken, val_recs: List[dict], stats: dict, device: torch.device) -> dict:
    """Same-clip temporal AV-Sync: compare Flow loss on true [V, A] vs shifted [V, A_{t+delta}]."""
    sync_recs = [r for r in val_recs if r.get("has_v") and r.get("has_a") and r["num_ticks"] >= 12]
    res = {}
    all_ok = 0
    all_tot = 0
    torch.manual_seed(123)
    for delta in (-4, -2, 2, 4):
        ok = tot = 0
        for r in sync_recs:
            v, a, w, ht, pres, val, _ = collate_mt([r], stats, max_ticks=48)
            v, a, w = v.to(device), a.to(device), w.to(device)
            ht, pres = ht.to(device), pres.to(device)
            a_shift = torch.roll(a, shifts=delta, dims=1)
            cm = ~pres
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                hv_t, ha_t, _ = model.encode_sequence(v, a, w, ht, cm)
                hv_s, ha_s, _ = model.encode_sequence(v, a_shift, w, ht, cm)
                lt = (
                    flow_loss_tokens(model.next_heads[CH_VISION], hv_t[:, :-1].reshape(-1, hv_t.shape[-1]), v[:, 1:].reshape(-1, 768), 2)
                    + flow_loss_tokens(model.next_heads[CH_AUDIO], ha_t[:, :-1].reshape(-1, ha_t.shape[-1]), a[:, 1:].reshape(-1, 768), 2)
                )
                ls = (
                    flow_loss_tokens(model.next_heads[CH_VISION], hv_s[:, :-1].reshape(-1, hv_s.shape[-1]), v[:, 1:].reshape(-1, 768), 2)
                    + flow_loss_tokens(model.next_heads[CH_AUDIO], ha_s[:, :-1].reshape(-1, ha_s.shape[-1]), a_shift[:, 1:].reshape(-1, 768), 2)
                )
            if float(lt.item()) < float(ls.item()):
                ok += 1
            tot += 1
        res[f"delta_{delta:+d}"] = round(ok / max(1, tot), 4)
        all_ok += ok
        all_tot += tot
    res["overall"] = round(all_ok / max(1, all_tot), 4)
    res["n_clips"] = len(sync_recs)
    return res


@torch.no_grad()
def eval_crossmodal_and_norms(model: MimirV6MultiToken, val_recs: List[dict], stats: dict, device: torch.device) -> tuple[dict, dict]:
    """Cross-modal R@5 (A->V, V->A) and manifold norm ratios (||pred|| / ||gt||)."""
    sync_recs = [r for r in val_recs if r.get("has_v") and r.get("has_a") and r["num_ticks"] >= 8][:64]
    pred_a2v, gt_v = [], []
    pred_v2a, gt_a = [], []
    norms = {"V": [], "A": [], "W": []}

    for r in sync_recs:
        v, a, w, ht, pres, val, _ = collate_mt([r], stats, max_ticks=32)
        v, a, w = v.to(device), a.to(device), w.to(device)
        ht, pres = ht.to(device), pres.to(device)
        # Full context norm check (pooled per tick)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            hv_f, ha_f, hw_f = model.encode_sequence(v, a, w, ht, ~pres)
        pv = model.next_heads[CH_VISION].sample(hv_f[:, :-1].float().reshape(-1, hv_f.shape[-1]), num_steps=16)
        pa = model.next_heads[CH_AUDIO].sample(ha_f[:, :-1].float().reshape(-1, ha_f.shape[-1]), num_steps=16)
        tv = v[:, 1:].reshape(-1, 768)
        ta = a[:, 1:].reshape(-1, 768)
        norms["V"].append(float((pv.norm(dim=-1) / tv.norm(dim=-1).clamp(min=1e-4)).mean().item()))
        norms["A"].append(float((pa.norm(dim=-1) / ta.norm(dim=-1).clamp(min=1e-4)).mean().item()))
        m_w = ht[:, 1:]
        if m_w.any():
            pw = model.next_heads[CH_TEXT].sample(hw_f[:, :-1][m_w].float().reshape(-1, hw_f.shape[-1]), num_steps=16)
            tw = w[:, 1:][m_w].reshape(-1, 768)
            norms["W"].append(float((pw.norm(dim=-1) / tw.norm(dim=-1).clamp(min=1e-4)).mean().item()))

        # A->V (mask V and W)
        cm_a = torch.ones_like(pres)
        cm_a[:, :, CH_AUDIO] = False
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            hv_a, _, _ = model.encode_sequence(v, a, w, ht, cm_a)
        pv_a = model.next_heads[CH_VISION].sample(hv_a[:, -2].float(), num_steps=16).mean(dim=(0, 1))
        pred_a2v.append(pv_a.cpu())
        gt_v.append(v[0, -1].mean(dim=0).cpu())

        # V->A (mask A and W)
        cm_v = torch.ones_like(pres)
        cm_v[:, :, CH_VISION] = False
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, ha_v, _ = model.encode_sequence(v, a, w, ht, cm_v)
        pa_v = model.next_heads[CH_AUDIO].sample(ha_v[:, -2].float(), num_steps=16).mean(dim=(0, 1))
        pred_v2a.append(pa_v.cpu())
        gt_a.append(a[0, -1].mean(dim=0).cpu())

    def _r_at_k(preds, gts, k=5):
        P = F.normalize(torch.stack(preds), dim=-1)
        G = F.normalize(torch.stack(gts), dim=-1)
        sim = P @ G.T
        topk = sim.topk(min(k, sim.shape[1]), dim=-1).indices
        target = torch.arange(sim.shape[0]).unsqueeze(-1)
        return round(float((topk == target).any(dim=-1).float().mean().item()), 4)

    cm_res = {
        "n_pool": len(sync_recs),
        "A_to_V_R1": _r_at_k(pred_a2v, gt_v, 1),
        "A_to_V_R5": _r_at_k(pred_a2v, gt_v, 5),
        "V_to_A_R1": _r_at_k(pred_v2a, gt_a, 1),
        "V_to_A_R5": _r_at_k(pred_v2a, gt_a, 5),
    }
    norm_res = {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in norms.items()}
    return cm_res, norm_res


def eval_cremad_and_swap(model: MimirV6MultiToken, stats: dict, device: torch.device) -> dict:
    """Speaker-disjoint CREMA-D prosodic emotion (frozen backbone, linear + MLP) + Causal Audio-Swap.
    Note: uses cached 1-tok cremad.pt broadcast 1->4 tokens if cremad_mt.pt is absent (documented transparently).
    """
    cremad_mt_p = Path("data/features_v7_prosody/cremad_mt.pt")
    cremad_1_p = Path("data/features_v7_prosody/cremad.pt")
    use_mt = cremad_mt_p.exists()
    data = torch.load(cremad_mt_p if use_mt else cremad_1_p, map_location="cpu", weights_only=False)
    tr, va = data["train"], data["val"]
    vm, vs = stats["v_mean"], stats["v_std"]
    am, as_ = stats["a_mean"], stats["a_std"]
    wm, ws = stats["w_mean"], stats["w_std"]

    @torch.no_grad()
    def _encode_clip(r, a_override=None):
        v_raw = r["v_2x2"] if use_mt else r["vision"].unsqueeze(1).expand(-1, 4, -1)
        a_src = a_override if a_override is not None else (r["a_sub4"] if use_mt else r["audio"].unsqueeze(1).expand(-1, 4, -1))
        ht = r["has_text"].bool()
        w_raw = r["text"].float()
        if w_raw.ndim == 2:
            w_raw = w_raw.unsqueeze(1)
        vn = ((v_raw.float() - vm) / vs).unsqueeze(0).to(device)
        an = ((a_src.float() - am) / as_).unsqueeze(0).to(device)
        wn = ((w_raw - wm) / ws)
        wn = torch.where(ht.view(-1, 1, 1), wn, torch.zeros_like(wn)).unsqueeze(0).to(device)
        htd = ht.unsqueeze(0).to(device)
        cm = torch.zeros(1, vn.shape[1], 3, dtype=torch.bool, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            hv, ha, hw = model.encode_sequence(vn, an, wn, htd, cm)
        # Pool all 9 tokens across time -> [d_model]
        return torch.cat([hv, ha, hw], dim=2).float().mean(dim=(1, 2))[0].cpu()

    X_tr = torch.stack([_encode_clip(r) for r in tr])
    y_tr = torch.tensor([r["label"] for r in tr])
    X_va = torch.stack([_encode_clip(r) for r in va])
    y_va = torch.tensor([r["label"] for r in va])

    _, _, _, lin_met = fit_probe_head(X_tr, y_tr, X_va, y_va, 6, "linear", device)
    mlp_head, mu, sd, mlp_met = fit_probe_head(X_tr, y_tr, X_va, y_va, 6, "mlp", device)

    # Causal Audio-Swap across all 300 val clips
    by_sent: Dict[str, List[int]] = {}
    for i, r in enumerate(va):
        by_sent.setdefault(r["sentence"], []).append(i)
    rng = np.random.default_rng(42)
    X_sw, y_orig, y_aud = [], [], []
    for i, r in enumerate(va):
        j = int(rng.choice([k for k in by_sent[r["sentence"]] if va[k]["label"] != r["label"]]))
        a_j = va[j]["a_sub4"] if use_mt else va[j]["audio"].unsqueeze(1).expand(-1, 4, -1)
        T = r["vision"].shape[0] if not use_mt else r["v_2x2"].shape[0]
        if a_j.shape[0] > T:
            a_j = a_j[:T]
        elif a_j.shape[0] < T:
            a_j = torch.cat([a_j, a_j[-1:].expand(T - a_j.shape[0], -1, -1)], dim=0)
        X_sw.append(_encode_clip(r, a_override=a_j))
        y_orig.append(r["label"])
        y_aud.append(va[j]["label"])

    X_sw = torch.stack(X_sw)
    with torch.no_grad():
        pc = mlp_head(((X_va - mu) / sd).to(device)).argmax(-1).cpu().numpy()
        ps = mlp_head(((X_sw - mu) / sd).to(device)).argmax(-1).cpu().numpy()
    yo, ya = np.array(y_orig), np.array(y_aud)
    return {
        "feature_mode": "native_4V4A1W" if use_mt else "broadcast_1to4_from_cremad_pt",
        "linear": lin_met,
        "mlp": mlp_met,
        "causal_audio_swap": {
            "clean_acc": round(float((pc == yo).mean()), 4),
            "audio_flip_to_target": round(float((ps == ya).mean()), 4),
            "retain_orig_label": round(float((ps == yo).mean()), 4),
            "any_pred_change": round(float((ps != pc).mean()), 4),
        },
    }


def make_scaling_plot(log_rows: List[dict], out_path: Path, eval_50k: dict | None, eval_100k: dict | None):
    steps = [r["step"] for r in log_rows]
    f_mean = [r["val_flow_mean"] for r in log_rows]
    fv = [r["val_flow_v"] for r in log_rows]
    fa = [r["val_flow_a"] for r in log_rows]
    fw = [r["val_flow_w"] for r in log_rows]
    ppl = [r["val_ppl"] for r in log_rows]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor="#FFFFFF")
    # (a) Flow MSE scaling
    ax = axes[0]
    ax.set_facecolor("#F8FAFC")
    ax.plot(steps, f_mean, "o-", color="#059669", lw=2.5, ms=4, label="Mean Flow MSE")
    ax.plot(steps, fv, "--", color="#2563EB", lw=1.6, label="Vision (4×768)")
    ax.plot(steps, fa, "--", color="#D97706", lw=1.6, label="Audio (4×768)")
    ax.plot(steps, fw, "--", color="#6366F1", lw=1.6, label="Text (1×768)")
    fit = fit_power_law(steps, f_mean)
    ax.set_xscale("log")
    ax.set_xlabel("Training Steps (log scale)", fontweight="bold")
    ax.set_ylabel("Held-Out Flow Velocity MSE", fontweight="bold")
    ax.set_title(f"(a) 4V+4A+1W Flow Scaling (α={fit['alpha']:.3f}, R²={fit['r2']:.2f})", fontweight="bold")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)

    # (b) Val BPE PPL scaling
    ax = axes[1]
    ax.set_facecolor("#F8FAFC")
    ax.plot(steps, ppl, "s-", color="#0F172A", lw=2.4, ms=4, label="Val BPE PPL")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training Steps (log scale)", fontweight="bold")
    ax.set_ylabel("Val Subword PPL (log scale)", fontweight="bold")
    ax.set_title(f"(b) Language PPL ({ppl[0]:,.0f} → {ppl[-1]:,.0f})", fontweight="bold")
    ax.grid(True, alpha=0.35)

    # (c) 50k vs 100k downstream comparison
    ax = axes[2]
    ax.set_facecolor("#F8FAFC")
    if eval_50k and eval_100k:
        labels = ["AV-Sync", "A→V R@5", "V→A R@5", "CREMA-D\nMLP", "Audio-Flip"]
        v50 = [
            eval_50k["av_sync"]["overall"] * 100,
            eval_50k["cross_modal"]["A_to_V_R5"] * 100,
            eval_50k["cross_modal"]["V_to_A_R5"] * 100,
            eval_50k["cremad"]["mlp"]["acc"] * 100,
            eval_50k["cremad"]["causal_audio_swap"]["audio_flip_to_target"] * 100,
        ]
        v100 = [
            eval_100k["av_sync"]["overall"] * 100,
            eval_100k["cross_modal"]["A_to_V_R5"] * 100,
            eval_100k["cross_modal"]["V_to_A_R5"] * 100,
            eval_100k["cremad"]["mlp"]["acc"] * 100,
            eval_100k["cremad"]["causal_audio_swap"]["audio_flip_to_target"] * 100,
        ]
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, v50, width=w, color="#64748B", label="50k steps")
        ax.bar(x + w / 2, v100, width=w, color="#059669", label="100k steps")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
        ax.set_ylabel("Accuracy / Rate (%)", fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_title("(c) 50k vs. 100k Downstream Eval", fontweight="bold")
        ax.grid(axis="y", alpha=0.35)
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "Single checkpoint evaluated", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("Mimir v8 — 58.5M Pure-Flow 4V+4A+1W Overnight Scaling (216.6h, 1× RTX 3060)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved v8 plot -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data-dir", type=str, default="data/features_a100_mt")
    ap.add_argument("--log-jsonl", type=str, nargs="+", required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--compare-json", type=str, default="")
    ap.add_argument("--plot", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    stats = torch.load(data_dir / "stats_mt.pt", map_location="cpu", weights_only=False)
    val_recs = torch.load(data_dir / "val_mt.pt", map_location="cpu", weights_only=False)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = MimirV6MultiToken(MultiTokenConfig(**ck["cfg"])).to(device).eval()
    model.load_state_dict(ck["model"])
    print(f"Evaluating {args.ckpt} (step={ck.get('step')}) on {device}...")

    val_ev = evaluate_val(model, val_recs, stats, device, batch_size=16)
    av_sync = eval_av_sync(model, val_recs, stats, device)
    cm, norms = eval_crossmodal_and_norms(model, val_recs, stats, device)
    cremad = eval_cremad_and_swap(model, stats, device)

    # Combine JSONL logs cleanly (offset stage-2 logs if step resets to 2000)
    log_rows = []
    offset = 0
    for lp in args.log_jsonl:
        p = Path(lp)
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        if log_rows and rows and rows[0]["step"] <= log_rows[-1]["step"]:
            offset = log_rows[-1]["step"]
        for r in rows:
            rc = dict(r)
            rc["step"] = r["step"] + offset
            log_rows.append(rc)

    fit_mean = fit_power_law([r["step"] for r in log_rows], [r["val_flow_mean"] for r in log_rows]) if len(log_rows) >= 2 else {}
    res = {
        "ckpt": args.ckpt,
        "step": ck.get("step"),
        "val_metrics": val_ev,
        "power_law_fit_flow_mean": fit_mean,
        "av_sync": av_sync,
        "cross_modal": cm,
        "norm_ratios": norms,
        "cremad": cremad,
        "n_log_points": len(log_rows),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved eval JSON -> {out_p}")
    print(json.dumps(res, indent=2))

    if args.plot:
        e50 = json.loads(Path(args.compare_json).read_text()) if args.compare_json else None
        make_scaling_plot(log_rows, Path(args.plot), e50, res)


if __name__ == "__main__":
    main()
