"""Generate all 3 crisp, X-ready Mimir v6 figures + eval_report_v6.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    d = Path("results/v6")
    a = json.load(open(d / "blockA_paradigm.json"))
    b = json.load(open(d / "blockB_probes.json"))
    c = json.load(open(d / "blockC_multitoken.json"))

    # --- Plot 1: Block A — Paradigm Ablation (Flow vs Det MSE vs RVQ-CE @ 8k) ---
    m_keys = ["v5_medium_flow_8k", "v6_det_mse_8k", "v6_rvq_ce_8k"]
    m_lbls = ["Continuous\nFlow (v5)", "Deterministic\nMSE", "Discrete\nRVQ-CE (4×1024)"]
    cols = ["#1b9e77", "#d95f02", "#7570b3"]
    x = np.arange(3)

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.4))
    # 1a: AV-Sync
    vals = [a["models"][k]["av_sync"]["overall"] * 100.0 for k in m_keys]
    axes[0].bar(x, vals, 0.56, color=cols)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 1.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    axes[0].axhline(50.0, color="#444", ls="--", lw=1.1, label="Chance")
    axes[0].set_ylim(0, 108)
    axes[0].set_xticks(x); axes[0].set_xticklabels(m_lbls, fontsize=8.5, fontweight="bold")
    axes[0].set_title("Temporal AV-Sync Acc (%)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8)

    # 1b: Cross-Modal A->V & V->A R@5
    av_k1 = [a["models"][k]["cross_modal_shofo"]["A->V"]["R@5_K1"] for k in m_keys]
    va_k1 = [a["models"][k]["cross_modal_shofo"]["V->A"]["R@5_K1"] for k in m_keys]
    axes[1].bar(x - 0.18, av_k1, 0.34, label="A→V R@5 (K=1)", color="#1b9e77")
    axes[1].bar(x + 0.18, va_k1, 0.34, label="V→A R@5 (K=1)", color="#d95f02")
    # Overlay Flow K=4 mean marker
    av_k4 = a["models"]["v5_medium_flow_8k"]["cross_modal_shofo"]["A->V"].get("R@5_K4_mean")
    if av_k4 is not None:
        axes[1].plot([0 - 0.18], [av_k4], "k*", ms=10, label=f"Flow K=4 ({av_k4:.3f})")
    axes[1].axhline(5.0 / 128.0, color="#444", ls="--", lw=1.1, label="Random")
    axes[1].set_xticks(x); axes[1].set_xticklabels(m_lbls, fontsize=8.5, fontweight="bold")
    axes[1].set_title("Cross-Modal R@5 (Shofo)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=7.5)

    # 1c: Shofo & FineWeb-Edu LM PPL
    sh_p = [a["models"][k]["language"]["shofo"]["ppl"] for k in m_keys]
    fw_p = [a["models"][k]["language"]["fineweb_edu"]["ppl"] for k in m_keys]
    axes[2].bar(x - 0.18, sh_p, 0.34, label="Shofo PPL", color="#2b8cbe")
    axes[2].bar(x + 0.18, fw_p, 0.34, label="FineWeb-Edu PPL", color="#7570b3")
    axes[2].set_xticks(x); axes[2].set_xticklabels(m_lbls, fontsize=8.5, fontweight="bold")
    axes[2].set_title("Language PPL (lower = better)", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25); axes[2].legend(fontsize=8)

    # 1d: Norm Ratio (sharpness preservation)
    nv = [a["models"][k]["norm_ratio"]["V"] for k in m_keys]
    na = [a["models"][k]["norm_ratio"]["A"] for k in m_keys]
    axes[3].bar(x - 0.18, nv, 0.34, label="Vision Norm", color="#1b9e77")
    axes[3].bar(x + 0.18, na, 0.34, label="Audio Norm", color="#fd8d3c")
    axes[3].axhline(1.0, color="#222", ls="--", lw=1.2, label="Target (1.0)")
    axes[3].set_ylim(0, 1.35)
    axes[3].set_xticks(x); axes[3].set_xticklabels(m_lbls, fontsize=8.5, fontweight="bold")
    axes[3].set_title("Pred/Target Norm Ratio", fontweight="bold")
    axes[3].grid(axis="y", alpha=0.25); axes[3].legend(fontsize=8)

    fig.suptitle("Mimir v6 Block A: Iso-Compute Paradigm Ablation (58.5M Shared Dense, 8,000 steps, 132.4h)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(d / "paradigm_ablation_v6.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: Block B — Layer Sweep & Future Action Anticipation ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    p_styles = {
        "v5_small": ("v5 small (20M Flow)", "#6baed6", "o"),
        "v5_medium": ("v5 medium (59M Flow)", "#1b9e77", "s"),
        "v5_large": ("v5 large (126M Flow)", "#00441b", "^"),
        "v6_det_mse": ("v6 Det MSE (59M)", "#d95f02", "d"),
        "v6_rvq_ce": ("v6 RVQ-CE (59M)", "#7570b3", "v"),
    }
    # 2a: Layer sweep normalized depth [0.25, 0.5, 0.75, 1.0]
    for mn, (lbl, col, mk) in p_styles.items():
        if mn not in b["models"]:
            continue
        sw = b["models"][mn]["layer_sweep"]
        ks = list(sw.keys())
        xs = np.linspace(0.25, 1.0, len(ks))
        ys = [sw[k]["acc"] * 100.0 for k in ks]
        axes[0].plot(xs, ys, marker=mk, lw=2.2, ms=6.5, color=col, label=lbl)
    raw0 = b["raw_static"]["+0.0s"]["acc"] * 100.0
    axes[0].axhline(raw0, color="#333", ls="--", lw=1.4, label=f"Raw Static ({raw0:.1f}%)")
    axes[0].set_xticks([0.25, 0.5, 0.75, 1.0]); axes[0].set_xticklabels(["L/4", "L/2", "3L/4", "Final"], fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Qualcomm 3-Class Acc (%)")
    axes[0].set_title("Layer-Sweep Frozen Probe (Δ=0.0s)", fontweight="bold")
    axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)

    # 2b: Future action anticipation (Δ = +0s, +1s, +2s, +3s)
    hs = ["+0.0s", "+1.0s", "+2.0s", "+3.0s"]
    xh = np.arange(len(hs))
    axes[1].plot(xh, [b["raw_static"][h]["acc"] * 100.0 for h in hs], "k--", lw=2.2, marker="X", ms=7, label="Raw Static [DINOv2, RoBERTa]")
    for mn, (lbl, col, mk) in p_styles.items():
        if mn not in b["models"]:
            continue
        fa = b["models"][mn]["future_anticipation"]
        axes[1].plot(xh, [fa[h]["acc"] * 100.0 for h in hs], marker=mk, lw=2.0, ms=6, color=col, label=lbl)
    axes[1].set_xticks(xh); axes[1].set_xticklabels(hs, fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Qualcomm 3-Class Acc (%)")
    axes[1].set_xlabel("Prediction Horizon Δ (t → label_{t+Δ})")
    axes[1].set_title("Future Action Anticipation Probe", fontweight="bold")
    axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7.8)

    fig.suptitle("Mimir v6 Block B: Temporal Representation Probes on Real Qualcomm Cooking Events", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(d / "temporal_probes_v6.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: Block C — Multi-Token (4V+4A+1W) vs 1-Token (1V+1A+1W) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    r1, rm = c["v6_1tok"], c["v6_multitok"]
    xc = np.arange(2)
    # 3a: Cross-Modal A->V & V->A
    axes[0].bar(xc - 0.18, [r1["cross_modal_shofo"]["A->V"], rm["cross_modal_shofo"]["A->V"]], 0.34, label="A→V R@5", color="#1b9e77")
    axes[0].bar(xc + 0.18, [r1["cross_modal_shofo"]["V->A"], rm["cross_modal_shofo"]["V->A"]], 0.34, label="V→A R@5", color="#d95f02")
    axes[0].axhline(5.0 / 128.0, color="#444", ls="--", lw=1.1, label="Random")
    axes[0].set_xticks(xc); axes[0].set_xticklabels(["1-Token\n(1V+1A+1W)", "Multi-Token\n(4V+4A+1W)"], fontsize=9.5, fontweight="bold")
    axes[0].set_title("Cross-Modal R@5 (Shofo 50 val)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8)

    # 3b: Within-Clip Multi-Horizon Vision R@5
    ks = ["1", "3", "6"]
    xl = ["t+0.5s", "t+1.5s", "t+3.0s"]
    axes[1].plot(xl, [r1["copy_prev_V"][k] for k in ks], "k--", marker="s", lw=2, label="Copy-Previous")
    axes[1].plot(xl, [r1["within_clip_V"][k] for k in ks], "o-", lw=2.3, color="#6baed6", label="1-Token (CLS)")
    axes[1].plot(xl, [rm["within_clip_V"][k] for k in ks], "^-", lw=2.3, color="#1b9e77", label="Multi-Token (2×2)")
    axes[1].set_title("Within-Clip Vision R@5 Rollout", fontweight="bold")
    axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)

    # 3c: AV-Sync & ΔPPL
    av_v = [r1["av_sync"]["overall"] * 100.0, rm["av_sync"]["overall"] * 100.0]
    axes[2].bar(xc, av_v, 0.5, color=["#6baed6", "#1b9e77"])
    for i, v in enumerate(av_v):
        axes[2].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10)
    axes[2].axhline(50.0, color="#444", ls="--", lw=1.1, label="Chance")
    axes[2].set_ylim(0, 105)
    axes[2].set_xticks(xc); axes[2].set_xticklabels(["1-Token\n(1V+1A+1W)", "Multi-Token\n(4V+4A+1W)"], fontsize=9.5, fontweight="bold")
    axes[2].set_title("Temporal AV-Sync Acc (%)", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25); axes[2].legend(fontsize=8)

    fig.suptitle("Mimir v6 Block C: Multi-Token (4V+4A+1W) vs. 1-Token (1V+1A+1W) Pilot (600 Shofo Clips)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(d / "multitoken_vs_1token_v6.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    with open(d / "eval_report_v6.json", "w") as f:
        json.dump({"blockA": a, "blockB": b, "blockC": c}, f, indent=2)
    print("Saved all 3 X-ready v6 plots + eval_report_v6.json!")


if __name__ == "__main__":
    main()
