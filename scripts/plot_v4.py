"""Generate Mimir v4 scaling-law plots, fitted power-law slopes, and eval_report_v4.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def fit_power_law(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Fit y = c * x^alpha in log-log space. Returns (alpha, r2)."""
    lx = np.log(np.array(xs, dtype=np.float64))
    ly = np.log(np.array(ys, dtype=np.float64))
    alpha, intercept = np.polyfit(lx, ly, 1)
    pred = alpha * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return float(alpha), float(r2)


def get_snap(rec: dict, step: int) -> dict:
    return next(s for s in rec["eval_snapshots"] if s["step"] == step)


def main():
    v4_dir = Path("results/v4")
    small = json.load(open(v4_dir / "v4_small.json"))
    medium = json.load(open(v4_dir / "v4_medium.json"))
    med25 = json.load(open(v4_dir / "v4_medium_25pct.json"))
    large = json.load(open(v4_dir / "v4_large.json"))
    v3 = json.load(open("results/v3/eval_report_v3.json"))

    # --- 1. Model-Size Scaling (4,000 steps, 100% data) ---
    ms_runs = [small, medium, large]
    ms_snaps = [get_snap(r, 4000) for r in ms_runs]
    params_m = [r["n_params"] / 1e6 for r in ms_runs]
    flow_ms = [s["val_flow_loss"]["mean"] for s in ms_snaps]
    ppl_sh = [s["language"]["shofo"]["ppl"] for s in ms_snaps]
    ppl_qc = [s["language"]["qualcomm"]["ppl"] for s in ms_snaps]
    ppl_ts = [s["language"]["tinystories"]["ppl"] for s in ms_snaps]
    av_ms = [s["cross_modal_shofo"]["A->V"] for s in ms_snaps]
    va_ms = [s["cross_modal_shofo"]["V->A"] for s in ms_snaps]

    a_flow_n, r2_flow_n = fit_power_law(params_m, flow_ms)
    a_sh_n, r2_sh_n = fit_power_law(params_m, ppl_sh)
    a_qc_n, r2_qc_n = fit_power_law(params_m, ppl_qc)
    a_ts_n, r2_ts_n = fit_power_law(params_m, ppl_ts)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].loglog(params_m, flow_ms, "o-", lw=2.2, ms=7, color="#2b8cbe", label=f"Mean Flow Loss (α={a_flow_n:.3f}, R²={r2_flow_n:.2f})")
    axes[0].loglog(params_m, [s["val_flow_loss"]["V"] for s in ms_snaps], "s--", lw=1.4, color="#1b9e77", label="Vision Flow")
    axes[0].loglog(params_m, [s["val_flow_loss"]["A"] for s in ms_snaps], "^--", lw=1.4, color="#d95f02", label="Audio Flow")
    axes[0].loglog(params_m, [s["val_flow_loss"]["W"] for s in ms_snaps], "d--", lw=1.4, color="#7570b3", label="Text Flow")
    axes[0].set_title("Val Flow Loss vs. Model Params", fontweight="bold")
    axes[0].set_xlabel("Trainable Parameters (M)")
    axes[0].set_ylabel("Flow Velocity MSE (τ=0.5)")
    axes[0].set_xticks(params_m)
    axes[0].set_xticklabels([f"{p:.0f}M" for p in params_m])
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].loglog(params_m, ppl_sh, "o-", lw=2, ms=6, color="#d95f02", label=f"Shofo (α={a_sh_n:.3f})")
    axes[1].loglog(params_m, ppl_qc, "s-", lw=2, ms=6, color="#1b9e77", label=f"Qualcomm (α={a_qc_n:.3f})")
    axes[1].loglog(params_m, ppl_ts, "^-", lw=2, ms=6, color="#7570b3", label=f"TinyStories (α={a_ts_n:.3f})")
    axes[1].set_title("Language PPL vs. Model Params", fontweight="bold")
    axes[1].set_xlabel("Trainable Parameters (M)")
    axes[1].set_ylabel("Perplexity (lower is better)")
    axes[1].set_xticks(params_m)
    axes[1].set_xticklabels([f"{p:.0f}M" for p in params_m])
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].plot(params_m, av_ms, "o-", lw=2.2, ms=7, color="#1b9e77", label="A→V R@5")
    axes[2].plot(params_m, va_ms, "s-", lw=2.2, ms=7, color="#d95f02", label="V→A R@5")
    axes[2].axhline(5.0 / 128.0, color="#444", ls="--", lw=1.1, label="Random (0.039)")
    axes[2].set_xscale("log")
    axes[2].set_title("Cross-Modal R@5 vs. Model Params", fontweight="bold")
    axes[2].set_xlabel("Trainable Parameters (M)")
    axes[2].set_ylabel("Shofo Cross-Clip R@5 (pool=128)")
    axes[2].set_xticks(params_m)
    axes[2].set_xticklabels([f"{p:.0f}M" for p in params_m])
    axes[2].grid(True, which="both", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.suptitle("Mimir v4 Model-Size Scaling (Shared Dense + QK-Norm + DF + Flow, 4,000 steps, 100% Data)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(v4_dir / "scaling_laws_model_size.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- 2. Compute & Data Scaling + Shared Dense vs. v3 MoT ---
    c_snaps = medium["eval_snapshots"]
    c_steps = [s["step"] for s in c_snaps]
    c_flops = [s["flops"] for s in c_snaps]
    c_flow = [s["val_flow_loss"]["mean"] for s in c_snaps]
    c_ppl_sh = [s["language"]["shofo"]["ppl"] for s in c_snaps]
    c_ppl_ts = [s["language"]["tinystories"]["ppl"] for s in c_snaps]
    a_flow_c, r2_flow_c = fit_power_law(c_flops, c_flow)

    m25_snap = get_snap(med25, 4000)
    m100_snap = get_snap(medium, 4000)
    m8k_snap = get_snap(medium, 8000)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].loglog(c_flops, c_flow, "o-", lw=2.2, ms=7, color="#2b8cbe", label=f"v4_medium (α={a_flow_c:.3f}, R²={r2_flow_c:.2f})")
    axes[0].set_title("Compute Scaling: Val Flow Loss", fontweight="bold")
    axes[0].set_xlabel("Training FLOPs (6ND)")
    axes[0].set_ylabel("Mean Flow Velocity MSE")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)

    # Data scaling bar chart (25% vs 100% @ 4k steps)
    cats = ["Flow MSE\n(Shofo)", "A→V R@5\n(Shofo)", "V→A R@5\n(Shofo)", "TS PPL\n(/100)"]
    d25 = [m25_snap["val_flow_loss"]["mean"], m25_snap["cross_modal_shofo"]["A->V"], m25_snap["cross_modal_shofo"]["V->A"], m25_snap["language"]["tinystories"]["ppl"] / 100.0]
    d100 = [m100_snap["val_flow_loss"]["mean"], m100_snap["cross_modal_shofo"]["A->V"], m100_snap["cross_modal_shofo"]["V->A"], m100_snap["language"]["tinystories"]["ppl"] / 100.0]
    xd = np.arange(len(cats))
    axes[1].bar(xd - 0.18, d25, 0.34, label="25% Data (1,102 recs)", color="#a1d99b")
    axes[1].bar(xd + 0.18, d100, 0.34, label="100% Data (4,407 recs)", color="#1b9e77")
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(cats, fontsize=9)
    axes[1].set_title("Data Scaling (v4_medium @ 4k steps)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    # Direct Comparison: v3 MoT Flow (1.8k) vs v3 MoT Det (1.8k) vs v4 Dense Flow (2k & 8k)
    m2k_snap = get_snap(medium, 2000)
    lbls = ["v3 MoT\nDet (1.8k)", "v3 MoT\nFlow (1.8k)", "v4 Dense\nFlow (2k)", "v4 Dense\nFlow (8k)"]
    av_cmp = [
        v3["runs"]["v3_interleaved_det"]["cross_modal_shofo"]["A->V"]["cross_clip_R@5"],
        v3["runs"]["v3_interleaved_flow"]["cross_modal_shofo"]["A->V"]["cross_clip_R@5"],
        m2k_snap["cross_modal_shofo"]["A->V"],
        m8k_snap["cross_modal_shofo"]["A->V"],
    ]
    va_cmp = [
        v3["runs"]["v3_interleaved_det"]["cross_modal_shofo"]["V->A"]["cross_clip_R@5"],
        v3["runs"]["v3_interleaved_flow"]["cross_modal_shofo"]["V->A"]["cross_clip_R@5"],
        m2k_snap["cross_modal_shofo"]["V->A"],
        m8k_snap["cross_modal_shofo"]["V->A"],
    ]
    xc = np.arange(len(lbls))
    axes[2].bar(xc - 0.18, av_cmp, 0.34, label="A→V R@5", color="#1b9e77")
    axes[2].bar(xc + 0.18, va_cmp, 0.34, label="V→A R@5", color="#d95f02")
    axes[2].axhline(5.0 / 128.0, color="#444", ls="--", lw=1.1, label="Random")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(lbls, fontsize=8.5)
    axes[2].set_title("Shared Dense Flow vs. v3 MoT", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.suptitle("Mimir v4 Compute Scaling, Data Scaling & Architecture Comparison", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(v4_dir / "scaling_laws_compute_data.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    report = {
        "power_law_fits": {
            "model_size_flow_loss": {"alpha": round(a_flow_n, 4), "r2": round(r2_flow_n, 4)},
            "model_size_ppl_shofo": {"alpha": round(a_sh_n, 4), "r2": round(r2_sh_n, 4)},
            "model_size_ppl_qualcomm": {"alpha": round(a_qc_n, 4), "r2": round(r2_qc_n, 4)},
            "model_size_ppl_tinystories": {"alpha": round(a_ts_n, 4), "r2": round(r2_ts_n, 4)},
            "compute_flow_loss": {"alpha": round(a_flow_c, 4), "r2": round(r2_flow_c, 4)},
        },
        "model_size_4k": {r["run_name"]: {"params_m": round(r["n_params"] / 1e6, 2), "snap": get_snap(r, 4000)} for r in ms_runs},
        "compute_v4_medium": c_snaps,
        "data_scaling_4k": {"25pct": m25_snap, "100pct": m100_snap},
    }
    with open(v4_dir / "eval_report_v4.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Saved v4 scaling plots and eval_report_v4.json!")
    print(json.dumps(report["power_law_fits"], indent=2))


if __name__ == "__main__":
    main()
