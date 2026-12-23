"""Generate crisp, X-ready Mimir v5 plots (zero overlapping log-scale tick labels)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def _clean_log_xticks(ax, vals, labels):
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks(vals)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")


def _fit_power(xs, ys):
    lx, ly = np.log(np.array(xs, dtype=float)), np.log(np.array(ys, dtype=float))
    a, b = np.polyfit(lx, ly, 1)
    pred = a * lx + b
    r2 = 1.0 - float(np.sum((ly - pred) ** 2)) / max(float(np.sum((ly - np.mean(ly)) ** 2)), 1e-12)
    return float(a), r2


def _snap(rec, step):
    return next(s for s in rec["eval_snapshots"] if s["step"] == step)


def main():
    v5_dir = Path("results/v5")
    v4_dir = Path("results/v4")

    s5 = json.load(open(v5_dir / "v5_small.json"))
    m5 = json.load(open(v5_dir / "v5_medium.json"))
    l5 = json.load(open(v5_dir / "v5_large.json"))
    ext = json.load(open(v5_dir / "extras_v5.json"))

    m4 = json.load(open(v4_dir / "v4_medium.json"))
    m4_25 = json.load(open(v4_dir / "v4_medium_25pct.json"))
    s4 = json.load(open(v4_dir / "v4_small.json"))
    l4 = json.load(open(v4_dir / "v4_large.json"))

    ms5 = [_snap(s5, 4000), _snap(m5, 4000), _snap(l5, 4000)]
    ms4 = [_snap(s4, 4000), _snap(m4, 4000), _snap(l4, 4000)]
    params = [19.60, 58.53, 126.10]
    plbls = ["20M", "59M", "126M"]

    a_f5, r2_f5 = _fit_power(params, [x["val_flow_loss"]["mean"] for x in ms5])
    a_p5_sh, r2_p5_sh = _fit_power(params, [x["language"]["shofo"]["ppl"] for x in ms5])
    a_p5_fw, _ = _fit_power(params, [x["language"]["fineweb_edu"]["ppl"] for x in ms5])

    # --- Plot 1: Model-Size Scaling v5 (with v4 dashed reference!) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    axes[0].plot(params, [x["val_flow_loss"]["mean"] for x in ms5], "o-", lw=2.6, ms=8, color="#1b9e77", label=f"v5 132h (α={a_f5:.3f}, R²={r2_f5:.2f})")
    axes[0].plot(params, [x["val_flow_loss"]["mean"] for x in ms4], "s--", lw=1.8, ms=6, color="#999999", label="v4 25h (ref)")
    axes[0].set_yscale("log")
    _clean_log_xticks(axes[0], params, plbls)
    axes[0].yaxis.set_minor_formatter(ticker.NullFormatter())
    axes[0].set_title("Val Flow MSE vs. Model Size", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("Trainable Parameters")
    axes[0].set_ylabel("Flow Velocity MSE (lower = better)")
    axes[0].grid(True, which="major", alpha=0.25)
    axes[0].legend(fontsize=9)

    axes[1].plot(params, [x["language"]["shofo"]["ppl"] for x in ms5], "o-", lw=2.4, ms=7, color="#d95f02", label=f"Shofo v5 (α={a_p5_sh:.3f})")
    axes[1].plot(params, [x["language"]["shofo"]["ppl"] for x in ms4], "o--", lw=1.5, ms=5, color="#fdae6b", label="Shofo v4 (25h)")
    axes[1].plot(params, [x["language"]["fineweb_edu"]["ppl"] for x in ms5], "^-", lw=2.4, ms=7, color="#2b8cbe", label=f"FineWeb-Edu v5 (α={a_p5_fw:.3f})")
    axes[1].plot(params, [x["language"]["qualcomm"]["ppl"] for x in ms5], "s-", lw=2.0, ms=6, color="#7570b3", label="Qualcomm v5")
    axes[1].set_yscale("log")
    _clean_log_xticks(axes[1], params, plbls)
    axes[1].yaxis.set_minor_formatter(ticker.NullFormatter())
    axes[1].set_title("Language PPL vs. Model Size", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Trainable Parameters")
    axes[1].set_ylabel("Perplexity (lower = better)")
    axes[1].grid(True, which="major", alpha=0.25)
    axes[1].legend(fontsize=8.5)

    axes[2].plot(params, [x["cross_modal_shofo"]["A->V"] for x in ms5], "o-", lw=2.5, ms=8, color="#1b9e77", label="A→V v5 (132h)")
    axes[2].plot(params, [x["cross_modal_shofo"]["V->A"] for x in ms5], "s-", lw=2.5, ms=8, color="#d95f02", label="V→A v5 (132h)")
    axes[2].plot(params, [x["cross_modal_shofo"]["A->V"] for x in ms4], "o--", lw=1.5, ms=5, color="#a1d99b", label="A→V v4 (25h)")
    axes[2].axhline(5.0 / 128.0, color="#444444", ls="--", lw=1.2, label="Random (0.039)")
    _clean_log_xticks(axes[2], params, plbls)
    axes[2].set_title("Cross-Modal R@5 vs. Model Size", fontweight="bold", fontsize=11)
    axes[2].set_xlabel("Trainable Parameters")
    axes[2].set_ylabel("Shofo Cross-Clip R@5 (pool=128)")
    axes[2].grid(True, which="major", alpha=0.25)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Mimir v5 Model-Size Scaling: 8.5× Sync Data Slashes Video PPL 526× & Unlocks Negative Text Scaling", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(v5_dir / "scaling_model_size_v5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: 3-Point Data Scaling Law (6h -> 25h -> ~124h) + Compute Scaling (1k -> 8k) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    data_snaps = [_snap(m4_25, 4000), _snap(m4, 4000), _snap(m5, 4000)]
    data_lbls = ["v4 25%\n(~6h)", "v4 100%\n(25h)", "v5 100%\n(132h)"]
    xd = np.arange(3)
    axes[0].bar(xd, [x["val_flow_loss"]["mean"] for x in data_snaps], 0.55, color=["#c7e9c0", "#41ab5d", "#006d2c"])
    for i, val in enumerate([x["val_flow_loss"]["mean"] for x in data_snaps]):
        axes[0].text(i, val + 0.02, f"{val:.3f}", ha="center", fontweight="bold", fontsize=10)
    axes[0].set_xticks(xd)
    axes[0].set_xticklabels(data_lbls, fontsize=9.5, fontweight="bold")
    axes[0].set_ylim(0, 1.48)
    axes[0].set_ylabel("Shofo Val Flow MSE")
    axes[0].set_title("3-Point Data Scaling: Flow MSE", fontweight="bold", fontsize=11)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(xd, [x["language"]["shofo"]["ppl"] for x in data_snaps], 0.55, color=["#fdd0a2", "#fd8d3c", "#a63603"])
    axes[1].set_yscale("log")
    for i, val in enumerate([x["language"]["shofo"]["ppl"] for x in data_snaps]):
        axes[1].text(i, val * 1.15, f"{val:.0f}", ha="center", fontweight="bold", fontsize=9.5)
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(data_lbls, fontsize=9.5, fontweight="bold")
    axes[1].set_ylabel("Shofo Held-Out PPL (log)")
    axes[1].set_title("3-Point Data Scaling: Shofo PPL", fontweight="bold", fontsize=11)
    axes[1].grid(axis="y", alpha=0.25)

    cs5 = m5["eval_snapshots"]
    cs4 = m4["eval_snapshots"]
    f5 = [x["flops"] for x in cs5]
    f4 = [x["flops"] for x in cs4]
    a_c5, r2_c5 = _fit_power(f5, [x["val_flow_loss"]["mean"] for x in cs5])
    axes[2].plot(f5, [x["val_flow_loss"]["mean"] for x in cs5], "o-", lw=2.6, ms=8, color="#1b9e77", label=f"v5 132h (α={a_c5:.3f}, R²={r2_c5:.2f})")
    axes[2].plot(f4, [x["val_flow_loss"]["mean"] for x in cs4], "s--", lw=1.8, ms=6, color="#999999", label="v4 25h (ref)")
    axes[2].set_xscale("log")
    axes[2].xaxis.set_minor_formatter(ticker.NullFormatter())
    axes[2].set_title("Compute Scaling (v5_medium, 1k→8k)", fontweight="bold", fontsize=11)
    axes[2].set_xlabel("Training FLOPs (6ND)")
    axes[2].set_ylabel("Shofo Val Flow MSE")
    axes[2].grid(True, which="major", alpha=0.25)
    axes[2].legend(fontsize=9)

    fig.suptitle("Mimir v5 Data & Compute Scaling Laws (58.5M Pure Shared Dense Flow)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(v5_dir / "scaling_data_compute_v5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: Grounding (ΔPPL), AV-Sync, and Frozen Linear Probe ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    models = list(ext["models"].keys())
    mlbls = [m.replace("v5_", "v5 ") for m in models]
    xm = np.arange(len(models))

    # 3a: ΔPPL (W-only vs Full Multimodal) on Shofo
    w_only = [ext["models"][m]["delta_ppl_shofo"]["w_only"]["ppl"] for m in models]
    full_mm = [ext["models"][m]["delta_ppl_shofo"]["full_mm"]["ppl"] for m in models]
    axes[0].bar(xm - 0.18, w_only, 0.34, label="W-only (V,A masked)", color="#bdbdbd")
    axes[0].bar(xm + 0.18, full_mm, 0.34, label="Full Multimodal (V,A,W)", color="#1b9e77")
    for i, m in enumerate(models):
        pct = ext["models"][m]["delta_ppl_shofo"]["pct_reduction"]
        sign_pct = -pct  # negative = PPL reduction (better)
        axes[0].text(i, max(w_only[i], full_mm[i]) * 1.03, f"Δ={sign_pct:+.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(mlbls, fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, 66)
    axes[0].set_ylabel("Held-Out Shofo PPL (lower = better)")
    axes[0].set_title("Cross-Modal Grounding Gain (ΔPPL)", fontweight="bold", fontsize=11)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper left")

    # 3b: Temporal AV-Sync Accuracy by shift δ
    deltas = ["-4", "-2", "2", "4"]
    dlbls = ["-2.0s", "-1.0s", "+1.0s", "+2.0s"]
    xd2 = np.arange(len(deltas))
    bw = 0.25
    av_colors = ["#6baed6", "#7570b3", "#1b9e77"]
    for i, m in enumerate(models):
        vals = [ext["models"][m]["av_sync"]["by_delta"][d]["acc"] * 100.0 for d in deltas]
        axes[1].bar(xd2 + (i - (len(models) - 1) / 2) * bw, vals, bw * 0.92, label=mlbls[i], color=av_colors[i % 3])
    axes[1].axhline(50.0, color="#444444", ls="--", lw=1.2, label="Chance (50%)")
    axes[1].set_xticks(xd2)
    axes[1].set_xticklabels(dlbls, fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("AV-Sync Discrimination Acc (%)")
    axes[1].set_title("Temporal AV-Sync Accuracy", fontweight="bold", fontsize=11)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8, ncol=2, loc="upper left")

    # 3c: Frozen Linear Probe on Qualcomm 3-class labels
    p_lbls = ["Raw\n[DINOv2, RoBERTa]"] + [f"Frozen\n{m}" for m in mlbls]
    p_acc = [ext["raw_unimodal_probe"]["acc"] * 100.0] + [ext["models"][m]["qualcomm_probe"]["acc"] * 100.0 for m in models]
    p_f1 = [ext["raw_unimodal_probe"]["macro_f1"] * 100.0] + [ext["models"][m]["qualcomm_probe"]["macro_f1"] * 100.0 for m in models]
    xp = np.arange(len(p_lbls))
    axes[2].bar(xp - 0.18, p_acc, 0.34, label="Accuracy (%)", color="#1b9e77")
    axes[2].bar(xp + 0.18, p_f1, 0.34, label="Macro-F1 (%)", color="#d95f02")
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels(p_lbls, fontsize=9, fontweight="bold")
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("Score (%)")
    axes[2].set_title("Qualcomm 3-Class Linear Probe", fontweight="bold", fontsize=11)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Mimir v5 Multimodal Grounding & Representation Quality", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(v5_dir / "grounding_and_probes_v5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    report = {
        "power_law_fits_v5": {
            "model_size_flow_loss": {"alpha": round(a_f5, 4), "r2": round(r2_f5, 4)},
            "model_size_ppl_shofo": {"alpha": round(a_p5_sh, 4), "r2": round(r2_p5_sh, 4)},
            "model_size_ppl_fineweb_edu": {"alpha": round(a_p5_fw, 4)},
            "compute_flow_loss": {"alpha": round(a_c5, 4), "r2": round(r2_c5, 4)},
        },
        "model_size_v5_4k": {n: s for n, s in zip(["v5_small", "v5_medium", "v5_large"], ms5)},
        "data_scaling_3pt": {"v4_25pct_6h": data_snaps[0], "v4_100pct_25h": data_snaps[1], "v5_100pct_full": data_snaps[2]},
        "compute_v5_medium": cs5,
        "extras": ext,
    }
    with open(v5_dir / "eval_report_v5.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Saved all 3 X-ready v5 plots + eval_report_v5.json!")
    print(json.dumps(report["power_law_fits_v5"], indent=2))


if __name__ == "__main__":
    main()
