"""Generate publication-style plots from Mimir training histories and eval_report.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "expA_no_dropout": "#d95f02",
    "expA_with_dropout": "#1b9e77",
    "expB_flow_dropout": "#7570b3",
    "copy_prev": "#666666",
    "random": "#bbbbbb",
}

LABELS = {
    "expA_no_dropout": "Det (no dropout)",
    "expA_with_dropout": "Det (+ dropout)",
    "expB_flow_dropout": "Flow (+ dropout)",
}


def plot_training_curves(results_dir: Path, run_names: list[str]):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for rn in run_names:
        hp = results_dir / f"{rn}_history.json"
        if not hp.exists():
            continue
        with open(hp) as f:
            h = json.load(f)
        c = COLORS.get(rn, None)
        lbl = LABELS.get(rn, rn)
        eps = h["epochs"]
        train_loss = [x["loss"] for x in h["train"]]
        axes[0].plot(eps, train_loss, label=lbl, color=c, lw=2)

        ve = h["val_eval"]
        ve_eps = [x["epoch"] for x in ve]
        full_r5 = [
            (x["full"]["V"]["R@5"] + x["full"]["A"]["R@5"] + x["full"]["W"]["R@5"]) / 3.0
            for x in ve
        ]
        xmod_r5 = [
            (
                x["audio_only"]["V"]["R@5"]
                + x["audio_only"]["W"]["R@5"]
                + x["vision_only"]["A"]["R@5"]
                + x["vision_only"]["W"]["R@5"]
            )
            / 4.0
            for x in ve
        ]
        axes[1].plot(ve_eps, full_r5, label=lbl, color=c, lw=2, marker="o", ms=3)
        axes[2].plot(ve_eps, xmod_r5, label=lbl, color=c, lw=2, marker="o", ms=3)

    axes[0].set_title("Total Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=9)

    axes[1].set_title("Val Full-Context Mean R@5 (V/A/W)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("R@5")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=9)

    axes[2].set_title("Val Cross-Modal Mean R@5 (A->V/W, V->A/W)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("R@5")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=9)

    fig.tight_layout()
    out = results_dir / "training_curves.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_ablation_crossmodal(results_dir: Path, report: dict):
    runs = list(report["runs"].keys())
    metrics = [
        ("Full V", lambda r: r["modes"]["full"]["V"]["R@5"], "V"),
        ("Full A", lambda r: r["modes"]["full"]["A"]["R@5"], "A"),
        ("Full W", lambda r: r["modes"]["full"]["W"]["R@5"], "W"),
        ("A→V", lambda r: r["modes"]["audio_only"]["V"]["R@5"], None),
        ("A→W", lambda r: r["modes"]["audio_only"]["W"]["R@5"], None),
        ("V→A", lambda r: r["modes"]["vision_only"]["A"]["R@5"], None),
        ("V→W", lambda r: r["modes"]["vision_only"]["W"]["R@5"], None),
    ]

    x = np.arange(len(metrics))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 4.8))

    # Plot copy-prev baseline on Full V/A/W
    cb = report["copy_prev_baseline"]
    cb_vals = [cb[ch]["R@5"] if ch is not None else 0.0 for _, _, ch in metrics]
    ax.bar(
        x - width * 1.5,
        cb_vals,
        width,
        label="Copy-Prev Baseline",
        color=COLORS["copy_prev"],
        alpha=0.85,
    )

    for i, rn in enumerate(runs):
        vals = [fn(report["runs"][rn]) for _, fn, _ in metrics]
        ax.bar(
            x + (i - 0.5) * width,
            vals,
            width,
            label=LABELS.get(rn, rn),
            color=COLORS.get(rn, None),
        )

    rand_r5 = report["random_chance"]["R@5"]
    ax.axhline(rand_r5, color="#444444", ls="--", lw=1.2, label=f"Random Chance ({rand_r5:.3f})")

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=10, fontweight="bold")
    ax.set_ylabel(f"Recall@5 (pool={report['pool_size']})")
    ax.set_title("Mimir Ablation: Full-Context vs. Cross-Modal Next-Tick Retrieval (R@5)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=9, loc="upper right")
    fig.tight_layout()
    out = results_dir / "ablation_crossmodal.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_attention_heatmaps(results_dir: Path, report: dict):
    runs = list(report["runs"].keys())
    if not runs:
        return
    fig, axes = plt.subplots(2, len(runs), figsize=(4.5 * len(runs), 7.4))
    if len(runs) == 1:
        axes = np.array(axes).reshape(2, 1)

    ch_names = ["V", "A", "W"]
    for j, rn in enumerate(runs):
        attn = report["runs"][rn]["attention"]
        same = np.array(attn["same_tick"])  # [L, 3, 3]
        past = np.array(attn["past_tick"])  # [L, 3, 3]
        # Average across layers (or show mean of top half layers)
        same_avg = same.mean(axis=0)
        past_avg = past.mean(axis=0)

        for r, (mat, row_title) in enumerate(
            [(same_avg, "Same-Tick Cross-Modal"), (past_avg, "Past-Tick Temporal")]
        ):
            ax = axes[r, j]
            im = ax.imshow(mat, vmin=0.0, vmax=0.8, cmap="viridis")
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(ch_names)
            ax.set_yticks([0, 1, 2])
            ax.set_yticklabels(ch_names)
            ax.set_xlabel("Key channel")
            if j == 0:
                ax.set_ylabel(f"{row_title}\nQuery channel")
            if r == 0:
                ax.set_title(LABELS.get(rn, rn), fontsize=11, fontweight="bold")
            for qi in range(3):
                for ki in range(3):
                    v = mat[qi, ki]
                    color = "white" if v < 0.45 else "black"
                    ax.text(ki, qi, f"{v:.2f}", ha="center", va="center", color=color, fontsize=10)

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Attention Mass Fraction")
    fig.suptitle("Cross-Channel Attention Flow (Mean Across All Layers)", fontsize=13, y=1.01)
    fig.tight_layout()
    out = results_dir / "attention_heatmaps.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_sharpness_diversity(results_dir: Path, report: dict):
    runs = list(report["runs"].keys())
    if not runs:
        return
    ch_names = ["V", "A", "W"]
    x = np.arange(len(ch_names))
    width = 0.22

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, rn in enumerate(runs):
        res = report["runs"][rn]["modes"]["full"]
        norms = [res[ch]["norm_ratio"] for ch in ch_names]
        vars_ = [res[ch]["var_ratio"] for ch in ch_names]
        axes[0].bar(x + (i - 1) * width, norms, width, label=LABELS.get(rn, rn), color=COLORS.get(rn))
        axes[1].bar(x + (i - 1) * width, vars_, width, label=LABELS.get(rn, rn), color=COLORS.get(rn))

    for ax in axes:
        ax.axhline(1.0, color="#333333", ls="--", lw=1.2, label="Target (=1.0)")
        ax.set_xticks(x)
        ax.set_xticklabels(ch_names, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_title("Representation Sharpness (Pred/Target L2 Norm Ratio)")
    axes[0].set_ylabel("Ratio (closer to 1.0 = sharper)")
    axes[1].set_title("Variance Preservation (Pred/Target Std Ratio)")
    axes[1].set_ylabel("Ratio (closer to 1.0 = less shrinkage)")

    fig.tight_layout()
    out = results_dir / "sharpness_diversity.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    results_dir = Path("results")
    report_path = results_dir / "eval_report.json"
    with open(report_path) as f:
        report = json.load(f)
    runs = list(report["runs"].keys())
    plot_training_curves(results_dir, runs)
    plot_ablation_crossmodal(results_dir, report)
    plot_attention_heatmaps(results_dir, report)
    plot_sharpness_diversity(results_dir, report)


if __name__ == "__main__":
    main()
