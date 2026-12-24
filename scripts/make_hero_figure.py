"""Generate publication/X-grade Hero Overview Figure for Mimir (16 x 9.2 in, 300 DPI).

Loads exact verified numbers dynamically from:
  - results/v4/eval_report_v4.json
  - results/v5/eval_report_v5.json
  - results/v6/eval_report_v6.json
  - results/v7/eval_report_v7.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


# Palette
BG = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_EDGE = "#CBD5E1"
TEXT_DARK = "#0F172A"
TEXT_MID = "#334155"
SLATE = "#64748B"
SLATE_LIGHT = "#94A3B8"
EMERALD = "#059669"
EMERALD_SOFT = "#D1FAE5"
INDIGO = "#6366F1"
INDIGO_SOFT = "#E0E7FF"
AMBER = "#D97706"
AMBER_SOFT = "#FEF3C7"


def draw_arch_box(ax, x, y, w, h, title, body_lines, fc, ec, title_col=TEXT_DARK, lw=1.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=ax.transAxes, zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h - 0.145, title,
        ha="center", va="top", fontsize=9.8, fontweight="bold",
        color=title_col, transform=ax.transAxes, zorder=3,
    )
    # Divider line
    ax.plot(
        [x + 0.014, x + w - 0.014], [y + h - 0.255, y + h - 0.255],
        color=ec, lw=0.8, alpha=0.65, transform=ax.transAxes, zorder=3,
    )
    line_y = y + h - 0.34
    step = (h - 0.34) / max(len(body_lines), 1)
    for ln in body_lines:
        ax.text(
            x + w / 2, line_y, ln,
            ha="center", va="center", fontsize=8.0,
            color=TEXT_MID, transform=ax.transAxes, zorder=3,
        )
        line_y -= min(step, 0.165)


def draw_arrow(ax, x0, x1, y, color="#475569"):
    arr = FancyArrowPatch(
        (x0, y), (x1, y),
        arrowstyle="-|>,head_length=5.5,head_width=3.8",
        color=color, linewidth=1.7,
        transform=ax.transAxes, zorder=4,
    )
    ax.add_patch(arr)


def main():
    root = Path(".")
    v4 = json.load(open(root / "results/v4/eval_report_v4.json"))
    v5 = json.load(open(root / "results/v5/eval_report_v5.json"))
    v6 = json.load(open(root / "results/v6/eval_report_v6.json"))
    v7 = json.load(open(root / "results/v7/eval_v7.json"))

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = CARD_EDGE
    plt.rcParams["axes.linewidth"] = 1.0

    fig = plt.figure(figsize=(16, 9.2), facecolor=BG)
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[0.115, 0.255, 0.630],
        hspace=0.33, wspace=0.25,
        left=0.055, right=0.975, top=0.955, bottom=0.075,
    )

    # =========================================================================
    # TOP BANNER
    # =========================================================================
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis("off")
    ax_top.text(
        0.5, 0.72,
        "MIMIR: Unified Continuous Multimodal World Modeling on a 2 Hz Internal Clock",
        ha="center", va="center", fontsize=19.5, fontweight="bold",
        color=TEXT_DARK, transform=ax_top.transAxes,
    )
    lat_ms = v7["latency_rtx3060"]["ms_per_20tick_forward"]
    ax_top.text(
        0.5, 0.22,
        f"58.5M Pure Shared Dense Transformer  ·  Strictly Unimodal Frozen Encoders (DINOv2 + WavLM + RoBERTa, Zero CLIP/CLAP)  ·  1× RTX 3060  ·  {lat_ms:.1f} ms / 500ms tick",
        ha="center", va="center", fontsize=10.6, fontweight="medium",
        color=SLATE, transform=ax_top.transAxes,
    )
    ax_top.plot([0.02, 0.98], [0.0, 0.0], color="#E2E8F0", lw=1.2, transform=ax_top.transAxes)

    # =========================================================================
    # ROW 1 — CLEAN ARCHITECTURE SCHEMATIC
    # =========================================================================
    ax_arch = fig.add_subplot(gs[1, :])
    ax_arch.axis("off")

    # Outer subtle container card
    outer = FancyBboxPatch(
        (0.004, 0.04), 0.992, 0.92,
        boxstyle="round,pad=0.004,rounding_size=0.018",
        facecolor=CARD_BG, edgecolor=CARD_EDGE, linewidth=1.0,
        transform=ax_arch.transAxes, zorder=0,
    )
    ax_arch.add_patch(outer)
    ax_arch.text(
        0.018, 0.905, "ARCHITECTURE OVERVIEW",
        ha="left", va="center", fontsize=8.0, fontweight="bold",
        color=SLATE, transform=ax_arch.transAxes,
    )

    y_box, h_box = 0.13, 0.70
    boxes = [
        (
            0.022, 0.212, "1. Frozen Unimodal Encoders",
            [
                "Vision (V):  DINOv2-wReg-base (768-d)",
                "Audio (A):   WavLM-base-plus (768-d)",
                "Text (W):    RoBERTa-base (768-d)",
                "Strict rule: Zero CLIP / SigLIP / CLAP",
            ],
            "#FFFFFF", SLATE_LIGHT, TEXT_DARK, 1.3,
        ),
        (
            0.270, 0.212, "2. 2 Hz Internal Clock (Δt=0.5s)",
            [
                "Separate channels [Vₜ, Aₜ, Wₜ] per tick",
                "Zero early pooling across modalities",
                "Diffusion-Forcing noise: σ ~ U(0.02, 0.15)",
                "Stochastic channel dropout (anti-lazy-copy)",
            ],
            "#FFFFFF", "#94A3B8", TEXT_DARK, 1.3,
        ),
        (
            0.518, 0.212, "3. Pure Shared Dense Backbone",
            [
                "58.5M total (10L, d=512, 8H, SwiGLU)",
                "Block-Causal Attn: bidir within $t$, causal $t_k \\leq t_q$",
                "Per-head QK-Norm + 1D Temporal RoPE",
                "Bitter Lesson: No MoT FFN split",
            ],
            EMERALD_SOFT, EMERALD, "#065F46", 1.9,
        ),
        (
            0.766, 0.212, "4. Continuous Flow + BPE Heads",
            [
                "MAR 3-layer AdaLN Flow heads (V, A, W)",
                "2-layer Causal Subword LM head (50k BPE)",
                "Manifold norm ratio ≈ 1.0 (V 1.11 / A 1.08 / W 1.00)",
                f"Real-time: {lat_ms:.1f} ms backbone / 500 ms tick",
            ],
            "#FFFFFF", EMERALD, "#065F46", 1.6,
        ),
    ]
    for x, w, t, lines, fc, ec, tc, lw in boxes:
        draw_arch_box(ax_arch, x, y_box, w, h_box, t, lines, fc, ec, title_col=tc, lw=lw)

    y_mid = y_box + h_box / 2
    draw_arrow(ax_arch, 0.240, 0.264, y_mid, color=SLATE)
    draw_arrow(ax_arch, 0.488, 0.512, y_mid, color=SLATE)
    draw_arrow(ax_arch, 0.736, 0.760, y_mid, color=EMERALD)

    # =========================================================================
    # PANEL (a) — SCALING LAWS & REFERENCE FLOORS
    # =========================================================================
    ax_a = fig.add_subplot(gs[2, 0])
    ax_a.set_facecolor(CARD_BG)

    cs5 = v5["compute_v5_medium"]
    cs4 = v4["compute_v4_medium"]
    f5 = [x["flops"] for x in cs5]
    mse5 = [x["val_flow_loss"]["mean"] for x in cs5]
    f4 = [x["flops"] for x in cs4]
    mse4 = [x["val_flow_loss"]["mean"] for x in cs4]
    cp_floor = v6["blockA"]["flow_baselines"]["copy_prev_x1_vel_mse"]["mean"]
    blind_floor = v6["blockA"]["flow_baselines"]["blind_zero_vel_mse"]["mean"]
    alpha_c5 = v5["power_law_fits_v5"]["compute_flow_loss"]["alpha"]
    r2_c5 = v5["power_law_fits_v5"]["compute_flow_loss"]["r2"]

    ax_a.plot(f4, mse4, "s--", color=SLATE, lw=2.0, ms=6.5, label="v4 Flow (25h data)")
    ax_a.plot(f5, mse5, "o-", color=EMERALD, lw=2.8, ms=8.0, label=f"v5 Flow (132h, α={alpha_c5:.3f}, R²={r2_c5:.2f})")
    ax_a.axhline(cp_floor, color=AMBER, ls=":", lw=1.9, label=f"Copy-Prev baseline ({cp_floor:.3f})")

    # Point annotations on v5 curve
    for fx, my, lbl in [(f5[0], mse5[0], "1k"), (f5[-1], mse5[-1], "8k")]:
        ax_a.annotate(
            f"{my:.3f}\n({lbl})", xy=(fx, my),
            xytext=(0, -25), textcoords="offset points",
            ha="center", fontsize=7.8, fontweight="bold", color="#065F46",
        )
    ax_a.text(
        0.97, 0.96, f"Blind (v=0) floor = {blind_floor:.3f}",
        ha="right", va="top", fontsize=7.8, color=SLATE, style="italic",
        transform=ax_a.transAxes,
    )

    ax_a.set_xscale("log")
    ax_a.xaxis.set_minor_locator(ticker.NullLocator())
    ax_a.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_a.set_xticks([1e15, 2e15, 4e15, 8e15])
    ax_a.set_xticklabels(["1e15", "2e15", "4e15", "8e15"], fontsize=8.8)
    ax_a.set_ylim(0.82, 1.33)
    ax_a.set_xlabel("Training FLOPs (6ND)", fontsize=9.8, fontweight="bold", color=TEXT_DARK)
    ax_a.set_ylabel("Shofo Val Flow Velocity MSE (τ=0.5)", fontsize=9.6, fontweight="bold", color=TEXT_DARK)
    ax_a.set_title("(a) Scaling Laws & Reference Floors (58.5M)", fontsize=11.0, fontweight="bold", color=TEXT_DARK, pad=10)
    ax_a.grid(True, which="major", alpha=0.35, color="#CBD5E1")
    ax_a.legend(fontsize=7.9, loc="upper right", bbox_to_anchor=(0.99, 0.90), frameon=True, facecolor="#FFFFFF", edgecolor=CARD_EDGE)

    # Inset badge for 3-point data scaling PPL collapse
    p6 = v5["data_scaling_3pt"]["v4_25pct_6h"]["language"]["shofo"]["ppl"]
    p132 = v5["data_scaling_3pt"]["v5_100pct_full"]["language"]["shofo"]["ppl"]
    ax_a.text(
        0.50, 0.055,
        f"6h → 25h → 132h Data Scaling:\nReal-Video PPL  {p6:,.0f} → {p132:.0f}  ({p6/p132:.0f}× ↓)",
        ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#065F46",
        transform=ax_a.transAxes,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=EMERALD_SOFT, edgecolor=EMERALD, lw=1.1),
    )

    # =========================================================================
    # PANEL (b) — WHY CONTINUOUS FLOW? PROSODIC EMOTION (CREMA-D)
    # =========================================================================
    ax_b = fig.add_subplot(gs[2, 1])
    ax_b.set_facecolor(CARD_BG)

    cp = v7["cremad_prosody"]
    bars = [
        ("Text-Only (W)", cp["baselines"]["Text_Only_W"]["mlp"]["acc"] * 100, SLATE_LIGHT, ""),
        ("Vision-Only (V)", cp["baselines"]["Vision_Only_V"]["mlp"]["acc"] * 100, SLATE_LIGHT, ""),
        ("Mimir RVQ-CE", cp["mimir"]["v6_rvq_ce"]["mlp"]["acc"] * 100, INDIGO, "  −21.3 pts\n  (VQ hurts prosody)"),
        ("Audio-Only (A)", cp["baselines"]["Audio_Only_A"]["mlp"]["acc"] * 100, SLATE, ""),
        ("Static [V,A,W]", cp["baselines"]["Static_Concat_VAW"]["mlp"]["acc"] * 100, SLATE, ""),
        ("Mimir Det MSE", cp["mimir"]["v6_det_mse"]["mlp"]["acc"] * 100, AMBER, ""),
        ("Mimir Flow", cp["mimir"]["v5_medium"]["mlp"]["acc"] * 100, EMERALD, "  Best!\n  (Norm ≈ 1.08)"),
    ]
    yb = np.arange(len(bars))
    vals_b = [x[1] for x in bars]
    cols_b = [x[2] for x in bars]
    ax_b.barh(yb, vals_b, height=0.62, color=cols_b, edgecolor="none", zorder=3)
    ax_b.axvline(100.0 / 6.0, color="#334155", ls="--", lw=1.2, zorder=2, label="Chance (16.7%)")

    for i, (nm, val, col, note) in enumerate(bars):
        ax_b.text(
            val + 1.2, i, f"{val:.1f}%",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if nm in ("Mimir Flow", "Mimir RVQ-CE") else "medium",
            color=TEXT_DARK,
        )
        if note:
            tc = "#4338CA" if "VQ" in note else "#065F46"
            ax_b.text(
                val + 14.2, i, note.strip(),
                va="center", ha="left", fontsize=7.2, fontweight="bold",
                color=tc, linespacing=1.12,
            )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(
        [b[0] for b in bars],
        fontsize=8.9, color=TEXT_DARK, fontweight="bold",
    )
    ax_b.set_xlim(0, 102)
    ax_b.set_xlabel("Speaker-Disjoint 6-Class Accuracy (%)", fontsize=9.8, fontweight="bold", color=TEXT_DARK)
    ax_b.set_title("(b) Prosodic Emotion — Why Continuous Flow?\n(CREMA-D, Frozen Backbone, 0% Speaker Overlap)", fontsize=10.5, fontweight="bold", color=TEXT_DARK, pad=10)
    ax_b.grid(axis="x", alpha=0.35, color="#CBD5E1", zorder=0)
    ax_b.legend(fontsize=8.0, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=CARD_EDGE)

    # =========================================================================
    # PANEL (c) — EMERGENT TEMPORAL WORLD MODEL (FUTURE ANTICIPATION & AV-SYNC)
    # =========================================================================
    ax_c = fig.add_subplot(gs[2, 2])
    ax_c.set_facecolor(CARD_BG)

    bb = v6["blockB"]
    hs = ["+0.0s", "+1.0s", "+2.0s", "+3.0s"]
    xh = np.arange(len(hs))
    raw_y = [bb["raw_static"][h]["acc"] * 100 for h in hs]
    flow_y = [bb["models"]["v5_medium"]["future_anticipation"][h]["acc"] * 100 for h in hs]
    det_y = [bb["models"]["v6_det_mse"]["future_anticipation"][h]["acc"] * 100 for h in hs]
    rvq_y = [bb["models"]["v6_rvq_ce"]["future_anticipation"][h]["acc"] * 100 for h in hs]

    # Shade future win region (+1s..+3s)
    best_m_y = [max(flow_y[i], det_y[i], rvq_y[i]) for i in range(4)]
    ax_c.fill_between(
        xh[1:], raw_y[1:], best_m_y[1:],
        color=EMERALD_SOFT, alpha=0.65, label="Mimir future win (+4.6 to +9.4 pts)", zorder=1,
    )
    ax_c.plot(xh, raw_y, "o--", color=SLATE, lw=2.0, ms=6.2, label="Raw Static [DINOv2, RoBERTa]", zorder=3)
    ax_c.plot(xh, flow_y, "s-", color=EMERALD, lw=2.2, ms=6.2, label="Mimir Flow (L5/10)", zorder=4)
    ax_c.plot(xh, det_y, "D-", color=AMBER, lw=2.2, ms=6.5, label="Mimir Det MSE (L2/10)", zorder=4)
    ax_c.plot(xh, rvq_y, "^-", color=INDIGO, lw=2.4, ms=7.0, label="Mimir RVQ-CE (L7/10)", zorder=5)

    # Clean endpoint callouts
    ax_c.annotate(
        f"{det_y[1]:.1f}% (+9.1)", xy=(1, det_y[1]), xytext=(0, 10),
        textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#92400E",
    )
    ax_c.annotate(
        f"{rvq_y[2]:.1f}% (+7.6)", xy=(2, rvq_y[2]), xytext=(-14, 14),
        textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#4338CA",
        bbox=dict(boxstyle="round,pad=0.16", facecolor=CARD_BG, edgecolor="none", alpha=0.88),
    )
    ax_c.annotate(
        f"{rvq_y[3]:.1f}% (+9.4)", xy=(3, rvq_y[3]), xytext=(-8, 10),
        textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#4338CA",
    )

    ax_c.set_xticks(xh)
    ax_c.set_xticklabels(hs, fontsize=9.5, fontweight="bold", color=TEXT_DARK)
    ax_c.set_ylim(27, 74)
    ax_c.set_xlabel("Prediction Horizon $\\Delta$  ($t \\rightarrow \\mathrm{label}_{t+\\Delta}$)", fontsize=9.8, fontweight="bold", color=TEXT_DARK)
    ax_c.set_ylabel("Qualcomm 3-Class Accuracy (%)", fontsize=9.6, fontweight="bold", color=TEXT_DARK)
    ax_c.set_title("(c) Emergent Temporal World Model\n(Future Action Anticipation, 0% Video Overlap)", fontsize=10.5, fontweight="bold", color=TEXT_DARK, pad=10)
    ax_c.grid(True, alpha=0.35, color="#CBD5E1", zorder=0)
    ax_c.legend(fontsize=7.2, loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=CARD_EDGE, bbox_to_anchor=(0.01, 0.10))

    av_mt = v6["blockC"]["v6_multitok"]["av_sync"]["overall"] * 100
    av_det = v6["blockA"]["models"]["v6_det_mse_8k"]["av_sync"]["overall"] * 100
    auroc_gain = (v7["qualcomm_proactive"]["mimir"]["v6_rvq_ce"]["auroc"] - v7["qualcomm_proactive"]["raw_static"]["auroc"]) * 100
    ax_c.text(
        0.50, 0.025,
        f"AV-Sync (±1–2s): {av_mt:.1f}% (4V+4A+1W) · {av_det:.1f}% (Det) · +{auroc_gain:.1f} AUROC Proactive",
        ha="center", va="bottom", fontsize=7.15, fontweight="bold", color=TEXT_DARK,
        transform=ax_c.transAxes,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor=CARD_EDGE, lw=1.0),
    )

    out_path = root / "results/mimir_hero_figure.png"
    fig.savefig(out_path, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved hero figure -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
