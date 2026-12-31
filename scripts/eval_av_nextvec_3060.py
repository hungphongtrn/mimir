#!/usr/bin/env python3
"""Apples-to-apples frozen evaluation suite for the 3060 4-way AV Next-Vector bakeoff.

Evaluates Baseline 0 (Raw Frozen DINOv2 + WavLM, NO Mimir backbone) + the 4 trained
runs (raw_flow, delta_flow, delta_flow_xmodal, jepa_sigreg) with 100% frozen weights:

  1. CREMA-D (1,200 train / 300 val speaker-disjoint split, 6 emotions):
     L2-regularized linear probe AND 2-layer MLP probe (exact seed/protocol from
     scripts/eval_v8_cremad_native_mt.py) for Full / Vision-Only / Audio-Only +
     True Fusion Gain (Full - max(V_only, A_only)) + Causal Audio-Swap.
  2. VoxParadox (300 items, 10 paralinguistic tasks, Audio-Only with V masked):
     5-fold stratified linear probe per task (macro avg + per-task breakdown).
  3. Held-out val_mt.pt (75 paired A+V clips):
     - Persistence Skill Score 1 - L_model/L_copy at h=1 (+0.5s) and h=2 (+1.0s)
       for Vision & Audio. Metric is computed on standardized mean-pooled 4-slot
       tick observations. Flow runs use deterministic fixed-seed 4-sample midpoint
       Euler ODE (8 steps) mean of the flow head; delta runs reconstruct x_t + delta*rms.
       JEPA run uses its deterministic future predictor output. raw_flow is trained
       for h=1 only, so h=2 is reported as null (not trained).
     - Same-Clip AV-Sync Accuracy (+/-2 ticks = +/-1.0s shift vs synced): out-of-fold
       GroupKFold(5) logistic regression on concat(pooled V_t, pooled A_t') + cosine
       similarity stats between V_t and A_t'.
     - In-Clip Cross-Modal Retrieval (V->A / A->V R@1 / R@5) at t->t and t->t+1.
     - Backbone Effective Rank (SVD entropy rank) at layers 0, 4, 8 (all/V/A tokens).

Usage:
  .venv/bin/python scripts/eval_av_nextvec_3060.py \
      --out-json docs/results/av_nextvec_3060_bakeoff.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mimir.model_av_encoder import (  # noqa: E402
    AVEncoder,
    AVNextVecModel,
    LATENT_DIM,
    N_A,
    N_V,
    load_av_checkpoint,
)

DATA_DIR = ROOT / "data" / "features_a100_mt"
STATS_PATH = DATA_DIR / "stats_mt.pt"
CREMA_PATH = ROOT / "data" / "cremad_mt_4v4a1w.pt"
VOX_PATH = ROOT / "data" / "voxparadox_2hz_sub4.pt"
VAL_PATH = DATA_DIR / "val_mt.pt"
RUN_OBJECTIVES = ("raw_flow", "delta_flow", "delta_flow_xmodal", "jepa_sigreg")
BASELINE_NAME = "baseline_raw_dinov2_wavlm"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_eval_paths(data_dir: Path) -> Dict[str, Path]:
    """Resolve stats/val/crema/vox paths for features_a100_mt or multilayer_wavlm_pilot."""
    data_dir = Path(data_dir)

    def _first(cands):
        for c in cands:
            if Path(c).exists():
                return Path(c)
        return Path(cands[0])

    return {
        "stats": _first([data_dir / "stats_ml6.pt", data_dir / "stats_mt.pt"]),
        "val": _first([data_dir / "val_ml6.pt", data_dir / "val_mt.pt"]),
        "crema": _first([
            data_dir / "cremad_ml6.pt", data_dir / "cremad_mt_4v4a1w.pt",
            ROOT / "data" / "cremad_mt_4v4a1w.pt",
        ]),
        "vox": _first([
            data_dir / "voxparadox_ml6.pt", ROOT / "data" / "voxparadox_2hz_sub4.pt",
            data_dir / "voxparadox_2hz_sub4.pt",
        ]),
    }


# ---------------------------------------------------------------------------
# Probe helpers (exact eval_v8_cremad_native_mt / eval_v10_voxparadox protocol)
# ---------------------------------------------------------------------------

def fit_probe_head(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    n_classes: int,
    head_type: str = "mlp",
    device: torch.device = torch.device("cuda"),
    epochs: int = 250,
    lr: float = 3e-3,
    class_weight: Optional[torch.Tensor] = None,
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor, dict]:
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-4)
    Xtr = ((X_tr - mu) / sd).to(device)
    Xva = ((X_va - mu) / sd).to(device)
    ytr = y_tr.to(device)
    yva = y_va.to(device)
    cw = class_weight.to(device) if class_weight is not None else None

    torch.manual_seed(42)
    if head_type == "linear":
        head: nn.Module = nn.Linear(Xtr.shape[1], n_classes).to(device)
        wd = 1.0
    else:
        head = nn.Sequential(
            nn.Linear(Xtr.shape[1], 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        ).to(device)
        wd = 0.1

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    best_score, best_state = -1.0, None
    for ep in range(epochs):
        head.train()
        opt.zero_grad()
        loss = F.cross_entropy(head(Xtr), ytr, weight=cw)
        loss.backward()
        opt.step()
        if (ep + 1) % 25 == 0:
            head.eval()
            with torch.inference_mode():
                pr = head(Xva).argmax(dim=-1)
                acc = float((pr == yva).float().mean().item())
                if acc > best_score:
                    best_score = acc
                    best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    with torch.inference_mode():
        logits = head(Xva)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        pred = probs.argmax(axis=-1)
        yn = y_va.numpy()
        acc = float((pred == yn).mean())
        f1s = []
        for c in range(n_classes):
            tp = float(((pred == c) & (yn == c)).sum())
            fp = float(((pred == c) & (yn != c)).sum())
            fn = float(((pred != c) & (yn == c)).sum())
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1e-6))
        metrics = {"acc": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4)}
    return head, mu, sd, metrics


def run_vox_linear_probe(feats: np.ndarray, recs: List[dict]) -> Dict[str, dict]:
    """5-fold ridge/logistic probe per task (exact eval_v10_voxparadox protocol)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    by_task = defaultdict(list)
    for i, r in enumerate(recs):
        by_task[r["task_name"]].append(i)
    out = {}
    all_gt, all_ala = [], []
    for task, idxs in sorted(by_task.items()):
        X = feats[idxs]
        labels = sorted(list({recs[i]["answer_gt"] for i in idxs}))
        l2i = {l: j for j, l in enumerate(labels)}
        y = np.array([l2i[recs[i]["answer_gt"]] for i in idxs])
        counts = np.bincount(y)
        n_splits = min(5, int(counts[counts > 0].min()))
        if n_splits < 2 or len(labels) < 2:
            continue
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = np.zeros_like(y)
        for tr, va in skf.split(X, y):
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr])
            Xva = sc.transform(X[va])
            clf = LogisticRegression(max_iter=500, C=0.5)
            clf.fit(Xtr, y[tr])
            preds[va] = clf.predict(Xva)
        gt_hits = [int(preds[k] == y[k]) for k in range(len(idxs))]
        ala_hits = [int(labels[preds[k]] in recs[idxs[k]]["adversarial_labels"]) for k in range(len(idxs))]
        out[task] = {"n": len(idxs), "gt_acc": float(np.mean(gt_hits)), "ala": float(np.mean(ala_hits))}
        all_gt.extend(gt_hits)
        all_ala.extend(ala_hits)
    task_keys = [k for k in out if not k.startswith("_")]
    out["_overall"] = {
        "n": len(all_gt),
        "gt_acc": float(np.mean(all_gt)) if all_gt else 0.0,
        "ala": float(np.mean(all_ala)) if all_ala else 0.0,
    }
    out["_macro"] = {
        "n_tasks": len(task_keys),
        "gt_acc": float(np.mean([out[k]["gt_acc"] for k in task_keys])) if task_keys else 0.0,
        "ala": float(np.mean([out[k]["ala"] for k in task_keys])) if task_keys else 0.0,
    }
    return out


def persistence_skill(l_model: float, l_copy: float) -> float:
    if not math.isfinite(l_model) or not math.isfinite(l_copy) or l_copy <= 1e-12:
        return 0.0
    return float(1.0 - l_model / l_copy)


def effective_rank(features) -> float:
    x = features.detach().float().cpu().numpy() if torch.is_tensor(features) else np.asarray(features, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.shape[0] < 2:
        return 0.0
    x = x.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    try:
        if x.shape[0] >= x.shape[1]:
            eig = np.linalg.eigvalsh(x.T @ x)
            s = np.sqrt(np.maximum(eig, 0.0))
        else:
            s = np.linalg.svd(x, compute_uv=False)
    except Exception:
        return 0.0
    s = s[np.isfinite(s) & (s > 1e-9 * max(1.0, float(np.max(s)) if s.size else 1.0))]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    ent = float(-(p * np.log(p)).sum())
    return float(math.exp(ent))


# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------

def _audio_src(r: dict) -> torch.Tensor:
    a = r.get("a_ml6")
    if a is None:
        a = r.get("a_sub4")
    if a is None:
        raise KeyError("record has neither 'a_ml6' nor 'a_sub4'")
    return a


def _norm_audio_tensor(a: torch.Tensor, is_ml6: bool, stats: dict, audio_num_layers: int) -> torch.Tensor:
    """a: [T,4,L,768] (ml6) or [T,4,768] (legacy). Returns [T,4,768] for L=1 or [T,4,L,768]."""
    a = a.float()
    if is_ml6:
        if int(audio_num_layers) == 1:
            if "a_mean" in stats and torch.as_tensor(stats["a_mean"]).numel() == LATENT_DIM:
                am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
            else:
                am = stats["a_ml6_mean"].float()[-1]
                as_ = stats["a_ml6_std"].float()[-1].clamp(min=1e-5)
            return (a[:, :, -1, :] - am) / as_
        if "a_ml6_mean" not in stats:
            raise KeyError("stats lacks a_ml6_mean/a_ml6_std for multi-layer audio")
        am = stats["a_ml6_mean"].float()
        as_ = stats["a_ml6_std"].float().clamp(min=1e-5)
        L_avail = int(a.shape[2])
        if L_avail < int(audio_num_layers):
            raise ValueError(f"Requested audio_num_layers={audio_num_layers}, record has L={L_avail}")
        if am.ndim == 1:
            am = am.view(1, -1).expand(int(audio_num_layers), -1)
            as_ = as_.view(1, -1).expand(int(audio_num_layers), -1)
        L = int(audio_num_layers)
        return (a[:, :, :L, :] - am[:L].view(1, 1, L, LATENT_DIM)) / as_[:L].view(1, 1, L, LATENT_DIM)
    if int(audio_num_layers) > 1:
        raise ValueError("audio_num_layers>1 requires a_ml6 records; found legacy a_sub4")
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    return (a - am) / as_


def normalize_clip(r: dict, stats: dict, audio_num_layers: int = 1) -> Tuple[torch.Tensor, torch.Tensor, int]:
    vm, vs = stats["v_mean"].float(), stats["v_std"].float().clamp(min=1e-5)
    is_ml6 = r.get("a_ml6") is not None
    T = int(r.get("num_ticks", r["v_2x2"].shape[0]))
    T = min(T, int(r["v_2x2"].shape[0]), int(_audio_src(r).shape[0]))
    v = (r["v_2x2"][:T].float() - vm) / vs
    a = _norm_audio_tensor(_audio_src(r)[:T], is_ml6, stats, audio_num_layers)
    return v, a, T


def normalize_audio_record(r: dict, stats: dict, audio_num_layers: int = 1) -> Tuple[torch.Tensor, int]:
    is_ml6 = r.get("a_ml6") is not None
    T = int(r.get("num_ticks", _audio_src(r).shape[0]))
    T = min(T, int(_audio_src(r).shape[0]))
    a = _norm_audio_tensor(_audio_src(r)[:T], is_ml6, stats, audio_num_layers)
    return a, T


@torch.no_grad()
def encode_clips(
    model: AVNextVecModel,
    clips: List[dict],
    device: torch.device,
    mode: str = "full",
    batch_size: int = 24,
    return_all_layers: bool = False,
):
    """Encode normalized clips. clips: list of {'v':[T,4,768], 'a':[T,4,768], 'T':T}.

    mode: 'full' | 'v_only' (A masked) | 'a_only' (V masked)
    Returns list per clip: final hidden [T,8,d] or (if return_all_layers) list of [T,8,d].
    """
    model.eval()
    out = []
    n = len(clips)
    for st in range(0, n, batch_size):
        chunk = clips[st : st + batch_size]
        Tmax = max(c["T"] for c in chunk)
        B = len(chunk)
        v = torch.zeros(B, Tmax, N_V, LATENT_DIM, dtype=torch.float32)
        a_shape = tuple(chunk[0]["a"].shape[1:])  # (4,768) or (4,L,768)
        a = torch.zeros((B, Tmax) + a_shape, dtype=torch.float32)
        valid = torch.zeros(B, Tmax, dtype=torch.bool)
        for i, c in enumerate(chunk):
            T = c["T"]
            v[i, :T] = c["v"]
            a[i, :T] = c["a"]
            valid[i, :T] = True
        v = v.to(device)
        a = a.to(device)
        valid = valid.to(device)
        if mode == "full":
            vm = valid
            am = valid
        elif mode == "v_only":
            vm = valid
            am = torch.zeros_like(valid)
        elif mode == "a_only":
            vm = torch.zeros_like(valid)
            am = valid
        else:
            raise ValueError(mode)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.encode(v, a, v_mask=vm, a_mask=am, return_all_layers=return_all_layers)
        if return_all_layers:
            for i, c in enumerate(chunk):
                T = c["T"]
                out.append([layer[i, :T].float().cpu() for layer in h])
        else:
            for i, c in enumerate(chunk):
                T = c["T"]
                out.append(h[i, :T].float().cpu())
    return out


def pool_hidden(h: torch.Tensor, mode: str = "full") -> torch.Tensor:
    """h: [T,8,d] -> pooled [d] (v_only/a_only) or concat [2d] (full)."""
    hv, ha = AVEncoder.split_modalities(h.unsqueeze(0))
    hv = hv[0].mean(dim=(0, 1))
    ha = ha[0].mean(dim=(0, 1))
    if mode == "v_only":
        return hv
    if mode == "a_only":
        return ha
    return torch.cat([hv, ha], dim=-1)


def _baseline_audio_obs(c: dict) -> torch.Tensor:
    """Raw frozen WavLM L12 baseline (for ml6 clips use last layer only for apples-to-apples dims)."""
    a = c["a"]
    if a.ndim == 4:
        a = a[..., -1, :]
    return a


def _raw_ml6_ln_layers(c: dict, stats: Optional[dict]) -> torch.Tensor:
    """Reconstruct raw a_ml6 from standardized clip and apply SALMONN-2 per-token LN per layer.

    Returns [T,4,L,768]. Per-token LayerNorm(768) with no affine matches the Phase 2
    raw probe (scripts/extract_multilayer_wavlm_pilot.py: raw_audio_feature_bank).
    """
    a = c["a"].float()
    if a.ndim != 4:
        raise ValueError("raw_ml6 baseline requires multi-layer a [T,4,L,768]")
    if stats is not None and "a_ml6_mean" in stats:
        am = stats["a_ml6_mean"].float()
        as_ = stats["a_ml6_std"].float().clamp(min=1e-5)
        L = int(a.shape[2])
        a = a * as_[:L].view(1, 1, L, -1) + am[:L].view(1, 1, L, -1)
    L, D = int(a.shape[2]), int(a.shape[-1])
    return torch.stack([F.layer_norm(a[..., i, :], (D,)) for i in range(L)], dim=2)


def baseline_raw_features(
    clips: List[dict],
    mode: str = "full",
    baseline_mode: str = "raw_l12",
    stats: Optional[dict] = None,
) -> torch.Tensor:
    feats = []
    for c in clips:
        vp = c["v"].mean(dim=(0, 1))
        if baseline_mode == "raw_ml6":
            ln = _raw_ml6_ln_layers(c, stats)
            ap = ln.mean(dim=(0, 1)).reshape(-1)  # [L*768] SALMONN-2 concat
        elif baseline_mode == "raw_l12":
            ap = _baseline_audio_obs(c).mean(dim=(0, 1))
        else:
            raise ValueError(f"Unknown baseline_mode {baseline_mode}")
        if mode == "v_only":
            feats.append(vp)
        elif mode == "a_only":
            feats.append(ap)
        else:
            feats.append(torch.cat([vp, ap], dim=-1))
    return torch.stack(feats, dim=0)


def model_pooled_features(model, clips, device, mode="full", batch_size=24) -> torch.Tensor:
    hs = encode_clips(model, clips, device, mode=mode, batch_size=batch_size, return_all_layers=False)
    feats = [pool_hidden(h, mode=mode) for h in hs]
    return torch.stack(feats, dim=0)


# ---------------------------------------------------------------------------
# CREMA-D evaluation
# ---------------------------------------------------------------------------

def eval_cremad(model, is_baseline: bool, clips_tr, clips_va, labels_tr, labels_va, device, meta,
                 baseline_mode: str = "raw_l12", stats: Optional[dict] = None) -> dict:
    n_classes = int(meta["n_classes"])
    y_tr = torch.tensor(labels_tr, dtype=torch.long)
    y_va = torch.tensor(labels_va, dtype=torch.long)
    if is_baseline:
        F_tr = {m: baseline_raw_features(clips_tr, m, baseline_mode=baseline_mode, stats=stats) for m in ("full", "v_only", "a_only")}
        F_va = {m: baseline_raw_features(clips_va, m, baseline_mode=baseline_mode, stats=stats) for m in ("full", "v_only", "a_only")}
    else:
        F_tr = {m: model_pooled_features(model, clips_tr, device, m) for m in ("full", "v_only", "a_only")}
        F_va = {m: model_pooled_features(model, clips_va, device, m) for m in ("full", "v_only", "a_only")}

    res = {"linear": {}, "mlp": {}}
    mlp_full = None
    for probe in ("linear", "mlp"):
        cond_metrics = {}
        for cond in ("full", "v_only", "a_only"):
            head, mu, sd, metrics = fit_probe_head(
                F_tr[cond], y_tr, F_va[cond], y_va, n_classes, probe, device
            )
            cond_metrics[cond] = metrics
            if probe == "mlp" and cond == "full":
                mlp_full = (head, mu, sd)
        full_acc = cond_metrics["full"]["acc"]
        best_single = max(cond_metrics["v_only"]["acc"], cond_metrics["a_only"]["acc"])
        cond_metrics["fusion_gain_acc"] = round(float(full_acc - best_single), 4)
        cond_metrics["fusion_gain_macro_f1"] = round(
            float(cond_metrics["full"]["macro_f1"] - max(cond_metrics["v_only"]["macro_f1"], cond_metrics["a_only"]["macro_f1"])), 4
        )
        res[probe] = cond_metrics

    # Causal Audio-Swap (exact eval_v8 protocol: same sentence, different emotion, 300 val clips)
    val_meta = meta["val_records"]
    swap_j = meta["swap_j"]
    X_va_full = F_va["full"]
    feat_key = "swap_feats"
    if is_baseline:
        swapped_clips = []
        for i, c in enumerate(clips_va):
            j = swap_j[i]
            aj = clips_va[j]["a"]
            T = c["T"]
            if aj.shape[0] > T:
                aj = aj[:T]
            elif aj.shape[0] < T:
                aj = torch.cat([aj, aj[-1:].expand((T - aj.shape[0],) + tuple(aj.shape[1:]))], dim=0)
            swapped_clips.append({"v": c["v"], "a": aj, "T": T})
        X_sw = baseline_raw_features(swapped_clips, "full", baseline_mode=baseline_mode, stats=stats)
    else:
        swapped_clips = []
        for i, c in enumerate(clips_va):
            j = swap_j[i]
            aj = clips_va[j]["a"]
            T = c["T"]
            if aj.shape[0] > T:
                aj = aj[:T]
            elif aj.shape[0] < T:
                aj = torch.cat([aj, aj[-1:].expand((T - aj.shape[0],) + tuple(aj.shape[1:]))], dim=0)
            swapped_clips.append({"v": c["v"], "a": aj, "T": T})
        X_sw = model_pooled_features(model, swapped_clips, device, "full")

    head, mu, sd = mlp_full
    with torch.no_grad():
        pc = head(((X_va_full - mu) / sd).to(device)).argmax(-1).cpu().numpy()
        ps = head(((X_sw - mu) / sd).to(device)).argmax(-1).cpu().numpy()
    yo = np.array(labels_va)
    ya = np.array([labels_va[j] for j in swap_j])
    res["causal_audio_swap"] = {
        "clean_acc": round(float((pc == yo).mean()), 4),
        "any_pred_change": round(float((ps != pc).mean()), 4),
        "audio_flip_to_target": round(float((ps == ya).mean()), 4),
        "retain_orig_label": round(float((ps == yo).mean()), 4),
        "n_val": len(clips_va),
    }
    return res


# ---------------------------------------------------------------------------
# VoxParadox evaluation
# ---------------------------------------------------------------------------

def eval_voxparadox(model, is_baseline: bool, clips, recs, device, batch_size=24,
                     baseline_mode: str = "raw_l12", stats: Optional[dict] = None) -> dict:
    if is_baseline:
        feats = baseline_raw_features(clips, "a_only", baseline_mode=baseline_mode, stats=stats).numpy()
    else:
        X = model_pooled_features(model, clips, device, "a_only", batch_size=batch_size)
        feats = X.numpy()
    probe = run_vox_linear_probe(feats, recs)
    probe["feature_dim"] = int(feats.shape[1])
    return probe


# ---------------------------------------------------------------------------
# val_mt diagnostics
# ---------------------------------------------------------------------------

def _gather_val_tick_features(model, is_baseline: bool, clips, device, batch_size=16,
                              baseline_mode: str = "raw_l12", stats: Optional[dict] = None):
    """Returns per-clip dict with per-tick pooled v/a final features and layer tokens."""
    if is_baseline:
        out = []
        for c in clips:
            T = c["T"]
            v_tick = c["v"].mean(dim=1)  # [T,768]
            if baseline_mode == "raw_ml6":
                ln = _raw_ml6_ln_layers(c, stats)  # [T,4,L,768]
                a_tick_concat = ln.mean(dim=1).reshape(T, -1)  # [T,L*768]
                a_tick_x = ln.mean(dim=1).mean(dim=1)  # [T,768] mean over LN layers (for cosine/retrieval)
                out.append({
                    "v": v_tick, "a": a_tick_concat, "a_xmodal": a_tick_x, "T": T,
                    "raw_v_tokens": c["v"].reshape(T * 4, LATENT_DIM),
                    "raw_a_tokens": ln.reshape(T * 4, -1),
                    "raw_a_tokens_x": ln.mean(dim=2).reshape(T * 4, LATENT_DIM),
                })
            else:
                a_obs = _baseline_audio_obs(c)
                a_tick = a_obs.mean(dim=1)
                out.append({
                    "v": v_tick, "a": a_tick, "a_xmodal": a_tick, "T": T,
                    "raw_v_tokens": c["v"].reshape(T * 4, LATENT_DIM),
                    "raw_a_tokens": a_obs.reshape(T * 4, LATENT_DIM),
                    "raw_a_tokens_x": a_obs.reshape(T * 4, LATENT_DIM),
                })
        return out
    hs_all = encode_clips(model, clips, device, mode="full", batch_size=batch_size, return_all_layers=True)
    out = []
    for c, hs in zip(clips, hs_all):
        T = c["T"]
        final = hs[-1]  # [T,8,d]
        hv, ha = AVEncoder.split_modalities(final.unsqueeze(0))
        hv_tick = hv[0].mean(dim=1)  # [T,d]
        ha_tick = ha[0].mean(dim=1)
        layer_tokens = {idx: hs[idx].reshape(T * 8, -1) for idx in (0, 4, 8) if idx < len(hs)}
        out.append({"v": hv_tick, "a": ha_tick, "T": T, "layer_tokens": layer_tokens})
    return out


def _audio_target_obs(c: dict, model) -> torch.Tensor:
    """[T,4,K*768] audio target observation matching model.audio_target_mode."""
    a = c["a"]
    if a.ndim == 4:
        parts = [a[..., li, :] for li in model.audio_target_layers]
        return torch.cat(parts, dim=-1)
    return a


def eval_val_diagnostics(model, is_baseline: bool, objective: Optional[str], clips, device, stats,
                         baseline_mode: str = "raw_l12") -> dict:
    feats = _gather_val_tick_features(model, is_baseline, clips, device,
                                      baseline_mode=baseline_mode, stats=stats)

    # ---- Effective Rank
    if is_baseline:
        all_v = torch.cat([f["raw_v_tokens"] for f in feats], dim=0)
        all_a = torch.cat([f["raw_a_tokens"] for f in feats], dim=0)
        all_ax = torch.cat([f.get("raw_a_tokens_x", f["raw_a_tokens"]) for f in feats], dim=0)
        er = {
            "baseline_raw": {
                "baseline_mode": baseline_mode,
                "vision_tokens": round(effective_rank(all_v), 2),
                "audio_tokens": round(effective_rank(all_a), 2),
                "concat_tokens": round(effective_rank(torch.cat([all_v, all_ax], dim=0)), 2),
            }
        }
    else:
        er = {}
        for lidx in (0, 4, 8):
            toks = [f["layer_tokens"][lidx] for f in feats if lidx in f["layer_tokens"]]
            if not toks:
                continue
            toks = torch.cat(toks, dim=0)
            vis = toks.reshape(-1, 8, toks.shape[-1])[:, :4].reshape(-1, toks.shape[-1])
            aud = toks.reshape(-1, 8, toks.shape[-1])[:, 4:].reshape(-1, toks.shape[-1])
            er[f"layer_{lidx}"] = {
                "all": round(effective_rank(toks), 2),
                "vision": round(effective_rank(vis), 2),
                "audio": round(effective_rank(aud), 2),
            }

    # ---- Persistence Skill (standardized mean-pooled 4-slot tick space)
    # Prepare per-clip tensors
    if is_baseline:
        # copy baseline only; no learned predictor
        per = {}
        for mod in ("v", "a"):
            for hz in (1, 2):
                target_ticks, copy_ticks = [], []
                for c, f in zip(clips, feats):
                    T = c["T"]
                    if T <= hz:
                        continue
                    x = f[mod].float()  # [T,768] / [T,L*768] tick observation
                    target_ticks.append(x[hz:])
                    copy_ticks.append(x[:-hz])
                if target_ticks:
                    tgt = torch.cat(target_ticks, 0)
                    cpy = torch.cat(copy_ticks, 0)
                    l_copy = float(F.mse_loss(cpy, tgt).item())
                    per[f"{mod}_h{hz}"] = {
                        "persistence_skill": None,
                        "model_mse": None,
                        "copy_mse": l_copy,
                        "n_ticks": int(tgt.shape[0]),
                        "note": "No learned next-vector predictor (raw frozen DINOv2/WavLM baseline).",
                    }
        persistence = per
    else:
        model.eval()
        persistence = {}
        # Obtain final hidden per clip (already in feats tick-level; use encode again to get per-slot h)
        hs_final = encode_clips(model, clips, device, mode="full", batch_size=16, return_all_layers=False)
        for mod in ("v", "a"):
            for hz in (1, 2):
                if objective == "raw_flow" and hz == 2:
                    # only h=1 trained
                    target_ticks, copy_ticks = [], []
                    for c in clips:
                        T = c["T"]
                        if T <= hz:
                            continue
                        x_obs = c["v"] if mod == "v" else _audio_target_obs(c, model)
                        x = x_obs.mean(dim=1)
                        target_ticks.append(x[hz:])
                        copy_ticks.append(x[:-hz])
                    l_copy = float(F.mse_loss(torch.cat(copy_ticks, 0), torch.cat(target_ticks, 0)).item()) if target_ticks else 0.0
                    persistence[f"{mod}_h{hz}"] = {
                        "persistence_skill": None,
                        "model_mse": None,
                        "copy_mse": l_copy,
                        "n_ticks": int(sum(x.shape[0] for x in target_ticks)),
                        "note": "raw_flow is trained for raw next-tick (h=1) only; h=2 not trained.",
                    }
                    continue

                pred_list, target_list, copy_list = [], [], []
                if objective == "jepa_sigreg":
                    dir_idx = 0 if mod == "v" else 3  # VV or AA
                    for c, h in zip(clips, hs_final):
                        T = c["T"]
                        if T <= hz:
                            continue
                        hv, ha = AVEncoder.split_modalities(h.unsqueeze(0))
                        src_pool = (hv[0] if mod == "v" else ha[0]).mean(dim=1)  # [T,d]
                        cond = src_pool[: T - hz].float().to(device)
                        fut_hat, _ = model.jepa_predict(cond, dir_idx, hz)
                        if mod == "v":
                            x = c["v"].mean(dim=1)
                        else:
                            a_last = c["a"][..., -1, :] if c["a"].ndim == 4 else c["a"]
                            x = a_last.mean(dim=1)
                        pred_list.append(fut_hat.float().cpu())
                        target_list.append(x[hz:])
                        copy_list.append(x[: -hz])
                else:
                    # flow runs (raw_flow h=1, delta_flow/delta_flow_xmodal h=1,2)
                    cond_chunks, split_sizes = [], []
                    for c, h in zip(clips, hs_final):
                        T = c["T"]
                        if T <= hz:
                            continue
                        hv, ha = AVEncoder.split_modalities(h.unsqueeze(0))
                        hmod = hv[0] if mod == "v" else ha[0]  # [T,4,d]
                        cc = hmod[: T - hz].reshape(-1, hmod.shape[-1]).float()
                        cond_chunks.append(cc)
                        split_sizes.append(T - hz)
                    if cond_chunks:
                        cond_all = torch.cat(cond_chunks, 0).to(device)
                        hz_arg = None if objective == "raw_flow" else hz
                        if mod == "a" and getattr(model, "audio_target_mode", None) == "all6" and objective != "raw_flow":
                            layer_preds = []
                            for li in model.audio_target_layers:
                                layer_preds.append(
                                    model.sample_flow(
                                        cond_all, "a", horizon=hz_arg, num_steps=8,
                                        num_samples=4, seed=42, layer_idx=int(li),
                                    )
                                )
                            pred_slots = torch.cat(layer_preds, dim=-1)
                        else:
                            pred_slots = model.sample_flow(cond_all, mod, horizon=hz_arg, num_steps=8, num_samples=4, seed=42)
                        pred_slots = pred_slots.float().cpu()
                        # split by clip in same order as cond_chunks
                        valid_clips = [c for c in clips if c["T"] > hz]
                        offset = 0
                        out_dim = int(pred_slots.shape[-1])
                        for c, nt in zip(valid_clips, split_sizes):
                            p = pred_slots[offset : offset + nt * 4].reshape(nt, 4, out_dim).mean(dim=1)
                            offset += nt * 4
                            x_obs = c["v"] if mod == "v" else _audio_target_obs(c, model)
                            x = x_obs.mean(dim=1)  # [T,768] or [T,K*768]
                            if objective != "raw_flow":
                                if mod == "v":
                                    rms = float(model.delta_rms.get(f"v_h{hz}", 1.0))
                                    p = x[:nt] + p * (rms + 1e-4)
                                elif out_dim == LATENT_DIM:
                                    rms = float(model.delta_rms.get(f"a_h{hz}", 1.0))
                                    p = x[:nt] + p * (rms + 1e-4)
                                else:
                                    rms_vec = model.audio_rms_tensor(hz).to(p.device).float()
                                    p = x[:nt] + p * (rms_vec + 1e-4).unsqueeze(0)
                            pred_list.append(p)
                            target_list.append(x[hz:])
                            copy_list.append(x[:nt])
                if not pred_list:
                    persistence[f"{mod}_h{hz}"] = {"persistence_skill": None, "model_mse": None, "copy_mse": None, "n_ticks": 0}
                    continue
                pred = torch.cat(pred_list, 0)
                tgt = torch.cat(target_list, 0)
                cpy = torch.cat(copy_list, 0)
                l_model = float(F.mse_loss(pred, tgt).item())
                l_copy = float(F.mse_loss(cpy, tgt).item())
                persistence[f"{mod}_h{hz}"] = {
                    "persistence_skill": round(persistence_skill(l_model, l_copy), 4),
                    "model_mse": l_model,
                    "copy_mse": l_copy,
                    "n_ticks": int(tgt.shape[0]),
                    "metric": "MSE on standardized mean-pooled 4-slot tick features; deterministic predictor (flow=4-sample 8-step midpoint Euler mean; delta reconstructed x_t+delta*rms; jepa=future predictor output)",
                }
        # sanity copy_mse identical for all
        persistence["_metric_note"] = "Persistence Skill = 1 - L_model/L_copy; >0 beats copy-last-tick baseline. raw_flow h=2 null (trained for h=1 only)."
        persistence["_flow_sampling"] = "fixed seed=42, num_samples=4, num_steps=8, midpoint Euler ODE mean"

    # ---- AV-Sync Accuracy (+/-2 ticks shift) + cosine stats
    X_rows, y_rows, groups = [], [], []
    cos_sync, cos_shift, cos_scores = [], [], []
    rng = np.random.default_rng(42)
    for gi, f in enumerate(feats):
        hv = f["v"].float()  # [T,dv]
        ha = f["a"].float()  # concat probe feature
        ha_x = f.get("a_xmodal", f["a"]).float()  # same-dim feature for cosine / retrieval
        T = f["T"]
        if T < 3:
            continue
        hv_n = F.normalize(hv, dim=-1)
        ha_n = F.normalize(ha_x, dim=-1)
        for t in range(T):
            options = [s for s in (-2, 2) if 0 <= t + s < T]
            if not options:
                continue
            shift = int(options[int(rng.integers(0, len(options)))])
            t2 = t + shift
            X_rows.append(torch.cat([hv[t], ha[t]], dim=-1).numpy())
            y_rows.append(1)
            groups.append(gi)
            cs = float((hv_n[t] * ha_n[t]).sum().item())
            cos_sync.append(cs)
            cos_scores.append(cs)
            X_rows.append(torch.cat([hv[t], ha[t2]], dim=-1).numpy())
            y_rows.append(0)
            groups.append(gi)
            csh = float((hv_n[t] * ha_n[t2]).sum().item())
            cos_shift.append(csh)
            cos_scores.append(csh)
    X = np.stack(X_rows, 0)
    y = np.array(y_rows)
    groups = np.array(groups)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    gkf = GroupKFold(n_splits=min(5, len(set(groups.tolist()))))
    oof = np.zeros_like(y)
    for tr, va in gkf.split(X, y, groups):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xva = sc.transform(X[va])
        clf = LogisticRegression(max_iter=500, C=0.5)
        clf.fit(Xtr, y[tr])
        oof[va] = clf.predict(Xva)
    from sklearn.metrics import roc_auc_score
    cos_scores_np = np.array(cos_scores)
    mid = 0.5 * (float(np.mean(cos_sync)) + float(np.mean(cos_shift)))
    cos_acc_mid = float(((cos_scores_np > mid).astype(int) == y).mean())
    pair_sync = np.array(cos_sync)
    pair_shift = np.array(cos_shift)
    n_pairs = min(len(pair_sync), len(pair_shift))
    cos_pair_acc = float((pair_sync[:n_pairs] > pair_shift[:n_pairs]).mean()) if n_pairs else 0.0
    av_sync = {
        "probe_acc": round(float((oof == y).mean()), 4),
        "n_examples": int(len(y)),
        "n_clips": int(len(feats)),
        "shift_ticks": 2,
        "shift_seconds": 1.0,
        "cosine_synced": round(float(np.mean(cos_sync)), 4),
        "cosine_shifted": round(float(np.mean(cos_shift)), 4),
        "cosine_margin": round(float(np.mean(cos_sync) - np.mean(cos_shift)), 4),
        "cosine_auc": round(float(roc_auc_score(y, cos_scores_np)), 4),
        "cosine_acc_mid": round(cos_acc_mid, 4),
        "cosine_pair_acc": round(cos_pair_acc, 4),
        "protocol": "Out-of-fold GroupKFold(5) logistic regression on concat(pooled V_t, pooled A_t') (linear additive, cannot form V-A interaction); cosine AUC / midpoint-acc / paired-acc directly measure V_t·A_t' alignment. Balanced 1 synced + 1 shifted (+/-2 ticks) per tick.",
    }

    # ---- In-Clip Cross-Modal Retrieval (V->A and A->V, t->t and t->t+1)
    ret = {}
    for direction in ("v2a", "a2v"):
        for offset in (0, 1):
            r1s, r5s = [], []
            n_q = 0
            for f in feats:
                hv = F.normalize(f["v"].float(), dim=-1)
                ha = F.normalize(f.get("a_xmodal", f["a"]).float(), dim=-1)
                T = f["T"]
                if T <= offset:
                    continue
                if direction == "v2a":
                    sim = hv[: T - offset] @ ha.T  # [Q, T]
                else:
                    sim = ha[: T - offset] @ hv.T
                targets = torch.arange(offset, T)
                # rank of target for each query
                for qi in range(sim.shape[0]):
                    s = sim[qi]
                    tgt_score = s[targets[qi]].item()
                    rank = int((s > tgt_score).sum().item())
                    r1s.append(1.0 if rank < 1 else 0.0)
                    r5s.append(1.0 if rank < 5 else 0.0)
                    n_q += 1
            ret[f"{direction}_t{'+' if offset else ''}{offset}"] = {
                "r@1": round(float(np.mean(r1s)), 4) if r1s else 0.0,
                "r@5": round(float(np.mean(r5s)), 4) if r5s else 0.0,
                "n_queries": n_q,
            }

    return {
        "n_clips": len(clips),
        "persistence_skill": persistence,
        "av_sync": av_sync,
        "retrieval": ret,
        "effective_rank": er,
    }


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_cremad_clips(stats: dict, audio_num_layers: int = 1, path: Path = CREMA_PATH):
    data = torch.load(path, map_location="cpu", weights_only=False)
    tr, va = data["train"], data["val"]
    clips_tr, labels_tr = [], []
    clips_va, labels_va = [], []
    for r in tr:
        v, a, T = normalize_clip(r, stats, audio_num_layers)
        clips_tr.append({"v": v, "a": a, "T": T})
        labels_tr.append(int(r["label"]))
    for r in va:
        v, a, T = normalize_clip(r, stats, audio_num_layers)
        clips_va.append({"v": v, "a": a, "T": T})
        labels_va.append(int(r["label"]))
    by_sent = defaultdict(list)
    for i, r in enumerate(va):
        by_sent[r["sentence"]].append(i)
    rng = np.random.default_rng(42)
    swap_j = []
    for i, r in enumerate(va):
        cands = [k for k in by_sent[r["sentence"]] if va[k]["label"] != r["label"]]
        if not cands:
            swap_j.append(i)
        else:
            swap_j.append(int(rng.choice(cands)))
    meta = {
        "n_train": len(tr),
        "n_val": len(va),
        "n_classes": len(data["emo_names"]),
        "emo_names": list(data["emo_names"]),
        "val_records": va,
        "swap_j": swap_j,
    }
    return clips_tr, clips_va, labels_tr, labels_va, meta


def load_voxparadox_clips(stats: dict, audio_num_layers: int = 1, path: Path = VOX_PATH):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    recs, clips = [], []
    for r in raw:
        a, T = normalize_audio_record(r, stats, audio_num_layers)
        # dummy zero vision inputs; model masks V; baseline only uses audio
        v = torch.zeros(T, N_V, LATENT_DIM)
        recs.append({
            "id": r["id"],
            "task_name": r["task_name"],
            "choices": r["choices"],
            "answer_gt": str(r["answer_gt"]).strip(),
            "adversarial_labels": r.get("adversarial_labels") or [],
        })
        clips.append({"v": v, "a": a, "T": T})
    return clips, recs


def load_val_paired_clips(stats: dict, audio_num_layers: int = 1, path: Path = VAL_PATH):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    paired = [
        r for r in raw
        if r.get("has_v", True) and r.get("has_a", True) and r.get("v_2x2") is not None
        and (r.get("a_ml6") is not None or r.get("a_sub4") is not None)
    ]
    clips = []
    for r in paired:
        v, a, T = normalize_clip(r, stats, audio_num_layers)
        clips.append({"v": v, "a": a, "T": T, "clip_id": r.get("clip_id"), "source": r.get("source")})
    return clips


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--audio-num-layers", type=int, default=None)
    ap.add_argument("--ml6-target-mode", choices=["l12", "l4_l12", "all6"], default=None)
    ap.add_argument("--out-json", default=str(ROOT / "docs" / "results" / "av_nextvec_3060_bakeoff.json"))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "runs" / "av_nextvec_3060"))
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--objectives", default=",".join(RUN_OBJECTIVES))
    ap.add_argument("--steps", type=int, default=3500)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    data_dir = Path(args.data_dir)
    paths = resolve_eval_paths(data_dir)
    stats = torch.load(paths["stats"], map_location="cpu", weights_only=False)

    objectives = [o.strip() for o in args.objectives.split(",") if o.strip()]
    models = []
    if not args.skip_baseline:
        models.append((BASELINE_NAME, None, True, "baseline"))
    for obj in objectives:
        ckpt_path = Path(args.ckpt_dir) / obj / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_path}")
        model, payload = load_av_checkpoint(str(ckpt_path), map_location="cpu")
        model.to(device).eval()
        sum_path = Path(args.ckpt_dir) / obj / "train_summary.json"
        train_summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
        log(f"loaded {obj}: step={payload.get('step')} val_loss={payload.get('val_loss')} params={model.parameter_count()}")
        models.append((obj, model, False, payload, train_summary))

    ckpt_layer_sets = {int(m.cfg.audio_num_layers) for e in models if not e[2] for m in [e[1]]}
    if args.audio_num_layers is not None:
        audio_num_layers = int(args.audio_num_layers)
    elif ckpt_layer_sets:
        if len(ckpt_layer_sets) > 1:
            raise ValueError(f"Checkpoints mix audio_num_layers={sorted(ckpt_layer_sets)}; pass --audio-num-layers")
        audio_num_layers = next(iter(ckpt_layer_sets))
    else:
        audio_num_layers = 1
    if ckpt_layer_sets and any(int(e[1].cfg.audio_num_layers) != audio_num_layers for e in models if not e[2]):
        raise ValueError(f"--audio-num-layers={audio_num_layers} mismatches checkpoint(s) {sorted(ckpt_layer_sets)}")
    if args.ml6_target_mode is not None:
        for e in models:
            if not e[2] and e[1].audio_target_mode != args.ml6_target_mode:
                raise ValueError(
                    f"--ml6-target-mode={args.ml6_target_mode} mismatches checkpoint {e[0]} "
                    f"(audio_target_mode={e[1].audio_target_mode})"
                )

    clips_tr, clips_va, labels_tr, labels_va, crema_meta = load_cremad_clips(stats, audio_num_layers, paths["crema"])
    vox_clips, vox_recs = load_voxparadox_clips(stats, audio_num_layers, paths["vox"])
    val_clips = load_val_paired_clips(stats, audio_num_layers, paths["val"])
    log(f"loaded CREMA {len(clips_tr)}/{len(clips_va)}, VoxParadox {len(vox_clips)}, val paired {len(val_clips)} (audio_num_layers={audio_num_layers}, data_dir={data_dir})")

    results = {}
    for entry in models:
        name = entry[0]
        is_baseline = entry[2]
        model = entry[1]
        extra_info = {"is_baseline": is_baseline}
        if not is_baseline:
            payload, train_summary = entry[3], entry[4]
            extra_info.update({
                "objective": payload.get("objective"),
                "step": payload.get("step"),
                "val_loss": payload.get("val_loss"),
                "param_count": payload.get("param_count"),
                "train_summary": train_summary,
                "delta_rms": payload.get("config", {}).get("delta_rms", {}),
            })
        else:
            extra_info.update({"param_count": None, "note": "Raw frozen DINOv2 + WavLM pooled features (no Mimir backbone)"})
        log(f"=== evaluating {name} ===")
        t0 = time.time()
        cremad_res = eval_cremad(model, is_baseline, clips_tr, clips_va, labels_tr, labels_va, device, crema_meta)
        log(f"  CREMA-D done ({time.time()-t0:.1f}s): MLP full={cremad_res['mlp']['full']['acc']:.4f} v={cremad_res['mlp']['v_only']['acc']:.4f} a={cremad_res['mlp']['a_only']['acc']:.4f} gain={cremad_res['mlp']['fusion_gain_acc']:+.4f}")
        t1 = time.time()
        vox_res = eval_voxparadox(model, is_baseline, vox_clips, vox_recs, device, args.batch_size)
        log(f"  VoxParadox done ({time.time()-t1:.1f}s): macro gt={vox_res['_macro']['gt_acc']:.4f} ala={vox_res['_macro']['ala']:.4f}")
        t2 = time.time()
        val_res = eval_val_diagnostics(model, is_baseline, entry[0] if not is_baseline else None, val_clips, device, stats)
        log(f"  val_mt diagnostics done ({time.time()-t2:.1f}s): sync_probe={val_res['av_sync']['probe_acc']:.4f} er_layer8={val_res['effective_rank'].get('layer_8', {})}")
        results[name] = {
            "info": extra_info,
            "cremad": cremad_res,
            "voxparadox": vox_res,
            "val_mt": val_res,
        }
        log(f"  {name} total eval time {time.time()-t0:.1f}s")

    out = {
        "meta": {
            "issue": "mimir/mimir-12",
            "title": "Local RTX 3060 4-Way ~40M Pure Next-Vector AV Encoder Bakeoff",
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": str(device),
            "steps": args.steps,
            "seed": 42,
            "baseline": BASELINE_NAME,
            "objectives": objectives,
            "data_dir": str(data_dir),
            "audio_num_layers": audio_num_layers,
            "cremad_split": {"n_train": crema_meta["n_train"], "n_val": crema_meta["n_val"], "n_classes": crema_meta["n_classes"]},
            "voxparadox": {"n_items": len(vox_recs), "n_tasks": len({r["task_name"] for r in vox_recs})},
            "val_mt": {"n_paired_clips": len(val_clips)},
        },
        "models": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    log(f"saved results -> {out_p}")


if __name__ == "__main__":
    main()
