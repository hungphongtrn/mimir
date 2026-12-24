"""Mimir v7: Prosodic Emotion (CREMA-D speaker-disjoint) + Proactive Intervention (Qualcomm video-disjoint).

1. CREMA-D 6-class emotion (Angry, Disgust, Fear, Happy, Neutral, Sad) — exact same 12 sentences!
   Compares Linear & 2-layer MLP probes on:
     - Text-Only (W: RoBERTa)
     - Audio-Only (A: WavLM)
     - Vision-Only (V: DINOv2)
     - Static Concat ([V, A, W] raw)
     - Mimir 58.5M (v5_medium Flow, v6_det_mse, v6_rvq_ce best mid-layer h_t)
2. Qualcomm Proactive Intervention (predict P(Feedback within next 1.0-2.0s) at every 2 Hz tick t):
   Reports AUROC, Macro-F1, Accuracy, Mean Lead Time vs Raw Static [DINOv2, RoBERTa].
3. Measures real wall-clock RTX 3060 latency (ms / 0.5s tick).
4. Saves full per-tick telemetry JSONs in results/v7/telemetry/ for 1x demo rendering.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from mimir.data_v5 import load_v5_all
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION, build_block_causal_mask
from mimir.model_v4 import MimirV4Config, MimirV4DenseModel
from mimir.model_v6 import MimirV6DetMSE, MimirV6RVQ
from mimir.rvq import ResidualVQ


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U
    wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(wins / (len(pos) * len(neg)))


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
    class_weight: torch.Tensor | None = None,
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
        if n_classes == 2:
            metrics["auroc"] = round(compute_auroc(yn, probs[:, 1]), 4)
    return head, mu, sd, metrics


@torch.inference_mode()
def extract_mimir_seq_hidden(model, paradigm, rvqs, v, a, w, ht, layer_idx: int, device: torch.device):
    """Return [T, 3, d_model] at specified layer_idx (or -1 for final_norm)."""
    B, T, _ = v.shape
    vi, ai, wi = v.to(device), a.to(device), w.to(device)
    htd = ht.to(device)
    if paradigm == "rvq_ce":
        _, vi = rvqs[0].encode(vi.reshape(-1, 768))
        _, ai = rvqs[1].encode(ai.reshape(-1, 768))
        _, wi = rvqs[2].encode(wi.reshape(-1, 768))
        vi, ai, wi = vi.view(B, T, 768), ai.view(B, T, 768), wi.view(B, T, 768)

    vt = model.in_projs[CH_VISION](vi)
    at = model.in_projs[CH_AUDIO](ai)
    wt = model.in_projs[CH_TEXT](wi)
    wt = torch.where(htd.unsqueeze(-1), wt, model.silence_token.view(1, 1, -1).to(wt.dtype))
    toks = torch.stack([vt, at, wt], dim=2)
    # Mask absent audio (e.g. Qualcomm)
    is_zero_a = (a.abs().sum(dim=-1) == 0).to(device)
    if is_zero_a.any():
        cm = torch.zeros(B, T, 3, dtype=torch.bool, device=device)
        cm[:, :, CH_AUDIO] = is_zero_a
        toks = torch.where(cm.unsqueeze(-1), model.mask_tokens.view(1, 1, 3, -1).to(toks.dtype), toks)
    toks = toks + model.channel_emb.view(1, 1, 3, -1).to(toks.dtype)
    x = toks.view(B, T * 3, model.cfg.d_model)
    mask = build_block_causal_mask(T, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for li, blk in enumerate(model.blocks):
            x, _ = blk(x, mask)
            if li == layer_idx:
                return x.view(B, T, 3, -1).float().cpu()
        return model.final_norm(x).view(B, T, 3, -1).float().cpu()


def run_cremad_benchmark(models_dict, stats, rvqs, device: torch.device, tel_dir: Path) -> dict:
    data = torch.load("data/features_v7_prosody/cremad.pt", weights_only=False)
    tr, va = data["train"], data["val"]
    emo_names = data["emo_names"]

    def _raw_clip(r):
        vn = (r["vision"].float() - stats["vision_mean"]) / stats["vision_std"]
        an = (r["audio"].float() - stats["audio_mean"]) / stats["audio_std"]
        ht = r["has_text"].bool()
        wn = (r["text"].float() - stats["text_mean"]) / stats["text_std"]
        wn = torch.where(ht.unsqueeze(-1), wn, torch.zeros_like(wn))
        return vn, an, wn, ht

    # Clip-level pooled features for raw baselines
    Xv_tr, Xa_tr, Xw_tr, Xc_tr, y_tr = [], [], [], [], []
    Xv_va, Xa_va, Xw_va, Xc_va, y_va = [], [], [], [], []
    raw_va_tick_w = []  # per-tick text-only for live demo comparison!

    for split_recs, lv, la, lw, lc, ly in [(tr, Xv_tr, Xa_tr, Xw_tr, Xc_tr, y_tr), (va, Xv_va, Xa_va, Xw_va, Xc_va, y_va)]:
        for r in split_recs:
            vn, an, wn, ht = _raw_clip(r)
            vp, ap = vn.mean(0), an.mean(0)
            wp = wn[ht].mean(0) if ht.any() else torch.zeros(768)
            lv.append(vp); la.append(ap); lw.append(wp); lc.append(torch.cat([vp, ap, wp], -1)); ly.append(r["label"])
            if split_recs is va:
                raw_va_tick_w.append(wn)

    Xv_tr, Xa_tr, Xw_tr, Xc_tr, y_tr = torch.stack(Xv_tr), torch.stack(Xa_tr), torch.stack(Xw_tr), torch.stack(Xc_tr), torch.tensor(y_tr)
    Xv_va, Xa_va, Xw_va, Xc_va, y_va = torch.stack(Xv_va), torch.stack(Xa_va), torch.stack(Xw_va), torch.stack(Xc_va), torch.tensor(y_va)

    res = {"emo_names": emo_names, "n_train": len(tr), "n_val": len(va), "baselines": {}, "mimir": {}}
    print("\n=== Part 1: CREMA-D 6-Class Prosodic Emotion (Speaker-Disjoint) ===")
    w_head = None
    for name, Xtr, Xva in [("Text_Only_W", Xw_tr, Xw_va), ("Vision_Only_V", Xv_tr, Xv_va), ("Audio_Only_A", Xa_tr, Xa_va), ("Static_Concat_VAW", Xc_tr, Xc_va)]:
        _, _, _, m_lin = fit_probe_head(Xtr, y_tr, Xva, y_va, 6, "linear", device)
        hd_mlp, mu_m, sd_m, m_mlp = fit_probe_head(Xtr, y_tr, Xva, y_va, 6, "mlp", device)
        res["baselines"][name] = {"linear": m_lin, "mlp": m_mlp}
        print(f"  {name:18s} | lin={m_lin['acc']:.4f} (f1={m_lin['macro_f1']:.4f}) | mlp={m_mlp['acc']:.4f} (f1={m_mlp['macro_f1']:.4f})")
        if name == "Text_Only_W":
            w_head = (hd_mlp, mu_m, sd_m)

    # Extract Mimir 58.5M hidden states (mid-layer L5/10 -> idx 4!)
    best_mimir_name, best_mimir_acc, best_mimir_bundle = "", -1.0, None
    for mname, (model, par, l_idx) in models_dict.items():
        Htr, Hva = [], []
        va_tick_h = []
        for split_recs, out_l in [(tr, Htr), (va, Hva)]:
            for r in split_recs:
                vn, an, wn, ht = _raw_clip(r)
                h = extract_mimir_seq_hidden(model, par, rvqs if par == "rvq_ce" else None, vn.unsqueeze(0), an.unsqueeze(0), wn.unsqueeze(0), ht.unsqueeze(0), l_idx, device)[0]
                hf = h.reshape(h.shape[0], -1)  # [T, 3*512]
                out_l.append(hf.mean(0))
                if split_recs is va:
                    va_tick_h.append(hf)
        Xtr_m, Xva_m = torch.stack(Htr), torch.stack(Hva)
        _, _, _, m_lin = fit_probe_head(Xtr_m, y_tr, Xva_m, y_va, 6, "linear", device)
        hd_m, mu_m, sd_m, m_mlp = fit_probe_head(Xtr_m, y_tr, Xva_m, y_va, 6, "mlp", device)
        res["mimir"][mname] = {"layer": f"L{l_idx+1}/10", "linear": m_lin, "mlp": m_mlp}
        print(f"  Mimir {mname:12s} | lin={m_lin['acc']:.4f} (f1={m_lin['macro_f1']:.4f}) | mlp={m_mlp['acc']:.4f} (f1={m_mlp['macro_f1']:.4f})")
        if m_mlp["acc"] > best_mimir_acc:
            best_mimir_acc = m_mlp["acc"]
            best_mimir_name = mname
            best_mimir_bundle = (hd_m, mu_m, sd_m, va_tick_h)

    # Save per-tick telemetry for demo clips
    hd_w, mu_w, sd_w = w_head
    hd_m, mu_m, sd_m, va_tick_h = best_mimir_bundle
    demo_telemetry = {}
    for emo_k, mp4_p in data["saved_demos"].items():
        cid = Path(mp4_p).stem.replace("cremad_", "")
        idx = next((i for i, r in enumerate(va) if r["clip_id"] == cid), None)
        if idx is None:
            continue
        r = va[idx]
        with torch.inference_mode():
            # Causal cumulative mean at each tick t for realistic 1x streaming telemetry!
            pw_ticks, pm_ticks = [], []
            for t in range(r["num_ticks"]):
                wc = raw_va_tick_w[idx][: t + 1]
                htc = r["has_text"][: t + 1].bool()
                wv = wc[htc].mean(0, keepdim=True) if htc.any() else torch.zeros(1, 768)
                pw = F.softmax(hd_w(((wv - mu_w) / sd_w).to(device)), dim=-1)[0].cpu().tolist()
                hv = va_tick_h[idx][: t + 1].mean(0, keepdim=True)
                pm = F.softmax(hd_m(((hv - mu_m) / sd_m).to(device)), dim=-1)[0].cpu().tolist()
                pw_ticks.append([round(x, 4) for x in pw])
                pm_ticks.append([round(x, 4) for x in pm])
        demo_telemetry[emo_k] = {
            "clip_id": cid,
            "video_path": mp4_p,
            "sentence": r["sentence"],
            "gt_emo": emo_names[r["label"]],
            "gt_idx": int(r["label"]),
            "num_ticks": int(r["num_ticks"]),
            "tick_texts": r["tick_texts"],
            "mimir_model": best_mimir_name,
            "mimir_probs": pm_ticks,
            "text_only_probs": pw_ticks,
        }
    with open(tel_dir / "prosody_telemetry.json", "w") as f:
        json.dump(demo_telemetry, f, indent=2)
    res["best_mimir_model"] = best_mimir_name
    return res


def run_qualcomm_proactive(models_dict, stats, rvqs, device: torch.device, tel_dir: Path) -> dict:
    """Proactive Future Intervention: predict P(Feedback in [t+1.0s, t+2.0s]) at every 2 Hz tick t."""
    train_recs, val_recs, _, _ = load_v5_all("data/features_v3", "data/features_v5")
    qc_tr = [r for r in train_recs if r["source"] == "qualcomm"]
    qc_va = [r for r in val_recs if r["source"] == "qualcomm"]

    repo = "qualcomm/qualcomm-interactive-cooking-dataset-ego-mistake-corrections"
    ann_p = hf_hub_download(repo, "annotations/annotations.json", repo_type="dataset")
    anns = {a["video_id"]: a for a in json.load(open(ann_p))}

    def _feedback_mask(r) -> np.ndarray:
        T = min(r["num_ticks"], 64)
        fb = np.zeros(T, dtype=np.int64)
        vid = r["clip_id"].split("_")[1]
        if vid not in anns:
            return fb
        a = anns[vid]
        fb_toks = [set(str(ut).lower().strip(".,!?").split()) for ut, ty in zip(a["texts"], a["text_types"]) if ty == "Feedback"]
        for t in range(T):
            tt = r["tick_texts"][t].strip()
            if not tt:
                continue
            wt = set(tt.lower().strip(".,!?").split())
            if any(len(wt & ft) >= 2 for ft in fb_toks):
                fb[t] = 1
        return fb

    def _build_future_labels(fb: np.ndarray) -> np.ndarray:
        # y[t] = 1 iff Feedback occurs in ticks [t+2, t+4] (= [t+1.0s, t+2.0s])
        T = len(fb)
        y = np.zeros(T, dtype=np.int64)
        for t in range(T):
            hi = min(T, t + 5)
            lo = min(T, t + 2)
            if lo < hi and fb[lo:hi].any():
                y[t] = 1
        return y

    def _raw_clip(r):
        T = min(r["num_ticks"], 64)
        vn = (r["vision"][:T].float() - stats["vision_mean"]) / stats["vision_std"]
        an = torch.zeros(T, 768)
        ht = r["has_text"][:T].bool()
        wn = (r["text"][:T].float() - stats["text_mean"]) / stats["text_std"]
        wn = torch.where(ht.unsqueeze(-1), wn, torch.zeros_like(wn))
        return vn, an, wn, ht, T

    # Raw features & labels
    Xr_tr, yr_tr, Xr_va, yr_va = [], [], [], []
    va_meta = []
    for recs, Xl, yl in [(qc_tr, Xr_tr, yr_tr), (qc_va, Xr_va, yr_va)]:
        for r in recs:
            vn, an, wn, ht, T = _raw_clip(r)
            fb = _feedback_mask(r)
            y = _build_future_labels(fb)
            if recs is qc_va:
                va_meta.append((r, fb, y, torch.cat([vn, wn], -1)))
            Xl.append(torch.cat([vn, wn], -1))
            yl.append(torch.from_numpy(y))

    Xr_tr_t, yr_tr_t = torch.cat(Xr_tr), torch.cat(yr_tr)
    Xr_va_t, yr_va_t = torch.cat(Xr_va), torch.cat(yr_va)
    pos_rate = float(yr_tr_t.float().mean().item())
    cw = torch.tensor([1.0, (1.0 - pos_rate) / max(pos_rate, 1e-4)])
    print(f"\n=== Part 2: Qualcomm Proactive Intervention (Feedback in +1.0..+2.0s) | pos_rate={pos_rate:.3f} ===")

    hd_raw, mu_raw, sd_raw, m_raw = fit_probe_head(Xr_tr_t, yr_tr_t, Xr_va_t, yr_va_t, 2, "mlp", device, class_weight=cw)
    print(f"  Raw [DINOv2, RoBERTa]: acc={m_raw['acc']:.4f} f1={m_raw['macro_f1']:.4f} auroc={m_raw['auroc']:.4f}")
    res = {"pos_rate_train": round(pos_rate, 4), "raw_static": m_raw, "mimir": {}}

    best_name, best_auroc, best_bundle = "", -1.0, None
    for mname, (model, par, l_idx) in models_dict.items():
        Htr, Hva = [], []
        va_clip_h = []
        for recs, Hl in [(qc_tr, Htr), (qc_va, Hva)]:
            for r in recs:
                vn, an, wn, ht, T = _raw_clip(r)
                h = extract_mimir_seq_hidden(model, par, rvqs if par == "rvq_ce" else None, vn.unsqueeze(0), an.unsqueeze(0), wn.unsqueeze(0), ht.unsqueeze(0), l_idx, device)[0]
                hf = torch.cat([h[:, CH_VISION], h[:, CH_TEXT]], -1)
                Hl.append(hf)
                if recs is qc_va:
                    va_clip_h.append(hf)
        hd_m, mu_m, sd_m, mm = fit_probe_head(torch.cat(Htr), yr_tr_t, torch.cat(Hva), yr_va_t, 2, "mlp", device, class_weight=cw)
        res["mimir"][mname] = {"layer": f"L{l_idx+1}/10", **mm}
        print(f"  Mimir {mname:12s}: acc={mm['acc']:.4f} f1={mm['macro_f1']:.4f} auroc={mm['auroc']:.4f}")
        if mm["auroc"] > best_auroc:
            best_auroc = mm["auroc"]
            best_name = mname
            best_bundle = (hd_m, mu_m, sd_m, va_clip_h)

    # Save telemetry for top 3 val clips containing clear feedback transitions
    hd_m, mu_m, sd_m, va_clip_h = best_bundle
    leads_m, leads_r = [], []
    candidates = []
    for i, (r, fb, y, x_raw) in enumerate(va_meta):
        with torch.inference_mode():
            pm = F.softmax(hd_m(((va_clip_h[i] - mu_m) / sd_m).to(device)), dim=-1)[:, 1].cpu().numpy()
            pr = F.softmax(hd_raw(((x_raw - mu_raw) / sd_raw).to(device)), dim=-1)[:, 1].cpu().numpy()
        onsets = [t for t in range(2, len(fb)) if fb[t] == 1 and fb[t - 1] == 0]
        for on in onsets:
            # Earliest tick in [on-6, on] crossing 0.5
            lo = max(0, on - 6)
            hm = [t for t in range(lo, on + 1) if pm[t] >= 0.5]
            hr = [t for t in range(lo, on + 1) if pr[t] >= 0.5]
            if hm:
                leads_m.append((on - hm[0]) * 0.5)
            if hr:
                leads_r.append((on - hr[0]) * 0.5)
        if onsets and len(r["clip_id"]) > 0:
            score = len(onsets) + float(pm.max() - pm.min())
            candidates.append((score, r, fb, pm, pr, onsets))

    res["mean_lead_time_sec"] = {
        "mimir": round(float(np.mean(leads_m)) if leads_m else 0.0, 2),
        "raw": round(float(np.mean(leads_r)) if leads_r else 0.0, 2),
        "mimir_model": best_name,
    }
    print(f"  Mean Lead Time before Feedback onset: Mimir={res['mean_lead_time_sec']['mimir']}s vs Raw={res['mean_lead_time_sec']['raw']}s")

    candidates.sort(reverse=True, key=lambda z: z[0])
    chosen = []
    seen_vids = set()
    for _, r, fb, pm, pr, onsets in candidates:
        vid = r["clip_id"].split("_")[1]
        if vid in seen_vids:
            continue
        seen_vids.add(vid)
        chosen.append({
            "clip_id": r["clip_id"],
            "video_id": vid,
            "num_ticks": len(fb),
            "tick_texts": r["tick_texts"][: len(fb)],
            "gt_feedback": [int(x) for x in fb.tolist()],
            "onsets": [int(x) for x in onsets],
            "mimir_model": best_name,
            "mimir_probs": [round(float(x), 4) for x in pm.tolist()],
            "raw_probs": [round(float(x), 4) for x in pr.tolist()],
        })
        if len(chosen) >= 3:
            break
    with open(tel_dir / "proactive_telemetry.json", "w") as f:
        json.dump(chosen, f, indent=2)
    return res


@torch.inference_mode()
def benchmark_latency(model, device: torch.device) -> dict:
    v = torch.randn(1, 20, 768, device=device)
    a = torch.randn(1, 20, 768, device=device)
    w = torch.randn(1, 20, 768, device=device)
    ht = torch.ones(1, 20, dtype=torch.bool, device=device)
    # Warmup
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.encode_sequence(v, a, w, ht)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    N = 100
    for _ in range(N):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.encode_sequence(v, a, w, ht)
    torch.cuda.synchronize()
    ms_per_pass = (time.perf_counter() - t0) * 1000.0 / N
    return {"ms_per_20tick_forward": round(ms_per_pass, 2), "realtime_budget_ms": 500.0, "headroom_x": round(500.0 / max(ms_per_pass, 0.01), 1)}


def main():
    device = torch.device("cuda")
    tel_dir = Path("results/v7/telemetry")
    tel_dir.mkdir(parents=True, exist_ok=True)
    _, _, stats, _ = load_v5_all("data/features_v3", "data/features_v5")

    rvq_ckpt = torch.load("checkpoints/v6_rvq_codebooks.pt", map_location=device, weights_only=False)
    rvqs = []
    for nm in ("V", "A", "W"):
        q = ResidualVQ(n_levels=4, n_codes=1024, dim=768).to(device).eval()
        q.load_state_dict(rvq_ckpt["rvq"][nm])
        rvqs.append(q)

    models_dict = {}
    for name, par, path, l_idx in [
        ("v5_medium", "flow", "checkpoints/v5_medium.pt", 4),
        ("v6_det_mse", "det_mse", "checkpoints/v6_det_mse.pt", 4),
        ("v6_rvq_ce", "rvq_ce", "checkpoints/v6_rvq_ce.pt", 6),
    ]:
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = MimirV4Config(**ck["cfg"])
        if par == "flow":
            m = MimirV4DenseModel(cfg).to(device).eval()
        elif par == "det_mse":
            m = MimirV6DetMSE(cfg).to(device).eval()
        else:
            m = MimirV6RVQ(cfg).to(device).eval()
        m.load_state_dict(ck["model_state"])
        models_dict[name] = (m, par, l_idx)

    lat = benchmark_latency(models_dict["v6_det_mse"][0], device)
    print(f"Real RTX 3060 Inference Latency: {lat['ms_per_20tick_forward']} ms / 0.5s tick ({lat['headroom_x']}x faster than 1x real-time!)")

    emo_res = run_cremad_benchmark(models_dict, stats, rvqs, device, tel_dir)
    pro_res = run_qualcomm_proactive(models_dict, stats, rvqs, device, tel_dir)

    report = {"latency_rtx3060": lat, "cremad_prosody": emo_res, "qualcomm_proactive": pro_res}
    with open("results/v7/eval_v7.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved -> results/v7/eval_v7.json")


if __name__ == "__main__":
    main()
