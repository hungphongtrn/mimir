"""Mimir v5 impactful paper/X metrics:
  1. Cross-Modal Grounding Gain (ΔPPL): PPL(W | W_past) vs PPL(W | V, A, W_past) on Shofo & Qualcomm
  2. Temporal AV-Sync Discrimination Accuracy (AV-Sync): true synced [V, A] vs shifted δ = ±2, ±4 ticks (±1s, ±2s)
  3. Frozen Linear Probe vs Raw Unimodal Encoders on Qualcomm real 3-class cooking labels
     (Instruction=0, Success=1, Feedback=2)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader

from mimir.data_v2 import BPE_PAD
from mimir.data_v3 import MimirV3Dataset, collate_v3
from mimir.data_v5 import load_v5_all
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v4 import MimirV4Config, MimirV4DenseModel


LABEL_MAP = {"Instruction": 0, "Success": 1, "Feedback": 2}
LABEL_NAMES = ["Instruction", "Success", "Feedback"]


@torch.inference_mode()
def eval_delta_ppl(
    model: MimirV4DenseModel, ds: MimirV3Dataset, device: torch.device, has_audio: bool = True
) -> dict:
    """Compare PPL(W | W_past) (V & A masked) vs PPL(W | V, A, W_past) (full multimodal context)."""
    ld = DataLoader(ds, batch_size=24, shuffle=False, collate_fn=collate_v3)
    res = {}
    for label, mode in [("w_only", "text_only"), ("full_mm", "full")]:
        tot_nll, tot_tok = 0.0, 0
        for batch in ld:
            v = batch["vision"].to(device)
            a = batch["audio"].to(device)
            w = batch["text"].to(device)
            ht = batch["has_text"].to(device)
            vt = batch["valid_tick"].to(device)
            bpe = batch["bpe_tgt"].to(device)
            B, T, _ = v.shape
            if mode == "text_only":
                cmask = torch.ones(B, T, 3, dtype=torch.bool, device=device)
                cmask[:, :, CH_TEXT] = False
            else:
                cmask = torch.zeros(B, T, 3, dtype=torch.bool, device=device)
                if not has_audio:
                    cmask[:, :, CH_AUDIO] = True
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
            nv = vt[:, :-1] & vt[:, 1:] & ht[:, 1:]
            if not nv.any():
                continue
            logits, _ = model.subword_lm(h[:, :-1, CH_TEXT][nv].float(), bpe[:, 1:][nv])
            bt = bpe[:, 1:][nv]
            tot_nll += float(F.cross_entropy(logits.reshape(-1, model.cfg.roberta_vocab_size), bt.reshape(-1), ignore_index=BPE_PAD, reduction="sum").item())
            tot_tok += int((bt != BPE_PAD).sum().item())
        nll = tot_nll / max(tot_tok, 1)
        res[label] = {"nll": round(nll, 4), "ppl": round(math.exp(min(nll, 15.0)), 2), "n_tok": tot_tok}
    dppl = res["w_only"]["ppl"] - res["full_mm"]["ppl"]
    pct = 100.0 * dppl / max(res["w_only"]["ppl"], 1e-6)
    res["delta_ppl"] = round(dppl, 2)
    res["pct_reduction"] = round(pct, 2)
    return res


@torch.inference_mode()
def eval_av_sync(
    model: MimirV4DenseModel,
    recs: List[dict],
    stats: dict,
    device: torch.device,
    deltas: tuple[int, ...] = (-4, -2, 2, 4),
) -> dict:
    """Compare fixed-seed Flow MSE on true synced [V, A] vs time-shifted [V, A_{t+delta}]."""
    ds = MimirV3Dataset(recs, stats, max_ticks=64)
    wins = {str(d): 0 for d in deltas}
    tot = {str(d): 0 for d in deltas}
    margins = {str(d): [] for d in deltas}

    def _clip_loss(v, a, w, ht, seed: int) -> float:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Mask W so this measures pure Audio<->Vision temporal sync!
        B, T, _ = v.shape
        cmask = torch.zeros(B, T, 3, dtype=torch.bool, device=device)
        cmask[:, :, CH_TEXT] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
        loss_sum = 0.0
        for ch, tgt in [(CH_VISION, v[:, 1:]), (CH_AUDIO, a[:, 1:])]:
            c = h[:, :-1, ch].float().reshape(-1, h.shape[-1])
            x1 = tgt.float().reshape(-1, 768)
            x0 = torch.randn_like(x1)
            tau = torch.full((x1.shape[0],), 0.5, device=device)
            xt = 0.5 * x0 + 0.5 * x1
            pv = model.next_heads[ch](xt, tau, c)
            loss_sum += float(F.mse_loss(pv, x1 - x0).item())
        return loss_sum * 0.5

    for idx in range(len(ds)):
        it = ds[idx]
        T = it["length"]
        if T < 14:
            continue
        v = it["vision"].unsqueeze(0).to(device)
        a = it["audio"].unsqueeze(0).to(device)
        w = it["text"].unsqueeze(0).to(device)
        ht = it["has_text"].unsqueeze(0).to(device)
        seed = 1000 + idx
        l_true = _clip_loss(v, a, w, ht, seed)
        for d in deltas:
            a_shift = torch.roll(a, shifts=d, dims=1)
            l_shift = _clip_loss(v, a_shift, w, ht, seed)
            if l_true < l_shift:
                wins[str(d)] += 1
            tot[str(d)] += 1
            margins[str(d)].append(l_shift - l_true)

    out = {"by_delta": {}}
    all_w, all_t = 0, 0
    for d in deltas:
        k = str(d)
        acc = wins[k] / max(tot[k], 1)
        out["by_delta"][k] = {"acc": round(acc, 4), "n": tot[k], "mean_margin": round(float(np.mean(margins[k])), 4)}
        all_w += wins[k]
        all_t += tot[k]
    out["overall_acc"] = round(all_w / max(all_t, 1), 4)
    out["n_clips_x_deltas"] = all_t
    return out


def build_qualcomm_probe_data(qc_recs: List[dict], stats: dict, device: torch.device):
    """Map real Qualcomm `text_types` labels (Instruction/Success/Feedback) onto ticks."""
    repo = "qualcomm/qualcomm-interactive-cooking-dataset-ego-mistake-corrections"
    ann_p = hf_hub_download(repo, "annotations/annotations.json", repo_type="dataset")
    anns = json.load(open(ann_p))
    ann_by_vid = {a["video_id"]: a for a in anns}

    # Build lookup for window start time matching extract_features_v3 (win_sec=32.0, max 4 windows)
    # Match each qc_{vid}_w{wi} tick that has text to nearest labeled utterance in that video
    X_raw_tr, y_tr, X_raw_va, y_va = [], [], [], []
    seq_tr, seq_va = [], []  # (rec, tick_indices, labels)

    for r in qc_recs:
        parts = r["clip_id"].split("_")  # qc, GX010021, w0
        vid = parts[1]
        if vid not in ann_by_vid:
            continue
        a = ann_by_vid[vid]
        texts = a.get("texts") or []
        types = a.get("text_types") or []
        # Match tick_texts string prefix against utterance text inside this video
        ut_pairs = []
        for ut, ty in zip(texts, types):
            if ty in LABEL_MAP:
                toks = set(str(ut).lower().strip(".,!?").split())
                if toks:
                    ut_pairs.append((toks, LABEL_MAP[ty]))

        t_idxs, t_lbls = [], []
        for t, tt in enumerate(r["tick_texts"]):
            if not tt.strip():
                continue
            wt = set(tt.lower().strip(".,!?").split())
            best_ov, best_lbl = 0, -1
            for utoks, lbl in ut_pairs:
                ov = len(wt & utoks)
                if ov > best_ov:
                    best_ov = ov
                    best_lbl = lbl
            if best_ov >= 2:
                v_n = (r["vision"][t].float() - stats["vision_mean"]) / stats["vision_std"]
                w_n = (r["text"][t].float() - stats["text_mean"]) / stats["text_std"]
                feat = torch.cat([v_n, w_n], dim=-1)
                if r["is_val"]:
                    X_raw_va.append(feat)
                    y_va.append(best_lbl)
                else:
                    X_raw_tr.append(feat)
                    y_tr.append(best_lbl)
                t_idxs.append(t)
                t_lbls.append(best_lbl)
        if t_idxs:
            if r["is_val"]:
                seq_va.append((r, t_idxs, t_lbls))
            else:
                seq_tr.append((r, t_idxs, t_lbls))

    return (
        torch.stack(X_raw_tr), torch.tensor(y_tr, dtype=torch.long),
        torch.stack(X_raw_va), torch.tensor(y_va, dtype=torch.long),
        seq_tr, seq_va,
    )


def fit_linear_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, X_va: torch.Tensor, y_va: torch.Tensor, device: torch.device) -> dict:
    """Exact L2-regularized multinomial logistic regression probe in PyTorch."""
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-4)
    Xtr = ((X_tr - mu) / sd).to(device)
    Xva = ((X_va - mu) / sd).to(device)
    ytr = y_tr.to(device)
    yva = y_va.to(device)

    best_f1, best_acc, best_wd = 0.0, 0.0, 1.0
    for wd in [0.1, 1.0, 5.0]:
        torch.manual_seed(0)
        head = torch.nn.Linear(Xtr.shape[1], 3).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=wd)
        for _ in range(250):
            opt.zero_grad()
            loss = F.cross_entropy(head(Xtr), ytr)
            loss.backward()
            opt.step()
        with torch.inference_mode():
            pred = head(Xva).argmax(dim=-1)
            acc = float((pred == yva).float().mean().item())
            f1s = []
            for c in range(3):
                tp = float(((pred == c) & (yva == c)).sum().item())
                fp = float(((pred == c) & (yva != c)).sum().item())
                fn = float(((pred != c) & (yva == c)).sum().item())
                f1s.append((2 * tp) / max(2 * tp + fp + fn, 1e-6))
            mf1 = float(np.mean(f1s))
            if mf1 > best_f1:
                best_f1, best_acc, best_wd = mf1, acc, wd
    return {"acc": round(best_acc, 4), "macro_f1": round(best_f1, 4), "wd": best_wd, "n_tr": int(X_tr.shape[0]), "n_va": int(X_va.shape[0])}


@torch.inference_mode()
def extract_model_probe_feats(model: MimirV4DenseModel, seqs, stats: dict, device: torch.device):
    xs, ys = [], []
    for r, t_idxs, t_lbls in seqs:
        T = min(r["num_ticks"], 64)
        v = ((r["vision"][:T].float() - stats["vision_mean"]) / stats["vision_std"]).unsqueeze(0).to(device)
        a = torch.zeros(1, T, 768, device=device)
        ht = r["has_text"][:T].bool().unsqueeze(0).to(device)
        wn = (r["text"][:T].float() - stats["text_mean"]) / stats["text_std"]
        w = torch.where(ht[0].cpu().unsqueeze(-1), wn, torch.zeros_like(wn)).unsqueeze(0).to(device)
        cmask = torch.zeros(1, T, 3, dtype=torch.bool, device=device)
        cmask[:, :, CH_AUDIO] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
        h0 = h[0].float().cpu()
        for ti, lbl in zip(t_idxs, t_lbls):
            if ti < T:
                xs.append(torch.cat([h0[ti, CH_VISION], h0[ti, CH_TEXT]], dim=-1))
                ys.append(lbl)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["v5_medium", "v5_large"])
    parser.add_argument("--out_path", type=str, default="results/v5/extras_v5.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_recs, val_recs, stats, _ = load_v5_all("data/features_v3", "data/features_v5")
    sh_val = MimirV3Dataset([r for r in val_recs if r["source"] == "shofo"], stats, max_ticks=64)
    qc_val = MimirV3Dataset([r for r in val_recs if r["source"] == "qualcomm"], stats, max_ticks=64)
    av_val_recs = [r for r in val_recs if r["source"] in ("shofo", "finevideo")]
    qc_all = [r for r in train_recs + val_recs if r["source"] == "qualcomm"]

    Xtr_r, ytr_r, Xva_r, yva_r, seq_tr, seq_va = build_qualcomm_probe_data(qc_all, stats, device)
    raw_probe = fit_linear_probe(Xtr_r, ytr_r, Xva_r, yva_r, device)
    print(f"Raw [DINOv2, RoBERTa] Qualcomm 3-class Probe: acc={raw_probe['acc']:.4f} macro_f1={raw_probe['macro_f1']:.4f} (n_tr={raw_probe['n_tr']}, n_va={raw_probe['n_va']})")

    report = {"raw_unimodal_probe": raw_probe, "models": {}}
    for rn in args.runs:
        cp = Path("checkpoints") / f"{rn}.pt"
        if not cp.exists():
            print(f"Missing {cp}, skipping.")
            continue
        ck = torch.load(cp, map_location=device, weights_only=False)
        model = MimirV4DenseModel(MimirV4Config(**ck["cfg"])).to(device).eval()
        model.load_state_dict(ck["model_state"])

        dppl_sh = eval_delta_ppl(model, sh_val, device, has_audio=True)
        dppl_qc = eval_delta_ppl(model, qc_val, device, has_audio=False)
        av_sync = eval_av_sync(model, av_val_recs, stats, device)
        Xtr_m, ytr_m = extract_model_probe_feats(model, seq_tr, stats, device)
        Xva_m, yva_m = extract_model_probe_feats(model, seq_va, stats, device)
        probe_m = fit_linear_probe(Xtr_m, ytr_m, Xva_m, yva_m, device)

        report["models"][rn] = {
            "delta_ppl_shofo": dppl_sh,
            "delta_ppl_qualcomm": dppl_qc,
            "av_sync": av_sync,
            "qualcomm_probe": probe_m,
        }
        print(f"\n=== {rn} ===")
        print(f"  ΔPPL Shofo   : W-only={dppl_sh['w_only']['ppl']:.1f} -> Full={dppl_sh['full_mm']['ppl']:.1f} ({dppl_sh['pct_reduction']:+.1f}%)")
        print(f"  ΔPPL Qualcomm: W-only={dppl_qc['w_only']['ppl']:.1f} -> Full={dppl_qc['full_mm']['ppl']:.1f} ({dppl_qc['pct_reduction']:+.1f}%)")
        print(f"  AV-Sync Acc  : overall={av_sync['overall_acc']:.3f} | by_delta=" + ", ".join(f"{k}:{v['acc']:.3f}" for k, v in av_sync["by_delta"].items()))
        print(f"  Linear Probe : acc={probe_m['acc']:.4f} macro_f1={probe_m['macro_f1']:.4f} (vs raw {raw_probe['acc']:.4f}/{raw_probe['macro_f1']:.4f})")

    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
