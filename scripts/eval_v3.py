"""Hard, non-flattering evaluation suite for Mimir v3.

1. Within-Clip Multi-Horizon Future Retrieval (t+0.5s, t+1.5s, t+3.0s) vs. Copy-Previous
   - Pool drawn STRICTLY from other ticks inside the SAME video!
   - Autoregressive rollout for k=1, 3, 6 ticks.
2. Clean Cross-Modal Grounding (cross-clip pool=128 AND within-clip R@5) on Shofo & Qualcomm.
3. Language Fluency & Text Gravity Well Check:
   - CausalSubwordLMHead Perplexity & Top-5 BPE token accuracy on Qualcomm, Shofo, TinyStories.
   - Qualitative next-tick BPE generations.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from mimir.data_v2 import BPE_PAD
from mimir.data_v3 import MimirV3Dataset, collate_v3, load_v3_all
from mimir.eval_metrics import compute_retrieval_at_k
from mimir.model import CH_AUDIO, CH_NAMES, CH_TEXT, CH_VISION
from mimir.model_v3 import MimirV3Config, MimirV3MoTModel


def _within_clip_ranks(preds: torch.Tensor, bank: torch.Tensor, target_idxs: List[int]) -> dict:
    """Compute R@1, R@5, MRR retrieving target_idxs[i] strictly from `bank` (same clip!)."""
    pn = F.normalize(preds.float(), dim=-1)
    bn = F.normalize(bank.float(), dim=-1)
    sims = pn @ bn.T  # [Q, T]
    ranks = []
    for i, gt in enumerate(target_idxs):
        r = int((sims[i] > sims[i, gt]).sum().item()) + 1  # 1-indexed
        ranks.append(r)
    ra = np.array(ranks, dtype=np.float64)
    return {
        "R@1": float(np.mean(ra <= 1)),
        "R@5": float(np.mean(ra <= 5)),
        "MRR": float(np.mean(1.0 / ra)),
        "n": len(ranks),
    }


@torch.inference_mode()
def predict_channel(model: MimirV3MoTModel, hc: torch.Tensor, ch: int, flow_steps: int = 12) -> torch.Tensor:
    if model.cfg.head_type == "det":
        return model.next_heads[ch](hc)
    gen = torch.Generator(device=hc.device).manual_seed(42)
    noise = torch.randn(hc.shape[0], 768, device=hc.device, dtype=hc.dtype, generator=gen)
    return model.next_heads[ch].sample(hc, num_steps=flow_steps, noise=noise)


@torch.inference_mode()
def eval_within_clip_multi_horizon(
    model: MimirV3MoTModel,
    ds: MimirV3Dataset,
    device: torch.device,
    horizons: Tuple[int, ...] = (1, 3, 6),
    is_copy_prev: bool = False,
) -> Dict:
    """Autoregressive within-clip future retrieval at k=1 (0.5s), k=3 (1.5s), k=6 (3.0s)."""
    model.eval()
    max_k = max(horizons)
    out: Dict[str, Dict[str, list]] = {
        ch: {str(k): [] for k in horizons} for ch in CH_NAMES
    }

    for idx in range(len(ds)):
        it = ds[idx]
        T = it["length"]
        if T <= max_k + 6:
            continue
        has_v, has_a, has_w = it["has_v"], it["has_a"], it["has_w"]
        v0 = it["vision"].unsqueeze(0).to(device)
        a0 = it["audio"].unsqueeze(0).to(device)
        w0 = it["text"].unsqueeze(0).to(device)
        ht0 = it["has_text"].unsqueeze(0).to(device)

        bank_v = v0[0].cpu()
        bank_a = a0[0].cpu()
        bank_w = w0[0].cpu()

        # Evaluate starting ticks t_s in [2, T - max_k - 1] (stride 2 for speed)
        starts = list(range(2, T - max_k, 2))
        if not starts:
            continue

        if is_copy_prev:
            for k in horizons:
                tgts = [s + k for s in starts]
                if has_v:
                    out["V"][str(k)].append(_within_clip_ranks(bank_v[starts], bank_v, tgts))
                if has_a:
                    out["A"][str(k)].append(_within_clip_ranks(bank_a[starts], bank_a, tgts))
                if has_w:
                    act = [(s, s + k) for s in starts if bool(it["has_text"][s + k])]
                    if act:
                        out["W"][str(k)].append(_within_clip_ranks(bank_w[[x[0] for x in act]], bank_w, [x[1] for x in act]))
            continue

        # Precompute absent-modality base mask
        base_absent = torch.tensor([not has_v, not has_a, not has_w], dtype=torch.bool, device=device)

        # Autoregressive rollout from each start tick (batched across starts for speed!)
        max_len = max(s + max_k + 1 for s in starts)
        for s in starts:
            cv = v0[:, : s + 1].clone()
            ca = a0[:, : s + 1].clone()
            cw = w0[:, : s + 1].clone()
            cht = ht0[:, : s + 1].clone()

            preds_by_k: Dict[int, Dict[int, torch.Tensor]] = {}
            for step in range(1, max_k + 1):
                cur_T = cv.shape[1]
                cmask = base_absent.view(1, 1, 3).expand(1, cur_T, 3)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h, _ = model.encode_sequence(cv, ca, cw, cht, channel_mask=cmask)
                h_last = h[0, -1].float()  # [3, d_model]
                pv = predict_channel(model, h_last[CH_VISION : CH_VISION + 1], CH_VISION) if has_v else torch.zeros(1, 768, device=device)
                pa = predict_channel(model, h_last[CH_AUDIO : CH_AUDIO + 1], CH_AUDIO) if has_a else torch.zeros(1, 768, device=device)
                pw = predict_channel(model, h_last[CH_TEXT : CH_TEXT + 1], CH_TEXT) if has_w else torch.zeros(1, 768, device=device)
                if step in horizons:
                    preds_by_k[step] = {CH_VISION: pv.cpu(), CH_AUDIO: pa.cpu(), CH_TEXT: pw.cpu()}
                # Feed predicted vectors back into sequence!
                cv = torch.cat([cv, pv.unsqueeze(0).to(cv.dtype)], dim=1)
                ca = torch.cat([ca, pa.unsqueeze(0).to(ca.dtype)], dim=1)
                cw = torch.cat([cw, pw.unsqueeze(0).to(cw.dtype)], dim=1)
                cht = torch.cat([cht, torch.ones(1, 1, dtype=torch.bool, device=device) & has_w], dim=1)

            for k in horizons:
                tgt = s + k
                if has_v:
                    out["V"][str(k)].append(_within_clip_ranks(preds_by_k[k][CH_VISION], bank_v, [tgt]))
                if has_a:
                    out["A"][str(k)].append(_within_clip_ranks(preds_by_k[k][CH_AUDIO], bank_a, [tgt]))
                if has_w and bool(it["has_text"][tgt]):
                    out["W"][str(k)].append(_within_clip_ranks(preds_by_k[k][CH_TEXT], bank_w, [tgt]))

    # Aggregate means weighted by n
    summary: Dict[str, Dict[str, dict]] = {}
    for ch in CH_NAMES:
        summary[ch] = {}
        for k in horizons:
            items = out[ch][str(k)]
            if not items:
                summary[ch][str(k)] = {"R@1": 0.0, "R@5": 0.0, "MRR": 0.0, "n": 0}
                continue
            tot_n = sum(x["n"] for x in items)
            summary[ch][str(k)] = {
                "R@1": sum(x["R@1"] * x["n"] for x in items) / tot_n,
                "R@5": sum(x["R@5"] * x["n"] for x in items) / tot_n,
                "MRR": sum(x["MRR"] * x["n"] for x in items) / tot_n,
                "n": tot_n,
            }
    return summary


@torch.inference_mode()
def eval_cross_modal(
    model: MimirV3MoTModel, ds: MimirV3Dataset, device: torch.device, pool_size: int = 128
) -> Dict:
    """Evaluate cross-modal prediction (cross-clip pool=128 AND within-clip R@5)."""
    model.eval()
    loader = DataLoader(ds, batch_size=24, shuffle=False, collate_fn=collate_v3, num_workers=0)
    pairs = [
        ("A->V", "audio_only", CH_VISION),
        ("A->W", "audio_only", CH_TEXT),
        ("V->A", "vision_only", CH_AUDIO),
        ("V->W", "vision_only", CH_TEXT),
        ("W->A", "text_only", CH_AUDIO),
        ("W->V", "text_only", CH_VISION),
    ]
    res: Dict = {}
    for pname, mode, tgt_ch in pairs:
        all_p, all_t = [], []
        wc_list = []
        for batch in loader:
            v = batch["vision"].to(device)
            a = batch["audio"].to(device)
            w = batch["text"].to(device)
            ht = batch["has_text"].to(device)
            vt = batch["valid_tick"].to(device)
            mp = batch["mod_present"].to(device)
            B, T, _ = v.shape

            src_ch = {"audio_only": CH_AUDIO, "vision_only": CH_VISION, "text_only": CH_TEXT}[mode]
            # Keep only sequences where BOTH source and target modalities exist!
            keep = mp[:, src_ch] & mp[:, tgt_ch]
            if not keep.any():
                continue
            v, a, w, ht, vt = v[keep], a[keep], w[keep], ht[keep], vt[keep]
            B = v.shape[0]
            cmask = torch.ones(B, T, 3, dtype=torch.bool, device=device)
            cmask[:, :, src_ch] = False
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
            hp = h[:, :-1, tgt_ch]
            nv = vt[:, :-1] & vt[:, 1:]
            if tgt_ch == CH_TEXT:
                nv = nv & ht[:, 1:]
            tgt_tensor = [v, a, w][tgt_ch][:, 1:]
            if not nv.any():
                continue
            pc = predict_channel(model, hp[nv].float(), tgt_ch)
            tc = tgt_tensor[nv].float()
            all_p.append(pc.cpu())
            all_t.append(tc.cpu())

            # Within-clip R@5
            for b in range(B):
                m_b = nv[b]
                if int(m_b.sum().item()) < 3:
                    continue
                pb = predict_channel(model, hp[b][m_b].float(), tgt_ch).cpu()
                bank = [v, a, w][tgt_ch][b][: int(vt[b].sum())].cpu()
                tidxs = [int(ti) + 1 for ti in torch.nonzero(m_b, as_tuple=False).squeeze(-1).tolist()]
                wc_list.append(_within_clip_ranks(pb, bank, tidxs))

        if all_p:
            p_cat = torch.cat(all_p)
            t_cat = torch.cat(all_t)
            cr = compute_retrieval_at_k(p_cat, t_cat, pool_size=pool_size)
            wc_r5 = sum(x["R@5"] * x["n"] for x in wc_list) / max(sum(x["n"] for x in wc_list), 1) if wc_list else 0.0
            res[pname] = {"cross_clip_R@5": cr["R@5"], "cross_clip_R@1": cr["R@1"], "within_clip_R@5": wc_r5, "n": cr["n"]}
    return res


@torch.inference_mode()
def eval_language_fluency(
    model: MimirV3MoTModel, ds: MimirV3Dataset, device: torch.device, tok
) -> dict:
    """Compute CausalSubwordLMHead Perplexity, Top-5 BPE accuracy, and qualitative examples."""
    model.eval()
    loader = DataLoader(ds, batch_size=24, shuffle=False, collate_fn=collate_v3, num_workers=0)
    tot_nll = 0.0
    tot_toks = 0
    top5_hit = 0
    samples = []

    for batch in loader:
        v = batch["vision"].to(device)
        a = batch["audio"].to(device)
        w = batch["text"].to(device)
        ht = batch["has_text"].to(device)
        vt = batch["valid_tick"].to(device)
        mp = batch["mod_present"].to(device)
        bpe = batch["bpe_tgt"].to(device)
        B, T, _ = v.shape

        cmask = ~mp.unsqueeze(1).expand(B, T, 3)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
        nv = vt[:, :-1] & vt[:, 1:] & mp[:, CH_TEXT].unsqueeze(1) & ht[:, 1:]
        if not nv.any():
            continue
        hw = h[:, :-1, CH_TEXT][nv].float()
        bt = bpe[:, 1:][nv]
        logits, _ = model.subword_lm(hw, bt)
        loss = F.cross_entropy(logits.reshape(-1, model.cfg.roberta_vocab_size), bt.reshape(-1), ignore_index=BPE_PAD, reduction="sum")
        non_pad = bt != BPE_PAD
        tot_nll += float(loss.item())
        tot_toks += int(non_pad.sum().item())
        top5 = logits.topk(5, dim=-1).indices
        hit = (top5 == bt.unsqueeze(-1)).any(dim=-1) & non_pad
        top5_hit += int(hit.sum().item())

        if len(samples) < 4:
            gids, _ = model.subword_lm.generate(hw[:4], max_new_tokens=6)
            for j in range(min(4, hw.shape[0])):
                gt_ids = [int(x) for x in bt[j].tolist() if x not in (BPE_PAD, 2)]
                samples.append({
                    "gt": tok.decode(gt_ids, skip_special_tokens=True).strip(),
                    "pred": tok.decode(gids[j], skip_special_tokens=True).strip(),
                })

    avg_nll = tot_nll / max(tot_toks, 1)
    return {
        "nll": round(avg_nll, 4),
        "ppl": round(math.exp(min(avg_nll, 15.0)), 2),
        "top5_acc": round(top5_hit / max(tot_toks, 1), 4),
        "n_tokens": tot_toks,
        "samples": samples[:4],
    }


def make_v3_plots(report: dict, out_dir: Path):
    # Plot 1: Multi-horizon within-clip Vision R@5 vs Copy-Prev (Qualcomm & Shofo)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ks = ["1", "3", "6"]
    xlbl = ["t+0.5s (k=1)", "t+1.5s (k=3)", "t+3.0s (k=6)"]
    styles = {
        "copy_prev": ("Copy-Previous", "#555555", "--", "s"),
        "v3_sync_only_det": ("Sync-only Det", "#a1d99b", "-", "o"),
        "v3_sync_only_flow": ("Sync-only Flow", "#bcbddc", "-", "^"),
        "v3_interleaved_det": ("Interleaved Det", "#1b9e77", "-", "o"),
        "v3_interleaved_flow": ("Interleaved Flow", "#7570b3", "-", "^"),
    }
    for ax, split_name, title in [(axes[0], "shofo", "Shofo Talking-Head (Within-Clip V R@5)"), (axes[1], "qualcomm", "Qualcomm Ego Cooking (Within-Clip V R@5)")]:
        cb = report["copy_prev"][split_name]["V"]
        ax.plot(xlbl, [cb[k]["R@5"] for k in ks], label="Copy-Previous", color="#555", ls="--", marker="s", lw=2)
        for rn, d in report["runs"].items():
            lbl, col, ls, mk = styles.get(rn, (rn, None, "-", "o"))
            vals = [d["within_clip"][split_name]["V"][k]["R@5"] for k in ks]
            ax.plot(xlbl, vals, label=lbl, color=col, ls=ls, marker=mk, lw=2)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Within-Clip Recall@5")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "within_clip_horizon.png", dpi=180)
    plt.close(fig)

    # Plot 2: Sync-only vs Interleaved Cross-Modal R@5 (Shofo)
    runs = list(report["runs"].keys())
    pairs = ["A->V", "V->A", "A->W", "V->W", "W->A"]
    x = np.arange(len(pairs))
    w = 0.19
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, rn in enumerate(runs):
        lbl, col, _, _ = styles.get(rn, (rn, None, "-", "o"))
        vals = [report["runs"][rn]["cross_modal_shofo"].get(p, {}).get("cross_clip_R@5", 0.0) for p in pairs]
        ax.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w, label=lbl, color=col)
    ax.axhline(5.0 / 128.0, color="#444", ls="--", lw=1.1, label="Random (0.039)")
    ax.set_xticks(x)
    ax.set_xticklabels(pairs, fontsize=10, fontweight="bold")
    ax.set_ylabel("Cross-Clip Recall@5 (pool=128)")
    ax.set_title("Mimir v3 Ablation: Sync-Only vs. Interleaved Cross-Modal Grounding (Shofo)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(out_dir / "sync_vs_interleaved.png", dpi=180)
    plt.close(fig)
    print(f"Saved v3 plots -> {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", type=str, default="data/features_v3")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--out_dir", type=str, default="results/v3")
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("roberta-base")

    _, val_all, stats, counts = load_v3_all(args.features_dir)
    val_by_src = {
        s: MimirV3Dataset([r for r in val_all if r["source"] == s], stats, max_ticks=64)
        for s in ["shofo", "qualcomm", "tinystories"]
    }

    report: Dict = {"dataset_counts": counts, "copy_prev": {}, "runs": {}}
    # Dummy model not used when is_copy_prev=True
    dummy_m = MimirV3MoTModel(MimirV3Config(d_model=64, n_layers=1, n_heads=2, ffn_hidden=128)).to(device)
    print("=== Copy-Previous Within-Clip Multi-Horizon Baseline ===")
    for s in ["shofo", "qualcomm"]:
        cb = eval_within_clip_multi_horizon(dummy_m, val_by_src[s], device, is_copy_prev=True)
        report["copy_prev"][s] = cb
        print(f"  {s:8s} V R@5 k=1/3/6: {cb['V']['1']['R@5']:.3f} / {cb['V']['3']['R@5']:.3f} / {cb['V']['6']['R@5']:.3f} (MRR={cb['V']['1']['MRR']:.3f}/{cb['V']['3']['MRR']:.3f}/{cb['V']['6']['MRR']:.3f})")
    del dummy_m

    for rn in args.runs:
        cp = Path(args.ckpt_dir) / f"{rn}.pt"
        if not cp.exists():
            print(f"MISSING {cp}, skipping.")
            continue
        ck = torch.load(cp, map_location=device, weights_only=False)
        model = MimirV3MoTModel(MimirV3Config(**ck["cfg"])).to(device).eval()
        model.load_state_dict(ck["model_state"])
        print(f"\n=== Evaluating {rn} ===")
        r_entry: Dict = {"within_clip": {}, "language": {}}
        for s in ["shofo", "qualcomm"]:
            wc = eval_within_clip_multi_horizon(model, val_by_src[s], device)
            r_entry["within_clip"][s] = wc
            print(f"  [WC {s:8s}] V R@5 k=1/3/6: {wc['V']['1']['R@5']:.3f}/{wc['V']['3']['R@5']:.3f}/{wc['V']['6']['R@5']:.3f} | A k=1/3/6: {wc['A']['1']['R@5']:.3f}/{wc['A']['3']['R@5']:.3f}/{wc['A']['6']['R@5']:.3f}")

        cm_s = eval_cross_modal(model, val_by_src["shofo"], device, pool_size=128)
        cm_q = eval_cross_modal(model, val_by_src["qualcomm"], device, pool_size=128)
        r_entry["cross_modal_shofo"] = cm_s
        r_entry["cross_modal_qualcomm"] = cm_q
        print("  [XMod Shofo ] " + " | ".join(f"{k}={v['cross_clip_R@5']:.3f}(wc={v['within_clip_R@5']:.3f})" for k, v in cm_s.items()))
        if cm_q:
            print("  [XMod Qualc ] " + " | ".join(f"{k}={v['cross_clip_R@5']:.3f}(wc={v['within_clip_R@5']:.3f})" for k, v in cm_q.items()))

        for s in ["shofo", "qualcomm", "tinystories"]:
            if len(val_by_src[s]) == 0:
                continue
            lf = eval_language_fluency(model, val_by_src[s], device, tok)
            r_entry["language"][s] = lf
            print(f"  [LM {s:11s}] PPL={lf['ppl']:.1f} | top5={lf['top5_acc']:.3f} | n_tok={lf['n_tokens']}")

        report["runs"][rn] = r_entry

    with open(out_dir / "eval_report_v3.json", "w") as f:
        json.dump(report, f, indent=2)
    make_v3_plots(report, out_dir)
    print(f"\nSaved full v3 eval report -> {out_dir / 'eval_report_v3.json'}")


if __name__ == "__main__":
    main()
