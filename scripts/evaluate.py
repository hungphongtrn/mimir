"""Comprehensive evaluation, attention analysis, and qualitative decoding for Mimir checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mimir.data import (
    MimirClipDataset,
    SILENCE_ID,
    collate_clips,
    load_cached_dataset,
)
from mimir.eval_metrics import (
    analyze_attention_weights,
    evaluate_copy_baseline,
    evaluate_mode,
    make_eval_mask,
)
from mimir.model import CH_AUDIO, CH_NAMES, CH_TEXT, CH_VISION, MimirConfig, MimirModel


@torch.inference_mode()
def generate_qualitative_examples(
    model: MimirModel,
    val_ds: MimirClipDataset,
    itos: List[str],
    device: torch.device,
    num_clips: int = 3,
    max_ticks_show: int = 14,
) -> List[dict]:
    """Decode top-3 predicted next words on held-out clips under Full / Audio-only / Vision-only."""
    model.eval()
    examples = []
    # Pick clips with active speech
    candidates = []
    for i in range(len(val_ds)):
        item = val_ds[i]
        active = int(item["has_text"].sum().item())
        if active >= 6:
            candidates.append((active, i))
    candidates.sort(reverse=True)
    chosen_idxs = [i for _, i in candidates[:num_clips]]

    for idx in chosen_idxs:
        item = val_ds[idx]
        v = item["vision"].unsqueeze(0).to(device)
        a = item["audio"].unsqueeze(0).to(device)
        w = item["text"].unsqueeze(0).to(device)
        ht = item["has_text"].unsqueeze(0).to(device)
        T = item["length"]
        tick_texts = item["tick_texts"]

        preds_by_mode = {}
        for mode in ["full", "audio_only", "vision_only"]:
            cmask = make_eval_mask(1, T, mode, device)
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
            logits = model.decode_text_logits(h[:, :-1])[0]  # [T-1, vocab]
            probs = F.softmax(logits, dim=-1)
            top3_p, top3_i = probs.topk(3, dim=-1)
            preds_by_mode[mode] = [
                [
                    (itos[int(top3_i[t, k])], round(float(top3_p[t, k]), 3))
                    for k in range(3)
                ]
                for t in range(min(T - 1, max_ticks_show))
            ]

        rows = []
        for t in range(min(T - 1, max_ticks_show)):
            rows.append(
                {
                    "t": t,
                    "time_sec": round((t + 1) * 0.5, 1),
                    "gt_next_text": tick_texts[t + 1] if tick_texts[t + 1].strip() else "<SILENCE>",
                    "full_top3": preds_by_mode["full"][t],
                    "audio_only_top3": preds_by_mode["audio_only"][t],
                    "vision_only_top3": preds_by_mode["vision_only"][t],
                }
            )
        examples.append({"clip_id": item["clip_id"], "rows": rows})
    return examples


@torch.inference_mode()
def generate_nn_retrieval_examples(
    model: MimirModel,
    val_ds: MimirClipDataset,
    device: torch.device,
    num_queries: int = 8,
    flow_steps: int = 16,
) -> List[dict]:
    """For predicted Vision & Audio latents (under full and cross-modal context),
    retrieve nearest-neighbor ticks from the held-out validation pool.
    """
    model.eval()
    # Build validation tick bank
    bank_v, bank_a, bank_meta = [], [], []
    for i in range(len(val_ds)):
        item = val_ds[i]
        T = item["length"]
        bank_v.append(item["vision"].float())
        bank_a.append(item["audio"].float())
        for t in range(T):
            bank_meta.append(
                {
                    "clip_id": item["clip_id"],
                    "t": t,
                    "time_sec": round(t * 0.5, 1),
                    "text": item["tick_texts"][t].strip() or "<SILENCE>",
                }
            )
    bank_v_n = F.normalize(torch.cat(bank_v, dim=0), dim=-1)  # [M, 768]
    bank_a_n = F.normalize(torch.cat(bank_a, dim=0), dim=-1)  # [M, 768]

    results = []
    # Pick queries evenly spaced across clips with active speech
    chosen = [i for i in range(len(val_ds)) if int(val_ds[i]["has_text"].sum().item()) >= 4][:num_queries]
    for idx in chosen:
        item = val_ds[idx]
        v = item["vision"].unsqueeze(0).to(device)
        a = item["audio"].unsqueeze(0).to(device)
        w = item["text"].unsqueeze(0).to(device)
        ht = item["has_text"].unsqueeze(0).to(device)
        T = item["length"]
        t_q = min(T // 2, T - 2)  # query mid-clip tick t_q -> predict t_q + 1
        gt_idx_in_bank = next(
            j for j, m in enumerate(bank_meta) if m["clip_id"] == item["clip_id"] and m["t"] == t_q + 1
        )
        gt_meta = bank_meta[gt_idx_in_bank]

        entry = {
            "query_clip": item["clip_id"],
            "query_t": t_q,
            "query_text": item["tick_texts"][t_q].strip() or "<SILENCE>",
            "target_t": t_q + 1,
            "target_text": gt_meta["text"],
            "predictions": {},
        }
        for mode, ch_list in [("full", [CH_VISION, CH_AUDIO]), ("audio_only", [CH_VISION]), ("vision_only", [CH_AUDIO])]:
            cmask = make_eval_mask(1, T, mode, device)
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
            for ch in ch_list:
                hc = h[0, t_q, ch].unsqueeze(0).float()
                if model.cfg.head_type == "det":
                    pred = model.next_heads[ch](hc).cpu()
                else:
                    gen = torch.Generator(device=device).manual_seed(42)
                    noise = torch.randn(1, model.cfg.latent_dim, device=device, dtype=hc.dtype, generator=gen)
                    pred = model.next_heads[ch].sample(hc, num_steps=flow_steps, noise=noise).cpu()
                pred_n = F.normalize(pred, dim=-1)
                bank_n = bank_v_n if ch == CH_VISION else bank_a_n
                sims = (pred_n @ bank_n.T)[0]
                top3_s, top3_i = sims.topk(3)
                # Compute GT rank (0-indexed)
                gt_sim = float(sims[gt_idx_in_bank].item())
                gt_rank = int((sims > gt_sim).sum().item()) + 1
                key = f"{mode}_{CH_NAMES[ch]}"
                entry["predictions"][key] = {
                    "gt_rank": gt_rank,
                    "gt_sim": round(gt_sim, 3),
                    "pool_size": bank_n.shape[0],
                    "top3": [
                        bank_meta[int(top3_i[k])] | {"sim": round(float(top3_s[k]), 3)}
                        for k in range(3)
                    ],
                }
        results.append(entry)
    return results


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[MimirModel, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = MimirConfig(**ckpt["cfg"])
    model = MimirModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", type=str, default="data/features")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--pool_size", type=int, default=128)
    parser.add_argument("--flow_steps", type=int, default=16)
    parser.add_argument("--flow_samples", type=int, default=8)
    parser.add_argument("--max_ticks", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, val_clips, stats, stoi, itos = load_cached_dataset(args.features_dir)
    val_ds = MimirClipDataset(
        val_clips, stats, stoi, max_ticks=args.max_ticks, random_crop=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=32, shuffle=False, collate_fn=collate_clips, num_workers=0
    )

    report = {
        "pool_size": args.pool_size,
        "random_chance": {
            "R@1": 1.0 / args.pool_size,
            "R@5": 5.0 / args.pool_size,
            "R@10": 10.0 / args.pool_size,
        },
        "copy_prev_baseline": evaluate_copy_baseline(val_loader, pool_size=args.pool_size),
        "runs": {},
    }

    print("=== Copy-Previous Baseline (R@1 / R@5 / R@10) ===")
    cb = report["copy_prev_baseline"]
    for ch in CH_NAMES:
        r = cb[ch]
        print(f"  {ch}: R@1={r['R@1']:.3f} R@5={r['R@5']:.3f} R@10={r['R@10']:.3f} cos={r['mean_cos']:.3f} (pool={r['pool']}, n={r['n']})")

    for run_name in args.runs:
        ckpt_path = ckpt_dir / f"{run_name}_best.pt"
        if not ckpt_path.exists():
            print(f"WARNING: missing checkpoint {ckpt_path}, skipping.")
            continue
        model, ckpt = load_model_from_ckpt(ckpt_path, device)
        print(f"\n=== Evaluating {run_name} (head={model.cfg.head_type}, best_ep={ckpt['epoch']}) ===")

        run_eval = {
            "head_type": model.cfg.head_type,
            "best_epoch": ckpt["epoch"],
            "args": ckpt.get("args", {}),
            "modes": {},
        }
        for mode in ["full", "audio_only", "vision_only", "text_only"]:
            res = evaluate_mode(
                model,
                val_loader,
                device,
                mode=mode,
                pool_size=args.pool_size,
                flow_steps=args.flow_steps,
                flow_samples=1,
                compute_diversity=False,
            )
            run_eval["modes"][mode] = res
            print(
                f"  [{mode:11s}] "
                f"V R@1/5/10={res['V']['R@1']:.3f}/{res['V']['R@5']:.3f}/{res['V']['R@10']:.3f} | "
                f"A R@1/5/10={res['A']['R@1']:.3f}/{res['A']['R@5']:.3f}/{res['A']['R@10']:.3f} | "
                f"W R@1/5/10={res['W']['R@1']:.3f}/{res['W']['R@5']:.3f}/{res['W']['R@10']:.3f} | "
                f"Txt top1/5={res['text_decode']['top1_active']:.3f}/{res['text_decode']['top5_active']:.3f}"
            )

        # For flow-matching head, also evaluate multi-sample mean & pairwise diversity
        if model.cfg.head_type == "flow":
            res_k = evaluate_mode(
                model,
                val_loader,
                device,
                mode="full",
                pool_size=args.pool_size,
                flow_steps=args.flow_steps,
                flow_samples=args.flow_samples,
                compute_diversity=True,
            )
            res_ak = evaluate_mode(
                model,
                val_loader,
                device,
                mode="audio_only",
                pool_size=args.pool_size,
                flow_steps=args.flow_steps,
                flow_samples=args.flow_samples,
                compute_diversity=True,
            )
            run_eval["flow_multisample_full"] = res_k
            run_eval["flow_multisample_audio_only"] = res_ak
            print(
                f"  [flow K={args.flow_samples} full] "
                f"V R@5={res_k['V']['R@5']:.3f} (div={res_k['V'].get('sample_diversity',0):.3f}, norm={res_k['V']['norm_ratio']:.3f}) | "
                f"A R@5={res_k['A']['R@5']:.3f} (div={res_k['A'].get('sample_diversity',0):.3f}, norm={res_k['A']['norm_ratio']:.3f}) | "
                f"W R@5={res_k['W']['R@5']:.3f} (div={res_k['W'].get('sample_diversity',0):.3f}, norm={res_k['W']['norm_ratio']:.3f})"
            )

        # Cross-channel attention analysis
        attn_res = analyze_attention_weights(model, val_loader, device, max_batches=4)
        run_eval["attention"] = attn_res

        # Qualitative decoded examples
        run_eval["qualitative_text"] = generate_qualitative_examples(
            model, val_ds, itos, device, num_clips=3, max_ticks_show=14
        )
        run_eval["qualitative_nn"] = generate_nn_retrieval_examples(
            model, val_ds, device, num_queries=6, flow_steps=args.flow_steps
        )

        report["runs"][run_name] = run_eval

    out_path = out_dir / "eval_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full evaluation report to {out_path}")


if __name__ == "__main__":
    main()
