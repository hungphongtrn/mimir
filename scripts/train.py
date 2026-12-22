"""Unified trainer for Mimir experiments (Exp A: dropout ablation, Exp B: flow head)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mimir.data import MimirClipDataset, collate_clips, load_cached_dataset
from mimir.eval_metrics import evaluate_mode
from mimir.losses import compute_mimir_loss, sample_channel_mask
from mimir.model import MimirConfig, MimirModel


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--features_dir", type=str, default="data/features")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--head_type", type=str, choices=["det", "flow"], default="det")
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--drop_prob", type=float, default=0.35)
    parser.add_argument("--full_clip_drop_prob", type=float, default=0.15)
    parser.add_argument("--recon_weight", type=float, default=0.5)
    parser.add_argument("--text_decode_weight", type=float, default=0.25)
    parser.add_argument("--flow_num_samples", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--pool_size", type=int, default=128)
    parser.add_argument("--max_ticks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_clips, val_clips, stats, stoi, itos = load_cached_dataset(args.features_dir)
    train_ds = MimirClipDataset(
        train_clips, stats, stoi, max_ticks=args.max_ticks, random_crop=True
    )
    val_ds = MimirClipDataset(
        val_clips, stats, stoi, max_ticks=args.max_ticks, random_crop=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_clips,
        drop_last=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_clips,
        num_workers=0,
    )

    use_recon = args.recon_weight > 0.0 and (
        args.drop_prob > 0.0 or args.full_clip_drop_prob > 0.0
    )
    cfg = MimirConfig(
        latent_dim=768,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        max_ticks=max(64, args.max_ticks + 4),
        head_type=args.head_type,
        vocab_size=len(itos),
        use_recon_head=use_recon,
    )
    model = MimirModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.run_name}] head={args.head_type} params={n_params/1e6:.2f}M device={device}")
    print(
        f"  train_clips={len(train_ds)} val_clips={len(val_ds)} vocab={len(itos)} "
        f"drop_prob={args.drop_prob} full_clip_drop={args.full_clip_drop_prob} "
        f"recon_w={args.recon_weight}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / max(args.warmup_epochs, 1)
        prog = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = {
        "args": vars(args),
        "cfg": cfg.__dict__,
        "n_params": n_params,
        "epochs": [],
        "train": [],
        "val_eval": [],
    }
    best_score = -1.0
    best_ckpt_path = ckpt_dir / f"{args.run_name}_best.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "next_v": 0.0, "next_a": 0.0, "next_w": 0.0, "recon": 0.0, "text_ce": 0.0}
        steps = 0

        for batch in train_loader:
            batch = {
                k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()
            }
            B, T, _ = batch["vision"].shape
            cmask = sample_channel_mask(
                B,
                T,
                device,
                drop_prob=args.drop_prob,
                full_clip_drop_prob=args.full_clip_drop_prob,
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, stats_d = compute_mimir_loss(
                    model,
                    batch,
                    channel_mask=cmask,
                    recon_weight=args.recon_weight,
                    text_decode_weight=args.text_decode_weight,
                    flow_num_samples=args.flow_num_samples,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            for k in sums:
                sums[k] += stats_d[k]
            steps += 1

        scheduler.step()
        avg = {k: v / max(steps, 1) for k, v in sums.items()}
        avg["lr"] = scheduler.get_last_lr()[0]
        history["epochs"].append(epoch)
        history["train"].append(avg)

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            full_res = evaluate_mode(
                model,
                val_loader,
                device,
                mode="full",
                pool_size=args.pool_size,
                flow_steps=12,
                flow_samples=1,
            )
            aonly_res = evaluate_mode(
                model,
                val_loader,
                device,
                mode="audio_only",
                pool_size=args.pool_size,
                flow_steps=12,
                flow_samples=1,
            )
            vonly_res = evaluate_mode(
                model,
                val_loader,
                device,
                mode="vision_only",
                pool_size=args.pool_size,
                flow_steps=12,
                flow_samples=1,
            )

            # Selection metric: average of full R@5 + cross-modal R@5 (A->V, A->W, V->A, V->W)
            full_r5 = (
                full_res["V"]["R@5"] + full_res["A"]["R@5"] + full_res["W"]["R@5"]
            ) / 3.0
            xmod_r5 = (
                aonly_res["V"]["R@5"]
                + aonly_res["W"]["R@5"]
                + vonly_res["A"]["R@5"]
                + vonly_res["W"]["R@5"]
            ) / 4.0
            score = 0.5 * full_r5 + 0.5 * xmod_r5

            history["val_eval"].append(
                {
                    "epoch": epoch,
                    "full": full_res,
                    "audio_only": aonly_res,
                    "vision_only": vonly_res,
                    "score": score,
                }
            )
            print(
                f"  ep {epoch:3d}/{args.epochs} | loss={avg['loss']:.3f} "
                f"(V={avg['next_v']:.3f} A={avg['next_a']:.3f} W={avg['next_w']:.3f} "
                f"R={avg['recon']:.3f} CE={avg['text_ce']:.3f}) | "
                f"Full R@5 V/A/W={full_res['V']['R@5']:.3f}/{full_res['A']['R@5']:.3f}/{full_res['W']['R@5']:.3f} | "
                f"A->V/W={aonly_res['V']['R@5']:.3f}/{aonly_res['W']['R@5']:.3f} | "
                f"V->A/W={vonly_res['A']['R@5']:.3f}/{vonly_res['W']['R@5']:.3f} | "
                f"t={time.time()-t0:.0f}s"
            )

            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "cfg": cfg.__dict__,
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "best_score": best_score,
                        "args": vars(args),
                    },
                    best_ckpt_path,
                )

    history["best_score"] = best_score
    history["elapsed_sec"] = round(time.time() - t0, 1)
    hist_path = out_dir / f"{args.run_name}_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[{args.run_name}] Done in {history['elapsed_sec']}s. Best score={best_score:.4f} -> {best_ckpt_path}")


if __name__ == "__main__":
    main()
