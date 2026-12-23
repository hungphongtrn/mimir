"""Mimir v5 trainer: identical MimirV4DenseModel architecture on 10x scaled disjoint sync data."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel

from mimir.data_v2 import BPE_PAD
from mimir.data_v3 import MimirV3Dataset, collate_v3
from mimir.data_v5 import V5BalancedBatchSampler, load_v5_all
from mimir.model import CH_TEXT
from mimir.model_v4 import MimirV4Config, MimirV4DenseModel
from train_v4 import MODEL_SPECS, compute_v4_loss, evaluate_v4_snapshot, set_seed


@torch.inference_mode()
def eval_fineweb_ppl(model: MimirV4DenseModel, fw_ds: MimirV3Dataset, device: torch.device) -> dict:
    ld = DataLoader(fw_ds, batch_size=24, shuffle=False, collate_fn=collate_v3)
    tot_nll, tot_tok, hit5 = 0.0, 0, 0
    for batch in ld:
        v, a, w = batch["vision"].to(device), batch["audio"].to(device), batch["text"].to(device)
        ht, vt, mp, bpe = batch["has_text"].to(device), batch["valid_tick"].to(device), batch["mod_present"].to(device), batch["bpe_tgt"].to(device)
        B, T, _ = v.shape
        cmask = ~mp.unsqueeze(1).expand(B, T, 3)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
        nv = vt[:, :-1] & vt[:, 1:] & ht[:, 1:]
        if not nv.any():
            continue
        logits, _ = model.subword_lm(h[:, :-1, CH_TEXT][nv].float(), bpe[:, 1:][nv])
        bt = bpe[:, 1:][nv]
        tot_nll += float(F.cross_entropy(logits.reshape(-1, model.cfg.roberta_vocab_size), bt.reshape(-1), ignore_index=BPE_PAD, reduction="sum").item())
        np_ = bt != BPE_PAD
        tot_tok += int(np_.sum().item())
        hit5 += int(((logits.topk(5, dim=-1).indices == bt.unsqueeze(-1)).any(dim=-1) & np_).sum().item())
    nll = tot_nll / max(tot_tok, 1)
    return {"nll": round(nll, 4), "ppl": round(math.exp(min(nll, 15.0)), 2), "top5": round(hit5 / max(tot_tok, 1), 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--size", choices=["small", "medium", "large"], required=True)
    parser.add_argument("--v3_dir", type=str, default="data/features_v3")
    parser.add_argument("--v5_dir", type=str, default="data/features_v5")
    parser.add_argument("--out_dir", type=str, default="results/v5")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--eval_steps", nargs="+", type=int, default=[4000])
    parser.add_argument("--micro_bs", type=int, default=24)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--grad_checkpoint", action="store_true")
    parser.add_argument("--flow_num_samples", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log_every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_recs, val_recs, stats, counts = load_v5_all(args.v3_dir, args.v5_dir)
    torch.save(stats, out_dir / "v5_stats.pt")
    with open(out_dir / "v5_dataset_counts.json", "w") as f:
        json.dump(counts, f, indent=2)

    val_by_src: Dict[str, MimirV3Dataset] = {
        s: MimirV3Dataset([r for r in val_recs if r["source"] == s], stats, max_ticks=64)
        for s in ["shofo", "qualcomm", "tinystories", "fineweb_edu", "finevideo"]
    }

    train_ds = MimirV3Dataset(train_recs, stats, max_ticks=64)
    sampler = V5BalancedBatchSampler(
        train_recs, batch_size=args.micro_bs, steps_per_epoch=args.steps * args.grad_accum, seed=args.seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_v3, num_workers=0)

    spec = MODEL_SPECS[args.size]
    cfg = MimirV4Config(**spec, grad_checkpoint=args.grad_checkpoint)
    model = MimirV4DenseModel(cfg).to(device)
    rob = AutoModel.from_pretrained("roberta-base")
    model.subword_lm.load_roberta_embeddings(rob.embeddings.word_embeddings.weight.to(device))
    del rob

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    eff_bs = args.micro_bs * args.grad_accum
    print(f"[{args.run_name}] size={args.size} params={n_params/1e6:.2f}M train_recs={len(train_recs)} eff_bs={eff_bs} steps={args.steps} quotas={sampler.quotas}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(200, args.steps // 10)
    def lr_fn(step):
        if step < warmup:
            return float(step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(args.steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    eval_set = set(args.eval_steps)
    record = {
        "run_name": args.run_name,
        "args": vars(args),
        "cfg": cfg.__dict__,
        "n_params": n_params,
        "n_train_recs": len(train_recs),
        "train_logs": [],
        "eval_snapshots": [],
    }
    total_tokens = 0
    sums = {"loss": 0.0, "v": 0.0, "a": 0.0, "w": 0.0, "recon": 0.0, "lm": 0.0}
    n_acc = 0
    t0 = time.time()
    it = iter(train_loader)

    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            batch = next(it)
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, tok_seen, sd = compute_v4_loss(model, batch, flow_num_samples=args.flow_num_samples)
                (loss / args.grad_accum).backward()
            total_tokens += tok_seen
            for k in sums:
                sums[k] += sd[k] / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        n_acc += 1

        if step % args.log_every == 0 or step == args.steps:
            avg = {k: round(v / max(n_acc, 1), 4) for k, v in sums.items()}
            flops = 6.0 * n_params * total_tokens
            avg["step"] = step
            avg["tokens"] = total_tokens
            avg["flops"] = flops
            avg["elapsed"] = round(time.time() - t0, 1)
            record["train_logs"].append(avg)
            print(
                f"  step {step:4d}/{args.steps} | loss={avg['loss']:.3f} (V={avg['v']:.3f} A={avg['a']:.3f} W={avg['w']:.3f} LM={avg['lm']:.3f}) | "
                f"FLOPs={flops:.2e} | t={avg['elapsed']:.0f}s"
            )
            sums = {k: 0.0 for k in sums}
            n_acc = 0

        if step in eval_set:
            flops = 6.0 * n_params * total_tokens
            snap = evaluate_v4_snapshot(model, val_by_src, device)
            if len(val_by_src["fineweb_edu"]) > 0:
                model.eval()
                snap["language"]["fineweb_edu"] = eval_fineweb_ppl(model, val_by_src["fineweb_edu"], device)
                model.train()
            snap["step"] = step
            snap["tokens"] = total_tokens
            snap["flops"] = flops
            snap["elapsed"] = round(time.time() - t0, 1)
            record["eval_snapshots"].append(snap)
            fw_ppl = snap["language"].get("fineweb_edu", {}).get("ppl", 0.0)
            print(
                f"  [EVAL @{step}] FLOPs={flops:.2e} | FlowLoss={snap['val_flow_loss']['mean']:.4f} ({snap['val_flow_loss']['V']:.3f}/{snap['val_flow_loss']['A']:.3f}/{snap['val_flow_loss']['W']:.3f}) | "
                f"PPL S/Q/T/FW={snap['language']['shofo']['ppl']:.1f}/{snap['language']['qualcomm']['ppl']:.1f}/{snap['language']['tinystories']['ppl']:.1f}/{fw_ppl:.1f} | "
                f"XMod A->V={snap['cross_modal_shofo']['A->V']:.3f} V->A={snap['cross_modal_shofo']['V->A']:.3f} | "
                f"WC-V k1/3/6={snap['within_clip_shofo']['V']['1']:.3f}/{snap['within_clip_shofo']['V']['3']:.3f}/{snap['within_clip_shofo']['V']['6']:.3f}"
            )

    ckpt_path = ckpt_dir / f"{args.run_name}.pt"
    torch.save({"cfg": cfg.__dict__, "model_state": model.state_dict(), "args": vars(args)}, ckpt_path)
    with open(out_dir / f"{args.run_name}.json", "w") as f:
        json.dump(record, f, indent=2)
    print(f"[{args.run_name}] DONE in {time.time()-t0:.1f}s -> {ckpt_path}")


if __name__ == "__main__":
    main()
