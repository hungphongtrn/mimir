#!/usr/bin/env python3
"""Mimir v11: Sensory Reverse-MoE Zero-Init Multi-Layer Grafting Trainer.

Grafts `SensoryReverseMoE` (4-band encoder pyramid [L3, L6, L9, L12] with sigmoid gating,
DeepSeek-V3 aux-loss-free dynamic bias, L12 layer-dropout, and zero-init tanh(alpha))
onto a pretrained Mimir v10 checkpoint (`v10_smollm2_360m_dyadic_sft/best_duplex.pt` or
`v10_smollm2_360m_2200h/best.pt`) with zero re-pretraining!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_duplex import MimirV10Duplex, collate_duplex


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def build_retokenizer(hf_model_name: Optional[str]):
    if not hf_model_name:
        return None
    from transformers import AutoTokenizer

    src_tok = AutoTokenizer.from_pretrained("roberta-base")
    dst_tok = AutoTokenizer.from_pretrained(hf_model_name)

    def _retok(recs: List[dict]) -> List[dict]:
        out = []
        for r in recs:
            nr = dict(r)
            if "bpe_ids" in r:
                nr["bpe_ids"] = [
                    dst_tok.encode(src_tok.decode(t, skip_special_tokens=True), add_special_tokens=False) if t else []
                    for t in r["bpe_ids"]
                ]
            if "bpe_ids_B" in r:
                nr["bpe_ids_B"] = [
                    dst_tok.encode(src_tok.decode(t, skip_special_tokens=True), add_special_tokens=False) if t else []
                    for t in r["bpe_ids_B"]
                ]
            out.append(nr)
        return out

    return _retok


class MixedPyramidPool:
    """Samples batches mixing v11 4-band pyramid shards with v10 dyadic & omni shards."""

    def __init__(
        self,
        pyr_shards: List[Path],
        dyadic_shards: List[Path],
        omni_shards: List[Path],
        pyr_prob: float = 0.60,
        dyadic_prob: float = 0.20,
        seed: int = 42,
        retok_fn=None,
    ):
        self.rng = random.Random(seed)
        self.retok_fn = retok_fn
        self.shards = {"pyr": list(pyr_shards), "dyadic": list(dyadic_shards), "omni": list(omni_shards)}
        for k in self.shards:
            self.rng.shuffle(self.shards[k])
        self.ptrs = {"pyr": 0, "dyadic": 0, "omni": 0}
        self.bufs: Dict[str, List[dict]] = {"pyr": [], "dyadic": [], "omni": []}
        self.pyr_prob = pyr_prob if self.shards["pyr"] else 0.0
        self.dyadic_prob = dyadic_prob if self.shards["dyadic"] else 0.0
        for k in self.shards:
            if self.shards[k]:
                self._refill(k)

    def _refill(self, k: str):
        s_list = self.shards[k]
        if not s_list:
            return
        if self.ptrs[k] >= len(s_list):
            self.rng.shuffle(s_list)
            self.ptrs[k] = 0
        recs = torch.load(s_list[self.ptrs[k]], map_location="cpu", weights_only=False)
        self.ptrs[k] += 1
        if self.retok_fn is not None:
            recs = self.retok_fn(recs)
        self.rng.shuffle(recs)
        self.bufs[k] = recs

    def sample_batch(self, bs: int) -> List[dict]:
        out = []
        for _ in range(bs):
            r = self.rng.random()
            if self.bufs["pyr"] and r < self.pyr_prob:
                k = "pyr"
            elif self.bufs["dyadic"] and r < self.pyr_prob + self.dyadic_prob:
                k = "dyadic"
            elif self.bufs["omni"]:
                k = "omni"
            elif self.bufs["pyr"]:
                k = "pyr"
            else:
                k = "dyadic"
            out.append(self.bufs[k].pop())
            if not self.bufs[k]:
                self._refill(k)
        return out


def compute_v11_loss(
    model: MimirV10Duplex,
    batch: dict,
    device: torch.device,
    turn_weight: float = 0.5,
    lm_weight: float = 1.0,
    asst_lm_mult: float = 2.0,
    flow_weight: float = 0.15,
    prosody_flow_weight: float = 0.50,
    audio_drop_p: float = 0.15,
):
    feat_vecs = batch["feat_vecs"].to(device)
    tgt_sensory = batch["tgt_sensory"].to(device)
    mod_type = batch["mod_type"].to(device)
    slot_ids = batch["slot_ids"].to(device)
    tick_ids = batch["tick_ids"].to(device)
    is_bot = batch["is_bot"].to(device)
    is_masked = batch["is_masked"].to(device)
    valid_tok = batch["valid_tok"].to(device)
    has_tgt_v = batch["has_tgt_v"].to(device)
    has_tgt_a = batch["has_tgt_a"].to(device)
    in_w_ids = batch["in_w_ids"].to(device)
    tgt_w_ids = batch["tgt_w_ids"].to(device)
    tgt_is_asst = batch["tgt_is_asst"].to(device)
    turn_targets = batch["turn_targets"].to(device)
    pyr_vecs = batch["pyr_vecs"].to(device) if batch.get("pyr_vecs") is not None else None
    has_pyr = batch["has_pyr"].to(device) if batch.get("has_pyr") is not None else None
    tgt_pyr_a = batch["tgt_pyr_a"].to(device) if batch.get("tgt_pyr_a") is not None else None
    has_tgt_pyr_a = batch["has_tgt_pyr_a"].to(device) if batch.get("has_tgt_pyr_a") is not None else None

    # Modality dropout on V+A clips only (never drop audio on audio-only clips!)
    if audio_drop_p > 0.0:
        has_v_clip = ((mod_type == CH_VISION) & (~is_masked) & valid_tok).any(dim=1)
        drop_a = (torch.rand(feat_vecs.shape[0], device=device) < audio_drop_p) & has_v_clip
        if drop_a.any():
            is_masked = is_masked | (drop_a.unsqueeze(1) & (mod_type == CH_AUDIO))

    h, turn_logits = model.forward_packed(
        feat_vecs,
        mod_type,
        slot_ids,
        is_bot,
        is_masked,
        tick_ids,
        valid_tok,
        in_w_ids=in_w_ids,
        pyr_vecs=pyr_vecs,
        has_pyr=has_pyr,
    )

    # 1. Turn-control loss
    bot_mask = is_bot & valid_tok
    bt = turn_targets[bot_mask]
    vt = bt != -100
    if vt.any():
        l_turn = F.cross_entropy(turn_logits[vt].float(), bt[vt])
    else:
        l_turn = h.new_zeros(())

    # 2. LM loss (assistant replies weighted higher)
    m_w = tgt_w_ids != -100
    if m_w.any():
        logits = model.backbone.decode_lm_logits(h[m_w])
        y_w = tgt_w_ids[m_w]
        ce = F.cross_entropy(logits.float(), y_w, reduction="none")
        w_mult = torch.where(tgt_is_asst[m_w], torch.full_like(ce, asst_lm_mult), torch.ones_like(ce))
        l_lm = (ce * w_mult).sum() / w_mult.sum().clamp(min=1.0)
    else:
        l_lm = h.new_zeros(())

    # 3. Continuous flow loss (keeps 2Hz sensory prediction grounded)
    def _flow_loss(head, cond: torch.Tensor, target: torch.Tensor, num_samples: int = 2) -> torch.Tensor:
        if cond.numel() == 0:
            return cond.sum() * 0.0
        n = cond.shape[0]
        c = cond.unsqueeze(1).expand(n, num_samples, -1).reshape(-1, cond.shape[-1])
        x1 = target.unsqueeze(1).expand(n, num_samples, -1).reshape(-1, target.shape[-1])
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
        xt = (1.0 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
        v_pred = head(xt, t, c)
        return F.mse_loss(v_pred.float(), (x1 - x0).float())

    l_flow = h.sum() * 0.0
    if flow_weight > 0.0:
        n_f = 0
        if has_tgt_v.any():
            l_flow = l_flow + _flow_loss(model.backbone.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], 2)
            n_f += 1
        if has_tgt_a.any():
            l_flow = l_flow + _flow_loss(model.backbone.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], 2)
            n_f += 1
        if n_f > 0:
            l_flow = l_flow / n_f

    # 4. Multi-Scale Prosodic Flow loss: predict next-tick L3(t+1) and L6(t+1) from Layer 32!
    l_pflow = h.sum() * 0.0
    if (
        prosody_flow_weight > 0.0
        and model.backbone.prosody_flow_head is not None
        and has_tgt_pyr_a is not None
        and has_tgt_pyr_a.any()
    ):
        h_p = h[has_tgt_pyr_a]  # [N, d_model]
        t_p = tgt_pyr_a[has_tgt_pyr_a]  # [N, 2(L3,L6), 768]
        e0 = model.backbone.prosody_layer_emb.weight[0].to(h_p.dtype).unsqueeze(0)
        e1 = model.backbone.prosody_layer_emb.weight[1].to(h_p.dtype).unsqueeze(0)
        l_l3 = _flow_loss(model.backbone.prosody_flow_head, h_p + e0, t_p[:, 0, :], 2)
        l_l6 = _flow_loss(model.backbone.prosody_flow_head, h_p + e1, t_p[:, 1, :], 2)
        l_pflow = 0.5 * (l_l3 + l_l6)

    loss = turn_weight * l_turn + lm_weight * l_lm + flow_weight * l_flow + prosody_flow_weight * l_pflow
    return loss, {
        "turn": float(l_turn.item()),
        "lm": float(l_lm.item()),
        "flow": float(l_flow.item()),
        "pflow": float(l_pflow.item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--stats-path", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--pyr-dir", default="data/sft_v11_multilayer_2hz")
    ap.add_argument("--dyadic-dir", default="data/sft_dyadic_video_2hz")
    ap.add_argument("--omni-dir", default="data/sft_omni_instruct_2hz")
    ap.add_argument("--out-dir", default="checkpoints/v11_smollm2_360m_reverse_moe")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--moe-lr-mult", type=float, default=15.0)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--moe-l12-drop-p", type=float, default=0.20)
    ap.add_argument("--prosody-flow-weight", type=float, default=0.50)
    ap.add_argument("--exclude-val-json", type=str, default="checkpoints/v10_smollm2_360m_dyadic_sft/val_shards.json")
    ap.add_argument("--pyr-prob", type=float, default=0.60)
    ap.add_argument("--dyadic-prob", type=float, default=0.20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--wandb-project", default="mimir")
    ap.add_argument("--wandb-run-name", default="v11_smollm2_360m_reverse_moe_2k")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    rank, world_size, _, device = setup_ddp()
    is_main = rank == 0
    torch.manual_seed(42 + rank)
    random.seed(42 + rank)

    stats = torch.load(args.stats_path, map_location="cpu", weights_only=False)
    model, meta = MimirV10Duplex.from_pretrained(
        args.init_ckpt,
        device=device,
        grad_checkpoint=args.grad_checkpoint,
        use_reverse_moe=True,
        moe_l12_drop_p=args.moe_l12_drop_p,
    )
    residual_v = meta["residual_v"]
    residual_v_std = meta["residual_v_std"]
    retok_fn = build_retokenizer(model.hf_model_name)

    excluded = set()
    if args.exclude_val_json and Path(args.exclude_val_json).exists():
        vj = json.loads(Path(args.exclude_val_json).read_text())
        for k in ("easy_turn", "seamless", "omni", "prosody"):
            for vp in vj.get(k, []):
                excluded.add(Path(vp).name)
    # Also strictly exclude held-out AudioCaps s0007
    excluded.add("omni_alm_audiocaps_s0007.pt")

    pyr_shards = [p for p in sorted(Path(args.pyr_dir).rglob("*.pt")) if p.name not in excluded] if Path(args.pyr_dir).exists() else []
    dyadic_shards = [p for p in sorted(Path(args.dyadic_dir).rglob("*.pt")) if p.name not in excluded] if Path(args.dyadic_dir).exists() else []
    omni_shards = [p for p in sorted(Path(args.omni_dir).rglob("*.pt")) if p.name not in excluded] if Path(args.omni_dir).exists() else []

    if is_main:
        n_tot = sum(p.numel() for p in model.parameters()) / 1e6
        n_moe = sum(p.numel() for n, p in model.named_parameters() if "_moe" in n) / 1e6
        print(
            f"[V11 REVERSE-MoE] Grafted onto {args.init_ckpt} ({model.hf_model_name}) | "
            f"total={n_tot:.2f}M, reverse_moe={n_moe:.2f}M | shards: pyr={len(pyr_shards)}, "
            f"dyadic={len(dyadic_shards)}, omni={len(omni_shards)} | world={world_size}",
            flush=True,
        )

    pool = MixedPyramidPool(
        pyr_shards, dyadic_shards, omni_shards,
        pyr_prob=args.pyr_prob, dyadic_prob=args.dyadic_prob,
        seed=42 + rank, retok_fn=retok_fn,
    )

    if world_size > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    moe_params = [p for n, p in model.named_parameters() if ("_moe" in n or "prosody_" in n) and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if ("_moe" not in n and "prosody_" not in n) and p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": moe_params, "lr": args.lr * args.moe_lr_mult},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )

    wb_run = None
    if is_main and not args.no_wandb:
        try:
            import wandb
            wb_run = wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
        except Exception as e:
            print(f"[WARN] wandb init failed ({e})", flush=True)

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        scale = (step / max(1, args.warmup)) if step <= args.warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup))))
        opt.param_groups[0]["lr"] = args.lr * scale
        opt.param_groups[1]["lr"] = args.lr * args.moe_lr_mult * scale

        opt.zero_grad(set_to_none=True)
        acc = {"turn": 0.0, "lm": 0.0, "flow": 0.0, "pflow": 0.0}
        for _ in range(args.grad_accum):
            recs = pool.sample_batch(args.micro_bs)
            batch = collate_duplex(
                recs, stats, max_w_per_tick=model.cfg.max_w_per_tick,
                residual_v=residual_v, residual_v_std=residual_v_std,
                asst_delim_id=model.asst_delim_id, eot_id=model.eot_id,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, m = compute_v11_loss(model, batch, device, prosody_flow_weight=args.prosody_flow_weight)
                (loss / args.grad_accum).backward()
            for k in acc:
                acc[k] += m[k] / args.grad_accum

        if world_size > 1:
            for p in model.parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if is_main and (step % 50 == 0 or step == 1):
            a_alpha = float(torch.tanh(model.backbone.audio_moe.alpha).item())
            a_gates = [round(x, 3) for x in model.backbone.audio_moe.last_gate_means.tolist()]
            a_bias = [round(x, 3) for x in model.backbone.audio_moe.router_bias.tolist()]
            print(
                f"step={step:4d}/{args.steps} | lm={acc['lm']:.4f} | turn={acc['turn']:.4f} | flow={acc['flow']:.4f} "
                f"| pflow={acc['pflow']:.4f} | a_alpha={a_alpha:+.4f} | a_gates(L3,L6,L9)={a_gates} | a_bias={a_bias} | {time.time()-t0:.1f}s",
                flush=True,
            )
            if wb_run is not None:
                wb_run.log({
                    "v11/lm_loss": acc["lm"],
                    "v11/turn_loss": acc["turn"],
                    "v11/flow_loss": acc["flow"],
                    "v11/prosody_flow_loss": acc["pflow"],
                    "v11/audio_alpha": a_alpha,
                    "v11/audio_gate_L3": a_gates[0],
                    "v11/audio_gate_L6": a_gates[1],
                    "v11/audio_gate_L9": a_gates[2],
                }, step=step)

        if is_main and (step % args.save_every == 0 or step == args.steps):
            payload = {
                "duplex_model": model.state_dict(),
                "model": model.backbone.state_dict(),
                "cfg": model.cfg.__dict__,
                "hf_backbone": model.hf_model_name,
                "use_reverse_moe": True,
                "residual_v": residual_v,
                "residual_v_std": residual_v_std,
                "step": step,
            }
            ckpt_p = out_dir / f"v11_step_{step:06d}.pt"
            torch.save(payload, ckpt_p)
            torch.save(payload, out_dir / "latest_v11.pt")
            print(f"  [SAVED] {ckpt_p}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
