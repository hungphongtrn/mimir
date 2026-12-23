"""Mimir v4 Scaling-Law trainer (Pure Shared Dense + QK-Norm + DF + MAR Flow-Matching + BPE LM).

Tracks exact training FLOPs and evaluates in-place at `--eval_steps` (no intermediate checkpoints saved):
  - Held-out Flow Loss (V, A, W) with fixed noise seed
  - Language PPL & Top-5 BPE accuracy (Shofo, Qualcomm, TinyStories)
  - Cross-Modal R@5 (A->V, V->A, A->W, W->A) on Shofo
  - Within-Clip Multi-Horizon R@5 (k=1, 3, 6) on Shofo
  - Flow Norm Ratio (V, A, W)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from mimir.data_v2 import BPE_PAD
from mimir.data_v3 import (
    BalancedInterleavedBatchSampler,
    MimirV3Dataset,
    SOURCES,
    collate_v3,
    load_v3_all,
)
from mimir.eval_metrics import compute_retrieval_at_k
from mimir.losses import flow_matching_loss, latent_cosine_smoothl1
from mimir.model import CH_AUDIO, CH_NAMES, CH_TEXT, CH_VISION
from mimir.model_v4 import MimirV4Config, MimirV4DenseModel
from train_v3 import apply_diffusion_forcing_noise, sample_present_channel_mask


MODEL_SPECS = {
    "small": dict(n_layers=6, d_model=320, n_heads=5, ffn_hidden=896, flow_hidden_dim=320),
    "medium": dict(n_layers=10, d_model=512, n_heads=8, ffn_hidden=1408, flow_hidden_dim=512),
    "large": dict(n_layers=12, d_model=768, n_heads=12, ffn_hidden=2048, flow_hidden_dim=512),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def subsample_per_source(train_recs: List[dict], frac: float, seed: int = 42) -> List[dict]:
    if frac >= 0.999:
        return train_recs
    rng = random.Random(seed)
    out = []
    for src in SOURCES:
        grp = [r for r in train_recs if r["source"] == src]
        if not grp:
            continue
        k = max(2, int(round(len(grp) * frac)))
        out.extend(rng.sample(grp, min(k, len(grp))))
    return out


def compute_v4_loss(
    model: MimirV4DenseModel,
    batch: dict,
    drop_prob: float = 0.35,
    full_clip_drop_prob: float = 0.15,
    noise_prob: float = 0.5,
    noise_min: float = 0.02,
    noise_max: float = 0.15,
    recon_weight: float = 0.5,
    lm_weight: float = 0.30,
    flow_num_samples: int = 4,
):
    vision = batch["vision"]
    audio = batch["audio"]
    text = batch["text"]
    has_text = batch["has_text"]
    valid_tick = batch["valid_tick"]
    mod_present = batch["mod_present"]
    bpe_tgt = batch["bpe_tgt"]
    B, T, _ = vision.shape

    cmask = sample_present_channel_mask(mod_present, T, drop_prob, full_clip_drop_prob)

    use_noise = torch.rand(B, device=vision.device) < noise_prob
    sigma = torch.where(
        use_noise,
        torch.empty(B, device=vision.device).uniform_(noise_min, noise_max),
        torch.zeros(B, device=vision.device),
    )
    v_in = apply_diffusion_forcing_noise(vision, sigma)
    a_in = apply_diffusion_forcing_noise(audio, sigma)
    w_in = apply_diffusion_forcing_noise(text, sigma)

    h, _ = model.encode_sequence(v_in, a_in, w_in, has_text, channel_mask=cmask)
    h_pred = h[:, :-1]
    next_valid = valid_tick[:, :-1] & valid_tick[:, 1:]

    vv = next_valid & mod_present[:, CH_VISION].unsqueeze(1)
    va = next_valid & mod_present[:, CH_AUDIO].unsqueeze(1)
    vw = next_valid & mod_present[:, CH_TEXT].unsqueeze(1) & has_text[:, 1:]
    vw_all = next_valid & mod_present[:, CH_TEXT].unsqueeze(1)

    lv = flow_matching_loss(model.next_heads[CH_VISION], h_pred[:, :, CH_VISION], vision[:, 1:], vv, num_samples=flow_num_samples)
    la = flow_matching_loss(model.next_heads[CH_AUDIO], h_pred[:, :, CH_AUDIO], audio[:, 1:], va, num_samples=flow_num_samples)
    lw = flow_matching_loss(model.next_heads[CH_TEXT], h_pred[:, :, CH_TEXT], text[:, 1:], vw, num_samples=flow_num_samples)

    active_ls = [x for x, m in [(lv, vv), (la, va), (lw, vw)] if m.any()]
    next_loss = sum(active_ls) / max(len(active_ls), 1)

    recon_loss = next_loss * 0.0
    if model.use_recon_head:
        stoch_masked = cmask & mod_present.unsqueeze(1).expand(B, T, 3)
        r_ls = []
        for ch, x, mask_extra in [
            (CH_VISION, vision, valid_tick),
            (CH_AUDIO, audio, valid_tick),
            (CH_TEXT, text, valid_tick & has_text),
        ]:
            mc = mask_extra & stoch_masked[:, :, ch]
            if mc.any():
                r_ls.append(latent_cosine_smoothl1(model.recon_heads[ch](h[:, :, ch]), x, mc))
        if r_ls:
            recon_loss = sum(r_ls) / len(r_ls)

    lm_loss = next_loss * 0.0
    if vw_all.any():
        hw_all = h_pred[:, :, CH_TEXT][vw_all]
        sil_ce = F.cross_entropy(model.subword_lm.sil_head(hw_all), (~has_text[:, 1:][vw_all]).long())
        if vw.any():
            hwa = h_pred[:, :, CH_TEXT][vw]
            bpe_a = bpe_tgt[:, 1:][vw]
            tok_logits, _ = model.subword_lm(hwa, bpe_a)
            tok_ce = F.cross_entropy(
                tok_logits.reshape(-1, model.cfg.roberta_vocab_size),
                bpe_a.reshape(-1),
                ignore_index=BPE_PAD,
            )
            lm_loss = 0.25 * sil_ce + 0.75 * tok_ce
        else:
            lm_loss = 0.25 * sil_ce

    total = next_loss + recon_weight * recon_loss + lm_weight * lm_loss
    tokens_seen = int(valid_tick.sum().item()) * 3
    return total, tokens_seen, {
        "loss": float(total.detach().item()),
        "v": float(lv.detach().item()),
        "a": float(la.detach().item()),
        "w": float(lw.detach().item()),
        "recon": float(recon_loss.detach().item()),
        "lm": float(lm_loss.detach().item()),
    }


@torch.inference_mode()
def evaluate_v4_snapshot(
    model: MimirV4DenseModel,
    val_by_src: Dict[str, MimirV3Dataset],
    device: torch.device,
    flow_steps: int = 12,
) -> dict:
    """Comprehensive zero-variance snapshot evaluation on held-out val splits."""
    was_train = model.training
    model.eval()

    # 1. Fixed-seed held-out Flow Loss (V, A, W) on Shofo
    sh_loader = DataLoader(val_by_src["shofo"], batch_size=24, shuffle=False, collate_fn=collate_v3)
    fl_sums = {"V": 0.0, "A": 0.0, "W": 0.0}
    fl_cnt = {"V": 0, "A": 0, "W": 0}
    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)
    for batch in sh_loader:
        v = batch["vision"].to(device)
        a = batch["audio"].to(device)
        w = batch["text"].to(device)
        ht = batch["has_text"].to(device)
        vt = batch["valid_tick"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=None)
        hp = h[:, :-1]
        nv = vt[:, :-1] & vt[:, 1:]
        wv = nv & ht[:, 1:]
        for ch, name, tgt, mv in [(CH_VISION, "V", v[:, 1:], nv), (CH_AUDIO, "A", a[:, 1:], nv), (CH_TEXT, "W", w[:, 1:], wv)]:
            if not mv.any():
                continue
            c = hp[:, :, ch][mv].float()
            x1 = tgt[mv].float()
            x0 = torch.randn_like(x1)
            tau = torch.full((x1.shape[0],), 0.5, device=device)
            xt = 0.5 * x0 + 0.5 * x1
            pv = model.next_heads[ch](xt, tau, c)
            fl_sums[name] += float(F.mse_loss(pv, x1 - x0, reduction="sum").item())
            fl_cnt[name] += x1.numel()
    val_flow_loss = {k: round(fl_sums[k] / max(fl_cnt[k], 1), 4) for k in ("V", "A", "W")}
    val_flow_loss["mean"] = round(sum(val_flow_loss[k] for k in ("V", "A", "W")) / 3.0, 4)

    # 2. Language PPL & Top-5 BPE acc across Shofo, Qualcomm, TinyStories
    lang = {}
    for s in ["shofo", "qualcomm", "tinystories"]:
        ld = DataLoader(val_by_src[s], batch_size=24, shuffle=False, collate_fn=collate_v3)
        tot_nll, tot_tok, hit5 = 0.0, 0, 0
        for batch in ld:
            v, a, w = batch["vision"].to(device), batch["audio"].to(device), batch["text"].to(device)
            ht, vt, mp, bpe = batch["has_text"].to(device), batch["valid_tick"].to(device), batch["mod_present"].to(device), batch["bpe_tgt"].to(device)
            B, T, _ = v.shape
            cmask = ~mp.unsqueeze(1).expand(B, T, 3)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
            nv = vt[:, :-1] & vt[:, 1:] & mp[:, CH_TEXT].unsqueeze(1) & ht[:, 1:]
            if not nv.any():
                continue
            logits, _ = model.subword_lm(h[:, :-1, CH_TEXT][nv].float(), bpe[:, 1:][nv])
            bt = bpe[:, 1:][nv]
            tot_nll += float(F.cross_entropy(logits.reshape(-1, model.cfg.roberta_vocab_size), bt.reshape(-1), ignore_index=BPE_PAD, reduction="sum").item())
            np_ = bt != BPE_PAD
            tot_tok += int(np_.sum().item())
            hit5 += int(((logits.topk(5, dim=-1).indices == bt.unsqueeze(-1)).any(dim=-1) & np_).sum().item())
        nll = tot_nll / max(tot_tok, 1)
        lang[s] = {"nll": round(nll, 4), "ppl": round(math.exp(min(nll, 15.0)), 2), "top5": round(hit5 / max(tot_tok, 1), 4)}

    # 3. Cross-Modal R@5 (A->V, V->A, A->W, W->A) & Full Flow Norm Ratio on Shofo
    def _sample(ch, hc):
        gen = torch.Generator(device=hc.device).manual_seed(42)
        noise = torch.randn(hc.shape[0], 768, device=hc.device, dtype=hc.dtype, generator=gen)
        return model.next_heads[ch].sample(hc, num_steps=flow_steps, noise=noise)

    xmod = {}
    for pname, src_ch, tgt_ch in [("A->V", CH_AUDIO, CH_VISION), ("V->A", CH_VISION, CH_AUDIO), ("A->W", CH_AUDIO, CH_TEXT), ("W->A", CH_TEXT, CH_AUDIO)]:
        ps, ts = [], []
        for batch in sh_loader:
            v, a, w = batch["vision"].to(device), batch["audio"].to(device), batch["text"].to(device)
            ht, vt = batch["has_text"].to(device), batch["valid_tick"].to(device)
            B, T, _ = v.shape
            cmask = torch.ones(B, T, 3, dtype=torch.bool, device=device)
            cmask[:, :, src_ch] = False
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
            nv = vt[:, :-1] & vt[:, 1:] & (ht[:, 1:] if tgt_ch == CH_TEXT else True)
            if not nv.any():
                continue
            ps.append(_sample(tgt_ch, h[:, :-1, tgt_ch][nv].float()).cpu())
            ts.append([v, a, w][tgt_ch][:, 1:][nv].float().cpu())
        xmod[pname] = round(compute_retrieval_at_k(torch.cat(ps), torch.cat(ts), pool_size=128)["R@5"], 4)

    # Full-context Norm Ratio (V, A, W)
    norms = {}
    for ch, name in enumerate(CH_NAMES):
        ps, ts = [], []
        for batch in sh_loader:
            v, a, w = batch["vision"].to(device), batch["audio"].to(device), batch["text"].to(device)
            ht, vt = batch["has_text"].to(device), batch["valid_tick"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.encode_sequence(v, a, w, ht, channel_mask=None)
            nv = vt[:, :-1] & vt[:, 1:] & (ht[:, 1:] if ch == CH_TEXT else True)
            if not nv.any():
                continue
            ps.append(_sample(ch, h[:, :-1, ch][nv].float()).cpu())
            ts.append([v, a, w][ch][:, 1:][nv].float().cpu())
        p_c, t_c = torch.cat(ps), torch.cat(ts)
        norms[name] = round(float(p_c.norm(dim=-1).mean() / max(t_c.norm(dim=-1).mean().item(), 1e-6)), 3)

    # 4. Within-Clip Multi-Horizon R@5 (k=1, 3, 6) on Shofo (stride 6 for fast snapshot)
    wc_hits = {ch: {k: [] for k in (1, 3, 6)} for ch in ("V", "A")}
    for idx in range(len(val_by_src["shofo"])):
        it = val_by_src["shofo"][idx]
        T = it["length"]
        if T <= 12:
            continue
        v0 = it["vision"].unsqueeze(0).to(device)
        a0 = it["audio"].unsqueeze(0).to(device)
        w0 = it["text"].unsqueeze(0).to(device)
        ht0 = it["has_text"].unsqueeze(0).to(device)
        bv = F.normalize(v0[0].float().cpu(), dim=-1)
        ba = F.normalize(a0[0].float().cpu(), dim=-1)
        for s in range(2, T - 6, 6):
            cv, ca, cw, cht = v0[:, : s + 1], a0[:, : s + 1], w0[:, : s + 1], ht0[:, : s + 1]
            for st in range(1, 7):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h, _ = model.encode_sequence(cv, ca, cw, cht)
                hl = h[0, -1].float()
                pv = _sample(CH_VISION, hl[CH_VISION : CH_VISION + 1])
                pa = _sample(CH_AUDIO, hl[CH_AUDIO : CH_AUDIO + 1])
                pw = _sample(CH_TEXT, hl[CH_TEXT : CH_TEXT + 1])
                if st in (1, 3, 6):
                    tgt = s + st
                    sv = F.normalize(pv.cpu(), dim=-1) @ bv.T
                    sa = F.normalize(pa.cpu(), dim=-1) @ ba.T
                    wc_hits["V"][st].append(int((sv[0] > sv[0, tgt]).sum().item()) < 5)
                    wc_hits["A"][st].append(int((sa[0] > sa[0, tgt]).sum().item()) < 5)
                cv = torch.cat([cv, pv.unsqueeze(0).to(cv.dtype)], dim=1)
                ca = torch.cat([ca, pa.unsqueeze(0).to(ca.dtype)], dim=1)
                cw = torch.cat([cw, pw.unsqueeze(0).to(cw.dtype)], dim=1)
                cht = torch.cat([cht, torch.ones(1, 1, dtype=torch.bool, device=device)], dim=1)

    wc = {ch: {str(k): round(float(np.mean(wc_hits[ch][k])) if wc_hits[ch][k] else 0.0, 4) for k in (1, 3, 6)} for ch in ("V", "A")}

    if was_train:
        model.train()
    return {"val_flow_loss": val_flow_loss, "language": lang, "cross_modal_shofo": xmod, "norm_ratio": norms, "within_clip_shofo": wc}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--size", choices=["small", "medium", "large"], required=True)
    parser.add_argument("--features_dir", type=str, default="data/features_v3")
    parser.add_argument("--out_dir", type=str, default="results/v4")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--eval_steps", nargs="+", type=int, default=[4000])
    parser.add_argument("--micro_bs", type=int, default=24)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--grad_checkpoint", action="store_true")
    parser.add_argument("--data_frac", type=float, default=1.0)
    parser.add_argument("--flow_num_samples", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_all, val_all, stats, _counts = load_v3_all(args.features_dir)
    train_recs = subsample_per_source(train_all, args.data_frac, seed=args.seed)
    val_by_src = {s: MimirV3Dataset([r for r in val_all if r["source"] == s], stats, max_ticks=64) for s in ["shofo", "qualcomm", "tinystories"]}

    train_ds = MimirV3Dataset(train_recs, stats, max_ticks=64)
    sampler = BalancedInterleavedBatchSampler(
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
    print(f"[{args.run_name}] size={args.size} params={n_params/1e6:.2f}M data_frac={args.data_frac} (n={len(train_recs)}) eff_bs={eff_bs} steps={args.steps} eval_steps={args.eval_steps}")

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
    loader_iter = iter(train_loader)

    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            batch = next(loader_iter)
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
            snap["step"] = step
            snap["tokens"] = total_tokens
            snap["flops"] = flops
            snap["elapsed"] = round(time.time() - t0, 1)
            record["eval_snapshots"].append(snap)
            print(
                f"  [EVAL @{step}] FLOPs={flops:.2e} | FlowLoss={snap['val_flow_loss']['mean']:.4f} ({snap['val_flow_loss']['V']:.3f}/{snap['val_flow_loss']['A']:.3f}/{snap['val_flow_loss']['W']:.3f}) | "
                f"PPL S/Q/T={snap['language']['shofo']['ppl']:.1f}/{snap['language']['qualcomm']['ppl']:.1f}/{snap['language']['tinystories']['ppl']:.1f} | "
                f"XMod A->V={snap['cross_modal_shofo']['A->V']:.3f} V->A={snap['cross_modal_shofo']['V->A']:.3f} | "
                f"WC-V k1/3/6={snap['within_clip_shofo']['V']['1']:.3f}/{snap['within_clip_shofo']['V']['3']:.3f}/{snap['within_clip_shofo']['V']['6']:.3f}"
            )

    # Save final checkpoint only (clean disk hygiene)
    ckpt_path = ckpt_dir / f"{args.run_name}.pt"
    torch.save({"cfg": cfg.__dict__, "model_state": model.state_dict(), "args": vars(args)}, ckpt_path)
    with open(out_dir / f"{args.run_name}.json", "w") as f:
        json.dump(record, f, indent=2)
    print(f"[{args.run_name}] DONE in {time.time()-t0:.1f}s -> {ckpt_path}")


if __name__ == "__main__":
    main()
