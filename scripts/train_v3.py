"""Train Mimir v3: Vector-only 8L d=512 8H Block-Causal Transformer + CausalSubwordLMHead CE.

Runs the clean 2x2 ablation:
  1. v3_sync_only_det
  2. v3_sync_only_flow
  3. v3_interleaved_det
  4. v3_interleaved_flow

Strict modality-presence masking: absent modalities always receive <MASK> and zero loss.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel

from mimir.data_v2 import BPE_PAD
from mimir.data_v3 import (
    BalancedInterleavedBatchSampler,
    MimirV3Dataset,
    SYNC_SOURCES,
    collate_v3,
    load_v3_all,
)
from mimir.losses import flow_matching_loss, latent_cosine_smoothl1
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v3 import MimirV3Config, MimirV3MoTModel


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_present_channel_mask(
    mod_present: torch.Tensor,  # [B, 3] bool
    T: int,
    drop_prob: float = 0.35,
    full_clip_drop_prob: float = 0.15,
) -> torch.Tensor:
    """Build [B, T, 3] mask (True = MASKED).

    Absent modalities are ALWAYS masked. Stochastic dropout only drops among
    present modalities, and ALWAYS leaves at least 1 present modality unmasked.
    """
    B, _ = mod_present.shape
    device = mod_present.device
    absent = ~mod_present.unsqueeze(1).expand(B, T, 3)
    mask = absent.clone()
    if drop_prob <= 0.0 and full_clip_drop_prob <= 0.0:
        return mask

    # Only apply stochastic dropout to sequences with >= 2 present modalities
    n_pres = mod_present.sum(dim=1)
    for b in range(B):
        np_b = int(n_pres[b].item())
        if np_b < 2:
            continue
        pres_chs = torch.nonzero(mod_present[b], as_tuple=False).squeeze(-1).tolist()
        if torch.rand(1, device=device).item() < full_clip_drop_prob:
            # Drop 1..np_b-1 channels across the entire clip
            k_drop = int(torch.randint(1, np_b, (1,), device=device).item())
            perm = random.sample(pres_chs, k_drop)
            for c in perm:
                mask[b, :, c] = True
        else:
            # Per-tick dropout
            do_drop = torch.rand(T, device=device) < drop_prob
            for t in torch.nonzero(do_drop, as_tuple=False).squeeze(-1).tolist():
                k_drop = int(torch.randint(1, np_b, (1,), device=device).item())
                perm = random.sample(pres_chs, k_drop)
                for c in perm:
                    mask[b, t, c] = True
    return mask


def apply_diffusion_forcing_noise(
    x: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Add per-sequence isotropic Gaussian noise N(0, sigma^2 I) to observed inputs."""
    if not (sigma > 0).any():
        return x
    return x + torch.randn_like(x) * sigma.view(-1, 1, 1).to(x.dtype)


def compute_v3_loss(
    model: MimirV3MoTModel,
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
    mod_present = batch["mod_present"]  # [B, 3]
    bpe_tgt = batch["bpe_tgt"]
    B, T, _ = vision.shape

    cmask = sample_present_channel_mask(mod_present, T, drop_prob, full_clip_drop_prob)

    # Diffusion-Forcing-style input noise augmentation (never touches targets, <MASK>, or <SILENCE>)
    use_noise = torch.rand(B, device=vision.device) < noise_prob
    sigma = torch.where(
        use_noise,
        torch.empty(B, device=vision.device).uniform_(noise_min, noise_max),
        torch.zeros(B, device=vision.device),
    )
    vision_in = apply_diffusion_forcing_noise(vision, sigma)
    audio_in = apply_diffusion_forcing_noise(audio, sigma)
    text_in = apply_diffusion_forcing_noise(text, sigma)

    h, _ = model.encode_sequence(vision_in, audio_in, text_in, has_text, channel_mask=cmask)
    h_pred = h[:, :-1]
    next_valid = valid_tick[:, :-1] & valid_tick[:, 1:]

    # Strict zero-loss masking for absent modalities!
    vv = next_valid & mod_present[:, CH_VISION].unsqueeze(1)
    va = next_valid & mod_present[:, CH_AUDIO].unsqueeze(1)
    vw = next_valid & mod_present[:, CH_TEXT].unsqueeze(1) & has_text[:, 1:]
    vw_all = next_valid & mod_present[:, CH_TEXT].unsqueeze(1)

    if model.cfg.head_type == "det":
        lv = latent_cosine_smoothl1(model.next_heads[CH_VISION](h_pred[:, :, CH_VISION]), vision[:, 1:], vv)
        la = latent_cosine_smoothl1(model.next_heads[CH_AUDIO](h_pred[:, :, CH_AUDIO]), audio[:, 1:], va)
        lw = latent_cosine_smoothl1(model.next_heads[CH_TEXT](h_pred[:, :, CH_TEXT]), text[:, 1:], vw)
    else:
        lv = flow_matching_loss(model.next_heads[CH_VISION], h_pred[:, :, CH_VISION], vision[:, 1:], vv, num_samples=flow_num_samples)
        la = flow_matching_loss(model.next_heads[CH_AUDIO], h_pred[:, :, CH_AUDIO], audio[:, 1:], va, num_samples=flow_num_samples)
        lw = flow_matching_loss(model.next_heads[CH_TEXT], h_pred[:, :, CH_TEXT], text[:, 1:], vw, num_samples=flow_num_samples)

    # Average only over active modality losses in batch
    active_ls = [x for x, m in [(lv, vv), (la, va), (lw, vw)] if m.any()]
    next_loss = sum(active_ls) / max(len(active_ls), 1)

    # Reconstruction loss ONLY on stochastically masked PRESENT modalities
    recon_loss = next_loss * 0.0
    if model.use_recon_head:
        pres_exp = mod_present.unsqueeze(1).expand(B, T, 3)
        stoch_masked = cmask & pres_exp
        mv = valid_tick & stoch_masked[:, :, CH_VISION]
        ma = valid_tick & stoch_masked[:, :, CH_AUDIO]
        mw = valid_tick & stoch_masked[:, :, CH_TEXT] & has_text
        r_ls = []
        if mv.any():
            r_ls.append(latent_cosine_smoothl1(model.recon_heads[CH_VISION](h[:, :, CH_VISION]), vision, mv))
        if ma.any():
            r_ls.append(latent_cosine_smoothl1(model.recon_heads[CH_AUDIO](h[:, :, CH_AUDIO]), audio, ma))
        if mw.any():
            r_ls.append(latent_cosine_smoothl1(model.recon_heads[CH_TEXT](h[:, :, CH_TEXT]), text, mw))
        if r_ls:
            recon_loss = sum(r_ls) / len(r_ls)

    # CausalSubwordLMHead CE strictly on sequences where W is present
    lm_loss = next_loss * 0.0
    if vw_all.any():
        hw_all = h_pred[:, :, CH_TEXT][vw_all]
        sil_tgt = (~has_text[:, 1:][vw_all]).long()
        sil_ce = F.cross_entropy(model.subword_lm.sil_head(hw_all), sil_tgt)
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
    return total, {
        "loss": float(total.detach().item()),
        "v": float(lv.detach().item()),
        "a": float(la.detach().item()),
        "w": float(lw.detach().item()),
        "recon": float(recon_loss.detach().item()),
        "lm": float(lm_loss.detach().item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--mode", choices=["sync_only", "interleaved"], required=True)
    parser.add_argument("--head_type", choices=["det", "flow"], required=True)
    parser.add_argument("--features_dir", type=str, default="data/features_v3")
    parser.add_argument("--out_dir", type=str, default="results/v3")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--ffn_hidden", type=int, default=1024)
    parser.add_argument("--noise_prob", type=float, default=0.5)
    parser.add_argument("--noise_min", type=float, default=0.02)
    parser.add_argument("--noise_max", type=float, default=0.15)
    parser.add_argument("--max_ticks", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log_every", type=int, default=300)
    parser.add_argument("--drop_prob", type=float, default=0.35)
    parser.add_argument("--full_clip_drop_prob", type=float, default=0.15)
    parser.add_argument("--flow_num_samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_all, val_all, stats, counts = load_v3_all(args.features_dir)
    torch.save(stats, out_dir / "v3_stats.pt")
    with open(out_dir / "v3_dataset_counts.json", "w") as f:
        json.dump(counts, f, indent=2)

    if args.mode == "sync_only":
        train_recs = [r for r in train_all if r["source"] in SYNC_SOURCES]
    else:
        train_recs = train_all

    train_ds = MimirV3Dataset(train_recs, stats, max_ticks=args.max_ticks)
    sampler = BalancedInterleavedBatchSampler(
        train_recs, batch_size=args.batch_size, steps_per_epoch=args.steps, seed=args.seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_v3, num_workers=0)

    cfg = MimirV3Config(
        latent_dim=768,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_hidden=args.ffn_hidden,
        max_ticks=args.max_ticks,
        head_type=args.head_type,
        use_recon_head=True,
        lm_max_len=12,
    )
    model = MimirV3MoTModel(cfg).to(device)
    rob = AutoModel.from_pretrained("roberta-base")
    model.subword_lm.load_roberta_embeddings(rob.embeddings.word_embeddings.weight.to(device))
    del rob

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.run_name}] mode={args.mode} head={args.head_type} params={n_params/1e6:.2f}M train_recs={len(train_recs)} steps={args.steps} quotas={sampler.quotas}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(150, args.steps // 10)
    def lr_fn(step):
        if step < warmup:
            return float(step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(args.steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    history = {"args": vars(args), "cfg": cfg.__dict__, "n_params": n_params, "logs": []}
    sums = {"loss": 0.0, "v": 0.0, "a": 0.0, "w": 0.0, "recon": 0.0, "lm": 0.0}
    n_acc = 0
    t0 = time.time()

    model.train()
    for step, batch in enumerate(train_loader, start=1):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, sd = compute_v3_loss(
                model, batch,
                drop_prob=args.drop_prob,
                full_clip_drop_prob=args.full_clip_drop_prob,
                noise_prob=args.noise_prob,
                noise_min=args.noise_min,
                noise_max=args.noise_max,
                flow_num_samples=args.flow_num_samples,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        for k in sums:
            sums[k] += sd[k]
        n_acc += 1

        if step % args.log_every == 0 or step == args.steps:
            avg = {k: v / max(n_acc, 1) for k, v in sums.items()}
            avg["step"] = step
            avg["lr"] = sched.get_last_lr()[0]
            avg["elapsed"] = round(time.time() - t0, 1)
            history["logs"].append(avg)
            print(
                f"  step {step:4d}/{args.steps} | loss={avg['loss']:.3f} "
                f"(V={avg['v']:.3f} A={avg['a']:.3f} W={avg['w']:.3f} R={avg['recon']:.3f} LM={avg['lm']:.3f}) | "
                f"lr={avg['lr']:.2e} | t={avg['elapsed']:.0f}s"
            )
            sums = {k: 0.0 for k in sums}
            n_acc = 0

    ckpt_path = ckpt_dir / f"{args.run_name}.pt"
    torch.save({"cfg": cfg.__dict__, "model_state": model.state_dict(), "args": vars(args)}, ckpt_path)
    history["elapsed_sec"] = round(time.time() - t0, 1)
    with open(out_dir / f"{args.run_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[{args.run_name}] Done in {history['elapsed_sec']}s -> {ckpt_path}")


if __name__ == "__main__":
    main()
