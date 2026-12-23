"""Train Mimir v2 (8L, d=512, 8H) with stochastic channel dropout and decoder-bridge heads."""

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

from mimir.data_v2 import BPE_PAD, MimirV2Dataset, collate_v2, load_v2_dataset
from mimir.eval_metrics import compute_retrieval_at_k, make_eval_mask
from mimir.losses import flow_matching_loss, latent_cosine_smoothl1, sample_channel_mask
from mimir.model import CH_AUDIO, CH_NAMES, CH_TEXT, CH_VISION
from mimir.model_v2 import MimirV2Config, MimirV2Model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_v2_loss(
    model: MimirV2Model,
    batch: dict,
    channel_mask: torch.Tensor,
    recon_weight: float = 0.5,
    bridge_v_weight: float = 0.5,
    bridge_a_weight: float = 0.5,
    lm_weight: float = 0.25,
    flow_num_samples: int = 4,
):
    vision = batch["vision"]
    vg4 = batch["vision_grid4"]
    audio = batch["audio"]
    af = batch["audio_frames"]
    text = batch["text"]
    has_text = batch["has_text"]
    valid_tick = batch["valid_tick"]
    bpe_tgt = batch["bpe_tgt"]

    h, _ = model.encode_sequence(vision, audio, text, has_text, channel_mask=channel_mask)
    h_pred = h[:, :-1]
    next_valid = valid_tick[:, :-1] & valid_tick[:, 1:]
    w_next_valid = next_valid & has_text[:, 1:]

    if model.cfg.head_type == "det":
        pv = model.next_heads[CH_VISION](h_pred[:, :, CH_VISION])
        pa = model.next_heads[CH_AUDIO](h_pred[:, :, CH_AUDIO])
        pw = model.next_heads[CH_TEXT](h_pred[:, :, CH_TEXT])
        lv = latent_cosine_smoothl1(pv, vision[:, 1:], next_valid)
        la = latent_cosine_smoothl1(pa, audio[:, 1:], next_valid)
        lw = latent_cosine_smoothl1(pw, text[:, 1:], w_next_valid)
    else:
        lv = flow_matching_loss(model.next_heads[CH_VISION], h_pred[:, :, CH_VISION], vision[:, 1:], next_valid, num_samples=flow_num_samples)
        la = flow_matching_loss(model.next_heads[CH_AUDIO], h_pred[:, :, CH_AUDIO], audio[:, 1:], next_valid, num_samples=flow_num_samples)
        lw = flow_matching_loss(model.next_heads[CH_TEXT], h_pred[:, :, CH_TEXT], text[:, 1:], w_next_valid, num_samples=flow_num_samples)

    next_loss = (lv + la + lw) / 3.0

    # Masked current-tick cross-modal fill-in reconstruction
    recon_loss = next_loss * 0.0
    if model.use_recon_head and channel_mask.any():
        mv = valid_tick & channel_mask[:, :, CH_VISION]
        ma = valid_tick & channel_mask[:, :, CH_AUDIO]
        mw = valid_tick & has_text & channel_mask[:, :, CH_TEXT]
        rv = latent_cosine_smoothl1(model.recon_heads[CH_VISION](h[:, :, CH_VISION]), vision, mv)
        ra = latent_cosine_smoothl1(model.recon_heads[CH_AUDIO](h[:, :, CH_AUDIO]), audio, ma)
        rw = latent_cosine_smoothl1(model.recon_heads[CH_TEXT](h[:, :, CH_TEXT]), text, mw)
        recon_loss = (rv + ra + rw) / 3.0

    # Decoder-bridge losses (trained in latent space!)
    bv_loss = next_loss * 0.0
    ba_loss = next_loss * 0.0
    if model.use_bridge_heads and next_valid.any():
        hv = h_pred[:, :, CH_VISION][next_valid]
        vg4_tgt = vg4[:, 1:][next_valid]
        vg4_pred = model.vision_grid4_head(hv)
        bv_loss = 0.5 * F.smooth_l1_loss(vg4_pred, vg4_tgt) + 0.5 * (
            1.0 - F.cosine_similarity(vg4_pred, vg4_tgt, dim=-1).mean()
        )

        ha = h_pred[:, :, CH_AUDIO][next_valid]
        af_tgt = af[:, 1:][next_valid]
        af_pred = model.audio_frames_head(ha)
        ba_loss = 0.5 * F.smooth_l1_loss(af_pred, af_tgt) + 0.5 * (
            1.0 - F.cosine_similarity(af_pred, af_tgt, dim=-1).mean()
        )

    # Open-vocab 2-layer causal subword LM loss
    lm_loss = next_loss * 0.0
    if next_valid.any():
        hw = h_pred[:, :, CH_TEXT][next_valid]
        sil_tgt = (~has_text[:, 1:][next_valid]).long()  # 0=active, 1=silence
        sil_logits = model.subword_lm.sil_head(hw)
        sil_ce = F.cross_entropy(sil_logits, sil_tgt)

        if w_next_valid.any():
            hwa = h_pred[:, :, CH_TEXT][w_next_valid]
            bpe_a = bpe_tgt[:, 1:][w_next_valid]
            tok_logits, _ = model.subword_lm(hwa, bpe_a)
            tok_ce = F.cross_entropy(
                tok_logits.reshape(-1, model.cfg.roberta_vocab_size),
                bpe_a.reshape(-1),
                ignore_index=BPE_PAD,
            )
            lm_loss = 0.3 * sil_ce + 0.7 * tok_ce
        else:
            lm_loss = 0.3 * sil_ce

    total = (
        next_loss
        + recon_weight * recon_loss
        + bridge_v_weight * bv_loss
        + bridge_a_weight * ba_loss
        + lm_weight * lm_loss
    )
    stats = {
        "loss": float(total.detach().item()),
        "next_v": float(lv.detach().item()),
        "next_a": float(la.detach().item()),
        "next_w": float(lw.detach().item()),
        "recon": float(recon_loss.detach().item()),
        "bv": float(bv_loss.detach().item()),
        "ba": float(ba_loss.detach().item()),
        "lm": float(lm_loss.detach().item()),
    }
    return total, stats


@torch.inference_mode()
def eval_v2_mode(
    model: MimirV2Model,
    loader: DataLoader,
    device: torch.device,
    mode: str = "full",
    pool_size: int = 128,
    flow_steps: int = 12,
    motion_quantile: float = 0.75,
) -> dict:
    """Evaluate retrieval on All-Ticks AND Top-25% High-Motion / Scene-Change Vision split."""
    model.eval()
    preds = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    targets = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    v_deltas = []

    for batch in loader:
        vision = batch["vision"].to(device)
        audio = batch["audio"].to(device)
        text = batch["text"].to(device)
        has_text = batch["has_text"].to(device)
        valid_tick = batch["valid_tick"].to(device)
        B, T, _ = vision.shape

        cmask = make_eval_mask(B, T, mode, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h, _ = model.encode_sequence(vision, audio, text, has_text, channel_mask=cmask)
        h_pred = h[:, :-1]
        next_valid = valid_tick[:, :-1] & valid_tick[:, 1:]
        w_valid = next_valid & has_text[:, 1:]

        # Track frame-to-frame motion delta ||V_{t+1} - V_t||
        delta = (vision[:, 1:] - vision[:, :-1]).float().norm(dim=-1)
        if next_valid.any():
            v_deltas.append(delta[next_valid].cpu())

        for ch, tgt_t, mv in [
            (CH_VISION, vision[:, 1:], next_valid),
            (CH_AUDIO, audio[:, 1:], next_valid),
            (CH_TEXT, text[:, 1:], w_valid),
        ]:
            if not mv.any():
                continue
            hc = h_pred[:, :, ch][mv].float()
            tc = tgt_t[mv].float()
            if model.cfg.head_type == "det":
                pc = model.next_heads[ch](hc)
            else:
                gen = torch.Generator(device=device).manual_seed(42)
                noise = torch.randn(hc.shape[0], tc.shape[-1], device=device, dtype=hc.dtype, generator=gen)
                pc = model.next_heads[ch].sample(hc, num_steps=flow_steps, noise=noise)
            preds[ch].append(pc.cpu())
            targets[ch].append(tc.cpu())

    res = {"mode": mode}
    for ch, name in enumerate(CH_NAMES):
        p = torch.cat(preds[ch], dim=0)
        t = torch.cat(targets[ch], dim=0)
        r = compute_retrieval_at_k(p, t, pool_size=pool_size)
        r["norm_ratio"] = float(p.norm(dim=-1).mean() / max(t.norm(dim=-1).mean().item(), 1e-6))
        r["var_ratio"] = float(p.std(dim=0).mean() / max(t.std(dim=0).mean().item(), 1e-6))
        res[name] = r

    # Top-25% High-Motion / Scene-Change Vision eval split!
    vp = torch.cat(preds[CH_VISION], dim=0)
    vt = torch.cat(targets[CH_VISION], dim=0)
    vd = torch.cat(v_deltas, dim=0)
    thresh = float(torch.quantile(vd, motion_quantile).item())
    hm_mask = vd >= thresh
    res["V_high_motion"] = compute_retrieval_at_k(
        vp[hm_mask], vt[hm_mask], pool_size=pool_size
    ) | {"motion_thresh": round(thresh, 3), "n_hm": int(hm_mask.sum().item())}
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--features_dir", type=str, default="data/features_v2")
    parser.add_argument("--out_dir", type=str, default="results/v2")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--head_type", type=str, choices=["det", "flow"], default="det")
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--drop_prob", type=float, default=0.35)
    parser.add_argument("--full_clip_drop_prob", type=float, default=0.15)
    parser.add_argument("--recon_weight", type=float, default=0.5)
    parser.add_argument("--bridge_v_weight", type=float, default=0.5)
    parser.add_argument("--bridge_a_weight", type=float, default=0.5)
    parser.add_argument("--lm_weight", type=float, default=0.25)
    parser.add_argument("--flow_num_samples", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--pool_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_clips, val_clips, stats = load_v2_dataset(args.features_dir)
    train_ds = MimirV2Dataset(train_clips, stats, max_ticks=24)
    val_ds = MimirV2Dataset(val_clips, stats, max_ticks=24)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_v2, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_v2, num_workers=0)

    cfg = MimirV2Config(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        head_type=args.head_type,
        use_recon_head=(args.recon_weight > 0),
        use_bridge_heads=True,
    )
    model = MimirV2Model(cfg).to(device)

    # Load frozen RoBERTa-base embeddings into subword_lm
    rob = AutoModel.from_pretrained("roberta-base")
    model.subword_lm.load_roberta_embeddings(rob.embeddings.word_embeddings.weight.to(device))
    del rob

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.run_name}] head={args.head_type} params={n_params/1e6:.2f}M train={len(train_ds)} val={len(val_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = max(3, args.epochs // 12)
    def lr_fn(ep):
        if ep < warmup:
            return float(ep + 1) / warmup
        prog = (ep - warmup) / max(args.epochs - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

    history = {"args": vars(args), "cfg": cfg.__dict__, "n_params": n_params, "epochs": [], "train": [], "val_eval": []}
    best_score = -1.0
    ckpt_path = ckpt_dir / f"{args.run_name}_best.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "next_v": 0.0, "next_a": 0.0, "next_w": 0.0, "recon": 0.0, "bv": 0.0, "ba": 0.0, "lm": 0.0}
        steps = 0
        for batch in train_loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            B, T, _ = batch["vision"].shape
            cmask = sample_channel_mask(B, T, device, args.drop_prob, args.full_clip_drop_prob)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, sd = compute_v2_loss(
                    model, batch, cmask,
                    recon_weight=args.recon_weight,
                    bridge_v_weight=args.bridge_v_weight,
                    bridge_a_weight=args.bridge_a_weight,
                    lm_weight=args.lm_weight,
                    flow_num_samples=args.flow_num_samples,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for k in sums:
                sums[k] += sd[k]
            steps += 1
        sched.step()
        avg = {k: v / max(steps, 1) for k, v in sums.items()}
        history["epochs"].append(epoch)
        history["train"].append(avg)

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            full_r = eval_v2_mode(model, val_loader, device, "full", args.pool_size)
            ao_r = eval_v2_mode(model, val_loader, device, "audio_only", args.pool_size)
            vo_r = eval_v2_mode(model, val_loader, device, "vision_only", args.pool_size)

            full_avg = (full_r["V"]["R@5"] + full_r["A"]["R@5"] + full_r["W"]["R@5"]) / 3.0
            xmod_avg = (ao_r["V"]["R@5"] + ao_r["W"]["R@5"] + vo_r["A"]["R@5"] + vo_r["W"]["R@5"]) / 4.0
            score = 0.5 * full_avg + 0.5 * xmod_avg

            history["val_eval"].append({"epoch": epoch, "full": full_r, "audio_only": ao_r, "vision_only": vo_r, "score": score})
            print(
                f"  ep {epoch:3d}/{args.epochs} | loss={avg['loss']:.3f} (V={avg['next_v']:.3f} A={avg['next_a']:.3f} W={avg['next_w']:.3f} BV={avg['bv']:.3f} BA={avg['ba']:.3f} LM={avg['lm']:.3f}) | "
                f"Full V/A/W={full_r['V']['R@5']:.3f}/{full_r['A']['R@5']:.3f}/{full_r['W']['R@5']:.3f} (HM-V={full_r['V_high_motion']['R@5']:.3f}) | "
                f"A->V/W={ao_r['V']['R@5']:.3f}/{ao_r['W']['R@5']:.3f} V->A/W={vo_r['A']['R@5']:.3f}/{vo_r['W']['R@5']:.3f} | t={time.time()-t0:.0f}s"
            )
            if score > best_score:
                best_score = score
                torch.save({"cfg": cfg.__dict__, "model_state": model.state_dict(), "epoch": epoch, "best_score": best_score, "args": vars(args)}, ckpt_path)

    history["best_score"] = best_score
    history["elapsed_sec"] = round(time.time() - t0, 1)
    with open(out_dir / f"{args.run_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[{args.run_name}] Done in {history['elapsed_sec']}s. Best={best_score:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
