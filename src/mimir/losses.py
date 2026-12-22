"""Loss functions for Mimir."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION, FlowMatchingHead, MimirModel


def latent_cosine_smoothl1(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    cosine_weight: float = 0.5,
    beta: float = 1.0,
) -> torch.Tensor:
    """Combined SmoothL1 + Cosine distance loss over valid positions.

    pred, target: [B, T, D]
    valid:        [B, T] bool
    """
    if not valid.any():
        return pred.sum() * 0.0
    p = pred[valid]
    t = target[valid]
    l1 = F.smooth_l1_loss(p, t, beta=beta)
    cos = 1.0 - F.cosine_similarity(p, t, dim=-1).mean()
    return (1.0 - cosine_weight) * l1 + cosine_weight * cos


def flow_matching_loss(
    head: FlowMatchingHead,
    cond: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    num_samples: int = 2,
) -> torch.Tensor:
    """Rectified Flow-Matching velocity MSE loss over valid positions."""
    if not valid.any():
        return cond.sum() * 0.0
    c = cond[valid]    # [N, d_model]
    x1 = target[valid] # [N, D]
    if num_samples > 1:
        c = c.repeat(num_samples, 1)
        x1 = x1.repeat(num_samples, 1)
    N = x1.shape[0]
    x0 = torch.randn_like(x1)
    # Logit-normal timestep sampling (favors mid-trajectory where velocity is hardest)
    u = torch.randn(N, device=x1.device, dtype=x1.dtype)
    tau = torch.sigmoid(u)
    tau_col = tau.unsqueeze(-1)
    x_tau = (1.0 - tau_col) * x0 + tau_col * x1
    target_v = x1 - x0
    pred_v = head(x_tau, tau, c)
    return F.mse_loss(pred_v, target_v)


def sample_channel_mask(
    B: int,
    T: int,
    device: torch.device,
    drop_prob: float = 0.35,
    full_clip_drop_prob: float = 0.15,
) -> torch.Tensor:
    """Sample stochastic channel mask [B, T, 3] (True = MASKED).

    Never masks all 3 channels simultaneously at a tick (always keeps >= 1 channel).
    For `full_clip_drop_prob` of items in the batch, masks 1 or 2 entire channels
    across the whole clip to directly force cross-modal inference.
    """
    mask = torch.zeros(B, T, 3, dtype=torch.bool, device=device)
    if drop_prob <= 0.0 and full_clip_drop_prob <= 0.0:
        return mask

    # 1. Per-tick random channel masking (mask 1 or 2 channels with prob drop_prob)
    do_tick = torch.rand(B, T, device=device) < drop_prob
    # Choose which channels to mask: pick uniformly among the 6 non-empty proper subsets
    # (V), (A), (W), (V,A), (V,W), (A,W)
    subsets = torch.tensor(
        [
            [True, False, False],
            [False, True, False],
            [False, False, True],
            [True, True, False],
            [True, False, True],
            [False, True, True],
        ],
        dtype=torch.bool,
        device=device,
    )
    rand_idx = torch.randint(0, 6, (B, T), device=device)
    chosen = subsets[rand_idx]  # [B, T, 3]
    mask = torch.where(do_tick.unsqueeze(-1), chosen, mask)

    # 2. Full-clip cross-modal dropout for a fraction of batches
    if full_clip_drop_prob > 0.0:
        for b in range(B):
            if torch.rand(1, device=device).item() < full_clip_drop_prob:
                # Choose either Audio-only (mask V,W), Vision-only (mask A,W),
                # Text-only (mask V,A), or drop 1 single modality across full clip
                k = int(torch.randint(0, 6, (1,), device=device).item())
                mask[b] = subsets[k].unsqueeze(0).expand(T, 3)

    return mask


def compute_mimir_loss(
    model: MimirModel,
    batch: dict,
    channel_mask: torch.Tensor,
    recon_weight: float = 0.5,
    text_decode_weight: float = 0.25,
    flow_num_samples: int = 2,
    silence_loss_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute total training loss and per-component metrics."""
    vision = batch["vision"]          # [B, T, 768]
    audio = batch["audio"]            # [B, T, 768]
    text = batch["text"]              # [B, T, 768]
    has_text = batch["has_text"]      # [B, T] bool
    valid_tick = batch["valid_tick"]  # [B, T] bool
    word_ids = batch["word_ids"]      # [B, T] long (primary word id; 0=PAD, 1=SILENCE)

    h, _ = model.encode_sequence(
        vision, audio, text, has_text, channel_mask=channel_mask
    )

    # Next-tick alignment: predict t+1 from tick t
    h_pred = h[:, :-1]                     # [B, T-1, 3, d_model]
    next_valid = valid_tick[:, :-1] & valid_tick[:, 1:]
    v_tgt = vision[:, 1:]
    a_tgt = audio[:, 1:]
    w_tgt = text[:, 1:]
    w_next_valid = next_valid & has_text[:, 1:]

    if model.cfg.head_type == "det":
        pv = model.next_heads[CH_VISION](h_pred[:, :, CH_VISION])
        pa = model.next_heads[CH_AUDIO](h_pred[:, :, CH_AUDIO])
        pw = model.next_heads[CH_TEXT](h_pred[:, :, CH_TEXT])
        lv = latent_cosine_smoothl1(pv, v_tgt, next_valid)
        la = latent_cosine_smoothl1(pa, a_tgt, next_valid)
        lw = latent_cosine_smoothl1(pw, w_tgt, w_next_valid)
    else:
        lv = flow_matching_loss(
            model.next_heads[CH_VISION],
            h_pred[:, :, CH_VISION],
            v_tgt,
            next_valid,
            num_samples=flow_num_samples,
        )
        la = flow_matching_loss(
            model.next_heads[CH_AUDIO],
            h_pred[:, :, CH_AUDIO],
            a_tgt,
            next_valid,
            num_samples=flow_num_samples,
        )
        lw = flow_matching_loss(
            model.next_heads[CH_TEXT],
            h_pred[:, :, CH_TEXT],
            w_tgt,
            w_next_valid,
            num_samples=flow_num_samples,
        )

    next_loss = (lv + la + lw) / 3.0

    # Masked current-tick cross-modal fill-in reconstruction loss
    recon_loss = next_loss * 0.0
    if model.use_recon_head and channel_mask.any():
        mv = valid_tick & channel_mask[:, :, CH_VISION]
        ma = valid_tick & channel_mask[:, :, CH_AUDIO]
        mw = valid_tick & has_text & channel_mask[:, :, CH_TEXT]
        rv = latent_cosine_smoothl1(
            model.recon_heads[CH_VISION](h[:, :, CH_VISION]), vision, mv
        )
        ra = latent_cosine_smoothl1(
            model.recon_heads[CH_AUDIO](h[:, :, CH_AUDIO]), audio, ma
        )
        rw = latent_cosine_smoothl1(
            model.recon_heads[CH_TEXT](h[:, :, CH_TEXT]), text, mw
        )
        recon_loss = (rv + ra + rw) / 3.0

    # Decoded text cross-entropy loss on next tick's primary word token
    text_logits = model.decode_text_logits(h_pred)  # [B, T-1, vocab_size]
    next_word_ids = word_ids[:, 1:].clone()
    next_word_ids = torch.where(next_valid, next_word_ids, torch.zeros_like(next_word_ids))

    # Down-weight <SILENCE> (id=1) so active words receive strong learning signal
    weight = torch.ones(
        model.cfg.vocab_size, device=text_logits.device, dtype=text_logits.dtype
    )
    weight[1] = silence_loss_weight
    ce_loss = F.cross_entropy(
        text_logits.reshape(-1, model.cfg.vocab_size),
        next_word_ids.reshape(-1),
        weight=weight,
        ignore_index=0,  # PAD
    )

    total = next_loss + recon_weight * recon_loss + text_decode_weight * ce_loss

    stats = {
        "loss": float(total.detach().item()),
        "next_v": float(lv.detach().item()),
        "next_a": float(la.detach().item()),
        "next_w": float(lw.detach().item()),
        "recon": float(recon_loss.detach().item()),
        "text_ce": float(ce_loss.detach().item()),
    }
    return total, stats
