"""Evaluation metrics for Mimir: retrieval, cross-modal prediction, flow diversity, and attention analysis."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mimir.data import PAD_ID, SILENCE_ID
from mimir.model import (
    CH_AUDIO,
    CH_NAMES,
    CH_TEXT,
    CH_VISION,
    NUM_CHANNELS,
    MimirModel,
)


def compute_retrieval_at_k(
    preds: torch.Tensor,
    targets: torch.Tensor,
    pool_size: int = 128,
    ks: Tuple[int, ...] = (1, 5, 10),
    seed: int = 42,
    num_trials: int = 5,
) -> Dict[str, float]:
    """Compute Recall@K in a pool of `pool_size` candidates using cosine similarity.

    If N < pool_size, evaluates against all N candidates (and reports actual pool size).
    Averaged over `num_trials` random distractor draws when N > pool_size.
    """
    N = preds.shape[0]
    if N == 0:
        return {f"R@{k}": 0.0 for k in ks} | {"mean_cos": 0.0, "n": 0, "pool": 0}

    p = F.normalize(preds.float(), dim=-1)
    t = F.normalize(targets.float(), dim=-1)
    mean_cos = float((p * t).sum(dim=-1).mean().item())

    actual_pool = min(pool_size, N)
    rng = np.random.default_rng(seed)

    if actual_pool == N:
        sim = p @ t.T  # [N, N]
        ranks = (sim > sim.diag().unsqueeze(1)).sum(dim=1)  # 0-indexed rank
        res = {f"R@{k}": float((ranks < k).float().mean().item()) for k in ks}
        res["mean_cos"] = mean_cos
        res["n"] = N
        res["pool"] = actual_pool
        return res

    recalls = {k: [] for k in ks}
    for _ in range(num_trials):
        idx = rng.choice(N, size=actual_pool, replace=False)
        idx_t = torch.from_numpy(idx)
        sim = p[idx_t] @ t[idx_t].T  # [P, P]
        ranks = (sim > sim.diag().unsqueeze(1)).sum(dim=1)
        for k in ks:
            recalls[k].append(float((ranks < k).float().mean().item()))

    res = {f"R@{k}": float(np.mean(recalls[k])) for k in ks}
    res["mean_cos"] = mean_cos
    res["n"] = N
    res["pool"] = actual_pool
    return res


@torch.inference_mode()
def predict_next_latents(
    model: MimirModel,
    h_pred: torch.Tensor,
    channel: int,
    flow_steps: int = 16,
    flow_samples: int = 1,
    seed: int = 42,
) -> Tuple[torch.Tensor, Optional[float]]:
    """Predict next-tick latents from hidden states h_pred [N, d_model].

    Returns (pred_mean [N, 768], pairwise_diversity_or_None).
    """
    head = model.next_heads[channel]
    if model.cfg.head_type == "det":
        return head(h_pred), None

    # Flow-matching head
    gen = torch.Generator(device=h_pred.device).manual_seed(seed)
    samples = []
    for _ in range(flow_samples):
        noise = torch.randn(
            h_pred.shape[0],
            model.cfg.latent_dim,
            device=h_pred.device,
            dtype=h_pred.dtype,
            generator=gen,
        )
        s = head.sample(h_pred, num_steps=flow_steps, noise=noise)
        samples.append(s)
    if flow_samples == 1:
        return samples[0], None

    stacked = torch.stack(samples, dim=0)  # [K, N, D]
    pred_mean = stacked.mean(dim=0)
    # Pairwise cosine distance across samples for the same condition
    normed = F.normalize(stacked.float(), dim=-1)  # [K, N, D]
    # Compute mean off-diagonal cosine similarity
    K = flow_samples
    sim_sum = 0.0
    pairs = 0
    for i in range(K):
        for j in range(i + 1, K):
            sim_sum += float((normed[i] * normed[j]).sum(dim=-1).mean().item())
            pairs += 1
    mean_pair_cos = sim_sum / max(pairs, 1)
    diversity = 1.0 - mean_pair_cos
    return pred_mean, diversity


def make_eval_mask(
    B: int, T: int, mode: str, device: torch.device
) -> Optional[torch.Tensor]:
    """Build deterministic channel mask [B, T, 3] (True = MASKED) for eval modes."""
    if mode == "full":
        return None
    mask = torch.zeros(B, T, NUM_CHANNELS, dtype=torch.bool, device=device)
    if mode == "audio_only":
        mask[:, :, CH_VISION] = True
        mask[:, :, CH_TEXT] = True
    elif mode == "vision_only":
        mask[:, :, CH_AUDIO] = True
        mask[:, :, CH_TEXT] = True
    elif mode == "text_only":
        mask[:, :, CH_VISION] = True
        mask[:, :, CH_AUDIO] = True
    elif mode == "vision_audio":
        mask[:, :, CH_TEXT] = True
    else:
        raise ValueError(f"Unknown eval mode: {mode}")
    return mask


@torch.inference_mode()
def evaluate_mode(
    model: MimirModel,
    loader: DataLoader,
    device: torch.device,
    mode: str = "full",
    pool_size: int = 128,
    flow_steps: int = 16,
    flow_samples: int = 1,
    compute_diversity: bool = False,
) -> Dict:
    """Evaluate model on held-out loader under a specific context masking mode."""
    model.eval()
    preds = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    targets = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    diversities = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}

    text_top1_active = 0
    text_top5_active = 0
    text_total_active = 0
    text_top1_all = 0
    text_total_all = 0

    for batch in loader:
        vision = batch["vision"].to(device)
        audio = batch["audio"].to(device)
        text = batch["text"].to(device)
        has_text = batch["has_text"].to(device)
        valid_tick = batch["valid_tick"].to(device)
        word_ids = batch["word_ids"].to(device)
        B, T, _ = vision.shape

        cmask = make_eval_mask(B, T, mode, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h, _ = model.encode_sequence(
                vision, audio, text, has_text, channel_mask=cmask
            )
            h_pred = h[:, :-1]  # [B, T-1, 3, d_model]
            text_logits = model.decode_text_logits(h_pred)  # [B, T-1, vocab]

        next_valid = valid_tick[:, :-1] & valid_tick[:, 1:]
        w_valid = next_valid & has_text[:, 1:]

        # Gather predictions for each channel
        for ch, tgt_tensor, mask_valid in [
            (CH_VISION, vision[:, 1:], next_valid),
            (CH_AUDIO, audio[:, 1:], next_valid),
            (CH_TEXT, text[:, 1:], w_valid),
        ]:
            if not mask_valid.any():
                continue
            h_c = h_pred[:, :, ch][mask_valid].float()
            t_c = tgt_tensor[mask_valid].float()
            k_samp = flow_samples if (model.cfg.head_type == "flow" and compute_diversity) else 1
            p_c, div = predict_next_latents(
                model, h_c, ch, flow_steps=flow_steps, flow_samples=k_samp
            )
            preds[ch].append(p_c.cpu())
            targets[ch].append(t_c.cpu())
            if div is not None:
                diversities[ch].append(div)

        # Text decoding accuracy (excluding PAD=0)
        nw = word_ids[:, 1:]
        logits_flat = text_logits[next_valid].float()
        targets_flat = nw[next_valid]
        non_pad = targets_flat != PAD_ID
        if non_pad.any():
            lf = logits_flat[non_pad]
            tf = targets_flat[non_pad]
            top5 = lf.topk(5, dim=-1).indices
            text_top1_all += int((top5[:, 0] == tf).sum().item())
            text_total_all += int(tf.numel())

            active = tf != SILENCE_ID
            if active.any():
                lfa = lf[active]
                tfa = tf[active]
                top5a = lfa.topk(5, dim=-1).indices
                text_top1_active += int((top5a[:, 0] == tfa).sum().item())
                text_top5_active += int((top5a == tfa.unsqueeze(-1)).any(dim=-1).sum().item())
                text_total_active += int(tfa.numel())

    results: Dict = {"mode": mode}
    for ch, name in enumerate(CH_NAMES):
        p_all = torch.cat(preds[ch], dim=0)
        t_all = torch.cat(targets[ch], dim=0)
        r = compute_retrieval_at_k(p_all, t_all, pool_size=pool_size)
        if diversities[ch]:
            r["sample_diversity"] = float(np.mean(diversities[ch]))
        # Measure prediction norm / target norm ratio (representation sharpness!)
        r["norm_ratio"] = float(
            p_all.norm(dim=-1).mean().item() / max(t_all.norm(dim=-1).mean().item(), 1e-6)
        )
        # Measure batch variance ratio (collapse check)
        r["var_ratio"] = float(
            p_all.std(dim=0).mean().item() / max(t_all.std(dim=0).mean().item(), 1e-6)
        )
        results[name] = r

    results["text_decode"] = {
        "top1_all": text_top1_all / max(text_total_all, 1),
        "top1_active": text_top1_active / max(text_total_active, 1),
        "top5_active": text_top5_active / max(text_total_active, 1),
        "n_active": text_total_active,
    }
    return results


@torch.inference_mode()
def evaluate_copy_baseline(loader: DataLoader, pool_size: int = 128) -> Dict:
    """Evaluate naive 'copy previous tick' baseline: pred_{t+1} = x_t."""
    preds = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    targets = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}

    for batch in loader:
        vision = batch["vision"]
        audio = batch["audio"]
        text = batch["text"]
        has_text = batch["has_text"]
        valid_tick = batch["valid_tick"]

        next_valid = valid_tick[:, :-1] & valid_tick[:, 1:]
        w_valid = next_valid & has_text[:, :-1] & has_text[:, 1:]

        for ch, x, mv in [
            (CH_VISION, vision, next_valid),
            (CH_AUDIO, audio, next_valid),
            (CH_TEXT, text, w_valid),
        ]:
            if mv.any():
                preds[ch].append(x[:, :-1][mv].float())
                targets[ch].append(x[:, 1:][mv].float())

    results: Dict = {"mode": "copy_prev_baseline"}
    for ch, name in enumerate(CH_NAMES):
        p_all = torch.cat(preds[ch], dim=0)
        t_all = torch.cat(targets[ch], dim=0)
        results[name] = compute_retrieval_at_k(p_all, t_all, pool_size=pool_size)
    return results


@torch.inference_mode()
def analyze_attention_weights(
    model: MimirModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 4,
) -> Dict:
    """Compute cross-channel attention flow matrix [L, 3_query, 3_key] averaged over heads & valid ticks.

    Also returns separate matrices for same-tick (t_k == t_q) and past-tick (t_k < t_q).
    """
    model.eval()
    L = model.cfg.n_layers
    total_mat = np.zeros((L, 3, 3), dtype=np.float64)
    same_mat = np.zeros((L, 3, 3), dtype=np.float64)
    past_mat = np.zeros((L, 3, 3), dtype=np.float64)
    count = 0

    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        vision = batch["vision"].to(device)
        audio = batch["audio"].to(device)
        text = batch["text"].to(device)
        has_text = batch["has_text"].to(device)
        valid_tick = batch["valid_tick"].to(device)
        B, T, _ = vision.shape

        _, attns = model.encode_sequence(
            vision, audio, text, has_text, channel_mask=None, return_attn=True
        )
        assert attns is not None

        # Precompute tick indices
        pos = torch.arange(T * NUM_CHANNELS, device=device)
        tick_idx = pos // NUM_CHANNELS
        same_tick = tick_idx.unsqueeze(0) == tick_idx.unsqueeze(1)  # [3T, 3T]
        past_tick = tick_idx.unsqueeze(0) < tick_idx.unsqueeze(1)   # [3T, 3T]

        # Skip tick 0 for past_tick normalization
        for l_idx, a in enumerate(attns):
            # a: [B, H, 3T, 3T], average over heads
            am = a.mean(dim=1).float()  # [B, 3T, 3T]
            for b in range(B):
                vlen = int(valid_tick[b].sum().item())
                if vlen < 2:
                    continue
                S = vlen * NUM_CHANNELS
                ab = am[b, :S, :S]
                st = same_tick[:S, :S]
                pt = past_tick[:S, :S]

                for q_ch in range(3):
                    q_rows = torch.arange(q_ch, S, NUM_CHANNELS, device=device)
                    for k_ch in range(3):
                        k_cols = torch.arange(k_ch, S, NUM_CHANNELS, device=device)
                        sub = ab[q_rows][:, k_cols]
                        total_mat[l_idx, q_ch, k_ch] += float(sub.mean().item()) * vlen
                        # Same tick mass (diagonal of tick x tick)
                        sub_st = sub * st[q_rows][:, k_cols].float()
                        same_mat[l_idx, q_ch, k_ch] += float(sub_st.sum(dim=1).mean().item())
                        # Past tick mass (strictly lower triangle)
                        sub_pt = sub * pt[q_rows][:, k_cols].float()
                        past_mat[l_idx, q_ch, k_ch] += float(sub_pt.sum(dim=1)[1:].mean().item())
                count += 1

    # Normalize each row so it sums to 1.0
    total_mat /= max(count, 1)
    for l_idx in range(L):
        for q_ch in range(3):
            s = total_mat[l_idx, q_ch].sum()
            if s > 0:
                total_mat[l_idx, q_ch] /= s
            ss = same_mat[l_idx, q_ch].sum()
            if ss > 0:
                same_mat[l_idx, q_ch] /= ss
            sp = past_mat[l_idx, q_ch].sum()
            if sp > 0:
                past_mat[l_idx, q_ch] /= sp

    return {
        "channels": list(CH_NAMES),
        "total": total_mat.tolist(),
        "same_tick": same_mat.tolist(),
        "past_tick": past_mat.tolist(),
    }
