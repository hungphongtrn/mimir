#!/usr/bin/env python3
"""Mimir v12 Mechanistic & Emergent Joint-Multimodality Probe.

Runs five mechanistic probes on the v12 live-encoder checkpoint using
held-out RealTalk cache shards (zero training overlap):

  PROBE 1: Causal joint A+V sync kill-test across 6 conditions (matched,
           time-shifted vision +2.0s, swapped vision, swapped audio,
           blind A-only, deaf V-only).
  PROBE 2: Cross-modal flow synergy (A-flow with/without matched Vision;
           V-flow with/without matched Audio).
  PROBE 3: Foveal resampler specialization/collapse audit (xattn1/xattn2
           normalized entropy, top-10% mass, query pairwise cosine, spatial
           centroid spread, center-face mass).
  PROBE 4: Layer-by-layer A<->V<->W entanglement across SmolLM2 layers on
           matched vs swapped-vision clips.
  PROBE 5: Word-level emergent wins/losses (matched A+V vs blind A-only).

The script validates its packing/forward against model.forward_batch on one
clip before the full run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Keep HF offline/tokenless for deterministic cache-only runs.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import build_overclock_attn_mask
from mimir.model_v12_live import MimirV12Live, load_checkpoint_state_safe, resolve_resampler_version

CONDITIONS = [
    ("matched_AV", False, False),
    ("time_shifted_vision_plus4ticks", False, False),
    ("swapped_vision", False, False),
    ("swapped_audio", False, False),
    ("blind_A_only", True, False),
    ("deaf_V_only", False, True),
]
COND_KEYS = [c[0] for c in CONDITIONS]


def resampler_forward_with_attn(resampler, patches: torch.Tensor):
    """Exact replica of FovealAttentionResampler.forward returning xattn1/2 weights.

    Returns (out [N,16,D], attn1 [N,16,256], attn2 [N,16,256]) where attention
    weights are averaged over the 8 heads (PyTorch average_attn_weights=True).
    """
    n = patches.shape[0]
    kv = resampler.in_proj(patches) + resampler.patch_pos[:, : patches.shape[1], :]
    q = resampler.queries.expand(n, -1, -1)

    kv1 = resampler.ln_kv1(kv)
    attn_out1, w1 = resampler.xattn1(
        resampler.ln_q1(q), kv1, kv1, need_weights=True, average_attn_weights=True
    )
    q = q + attn_out1
    q = q + resampler.ffn1(q)

    kv2 = resampler.ln_kv2(kv)
    attn_out2, w2 = resampler.xattn2(
        resampler.ln_q2(q), kv2, kv2, need_weights=True, average_attn_weights=True
    )
    q = q + attn_out2
    q = q + resampler.ffn2(q)
    return resampler.out_ln(q), w1, w2


class AttnStatsAccumulator:
    """Streaming statistics for xattn attention weights [N,16,256]."""

    def __init__(self, name: str):
        self.name = name
        self.n_frames = 0
        self.attn_sum = torch.zeros(16, 256, dtype=torch.float64)
        self.ent_sum = torch.zeros(16, dtype=torch.float64)
        self.ent_sq_sum = torch.zeros(16, dtype=torch.float64)
        self.top_sum = torch.zeros(16, dtype=torch.float64)
        self.top_sq_sum = torch.zeros(16, dtype=torch.float64)
        self.center_sum = torch.zeros(16, dtype=torch.float64)
        self.center_sq_sum = torch.zeros(16, dtype=torch.float64)
        self.row_sum = torch.zeros(16, dtype=torch.float64)
        self.col_sum = torch.zeros(16, dtype=torch.float64)
        self.row_sq_sum = torch.zeros(16, dtype=torch.float64)
        self.col_sq_sum = torch.zeros(16, dtype=torch.float64)
        self.pair_cos_sum = 0.0
        self.pair_cos_sq_sum = 0.0

    @staticmethod
    def _templates(device):
        rows = torch.arange(256, device=device, dtype=torch.float32) // 16
        cols = torch.arange(256, device=device, dtype=torch.float32) % 16
        center_mask = ((rows >= 3) & (rows <= 12) & (cols >= 4) & (cols <= 11)).float()
        return rows, cols, center_mask

    def update(self, weights: torch.Tensor):
        w = weights.detach().float()  # [N,16,256]
        n = w.shape[0]
        if n == 0:
            return
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        log_w = torch.log(w.clamp_min(1e-12))
        ent = -(w * log_w).sum(dim=-1) / math.log(256.0)  # [N,16] in [0,1]
        k_top = int(math.ceil(0.10 * 256))  # 26 patches (10.16% of grid)
        top_vals, _ = torch.topk(w, k=k_top, dim=-1)
        top_mass = top_vals.sum(dim=-1)  # [N,16]
        rows, cols, center_mask = self._templates(w.device)
        center_mass = (w * center_mask).sum(dim=-1)  # [N,16]
        row_m = (w * rows).sum(dim=-1)
        col_m = (w * cols).sum(dim=-1)
        row2_m = (w * (rows * rows)).sum(dim=-1)
        col2_m = (w * (cols * cols)).sum(dim=-1)

        # Per-frame pairwise cosine across the 16 query attention maps.
        wn = F.normalize(w.reshape(-1, 256), dim=-1, eps=1e-12).reshape(n, 16, 256)
        cosm = torch.bmm(wn, wn.transpose(1, 2))  # [N,16,16]
        off_mean = (cosm.sum(dim=(1, 2)) - 16.0) / (16.0 * 15.0)  # [N]

        self.n_frames += int(n)
        self.attn_sum += w.sum(dim=0).cpu().double()
        self.ent_sum += ent.sum(dim=0).cpu().double()
        self.ent_sq_sum += (ent * ent).sum(dim=0).cpu().double()
        self.top_sum += top_mass.sum(dim=0).cpu().double()
        self.top_sq_sum += (top_mass * top_mass).sum(dim=0).cpu().double()
        self.center_sum += center_mass.sum(dim=0).cpu().double()
        self.center_sq_sum += (center_mass * center_mass).sum(dim=0).cpu().double()
        self.row_sum += row_m.sum(dim=0).cpu().double()
        self.col_sum += col_m.sum(dim=0).cpu().double()
        self.row_sq_sum += row2_m.sum(dim=0).cpu().double()
        self.col_sq_sum += col2_m.sum(dim=0).cpu().double()
        self.pair_cos_sum += float(off_mean.sum().item())
        self.pair_cos_sq_sum += float((off_mean * off_mean).sum().item())

    def finalize(self) -> dict:
        n = max(1, self.n_frames)
        ent_mean = self.ent_sum / n
        ent_var = (self.ent_sq_sum / n - ent_mean * ent_mean).clamp_min(0.0)
        ent_pooled_mean = float(self.ent_sum.sum().item() / (n * 16))
        ent_pooled_std = float(
            max(0.0, (self.ent_sq_sum.sum().item() / (n * 16)) - ent_pooled_mean ** 2) ** 0.5
        )
        top_mean = self.top_sum / n
        top_var = (self.top_sq_sum / n - top_mean * top_mean).clamp_min(0.0)
        top_pooled_mean = float(self.top_sum.sum().item() / (n * 16))
        top_pooled_std = float(
            max(0.0, (self.top_sq_sum.sum().item() / (n * 16)) - top_pooled_mean ** 2) ** 0.5
        )
        center_mean = self.center_sum / n
        center_pooled_mean = float(self.center_sum.sum().item() / (n * 16))
        center_pooled_std = float(
            max(0.0, (self.center_sq_sum.sum().item() / (n * 16)) - center_pooled_mean ** 2) ** 0.5
        )
        center_grid_fraction = 80.0 / 256.0  # rows 3..12, cols 4..11

        centroid_row = self.row_sum / n
        centroid_col = self.col_sum / n
        q_rows = centroid_row.numpy()
        q_cols = centroid_col.numpy()
        pts = np.stack([q_rows, q_cols], axis=1)
        pair_dists = []
        for i in range(16):
            for j in range(i + 1, 16):
                pair_dists.append(float(np.linalg.norm(pts[i] - pts[j])))
        per_query_spatial_std_row = torch.sqrt(
            (self.row_sq_sum / n - centroid_row * centroid_row).clamp_min(0.0)
        )
        per_query_spatial_std_col = torch.sqrt(
            (self.col_sq_sum / n - centroid_col * centroid_col).clamp_min(0.0)
        )

        # Cosine between the 16 frame-averaged query attention maps.
        mean_maps = self.attn_sum / n  # [16,256]
        mn = F.normalize(mean_maps.float(), dim=-1, eps=1e-12)
        map_cosm = mn @ mn.T
        map_cos_vals = []
        for i in range(16):
            for j in range(i + 1, 16):
                map_cos_vals.append(float(map_cosm[i, j].item()))

        pair_mean = self.pair_cos_sum / n
        pair_std = float(max(0.0, (self.pair_cos_sq_sum / n) - pair_mean ** 2) ** 0.5)

        return {
            "n_frames": int(self.n_frames),
            "n_queries": 16,
            "n_patches": 256,
            "note": "Attention weights are averaged over the 8 attention heads.",
            "a_mean_normalized_entropy": {
                "pooled_mean": round(ent_pooled_mean, 6),
                "pooled_std": round(ent_pooled_std, 6),
                "per_query_mean": [round(float(x), 6) for x in ent_mean.tolist()],
                "per_query_std": [round(float(x), 6) for x in ent_var.sqrt().tolist()],
                "min_query_mean": round(float(ent_mean.min().item()), 6),
                "max_query_mean": round(float(ent_mean.max().item()), 6),
                "interpretation": "0=one-patch focus, 1=uniform average-pool collapse",
            },
            "b_top10pct_mass": {
                "k_patches": 26,
                "uniform_baseline": round(26.0 / 256.0, 6),
                "pooled_mean": round(top_pooled_mean, 6),
                "pooled_std": round(top_pooled_std, 6),
                "per_query_mean": [round(float(x), 6) for x in top_mean.tolist()],
                "per_query_std": [round(float(x), 6) for x in top_var.sqrt().tolist()],
            },
            "c_query_diversity": {
                "per_frame_pairwise_attn_map_cosine_mean": round(pair_mean, 6),
                "per_frame_pairwise_attn_map_cosine_std": round(pair_std, 6),
                "time_averaged_pairwise_attn_map_cosine_mean": round(float(np.mean(map_cos_vals)), 6),
                "time_averaged_pairwise_attn_map_cosine_min": round(float(np.min(map_cos_vals)), 6),
                "time_averaged_pairwise_attn_map_cosine_max": round(float(np.max(map_cos_vals)), 6),
                "centroid_row_per_query": [round(float(x), 3) for x in q_rows.tolist()],
                "centroid_col_per_query": [round(float(x), 3) for x in q_cols.tolist()],
                "centroid_std_across_queries_row": round(float(np.std(q_rows)), 4),
                "centroid_std_across_queries_col": round(float(np.std(q_cols)), 4),
                "mean_pairwise_centroid_distance_grid": round(float(np.mean(pair_dists)), 4),
                "max_pairwise_centroid_distance_grid": round(float(np.max(pair_dists)), 4),
                "mean_per_query_spatial_std_row": round(float(per_query_spatial_std_row.mean().item()), 4),
                "mean_per_query_spatial_std_col": round(float(per_query_spatial_std_col.mean().item()), 4),
            },
            "d_center_face_region": {
                "region_rows": "3..12",
                "region_cols": "4..11",
                "region_patches": 80,
                "uniform_baseline_mass": round(center_grid_fraction, 6),
                "pooled_mean_center_mass": round(center_pooled_mean, 6),
                "pooled_std_center_mass": round(center_pooled_std, 6),
                "per_query_mean_center_mass": [round(float(x), 6) for x in center_mean.tolist()],
                "enrichment_vs_uniform": round(center_pooled_mean / center_grid_fraction, 4),
                "mean_border_mass": round(1.0 - center_pooled_mean, 6),
                "center_to_border_ratio": round(center_pooled_mean / max(1e-9, 1.0 - center_pooled_mean), 4),
                "queries_above_uniform_fraction": round(
                    float((center_mean > center_grid_fraction).float().mean().item()), 4
                ),
            },
        }


def flow_loss_rows_with_grid(
    head,
    cond: torch.Tensor,
    target: torch.Tensor,
    x0_grid: torch.Tensor,
    t_grid: torch.Tensor,
    row_bidx: torch.Tensor,
    row_tick: torch.Tensor,
    row_slot: torch.Tensor,
    huber_beta: float,
) -> torch.Tensor:
    """Deterministic paired flow loss per valid slot row.

    x0_grid/t_grid: [M, B, T-1, N_slots, D] / [M, B, T-1, N_slots]. Same grid
    is reused across all conditions so conditioning effects are measured with
    identical x0/tau per (clip, tick, slot).
    """
    n = cond.shape[0]
    if n == 0:
        return cond.new_zeros((0,))
    m = x0_grid.shape[0]
    d = cond.shape[-1]
    lat = target.shape[-1]
    x0 = x0_grid[:, row_bidx, row_tick, row_slot, :]  # [M,N,lat]
    x0 = x0.permute(1, 0, 2).reshape(n * m, lat)
    x1 = target.unsqueeze(1).expand(n, m, lat).reshape(n * m, lat)
    t = t_grid[:, row_bidx, row_tick, row_slot].permute(1, 0).reshape(n * m)
    c = cond.unsqueeze(1).expand(n, m, d).reshape(n * m, d)
    xt = (1.0 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
    pred = head(xt, t, c)
    if huber_beta > 0.0:
        loss = F.smooth_l1_loss(
            pred.float(), (x1 - x0).float(), beta=huber_beta, reduction="none"
        ).mean(dim=-1)
    else:
        loss = F.mse_loss(pred.float(), (x1 - x0).float(), reduction="none").mean(dim=-1)
    return loss.view(n, m).mean(dim=1)


@torch.inference_mode()
def pack_and_forward(
    model: MimirV12Live,
    device: torch.device,
    batch_indices: List[int],
    clips: List[dict],
    v_patches_list: List[Optional[torch.Tensor]],
    a_feats: torch.Tensor,
    drop_v: List[bool],
    drop_a: List[bool],
    eot_id: int,
    max_seq_len: int = 768,
    v_cut_cos_thresh: float = 0.50,
    v_flow_huber_beta: float = 1.0,
    x0_v_grid: Optional[torch.Tensor] = None,
    t_v_grid: Optional[torch.Tensor] = None,
    x0_a_grid: Optional[torch.Tensor] = None,
    t_a_grid: Optional[torch.Tensor] = None,
    capture_attn_accum: Optional[Dict[str, AttnStatsAccumulator]] = None,
    capture_hidden_layers: Optional[List[int]] = None,
) -> dict:
    """Replica of MimirV12Live.forward_batch with diagnostics hooks."""
    B = len(batch_indices)
    D = model.d_model
    ticks_per_clip = [int(clips[i]["num_ticks"]) for i in batch_indices]
    tick_text_ids = [clips[i]["tick_text"] for i in batch_indices]
    T_max = max(ticks_per_clip)

    # Audio frontend (24 Hz WavLM L12 -> Conv1D stride 2 -> 12 tokens/tick).
    h48 = a_feats.to(device, non_blocking=True).float()  # [B,T_max*24,768]
    a_conv = model.audio_conv(h48.transpose(1, 2)).transpose(1, 2)
    a_in_all = model.audio_proj(a_conv).view(B, T_max, model.N_A, D)
    a_tgt = F.avg_pool1d(h48.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
    a_tgt_all = F.layer_norm(a_tgt, (768,)).view(B, T_max, model.N_A, 768)

    # Vision frontend (256 DINOv2 patches -> 16-query foveal resampler).
    flat_patches = []
    v_slices: List[Optional[Tuple[int, int]]] = []
    offset = 0
    for bi in range(B):
        vp = v_patches_list[bi]
        if vp is not None and vp.shape[0] > 0:
            n_f = min(vp.shape[0], ticks_per_clip[bi])
            flat_patches.append(vp[:n_f].to(device, non_blocking=True))
            v_slices.append((offset, offset + n_f))
            offset += n_f
        else:
            v_slices.append(None)
    if flat_patches:
        all_p = torch.cat(flat_patches, dim=0).float()  # [Ntot,256,768]
        v_tgt_flat = model.patches_to_flow_target(all_p)
        if capture_attn_accum is not None:
            v_in_flat, w1, w2 = resampler_forward_with_attn(model.vision_resampler, all_p)
            capture_attn_accum["xattn1"].update(w1)
            capture_attn_accum["xattn2"].update(w2)
        else:
            v_in_flat = model.vision_resampler(all_p)
    else:
        v_in_flat = a_in_all.new_zeros((0, model.N_V, D))
        v_tgt_flat = a_tgt_all.new_zeros((0, model.N_V, 768))

    emb_layer = model.llm.get_input_embeddings()
    out_dtype = emb_layer.weight.dtype
    v_in_flat = v_in_flat.to(out_dtype)
    a_in_all = a_in_all.to(out_dtype)

    seq_lens, used_ticks_list = [], []
    for bi in range(B):
        T = ticks_per_clip[bi]
        s = 0
        uT = 0
        for t in range(T):
            w_t = tick_text_ids[bi][t][: model.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
            need = model.N_SENSORY + 1 + len(w_t)
            if s + need > max_seq_len and uT > 0:
                break
            s += need
            uT += 1
        seq_lens.append(max(1, s))
        used_ticks_list.append(uT)
    S = max(seq_lens)

    x = torch.zeros(B, S, D, device=device, dtype=out_dtype)
    mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
    slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    valid_tok = torch.zeros(B, S, device=device, dtype=torch.bool)
    tgt_w_ids = torch.full((B, S), -100, device=device, dtype=torch.long)
    target_tick = torch.full((B, S), -1, device=device, dtype=torch.long)
    target_j = torch.full((B, S), -1, device=device, dtype=torch.long)
    tgt_v = torch.zeros(B, S, 768, device=device, dtype=torch.float32)
    tgt_a = torch.zeros(B, S, 768, device=device, dtype=torch.float32)
    has_tgt_v = torch.zeros(B, S, device=device, dtype=torch.bool)
    has_tgt_a = torch.zeros(B, S, device=device, dtype=torch.bool)

    m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
    m_aud = model.mask_tokens[CH_AUDIO].to(out_dtype)
    bot_e = model.bot_token[0].to(out_dtype)
    tick_info: List[List[Tuple[int, int]]] = [[] for _ in range(B)]

    for bi in range(B):
        uT = used_ticks_list[bi]
        v_sl = v_slices[bi]
        has_v = (v_sl is not None) and (not drop_v[bi])
        has_a = not drop_a[bi]
        v_cut_flags = None
        if v_sl is not None:
            v_clip_in = v_in_flat[v_sl[0] : v_sl[1]]
            v_clip_tgt = v_tgt_flat[v_sl[0] : v_sl[1]]
            if has_v and v_cut_cos_thresh >= 0.0 and v_clip_tgt.shape[0] >= 2:
                v_frames = v_clip_tgt.float().mean(dim=1)
                v_cos = F.cosine_similarity(v_frames[1:], v_frames[:-1], dim=-1)
                v_cut_flags = v_cos < float(v_cut_cos_thresh)

        pos = 0
        for t in range(uT):
            tick_start = pos
            if has_v and t < v_clip_in.shape[0]:
                x[bi, pos : pos + model.N_V] = v_clip_in[t]
                if t + 1 < uT and t + 1 < v_clip_tgt.shape[0]:
                    is_cut = bool(
                        v_cut_flags is not None
                        and t < v_cut_flags.shape[0]
                        and bool(v_cut_flags[t].item())
                    )
                    if not is_cut:
                        dv = v_clip_tgt[t + 1] - v_clip_tgt[t]
                        tgt_v[bi, pos : pos + model.N_V] = dv / 0.45
                        has_tgt_v[bi, pos : pos + model.N_V] = True
            else:
                x[bi, pos : pos + model.N_V] = m_vis
            mod_type[bi, pos : pos + model.N_V] = CH_VISION
            slot_ids[bi, pos : pos + model.N_V] = torch.arange(
                0, model.N_V, device=device, dtype=torch.long
            )
            tick_ids[bi, pos : pos + model.N_V] = t
            valid_tok[bi, pos : pos + model.N_V] = True
            pos += model.N_V

            if has_a:
                x[bi, pos : pos + model.N_A] = a_in_all[bi, t]
                if t + 1 < uT:
                    tgt_a[bi, pos : pos + model.N_A] = a_tgt_all[bi, t + 1]
                    has_tgt_a[bi, pos : pos + model.N_A] = True
            else:
                x[bi, pos : pos + model.N_A] = m_aud
            mod_type[bi, pos : pos + model.N_A] = CH_AUDIO
            slot_ids[bi, pos : pos + model.N_A] = torch.arange(
                model.N_V, model.N_SENSORY, device=device, dtype=torch.long
            )
            tick_ids[bi, pos : pos + model.N_A] = t
            valid_tok[bi, pos : pos + model.N_A] = True
            pos += model.N_A

            w_t = tick_text_ids[bi][t][: model.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
            n_w = 1 + len(w_t)
            x[bi, pos] = bot_e
            if w_t:
                w_ten = torch.tensor(w_t, device=device, dtype=torch.long).clamp(0, model.vocab_size - 1)
                x[bi, pos + 1 : pos + n_w] = emb_layer(w_ten)
            mod_type[bi, pos : pos + n_w] = CH_TEXT
            slot_ids[bi, pos : pos + n_w] = torch.arange(n_w, device=device, dtype=torch.long)
            tick_ids[bi, pos : pos + n_w] = t
            valid_tok[bi, pos : pos + n_w] = True
            tgt_w_ids[bi, pos : pos + n_w] = torch.tensor(
                w_t + [eot_id], device=device, dtype=torch.long
            )
            target_tick[bi, pos : pos + n_w] = t
            target_j[bi, pos : pos + n_w] = torch.arange(n_w, device=device, dtype=torch.long)
            pos += n_w
            tick_info[bi].append((tick_start, n_w))

    is_w = mod_type == CH_TEXT
    sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, model.N_SENSORY - 1)].to(out_dtype)
    w_emb = model.w_subpos_emb[slot_ids.clamp(0, model.max_w_per_tick + 1)].to(out_dtype)
    x = model.in_drop(x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb))

    allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
    neg_inf = torch.finfo(out_dtype).min
    attn_mask_4d = torch.where(
        allowed,
        torch.zeros(1, device=device, dtype=out_dtype),
        torch.tensor(neg_inf, device=device, dtype=out_dtype),
    )
    pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
    capture_hidden = bool(capture_hidden_layers)
    llm_out = model.llm.model(
        inputs_embeds=x,
        attention_mask=attn_mask_4d,
        position_ids=pos_ids,
        use_cache=False,
        return_dict=True,
        output_hidden_states=capture_hidden,
    )
    h = llm_out.last_hidden_state

    # LM logprobs / NLL (exact same target positions as training/eval).
    m_w = tgt_w_ids != -100
    w_rows = m_w.nonzero(as_tuple=False)
    targets = tgt_w_ids[m_w]
    if targets.numel() > 0:
        logits = model.decode_lm_logits(h[m_w]).float()
        logprobs = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        nll = -logprobs
    else:
        logprobs = h.new_zeros((0,))
        nll = h.new_zeros((0,))

    # Deterministic paired flow losses (Huber V / MSE A, same as training).
    flow_v_rows = has_tgt_v.nonzero(as_tuple=False)
    flow_v_row_loss = None
    if flow_v_rows.numel() > 0 and x0_v_grid is not None:
        v_bidx = flow_v_rows[:, 0]
        v_tick = tick_ids[flow_v_rows[:, 0], flow_v_rows[:, 1]]
        v_slot = slot_ids[flow_v_rows[:, 0], flow_v_rows[:, 1]]
        flow_v_row_loss = flow_loss_rows_with_grid(
            model.vision_flow_head,
            h[has_tgt_v],
            tgt_v[has_tgt_v],
            x0_v_grid,
            t_v_grid,
            v_bidx,
            v_tick,
            v_slot,
            v_flow_huber_beta,
        )
    flow_a_rows = has_tgt_a.nonzero(as_tuple=False)
    flow_a_row_loss = None
    if flow_a_rows.numel() > 0 and x0_a_grid is not None:
        a_bidx = flow_a_rows[:, 0]
        a_tick = tick_ids[flow_a_rows[:, 0], flow_a_rows[:, 1]]
        a_slot = slot_ids[flow_a_rows[:, 0], flow_a_rows[:, 1]] - model.N_V
        flow_a_row_loss = flow_loss_rows_with_grid(
            model.audio_flow_head,
            h[has_tgt_a],
            tgt_a[has_tgt_a],
            x0_a_grid,
            t_a_grid,
            a_bidx,
            a_tick,
            a_slot,
            0.0,
        )

    # Hidden-state cross-modal cosine per tick (Probe 4).
    hidden_va = hidden_vw = None
    if capture_hidden:
        hidden_states = llm_out.hidden_states
        n_layers = len(capture_hidden_layers)
        hidden_va = torch.zeros(n_layers, B, device=device, dtype=torch.float32)
        hidden_vw = torch.zeros(n_layers, B, device=device, dtype=torch.float32)
        for li, layer in enumerate(capture_hidden_layers):
            hl = hidden_states[layer + 1].float()  # output of transformer layer layer
            for bi in range(B):
                uT = used_ticks_list[bi]
                va_sum = 0.0
                vw_sum = 0.0
                for (tick_start, n_w) in tick_info[bi][:uT]:
                    v_mean = hl[bi, tick_start : tick_start + model.N_V].mean(dim=0)
                    a_mean = hl[bi, tick_start + model.N_V : tick_start + model.N_SENSORY].mean(dim=0)
                    w_start = tick_start + model.N_SENSORY
                    w_mean = hl[bi, w_start : w_start + 1 + n_w].mean(dim=0)
                    va_sum = va_sum + F.cosine_similarity(v_mean.unsqueeze(0), a_mean.unsqueeze(0), dim=-1)
                    vw_sum = vw_sum + F.cosine_similarity(v_mean.unsqueeze(0), w_mean.unsqueeze(0), dim=-1)
                hidden_va[li, bi] = va_sum / max(1, uT)
                hidden_vw[li, bi] = vw_sum / max(1, uT)

    return {
        "n_tokens": int(targets.numel()),
        "nll_sum": float(nll.sum().item()),
        "token_clip_local": w_rows[:, 0].detach().cpu().numpy(),
        "token_tick": target_tick[m_w].detach().cpu().numpy(),
        "token_j": target_j[m_w].detach().cpu().numpy(),
        "token_id": targets.detach().cpu().numpy(),
        "token_logprob": logprobs.detach().cpu().numpy(),
        "flow_v_rows": flow_v_row_loss.cpu().numpy() if flow_v_row_loss is not None else None,
        "flow_v_bidx": flow_v_rows[:, 0].detach().cpu().numpy() if flow_v_row_loss is not None else None,
        "flow_a_rows": flow_a_row_loss.cpu().numpy() if flow_a_row_loss is not None else None,
        "flow_a_bidx": flow_a_rows[:, 0].detach().cpu().numpy() if flow_a_row_loss is not None else None,
        "hidden_va": hidden_va.detach().cpu().numpy() if hidden_va is not None else None,
        "hidden_vw": hidden_vw.detach().cpu().numpy() if hidden_vw is not None else None,
    }


def build_swap_index(clips: List[dict]) -> List[int]:
    """Deterministic different-video swap partner for every clip."""
    by_vid: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(clips):
        by_vid[str(c.get("video_id", "unknown"))].append(i)
    vids = sorted(by_vid.keys())
    swap = [-1] * len(clips)
    if len(vids) >= 2:
        for vi, vid in enumerate(vids):
            nxt = vids[(vi + 1) % len(vids)]
            cur_idx = by_vid[vid]
            nxt_idx = by_vid[nxt]
            for k, i in enumerate(cur_idx):
                j = nxt_idx[k % len(nxt_idx)]
                if clips[j].get("video_id") == clips[i].get("video_id"):
                    j = next(x for x in range(len(clips)) if clips[x].get("video_id") != clips[i].get("video_id"))
                swap[i] = j
    else:
        for i in range(len(clips)):
            swap[i] = (i + 1) % len(clips)
    return swap


def build_condition_batch(
    clips: List[dict],
    eval_indices: List[int],
    swap_idx: List[int],
    condition: str,
):
    """Prepare v_patches_list, a_feats tensor, and drop masks for one batch."""
    B = len(eval_indices)
    T_max = max(int(clips[i]["num_ticks"]) for i in eval_indices)
    a_feats = torch.zeros(B, T_max * 24, 768, dtype=torch.float32)
    v_patches_list: List[Optional[torch.Tensor]] = []
    drop_v, drop_a = [], []
    for bi, idx in enumerate(eval_indices):
        c = clips[idx]
        if condition == "matched_AV":
            vp = c["v_patches"]
            af = c["a_feats"]
            dv = da = False
        elif condition == "time_shifted_vision_plus4ticks":
            vp = torch.roll(c["v_patches"], shifts=4, dims=0)
            af = c["a_feats"]
            dv = da = False
        elif condition == "swapped_vision":
            vp = clips[swap_idx[idx]]["v_patches"]
            af = c["a_feats"]
            dv = da = False
        elif condition == "swapped_audio":
            vp = c["v_patches"]
            af = clips[swap_idx[idx]]["a_feats"]
            dv = da = False
        elif condition == "blind_A_only":
            vp = None
            af = c["a_feats"]
            dv = True
            da = False
        elif condition == "deaf_V_only":
            vp = c["v_patches"]
            af = c["a_feats"]
            dv = False
            da = True
        else:
            raise ValueError(condition)
        if vp is not None and vp.numel() > 0:
            v_patches_list.append(vp.to(torch.float16))
        else:
            v_patches_list.append(None)
        if af is not None and af.numel() > 0:
            n = min(int(af.shape[0]), T_max * 24)
            a_feats[bi, :n] = af[:n].float()
        drop_v.append(dv)
        drop_a.append(da)
    return v_patches_list, a_feats, drop_v, drop_a


def group_tick_tokens(w_t: List[int], tok) -> List[Tuple[str, List[int]]]:
    """Group wordpiece token indices in one tick into word units using leading-space markers."""
    groups: List[List[int]] = []
    for j, tid in enumerate(w_t):
        tstr = tok.convert_ids_to_tokens(int(tid))
        is_new = (j == 0) or (isinstance(tstr, str) and tstr.startswith("Ġ"))
        if is_new or not groups:
            groups.append([j])
        else:
            groups[-1].append(j)
    out = []
    for g in groups:
        ids = [int(w_t[j]) for j in g]
        word_text = tok.decode(ids, skip_special_tokens=False).strip()
        out.append((word_text, g))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v12_smollm2_360m_wave2_real_cache/step_06500_best.pt")
    ap.add_argument("--shard", default="data/v12_val_probe/realtalk_val_shard_0000.pt")
    ap.add_argument("--out-json", default="docs/results/v12_wave2_step6500_emergent_probe.json")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-clips", type=int, default=0, help="0 = all clips in shard")
    ap.add_argument("--layers", default="0,8,16,24,31")
    ap.add_argument("--flow-samples", type=int, default=8)
    ap.add_argument("--flow-seed", type=int, default=12345)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--v-cut-cos-thresh", type=float, default=0.50)
    ap.add_argument("--v-flow-huber-beta", type=float, default=1.0)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)
    layers = [int(x) for x in args.layers.split(",")]

    print(f"[probe] device={device} ckpt={args.ckpt} shard={args.shard}", flush=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    llm_name = ck.get("args", {}).get("llm", "HuggingFaceTB/SmolLM2-360M")
    resampler_version = resolve_resampler_version(ck)
    if resampler_version != "v1":
        raise RuntimeError(
            f"probe_v12_emergent attention-capture math currently supports resampler v1 only (ckpt has {resampler_version})"
        )
    model = MimirV12Live(
        hf_model_name=llm_name,
        grad_checkpoint=False,
        load_frozen_encoders=False,
        vision_resampler=resampler_version,
    ).to(device)
    load_info = load_checkpoint_state_safe(model, ck.get("state", ck), ckpt_resampler_version=resampler_version)
    missing_count = load_info["missing_count"]
    unexpected_count = load_info["skipped_unexpected_count"]
    model.float()
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model.eval()
    tok = AutoTokenizer.from_pretrained(llm_name, local_files_only=True)
    eot_id = int(tok.eos_token_id)
    print(
        f"[probe] ckpt step={ck.get('step')} llm={llm_name} eot_id={eot_id} "
        f"missing={missing_count} unexpected={unexpected_count}",
        flush=True,
    )

    shard = torch.load(args.shard, map_location="cpu", weights_only=False, mmap=True)
    clips = shard.get("clips") or []
    if not clips:
        raise RuntimeError(f"No clips in {args.shard}")
    n_all = len(clips)
    eval_indices = list(range(n_all if args.max_clips <= 0 else min(args.max_clips, n_all)))
    swap_idx = build_swap_index(clips)
    print(
        f"[probe] shard clips={n_all} evaluating={len(eval_indices)} "
        f"videos={len(set(c.get('video_id') for c in clips))} "
        f"batch_size={args.batch_size} layers={layers}",
        flush=True,
    )

    # Optional parity check against model.forward_batch on one clip.
    parity = {}
    if not args.skip_parity:
        idx0 = eval_indices[0]
        vp = [clips[idx0]["v_patches"].to(torch.float16)]
        af = clips[idx0]["a_feats"].float().unsqueeze(0)
        tlist = [clips[idx0]["tick_text"]]
        ticks = [int(clips[idx0]["num_ticks"])]
        p0 = clips[idx0]["v_patches"].to(device).float()
        with torch.inference_mode():
            r_ref = model.vision_resampler(p0)
            r_cap, _, _ = resampler_forward_with_attn(model.vision_resampler, p0)
            res_diff = float((r_ref - r_cap).abs().max().item())
        Tm1 = max(1, ticks[0] - 1)
        g = torch.Generator(device=device)
        g.manual_seed(7)
        x0v = torch.randn(args.flow_samples, 1, Tm1, model.N_V, 768, device=device, generator=g)
        tv = torch.rand(args.flow_samples, 1, Tm1, model.N_V, device=device, generator=g)
        x0a = torch.randn(args.flow_samples, 1, Tm1, model.N_A, 768, device=device, generator=g)
        ta = torch.rand(args.flow_samples, 1, Tm1, model.N_A, device=device, generator=g)
        with torch.inference_mode():
            ours = pack_and_forward(
                model, device, [idx0], clips, vp, af, [False], [False], eot_id,
                max_seq_len=args.max_seq_len,
                v_cut_cos_thresh=args.v_cut_cos_thresh,
                v_flow_huber_beta=args.v_flow_huber_beta,
                x0_v_grid=x0v, t_v_grid=tv, x0_a_grid=x0a, t_a_grid=ta,
            )
            ref = model.forward_batch(
                None, None, ticks, tlist, eot_id,
                drop_v_mask=torch.zeros(1, dtype=torch.bool, device=device),
                drop_a_mask=torch.zeros(1, dtype=torch.bool, device=device),
                max_seq_len=args.max_seq_len,
                v_patches_list=vp,
                a_feats=af.to(device),
                v_cut_cos_thresh=args.v_cut_cos_thresh,
                v_flow_huber_beta=args.v_flow_huber_beta,
            )
        our_lm = float(ours["nll_sum"] / max(1, ours["n_tokens"]))
        ref_lm = float(ref["l_lm"].item())
        parity = {
            "resampler_max_abs_diff": res_diff,
            "our_lm_loss": our_lm,
            "reference_model_forward_batch_lm_loss": ref_lm,
            "lm_abs_diff": abs(our_lm - ref_lm),
            "reference_l_v": float(ref["l_v"].item()),
            "reference_l_a": float(ref["l_a"].item()),
        }
        print(f"[probe] parity check: {parity}", flush=True)
        if res_diff > 1e-4 or abs(our_lm - ref_lm) > 1e-3:
            raise RuntimeError(f"Parity check failed: {parity}")

    # Accumulators.
    lm_nll_sum = {c: np.zeros(n_all, dtype=np.float64) for c in COND_KEYS}
    lm_tok_count = {c: np.zeros(n_all, dtype=np.float64) for c in COND_KEYS}
    flow_v_sum = {c: np.zeros(n_all, dtype=np.float64) for c in COND_KEYS}
    flow_v_cnt = {c: np.zeros(n_all, dtype=np.float64) for c in COND_KEYS}
    flow_a_sum = {c: np.zeros(n_all, dtype=np.float64) for c in COND_KEYS}
    flow_a_cnt = {c: np.zeros(n_all, dtype=np.float64) for c in COND_KEYS}
    hidden_va = {
        c: np.full((len(layers), n_all), np.nan, dtype=np.float64)
        for c in ("matched_AV", "swapped_vision")
    }
    hidden_vw = {
        c: np.full((len(layers), n_all), np.nan, dtype=np.float64)
        for c in ("matched_AV", "swapped_vision")
    }
    token_records: Dict[str, List[dict]] = {"matched_AV": [], "blind_A_only": []}
    attn_accum = {
        "xattn1": AttnStatsAccumulator("xattn1"),
        "xattn2": AttnStatsAccumulator("xattn2"),
    }

    batches = [eval_indices[i : i + args.batch_size] for i in range(0, len(eval_indices), args.batch_size)]
    for bi_batch, batch_idx in enumerate(batches):
        B = len(batch_idx)
        T_max = max(int(clips[i]["num_ticks"]) for i in batch_idx)
        Tm1 = max(1, T_max - 1)
        gem = torch.Generator(device=device)
        gem.manual_seed(args.flow_seed + bi_batch * 1009)
        x0_v_grid = torch.randn(args.flow_samples, B, Tm1, model.N_V, 768, device=device, generator=gem)
        t_v_grid = torch.rand(args.flow_samples, B, Tm1, model.N_V, device=device, generator=gem)
        x0_a_grid = torch.randn(args.flow_samples, B, Tm1, model.N_A, 768, device=device, generator=gem)
        t_a_grid = torch.rand(args.flow_samples, B, Tm1, model.N_A, device=device, generator=gem)

        for cond_name, _, _ in CONDITIONS:
            vp_list, af_t, drop_v, drop_a = build_condition_batch(
                clips, batch_idx, swap_idx, cond_name
            )
            capture_attn = attn_accum if cond_name == "matched_AV" else None
            capture_hidden = layers if cond_name in ("matched_AV", "swapped_vision") else None
            out = pack_and_forward(
                model,
                device,
                batch_idx,
                clips,
                vp_list,
                af_t,
                drop_v,
                drop_a,
                eot_id,
                max_seq_len=args.max_seq_len,
                v_cut_cos_thresh=args.v_cut_cos_thresh,
                v_flow_huber_beta=args.v_flow_huber_beta,
                x0_v_grid=x0_v_grid,
                t_v_grid=t_v_grid,
                x0_a_grid=x0_a_grid,
                t_a_grid=t_a_grid,
                capture_attn_accum=capture_attn,
                capture_hidden_layers=capture_hidden,
            )
            tok_clip_global = np.asarray(batch_idx, dtype=np.int64)[out["token_clip_local"]]
            tok_nll = -out["token_logprob"].astype(np.float64)
            np.add.at(lm_nll_sum[cond_name], tok_clip_global, tok_nll)
            np.add.at(lm_tok_count[cond_name], tok_clip_global, 1.0)
            if cond_name in token_records:
                token_records[cond_name].append(
                    {
                        "clip": tok_clip_global,
                        "tick": out["token_tick"],
                        "j": out["token_j"],
                        "token_id": out["token_id"],
                        "logprob": out["token_logprob"].astype(np.float64),
                    }
                )
            if out["flow_v_rows"] is not None:
                clip_g = np.asarray(batch_idx, dtype=np.int64)[out["flow_v_bidx"]]
                np.add.at(flow_v_sum[cond_name], clip_g, out["flow_v_rows"].astype(np.float64))
                np.add.at(flow_v_cnt[cond_name], clip_g, 1.0)
            if out["flow_a_rows"] is not None:
                clip_g = np.asarray(batch_idx, dtype=np.int64)[out["flow_a_bidx"]]
                np.add.at(flow_a_sum[cond_name], clip_g, out["flow_a_rows"].astype(np.float64))
                np.add.at(flow_a_cnt[cond_name], clip_g, 1.0)
            if out["hidden_va"] is not None:
                for g_slot, gidx in enumerate(batch_idx):
                    hidden_va[cond_name][:, gidx] = out["hidden_va"][:, g_slot]
                    hidden_vw[cond_name][:, gidx] = out["hidden_vw"][:, g_slot]

        if (bi_batch + 1) % max(1, len(batches) // 4) == 0 or bi_batch == len(batches) - 1:
            print(
                f"[probe] batch {bi_batch+1}/{len(batches)} ({len(eval_indices)} clips total) "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    # ---------------- PROBE 1 ----------------
    probe1 = {
        "n_clips": len(eval_indices),
        "n_videos": len(set(clips[i].get("video_id") for i in eval_indices)),
        "conditions": {},
    }
    for cname in COND_KEYS:
        idxs = np.asarray(eval_indices, dtype=np.int64)
        nll = lm_nll_sum[cname][idxs].sum()
        ntok = lm_tok_count[cname][idxs].sum()
        lm_loss = float(nll / max(1.0, ntok))
        ppl = float(math.exp(min(50.0, lm_loss)))
        per_clip_nll = np.divide(
            lm_nll_sum[cname][idxs],
            np.maximum(lm_tok_count[cname][idxs], 1.0),
        )
        vsum = flow_v_sum[cname][idxs].sum()
        vcnt = flow_v_cnt[cname][idxs].sum()
        asum = flow_a_sum[cname][idxs].sum()
        acnt = flow_a_cnt[cname][idxs].sum()
        probe1["conditions"][cname] = {
            "ppl": round(ppl, 4),
            "lm_loss": round(lm_loss, 5),
            "total_tokens": int(ntok),
            "mean_per_clip_nll": round(float(per_clip_nll.mean()), 5),
            "a_flow": round(float(asum / acnt), 5) if acnt > 0 else None,
            "a_flow_valid_slots": int(acnt),
            "v_flow": round(float(vsum / vcnt), 5) if vcnt > 0 else None,
            "v_flow_valid_slots": int(vcnt),
        }
    print("\n=== PROBE 1: CAUSAL JOINT A+V SYNC KILL-TEST (unseen RealTalk clips) ===", flush=True)
    print(f"{'condition':34s} {'PPL':>8s} {'lm_loss':>9s} {'a_flow':>9s} {'v_flow':>9s}", flush=True)
    for cname in COND_KEYS:
        d = probe1["conditions"][cname]
        af = f"{d['a_flow']:.4f}" if d["a_flow"] is not None else "n/a"
        vf = f"{d['v_flow']:.4f}" if d["v_flow"] is not None else "n/a"
        print(f"{cname:34s} {d['ppl']:8.3f} {d['lm_loss']:9.4f} {af:>9s} {vf:>9s}", flush=True)

    # ---------------- PROBE 2 ----------------
    idxs = np.asarray(eval_indices, dtype=np.int64)

    def clip_flow_means(metric: str, cname: str) -> Optional[np.ndarray]:
        if metric == "a":
            sum_a, cnt_a = flow_a_sum[cname], flow_a_cnt[cname]
        else:
            sum_a, cnt_a = flow_v_sum[cname], flow_v_cnt[cname]
        if cnt_a[idxs].sum() <= 0:
            return None
        return np.divide(sum_a[idxs], np.maximum(cnt_a[idxs], 1.0))

    def pair_stats(full: np.ndarray, other: Optional[np.ndarray]) -> Optional[dict]:
        if other is None:
            return None
        diff = full - other
        se = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
        return {
            "mean_diff_full_minus_comparator": round(float(diff.mean()), 6),
            "paired_se": round(se, 6),
            "n_clips_full_lower": int((diff < 0).sum()),
            "n_clips_full_higher": int((diff > 0).sum()),
            "n_clips_tied": int((diff == 0).sum()),
        }

    a_full = clip_flow_means("a", "matched_AV")
    a_blind = clip_flow_means("a", "blind_A_only")
    a_swapv = clip_flow_means("a", "swapped_vision")
    v_full = clip_flow_means("v", "matched_AV")
    v_deaf = clip_flow_means("v", "deaf_V_only")
    v_swapa = clip_flow_means("v", "swapped_audio")
    probe2 = {
        "a_flow_question_does_matched_vision_lower_a_flow": {
            "full_AV_a_flow": round(float(a_full.mean()), 6),
            "blind_A_only_a_flow": round(float(a_blind.mean()), 6),
            "swapped_vision_a_flow": round(float(a_swapv.mean()), 6),
            "full_vs_blind": pair_stats(a_full, a_blind),
            "full_vs_swapped_vision": pair_stats(a_full, a_swapv),
            "swapped_vision_vs_blind": pair_stats(a_swapv, a_blind),
            "matched_vision_lowers_a_flow_vs_blind": bool(a_full.mean() < a_blind.mean()),
            "matched_vision_lowers_a_flow_vs_swapped_vision": bool(a_full.mean() < a_swapv.mean()),
            "vision_synergy_on_audio_flow": bool(a_full.mean() < a_blind.mean() and a_full.mean() < a_swapv.mean()),
        },
        "v_flow_question_does_matched_audio_lower_v_flow": {
            "full_AV_v_flow": round(float(v_full.mean()), 6),
            "deaf_V_only_v_flow": round(float(v_deaf.mean()), 6),
            "swapped_audio_v_flow": round(float(v_swapa.mean()), 6),
            "full_vs_deaf": pair_stats(v_full, v_deaf),
            "full_vs_swapped_audio": pair_stats(v_full, v_swapa),
            "swapped_audio_vs_deaf": pair_stats(v_swapa, v_deaf),
            "matched_audio_lowers_v_flow_vs_deaf": bool(v_full.mean() < v_deaf.mean()),
            "matched_audio_lowers_v_flow_vs_swapped_audio": bool(v_full.mean() < v_swapa.mean()),
            "audio_synergy_on_vision_flow": bool(v_full.mean() < v_deaf.mean() and v_full.mean() < v_swapa.mean()),
        },
    }
    print("\n=== PROBE 2: CROSS-MODAL FLOW SYNERGY ===", flush=True)
    print(json.dumps(probe2, indent=2), flush=True)

    # ---------------- PROBE 3 ----------------
    probe3 = {
        "xattn1": attn_accum["xattn1"].finalize(),
        "xattn2": attn_accum["xattn2"].finalize(),
        "center_face_region_definition": "16x16 patch grid, rows 3..12 inclusive and cols 4..11 inclusive (80/256=31.25% of patches).",
    }
    print("\n=== PROBE 3: FOVEAL RESAMPLER SPECIALIZATION / COLLAPSE AUDIT ===", flush=True)
    for k in ("xattn1", "xattn2"):
        a = probe3[k]
        print(
            f"{k}: n_frames={a['n_frames']} | entropy mean={a['a_mean_normalized_entropy']['pooled_mean']:.4f} "
            f"(std={a['a_mean_normalized_entropy']['pooled_std']:.4f}) | "
            f"top10% mass={a['b_top10pct_mass']['pooled_mean']:.4f} | "
            f"pairwise_map_cos={a['c_query_diversity']['per_frame_pairwise_attn_map_cosine_mean']:.4f} | "
            f"centroid_std=({a['c_query_diversity']['centroid_std_across_queries_row']:.3f},"
            f"{a['c_query_diversity']['centroid_std_across_queries_col']:.3f}) | "
            f"center_mass={a['d_center_face_region']['pooled_mean_center_mass']:.4f} "
            f"(x{a['d_center_face_region']['enrichment_vs_uniform']:.3f} uniform)",
            flush=True,
        )

    # ---------------- PROBE 4 ----------------
    probe4 = {"layers": layers, "n_clips": len(eval_indices), "layer_cosines": {}}
    for li, layer in enumerate(layers):
        matched_va = hidden_va["matched_AV"][li, idxs]
        swapped_va = hidden_va["swapped_vision"][li, idxs]
        matched_vw = hidden_vw["matched_AV"][li, idxs]
        swapped_vw = hidden_vw["swapped_vision"][li, idxs]
        d_va = matched_va - swapped_va
        d_vw = matched_vw - swapped_vw
        probe4["layer_cosines"][str(layer)] = {
            "V_A": {
                "matched_AV_mean": round(float(matched_va.mean()), 6),
                "swapped_vision_mean": round(float(swapped_va.mean()), 6),
                "delta_matched_minus_swapped": round(float(d_va.mean()), 6),
                "paired_se": round(float(d_va.std(ddof=1) / math.sqrt(len(d_va))), 6),
                "n_clips_matched_more_entangled": int((d_va > 0).sum()),
            },
            "V_W": {
                "matched_AV_mean": round(float(matched_vw.mean()), 6),
                "swapped_vision_mean": round(float(swapped_vw.mean()), 6),
                "delta_matched_minus_swapped": round(float(d_vw.mean()), 6),
                "paired_se": round(float(d_vw.std(ddof=1) / math.sqrt(len(d_vw))), 6),
                "n_clips_matched_more_entangled": int((d_vw > 0).sum()),
            },
        }
    print("\n=== PROBE 4: LAYER-BY-LAYER A<->V<->W ENTANGLEMENT (matched vs swapped-V) ===", flush=True)
    for layer in layers:
        d = probe4["layer_cosines"][str(layer)]
        print(
            f"layer {layer:2d}: V-A matched={d['V_A']['matched_AV_mean']:.4f} "
            f"swapped={d['V_A']['swapped_vision_mean']:.4f} delta={d['V_A']['delta_matched_minus_swapped']:+.4f} | "
            f"V-W matched={d['V_W']['matched_AV_mean']:.4f} "
            f"swapped={d['V_W']['swapped_vision_mean']:.4f} delta={d['V_W']['delta_matched_minus_swapped']:+.4f}",
            flush=True,
        )

    # ---------------- PROBE 5 ----------------
    def merge_tokens(cond_name: str) -> Dict[Tuple[int, int, int], Tuple[int, float]]:
        d: Dict[Tuple[int, int, int], Tuple[int, float]] = {}
        for chunk in token_records[cond_name]:
            clips_arr = chunk["clip"]
            ticks_arr = chunk["tick"]
            js_arr = chunk["j"]
            ids_arr = chunk["token_id"]
            lps = chunk["logprob"]
            for cl, tk, jj, tid, lp in zip(clips_arr, ticks_arr, js_arr, ids_arr, lps):
                d[(int(cl), int(tk), int(jj))] = (int(tid), float(lp))
        return d

    matched_tok = merge_tokens("matched_AV")
    blind_tok = merge_tokens("blind_A_only")
    if set(matched_tok.keys()) != set(blind_tok.keys()):
        raise RuntimeError("Token key mismatch between matched and blind conditions")
    word_records = []
    eot_deltas = []
    for idx in eval_indices:
        c = clips[idx]
        for t, w_t in enumerate(c.get("tick_text") or []):
            w_t = list(w_t)
            groups = group_tick_tokens(w_t, tok)
            context = tok.decode(w_t, skip_special_tokens=False).strip()
            for word_text, j_indices in groups:
                full_lp = sum(matched_tok[(idx, t, j)][1] for j in j_indices)
                blind_lp = sum(blind_tok[(idx, t, j)][1] for j in j_indices)
                word_records.append(
                    {
                        "clip_idx": int(idx),
                        "clip_id": c.get("clip_id"),
                        "video_id": c.get("video_id"),
                        "tick": int(t),
                        "word": word_text,
                        "context_snippet": context,
                        "n_tokens": len(j_indices),
                        "matched_logprob": round(full_lp, 5),
                        "blind_logprob": round(blind_lp, 5),
                        "delta_full_minus_blind": round(full_lp - blind_lp, 5),
                    }
                )
            j_eot = len(w_t)
            if (idx, t, j_eot) in matched_tok and (idx, t, j_eot) in blind_tok:
                eot_deltas.append(
                    matched_tok[(idx, t, j_eot)][1] - blind_tok[(idx, t, j_eot)][1]
                )
    top15 = sorted(word_records, key=lambda r: r["delta_full_minus_blind"], reverse=True)[:15]
    bottom10 = sorted(word_records, key=lambda r: r["delta_full_minus_blind"])[:10]
    deltas = np.array([r["delta_full_minus_blind"] for r in word_records], dtype=np.float64)
    probe5 = {
        "n_words": len(word_records),
        "n_words_full_better": int((deltas > 0).sum()),
        "n_words_full_worse": int((deltas < 0).sum()),
        "mean_word_delta_full_minus_blind": round(float(deltas.mean()), 5),
        "sum_word_delta_full_minus_blind": round(float(deltas.sum()), 5),
        "eot": {
            "n": len(eot_deltas),
            "mean_delta_full_minus_blind": round(float(np.mean(eot_deltas)), 5) if eot_deltas else None,
            "sum_delta_full_minus_blind": round(float(np.sum(eot_deltas)), 5) if eot_deltas else None,
        },
        "top15_full_beats_blind": top15,
        "top10_full_hurts_blind": bottom10,
    }
    print("\n=== PROBE 5: WORD-LEVEL EMERGENT WINS (Matched Full vs Blind) ===", flush=True)
    print(
        f"words={len(word_records)} full_better={probe5['n_words_full_better']} "
        f"full_worse={probe5['n_words_full_worse']} mean_delta={probe5['mean_word_delta_full_minus_blind']:+.5f}",
        flush=True,
    )
    print("-- Top 15 words where Full beats Blind in log-prob --", flush=True)
    for r in top15:
        print(
            f"  {r['delta_full_minus_blind']:+.4f} | word={r['word']!r} | ctx={r['context_snippet']!r} "
            f"| clip={r['clip_id']} tick={r['tick']}",
            flush=True,
        )
    print("-- Top 10 words where Full hurts Blind most in log-prob --", flush=True)
    for r in bottom10:
        print(
            f"  {r['delta_full_minus_blind']:+.4f} | word={r['word']!r} | ctx={r['context_snippet']!r} "
            f"| clip={r['clip_id']} tick={r['tick']}",
            flush=True,
        )

    result = {
        "meta": {
            "ckpt": args.ckpt,
            "ckpt_step": int(ck.get("step", -1)),
            "shard": args.shard,
            "n_shard_clips": n_all,
            "n_eval_clips": len(eval_indices),
            "n_videos": len(set(clips[i].get("video_id") for i in eval_indices)),
            "batch_size": args.batch_size,
            "precision": "fp32",
            "max_seq_len": args.max_seq_len,
            "v_cut_cos_thresh": args.v_cut_cos_thresh,
            "v_flow_huber_beta": args.v_flow_huber_beta,
            "flow_samples": args.flow_samples,
            "flow_seed": args.flow_seed,
            "eot_id": eot_id,
            "layers": layers,
        },
        "parity_check": parity,
        "probe1_causal_joint_AV_killtest": probe1,
        "probe2_cross_modal_flow_synergy": probe2,
        "probe3_foveal_resampler_audit": probe3,
        "probe4_layer_entanglement": probe4,
        "probe5_word_level_wins": probe5,
        "elapsed_s": round(time.time() - t0, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2) if device.type == "cuda" else None,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\n[probe] SAVED {out_path} | elapsed={result['elapsed_s']}s | peak_vram={result['peak_vram_gib']} GiB", flush=True)


if __name__ == "__main__":
    main()