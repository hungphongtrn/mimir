#!/usr/bin/env python3
"""Mimir v12 Controlled Small-Pilot A/B Test:
  Arm A (`--mode 2x2_L12`):   Pretrained 360M baseline with 2x2 Vision (4 tok) + L12-only Audio
  Arm B (`--mode 4x4_L6L12`): Pretrained 360M upgraded with:
                              - 4x4 Vision (16 tok, zero-disruption quadrant slot upsampling from 2x2)
                              - Zero-init gated [L6, L12] adapters for BOTH Vision & Audio (NO L3!)
                              - Pure speaker-invariant L6(t+1) Prosodic Flow head alongside L12(t+1)

Both arms train on the EXACT same pilot clips (RealTalk videos_00+01 + chunked Stress-17K)
and automatically evaluate on:
  1. Strictly disjoint held-out RealTalk (8 videos, 0 overlap): Full(V+A), Blind(A), Deaf(V), TextOnly
  2. Strict LOSO IEMOCAP (5 sessions, zero speaker overlap)
  3. Strict Unseen-Speaker ESD (10 speakers, zero speaker overlap)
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

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION, FlowMatchingHead
from mimir.model_v9 import build_overclock_attn_mask
from mimir.model_v10_duplex import MimirV10Duplex, NUM_TURN_CLASSES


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


class DualLayerGatedAdapter(nn.Module):
    """Zero-init gated [L6, L12] residual adapter (pure speaker-invariant prosody / fine vision)."""

    def __init__(self, in_dim: int = 768, out_dim: int = 960):
        super().__init__()
        self.proj_l6 = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim, bias=False))
        self.gate = nn.Sequential(nn.LayerNorm(in_dim * 2), nn.Linear(in_dim * 2, 128), nn.SiLU(), nn.Linear(128, 1))
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, base_l12: torch.Tensor, raw_l6: torch.Tensor, raw_l12: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([raw_l6, raw_l12], dim=-1))).to(base_l12.dtype)
        delta = self.proj_l6(raw_l6).to(base_l12.dtype)
        return base_l12 + torch.tanh(self.alpha).to(base_l12.dtype) * g * delta


class MimirV12PilotModel(nn.Module):
    """Wraps pretrained MimirV10Duplex with optional:
    - `2x2_L12`:          Baseline 2x2 Vision (4 tok) + L12 Audio (4 tok)
    - `4x4_L6L12`:        4x4 Vision (16 tok) + gated [L6, L12] residual adapters + L6 Flow
    - `2x2_L6_L12_sep`:   2x2 Vision (4 tok) + SEPARATE L12 Audio (4 tok) + SEPARATE L6 Audio (4 tok) + L6 Flow
    - `2x2_V6V12_A6A12`:  Symmetric 2x2 Vision [L12(4) + L6(4)] + Audio [L12(4) + L6(4)] + V_L6 & A_L6 Flow
    """

    def __init__(self, base_duplex: MimirV10Duplex, mode: str = "4x4_L6L12"):
        super().__init__()
        self.duplex = base_duplex
        self.mode = mode
        self.use_4x4 = mode == "4x4_L6L12"
        self.use_sep_l6 = mode == "2x2_L6_L12_sep"
        self.use_sym_l6 = mode == "2x2_V6V12_A6A12"
        self.n_v = 16 if self.use_4x4 else (8 if self.use_sym_l6 else 4)
        self.n_a = 8 if (self.use_sep_l6 or self.use_sym_l6) else 4
        self.n_sensory = self.n_v + self.n_a
        d_model = base_duplex.backbone.d_model

        self.vision_l6_in_proj = None
        self.vision_l6_flow_head = None

        if self.use_4x4:
            # Zero-disruption 2x2 -> 4x4 spatial quadrant slot upsampling!
            old_slot = base_duplex.backbone.sensory_slot_emb.detach().clone()  # [8, D]
            new_slot = torch.zeros(self.n_sensory, d_model, device=old_slot.device, dtype=old_slot.dtype)
            for r in range(4):
                for c in range(4):
                    q_idx = (r // 2) * 2 + (c // 2)  # maps 4x4 (r,c) -> 2x2 quadrant 0..3
                    new_slot[r * 4 + c] = old_slot[q_idx]
            new_slot[16:20] = old_slot[4:8]  # preserve Audio slot embeddings
            self.sensory_slot_emb_v12 = nn.Parameter(new_slot)
            self.vision_l6_adapter = DualLayerGatedAdapter(768, d_model)
            self.audio_l6_adapter = DualLayerGatedAdapter(768, d_model)
            self.audio_l6_in_proj = None
            self.audio_l6_flow_head = FlowMatchingHead(d_model, 768, 640, 3)
        elif self.use_sep_l6:
            # 2x2 Vision (0..3) + Audio L12 (4..7) + SEPARATE Audio L6 (8..11)
            old_slot = base_duplex.backbone.sensory_slot_emb.detach().clone()  # [8, D]
            new_slot = torch.zeros(12, d_model, device=old_slot.device, dtype=old_slot.dtype)
            new_slot[0:8] = old_slot  # exact pretrained Vision + Audio L12 slots
            new_slot[8:12] = old_slot[4:8] + 0.02 * torch.randn_like(old_slot[4:8])  # distinct L6 sub-tick slots
            self.sensory_slot_emb_v12 = nn.Parameter(new_slot)
            self.vision_l6_adapter = None
            self.audio_l6_adapter = None
            self.audio_l6_in_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_model))
            nn.init.normal_(self.audio_l6_in_proj[1].weight, std=0.02)
            nn.init.zeros_(self.audio_l6_in_proj[1].bias)
            self.audio_l6_flow_head = FlowMatchingHead(d_model, 768, 640, 3)
        elif self.use_sym_l6:
            # Symmetric 1:1 Vision [L12(0..3) + L6(4..7)] + Audio [L12(8..11) + L6(12..15)]
            old_slot = base_duplex.backbone.sensory_slot_emb.detach().clone()  # [8, D]
            new_slot = torch.zeros(16, d_model, device=old_slot.device, dtype=old_slot.dtype)
            new_slot[0:4] = old_slot[0:4]  # Vision L12
            new_slot[4:8] = old_slot[0:4] + 0.02 * torch.randn_like(old_slot[0:4])  # Vision L6
            new_slot[8:12] = old_slot[4:8]  # Audio L12
            new_slot[12:16] = old_slot[4:8] + 0.02 * torch.randn_like(old_slot[4:8])  # Audio L6
            self.sensory_slot_emb_v12 = nn.Parameter(new_slot)
            self.vision_l6_adapter = None
            self.audio_l6_adapter = None
            self.vision_l6_in_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_model))
            nn.init.normal_(self.vision_l6_in_proj[1].weight, std=0.02)
            nn.init.zeros_(self.vision_l6_in_proj[1].bias)
            self.audio_l6_in_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_model))
            nn.init.normal_(self.audio_l6_in_proj[1].weight, std=0.02)
            nn.init.zeros_(self.audio_l6_in_proj[1].bias)
            self.vision_l6_flow_head = FlowMatchingHead(d_model, 768, 640, 3)
            self.audio_l6_flow_head = FlowMatchingHead(d_model, 768, 640, 3)
        else:
            self.sensory_slot_emb_v12 = None
            self.vision_l6_adapter = None
            self.audio_l6_adapter = None
            self.audio_l6_in_proj = None
            self.audio_l6_flow_head = None

    def forward_packed(
        self,
        feat_vecs: torch.Tensor,
        mod_type: torch.Tensor,
        slot_ids: torch.Tensor,
        is_bot: torch.Tensor,
        is_masked: torch.Tensor,
        tick_ids: torch.Tensor,
        valid_tok: torch.Tensor,
        in_w_ids: torch.Tensor,
        l6_vecs: Optional[torch.Tensor] = None,
        has_l6: Optional[torch.Tensor] = None,
    ):
        bb = self.duplex.backbone
        B, S, _ = feat_vecs.shape
        D = bb.d_model
        is_v = mod_type == CH_VISION
        is_a = mod_type == CH_AUDIO
        is_w = mod_type == CH_TEXT

        w_embed = bb.llm.get_input_embeddings()(in_w_ids.clamp(0, bb.vocab_size - 1))
        out_dtype = w_embed.dtype

        v_proj = bb.in_projs[CH_VISION](feat_vecs).to(out_dtype)
        a_proj = bb.in_projs[CH_AUDIO](feat_vecs).to(out_dtype)

        if self.use_4x4 and l6_vecs is not None and has_l6 is not None:
            v_m = is_v & has_l6 & (~is_masked) & valid_tok
            if v_m.any():
                v_proj = v_proj.clone()
                v_proj[v_m] = self.vision_l6_adapter(v_proj[v_m], l6_vecs[v_m].to(feat_vecs.dtype), feat_vecs[v_m])
            a_m = is_a & has_l6 & (~is_masked) & valid_tok
            if a_m.any():
                a_proj = a_proj.clone()
                a_proj[a_m] = self.audio_l6_adapter(a_proj[a_m], l6_vecs[a_m].to(feat_vecs.dtype), feat_vecs[a_m])
        elif self.use_sep_l6:
            is_a_l6 = is_a & (slot_ids >= 8) & (~is_masked) & valid_tok
            if is_a_l6.any():
                a_proj = a_proj.clone()
                a_proj[is_a_l6] = self.audio_l6_in_proj(feat_vecs[is_a_l6]).to(out_dtype)
        elif self.use_sym_l6:
            is_v_l6 = is_v & (slot_ids >= 4) & (slot_ids < 8) & (~is_masked) & valid_tok
            if is_v_l6.any():
                v_proj = v_proj.clone()
                v_proj[is_v_l6] = self.vision_l6_in_proj(feat_vecs[is_v_l6]).to(out_dtype)
            is_a_l6 = is_a & (slot_ids >= 12) & (~is_masked) & valid_tok
            if is_a_l6.any():
                a_proj = a_proj.clone()
                a_proj[is_a_l6] = self.audio_l6_in_proj(feat_vecs[is_a_l6]).to(out_dtype)

        x = torch.where(is_w.unsqueeze(-1), w_embed, v_proj)
        x = torch.where(is_a.unsqueeze(-1), a_proj, x)
        x = torch.where(is_bot.unsqueeze(-1), bb.bot_token.view(1, 1, D).to(out_dtype), x)
        m_tok = bb.mask_tokens[mod_type.clamp(0, 2)].to(out_dtype)
        x = torch.where((is_masked & ~is_bot).unsqueeze(-1), m_tok, x)

        slot_table = self.sensory_slot_emb_v12 if (self.use_4x4 or self.use_sep_l6 or self.use_sym_l6) else bb.sensory_slot_emb
        sens_emb = slot_table[slot_ids.clamp(0, self.n_sensory - 1)].to(out_dtype)
        w_emb = bb.w_subpos_emb[slot_ids.clamp(0, bb.max_w_per_tick + 1)].to(out_dtype)
        x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
        x = bb.in_drop(x)

        allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        neg_inf = torch.finfo(out_dtype).min
        attn_mask_4d = torch.where(allowed, torch.zeros(1, device=x.device, dtype=out_dtype), torch.tensor(neg_inf, device=x.device, dtype=out_dtype))
        pos_ids = torch.arange(S, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, S)
        h = bb.llm.model(inputs_embeds=x, attention_mask=attn_mask_4d, position_ids=pos_ids, use_cache=False, return_dict=True).last_hidden_state
        bot_mask = is_bot & valid_tok
        turn_logits = self.duplex.turn_head(h[bot_mask]) if bot_mask.any() else h.new_zeros((0, NUM_TURN_CLASSES))
        return h, turn_logits


def collate_v12(
    recs: List[dict],
    stats: dict,
    mode: str,
    asst_delim_id: int,
    eot_id: int,
    max_ticks: int = 20,
    max_seq_len: int = 768,
) -> dict:
    vm, vs = stats["v_mean"].float(), stats["v_std"].float().clamp(min=1e-5)
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    use_4x4 = mode == "4x4_L6L12"
    use_sep_l6 = mode == "2x2_L6_L12_sep"
    use_sym_l6 = mode == "2x2_V6V12_A6A12"
    nv = 16 if use_4x4 else (8 if use_sym_l6 else 4)
    na = 8 if (use_sep_l6 or use_sym_l6) else 4

    clips = []
    max_s = 1
    for r in recs:
        T = min(int(r["num_ticks"]), max_ticks)
        v_raw = (r.get("v_4x4") if use_4x4 else r.get("v_2x2"))
        v_l6_raw = r.get("v_4x4_l6") if (use_4x4 or use_sym_l6) else None
        a_raw = r.get("a_sub4")
        a_l6_raw = r.get("a_l6") if r.get("a_l6") is not None else (r["a_pyr4"][:, 1, :, :] if r.get("a_pyr4") is not None else None)

        has_v = v_raw is not None
        has_a = a_raw is not None
        v_norm = ((v_raw[:T].float() - vm) / vs) if has_v else None
        a_norm = ((a_raw[:T].float() - am) / as_) if has_a else None
        if has_v and v_l6_raw is not None:
            v_l6_f = v_l6_raw[:T].float()
            if use_sym_l6:
                # Pool 4x4 DINOv2 L6 grid -> 2x2 quadrants [T, 4, 768]
                v_l6 = v_l6_f.view(T, 2, 2, 2, 2, 768).mean(dim=(2, 4)).reshape(T, 4, 768)
            else:
                v_l6 = v_l6_f
        else:
            v_l6 = None
        a_l6 = a_l6_raw[:T].float() if (has_a and a_l6_raw is not None) else None

        bpe = r.get("bpe_ids", [])
        bpe_b = r.get("bpe_ids_B", [])
        tl = r.get("turn_labels", torch.ones(T, dtype=torch.long))
        tick_toks, tick_asst = [], []
        s_len = 0
        used_T = 0
        for t in range(T):
            u_t = [int(x) for x in bpe[t] if int(x) != asst_delim_id] if t < len(bpe) else []
            b_t = [int(x) for x in bpe_b[t] if int(x) != asst_delim_id] if t < len(bpe_b) else []
            if b_t:
                max_u = max(0, 12 - 1 - min(len(b_t), 6))
                u_t = u_t[:max_u]
                b_t = b_t[: max(1, 12 - 1 - len(u_t))]
                comb = u_t + [asst_delim_id] + b_t
                a_fl = [False] * len(u_t) + [True] * (1 + len(b_t) + 1)
            else:
                comb = u_t[:12]
                a_fl = [False] * (len(comb) + 1)
            need = nv + na + 1 + len(comb)
            if s_len + need > max_seq_len and used_T > 0:
                break
            tick_toks.append(comb); tick_asst.append(a_fl)
            s_len += need; used_T += 1
        clips.append((used_T, has_v, has_a, v_norm, a_norm, v_l6, a_l6, tick_toks, tick_asst, tl[:used_T]))
        max_s = max(max_s, s_len)

    B, S = len(recs), max_s
    feat_vecs = torch.zeros(B, S, 768)
    l6_vecs = torch.zeros(B, S, 768)
    has_l6 = torch.zeros(B, S, dtype=torch.bool)
    tgt_sensory = torch.zeros(B, S, 768)
    tgt_v_l6 = torch.zeros(B, S, 768)
    tgt_a_l6 = torch.zeros(B, S, 768)
    has_tgt_v = torch.zeros(B, S, dtype=torch.bool)
    has_tgt_v_l6 = torch.zeros(B, S, dtype=torch.bool)
    has_tgt_a = torch.zeros(B, S, dtype=torch.bool)
    has_tgt_a_l6 = torch.zeros(B, S, dtype=torch.bool)
    mod_type = torch.zeros(B, S, dtype=torch.long)
    slot_ids = torch.zeros(B, S, dtype=torch.long)
    tick_ids = torch.zeros(B, S, dtype=torch.long)
    is_bot = torch.zeros(B, S, dtype=torch.bool)
    is_masked = torch.zeros(B, S, dtype=torch.bool)
    valid_tok = torch.zeros(B, S, dtype=torch.bool)
    in_w_ids = torch.zeros(B, S, dtype=torch.long)
    tgt_w_ids = torch.full((B, S), -100, dtype=torch.long)
    tgt_is_asst = torch.zeros(B, S, dtype=torch.bool)
    turn_targets = torch.full((B, S), -100, dtype=torch.long)

    for bi, (used_T, has_v, has_a, v_norm, a_norm, v_l6, a_l6, tick_toks, tick_asst, tl) in enumerate(clips):
        pos = 0
        for t in range(used_T):
            # Vision slots: either 4 L12 (2x2_L12/sep), 16 L12+L6 (4x4), or 4 L12 + 4 SEPARATE L6 (2x2_V6V12_A6A12)
            if use_sym_l6:
                # Slots 0..3: Vision L12
                if has_v:
                    feat_vecs[bi, pos : pos + 4] = v_norm[t]
                    if t + 1 < used_T:
                        tgt_sensory[bi, pos : pos + 4] = (v_norm[t + 1] - v_norm[t]) / 0.44121
                        has_tgt_v[bi, pos : pos + 4] = True
                else:
                    is_masked[bi, pos : pos + 4] = True
                mod_type[bi, pos : pos + 4] = CH_VISION
                slot_ids[bi, pos : pos + 4] = torch.arange(0, 4)
                tick_ids[bi, pos : pos + 4] = t
                valid_tok[bi, pos : pos + 4] = True
                pos += 4

                # Slots 4..7: SEPARATE Vision L6 (2x2 mid-layer DINOv2)
                if has_v and v_l6 is not None:
                    feat_vecs[bi, pos : pos + 4] = v_l6[t]
                    if t + 1 < used_T:
                        dv = v_l6[t + 1] - v_l6[t]
                        sd = dv.std(dim=-1, keepdim=True).clamp(min=1e-4)
                        tgt_v_l6[bi, pos : pos + 4] = dv / sd
                        has_tgt_v_l6[bi, pos : pos + 4] = True
                else:
                    is_masked[bi, pos : pos + 4] = True
                mod_type[bi, pos : pos + 4] = CH_VISION
                slot_ids[bi, pos : pos + 4] = torch.arange(4, 8)
                tick_ids[bi, pos : pos + 4] = t
                valid_tok[bi, pos : pos + 4] = True
                pos += 4
            else:
                if has_v:
                    feat_vecs[bi, pos : pos + nv] = v_norm[t]
                    if v_l6 is not None:
                        l6_vecs[bi, pos : pos + nv] = v_l6[t]
                        has_l6[bi, pos : pos + nv] = True
                    if t + 1 < used_T:
                        tgt_sensory[bi, pos : pos + nv] = (v_norm[t + 1] - v_norm[t]) / 0.44121
                        has_tgt_v[bi, pos : pos + nv] = True
                else:
                    is_masked[bi, pos : pos + nv] = True
                mod_type[bi, pos : pos + nv] = CH_VISION
                slot_ids[bi, pos : pos + nv] = torch.arange(nv)
                tick_ids[bi, pos : pos + nv] = t
                valid_tok[bi, pos : pos + nv] = True
                pos += nv

            # Audio slots: 4 L12 or 4 L12 + 4 SEPARATE L6
            if use_sep_l6 or use_sym_l6:
                a_base = nv  # 4 for sep, 8 for sym
                # Audio L12 slots (a_base .. a_base+3)
                if has_a:
                    feat_vecs[bi, pos : pos + 4] = a_norm[t]
                    if t + 1 < used_T:
                        tgt_sensory[bi, pos : pos + 4] = a_norm[t + 1]
                        has_tgt_a[bi, pos : pos + 4] = True
                else:
                    is_masked[bi, pos : pos + 4] = True
                mod_type[bi, pos : pos + 4] = CH_AUDIO
                slot_ids[bi, pos : pos + 4] = torch.arange(a_base, a_base + 4)
                tick_ids[bi, pos : pos + 4] = t
                valid_tok[bi, pos : pos + 4] = True
                pos += 4

                # SEPARATE Audio L6 slots (a_base+4 .. a_base+7)
                if has_a and a_l6 is not None:
                    feat_vecs[bi, pos : pos + 4] = a_l6[t]
                    if t + 1 < used_T and a_l6[t + 1].abs().sum() > 1e-3:
                        mu = a_l6[t + 1].mean(dim=-1, keepdim=True)
                        sd = a_l6[t + 1].std(dim=-1, keepdim=True).clamp(min=1e-4)
                        tgt_a_l6[bi, pos : pos + 4] = (a_l6[t + 1] - mu) / sd
                        has_tgt_a_l6[bi, pos : pos + 4] = True
                else:
                    is_masked[bi, pos : pos + 4] = True
                mod_type[bi, pos : pos + 4] = CH_AUDIO
                slot_ids[bi, pos : pos + 4] = torch.arange(a_base + 4, a_base + 8)
                tick_ids[bi, pos : pos + 4] = t
                valid_tok[bi, pos : pos + 4] = True
                pos += 4
            else:
                if has_a:
                    feat_vecs[bi, pos : pos + na] = a_norm[t]
                    if a_l6 is not None:
                        l6_vecs[bi, pos : pos + na] = a_l6[t]
                        has_l6[bi, pos : pos + na] = True
                        if t + 1 < used_T and a_l6[t + 1].abs().sum() > 1e-3:
                            mu = a_l6[t + 1].mean(dim=-1, keepdim=True)
                            sd = a_l6[t + 1].std(dim=-1, keepdim=True).clamp(min=1e-4)
                            tgt_a_l6[bi, pos : pos + na] = (a_l6[t + 1] - mu) / sd
                            has_tgt_a_l6[bi, pos : pos + na] = True
                    if t + 1 < used_T:
                        tgt_sensory[bi, pos : pos + na] = a_norm[t + 1]
                        has_tgt_a[bi, pos : pos + na] = True
                else:
                    is_masked[bi, pos : pos + na] = True
                mod_type[bi, pos : pos + na] = CH_AUDIO
                slot_ids[bi, pos : pos + na] = torch.arange(nv, nv + na)
                tick_ids[bi, pos : pos + na] = t
                valid_tok[bi, pos : pos + na] = True
                pos += na

            # Text slots
            toks = tick_toks[t]
            n_slots = 1 + len(toks)
            mod_type[bi, pos : pos + n_slots] = CH_TEXT
            slot_ids[bi, pos : pos + n_slots] = torch.arange(n_slots)
            tick_ids[bi, pos : pos + n_slots] = t
            valid_tok[bi, pos : pos + n_slots] = True
            is_bot[bi, pos] = True
            lbl = int(tl[t].item()) if t < len(tl) else -100
            if 0 <= lbl < NUM_TURN_CLASSES:
                turn_targets[bi, pos] = lbl
            if toks:
                in_w_ids[bi, pos + 1 : pos + n_slots] = torch.tensor(toks, dtype=torch.long)
            tgt_w_ids[bi, pos : pos + n_slots] = torch.tensor(toks + [eot_id], dtype=torch.long)
            tgt_is_asst[bi, pos : pos + n_slots] = torch.tensor(tick_asst[t], dtype=torch.bool)
            pos += n_slots

    return dict(
        feat_vecs=feat_vecs, l6_vecs=l6_vecs, has_l6=has_l6,
        tgt_sensory=tgt_sensory, tgt_v_l6=tgt_v_l6, tgt_a_l6=tgt_a_l6,
        has_tgt_v=has_tgt_v, has_tgt_v_l6=has_tgt_v_l6, has_tgt_a=has_tgt_a, has_tgt_a_l6=has_tgt_a_l6,
        mod_type=mod_type, slot_ids=slot_ids, tick_ids=tick_ids,
        is_bot=is_bot, is_masked=is_masked, valid_tok=valid_tok,
        in_w_ids=in_w_ids, tgt_w_ids=tgt_w_ids, tgt_is_asst=tgt_is_asst,
        turn_targets=turn_targets,
    )


def flow_loss(head, cond: torch.Tensor, target: torch.Tensor, num_samples: int = 2) -> torch.Tensor:
    if cond.numel() == 0:
        return cond.sum() * 0.0
    n = cond.shape[0]
    c = cond.unsqueeze(1).expand(n, num_samples, -1).reshape(-1, cond.shape[-1])
    x1 = target.unsqueeze(1).expand(n, num_samples, -1).reshape(-1, target.shape[-1])
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
    xt = (1.0 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
    return F.mse_loss(head(xt, t, c).float(), (x1 - x0).float())


@torch.inference_mode()
def eval_realtalk_pilot(model: MimirV12PilotModel, recs: List[dict], stats: dict, device: torch.device, keep_v: bool, keep_a: bool) -> dict:
    model.eval()
    sum_ce = 0.0; n_tok = 0; t_ok = 0; t_tot = 0
    for i in range(0, len(recs), 8):
        b = collate_v12(recs[i : i + 8], stats, model.mode, model.duplex.asst_delim_id, model.duplex.eot_id)
        is_masked = b["is_masked"].to(device)
        mod_type = b["mod_type"].to(device)
        if not keep_v:
            is_masked = is_masked | (mod_type == CH_VISION)
        if not keep_a:
            is_masked = is_masked | (mod_type == CH_AUDIO)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, turn_logits = model.forward_packed(
                b["feat_vecs"].to(device), mod_type, b["slot_ids"].to(device),
                b["is_bot"].to(device), is_masked, b["tick_ids"].to(device),
                b["valid_tok"].to(device), b["in_w_ids"].to(device),
                l6_vecs=b["l6_vecs"].to(device), has_l6=b["has_l6"].to(device),
            )
            bt = b["turn_targets"].to(device)[b["is_bot"].to(device) & b["valid_tok"].to(device)]
            vt = bt != -100
            if vt.any():
                t_ok += int((turn_logits[vt].argmax(-1) == bt[vt]).sum().item())
                t_tot += int(vt.sum().item())
            m_w = (b["tgt_w_ids"].to(device) != -100) & b["tgt_is_asst"].to(device)
            if m_w.any():
                logits = model.duplex.backbone.decode_lm_logits(h[m_w])
                y_w = b["tgt_w_ids"].to(device)[m_w]
                sum_ce += float(F.cross_entropy(logits.float(), y_w, reduction="sum").item())
                n_tok += int(y_w.numel())
    return {"asst_ppl": round(math.exp(min(20.0, sum_ce / max(1, n_tok))), 3), "turn_acc": round(100.0 * t_ok / max(1, t_tot), 2), "n_clips": len(recs)}


@torch.inference_mode()
def eval_speaker_disjoint_ser(model: MimirV12PilotModel, cache_path: Path, stats: dict, device: torch.device) -> dict:
    model.eval()
    items = torch.load(cache_path, map_location="cpu", weights_only=False)
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    nv, na = model.n_v, model.n_a
    zero_v = torch.zeros(768)
    feats_bot, feats_aud, ys, gs = [], [], [], []
    for it in items:
        a_pyr4 = it["a_pyr4"]
        T = int(a_pyr4.shape[0])
        a_l12 = (a_pyr4[:, 3, :, :].float() - am) / as_
        a_l6 = a_pyr4[:, 1, :, :].float()
        vecs, l6s, hl6, mods, slots, bots, masks, ticks, wids = [], [], [], [], [], [], [], [], []
        for t in range(T):
            for j in range(nv):
                vecs.append(zero_v); l6s.append(zero_v); hl6.append(False)
                mods.append(CH_VISION); slots.append(j); bots.append(False); masks.append(True); ticks.append(t); wids.append(0)
            for j in range(4):
                vecs.append(a_l12[t, j]); l6s.append(a_l6[t, j]); hl6.append(True)
                mods.append(CH_AUDIO); slots.append(nv + j); bots.append(False); masks.append(False); ticks.append(t); wids.append(0)
            if model.use_sep_l6 or model.use_sym_l6:
                for j in range(4):
                    vecs.append(a_l6[t, j]); l6s.append(zero_v); hl6.append(False)
                    mods.append(CH_AUDIO); slots.append(nv + 4 + j); bots.append(False); masks.append(False); ticks.append(t); wids.append(0)
            vecs.append(zero_v); l6s.append(zero_v); hl6.append(False)
            mods.append(CH_TEXT); slots.append(0); bots.append(True); masks.append(False); ticks.append(t); wids.append(0)
        S = len(vecs)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.forward_packed(
                torch.stack(vecs).unsqueeze(0).to(device), torch.tensor([mods], device=device),
                torch.tensor([slots], device=device), torch.tensor([bots], device=device),
                torch.tensor([masks], device=device), torch.tensor([ticks], device=device),
                torch.ones((1, S), dtype=torch.bool, device=device), torch.tensor([wids], device=device),
                l6_vecs=torch.stack(l6s).unsqueeze(0).to(device), has_l6=torch.tensor([hl6], device=device),
            )
        bot_idx = [i for i, b in enumerate(bots) if b]
        aud_idx = [i for i, m in enumerate(mods) if m == CH_AUDIO]
        feats_bot.append(torch.cat([h[0, bot_idx].float().mean(0), h[0, -1].float()], -1).cpu().numpy())
        feats_aud.append(h[0, aud_idx].float().mean(0).cpu().numpy())
        ys.append(it["label"]); gs.append(it["group"])
    y, g = np.array(ys), np.array(gs)
    gkf = GroupKFold(n_splits=min(5, len(set(g.tolist()))))
    out = {}
    for k, X in [("BOT", np.stack(feats_bot)), ("AUD", np.stack(feats_aud))]:
        accs, f1s = [], []
        for tr, va in gkf.split(X, y, g):
            assert len(set(g[tr]) & set(g[va])) == 0
            sc = StandardScaler()
            pr = LogisticRegression(max_iter=500, C=0.1).fit(sc.fit_transform(X[tr]), y[tr]).predict(sc.transform(X[va]))
            accs.append(accuracy_score(y[va], pr)); f1s.append(f1_score(y[va], pr, average="macro"))
        out[k] = {"acc": round(100.0 * float(np.mean(accs)), 2), "macro_f1": round(100.0 * float(np.mean(f1s)), 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["2x2_L12", "4x4_L6L12", "2x2_L6_L12_sep", "2x2_V6V12_A6A12"], required=True)
    ap.add_argument("--init-ckpt", default="checkpoints/v10_smollm2_360m_2200h/best.pt")
    ap.add_argument("--pilot-dir", default="data/sft_v12_pilot_4x4_L6L12")
    ap.add_argument("--stress-dir", default="data/sft_v11_multilayer_2hz")
    ap.add_argument("--eval-realtalk", default="data/eval_v12_pilot/realtalk_test_4x4_L6L12.pt")
    ap.add_argument("--stats-path", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--wandb-project", default="mimir")
    ap.add_argument("--wandb-name", default="")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    rank, world_size, _, device = setup_ddp()
    is_main = rank == 0
    wb = None
    if is_main and not args.no_wandb:
        try:
            import wandb
            wb = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name or f"v12-pilot-{args.mode}",
                config=vars(args),
                tags=["v12-pilot", args.mode],
            )
        except Exception as e:
            print(f"[WARN] wandb init failed: {e}", flush=True)
    torch.manual_seed(42 + rank)
    random.seed(42 + rank)

    stats = torch.load(args.stats_path, map_location="cpu", weights_only=False)
    base_duplex, meta = MimirV10Duplex.from_pretrained(args.init_ckpt, device=device, grad_checkpoint=args.grad_checkpoint)
    model = MimirV12PilotModel(base_duplex, mode=args.mode).to(device)

    src_tok = AutoTokenizer.from_pretrained("roberta-base")
    dst_tok = AutoTokenizer.from_pretrained(base_duplex.hf_model_name)

    def retok(recs):
        out = []
        for r in recs:
            nr = dict(r)
            nr["bpe_ids"] = [dst_tok.encode(src_tok.decode(t, skip_special_tokens=True), add_special_tokens=False) if t else [] for t in r.get("bpe_ids", [])]
            nr["bpe_ids_B"] = [dst_tok.encode(src_tok.decode(t, skip_special_tokens=True), add_special_tokens=False) if t else [] for t in r.get("bpe_ids_B", [])]
            out.append(nr)
        return out

    rt_shards = sorted(Path(args.pilot_dir).glob("*.pt"))
    st_shards = sorted(Path(args.stress_dir).glob("*.pt"))
    if is_main:
        n_p = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[V12 PILOT A/B] mode={args.mode} | params={n_p:.2f}M | rt_shards={len(rt_shards)}, st_shards={len(st_shards)} | world={world_size}", flush=True)

    if world_size > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    new_p = [p for n, p in model.named_parameters() if any(k in n for k in ("_v12", "_l6_", "turn_head")) and p.requires_grad]
    old_p = [p for n, p in model.named_parameters() if not any(k in n for k in ("_v12", "_l6_", "turn_head")) and p.requires_grad]
    opt = torch.optim.AdamW([{"params": old_p, "lr": args.lr}, {"params": new_p, "lr": args.lr * 8.0}], weight_decay=0.01, betas=(0.9, 0.95))

    rng = random.Random(42 + rank)
    rt_buf, st_buf = [], []
    rt_ptr, st_ptr = 0, 0
    rng.shuffle(rt_shards); rng.shuffle(st_shards)

    def sample_batch(bs):
        nonlocal rt_buf, st_buf, rt_ptr, st_ptr
        out = []
        for _ in range(bs):
            use_rt = (rng.random() < 0.70) if rt_shards else False
            if use_rt:
                if not rt_buf:
                    if rt_ptr >= len(rt_shards): rng.shuffle(rt_shards); rt_ptr = 0
                    rt_buf = retok(torch.load(rt_shards[rt_ptr], map_location="cpu", weights_only=False)); rt_ptr += 1; rng.shuffle(rt_buf)
                out.append(rt_buf.pop())
            else:
                if not st_buf:
                    if st_ptr >= len(st_shards): rng.shuffle(st_shards); st_ptr = 0
                    st_buf = retok(torch.load(st_shards[st_ptr], map_location="cpu", weights_only=False)); st_ptr += 1; rng.shuffle(st_buf)
                out.append(st_buf.pop())
        return out

    t0 = time.time()
    for step in range(1, args.steps + 1):
        scale = (step / 100.0) if step <= 100 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 100) / max(1, args.steps - 100))))
        opt.param_groups[0]["lr"] = args.lr * scale
        opt.param_groups[1]["lr"] = args.lr * 8.0 * scale

        opt.zero_grad(set_to_none=True)
        acc = {"lm": 0.0, "turn": 0.0, "flow": 0.0, "l6_flow": 0.0}
        for _ in range(args.grad_accum):
            b = collate_v12(sample_batch(args.micro_bs), stats, model.mode, base_duplex.asst_delim_id, base_duplex.eot_id)
            mod_type = b["mod_type"].to(device)
            is_masked = b["is_masked"].to(device)
            valid_tok = b["valid_tok"].to(device)
            # 25% audio dropout on Vision-present clips to force Vision usage!
            has_v_clip = ((mod_type == CH_VISION) & (~is_masked) & valid_tok).any(dim=1)
            drop_a = (torch.rand(mod_type.shape[0], device=device) < 0.25) & has_v_clip
            if drop_a.any():
                is_masked = is_masked | (drop_a.unsqueeze(1) & (mod_type == CH_AUDIO))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, turn_logits = model.forward_packed(
                    b["feat_vecs"].to(device), mod_type, b["slot_ids"].to(device),
                    b["is_bot"].to(device), is_masked, b["tick_ids"].to(device),
                    valid_tok, b["in_w_ids"].to(device),
                    l6_vecs=b["l6_vecs"].to(device), has_l6=b["has_l6"].to(device),
                )
                bt = b["turn_targets"].to(device)[b["is_bot"].to(device) & valid_tok]
                vt = bt != -100
                l_turn = F.cross_entropy(turn_logits[vt].float(), bt[vt]) if vt.any() else h.sum() * 0.0
                m_w = b["tgt_w_ids"].to(device) != -100
                if m_w.any():
                    logits = base_duplex.backbone.decode_lm_logits(h[m_w])
                    ce = F.cross_entropy(logits.float(), b["tgt_w_ids"].to(device)[m_w], reduction="none")
                    wm = torch.where(b["tgt_is_asst"].to(device)[m_w], torch.full_like(ce, 2.0), torch.ones_like(ce))
                    l_lm = (ce * wm).sum() / wm.sum().clamp(min=1.0)
                else:
                    l_lm = h.sum() * 0.0

                l_flow = h.sum() * 0.0
                hv, ha = b["has_tgt_v"].to(device), b["has_tgt_a"].to(device)
                ts = b["tgt_sensory"].to(device)
                nf = 0
                if hv.any(): l_flow = l_flow + flow_loss(base_duplex.backbone.next_heads[CH_VISION], h[hv], ts[hv]); nf += 1
                if ha.any(): l_flow = l_flow + flow_loss(base_duplex.backbone.next_heads[CH_AUDIO], h[ha], ts[ha]); nf += 1
                if nf > 0: l_flow = l_flow / nf

                l_l6 = h.sum() * 0.0
                nl6 = 0
                if (model.use_4x4 or model.use_sep_l6 or model.use_sym_l6) and b["has_tgt_a_l6"].any():
                    hl6 = b["has_tgt_a_l6"].to(device)
                    l_l6 = l_l6 + flow_loss(model.audio_l6_flow_head, h[hl6], b["tgt_a_l6"].to(device)[hl6])
                    nl6 += 1
                if model.use_sym_l6 and b["has_tgt_v_l6"].any():
                    hvl6 = b["has_tgt_v_l6"].to(device)
                    l_l6 = l_l6 + flow_loss(model.vision_l6_flow_head, h[hvl6], b["tgt_v_l6"].to(device)[hvl6])
                    nl6 += 1
                if nl6 > 0:
                    l_l6 = l_l6 / nl6

                loss = 0.5 * l_turn + 1.0 * l_lm + 0.20 * l_flow + 0.40 * l_l6
                (loss / args.grad_accum).backward()
            acc["lm"] += float(l_lm.item()) / args.grad_accum
            acc["turn"] += float(l_turn.item()) / args.grad_accum
            acc["flow"] += float(l_flow.item()) / args.grad_accum
            acc["l6_flow"] += float(l_l6.item()) / args.grad_accum

        if world_size > 1:
            for p in model.parameters():
                if not p.requires_grad: continue
                if p.grad is None: p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if is_main and (step % 100 == 0 or step == 1):
            extra = ""
            log_d = {"train/lm_loss": acc["lm"], "train/turn_loss": acc["turn"], "train/flow_loss": acc["flow"], "train/l6_flow_loss": acc["l6_flow"]}
            if model.use_4x4:
                av = float(torch.tanh(model.vision_l6_adapter.alpha).item())
                aa = float(torch.tanh(model.audio_l6_adapter.alpha).item())
                extra = f" | a_v={av:+.3f} a_a={aa:+.3f}"
                log_d["train/alpha_v"] = av
                log_d["train/alpha_a"] = aa
            print(f"[{args.mode}] step={step:4d}/{args.steps} | lm={acc['lm']:.4f} | turn={acc['turn']:.4f} | flow={acc['flow']:.4f} | l6_flow={acc['l6_flow']:.4f}{extra} | {time.time()-t0:.1f}s", flush=True)
            if wb is not None:
                wb.log(log_d, step=step)

    if is_main:
        out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"mode": args.mode, "state": model.state_dict(), "step": args.steps}, out_dir / f"pilot_{args.mode}.pt")

        print(f"\n=== [{args.mode}] ZERO-LEAKAGE PILOT EVALUATION ===", flush=True)
        ev_rt = retok(torch.load(args.eval_realtalk, map_location="cpu", weights_only=False)[:400])
        res = {"mode": args.mode, "steps": args.steps, "elapsed_s": round(time.time() - t0, 1)}
        res["realtalk_full_VA"] = eval_realtalk_pilot(model, ev_rt, stats, device, keep_v=True, keep_a=True)
        res["realtalk_blind_Aonly"] = eval_realtalk_pilot(model, ev_rt, stats, device, keep_v=False, keep_a=True)
        res["realtalk_deaf_Vonly"] = eval_realtalk_pilot(model, ev_rt, stats, device, keep_v=True, keep_a=False)
        res["realtalk_text_only"] = eval_realtalk_pilot(model, ev_rt, stats, device, keep_v=False, keep_a=False)
        print(f"  [RealTalk] Full={res['realtalk_full_VA']} | Blind={res['realtalk_blind_Aonly']} | Deaf={res['realtalk_deaf_Vonly']} | Text={res['realtalk_text_only']}", flush=True)

        res["provost_iemocap_LOSO"] = eval_speaker_disjoint_ser(model, Path("data/eval_v11_4L_cache/provost_iemocap_loso_4L.pt"), stats, device)
        res["sisman_esd_unseen_spk"] = eval_speaker_disjoint_ser(model, Path("data/eval_v11_4L_cache/sisman_esd_unseen_spk_4L.pt"), stats, device)
        print(f"  [LOSO IEMOCAP] {res['provost_iemocap_LOSO']}", flush=True)
        print(f"  [Unseen-Spk ESD] {res['sisman_esd_unseen_spk']}", flush=True)

        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2))
        print(f"[SAVED] {args.out_json}", flush=True)
        if wb is not None:
            wb.log({
                "eval/realtalk_full_ppl": res["realtalk_full_VA"]["asst_ppl"],
                "eval/realtalk_full_turn": res["realtalk_full_VA"]["turn_acc"],
                "eval/realtalk_blind_ppl": res["realtalk_blind_Aonly"]["asst_ppl"],
                "eval/realtalk_blind_turn": res["realtalk_blind_Aonly"]["turn_acc"],
                "eval/realtalk_deaf_ppl": res["realtalk_deaf_Vonly"]["asst_ppl"],
                "eval/realtalk_text_ppl": res["realtalk_text_only"]["asst_ppl"],
                "eval/iemocap_loso_aud": res["provost_iemocap_LOSO"]["AUD"]["acc"],
                "eval/iemocap_loso_bot": res["provost_iemocap_LOSO"]["BOT"]["acc"],
                "eval/esd_unseen_aud": res["sisman_esd_unseen_spk"]["AUD"]["acc"],
                "eval/esd_unseen_bot": res["sisman_esd_unseen_spk"]["BOT"]["acc"],
                "perf/elapsed_s": res["elapsed_s"],
            }, step=args.steps)
            wb.finish()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
