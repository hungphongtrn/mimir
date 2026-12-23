"""Mimir v6 model variants:
  1. MimirV6DetMSE:    Pure Shared Dense + QK-Norm + DF + direct MSE heads (matched 58.5M)
  2. MimirV6RVQ:       Pure Shared Dense + QK-Norm + 4-level RVQ Cross-Entropy heads (matched 58.5M)
  3. MimirV6MultiToken: Pure Shared Dense + QK-Norm + DF + MAR Flow supporting arbitrary tokens/channel
                        (1V+1A+1W = 3 tok/tick OR 4V+4A+1W = 9 tok/tick!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mimir.model import (
    CH_AUDIO,
    CH_TEXT,
    CH_VISION,
    FlowMatchingHead,
    NUM_CHANNELS,
    build_block_causal_mask,
)
from mimir.model_v2 import CausalSubwordLMHead, DetMLPHead
from mimir.model_v3 import FixedSwiGLU, RMSNorm
from mimir.model_v4 import DenseTransformerBlock, MimirV4Config


class MimirV6DetMSE(nn.Module):
    """Exact same 58.5M backbone as v4_medium/v5_medium with direct L2/MSE vector heads."""

    def __init__(self, cfg: MimirV4Config):
        super().__init__()
        self.cfg = cfg
        self.in_projs = nn.ModuleList(
            [nn.Sequential(nn.Linear(cfg.latent_dim, cfg.d_model), RMSNorm(cfg.d_model)) for _ in range(NUM_CHANNELS)]
        )
        self.channel_emb = nn.Parameter(torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02)
        self.silence_token = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([DenseTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.next_heads = nn.ModuleList(
            [DetMLPHead(cfg.d_model, cfg.latent_dim, cfg.dropout) for _ in range(NUM_CHANNELS)]
        )
        self.recon_heads = nn.ModuleList(
            [DetMLPHead(cfg.d_model, cfg.latent_dim, cfg.dropout) for _ in range(NUM_CHANNELS)]
        )
        self.subword_lm = CausalSubwordLMHead(
            d_model=cfg.d_model, emb_dim=cfg.latent_dim, vocab_size=cfg.roberta_vocab_size,
            n_layers=cfg.lm_layers, n_heads=cfg.lm_heads, max_len=cfg.lm_max_len, dropout=cfg.dropout,
        )

    def encode_sequence(self, vision, audio, text, has_text, channel_mask=None):
        B, T, _ = vision.shape
        v_tok = self.in_projs[CH_VISION](vision)
        a_tok = self.in_projs[CH_AUDIO](audio)
        w_tok = self.in_projs[CH_TEXT](text)
        silence = self.silence_token.view(1, 1, -1).to(w_tok.dtype)
        w_tok = torch.where(has_text.unsqueeze(-1), w_tok, silence)
        tokens = torch.stack([v_tok, a_tok, w_tok], dim=2)
        if channel_mask is not None:
            tokens = torch.where(channel_mask.unsqueeze(-1), self.mask_tokens.view(1, 1, 3, -1).to(tokens.dtype), tokens)
        tokens = tokens + self.channel_emb.view(1, 1, 3, -1).to(tokens.dtype)
        x = self.in_drop(tokens.view(B, T * 3, self.cfg.d_model))
        mask = build_block_causal_mask(T, vision.device)
        for blk in self.blocks:
            x, _ = blk(x, mask)
        return self.final_norm(x).view(B, T, 3, self.cfg.d_model), None


class RVQPredictionHead(nn.Module):
    """Predicts 4 RVQ codebook logits [..., 4, n_codes] from h_t^m."""

    def __init__(self, d_model: int, n_levels: int = 4, n_codes: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.n_levels = n_levels
        self.n_codes = n_codes
        self.net = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_levels * n_codes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).view(*h.shape[:-1], self.n_levels, self.n_codes)


class MimirV6RVQ(nn.Module):
    """Exact same 58.5M backbone predicting 4-level RVQ discrete codes via Cross-Entropy."""

    def __init__(self, cfg: MimirV4Config, n_levels: int = 4, n_codes: int = 1024):
        super().__init__()
        self.cfg = cfg
        self.n_levels = n_levels
        self.n_codes = n_codes
        self.in_projs = nn.ModuleList(
            [nn.Sequential(nn.Linear(cfg.latent_dim, cfg.d_model), RMSNorm(cfg.d_model)) for _ in range(NUM_CHANNELS)]
        )
        self.channel_emb = nn.Parameter(torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02)
        self.silence_token = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([DenseTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.next_heads = nn.ModuleList(
            [RVQPredictionHead(cfg.d_model, n_levels, n_codes, cfg.dropout) for _ in range(NUM_CHANNELS)]
        )
        self.recon_heads = nn.ModuleList(
            [RVQPredictionHead(cfg.d_model, n_levels, n_codes, cfg.dropout) for _ in range(NUM_CHANNELS)]
        )
        self.subword_lm = CausalSubwordLMHead(
            d_model=cfg.d_model, emb_dim=cfg.latent_dim, vocab_size=cfg.roberta_vocab_size,
            n_layers=cfg.lm_layers, n_heads=cfg.lm_heads, max_len=cfg.lm_max_len, dropout=cfg.dropout,
        )

    def encode_sequence(self, vision, audio, text, has_text, channel_mask=None):
        B, T, _ = vision.shape
        v_tok = self.in_projs[CH_VISION](vision)
        a_tok = self.in_projs[CH_AUDIO](audio)
        w_tok = self.in_projs[CH_TEXT](text)
        silence = self.silence_token.view(1, 1, -1).to(w_tok.dtype)
        w_tok = torch.where(has_text.unsqueeze(-1), w_tok, silence)
        tokens = torch.stack([v_tok, a_tok, w_tok], dim=2)
        if channel_mask is not None:
            tokens = torch.where(channel_mask.unsqueeze(-1), self.mask_tokens.view(1, 1, 3, -1).to(tokens.dtype), tokens)
        tokens = tokens + self.channel_emb.view(1, 1, 3, -1).to(tokens.dtype)
        x = self.in_drop(tokens.view(B, T * 3, self.cfg.d_model))
        mask = build_block_causal_mask(T, vision.device)
        for blk in self.blocks:
            x, _ = blk(x, mask)
        return self.final_norm(x).view(B, T, 3, self.cfg.d_model), None


# --- Block C: Generalized Multi-Token-per-Tick Transformer (4V+4A+1W or 1V+1A+1W) ---

class GeneralizedTemporalRoPE(nn.Module):
    """1D RoPE indexed strictly by tick index t (shared across all K tokens inside tick t)."""

    def __init__(self, head_dim: int, max_ticks: int = 80, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_ticks).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, num_ticks: int, tokens_per_tick: int):
        cos = self.cos_cached[:num_ticks].repeat_interleave(tokens_per_tick, dim=0).unsqueeze(0).unsqueeze(0).to(q.dtype)
        sin = self.sin_cached[:num_ticks].repeat_interleave(tokens_per_tick, dim=0).unsqueeze(0).unsqueeze(0).to(q.dtype)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin


class MultiTokenBlockCausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, dropout: float = 0.1, max_ticks: int = 80):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.rope = GeneralizedTemporalRoPE(self.head_dim, max_ticks=max_ticks)
        self.norm2 = RMSNorm(d_model)
        self.mlp = FixedSwiGLU(d_model, ffn_hidden, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, num_ticks: int, tokens_per_tick: int) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rope(q, k, num_ticks, tokens_per_tick)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask.unsqueeze(0).unsqueeze(0), dropout_p=self.drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class MultiTokenConfig:
    n_v: int = 4  # 4 for multitok (2x2), 1 for 1tok (CLS)
    n_a: int = 4  # 4 for multitok (125ms), 1 for 1tok (0.5s)
    n_w: int = 1
    latent_dim: int = 768
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    ffn_hidden: int = 1408
    flow_hidden_dim: int = 512
    flow_layers: int = 3
    dropout: float = 0.1
    max_ticks: int = 64
    grad_checkpoint: bool = False


class MimirV6MultiToken(nn.Module):
    """Pure Shared Dense + QK-Norm + DF + MAR Flow model with K_V + K_A + 1 tokens per tick."""

    def __init__(self, cfg: MultiTokenConfig):
        super().__init__()
        self.cfg = cfg
        self.tokens_per_tick = cfg.n_v + cfg.n_a + cfg.n_w

        self.in_projs = nn.ModuleList(
            [nn.Sequential(nn.Linear(cfg.latent_dim, cfg.d_model), RMSNorm(cfg.d_model)) for _ in range(3)]
        )
        # Learned within-tick slot embeddings (captures 2x2 quadrant for V and 125ms subframe for A!)
        self.slot_emb = nn.Parameter(torch.randn(self.tokens_per_tick, cfg.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(3, cfg.d_model) * 0.02)
        self.silence_token = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [MultiTokenBlockCausalBlock(cfg.d_model, cfg.n_heads, cfg.ffn_hidden, cfg.dropout, cfg.max_ticks + 8) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        self.next_heads = nn.ModuleList(
            [FlowMatchingHead(cfg.d_model, cfg.latent_dim, cfg.flow_hidden_dim, cfg.flow_layers) for _ in range(3)]
        )
        self.recon_heads = nn.ModuleList(
            [DetMLPHead(cfg.d_model, cfg.latent_dim, cfg.dropout) for _ in range(3)]
        )
        self.subword_lm = CausalSubwordLMHead(
            d_model=cfg.d_model, emb_dim=cfg.latent_dim, vocab_size=50265, n_layers=2, n_heads=4, max_len=12, dropout=cfg.dropout
        )

    def _run_blk(self, blk, x, mask, T, K):
        return blk(x, mask, T, K)

    def encode_sequence(
        self,
        vision: torch.Tensor,      # [B, T, n_v, 768]
        audio: torch.Tensor,       # [B, T, n_a, 768]
        text: torch.Tensor,        # [B, T, 1, 768]
        has_text: torch.Tensor,    # [B, T] bool
        channel_mask: Optional[torch.Tensor] = None,  # [B, T, 3] bool (True=MASKED)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _, _ = vision.shape
        K = self.tokens_per_tick
        nv, na, nw = self.cfg.n_v, self.cfg.n_a, self.cfg.n_w

        vt = self.in_projs[CH_VISION](vision)  # [B, T, n_v, D]
        at = self.in_projs[CH_AUDIO](audio)    # [B, T, n_a, D]
        wt = self.in_projs[CH_TEXT](text)      # [B, T, 1, D]
        sil = self.silence_token.view(1, 1, 1, -1).to(wt.dtype)
        wt = torch.where(has_text.unsqueeze(-1).unsqueeze(-1), wt, sil)

        if channel_mask is not None:
            mv = channel_mask[:, :, CH_VISION].unsqueeze(-1).unsqueeze(-1)
            ma = channel_mask[:, :, CH_AUDIO].unsqueeze(-1).unsqueeze(-1)
            mw = channel_mask[:, :, CH_TEXT].unsqueeze(-1).unsqueeze(-1)
            vt = torch.where(mv, self.mask_tokens[CH_VISION].view(1, 1, 1, -1).to(vt.dtype), vt)
            at = torch.where(ma, self.mask_tokens[CH_AUDIO].view(1, 1, 1, -1).to(at.dtype), at)
            wt = torch.where(mw, self.mask_tokens[CH_TEXT].view(1, 1, 1, -1).to(wt.dtype), wt)

        toks = torch.cat([vt, at, wt], dim=2)  # [B, T, K, D]
        toks = toks + self.slot_emb.view(1, 1, K, -1).to(toks.dtype)
        x = self.in_drop(toks.view(B, T * K, self.cfg.d_model))

        pos = torch.arange(T * K, device=vision.device)
        tidx = pos // K
        mask = tidx.unsqueeze(0) <= tidx.unsqueeze(1)
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(self._run_blk, blk, x, mask, T, K, use_reentrant=False)
            else:
                x = blk(x, mask, T, K)

        out = self.final_norm(x).view(B, T, K, self.cfg.d_model)
        return out[:, :, :nv], out[:, :, nv : nv + na], out[:, :, nv + na :]
