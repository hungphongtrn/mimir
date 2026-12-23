"""Mimir v3: Mixture-of-Transformers (MoT) Block-Causal Multi-Channel World Model.

Key v3 architecture upgrades (Chameleon + Mixture-of-Transformers):
  1. QK-Norm: per-head RMSNorm on Q and K before scaled dot-product attention
     to eliminate multimodal attention logit instability.
  2. Modality-Specific FFNs (MoT): Block-Causal Self-Attention is shared across
     [V_t, A_t, W_t], while post-attention RMSNorm and SwiGLU FFN (hidden=1024)
     are split per modality (ffn_v, ffn_a, ffn_w).
  3. Vector-only (768-d DINOv2 CLS, 768-d WavLM-base-plus, 768-d RoBERTa-base)
     + 2-layer CausalSubwordLMHead with frozen RoBERTa embeddings (50,265 BPE).
  4. Supports Diffusion-Forcing-style input noise augmentation on observed inputs
     (never on <MASK>, <SILENCE>, or targets).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mimir.model import (
    CH_AUDIO,
    CH_TEXT,
    CH_VISION,
    FlowMatchingHead,
    NUM_CHANNELS,
    TemporalRoPE,
    build_block_causal_mask,
)
from mimir.model_v2 import CausalSubwordLMHead, DetMLPHead


@dataclass
class MimirV3Config:
    latent_dim: int = 768
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_hidden: int = 1024  # per-modality SwiGLU hidden dim
    dropout: float = 0.1
    max_ticks: int = 64
    head_type: str = "det"  # "det" or "flow"
    flow_hidden_dim: int = 512
    flow_layers: int = 3
    use_recon_head: bool = True
    roberta_vocab_size: int = 50265
    lm_layers: int = 2
    lm_heads: int = 4
    lm_max_len: int = 12


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight.to(x.dtype)


class FixedSwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(x1) * x2))


class QKNormBlockCausalAttention(nn.Module):
    """Shared Block-Causal Self-Attention with per-head QK-Norm (Chameleon recipe)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, max_ticks: int = 72):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.rope = TemporalRoPE(self.head_dim, max_ticks=max_ticks)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, S, D = x.shape
        num_ticks = S // NUM_CHANNELS
        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # [B, H, S, Hd]

        # Chameleon QK-Norm per head before RoPE + attention
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rope(q, k, num_ticks)

        if not return_attn:
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=mask.unsqueeze(0).unsqueeze(0),
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
            attn_weights = None
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            out = torch.matmul(self.attn_drop(attn_weights), v)

        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.resid_drop(self.proj(out)), attn_weights


class MoTTransformerBlock(nn.Module):
    """Mixture-of-Transformers block: shared QK-Norm Attention + modality-specific FFNs."""

    def __init__(self, cfg: MimirV3Config):
        super().__init__()
        # Per-modality pre-attention RMSNorm
        self.attn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(NUM_CHANNELS)])
        # Shared Block-Causal QK-Norm Attention across all 3 channels
        self.attn = QKNormBlockCausalAttention(
            cfg.d_model, cfg.n_heads, cfg.dropout, max_ticks=cfg.max_ticks + 8
        )
        # Per-modality post-attention RMSNorm + SwiGLU FFN (ffn_v, ffn_a, ffn_w)
        self.ffn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(NUM_CHANNELS)])
        self.ffns = nn.ModuleList(
            [FixedSwiGLU(cfg.d_model, cfg.ffn_hidden, cfg.dropout) for _ in range(NUM_CHANNELS)]
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: [B, 3T, D]
        B, S, D = x.shape
        T = S // NUM_CHANNELS

        x_3 = x.view(B, T, NUM_CHANNELS, D)
        normed_a = torch.stack(
            [self.attn_norms[c](x_3[:, :, c, :]) for c in range(NUM_CHANNELS)], dim=2
        ).view(B, S, D)

        h, attn = self.attn(normed_a, mask, return_attn=return_attn)
        x = x + h

        x_3 = x.view(B, T, NUM_CHANNELS, D)
        ffn_out = torch.stack(
            [self.ffns[c](self.ffn_norms[c](x_3[:, :, c, :])) for c in range(NUM_CHANNELS)], dim=2
        )
        x = (x_3 + ffn_out).view(B, S, D)
        return x, attn


class MimirV3MoTModel(nn.Module):
    """Mimir v3: QK-Norm + MoT Block-Causal Transformer (vector-only + BPE subword LM)."""

    def __init__(self, cfg: MimirV3Config):
        super().__init__()
        self.cfg = cfg

        self.in_projs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(cfg.latent_dim, cfg.d_model), RMSNorm(cfg.d_model))
                for _ in range(NUM_CHANNELS)
            ]
        )
        self.channel_emb = nn.Parameter(torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02)
        self.silence_token = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([MoTTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(NUM_CHANNELS)])

        if cfg.head_type == "det":
            self.next_heads = nn.ModuleList(
                [DetMLPHead(cfg.d_model, cfg.latent_dim, cfg.dropout) for _ in range(NUM_CHANNELS)]
            )
        elif cfg.head_type == "flow":
            self.next_heads = nn.ModuleList(
                [
                    FlowMatchingHead(
                        cfg.d_model, cfg.latent_dim, hidden_dim=cfg.flow_hidden_dim, n_layers=cfg.flow_layers
                    )
                    for _ in range(NUM_CHANNELS)
                ]
            )
        else:
            raise ValueError(f"Unknown head_type: {cfg.head_type}")

        self.use_recon_head = cfg.use_recon_head
        if cfg.use_recon_head:
            self.recon_heads = nn.ModuleList(
                [DetMLPHead(cfg.d_model, cfg.latent_dim, cfg.dropout) for _ in range(NUM_CHANNELS)]
            )

        self.subword_lm = CausalSubwordLMHead(
            d_model=cfg.d_model,
            emb_dim=cfg.latent_dim,
            vocab_size=cfg.roberta_vocab_size,
            n_layers=cfg.lm_layers,
            n_heads=cfg.lm_heads,
            max_len=cfg.lm_max_len,
            dropout=cfg.dropout,
        )

    def encode_sequence(
        self,
        vision: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        has_text: torch.Tensor,
        channel_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        B, T, _ = vision.shape
        device = vision.device

        v_tok = self.in_projs[CH_VISION](vision)
        a_tok = self.in_projs[CH_AUDIO](audio)
        w_tok = self.in_projs[CH_TEXT](text)

        silence = self.silence_token.view(1, 1, -1).to(w_tok.dtype)
        w_tok = torch.where(has_text.unsqueeze(-1), w_tok, silence)

        tokens = torch.stack([v_tok, a_tok, w_tok], dim=2)
        if channel_mask is not None:
            mask_vecs = self.mask_tokens.view(1, 1, NUM_CHANNELS, -1).to(tokens.dtype)
            tokens = torch.where(channel_mask.unsqueeze(-1), mask_vecs, tokens)

        tokens = tokens + self.channel_emb.view(1, 1, NUM_CHANNELS, -1).to(tokens.dtype)
        x = self.in_drop(tokens.view(B, T * NUM_CHANNELS, self.cfg.d_model))

        attn_mask = build_block_causal_mask(T, device)
        attns: Optional[List[torch.Tensor]] = [] if return_attn else None
        for blk in self.blocks:
            x, a = blk(x, attn_mask, return_attn=return_attn)
            if return_attn and attns is not None and a is not None:
                attns.append(a)

        x_3 = x.view(B, T, NUM_CHANNELS, self.cfg.d_model)
        out = torch.stack(
            [self.final_norms[c](x_3[:, :, c, :]) for c in range(NUM_CHANNELS)], dim=2
        )
        return out, attns
