"""Mimir v4: Pure Shared Dense Block-Causal Multi-Channel Transformer.

Converged Bitter-Lesson architecture (NO modality-specific FFN split):
  - Shared QK-Norm Block-Causal Self-Attention (bidirectional within tick, causal across ticks)
  - Shared SwiGLU FFN across all 3 channels [V, A, W]
  - Lightweight per-modality input projections + learned channel type embeddings
  - MAR-style 3-layer AdaLN Flow-Matching heads on all 3 modalities (V, A, W)
  - 2-layer CausalSubwordLMHead with frozen RoBERTa embeddings (50,265 BPE)
  - Supports gradient checkpointing for 100M+ scaling runs on 12 GB VRAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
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
from mimir.model_v3 import FixedSwiGLU, QKNormBlockCausalAttention, RMSNorm


@dataclass
class MimirV4Config:
    latent_dim: int = 768
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    ffn_hidden: int = 1408
    dropout: float = 0.1
    max_ticks: int = 64
    flow_hidden_dim: int = 512
    flow_layers: int = 3
    use_recon_head: bool = True
    roberta_vocab_size: int = 50265
    lm_layers: int = 2
    lm_heads: int = 4
    lm_max_len: int = 12
    grad_checkpoint: bool = False


class DenseTransformerBlock(nn.Module):
    """Pure shared dense block: RMSNorm -> QK-Norm Block-Causal Attn -> RMSNorm -> Shared SwiGLU."""

    def __init__(self, cfg: MimirV4Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = QKNormBlockCausalAttention(
            cfg.d_model, cfg.n_heads, cfg.dropout, max_ticks=cfg.max_ticks + 8
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = FixedSwiGLU(cfg.d_model, cfg.ffn_hidden, cfg.dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h, attn = self.attn(self.norm1(x), mask, return_attn=return_attn)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, attn


class MimirV4DenseModel(nn.Module):
    """Pure Shared Dense Block-Causal Multi-Channel World Model with Flow-Matching heads."""

    def __init__(self, cfg: MimirV4Config):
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

        self.blocks = nn.ModuleList([DenseTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

        self.next_heads = nn.ModuleList(
            [
                FlowMatchingHead(
                    cfg.d_model,
                    cfg.latent_dim,
                    hidden_dim=cfg.flow_hidden_dim,
                    n_layers=cfg.flow_layers,
                )
                for _ in range(NUM_CHANNELS)
            ]
        )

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

    def _run_block(self, blk: DenseTransformerBlock, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return blk(x, mask, return_attn=False)[0]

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
            if self.cfg.grad_checkpoint and self.training and not return_attn:
                x = checkpoint(self._run_block, blk, x, attn_mask, use_reentrant=False)
            else:
                x, a = blk(x, attn_mask, return_attn=return_attn)
                if return_attn and attns is not None and a is not None:
                    attns.append(a)

        x = self.final_norm(x).view(B, T, NUM_CHANNELS, self.cfg.d_model)
        return x, attns
