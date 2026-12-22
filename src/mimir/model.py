"""Mimir Block-Causal Multi-Channel Transformer architecture.

At each tick t in [0, T-1], three distinct modality tokens [v_t, a_t, w_t]
enter the transformer:
  - Within tick t: bidirectional attention across V, A, W
  - Across ticks:  strictly causal attention (tick t sees ticks <= t)
  - Temporal RoPE: shared tick index t for all three channels in tick t

Supports two prediction head modes:
  - "det":  Deterministic 2-layer MLP per channel
  - "flow": MAR-style tiny 3-layer AdaLN MLP Flow-Matching head per channel
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


NUM_CHANNELS = 3  # 0: Vision (V), 1: Audio (A), 2: Text/Word (W)
CH_VISION = 0
CH_AUDIO = 1
CH_TEXT = 2
CH_NAMES = ("V", "A", "W")


@dataclass
class MimirConfig:
    latent_dim: int = 768
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    max_ticks: int = 64
    head_type: str = "det"  # "det" or "flow"
    flow_hidden_dim: int = 512
    flow_layers: int = 3
    vocab_size: int = 2048  # compact word vocab (includes <PAD>, <SILENCE>, <UNK>)
    use_recon_head: bool = True


def build_block_causal_mask(num_ticks: int, device: torch.device) -> torch.Tensor:
    """Return boolean mask [3T, 3T] where True means ALLOWED to attend.

    Token index is t * 3 + c. Token (t_q, c_q) may attend to (t_k, c_k) iff t_k <= t_q.
    """
    seq_len = num_ticks * NUM_CHANNELS
    pos = torch.arange(seq_len, device=device)
    tick_idx = pos // NUM_CHANNELS  # [3T]
    allowed = tick_idx.unsqueeze(0) <= tick_idx.unsqueeze(1)  # [3T, 3T]
    return allowed


class TemporalRoPE(nn.Module):
    """1D Rotary Position Embedding indexed by tick t (shared across channels in tick t)."""

    def __init__(self, head_dim: int, max_ticks: int = 128, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_ticks).float()
        freqs = torch.outer(t, inv_freq)  # [max_ticks, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_ticks, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, num_ticks: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # q, k: [B, H, 3T, D]
        cos = self.cos_cached[:num_ticks].repeat_interleave(NUM_CHANNELS, dim=0)
        sin = self.sin_cached[:num_ticks].repeat_interleave(NUM_CHANNELS, dim=0)
        cos = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)  # [1, 1, 3T, D]
        sin = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin
        return q_rot, k_rot


class BlockCausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, max_ticks: int = 128):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.rope = TemporalRoPE(self.head_dim, max_ticks=max_ticks)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: [B, 3T, D], mask: [3T, 3T] bool (True = keep)
        B, S, D = x.shape
        num_ticks = S // NUM_CHANNELS

        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [B, H, S, Hd]
        q, k = self.rope(q, k, num_ticks)

        if not return_attn:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask.unsqueeze(0).unsqueeze(0),
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
            attn_weights = None
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, S, S]
            scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            attn_dropped = self.attn_drop(attn_weights)
            out = torch.matmul(attn_dropped, v)

        out = out.transpose(1, 2).contiguous().view(B, S, D)
        out = self.resid_drop(self.proj(out))
        return out, attn_weights


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        hidden = int(d_model * mlp_ratio * 2 / 3)
        hidden = ((hidden + 31) // 32) * 32
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(x1) * x2))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MimirConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = BlockCausalAttention(
            cfg.d_model, cfg.n_heads, cfg.dropout, max_ticks=cfg.max_ticks
        )
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.mlp_ratio, cfg.dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h, attn = self.attn(self.norm1(x), mask, return_attn=return_attn)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, attn


class DeterministicHead(nn.Module):
    """Per-channel 2-layer MLP predicting target latent vector."""

    def __init__(self, d_model: int, latent_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, latent_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [...] in [0, 1]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs * 100.0
        return torch.cat([args.sin(), args.cos()], dim=-1)


class AdaLNBlock(nn.Module):
    """MAR-style tiny residual MLP block with Adaptive LayerNorm conditioning."""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 3 * hidden_dim),
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Zero-init only gate modulation (standard DiT/MAR recipe) so gradients flow cleanly
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class FlowMatchingHead(nn.Module):
    """MAR-style tiny 3-layer AdaLN MLP Flow-Matching head per channel.

    Models conditional distribution p(x_1 | h) via rectified flow:
      x_tau = (1 - tau) * x_0 + tau * x_1,   x_0 ~ N(0, I)
      target velocity u = x_1 - x_0
    """

    def __init__(
        self,
        d_model: int,
        latent_dim: int,
        hidden_dim: int = 512,
        n_layers: int = 3,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.time_emb = SinusoidalTimeEmbedding(128)
        self.time_proj = nn.Sequential(
            nn.Linear(128, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cond_norm = nn.LayerNorm(d_model)
        self.cond_to_h = nn.Linear(d_model, hidden_dim)
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim, d_model) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self, x_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        # x_tau: [..., latent_dim], tau: [...], cond: [..., d_model]
        # Standard MAR/DiT conditioning: combine projected cond + time emb
        c = self.cond_norm(cond) + self.time_proj(self.time_emb(tau).to(cond.dtype))
        h = self.in_proj(x_tau) + self.cond_to_h(c)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_proj(self.out_norm(h))

    @torch.inference_mode()
    def sample(
        self,
        cond: torch.Tensor,
        num_steps: int = 16,
        noise: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Integrate the learned velocity field from tau=0 to tau=1 using midpoint/Euler."""
        shape = (*cond.shape[:-1], self.latent_dim)
        if noise is None:
            x = torch.randn(shape, device=cond.device, dtype=cond.dtype) * temperature
        else:
            x = noise.to(device=cond.device, dtype=cond.dtype) * temperature
        dt = 1.0 / num_steps
        for step in range(num_steps):
            tau = torch.full(
                cond.shape[:-1], step * dt, device=cond.device, dtype=cond.dtype
            )
            v1 = self.forward(x, tau, cond)
            if num_steps >= 8:
                # 2nd-order midpoint (Heun-like) for sharper trajectories
                tau_mid = tau + 0.5 * dt
                x_mid = x + 0.5 * dt * v1
                v_mid = self.forward(x_mid, tau_mid, cond)
                x = x + dt * v_mid
            else:
                x = x + dt * v1
        return x


class MimirModel(nn.Module):
    """Block-Causal Multi-Channel World Model."""

    def __init__(self, cfg: MimirConfig):
        super().__init__()
        self.cfg = cfg

        # Per-channel input projections (do NOT pool across modalities!)
        self.in_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(cfg.latent_dim, cfg.d_model),
                    nn.LayerNorm(cfg.d_model),
                )
                for _ in range(NUM_CHANNELS)
            ]
        )

        # Learned channel embeddings [V, A, W]
        self.channel_emb = nn.Parameter(
            torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02
        )
        # Learned [MASK] vector per channel in d_model space
        self.mask_tokens = nn.Parameter(
            torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02
        )
        # Learned [SILENCE] vector for text ticks with no words (in d_model space)
        self.silence_token = nn.Parameter(torch.randn(cfg.d_model) * 0.02)

        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # Next-tick prediction heads (one per channel)
        if cfg.head_type == "det":
            self.next_heads = nn.ModuleList(
                [
                    DeterministicHead(cfg.d_model, cfg.latent_dim, cfg.dropout)
                    for _ in range(NUM_CHANNELS)
                ]
            )
        elif cfg.head_type == "flow":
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
        else:
            raise ValueError(f"Unknown head_type: {cfg.head_type}")

        # Masked current-tick reconstruction heads (always lightweight deterministic MLP)
        self.use_recon_head = cfg.use_recon_head
        if cfg.use_recon_head:
            self.recon_heads = nn.ModuleList(
                [
                    DeterministicHead(cfg.d_model, cfg.latent_dim, cfg.dropout)
                    for _ in range(NUM_CHANNELS)
                ]
            )

        # Lightweight text decoding head predicting next-tick primary word ID + bag-of-words
        self.text_decode_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.vocab_size),
        )

    def encode_sequence(
        self,
        vision: torch.Tensor,      # [B, T, 768]
        audio: torch.Tensor,       # [B, T, 768]
        text: torch.Tensor,        # [B, T, 768]
        has_text: torch.Tensor,    # [B, T] bool
        channel_mask: Optional[torch.Tensor] = None,  # [B, T, 3] bool (True = MASKED)
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Run the Block-Causal Multi-Channel Transformer.

        Returns:
          h: [B, T, 3, d_model]
          attns: optional list of [B, H, 3T, 3T] per layer
        """
        B, T, _ = vision.shape
        device = vision.device

        v_tok = self.in_projs[CH_VISION](vision)
        a_tok = self.in_projs[CH_AUDIO](audio)
        w_tok = self.in_projs[CH_TEXT](text)

        # Replace empty text ticks with learned [SILENCE] token
        silence = self.silence_token.view(1, 1, -1).to(w_tok.dtype)
        w_tok = torch.where(has_text.unsqueeze(-1), w_tok, silence)

        tokens = torch.stack([v_tok, a_tok, w_tok], dim=2)  # [B, T, 3, d_model]

        # Apply stochastic / evaluation channel mask
        if channel_mask is not None:
            mask_vecs = self.mask_tokens.view(1, 1, NUM_CHANNELS, -1).to(tokens.dtype)
            tokens = torch.where(channel_mask.unsqueeze(-1), mask_vecs, tokens)

        # Add channel embeddings
        tokens = tokens + self.channel_emb.view(1, 1, NUM_CHANNELS, -1).to(tokens.dtype)
        x = self.in_drop(tokens.view(B, T * NUM_CHANNELS, self.cfg.d_model))

        attn_mask = build_block_causal_mask(T, device)
        attns: Optional[List[torch.Tensor]] = [] if return_attn else None
        for blk in self.blocks:
            x, a = blk(x, attn_mask, return_attn=return_attn)
            if return_attn and attns is not None and a is not None:
                attns.append(a)

        x = self.final_norm(x).view(B, T, NUM_CHANNELS, self.cfg.d_model)
        return x, attns

    def decode_text_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Predict next-tick text vocabulary logits from h[:, :, CH_TEXT]."""
        return self.text_decode_head(h[:, :, CH_TEXT, :])
