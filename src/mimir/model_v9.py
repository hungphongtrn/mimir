"""Mimir v9: Overclocked Continuous Multimodal World Model.

Core idea:
  - Keep the synchronized 2 Hz (0.5s) internal clock for cross-modal alignment.
  - Inside each 0.5s tick t, Vision (4V) and Audio (4A) stay fixed-rate continuous
    vectors (DINOv2 2x2 + WavLM 125ms), while Text (W) "overclocks" autoregressively
    N_t times through the FULL shared Transformer backbone:

        Tick t: [V0 V1 V2 V3 | A0 A1 A2 A3 | <BOT> e(w_1) ... e(w_{N_t})]

  - Every token in tick t shares the exact same wall-clock timestamp t in 1D Temporal
    RoPE, plus a learned within-tick slot / sub-position embedding.
  - Attention mask (100% KV-cache compatible):
      * Sensory tokens (V, A) at tick t attend to all tokens with tick < t
        plus all sensory tokens (V, A) at tick t (block-causal).
      * Overclocked text tokens (<BOT>, w_1..w_{N_t}) at tick t attend to all tokens
        with tick < t, all sensory tokens (V, A) at tick t, and text tokens at tick t
        with sub-index <= k (strictly causal).
  - Unified Next-Vector Prediction + Exact RoBERTa Decoding:
      * V, A, and W all use MAR-style AdaLN Flow-Matching heads predicting the next
        continuous 768-d vector (for W: normalized frozen roberta-base word_embeddings,
        including </s> as <EOT>).
      * A lightweight tied RoBERTa projection (proj(h) @ E_roberta.T) decodes the
        exact discrete BPE token / <EOT>, enabling the exact loop at inference:
            h_k -> flow/lm -> vector -> decode -> token -> e(token) -> back to Mimir
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION, FlowMatchingHead
from mimir.model_v3 import FixedSwiGLU, RMSNorm

ROBERTA_BOS_ID = 0
ROBERTA_PAD_ID = 1
ROBERTA_EOT_ID = 2  # </s> acts as End-Of-Tick (<EOT>)


@dataclass
class OverclockConfig:
    n_v: int = 4
    n_a: int = 4
    latent_dim: int = 768
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    ffn_hidden: int = 1408
    flow_hidden_dim: int = 512
    flow_layers: int = 3
    dropout: float = 0.1
    max_ticks: int = 64
    max_w_per_tick: int = 12
    vocab_size: int = 50265
    grad_checkpoint: bool = False


class VariableTemporalRoPE(nn.Module):
    """1D Temporal RoPE indexed by arbitrary per-token tick_ids [B, S]."""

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

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, tick_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # tick_ids: [B, S] long -> cos/sin: [B, 1, S, head_dim]
        cos = self.cos_cached[tick_ids].unsqueeze(1).to(q.dtype)
        sin = self.sin_cached[tick_ids].unsqueeze(1).to(q.dtype)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin


class OverclockTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden: int,
        dropout: float = 0.1,
        max_ticks: int = 80,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.rope = VariableTemporalRoPE(self.head_dim, max_ticks=max_ticks)
        self.norm2 = RMSNorm(d_model)
        self.mlp = FixedSwiGLU(d_model, ffn_hidden, dropout)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor, tick_ids: torch.Tensor
    ) -> torch.Tensor:
        # x: [B, S, D], attn_mask: [B, 1, S, S] bool (True=allowed), tick_ids: [B, S]
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rope(q, k, tick_ids)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


def build_overclock_attn_mask(
    tick_ids: torch.Tensor,
    is_text: torch.Tensor,
    sub_pos: torch.Tensor,
    valid_tok: torch.Tensor,
) -> torch.Tensor:
    """Build [B, 1, S, S] bool mask (True = query may attend to key).

    Rules:
      - Past ticks (t_k < t_q): always allowed (if key is valid).
      - Same tick (t_k == t_q):
          * Sensory query (V/A): attends to sensory keys (V/A) only.
          * Text query (sub_pos k_q): attends to sensory keys (V/A) + text keys with k_k <= k_q.
      - Padded queries attend to themselves so SDPA never produces NaNs on padded rows.
    """
    t_q = tick_ids.unsqueeze(2)  # [B, S, 1]
    t_k = tick_ids.unsqueeze(1)  # [B, 1, S]
    past = t_k < t_q
    same_tick = t_k == t_q

    k_is_sensory = (~is_text).unsqueeze(1)  # [B, 1, S]
    q_is_text = is_text.unsqueeze(2)       # [B, S, 1]
    causal_w = sub_pos.unsqueeze(1) <= sub_pos.unsqueeze(2)  # [B, S, S]

    same_allowed = same_tick & (k_is_sensory | (q_is_text & causal_w))
    allowed = (past | same_allowed) & valid_tok.unsqueeze(1)

    # Guarantee at least self-attention on padded query rows to prevent NaN in softmax
    eye = torch.eye(tick_ids.shape[1], dtype=torch.bool, device=tick_ids.device).unsqueeze(0)
    allowed = allowed | (~valid_tok.unsqueeze(2) & eye)
    return allowed.unsqueeze(1)  # [B, 1, S, S]


class MimirV9Overclock(nn.Module):
    """Unified Continuous Next-Vector Prediction with Overclocked RoBERTa-Vector AR Text."""

    def __init__(self, cfg: OverclockConfig):
        super().__init__()
        self.cfg = cfg
        self.n_sensory = cfg.n_v + cfg.n_a

        # Per-modality continuous 768-d input projections
        self.in_projs = nn.ModuleList(
            [nn.Sequential(nn.Linear(cfg.latent_dim, cfg.d_model), RMSNorm(cfg.d_model)) for _ in range(3)]
        )
        # Sensory within-tick slot embeddings (4V + 4A)
        self.sensory_slot_emb = nn.Parameter(torch.randn(self.n_sensory, cfg.d_model) * 0.02)
        # Overclocked text within-tick sub-position embeddings: 0=<BOT>, 1..max_w_per_tick
        self.w_subpos_emb = nn.Parameter(torch.randn(cfg.max_w_per_tick + 2, cfg.d_model) * 0.02)
        # Learned <BOT> (Begin-of-Tick text trigger) and modality mask tokens
        self.bot_token = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(3, cfg.d_model) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout)

        # Pure Shared Dense Backbone
        self.blocks = nn.ModuleList(
            [
                OverclockTransformerBlock(
                    cfg.d_model, cfg.n_heads, cfg.ffn_hidden, cfg.dropout, cfg.max_ticks + 8
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # Unified MAR Flow-Matching heads for ALL 3 modalities (V, A, W)
        self.next_heads = nn.ModuleList(
            [
                FlowMatchingHead(cfg.d_model, cfg.latent_dim, cfg.flow_hidden_dim, cfg.flow_layers)
                for _ in range(3)
            ]
        )

        # Tied RoBERTa-embedding projection for exact discrete decoding (vector -> token)
        self.lm_proj = nn.Sequential(RMSNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.latent_dim, bias=False))
        self.lm_bias = nn.Parameter(torch.zeros(cfg.vocab_size))

        # Frozen RoBERTa word embedding table + normalization stats (for Flow-Matching on W!)
        self.register_buffer("tok_emb", torch.zeros(cfg.vocab_size, cfg.latent_dim))
        self.register_buffer("tok_emb_mean", torch.zeros(cfg.latent_dim))
        self.register_buffer("tok_emb_std", torch.ones(cfg.latent_dim))

    @torch.no_grad()
    def load_roberta_embeddings(self, weight: torch.Tensor):
        """Load frozen roberta-base word_embeddings [50265, 768] and compute normalization stats."""
        w = weight.detach().float()
        self.tok_emb.copy_(w)
        self.tok_emb_mean.copy_(w.mean(dim=0))
        self.tok_emb_std.copy_(w.std(dim=0, unbiased=False).clamp(min=1e-4))

    def norm_tok_emb(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up normalized 768-d RoBERTa word vectors (~N(0, 1)) for given BPE token IDs."""
        raw = F.embedding(token_ids, self.tok_emb)
        return (raw - self.tok_emb_mean) / self.tok_emb_std

    def decode_lm_logits(self, h_w: torch.Tensor) -> torch.Tensor:
        """Compute exact BPE logits [..., vocab_size] via tied frozen RoBERTa embeddings."""
        proj = self.lm_proj(h_w)
        return F.linear(proj, self.tok_emb.to(proj.dtype), self.lm_bias.to(proj.dtype))

    @torch.no_grad()
    def nearest_roberta_tokens(self, norm_vecs: torch.Tensor) -> torch.Tensor:
        """Snap predicted normalized 768-d vectors to nearest RoBERTa BPE token IDs (cosine)."""
        raw = norm_vecs.float() * self.tok_emb_std + self.tok_emb_mean
        raw_n = F.normalize(raw, dim=-1)
        tab_n = F.normalize(self.tok_emb.float(), dim=-1)
        return (raw_n @ tab_n.t()).argmax(dim=-1)

    def _run_blk(self, blk, x, attn_mask, tick_ids):
        return blk(x, attn_mask, tick_ids)

    def forward_packed(
        self,
        feat_vecs: torch.Tensor,     # [B, S, 768] continuous vectors (V, A, or normalized RoBERTa W)
        mod_type: torch.Tensor,      # [B, S] long: 0=V, 1=A, 2=W
        slot_ids: torch.Tensor,      # [B, S] long: 0..7 for sensory, 0..max_w for text
        is_bot: torch.Tensor,        # [B, S] bool: True for <BOT> tokens
        is_masked: torch.Tensor,     # [B, S] bool: True if modality is missing/dropped
        tick_ids: torch.Tensor,      # [B, S] long: 0..T-1
        valid_tok: torch.Tensor,     # [B, S] bool: True for non-pad tokens
    ) -> torch.Tensor:
        """Encode variable-length packed overclocked sequences -> hidden states [B, S, d_model]."""
        B, S, _ = feat_vecs.shape
        D = self.cfg.d_model
        is_v = mod_type == CH_VISION
        is_a = mod_type == CH_AUDIO
        is_w = mod_type == CH_TEXT

        # Project each modality with its own input projection
        x = torch.zeros(B, S, D, device=feat_vecs.device, dtype=self.in_projs[0][0].weight.dtype)
        v_proj = self.in_projs[CH_VISION](feat_vecs)
        a_proj = self.in_projs[CH_AUDIO](feat_vecs)
        w_proj = self.in_projs[CH_TEXT](feat_vecs)
        x = torch.where(is_v.unsqueeze(-1), v_proj.to(x.dtype), x)
        x = torch.where(is_a.unsqueeze(-1), a_proj.to(x.dtype), x)
        x = torch.where(is_w.unsqueeze(-1), w_proj.to(x.dtype), x)

        # Replace <BOT> positions with learned bot_token
        x = torch.where(is_bot.unsqueeze(-1), self.bot_token.view(1, 1, D).to(x.dtype), x)

        # Replace missing / dropped modality tokens with learned mask_tokens
        if is_masked.any():
            m_tok = self.mask_tokens[mod_type.clamp(0, 2)].to(x.dtype)
            x = torch.where((is_masked & ~is_bot).unsqueeze(-1), m_tok, x)

        # Add within-tick slot embeddings (sensory) or overclock sub-position embeddings (text)
        sens_emb = self.sensory_slot_emb[slot_ids.clamp(0, self.n_sensory - 1)].to(x.dtype)
        w_emb = self.w_subpos_emb[slot_ids.clamp(0, self.cfg.max_w_per_tick + 1)].to(x.dtype)
        x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
        x = self.in_drop(x)

        attn_mask = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(self._run_blk, blk, x, attn_mask, tick_ids, use_reentrant=False)
            else:
                x = blk(x, attn_mask, tick_ids)

        return self.final_norm(x)

    @torch.no_grad()
    def generate_tick_text(
        self,
        prefix_vecs: torch.Tensor,    # [1, S0, 768] context ending with [V_t, A_t, <BOT>]
        prefix_mod: torch.Tensor,     # [1, S0]
        prefix_slot: torch.Tensor,    # [1, S0]
        prefix_is_bot: torch.Tensor,  # [1, S0]
        prefix_masked: torch.Tensor,  # [1, S0]
        prefix_tick: torch.Tensor,    # [1, S0]
        current_tick: int,
        mode: str = "flow",           # "flow" (Flow->snap->token->re-embed) or "lm" (tied LM->re-embed)
        max_tokens: int = 12,
        flow_steps: int = 16,
        temperature: float = 0.8,
    ) -> List[int]:
        """Overclocked autoregressive text generation inside a single 0.5s tick.

        Implements the exact loop:
          h_k -> flow_head/lm_head -> vector -> decode -> token -> e_norm(token) -> back to Mimir -> repeat
        """
        device = prefix_vecs.device
        vecs = prefix_vecs.clone()
        mod = prefix_mod.clone()
        slot = prefix_slot.clone()
        is_bot = prefix_is_bot.clone()
        masked = prefix_masked.clone()
        tick = prefix_tick.clone()

        generated: List[int] = []
        for k in range(1, max_tokens + 1):
            valid = torch.ones_like(mod, dtype=torch.bool)
            h = self.forward_packed(vecs, mod, slot, is_bot, masked, tick, valid)
            h_last = h[:, -1, :]  # [1, D]

            if mode == "flow":
                pred_vec = self.next_heads[CH_TEXT].sample(h_last, num_steps=flow_steps)  # [1, 768]
                tok_id = int(self.nearest_roberta_tokens(pred_vec).item())
            else:
                logits = self.decode_lm_logits(h_last)[0]  # [V]
                if temperature <= 0.0:
                    tok_id = int(logits.argmax().item())
                else:
                    probs = F.softmax(logits / temperature, dim=-1)
                    tok_id = int(torch.multinomial(probs, 1).item())

            if tok_id == ROBERTA_EOT_ID:
                break
            generated.append(tok_id)

            # Re-embed discrete token -> normalized RoBERTa 768-d vector -> feed back to Mimir!
            next_vec = self.norm_tok_emb(torch.tensor([[tok_id]], device=device))  # [1, 1, 768]
            vecs = torch.cat([vecs, next_vec], dim=1)
            mod = torch.cat([mod, torch.tensor([[CH_TEXT]], device=device)], dim=1)
            slot = torch.cat([slot, torch.tensor([[k]], device=device)], dim=1)
            is_bot = torch.cat([is_bot, torch.tensor([[False]], device=device)], dim=1)
            masked = torch.cat([masked, torch.tensor([[False]], device=device)], dim=1)
            tick = torch.cat([tick, torch.tensor([[current_tick]], device=device)], dim=1)

        return generated
