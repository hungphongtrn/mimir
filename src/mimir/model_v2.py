"""Mimir v2: Scaled Block-Causal Multi-Channel World Model with Decoder-Bridge Heads.

Key v2 upgrades over v1:
  - Backbone scaled from (6L, d=384, 6H) -> (8L, d=512, 8H)
  - Separate modality input dims: V=768 (RAE DINOv2), A=1024 (WavLM-Large L6), W=768 (RoBERTa-base)
  - VisionGrid4Head:  h_t^V -> [16, 768]  (paired with Grid4To16Upsampler -> frozen AutoencoderRAE)
  - AudioFramesHead:  h_t^A -> [25, 1024] (50 Hz WavLM-Large L6 -> frozen kNN-VC HiFi-GAN)
  - CausalSubwordLMHead: 2-layer causal subword LM head conditioned on h_t^W with frozen RoBERTa embeddings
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
    CH_NAMES,
    CH_TEXT,
    CH_VISION,
    FlowMatchingHead,
    NUM_CHANNELS,
    SwiGLU,
    TemporalRoPE,
    build_block_causal_mask,
)


@dataclass
class MimirV2Config:
    vision_dim: int = 768
    audio_dim: int = 1024
    text_dim: int = 768
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    max_ticks: int = 40
    head_type: str = "det"  # "det" or "flow"
    flow_hidden_dim: int = 512
    flow_layers: int = 3
    use_recon_head: bool = True
    # Subword LM head config (uses RoBERTa vocab size 50265)
    roberta_vocab_size: int = 50265
    lm_layers: int = 2
    lm_heads: int = 4
    lm_max_len: int = 14  # <BOS> + up to 12 subwords + <EOS>
    use_bridge_heads: bool = True


class V2BlockCausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, max_ticks: int = 64):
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
        self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, S, D = x.shape
        num_ticks = S // NUM_CHANNELS
        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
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


class V2TransformerBlock(nn.Module):
    def __init__(self, cfg: MimirV2Config):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = V2BlockCausalAttention(
            cfg.d_model, cfg.n_heads, cfg.dropout, max_ticks=cfg.max_ticks + 8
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


class DetMLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim * 2, out_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class VisionGrid4Head(nn.Module):
    """Predict next-tick 4x4=16 spatial DINOv2 patch grid [..., 16, 768] from h_t^V."""

    def __init__(self, d_model: int, latent_dim: int = 768, dropout: float = 0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(16, d_model) * 0.02)
        self.cond_proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, latent_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [N, d_model] -> [N, 16, 768]
        x = self.cond_proj(h).unsqueeze(1) + self.pos.unsqueeze(0)
        return self.mlp(x)


class AudioFramesHead(nn.Module):
    """Predict next-tick 25x1024 WavLM-Large layer-6 frames (50 Hz, 0.5s) from h_t^A."""

    def __init__(self, d_model: int, audio_dim: int = 1024, n_frames: int = 25, dropout: float = 0.1):
        super().__init__()
        self.n_frames = n_frames
        self.pos = nn.Parameter(torch.randn(n_frames, d_model) * 0.02)
        self.cond_proj = nn.Linear(d_model, d_model)
        # Lightweight 1D temporal refinement conv so 50 Hz frames transition smoothly!
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, audio_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [N, d_model] -> [N, 25, 1024]
        x = self.cond_proj(h).unsqueeze(1) + self.pos.unsqueeze(0)  # [N, 25, d_model]
        xt = self.temporal_conv(x.transpose(1, 2)).transpose(1, 2)
        return self.out(x + xt)


class CausalSubwordLMHead(nn.Module):
    """Lightweight 2-layer causal subword LM head conditioned on h_t^W.

    Uses a frozen RoBERTa-base token embedding table [50265, 768] as both input
    and tied output projection so open-vocabulary decoding adds minimal trainable params.
    """

    def __init__(
        self,
        d_model: int,
        emb_dim: int = 768,
        vocab_size: int = 50265,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 14,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.vocab_size = vocab_size
        self.max_len = max_len

        # Frozen RoBERTa embeddings (loaded from roberta-base once via set_embeddings)
        self.register_buffer(
            "tok_emb", torch.zeros(vocab_size, emb_dim), persistent=True
        )
        self.emb_in_proj = nn.Linear(emb_dim, d_model)
        self.cond_proj = nn.Linear(d_model, d_model)
        self.pos_emb = nn.Parameter(torch.randn(max_len + 1, d_model) * 0.02)
        self.sil_head = nn.Linear(d_model, 2)  # [is_active_logit, is_silence_logit]

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, emb_dim)
        self.out_bias = nn.Parameter(torch.zeros(vocab_size))

    def load_roberta_embeddings(self, weight: torch.Tensor):
        with torch.no_grad():
            self.tok_emb.copy_(weight.detach().float()[: self.vocab_size])

    def _logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        z = self.out_proj(self.out_norm(h)).to(self.tok_emb.dtype)
        return F.linear(z, self.tok_emb, self.out_bias.to(self.tok_emb.dtype))

    def forward(
        self, cond: torch.Tensor, target_ids: torch.Tensor, bos_id: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced forward pass over active-speech ticks.

        cond:       [N, d_model]
        target_ids: [N, L] long (padded with pad_id=1, ends with eos_id=2)
        Returns:
          logits:    [N, L, vocab_size]
          sil_logit: [N, 2]
        """
        N, L = target_ids.shape
        bos = torch.full((N, 1), bos_id, dtype=torch.long, device=target_ids.device)
        inp_ids = torch.cat([bos, target_ids[:, :-1]], dim=1)  # [N, L]

        tok_vecs = self.emb_in_proj(
            F.embedding(inp_ids, self.tok_emb).to(cond.dtype)
        )  # [N, L, d_model]
        # Prepend conditioning token h_t^W at position 0
        prefix = self.cond_proj(cond).unsqueeze(1)  # [N, 1, d_model]
        seq = torch.cat([prefix, tok_vecs], dim=1)  # [N, L+1, d_model]
        seq = seq + self.pos_emb[: L + 1].unsqueeze(0).to(seq.dtype)

        S = L + 1
        causal_mask = torch.triu(
            torch.ones(S, S, dtype=torch.bool, device=seq.device), diagonal=1
        )
        out = self.decoder(seq, mask=causal_mask)  # [N, L+1, d_model]
        # Use outputs at positions 1..L to predict target_ids[0..L-1]
        logits = self._logits_from_hidden(out[:, 1:, :])
        sil_logit = self.sil_head(cond)
        return logits, sil_logit

    @torch.inference_mode()
    def generate(
        self,
        cond: torch.Tensor,
        max_new_tokens: int = 8,
        bos_id: int = 0,
        eos_id: int = 2,
        temperature: float = 0.0,
    ) -> Tuple[List[List[int]], torch.Tensor]:
        """Greedy (or low-temp) open-vocab subword decoding for a batch of ticks."""
        N = cond.shape[0]
        sil_probs = F.softmax(self.sil_head(cond).float(), dim=-1)[:, 1]  # prob of silence
        prefix = self.cond_proj(cond).unsqueeze(1)  # [N, 1, d_model]
        cur_ids = torch.full((N, 1), bos_id, dtype=torch.long, device=cond.device)
        finished = torch.zeros(N, dtype=torch.bool, device=cond.device)
        gen_tokens: List[List[int]] = [[] for _ in range(N)]

        for _ in range(max_new_tokens):
            tok_vecs = self.emb_in_proj(
                F.embedding(cur_ids, self.tok_emb).to(cond.dtype)
            )
            seq = torch.cat([prefix, tok_vecs], dim=1)
            S = seq.shape[1]
            seq = seq + self.pos_emb[:S].unsqueeze(0).to(seq.dtype)
            causal_mask = torch.triu(
                torch.ones(S, S, dtype=torch.bool, device=seq.device), diagonal=1
            )
            out = self.decoder(seq, mask=causal_mask)
            last_logits = self._logits_from_hidden(out[:, -1:, :]).squeeze(1).float()
            # Suppress PAD(1) and BOS(0)
            last_logits[:, 0] = -1e9
            last_logits[:, 1] = -1e9
            if temperature <= 0.0:
                next_tok = last_logits.argmax(dim=-1)
            else:
                probs = F.softmax(last_logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, 1).squeeze(-1)

            for i in range(N):
                tid = int(next_tok[i].item())
                if not finished[i]:
                    if tid == eos_id:
                        finished[i] = True
                    else:
                        gen_tokens[i].append(tid)
            if finished.all():
                break
            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)

        return gen_tokens, sil_probs.cpu()


class Grid4To16Upsampler(nn.Module):
    """Lightweight 2D Conv/ResNet upsampler: [B, 768, 4, 4] -> [B, 768, 16, 16].

    Trained against exact AutoencoderRAE latents so any predicted 4x4 grid
    decodes cleanly through frozen AutoencoderRAE into a 256x256 RGB image.
    """

    def __init__(self, channels: int = 768, hidden: int = 512):
        super().__init__()
        self.in_conv = nn.Conv2d(channels, hidden, kernel_size=3, padding=1)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=3, padding=1),
        )

    def forward(self, z4: torch.Tensor) -> torch.Tensor:
        # z4: [B, 768, 4, 4]
        base = F.interpolate(z4, size=(16, 16), mode="bilinear", align_corners=False)
        h = F.gelu(self.in_conv(z4))
        h = self.up1(h)
        delta = self.up2(h)
        return base + delta


class MimirV2Model(nn.Module):
    """Scaled Block-Causal Multi-Channel World Model with Decoder-Bridge Heads."""

    def __init__(self, cfg: MimirV2Config):
        super().__init__()
        self.cfg = cfg
        in_dims = [cfg.vision_dim, cfg.audio_dim, cfg.text_dim]
        self.in_dims = in_dims

        self.in_projs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d, cfg.d_model), nn.LayerNorm(cfg.d_model))
                for d in in_dims
            ]
        )
        self.channel_emb = nn.Parameter(torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(NUM_CHANNELS, cfg.d_model) * 0.02)
        self.silence_token = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([V2TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # Next-tick pooled latent heads (det or MAR-style flow-matching)
        if cfg.head_type == "det":
            self.next_heads = nn.ModuleList(
                [DetMLPHead(cfg.d_model, d, cfg.dropout) for d in in_dims]
            )
        elif cfg.head_type == "flow":
            self.next_heads = nn.ModuleList(
                [
                    FlowMatchingHead(
                        cfg.d_model, d, hidden_dim=cfg.flow_hidden_dim, n_layers=cfg.flow_layers
                    )
                    for d in in_dims
                ]
            )
        else:
            raise ValueError(f"Unknown head_type: {cfg.head_type}")

        # Masked current-tick cross-modal reconstruction heads
        self.use_recon_head = cfg.use_recon_head
        if cfg.use_recon_head:
            self.recon_heads = nn.ModuleList(
                [DetMLPHead(cfg.d_model, d, cfg.dropout) for d in in_dims]
            )

        # Decoder-bridge heads (trained in latent space!)
        self.use_bridge_heads = cfg.use_bridge_heads
        if cfg.use_bridge_heads:
            self.vision_grid4_head = VisionGrid4Head(cfg.d_model, cfg.vision_dim, cfg.dropout)
            self.audio_frames_head = AudioFramesHead(cfg.d_model, cfg.audio_dim, 25, cfg.dropout)

        # Open-vocab 2-layer causal subword LM head conditioned on h_t^W
        self.subword_lm = CausalSubwordLMHead(
            d_model=cfg.d_model,
            emb_dim=cfg.text_dim,
            vocab_size=cfg.roberta_vocab_size,
            n_layers=cfg.lm_layers,
            n_heads=cfg.lm_heads,
            max_len=cfg.lm_max_len,
            dropout=cfg.dropout,
        )

    def encode_sequence(
        self,
        vision: torch.Tensor,      # [B, T, 768]
        audio: torch.Tensor,       # [B, T, 1024]
        text: torch.Tensor,        # [B, T, 768]
        has_text: torch.Tensor,    # [B, T] bool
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

        x = self.final_norm(x).view(B, T, NUM_CHANNELS, self.cfg.d_model)
        return x, attns
