"""Mimir v10 Pretrained-LLM Backbone Wrapper (Controlled Showdown: From-Scratch vs LLM-Init).

Wraps a pretrained HuggingFace CausalLM (e.g., HuggingFaceTB/SmolLM2-135M) with the
exact Mimir v10 2 Hz Overclocked Continuous Next-Vector Prediction interface:
  - Vision (4V, 768-d DINOv2) & Audio (4A, 768-d WavLM) enter via lightweight
    in_projs + within-tick sensory_slot_emb.
  - Text (W) uses the pretrained LLM's own token embeddings + tied lm_head.
  - All 3 modalities pass through the shared LLM Transformer layers with Mimir's
    exact 2 Hz block-causal overclock attention mask (4D additive mask).
  - Unified MAR Flow-Matching heads predict next continuous vectors for V (768-d),
    A (768-d), and W (normalized LLM embedding dim).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION, FlowMatchingHead
from mimir.model_v3 import RMSNorm
from mimir.model_v9 import build_overclock_attn_mask
from mimir.sensory_reverse_moe import SensoryReverseMoE


class MimirV10LLMBackbone(nn.Module):
    """Pretrained CausalLM backbone adapted for Mimir v10 2 Hz Flow-Matching + AR Text."""

    def __init__(
        self,
        hf_model_name: str = "HuggingFaceTB/SmolLM2-135M",
        n_v: int = 4,
        n_a: int = 4,
        latent_dim: int = 768,
        flow_hidden_dim: int = 640,
        flow_layers: int = 3,
        max_w_per_tick: int = 12,
        dropout: float = 0.05,
        grad_checkpoint: bool = False,
        use_reverse_moe: bool = False,
        moe_l12_drop_p: float = 0.20,
    ):
        super().__init__()
        self.hf_model_name = hf_model_name
        self.n_v = n_v
        self.n_a = n_a
        self.n_sensory = n_v + n_a
        self.latent_dim = latent_dim
        self.max_w_per_tick = max_w_per_tick
        self.use_reverse_moe = use_reverse_moe
        self.last_moe_stats: dict = {}

        # Load pretrained CausalLM in fp32 (autocast handles bf16 cleanly during training)
        self.llm = AutoModelForCausalLM.from_pretrained(hf_model_name, dtype=torch.float32)
        if grad_checkpoint:
            self.llm.gradient_checkpointing_enable()

        self.d_model = int(self.llm.config.hidden_size)
        self.vocab_size = int(self.llm.config.vocab_size)

        # Sensory input projections (V=0, A=1) -> LLM hidden space
        self.in_projs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(latent_dim, self.d_model), RMSNorm(self.d_model)),
                nn.Sequential(nn.Linear(latent_dim, self.d_model), RMSNorm(self.d_model)),
            ]
        )
        # Small-scale init so step-0 LLM text representation isn't disrupted
        self.sensory_slot_emb = nn.Parameter(torch.randn(self.n_sensory, self.d_model) * 0.02)
        self.w_subpos_emb = nn.Parameter(torch.zeros(max_w_per_tick + 2, self.d_model))
        self.bot_token = nn.Parameter(torch.randn(self.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(3, self.d_model) * 0.02)
        self.in_drop = nn.Dropout(dropout)

        # Unified MAR Flow-Matching heads: V (768-d), A (768-d), W (d_model-d)
        self.next_heads = nn.ModuleList(
            [
                FlowMatchingHead(self.d_model, latent_dim, flow_hidden_dim, flow_layers),
                FlowMatchingHead(self.d_model, latent_dim, flow_hidden_dim, flow_layers),
                FlowMatchingHead(self.d_model, self.d_model, flow_hidden_dim, flow_layers),
            ]
        )

        # Frozen snapshot of pretrained LLM word embedding stats for W Flow-Matching targets
        w_init = self.llm.get_input_embeddings().weight.detach().float()
        self.register_buffer("w_emb_mean", w_init.mean(dim=0))
        self.register_buffer("w_emb_std", w_init.std(dim=0, unbiased=False).clamp(min=1e-4))

        # Optional v11 Sensory Reverse-MoE (zero-init grafted onto pretrained L12 in_projs)
        if self.use_reverse_moe:
            self.vision_moe = SensoryReverseMoE(in_dim=latent_dim, out_dim=self.d_model, l12_drop_p=moe_l12_drop_p)
            self.audio_moe = SensoryReverseMoE(in_dim=latent_dim, out_dim=self.d_model, l12_drop_p=moe_l12_drop_p)
            # Layer-conditioned Prosodic Flow head predicting next-tick L3(t+1) and L6(t+1) from Layer 32
            self.prosody_flow_head = FlowMatchingHead(self.d_model, latent_dim, flow_hidden_dim, flow_layers)
            self.prosody_layer_emb = nn.Embedding(2, self.d_model)
        else:
            self.vision_moe = None
            self.audio_moe = None
            self.prosody_flow_head = None
            self.prosody_layer_emb = None

    def norm_tok_emb(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up normalized LLM word vectors (~N(0, 1)) for W Flow-Matching targets."""
        raw = self.llm.get_input_embeddings()(token_ids).detach()
        return (raw - self.w_emb_mean.to(raw.dtype)) / self.w_emb_std.to(raw.dtype)

    def decode_lm_logits(self, h_w: torch.Tensor) -> torch.Tensor:
        """Decode discrete token logits via the pretrained LLM's own lm_head."""
        return self.llm.lm_head(h_w)

    def set_backbone_trainable(self, trainable: bool):
        """Freeze or unfreeze the pretrained LLM backbone (Stage A warmup vs Stage B joint)."""
        for p in self.llm.parameters():
            p.requires_grad = trainable

    def backbone_and_adapter_params(self):
        """Split parameters into (llm_backbone_params, mimir_adapter_and_flow_params)."""
        llm_ids = {id(p) for p in self.llm.parameters()}
        backbone = [p for p in self.llm.parameters() if p.requires_grad]
        adapters = [p for p in self.parameters() if id(p) not in llm_ids and p.requires_grad]
        return backbone, adapters

    def forward_packed(
        self,
        feat_vecs: torch.Tensor,     # [B, S, 768] continuous V/A vectors
        mod_type: torch.Tensor,      # [B, S] long: 0=V, 1=A, 2=W
        slot_ids: torch.Tensor,      # [B, S] long: 0..7 for sensory, 0..max_w for text
        is_bot: torch.Tensor,        # [B, S] bool: True for <BOT> tokens
        is_masked: torch.Tensor,     # [B, S] bool: True if modality is missing/dropped
        tick_ids: torch.Tensor,      # [B, S] long: 0..T-1
        valid_tok: torch.Tensor,     # [B, S] bool: True for non-pad tokens
        in_w_ids: Optional[torch.Tensor] = None,  # [B, S] long: LLM token IDs on text positions
        pyr_vecs: Optional[torch.Tensor] = None,  # [B, S, 4, 768] optional 4-band pyramid [L3,L6,L9,L12]
        has_pyr: Optional[torch.Tensor] = None,   # [B, S] bool: True where pyr_vecs is populated
    ) -> torch.Tensor:
        B, S, _ = feat_vecs.shape
        D = self.d_model
        is_v = mod_type == CH_VISION
        is_a = mod_type == CH_AUDIO
        is_w = mod_type == CH_TEXT

        w_embed = self.llm.get_input_embeddings()(in_w_ids.clamp(0, self.vocab_size - 1))
        out_dtype = w_embed.dtype

        v_proj = self.in_projs[CH_VISION](feat_vecs).to(out_dtype)
        a_proj = self.in_projs[CH_AUDIO](feat_vecs).to(out_dtype)

        self.last_moe_stats = {}
        if self.use_reverse_moe and pyr_vecs is not None and has_pyr is not None:
            v_pm = is_v & has_pyr & (~is_masked) & valid_tok
            if self.vision_moe is not None and v_pm.any():
                v_fused, v_st = self.vision_moe(v_proj[v_pm], pyr_vecs[v_pm].to(feat_vecs.dtype))
                v_proj = v_proj.clone()
                v_proj[v_pm] = v_fused.to(out_dtype)
                self.last_moe_stats["vision"] = v_st
            a_pm = is_a & has_pyr & (~is_masked) & valid_tok
            if self.audio_moe is not None and a_pm.any():
                a_fused, a_st = self.audio_moe(a_proj[a_pm], pyr_vecs[a_pm].to(feat_vecs.dtype))
                a_proj = a_proj.clone()
                a_proj[a_pm] = a_fused.to(out_dtype)
                self.last_moe_stats["audio"] = a_st

        x = torch.where(is_w.unsqueeze(-1), w_embed, v_proj)
        x = torch.where(is_a.unsqueeze(-1), a_proj, x)

        # Replace <BOT> with learned bot_token
        x = torch.where(is_bot.unsqueeze(-1), self.bot_token.view(1, 1, D).to(out_dtype), x)

        # Replace missing / dropped modality tokens with learned mask_tokens
        m_tok = self.mask_tokens[mod_type.clamp(0, 2)].to(out_dtype)
        x = torch.where((is_masked & ~is_bot).unsqueeze(-1), m_tok, x)

        # Add within-tick slot embeddings (sensory) or overclock sub-pos (text)
        sens_emb = self.sensory_slot_emb[slot_ids.clamp(0, self.n_sensory - 1)].to(out_dtype)
        w_emb = self.w_subpos_emb[slot_ids.clamp(0, self.max_w_per_tick + 1)].to(out_dtype)
        x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
        x = self.in_drop(x)

        # Build Mimir's exact [B, 1, S, S] block-causal overclock mask -> 4D additive float mask
        allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        neg_inf = torch.finfo(out_dtype).min
        attn_mask_4d = torch.where(
            allowed,
            torch.zeros(1, device=x.device, dtype=out_dtype),
            torch.tensor(neg_inf, device=x.device, dtype=out_dtype),
        )

        # Standard sequential position IDs so pretrained LLM RoPE stays in-distribution
        pos_ids = torch.arange(S, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, S)
        out = self.llm.model(
            inputs_embeds=x,
            attention_mask=attn_mask_4d,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state

    def forward(
        self,
        feat_vecs: torch.Tensor,
        mod_type: torch.Tensor,
        slot_ids: torch.Tensor,
        is_bot: torch.Tensor,
        is_masked: torch.Tensor,
        tick_ids: torch.Tensor,
        valid_tok: torch.Tensor,
        in_w_ids: Optional[torch.Tensor] = None,
        pyr_vecs: Optional[torch.Tensor] = None,
        has_pyr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_packed(
            feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok, in_w_ids, pyr_vecs, has_pyr
        )
