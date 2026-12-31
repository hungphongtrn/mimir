"""Mimir v12: Live-Encoder Unified [N x D] Continuous-Flow Multimodal Transformer.

Architecture:
  - Frozen Vision Cortex: facebook/dinov2-with-registers-base (L12, 256 patches @ 2 Hz, live bf16)
      -> Learned 16-Query Foveal Attention Resampler -> [16 x D] visual tokens / 0.5s tick
      -> Parallel Vision Flow Head predicts frozen 4x4 DINOv2 L12 delta (V_{t+1} - V_t)
  - Frozen Audio Cortex: microsoft/wavlm-base-plus (L12, 48->24 Hz, live bf16)
      -> Learned Strided Conv1D (stride=2) -> [12 x D] crisp audio tokens / 0.5s tick
      -> Parallel Audio Flow Head predicts frozen 24 Hz WavLM L12 frame A_{t+1}
  - Single Unified Transformer Backbone: HuggingFaceTB/SmolLM2-360M (D=960)
      -> Bidirectional within tick t across V_t (16) + A_t (12), strictly causal across ticks
      -> Standard LM Head on text positions [BOT + W_t]
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, WavLMModel

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION, FlowMatchingHead
from mimir.model_v9 import build_overclock_attn_mask


class FovealAttentionResampler(nn.Module):
    """2-layer Learned Cross-Attention Resampler ("Human Fovea"): 256 DINOv2 patches -> 16 tokens."""

    def __init__(self, n_queries: int = 16, in_dim: int = 768, d_model: int = 960, n_heads: int = 8):
        super().__init__()
        self.n_queries = n_queries
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model))
        self.patch_pos = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)

        self.xattn1 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_q1 = nn.LayerNorm(d_model)
        self.ln_kv1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))

        self.xattn2 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_q2 = nn.LayerNorm(d_model)
        self.ln_kv2 = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
        self.out_ln = nn.LayerNorm(d_model)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """patches: [N, 256, 768] -> [N, 16, d_model]."""
        N = patches.shape[0]
        kv = self.in_proj(patches) + self.patch_pos[:, : patches.shape[1], :]
        q = self.queries.expand(N, -1, -1)

        kv1 = self.ln_kv1(kv)
        q = q + self.xattn1(self.ln_q1(q), kv1, kv1, need_weights=False)[0]
        q = q + self.ffn1(q)

        kv2 = self.ln_kv2(kv)
        q = q + self.xattn2(self.ln_q2(q), kv2, kv2, need_weights=False)[0]
        q = q + self.ffn2(q)
        return self.out_ln(q)


class FovealAttentionResamplerV2(nn.Module):
    """Anti-collapse Foveal Resampler v2: 256 DINOv2 patches -> 16 anchored tokens.

    Adds three anti-collapse mechanisms on top of v1:
      1. Direct 4x4 spatial cell anchor skip: each patch grid is avg-pooled into
         16 spatial cells [N, 16, 768] -> anchor_proj -> added to the 16 queries
         through a learnable per-query residual gate, so query k is anchored to
         spatial cell k and cannot collapse onto the same region.
      2. One query self-attention + FFN block between xattn1 and xattn2 so the 16
         queries coordinate while remaining distinct.
      3. Optional diversity regularizer: mean squared off-diagonal cosine similarity
         of the 16 xattn2 attention distributions (computed by
         query_diversity_loss() when return_attn=True).
    """

    def __init__(self, n_queries: int = 16, in_dim: int = 768, d_model: int = 960, n_heads: int = 8):
        super().__init__()
        self.n_queries = n_queries
        self.in_dim = in_dim
        self.d_model = d_model
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model))
        self.patch_pos = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)

        # 1. Direct 4x4 spatial cell anchor skip + learnable residual gate.
        self.anchor_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model))
        self.anchor_gate = nn.Parameter(torch.ones(1, n_queries, 1))

        # xattn1 + FFN
        self.xattn1 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_q1 = nn.LayerNorm(d_model)
        self.ln_kv1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))

        # 2. Query self-attention block between xattn1 and xattn2.
        self.q_sa_ln = nn.LayerNorm(d_model)
        self.q_self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.q_sa_ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))

        # xattn2 + FFN
        self.xattn2 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_q2 = nn.LayerNorm(d_model)
        self.ln_kv2 = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
        self.out_ln = nn.LayerNorm(d_model)

    def forward(self, patches: torch.Tensor, return_attn: bool = False):
        """patches: [N, 256, 768] -> [N, 16, d_model] (or (out, xattn2_weights))."""
        N = patches.shape[0]
        kv = self.in_proj(patches) + self.patch_pos[:, : patches.shape[1], :]

        # 16 spatial cells from [N, 16 rows, 16 cols, 768] -> 4x4 avg pool -> [N, 16, 768].
        p = patches.shape[-1]
        anchors = patches.reshape(N, 4, 4, 4, 4, p).mean(dim=(2, 4)).reshape(N, self.n_queries, p)
        q = self.queries.expand(N, -1, -1) + self.anchor_gate * self.anchor_proj(anchors)

        kv1 = self.ln_kv1(kv)
        q = q + self.xattn1(self.ln_q1(q), kv1, kv1, need_weights=False)[0]
        q = q + self.ffn1(q)

        # 1 Query Self-Attention block between xattn1 and xattn2.
        q_sa_in = self.q_sa_ln(q)
        q = q + self.q_self_attn(q_sa_in, q_sa_in, q_sa_in, need_weights=False)[0]
        q = q + self.q_sa_ffn(q)

        kv2 = self.ln_kv2(kv)
        w2 = None
        if return_attn:
            attn_out2, w2 = self.xattn2(
                self.ln_q2(q), kv2, kv2, need_weights=True, average_attn_weights=True
            )
        else:
            attn_out2 = self.xattn2(self.ln_q2(q), kv2, kv2, need_weights=False)[0]
        q = q + attn_out2
        q = q + self.ffn2(q)
        out = self.out_ln(q)
        if return_attn:
            return out, w2
        return out


def query_diversity_loss(attn_weights: torch.Tensor) -> torch.Tensor:
    """Mean squared off-diagonal cosine similarity of query attention distributions.

    attn_weights: [N, Q, S] (e.g. xattn2 attention averaged over heads).
    Returns scalar in [0, 1]; lower is more diverse/anti-collapsed.
    """
    if attn_weights is None or attn_weights.numel() == 0:
        return attn_weights.new_zeros(()) if attn_weights is not None else torch.zeros(())
    w = attn_weights.float()
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    n, q, _ = w.shape
    if q < 2:
        return w.new_zeros(())
    wn = F.normalize(w, dim=-1, eps=1e-12)
    sim = torch.bmm(wn, wn.transpose(1, 2))  # [N, Q, Q]
    eye = torch.eye(q, device=w.device, dtype=torch.bool).unsqueeze(0)
    off = sim.masked_select(~eye)
    return (off * off).mean()


def resolve_resampler_version(ckpt: dict) -> str:
    """Read resampler version metadata from a checkpoint dict, defaulting to v1."""
    v = None
    if isinstance(ckpt, dict):
        v = ckpt.get("resampler_version")
        if not v and isinstance(ckpt.get("args"), dict):
            v = ckpt["args"].get("vision_resampler")
    return str(v or "v1").lower()


def load_checkpoint_state_safe(
    model: "MimirV12Live",
    state: dict,
    ckpt_resampler_version: Optional[str] = None,
) -> dict:
    """Load state_dict, cleanly skipping mismatched vision_resampler.* keys.

    Used for v1 -> v2 warm swap: all LLM/audio/flow weights load, while the
    incompatible vision_resampler.* keys are skipped and logged. Never raises on
    shape-mismatched resampler keys; non-resampler shape mismatches are reported.
    """
    target = str(getattr(model, "vision_resampler_version", "v1")).lower()
    src = str(ckpt_resampler_version or target).lower()
    model_sd = model.state_dict()
    filtered = {}
    skipped_resampler = []
    skipped_shape = []
    skipped_unexpected = []
    for k, v in state.items():
        if k not in model_sd:
            skipped_unexpected.append(k)
            continue
        if k.startswith("vision_resampler.") and src != target:
            skipped_resampler.append(k)
            continue
        if tuple(v.shape) != tuple(model_sd[k].shape):
            if k.startswith("vision_resampler."):
                skipped_resampler.append(k)
            else:
                skipped_shape.append(k)
            continue
        filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    frozen_prefixes = ("vision_resampler.", "dino.", "wavlm.")
    missing_resampler = [k for k in missing if k.startswith("vision_resampler.")]
    missing_frozen = [k for k in missing if k.startswith(("dino.", "wavlm."))]
    missing_required = [k for k in missing if not k.startswith(frozen_prefixes)]
    loaded_non_resampler = sum(1 for k in filtered if not k.startswith("vision_resampler."))
    info = {
        "src_resampler_version": src,
        "target_resampler_version": target,
        "resampler_changed": src != target,
        "loaded": len(filtered),
        "loaded_non_resampler": loaded_non_resampler,
        "skipped_resampler_count": len(skipped_resampler),
        "skipped_resampler_keys": sorted(skipped_resampler),
        "skipped_shape_count": len(skipped_shape),
        "skipped_shape_keys": sorted(skipped_shape),
        "skipped_unexpected_count": len(skipped_unexpected),
        "skipped_unexpected_keys": sorted(skipped_unexpected),
        "missing_count": len(missing),
        "missing_resampler_count": len(missing_resampler),
        "missing_frozen_encoder_count": len(missing_frozen),
        "missing_required_count": len(missing_required),
        "missing_required_keys": sorted(missing_required),
        "unexpected_count": len(unexpected),
    }
    return info


def is_backbone_active(
    step: int,
    start_step: int = 0,
    freeze_backbone_steps: int = 0,
    warmup_adapter_steps: int = 0,
) -> bool:
    """Backbone active schedule: freeze first N global steps + relative adapter warmup."""
    if step <= freeze_backbone_steps:
        return False
    if warmup_adapter_steps > 0 and step <= start_step + warmup_adapter_steps:
        return False
    return True


class MimirV12Live(nn.Module):
    N_V = 16
    N_A = 12
    N_SENSORY = 28

    def __init__(
        self,
        hf_model_name: str = "HuggingFaceTB/SmolLM2-360M",
        dino_name: str = "facebook/dinov2-with-registers-base",
        wavlm_name: str = "microsoft/wavlm-base-plus",
        grad_checkpoint: bool = True,
        max_w_per_tick: int = 16,
        load_frozen_encoders: bool = True,
        vision_resampler: str = "v1",
    ):
        super().__init__()
        self.hf_model_name = hf_model_name
        self.max_w_per_tick = max_w_per_tick
        self.load_frozen_encoders = bool(load_frozen_encoders)
        self.vision_resampler_version = str(vision_resampler).lower()
        if self.vision_resampler_version not in ("v1", "v2"):
            raise ValueError(f"Unsupported vision_resampler version: {vision_resampler!r} (expected 'v1' or 'v2')")

        # 1. Frozen live self-supervised encoders (bf16, no_grad).
        # Consumer mode (load_frozen_encoders=False) skips both encoders completely
        # (~1.8 GB VRAM saved per GPU) and consumes pre-extracted v_patches / a_feats.
        if self.load_frozen_encoders:
            self.dino = AutoModel.from_pretrained(dino_name, dtype=torch.bfloat16)
            self.dino.eval()
            for p in self.dino.parameters():
                p.requires_grad = False

            self.wavlm = WavLMModel.from_pretrained(wavlm_name, dtype=torch.bfloat16)
            self.wavlm.eval()
            for p in self.wavlm.parameters():
                p.requires_grad = False
        else:
            self.dino = None
            self.wavlm = None

        # 2. Unified Transformer backbone
        self.llm = AutoModelForCausalLM.from_pretrained(hf_model_name, dtype=torch.bfloat16)
        if grad_checkpoint:
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.d_model = int(self.llm.config.hidden_size)
        self.vocab_size = int(self.llm.config.vocab_size)

        # 3. Learned sensory front-ends (replace dumb pooling!)
        if self.vision_resampler_version == "v2":
            self.vision_resampler = FovealAttentionResamplerV2(n_queries=self.N_V, in_dim=768, d_model=self.d_model, n_heads=8)
        else:
            self.vision_resampler = FovealAttentionResampler(n_queries=self.N_V, in_dim=768, d_model=self.d_model, n_heads=8)
        self.audio_conv = nn.Conv1d(768, 768, kernel_size=3, stride=2, padding=1)
        self.audio_proj = nn.Sequential(nn.LayerNorm(768), nn.SiLU(), nn.Linear(768, self.d_model))

        # 4. Slot / mask / BOT embeddings
        self.sensory_slot_emb = nn.Parameter(torch.randn(self.N_SENSORY, self.d_model) * 0.02)
        self.w_subpos_emb = nn.Parameter(torch.randn(max_w_per_tick + 2, self.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(3, self.d_model) * 0.02)
        self.bot_token = nn.Parameter(torch.randn(1, self.d_model) * 0.02)
        self.in_drop = nn.Dropout(0.05)

        # 5. Parallel per-slot Continuous Flow Heads (predict frozen DINOv2 4x4 delta & frozen 24Hz WavLM!)
        self.vision_flow_head = FlowMatchingHead(self.d_model, 768, 640, 3)
        self.audio_flow_head = FlowMatchingHead(self.d_model, 768, 640, 3)

        # ImageNet normalization buffers for DINOv2
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    @staticmethod
    def patches_to_flow_target(patches: torch.Tensor) -> torch.Tensor:
        """patches: [N, 256, 768] -> frozen 4x4 spatial grid target [N, 16, 768].

        [N, 16, 16, 768] -> [N, 4, 4, 4, 4, 768] -> [N, 16, 768], then per-token
        LayerNorm so the frozen target is scale-invariant (std=1.0).
        """
        p4 = patches.float().view(-1, 4, 4, 4, 4, 768).mean(dim=(2, 4)).reshape(-1, 16, 768)
        return F.layer_norm(p4, (768,))

    @torch.no_grad()
    def extract_live_vision(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """frames: [N_frames, 3, 224, 224] in [0, 1] -> (patches [N, 256, 768], target_4x4 [N, 16, 768])."""
        if self.dino is None:
            raise RuntimeError("DINOv2 is not loaded (load_frozen_encoders=False); pass pre-extracted v_patches instead.")
        x = (frames.float() - self.img_mean) / self.img_std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.dino(pixel_values=x.to(torch.bfloat16)).last_hidden_state  # [N, 261, 768]
        patches = out[:, 5:, :]  # skip CLS + 4 register tokens -> [N, 256, 768]
        p4 = self.patches_to_flow_target(patches)
        return patches, p4

    @torch.no_grad()
    def extract_live_audio(self, wav: torch.Tensor, num_ticks: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """wav: [B, L] @ 16kHz -> (h48 [B, T*24, 768], target_24hz [B, T, 12, 768])."""
        if self.wavlm is None:
            raise RuntimeError("WavLM is not loaded (load_frozen_encoders=False); pass pre-extracted a_feats instead.")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h50 = self.wavlm(wav).last_hidden_state  # [B, T50, 768]
        # Resample cleanly to exact T * 24 frames (48 Hz) so stride=2 Conv1D -> exact T * 12 (24 Hz)
        h48 = F.interpolate(h50.float().transpose(1, 2), size=num_ticks * 24, mode="linear", align_corners=False).transpose(1, 2)
        a_tgt = F.avg_pool1d(h48.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)  # [B, T*12, 768]
        a_tgt = F.layer_norm(a_tgt, (768,)).view(wav.shape[0], num_ticks, self.N_A, 768)
        return h48.to(torch.bfloat16), a_tgt

    def decode_lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.llm.lm_head(h.to(self.llm.lm_head.weight.dtype))

    @staticmethod
    def flow_loss(head: FlowMatchingHead, cond: torch.Tensor, target: torch.Tensor, num_samples: int = 2, huber_beta: float = 0.0) -> torch.Tensor:
        if cond.numel() == 0:
            return cond.sum() * 0.0
        n = cond.shape[0]
        c = cond.unsqueeze(1).expand(n, num_samples, -1).reshape(-1, cond.shape[-1])
        x1 = target.unsqueeze(1).expand(n, num_samples, -1).reshape(-1, target.shape[-1])
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
        xt = (1.0 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
        pred = head(xt, t, c)
        if huber_beta > 0:
            return F.smooth_l1_loss(pred.float(), (x1 - x0).float(), beta=huber_beta)
        return F.mse_loss(pred.float(), (x1 - x0).float())

    def forward_batch(
        self,
        frames_list: Optional[List[Optional[torch.Tensor]]] = None,
        wavs: Optional[torch.Tensor] = None,
        ticks_per_clip: Optional[List[int]] = None,
        tick_text_ids: Optional[List[List[List[int]]]] = None,
        eot_id: Optional[int] = None,
        drop_v_mask: Optional[torch.Tensor] = None,
        drop_a_mask: Optional[torch.Tensor] = None,
        max_seq_len: int = 768,
        v_patches_list: Optional[List[Optional[torch.Tensor]]] = None,
        a_feats: Optional[torch.Tensor] = None,
        v_cut_cos_thresh: float = 0.50,
        v_flow_huber_beta: float = 1.0,
        v_query_div_weight: float = 0.0,
        sensory_ticks: Optional[List[int]] = None,
        tick_text_label_ids: Optional[List[List[Optional[List[int]]]]] = None,
        a_flow_horizon_ticks: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Apply Foveal Resampler + 24Hz Conv1D, pack [S x D], run Transformer & Flow.

        Supports two input modes with identical math/shapes/flow targets:
          - Live: frames_list [T,3,224,224] + wavs [B, T_max*8000] (requires frozen encoders).
          - Consumer: pre-extracted v_patches_list ([T,256,768] or None) + a_feats
            [B, T_max*24, 768] (no frozen encoders required).

        Optional SFT extensions (all default off; legacy behavior byte-identical):
          - sensory_ticks: per-clip count of leading ticks carrying V/A media. Ticks at
            index >= sensory_ticks[bi] are text-only ticks: all V/A slots are filled with
            learned mask tokens and no vision/audio flow targets are computed there.
            A count of 0 is a pure text-only row (both V and A masked cleanly).
          - tick_text_label_ids: per-clip, per-tick target label lists aligned with the
            (1 + len(w_t)) text slots of that tick. Entries may be -100 to mask prompt
            tokens from the LM cross-entropy loss.
        """
        if a_feats is not None:
            device = a_feats.device
        elif wavs is not None:
            device = wavs.device
        elif v_patches_list is not None:
            first_vp = next((v for v in v_patches_list if v is not None), None)
            device = first_vp.device if first_vp is not None else self.bot_token.device
        else:
            device = self.bot_token.device
        B = len(ticks_per_clip)
        D = self.d_model
        S_ticks = [int(s) for s in (sensory_ticks if sensory_ticks is not None else ticks_per_clip)]
        if len(S_ticks) != B:
            raise ValueError(f"sensory_ticks length {len(S_ticks)} != batch size {B}")
        S_max = max(S_ticks) if S_ticks else 0
        want_v_div = (self.vision_resampler_version == "v2") and (v_query_div_weight > 0.0)
        l_v_div = torch.zeros((), device=device, dtype=torch.float32)

        # 1. Audio encoding: live WavLM (all clips in 1 batched forward) OR pre-extracted h48.
        if S_max <= 0:
            a_in_all = torch.zeros((B, 0, self.N_A, D), device=device, dtype=torch.float32)
            a_tgt_all = torch.zeros((B, 0, self.N_A, 768), device=device, dtype=torch.float32)
        elif a_feats is not None:
            need_a = S_max * 24
            if a_feats.shape[1] < need_a:
                raise ValueError(f"a_feats has {a_feats.shape[1]} frames, need {need_a} for {S_max} sensory ticks")
            h48 = a_feats[:, :need_a].to(device, non_blocking=True).float()  # [B, S_max*24, 768]
            a_conv = self.audio_conv(h48.transpose(1, 2)).transpose(1, 2)  # [B, S_max*12, 768]
            a_in_all = self.audio_proj(a_conv).view(B, S_max, self.N_A, D)  # [B, S_max, 12, D]
            a_tgt = F.avg_pool1d(h48.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
            a_tgt_all = F.layer_norm(a_tgt, (768,)).view(B, S_max, self.N_A, 768)
        else:
            wavs_s = wavs[:, : S_max * 8000]
            h48, a_tgt_all = self.extract_live_audio(wavs_s, S_max)  # [B, S_max*24, 768], [B, S_max, 12, 768]
            a_conv = self.audio_conv(h48.transpose(1, 2).float()).transpose(1, 2)  # [B, S_max*12, 768]
            a_in_all = self.audio_proj(a_conv).view(B, S_max, self.N_A, D)  # [B, S_max, 12, D]

        # 2. Vision encoding: live DINOv2 + Resampler OR pre-extracted patches + Resampler.
        flat_frames = []
        v_slices = []
        offset = 0
        if v_patches_list is not None:
            flat_patches = []
            for bi in range(B):
                vp = v_patches_list[bi]
                if vp is not None and vp.shape[0] > 0 and S_ticks[bi] > 0:
                    n_f = min(vp.shape[0], S_ticks[bi])
                    flat_patches.append(vp[:n_f].to(device, non_blocking=True))
                    v_slices.append((offset, offset + n_f))
                    offset += n_f
                else:
                    v_slices.append(None)
            if flat_patches:
                all_p = torch.cat(flat_patches, dim=0).float()  # [N_tot, 256, 768]
                v_tgt_flat = self.patches_to_flow_target(all_p)  # [N_tot, 16, 768]
                if want_v_div:
                    v_in_flat, v_attn2 = self.vision_resampler(all_p, return_attn=True)
                    l_v_div = query_diversity_loss(v_attn2).to(device)
                else:
                    v_in_flat = self.vision_resampler(all_p)  # [N_tot, 16, D]
            else:
                v_in_flat = a_in_all.new_zeros((0, self.N_V, D))
                v_tgt_flat = a_tgt_all.new_zeros((0, self.N_V, 768))
        else:
            for bi in range(B):
                fr = frames_list[bi] if frames_list is not None else None
                if fr is not None and fr.shape[0] > 0 and S_ticks[bi] > 0:
                    n_f = min(fr.shape[0], S_ticks[bi])
                    flat_frames.append(fr[:n_f])
                    v_slices.append((offset, offset + n_f))
                    offset += n_f
                else:
                    v_slices.append(None)

            if flat_frames:
                all_fr = torch.cat(flat_frames, dim=0).to(device, non_blocking=True)
                v_patches, v_tgt_flat = self.extract_live_vision(all_fr)
                if want_v_div:
                    v_in_flat, v_attn2 = self.vision_resampler(v_patches.float(), return_attn=True)
                    l_v_div = query_diversity_loss(v_attn2).to(device)
                else:
                    v_in_flat = self.vision_resampler(v_patches.float())  # [N_tot, 16, D]
            else:
                v_in_flat = a_in_all.new_zeros((0, self.N_V, D))
                v_tgt_flat = a_tgt_all.new_zeros((0, self.N_V, 768))

        # 3. Pack unified [B, S, D] sequence
        emb_layer = self.llm.get_input_embeddings()
        out_dtype = emb_layer.weight.dtype
        v_in_flat = v_in_flat.to(out_dtype)
        a_in_all = a_in_all.to(out_dtype)

        seq_lens = []
        used_ticks_list = []
        for bi in range(B):
            T = ticks_per_clip[bi]
            s = 0; uT = 0
            for t in range(T):
                w_t = tick_text_ids[bi][t][: self.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
                need = self.N_SENSORY + 1 + len(w_t)
                if s + need > max_seq_len and uT > 0:
                    break
                s += need; uT += 1
            seq_lens.append(max(1, s)); used_ticks_list.append(uT)

        S = max(seq_lens)
        x = torch.zeros(B, S, D, device=device, dtype=out_dtype)
        mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
        slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
        tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
        valid_tok = torch.zeros(B, S, device=device, dtype=torch.bool)
        tgt_w_ids = torch.full((B, S), -100, device=device, dtype=torch.long)

        tgt_v = torch.zeros(B, S, 768, device=device, dtype=torch.float32)
        tgt_a = torch.zeros(B, S, 768, device=device, dtype=torch.float32)
        has_tgt_v = torch.zeros(B, S, device=device, dtype=torch.bool)
        has_tgt_a = torch.zeros(B, S, device=device, dtype=torch.bool)
        a_horizon = max(0, int(a_flow_horizon_ticks))
        # Auxiliary shifted-horizon audio flow targets (horizon=0 => disabled, legacy only).
        tgt_a_h = torch.zeros(B, S, 768, device=device, dtype=torch.float32) if a_horizon > 0 else None
        has_tgt_a_h = torch.zeros(B, S, device=device, dtype=torch.bool) if a_horizon > 0 else None

        m_vis = self.mask_tokens[CH_VISION].to(out_dtype)
        m_aud = self.mask_tokens[CH_AUDIO].to(out_dtype)
        bot_e = self.bot_token[0].to(out_dtype)
        n_v_pairs = 0
        n_v_cuts = 0

        for bi in range(B):
            uT = used_ticks_list[bi]
            v_sl = v_slices[bi]
            has_v = (v_sl is not None) and (not (drop_v_mask is not None and bool(drop_v_mask[bi].item())))
            has_a = not (drop_a_mask is not None and bool(drop_a_mask[bi].item()))
            v_cut_flags = None
            if v_sl is not None:
                v_clip_in = v_in_flat[v_sl[0] : v_sl[1]]
                v_clip_tgt = v_tgt_flat[v_sl[0] : v_sl[1]]
                # Hard YouTube scene-cut detection on frozen DINOv2 frame-level mean features.
                if has_v and v_cut_cos_thresh >= 0.0 and v_clip_tgt.shape[0] >= 2:
                    v_frames = v_clip_tgt.float().mean(dim=1)  # [N_frames, 768]
                    v_cos = F.cosine_similarity(v_frames[1:], v_frames[:-1], dim=-1)
                    v_cut_flags = v_cos < float(v_cut_cos_thresh)

            n_sens_here = min(int(S_ticks[bi]), uT)
            pos = 0
            for t in range(uT):
                # 16 Vision slots
                if has_v and t < n_sens_here and t < v_clip_in.shape[0]:
                    x[bi, pos : pos + self.N_V] = v_clip_in[t]
                    if t + 1 < n_sens_here and t + 1 < v_clip_tgt.shape[0]:
                        n_v_pairs += 1
                        is_cut = bool(v_cut_flags is not None and t < v_cut_flags.shape[0] and bool(v_cut_flags[t].item()))
                        if is_cut:
                            n_v_cuts += 1
                        else:
                            dv = v_clip_tgt[t + 1] - v_clip_tgt[t]
                            tgt_v[bi, pos : pos + self.N_V] = dv / 0.45
                            has_tgt_v[bi, pos : pos + self.N_V] = True
                else:
                    x[bi, pos : pos + self.N_V] = m_vis
                mod_type[bi, pos : pos + self.N_V] = CH_VISION
                slot_ids[bi, pos : pos + self.N_V] = torch.arange(0, self.N_V, device=device)
                tick_ids[bi, pos : pos + self.N_V] = t
                valid_tok[bi, pos : pos + self.N_V] = True
                pos += self.N_V

                # 12 Audio slots
                if has_a and t < n_sens_here and t < a_in_all.shape[1]:
                    x[bi, pos : pos + self.N_A] = a_in_all[bi, t]
                    if t + 1 < n_sens_here:
                        tgt_a[bi, pos : pos + self.N_A] = a_tgt_all[bi, t + 1]
                        has_tgt_a[bi, pos : pos + self.N_A] = True
                    if a_horizon > 0 and t + 1 + a_horizon < n_sens_here:
                        tgt_a_h[bi, pos : pos + self.N_A] = a_tgt_all[bi, t + 1 + a_horizon]
                        has_tgt_a_h[bi, pos : pos + self.N_A] = True
                else:
                    x[bi, pos : pos + self.N_A] = m_aud
                mod_type[bi, pos : pos + self.N_A] = CH_AUDIO
                slot_ids[bi, pos : pos + self.N_A] = torch.arange(self.N_V, self.N_SENSORY, device=device)
                tick_ids[bi, pos : pos + self.N_A] = t
                valid_tok[bi, pos : pos + self.N_A] = True
                pos += self.N_A

                # Text slots: BOT + W_t
                w_t = tick_text_ids[bi][t][: self.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
                n_w = 1 + len(w_t)
                x[bi, pos] = bot_e
                if w_t:
                    w_ten = torch.tensor(w_t, device=device, dtype=torch.long).clamp(0, self.vocab_size - 1)
                    x[bi, pos + 1 : pos + n_w] = emb_layer(w_ten)
                mod_type[bi, pos : pos + n_w] = CH_TEXT
                slot_ids[bi, pos : pos + n_w] = torch.arange(n_w, device=device)
                tick_ids[bi, pos : pos + n_w] = t
                valid_tok[bi, pos : pos + n_w] = True
                lab_t = None
                if tick_text_label_ids is not None and bi < len(tick_text_label_ids) and t < len(tick_text_label_ids[bi]):
                    lab_t = tick_text_label_ids[bi][t]
                if lab_t is not None:
                    if len(lab_t) != n_w:
                        raise ValueError(f"tick_text_label_ids[{bi}][{t}] length {len(lab_t)} != text slots {n_w}")
                    tgt_w_ids[bi, pos : pos + n_w] = torch.tensor(lab_t, device=device, dtype=torch.long)
                else:
                    tgt_w_ids[bi, pos : pos + n_w] = torch.tensor(w_t + [eot_id], device=device, dtype=torch.long)
                pos += n_w

        # Add slot embeddings
        is_w = mod_type == CH_TEXT
        sens_emb = self.sensory_slot_emb[slot_ids.clamp(0, self.N_SENSORY - 1)].to(out_dtype)
        w_emb = self.w_subpos_emb[slot_ids.clamp(0, self.max_w_per_tick + 1)].to(out_dtype)
        x = self.in_drop(x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb))

        # Unified Transformer forward with exact overclock attention mask
        allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        neg_inf = torch.finfo(out_dtype).min
        attn_mask_4d = torch.where(allowed, torch.zeros(1, device=device, dtype=out_dtype), torch.tensor(neg_inf, device=device, dtype=out_dtype))
        pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
        h = self.llm.model(inputs_embeds=x, attention_mask=attn_mask_4d, position_ids=pos_ids, use_cache=False, return_dict=True).last_hidden_state

        # Losses
        m_w = tgt_w_ids != -100
        if m_w.any():
            logits = self.decode_lm_logits(h[m_w])
            l_lm = F.cross_entropy(logits.float(), tgt_w_ids[m_w])
        else:
            l_lm = h.sum() * 0.0

        l_v = self.flow_loss(self.vision_flow_head, h[has_tgt_v], tgt_v[has_tgt_v], huber_beta=v_flow_huber_beta) if has_tgt_v.any() else h.sum() * 0.0
        l_a = self.flow_loss(self.audio_flow_head, h[has_tgt_a], tgt_a[has_tgt_a], huber_beta=0.0) if has_tgt_a.any() else h.sum() * 0.0
        if a_horizon > 0:
            has_a_h_bool = has_tgt_a_h.any()
            l_a_h = (
                self.flow_loss(self.audio_flow_head, h[has_tgt_a_h], tgt_a_h[has_tgt_a_h], huber_beta=0.0)
                if has_a_h_bool else h.sum() * 0.0
            )
        else:
            has_a_h_bool = torch.zeros((), device=device, dtype=torch.bool)
            l_a_h = torch.zeros((), device=device, dtype=torch.float32)
        v_cut_frac = torch.tensor(n_v_cuts / n_v_pairs if n_v_pairs > 0 else 0.0, device=device, dtype=torch.float32)
        return {
            "h": h, "l_lm": l_lm, "l_v": l_v, "l_a": l_a, "l_a_horizon": l_a_h,
            "l_v_div": l_v_div, "has_v": has_tgt_v.any(), "has_a": has_tgt_a.any(),
            "has_a_horizon": has_a_h_bool, "v_cut_frac": v_cut_frac, "lm_tokens": m_w.sum(),
        }

    def forward(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        """Alias for forward_batch so pre-extracted v_patches / a_feats work via model(...)."""
        return self.forward_batch(*args, **kwargs)
