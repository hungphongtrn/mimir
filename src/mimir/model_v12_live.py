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

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, WavLMModel

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION, FlowMatchingHead
from mimir.model_v3 import RMSNorm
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

        # Spatial cell anchors: 16x16 patch grid -> g x g cells matching n_queries.
        # For n_queries=16 this is the original 4x4-cell 4x4-patch average exactly;
        # for n_queries=4 it is 2x2 cells of 8x8 patches.
        p = patches.shape[-1]
        g = int(round(math.sqrt(self.n_queries)))
        if g * g != self.n_queries or g <= 0 or 16 % g != 0:
            raise ValueError(f"FovealAttentionResamplerV2 requires a square n_queries dividing 16, got {self.n_queries}")
        cell = 16 // g
        anchors = patches.reshape(N, g, cell, g, cell, p).mean(dim=(2, 4)).reshape(N, self.n_queries, p)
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
        if not v and isinstance(ckpt.get("config"), dict):
            v = ckpt["config"].get("vision_resampler")
        if not v and isinstance(ckpt.get("state"), dict):
            state = ckpt["state"]
            if any(str(k).startswith("vision_resampler.") and "anchor_gate" in str(k) for k in state):
                v = "v2"
    return str(v or "v1").lower()


def _infer_audio_num_layers_from_state(state: dict) -> int:
    """Fallback architecture detection from a state_dict when metadata is absent."""
    if not isinstance(state, dict) or not state:
        return 1
    best = 0
    for k, v in state.items():
        ks = str(k)
        if ks.startswith("audio_layer_norms."):
            parts = ks.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                best = max(best, int(parts[1]) + 1)
        elif ks == "audio_mlf.0.weight" and hasattr(v, "shape") and len(v.shape) >= 2:
            if int(v.shape[1]) % 768 == 0:
                best = max(best, int(v.shape[1]) // 768)
        elif ks == "audio_layer_emb.weight" and hasattr(v, "shape") and len(v.shape) >= 1:
            best = max(best, int(v.shape[0]))
        elif ks == "audio_ml_recon_head.weight" and hasattr(v, "shape") and len(v.shape) >= 2:
            if int(v.shape[0]) % 768 == 0:
                best = max(best, int(v.shape[0]) // 768)
    return max(1, best)


def resolve_model_config(ckpt: dict) -> dict:
    """Resolve Mimir v12/v13/v14 architecture flags cleanly from a checkpoint.

    Reads the full CLI `args` dict written by train_v12_pretrain_live.py / SFT,
    optional top-level/config metadata keys, and falls back to state_dict shapes
    for legacy or metadata-less checkpoints. Fully backward compatible with v12.
    """
    ck = ckpt if isinstance(ckpt, dict) else {}
    args = ck.get("args") if isinstance(ck.get("args"), dict) else {}
    cfg = ck.get("config") if isinstance(ck.get("config"), dict) else {}
    state = ck.get("state") if isinstance(ck.get("state"), dict) else {}
    state_keys = [str(k) for k in state.keys()] if isinstance(state, dict) else []

    def pick_has(key):
        for src in (args, cfg, ck):
            if isinstance(src, dict) and src.get(key) is not None:
                return True, src[key]
        return False, None

    def pick(key, default=None):
        has, val = pick_has(key)
        return val if has else default

    llm = (
        pick("llm")
        or pick("hf_model")
        or pick("hf_model_name")
        or pick("backbone")
        or "HuggingFaceTB/SmolLM2-360M"
    )
    has_layers, raw_layers = pick_has("audio_num_layers")
    if has_layers:
        audio_num_layers = int(raw_layers or 1)
    else:
        audio_num_layers = _infer_audio_num_layers_from_state(state)
    raw_audio_hz = float(pick("audio_target_hz", 0.0) or 0.0)
    # v14 multi-layer parity default: all-13-layer checkpoints run at 12 Hz (6 tokens/tick)
    # even when legacy checkpoints never stored audio_target_hz explicitly.
    effective_audio_hz = 12.0 if (audio_num_layers > 1 and raw_audio_hz <= 0.0) else raw_audio_hz

    has_vq, raw_vq = pick_has("vision_num_queries")
    if has_vq:
        vision_num_queries = int(raw_vq or 16)
    elif any(k == "vision_resampler.queries" for k in state_keys):
        vision_num_queries = int(state["vision_resampler.queries"].shape[1])
    elif any(k == "vision_resampler.anchor_gate" for k in state_keys):
        vision_num_queries = int(state["vision_resampler.anchor_gate"].shape[1])
    elif any(k.startswith("pool2x2_proj.") for k in state_keys):
        vision_num_queries = 4
    else:
        vision_num_queries = 16

    has_pm, raw_pm = pick_has("vision_pool_mode")
    if has_pm:
        vision_pool_mode = str(raw_pm or "fovea").lower()
    elif any(k.startswith("pool2x2_proj.") for k in state_keys):
        vision_pool_mode = "pool2x2"
    else:
        vision_pool_mode = "fovea"

    has_mdn, raw_mdn = pick_has("modality_decoupled_norm")
    if has_mdn:
        modality_decoupled_norm = bool(raw_mdn)
    else:
        modality_decoupled_norm = any(k.startswith("modality_norms.") for k in state_keys)

    has_lora, raw_lora = pick_has("modality_lora_rank")
    if has_lora:
        modality_lora_rank = int(raw_lora or 0)
    elif any(k == "modality_lora_down.0.weight" for k in state_keys):
        modality_lora_rank = int(state["modality_lora_down.0.weight"].shape[0])
    else:
        modality_lora_rank = 0

    has_kv, raw_kv = pick_has("modality_kv_lora_rank")
    if has_kv:
        modality_kv_lora_rank = int(raw_kv or 0)
    elif any(k.startswith("kv_lora_k_down.") and k.endswith(".weight") for k in state_keys):
        first_kv = next(
            (state[k] for k in sorted(state_keys) if k.startswith("kv_lora_k_down.") and k.endswith(".weight")),
            None,
        )
        modality_kv_lora_rank = int(first_kv.shape[0]) if (first_kv is not None and getattr(first_kv, "ndim", 0) == 2) else 0
    else:
        modality_kv_lora_rank = 0

    has_inf, raw_inf = pick_has("cross_modal_infonce_weight")
    if has_inf:
        infonce_w = float(raw_inf or 0.0)
    elif any(k.startswith("v_infonce_proj.") for k in state_keys):
        infonce_w = 1.0
    else:
        infonce_w = 0.0

    has_ps, raw_ps = pick_has("pair_swap_weight")
    if has_ps:
        pair_swap_w = float(raw_ps or 0.0)
    elif any(k.startswith("pair_swap_head.") for k in state_keys):
        pair_swap_w = 1.0
    else:
        pair_swap_w = 0.0

    has_mltm, raw_mltm = pick_has("audio_ml_target_mode")
    if has_mltm:
        audio_ml_target_mode = str(raw_mltm or "l12").lower()
    elif any(k.startswith(("audio_layer_emb.", "audio_horizon_emb.")) for k in state_keys):
        audio_ml_target_mode = "all"
    else:
        audio_ml_target_mode = "l12"
    if audio_num_layers < 2:
        audio_ml_target_mode = "l12"

    has_rh, raw_rh = pick_has("flow_horizons")
    if has_rh:
        flow_horizons = str(raw_rh or "1")
    elif any(k == "audio_horizon_emb.weight" for k in state_keys):
        h_rows = int(state["audio_horizon_emb.weight"].shape[0])
        flow_horizons = ",".join(str(i) for i in range(1, max(1, h_rows) + 1))
    else:
        flow_horizons = "1"

    has_rw, raw_rw = pick_has("audio_ml_recon_weight")
    if has_rw:
        recon_w = float(raw_rw or 0.0)
    elif any(k.startswith("audio_ml_recon_head.") for k in state_keys):
        recon_w = 0.1
    else:
        recon_w = 0.0

    has_rs, raw_rs = pick_has("audio_ml_residual_skip")
    if has_rs:
        residual_skip = bool(raw_rs)
    else:
        residual_skip = any(k.startswith("audio_skip_") for k in state_keys)

    has_asi, raw_asi = pick_has("audio_skip_inject_layer")
    audio_skip_inject_layer = int(raw_asi) if (has_asi and raw_asi is not None) else -1
    has_ct, raw_ct = pick_has("contiguous_text")
    if not has_ct:
        has_ct, raw_ct = pick_has("contiguous_text_after_sensory")
    contiguous_text = bool(raw_ct) if has_ct else False

    has_vsr, raw_vsr = pick_has("vision_state_recon")
    if has_vsr:
        vision_state_recon = bool(raw_vsr)
    else:
        vision_state_recon = any(k.startswith("vision_state_recon_head.") for k in state_keys)

    has_sep_head, raw_sep_head = pick_has("xmodal_v2a_separate_head")
    if has_sep_head:
        xmodal_v2a_separate_head = bool(raw_sep_head)
    else:
        xmodal_v2a_separate_head = any(k.startswith("xmodal_v2a_state_head.") for k in state_keys)

    has_ls, raw_ls = pick_has("leading_space_text")
    if not has_ls:
        has_ls, raw_ls = pick_has("preserve_leading_space")
    leading_space_text = bool(raw_ls) if has_ls else False

    has_cms, raw_cms = pick_has("cross_modal_masked_state")
    cross_modal_masked_state = bool(raw_cms) if has_cms else (
        vision_state_recon or any(k.startswith("vision_state_recon_head.") for k in state_keys)
    )
    xmodal_state_weight = float(pick("xmodal_state_weight", 0.0) or 0.0)
    xmodal_state_nce_weight = float(pick("xmodal_state_nce_weight", 0.0) or 0.0)
    xmodal_state_nce_temp = float(pick("xmodal_state_nce_temp", 0.07) or 0.07)
    xmodal_a2v_centered = bool(pick("xmodal_a2v_centered", False))

    return {
        "llm": str(llm),
        "vision_resampler": resolve_resampler_version(ck),
        "audio_target_hz": effective_audio_hz,
        "vision_num_queries": vision_num_queries,
        "vision_pool_mode": vision_pool_mode,
        "delta_flow_target": bool(pick("delta_flow_target", False)),
        "flow_horizons": flow_horizons,
        "v_cut_cos_thresh": float(pick("v_cut_cos_thresh", 0.50) if pick("v_cut_cos_thresh", 0.50) is not None else 0.50),
        "v_flow_huber_beta": float(pick("v_flow_huber_beta", 1.0) if pick("v_flow_huber_beta", 1.0) is not None else 1.0),
        "modality_decoupled_norm": modality_decoupled_norm,
        "modality_lora_rank": modality_lora_rank,
        "modality_kv_lora_rank": modality_kv_lora_rank,
        "cross_modal_infonce_weight": infonce_w,
        "pair_swap_weight": pair_swap_w,
        "audio_num_layers": audio_num_layers,
        "audio_ml_target_mode": audio_ml_target_mode,
        "audio_ml_sample_layers": int(pick("audio_ml_sample_layers", 3) or 3),
        "audio_ml_recon_weight": recon_w,
        "audio_ml_residual_skip": residual_skip,
        "audio_skip_inject_layer": audio_skip_inject_layer,
        "contiguous_text": contiguous_text,
        "vision_state_recon": vision_state_recon,
        "xmodal_v2a_separate_head": xmodal_v2a_separate_head,
        "cross_modal_masked_state": cross_modal_masked_state,
        "xmodal_state_weight": xmodal_state_weight,
        "xmodal_state_nce_weight": xmodal_state_nce_weight,
        "xmodal_state_nce_temp": xmodal_state_nce_temp,
        "xmodal_a2v_centered": xmodal_a2v_centered,
        "leading_space_text": leading_space_text,
        "av_sync_mode": str(pick("av_sync_mode", "crop") or "crop"),
        "ssb_config": str(pick("ssb_config", "both") or "both"),
        "ssb_human_only": bool(pick("ssb_human_only", False)),
        "ssb_weight": float(pick("ssb_weight", 0.0) or 0.0),
        "expresso_weight": float(pick("expresso_weight", 0.0) or 0.0),
        "aux_xmodal_state_weight": float(pick("aux_xmodal_state_weight", 0.0) or 0.0),
        "aux_xmodal_nce_weight": float(pick("aux_xmodal_nce_weight", 0.0) or 0.0),
    }


def get_model_config(ckpt: dict) -> dict:
    """Backward-compatible alias for resolve_model_config."""
    return resolve_model_config(ckpt)


def load_checkpoint_state_safe(
    model: "MimirV12Live",
    state: dict,
    ckpt_resampler_version: Optional[str] = None,
) -> dict:
    """Load state_dict, cleanly skipping mismatched vision_resampler.* keys.

    Used for v1 -> v2 warm swap and v12 -> v13 (12Hz/4-vis/new-heads) warm starts:
    all matching LLM/audio/flow weights load, while incompatible resampler keys
    and shape-mismatched keys (e.g. changed sensory slot tables or query counts)
    are skipped and logged. Never raises on shape mismatch.
    """
    target = str(getattr(model, "vision_resampler_version", "v1")).lower()
    src = str(ckpt_resampler_version or target).lower()
    has_resampler = getattr(model, "vision_resampler", None) is not None
    model_sd = model.state_dict()
    filtered = {}
    skipped_resampler = []
    skipped_shape = []
    skipped_unexpected = []
    skipped_kv_lora = []
    for k, v in state.items():
        if k not in model_sd:
            if k.startswith("vision_resampler.") and (src != target or not has_resampler):
                skipped_resampler.append(k)
            elif k.startswith("kv_lora_"):
                skipped_kv_lora.append(k)
            else:
                skipped_unexpected.append(k)
            continue
        if k.startswith("vision_resampler.") and (src != target or not has_resampler):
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
    # Newly added per-modality K/V LoRA adapters (zero-initialized warm-add) are
    # expected to be absent when loading a rank=0 checkpoint into a rank>0 model.
    missing_kv_lora = [k for k in missing if k.startswith("kv_lora_")]
    missing_required = [k for k in missing if not k.startswith(frozen_prefixes) and not k.startswith("kv_lora_")]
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
        "skipped_kv_lora_count": len(skipped_kv_lora),
        "skipped_kv_lora_keys": sorted(skipped_kv_lora),
        "missing_kv_lora_count": len(missing_kv_lora),
        "missing_kv_lora_keys": sorted(missing_kv_lora),
        "missing_count": len(missing) - len(missing_kv_lora),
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


def derive_contiguous_causal_labels(
    flat_ids: List[int],
    post_chunks: List[List[int]],
    post_label_chunks: Optional[List[Optional[List[int]]]],
    eot_id: Optional[int],
) -> List[int]:
    """Derive exact causal labels for contiguous post-sensory text tokens.

    Accepts either legacy per-tick label chunks (length 1+len(chunk), slot 0 =
    BOT and slot 1+i = token c[i]) or token-aligned label chunks (length L).
    Prompt predictions stay -100; starting at the last prompt token every
    position predicts the next token, with <eot> as the final target.
    """
    M = len(flat_ids)
    if M == 0:
        return []
    has_any_label = False
    candidates: List[int] = []
    g0 = 0
    for ci, c in enumerate(post_chunks):
        L = len(c)
        lab = None
        if post_label_chunks is not None and ci < len(post_label_chunks):
            lab = post_label_chunks[ci]
        if lab is not None:
            has_any_label = True
            lab = [int(x) for x in lab]
            if len(lab) == L + 1:
                if lab[0] != -100:
                    candidates.append(g0)
                for i in range(L):
                    if lab[1 + i] != -100:
                        candidates.append(g0 + i + 1)
            elif len(lab) == L:
                for i in range(L):
                    if lab[i] != -100:
                        candidates.append(g0 + i + 1)
        g0 += L
    if candidates:
        p_len = max(0, min(candidates))
        active_start = max(0, p_len - 1) if p_len > 0 else 0
    elif has_any_label:
        return [-100] * M
    else:
        active_start = 0
    labels = [-100] * M
    for j in range(active_start, M):
        if j < M - 1:
            labels[j] = int(flat_ids[j + 1])
        else:
            labels[j] = int(eot_id) if eot_id is not None else -100
    return labels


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
        audio_target_hz: float = 0.0,
        vision_num_queries: Optional[int] = None,
        vision_pool_mode: str = "fovea",
        modality_decoupled_norm: bool = False,
        modality_lora_rank: int = 0,
        modality_kv_lora_rank: int = 0,
        cross_modal_infonce_weight: float = 0.0,
        pair_swap_weight: float = 0.0,
        delta_flow_target: bool = False,
        flow_horizons: str = "1",
        audio_num_layers: int = 1,
        audio_ml_target_mode: str = "l12",
        audio_ml_sample_layers: int = 3,
        audio_ml_recon_weight: float = 0.0,
        audio_ml_residual_skip: bool = False,
        audio_skip_inject_layer: int = -1,
        vision_state_recon: bool = False,
        xmodal_v2a_separate_head: bool = False,
        encoder_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.hf_model_name = hf_model_name
        self.max_w_per_tick = max_w_per_tick
        self.load_frozen_encoders = bool(load_frozen_encoders)
        # Frozen DINOv2/WavLM precision: bf16 on GPU (production), fp32 on CPU
        # so CPU live-encoding parity tests and CPU runs keep full precision.
        if encoder_dtype is None:
            encoder_dtype = torch.float32 if not torch.cuda.is_available() else torch.bfloat16
        self.encoder_dtype = encoder_dtype
        self.vision_resampler_version = str(vision_resampler).lower()
        if self.vision_resampler_version not in ("v1", "v2"):
            raise ValueError(f"Unsupported vision_resampler version: {vision_resampler!r} (expected 'v1' or 'v2')")

        # v14 all-layer WavLM + SALMONN-2 MLF (defaults preserve v12/v13 1-layer behavior)
        self.audio_num_layers = int(audio_num_layers or 1)
        if self.audio_num_layers < 1:
            raise ValueError(f"audio_num_layers must be >= 1, got {audio_num_layers}")
        self.audio_ml_target_mode = str(audio_ml_target_mode or "l12").lower()
        if self.audio_ml_target_mode not in ("l12", "all"):
            raise ValueError(f"Unsupported audio_ml_target_mode: {audio_ml_target_mode!r} (expected 'l12' or 'all')")
        if self.audio_ml_target_mode == "all" and self.audio_num_layers < 2:
            raise ValueError("audio_ml_target_mode='all' requires audio_num_layers >= 2")
        self.audio_ml_sample_layers = max(1, int(audio_ml_sample_layers or 3))
        self.audio_ml_recon_weight = float(audio_ml_recon_weight or 0.0)
        if self.audio_ml_recon_weight < 0.0:
            raise ValueError(f"audio_ml_recon_weight must be >= 0, got {audio_ml_recon_weight}")
        self.audio_ml_residual_skip = bool(audio_ml_residual_skip)
        if self.audio_ml_residual_skip and self.audio_num_layers < 2:
            raise ValueError("audio_ml_residual_skip requires audio_num_layers >= 2")
        if self.audio_ml_recon_weight > 0.0 and self.audio_num_layers < 2:
            raise ValueError("audio_ml_recon_weight > 0 requires audio_num_layers >= 2")

        # v13 on-the-fly sensory rate compression (100% backward-compatible defaults)
        self.audio_target_hz = float(audio_target_hz or 0.0)
        if self.audio_num_layers > 1 and self.audio_target_hz <= 0.0:
            self.audio_target_hz = 12.0
        self.effective_audio_hz = 24.0 if self.audio_target_hz <= 0.0 else self.audio_target_hz
        if not (0.0 < self.effective_audio_hz <= 24.0):
            raise ValueError(f"--audio-target-hz must be in (0, 24], got {audio_target_hz}")
        self.N_A = int(round(self.effective_audio_hz * 0.5))
        if self.N_A < 1:
            raise ValueError(f"audio_target_hz={self.effective_audio_hz} yields <1 token per 0.5s tick")
        self.vision_pool_mode = str(vision_pool_mode or "fovea").lower()
        if self.vision_pool_mode not in ("fovea", "pool2x2"):
            raise ValueError(f"Unsupported vision_pool_mode: {vision_pool_mode!r}")
        if vision_num_queries is None:
            vision_num_queries = 16
        self.N_V = int(vision_num_queries)
        if self.vision_pool_mode == "pool2x2" and self.N_V != 4:
            raise ValueError("vision_pool_mode='pool2x2' requires vision_num_queries=4")
        if self.N_V not in (1, 4, 16):
            raise ValueError(f"vision_num_queries must be 1, 4 or 16, got {self.N_V}")
        self.N_SENSORY = self.N_V + self.N_A
        self.delta_flow_target = bool(delta_flow_target)
        self.flow_horizons = str(flow_horizons or "1")
        self.modality_decoupled_norm = bool(modality_decoupled_norm)
        self.modality_lora_rank = int(modality_lora_rank or 0)
        self.modality_kv_lora_rank = int(modality_kv_lora_rank or 0)
        if self.modality_kv_lora_rank < 0:
            raise ValueError(f"modality_kv_lora_rank must be >= 0, got {modality_kv_lora_rank}")
        self.cross_modal_infonce_weight = float(cross_modal_infonce_weight or 0.0)
        self.pair_swap_weight = float(pair_swap_weight or 0.0)
        self.vision_state_recon = bool(vision_state_recon)
        self.xmodal_v2a_separate_head = bool(xmodal_v2a_separate_head)

        # 1. Frozen live self-supervised encoders (bf16, no_grad).
        # Consumer mode (load_frozen_encoders=False) skips both encoders completely
        # (~1.8 GB VRAM saved per GPU) and consumes pre-extracted v_patches / a_feats.
        if self.load_frozen_encoders:
            self.dino = AutoModel.from_pretrained(dino_name, dtype=self.encoder_dtype)
            self.dino.eval()
            for p in self.dino.parameters():
                p.requires_grad = False

            self.wavlm = WavLMModel.from_pretrained(wavlm_name, dtype=self.encoder_dtype)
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
        self.audio_skip_inject_layer = int(audio_skip_inject_layer)
        if self.audio_skip_inject_layer < -1:
            raise ValueError(f"audio_skip_inject_layer must be -1 or >= 0, got {audio_skip_inject_layer}")
        if self.audio_skip_inject_layer >= 0:
            n_llm_layers = int(getattr(self.llm.config, "num_hidden_layers", 0))
            if self.audio_skip_inject_layer >= n_llm_layers:
                raise ValueError(
                    f"audio_skip_inject_layer={self.audio_skip_inject_layer} out of range for "
                    f"{n_llm_layers} LLM layers (0..{max(0, n_llm_layers - 1)})"
                )

        # 3. Learned sensory front-ends (replace dumb pooling!)
        if self.vision_pool_mode == "pool2x2":
            # Direct 2x2 spatial average pool of the 16x16 DINOv2 patch grid -> 4 tokens.
            self.vision_resampler = None
            self.pool2x2_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, self.d_model))
        else:
            if self.vision_resampler_version == "v2":
                self.vision_resampler = FovealAttentionResamplerV2(n_queries=self.N_V, in_dim=768, d_model=self.d_model, n_heads=8)
            else:
                self.vision_resampler = FovealAttentionResampler(n_queries=self.N_V, in_dim=768, d_model=self.d_model, n_heads=8)
        # v14 SALMONN-2 MLF (multi-layer WavLM L0..L12) replaces the 1-layer Conv1D projector.
        self.audio_layer_norms = None
        self.audio_mlf = None
        self.audio_mlf_norm = None
        self.audio_layer_emb = None
        self.audio_horizon_emb = None
        self.audio_ml_recon_head = None
        self.xmodal_v2a_state_head = None
        self.vision_state_recon_head = None
        self.audio_skip_proj = None
        self.audio_skip_norm = None
        self.audio_skip_gate = None
        if self.audio_num_layers > 1:
            self.audio_conv = None
            self.audio_proj = None
            L = self.audio_num_layers
            self.audio_layer_norms = nn.ModuleList([nn.LayerNorm(768) for _ in range(L)])
            self.audio_mlf = nn.Sequential(
                nn.Linear(L * 768, 1536),
                nn.GELU(),
                nn.Linear(1536, self.d_model),
            )
            self.audio_mlf_norm = RMSNorm(self.d_model)
            if self.audio_ml_target_mode == "all":
                self.audio_layer_emb = nn.Embedding(L, self.d_model)
                horizons = self.parse_flow_horizons()
                self.audio_horizon_emb = nn.Embedding(max(horizons), self.d_model)
            if self.audio_ml_recon_weight > 0.0:
                self.audio_ml_recon_head = nn.Linear(self.d_model, L * 768)
            if self.audio_ml_residual_skip:
                self.audio_skip_proj = nn.Linear(L * 768, self.d_model)
                self.audio_skip_norm = RMSNorm(self.d_model)
                self.audio_skip_gate = nn.Parameter(torch.full((1,), 0.1))
        else:
            self.audio_conv = nn.Conv1d(768, 768, kernel_size=3, stride=2, padding=1)
            self.audio_proj = nn.Sequential(nn.LayerNorm(768), nn.SiLU(), nn.Linear(768, self.d_model))

        # Optional v15b decoupled V->A_t cross-modal state head. When enabled,
        # Deaf-mode V->A_t state prediction + tick InfoNCE use ONLY this MLP,
        # never touching Full-mode audio_ml_recon_head (keeps a_recon intact).
        if self.xmodal_v2a_separate_head:
            L_v2a = max(1, int(self.audio_num_layers))
            self.xmodal_v2a_state_head = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, L_v2a * 768),
            )

        # Optional v15 cross-modal masked STATE head: predict current normalized
        # DINOv2 pooled visual state V_t from masked vision hidden states.
        if self.vision_state_recon:
            self.vision_state_recon_head = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, 768),
            )

        # 4. Slot / mask / BOT embeddings
        self.sensory_slot_emb = nn.Parameter(torch.randn(self.N_SENSORY, self.d_model) * 0.02)
        self.w_subpos_emb = nn.Parameter(torch.randn(max_w_per_tick + 2, self.d_model) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(3, self.d_model) * 0.02)
        self.bot_token = nn.Parameter(torch.randn(1, self.d_model) * 0.02)
        self.in_drop = nn.Dropout(0.05)

        # Optional modality-decoupled input norms + lightweight per-modality input LoRA.
        # Created only behind flags so default state_dict is 100% v12-identical.
        if self.modality_decoupled_norm:
            self.modality_norms = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(3)])
        if self.modality_lora_rank > 0:
            self.modality_lora_down = nn.ModuleList([nn.Linear(self.d_model, self.modality_lora_rank, bias=False) for _ in range(3)])
            self.modality_lora_up = nn.ModuleList([nn.Linear(self.modality_lora_rank, self.d_model, bias=False) for _ in range(3)])
            for up in self.modality_lora_up:
                nn.init.zeros_(up.weight)

        # Optional MaLoRA-style per-modality K/V LoRA adapters on every LLM layer.
        # Rank 0 (default) creates ZERO parameters -> 100% identical state_dict.
        # Rank > 0 adds separate V/A experts (up zero-init => exact identity at step 0).
        if self.modality_kv_lora_rank > 0:
            layers = getattr(getattr(self.llm, "model", None), "layers", None)
            if not layers:
                raise ValueError("modality_kv_lora_rank > 0 requires self.llm.model.layers")
            r = self.modality_kv_lora_rank
            attn0 = layers[0].self_attn
            k_out = int(attn0.k_proj.out_features)
            v_out = int(attn0.v_proj.out_features)
            llm_dtype = next(self.llm.parameters()).dtype

            def _kv_down():
                return nn.Linear(self.d_model, r, bias=False).to(dtype=llm_dtype)

            def _kv_up(out_dim):
                lin = nn.Linear(r, out_dim, bias=False).to(dtype=llm_dtype)
                nn.init.zeros_(lin.weight)
                return lin

            n_layers = len(layers)
            self.kv_lora_k_down = nn.ModuleList(
                [nn.ModuleList([_kv_down(), _kv_down()]) for _ in range(n_layers)]
            )
            self.kv_lora_k_up = nn.ModuleList(
                [nn.ModuleList([_kv_up(k_out), _kv_up(k_out)]) for _ in range(n_layers)]
            )
            self.kv_lora_v_down = nn.ModuleList(
                [nn.ModuleList([_kv_down(), _kv_down()]) for _ in range(n_layers)]
            )
            self.kv_lora_v_up = nn.ModuleList(
                [nn.ModuleList([_kv_up(v_out), _kv_up(v_out)]) for _ in range(n_layers)]
            )

        # 5. Parallel per-slot Continuous Flow Heads (predict frozen DINOv2 4x4 delta & frozen 24Hz WavLM!)
        self.vision_flow_head = FlowMatchingHead(self.d_model, 768, 640, 3)
        self.audio_flow_head = FlowMatchingHead(self.d_model, 768, 640, 3)

        # 6. Optional v13 auxiliary cross-modal heads (created only when enabled).
        if self.cross_modal_infonce_weight > 0.0:
            self.infonce_proj_dim = 256
            self.v_infonce_proj = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.infonce_proj_dim))
            self.a_infonce_proj = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.infonce_proj_dim))
        if self.pair_swap_weight > 0.0:
            self.pair_swap_head = nn.Sequential(
                nn.LayerNorm(2 * self.d_model),
                nn.Linear(2 * self.d_model, self.d_model),
                nn.SiLU(),
                nn.Linear(self.d_model, 1),
            )

        # ImageNet normalization buffers for DINOv2
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def patches_to_flow_target(self, patches: torch.Tensor) -> torch.Tensor:
        """patches: [N, 256, 768] -> frozen spatial grid target [N, N_V, 768].

        For N_V=16 this is the original 4x4 grid of 4x4-patch cells. For N_V=4
        it is a 2x2 grid of 8x8-patch cells. Per-token LayerNorm keeps scale std=1.
        """
        n = patches.shape[0]
        g = int(round(math.sqrt(self.N_V)))
        if g * g != self.N_V or 16 % g != 0:
            raise ValueError(f"Unsupported N_V={self.N_V}")
        cell = 16 // g
        p4 = patches.float().view(n, g, cell, g, cell, 768).mean(dim=(2, 4)).reshape(n, self.N_V, 768)
        return F.layer_norm(p4, (768,))

    @staticmethod
    def normalize_delta(delta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Normalize a change vector per token by its RMS magnitude: d / (rms + eps)."""
        rms = delta.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        return delta.float() / (rms + eps)

    def vision_tokens_from_patches(self, patches: torch.Tensor, want_attn: bool = False):
        """patches [N, 256, 768] -> (v_in [N, N_V, D], attn_weights_or_None)."""
        if self.vision_pool_mode == "pool2x2":
            n = patches.shape[0]
            pooled = patches.float().view(n, 2, 8, 2, 8, 768).mean(dim=(2, 4)).reshape(n, 4, 768)
            return self.pool2x2_proj(pooled), None
        if want_attn and self.vision_resampler_version == "v2":
            return self.vision_resampler(patches.float(), return_attn=True)
        return self.vision_resampler(patches.float()), None

    def _pool_h48_time(self, h48: torch.Tensor, factor: float, target_len: int) -> torch.Tensor:
        """Resample h48 [B, L, 768] along time by factor (avg_pool exact or area)."""
        x = h48.transpose(1, 2).float()  # [B, 768, L]
        r = float(factor)
        if r >= 1.0 and abs(r - round(r)) < 1e-6:
            k = int(round(r))
            if x.shape[-1] >= target_len * k:
                x = x[..., : target_len * k]
                x = F.avg_pool1d(x, kernel_size=k, stride=k)
                if x.shape[-1] == target_len:
                    return x.transpose(1, 2)
        x = F.interpolate(x, size=target_len, mode="area")
        return x.transpose(1, 2)

    def audio_tokens_from_h48(self, h48: torch.Tensor, S_max: int) -> torch.Tensor:
        """h48 [B, S_max*24, 768] @48Hz -> audio input tokens [B, S_max, N_A, D]."""
        B = h48.shape[0]
        pre_factor = 12.0 / float(self.N_A)
        h_in = self._pool_h48_time(h48, pre_factor, S_max * 2 * self.N_A)
        a_conv = self.audio_conv(h_in.transpose(1, 2)).transpose(1, 2)  # [B, S_max*N_A, 768]
        a_in = self.audio_proj(a_conv).view(B, S_max, self.N_A, self.d_model)
        return a_in

    def audio_target_from_h48(self, h48: torch.Tensor, S_max: int) -> torch.Tensor:
        """h48 [B, S_max*24, 768] @48Hz -> normalized targets [B, S_max, N_A, 768]."""
        B = h48.shape[0]
        tgt_factor = 24.0 / float(self.N_A)
        a_tgt = self._pool_h48_time(h48, tgt_factor, S_max * self.N_A)
        a_tgt = F.layer_norm(a_tgt.float(), (768,))
        return a_tgt.view(B, S_max, self.N_A, 768)

    def audio_target_frames_from_h48(self, h48: torch.Tensor, S_max: int) -> torch.Tensor:
        """h48 [B, S_max*24, 768] -> normalized per-token targets [B, S_max*N_A, 768]."""
        tgt = self.audio_target_from_h48(h48, S_max)
        return tgt.reshape(h48.shape[0], S_max * self.N_A, 768)

    # ------------------------------------------------------------------
    # v14 All-layer WavLM (L0..L12) @ target Hz + SALMONN-2 MLF helpers
    # ------------------------------------------------------------------
    def audio_ml13_from_hidden_states(self, hidden_states, num_ticks: int) -> torch.Tensor:
        """WavLM output_hidden_states (13 x [B,T50,768]) -> [B, T*N_A, L, 768] raw pooled frames.

        Matches the A4000 cache producer exactly: stack over layers, interpolate time
        to T*24 (48 Hz), then avg-pool by 24/N_A (4x for 12 Hz -> 6 frames/tick).
        """
        if hidden_states is None:
            raise RuntimeError("WavLM did not return hidden_states")
        hs = list(hidden_states)
        L = self.audio_num_layers
        if len(hs) != L:
            raise ValueError(f"WavLM returned {len(hs)} hidden states but audio_num_layers={L}")
        st = torch.stack([h.float() for h in hs], dim=-2)  # [B, T50, L, 768]
        B, T50, L2, D = st.shape
        h48 = F.interpolate(
            st.reshape(B, T50, L2 * D).transpose(1, 2),
            size=int(num_ticks) * 24,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)  # [B, T*24, L*768]
        pooled = self._pool_h48_time(h48, 24.0 / float(self.N_A), int(num_ticks) * self.N_A)
        return pooled.reshape(B, int(num_ticks) * self.N_A, L2, D)

    @staticmethod
    def _module_dtype(mod: Optional[nn.Module]) -> torch.dtype:
        if mod is None:
            return torch.float32
        try:
            return next(mod.parameters()).dtype
        except StopIteration:
            return torch.float32

    @staticmethod
    def _match_cached_feature_precision(
        x: torch.Tensor,
        *,
        on_cuda: Optional[bool] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Round live frozen-encoder features exactly like the fp16 cache contract.

        FeatureEncoder._to_cache_fp16 does fp32 -> bf16 -> fp16 on CUDA, so live
        extractors must apply the same bf16 intermediate (raw fp32 -> fp16 differs
        by up to ~3e-2 on CUDA). On CPU, where encoders run in fp32, keep the
        direct fp32 -> fp16 cast (no bf16 intermediate), identical to the cache.
        """
        if on_cuda is None:
            on_cuda = x.device.type == "cuda"
        if on_cuda:
            x = x.to(torch.bfloat16)
        out = x.to(torch.float16)
        if out_dtype is not None:
            out = out.to(out_dtype)
        return out

    @torch.no_grad()
    def extract_live_audio_ml13(self, wav: torch.Tensor, num_ticks: int) -> torch.Tensor:
        """wav [B, L] @16kHz -> raw pooled all-layer frames [B, T*N_A, L, 768] (float32)."""
        if self.wavlm is None:
            raise RuntimeError("WavLM is not loaded (load_frozen_encoders=False); pass a_ml13 instead.")
        dtype = self._module_dtype(self.wavlm)
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(wav.is_cuda))
        with ctx:
            out = self.wavlm(wav.to(dtype), output_hidden_states=True)
        raw = self.audio_ml13_from_hidden_states(out.hidden_states, num_ticks)
        # Match FeatureEncoder._to_cache_fp16 exactly: on CUDA round bf16 -> fp16
        # before widening back to float32; on CPU direct fp32 -> fp16 like the cache.
        return self._match_cached_feature_precision(raw, out_dtype=torch.float32)

    def _coerce_ml13_frames(self, a_ml_raw: torch.Tensor, need_frames: int) -> torch.Tensor:
        """Normalize accepted multi-layer layouts to [B, >=need_frames, L, 768] float."""
        L = self.audio_num_layers
        x = a_ml_raw.float()
        if x.ndim == 5:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3], x.shape[4])
        elif x.ndim == 4 and x.shape[-1] == L * 768 and x.shape[-2] != L:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], L, 768)
        elif x.ndim == 3 and x.shape[-1] == L * 768:
            x = x.reshape(x.shape[0], x.shape[1], L, 768)
        elif x.ndim == 2:
            x = x.reshape(x.shape[0], x.shape[1], L, 768)
        if x.ndim != 4:
            raise ValueError(f"Unsupported multi-layer audio shape {tuple(a_ml_raw.shape)}; expected [B,T,L,768] or [B,S,N_A,L,768]")
        return x[:, : int(need_frames)]

    def normalize_audio_ml13(self, a_ml_raw: torch.Tensor, S_max: int) -> torch.Tensor:
        """Raw [B, >=S*N_A, L, 768] -> per-layer-LN current frames [B, S, N_A, L, 768]."""
        L = self.audio_num_layers
        B = a_ml_raw.shape[0]
        frames = self._coerce_ml13_frames(a_ml_raw, int(S_max) * self.N_A)
        frames = frames.reshape(B, int(S_max), self.N_A, L, 768)
        normed = torch.stack(
            [F.layer_norm(frames[..., l, :], (768,)) for l in range(L)], dim=-2
        )
        return normed

    def audio_tokens_from_ml13(self, a_ml_raw: torch.Tensor, S_max: int):
        """Raw [B, >=S*N_A, L, 768] -> (a_in [B,S,N_A,D], skip [B,S,N_A,D] or None).

        SALMONN-2 MLF: independent per-layer LayerNorm(768) -> concat -> bottleneck
        MLP -> RMSNorm. Produces the exact same N_A tokens/tick (0 extra tokens).
        """
        if self.audio_num_layers <= 1:
            raise RuntimeError("audio_tokens_from_ml13 requires audio_num_layers > 1")
        L = self.audio_num_layers
        B = a_ml_raw.shape[0]
        frames = self._coerce_ml13_frames(a_ml_raw, int(S_max) * self.N_A)
        frames = frames.reshape(B, int(S_max), self.N_A, L, 768)
        per_layer = [self.audio_layer_norms[i](frames[..., i, :]) for i in range(L)]
        a_cat = torch.stack(per_layer, dim=-2).flatten(-2)  # [B,S,N_A,L*768]
        a_in = self.audio_mlf_norm(self.audio_mlf(a_cat))
        skip = None
        if self.audio_skip_proj is not None:
            skip = self.audio_skip_gate * self.audio_skip_norm(self.audio_skip_proj(a_cat))
        return a_in, skip

    def select_audio_ml_layers(self, device) -> List[int]:
        """Layer subset for delta flow: random k in training, deterministic k in eval."""
        L = self.audio_num_layers
        k = min(self.audio_ml_sample_layers, L)
        if k >= L:
            return list(range(L))
        if self.training:
            return torch.randperm(L, device=device)[:k].tolist()
        if k == 1:
            return [L - 1]
        return sorted(set(int(round(i * (L - 1) / (k - 1))) for i in range(k)))

    def apply_input_adapters(self, x: torch.Tensor, mod_type: torch.Tensor) -> torch.Tensor:
        """Apply optional modality-decoupled LayerNorm + per-modality input LoRA."""
        if not self.modality_decoupled_norm and self.modality_lora_rank <= 0:
            return x
        out = x
        if self.modality_decoupled_norm:
            n0 = self.modality_norms[0](out)
            n1 = self.modality_norms[1](out)
            n2 = self.modality_norms[2](out)
            out = torch.where((mod_type == CH_VISION).unsqueeze(-1), n0,
                              torch.where((mod_type == CH_AUDIO).unsqueeze(-1), n1, n2))
        if self.modality_lora_rank > 0:
            d0 = self.modality_lora_up[0](self.modality_lora_down[0](out))
            d1 = self.modality_lora_up[1](self.modality_lora_down[1](out))
            d2 = self.modality_lora_up[2](self.modality_lora_down[2](out))
            delta = torch.where((mod_type == CH_VISION).unsqueeze(-1), d0,
                                torch.where((mod_type == CH_AUDIO).unsqueeze(-1), d1, d2))
            out = out + delta
        return out

    def _install_kv_lora_hooks(self, mod_type: torch.Tensor) -> List[object]:
        """Install temporary per-modality K/V LoRA hooks on every attention layer.

        Vision (CH_VISION) and Audio (CH_AUDIO) tokens each get their own
        d_model -> r -> kv_dim adapter; CH_TEXT k_proj/v_proj stay untouched.
        Caller must remove every returned handle in a finally block.
        """
        hooks: List[object] = []
        if self.modality_kv_lora_rank <= 0:
            return hooks
        layers = self.llm.model.layers
        for li, layer in enumerate(layers):
            for pname, attr_prefix in (("k_proj", "k"), ("v_proj", "v")):
                proj = getattr(layer.self_attn, pname)
                downs = getattr(self, f"kv_lora_{attr_prefix}_down")[li]
                ups = getattr(self, f"kv_lora_{attr_prefix}_up")[li]
                for expert, mod_id in enumerate((CH_VISION, CH_AUDIO)):
                    down_m = downs[expert]
                    up_m = ups[expert]

                    def _hook(module, inputs, output, down_m=down_m, up_m=up_m, mod_id=mod_id):
                        x = inputs[0]
                        mask = (mod_type == mod_id).unsqueeze(-1).to(device=x.device, dtype=x.dtype)
                        delta = up_m(down_m(x * mask)) * mask
                        if isinstance(output, tuple):
                            return (output[0] + delta,) + output[1:]
                        return output + delta

                    hooks.append(proj.register_forward_hook(_hook))
        return hooks

    def parse_flow_horizons(self) -> List[int]:
        hs = []
        for part in str(self.flow_horizons).split(","):
            part = part.strip()
            if not part:
                continue
            h = int(part)
            if h >= 1:
                hs.append(h)
        return sorted(set(hs)) or [1]

    @torch.no_grad()
    def extract_live_vision(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """frames: [N_frames, 3, 224, 224] in [0, 1] -> (patches [N, 256, 768], target [N, N_V, 768])."""
        if self.dino is None:
            raise RuntimeError("DINOv2 is not loaded (load_frozen_encoders=False); pass pre-extracted v_patches instead.")
        dtype = self._module_dtype(self.dino)
        x = (frames.float() - self.img_mean) / self.img_std
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(frames.is_cuda))
        with ctx:
            out = self.dino(pixel_values=x.to(dtype)).last_hidden_state  # [N, 261, 768]
        patches = out[:, 5:, :]  # skip CLS + 4 register tokens -> [N, 256, 768]
        # Match FeatureEncoder._to_cache_fp16 exactly on CUDA (fp32 -> bf16 -> fp16)
        # and direct fp32 -> fp16 on CPU, then cast back to the module dtype.
        patches = self._match_cached_feature_precision(patches, out_dtype=patches.dtype)
        p4 = self.patches_to_flow_target(patches)
        return patches, p4

    @torch.no_grad()
    def extract_live_audio(self, wav: torch.Tensor, num_ticks: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """wav: [B, L] @ 16kHz -> (h48 [B, T*24, 768], target [B, T, N_A, 768])."""
        if self.wavlm is None:
            raise RuntimeError("WavLM is not loaded (load_frozen_encoders=False); pass pre-extracted a_feats instead.")
        dtype = self._module_dtype(self.wavlm)
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(wav.is_cuda))
        with ctx:
            h50 = self.wavlm(wav.to(dtype)).last_hidden_state  # [B, T50, 768]
        # Resample cleanly to exact T * 24 frames (48 Hz); downstream pre-pool yields target Hz.
        h48 = F.interpolate(h50.float().transpose(1, 2), size=num_ticks * 24, mode="linear", align_corners=False).transpose(1, 2)
        # Match FeatureEncoder._to_cache_fp16 exactly: CUDA rounds fp32 -> bf16 -> fp16,
        # CPU direct fp32 -> fp16 (cached a_feats are later widened to float32).
        h48 = self._match_cached_feature_precision(h48)
        a_tgt = self.audio_target_from_h48(h48, num_ticks)
        return h48, a_tgt

    def decode_lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.llm.lm_head(h.to(self.llm.lm_head.weight.dtype))

    @staticmethod
    def flow_loss(head: FlowMatchingHead, cond: torch.Tensor, target: torch.Tensor, num_samples: int = 2, huber_beta: float = 0.0, cond_add: Optional[torch.Tensor] = None) -> torch.Tensor:
        if cond.numel() == 0:
            return cond.sum() * 0.0
        if cond_add is not None:
            cond = cond + cond_add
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

    def _compute_cross_modal_losses(
        self,
        h: torch.Tensor,
        v_tick_pos: List[Tuple[int, int, int]],
        a_tick_pos: List[Tuple[int, int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bidirectional future in-clip hard-negative InfoNCE + in-batch pair-swap loss."""
        zero = h.sum() * 0.0
        l_inf = zero
        l_pair = zero
        if not v_tick_pos or not a_tick_pos:
            return l_inf, l_pair
        device = h.device
        v_meta = [(bi, t) for bi, t, _ in v_tick_pos]
        a_meta = [(bi, t) for bi, t, _ in a_tick_pos]
        v_all = torch.stack([h[bi, st : st + self.N_V].mean(dim=0) for bi, t, st in v_tick_pos], dim=0)
        a_all = torch.stack([h[bi, st : st + self.N_A].mean(dim=0) for bi, t, st in a_tick_pos], dim=0)
        v_by_clip: Dict[int, Dict[int, int]] = {}
        a_by_clip: Dict[int, Dict[int, int]] = {}
        for i, (bi, t) in enumerate(v_meta):
            v_by_clip.setdefault(bi, {})[t] = i
        for i, (bi, t) in enumerate(a_meta):
            a_by_clip.setdefault(bi, {})[t] = i

        if self.cross_modal_infonce_weight > 0.0:
            vp = F.normalize(self.v_infonce_proj(v_all), dim=-1, eps=1e-12)
            ap = F.normalize(self.a_infonce_proj(a_all), dim=-1, eps=1e-12)
            temp = 0.07
            losses = []
            for direction in ("v2a", "a2v"):
                q_all = vp if direction == "v2a" else ap
                k_all = ap if direction == "v2a" else vp
                q_map_all = v_by_clip if direction == "v2a" else a_by_clip
                k_map_all = a_by_clip if direction == "v2a" else v_by_clip
                k_meta = a_meta if direction == "v2a" else v_meta
                for hz in (1, 2):
                    q_idx = []
                    pos_idx = []
                    q_info = []
                    for bi in sorted(q_map_all):
                        if bi not in k_map_all:
                            continue
                        for t, qi in q_map_all[bi].items():
                            kk = k_map_all[bi].get(t + hz)
                            if kk is None:
                                continue
                            q_idx.append(qi)
                            pos_idx.append(kk)
                            q_info.append((bi, t, kk))
                    if not q_idx:
                        continue
                    q = q_all[torch.tensor(q_idx, device=device)]
                    logits = (q @ k_all.t()) / temp
                    mask = torch.zeros_like(logits, dtype=torch.bool)
                    for row, (bi, t, _) in enumerate(q_info):
                        for ki, (kb, kt) in enumerate(k_meta):
                            if kb != bi or abs(kt - t) >= 3 or ki == pos_idx[row]:
                                mask[row, ki] = True
                    logits = logits.masked_fill(~mask, -1e4)
                    tgt = torch.tensor(pos_idx, dtype=torch.long, device=device)
                    losses.append(F.cross_entropy(logits.float(), tgt))
            if losses:
                l_inf = torch.stack(losses).mean()

        if self.pair_swap_weight > 0.0:
            both = sorted(set(v_by_clip) & set(a_by_clip))
            if len(both) >= 2:
                v_clip = torch.stack([v_all[torch.tensor(list(v_by_clip[bi].values()), device=device)].mean(dim=0) for bi in both], dim=0)
                a_clip = torch.stack([a_all[torch.tensor(list(a_by_clip[bi].values()), device=device)].mean(dim=0) for bi in both], dim=0)
                rows = []
                labels = []
                for i in range(len(both)):
                    rows.append(torch.cat([v_clip[i], a_clip[i]], dim=-1))
                    labels.append(0.0)
                swap_flags = torch.rand(len(both), device=device) < 0.25
                if not bool(swap_flags.any().item()):
                    swap_flags[0] = True
                for i in range(len(both)):
                    if bool(swap_flags[i].item()):
                        j = (i + 1) % len(both)
                        rows.append(torch.cat([v_clip[i], a_clip[j]], dim=-1))
                        labels.append(1.0)
                logits = self.pair_swap_head(torch.stack(rows, dim=0)).squeeze(-1).float()
                tgt = torch.tensor(labels, dtype=torch.float32, device=device)
                l_pair = F.binary_cross_entropy_with_logits(logits, tgt)
            else:
                # Keep the auxiliary head in the autograd graph for DDP safety.
                l_pair = zero + 0.0 * sum(p.sum() for p in self.pair_swap_head.parameters())
        return l_inf, l_pair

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
        pure_text_mask: Optional[List[bool]] = None,
        a_ml13: Optional[torch.Tensor] = None,
        a_ml13_12hz: Optional[torch.Tensor] = None,
        contiguous_text_after_sensory: bool = False,
        contiguous_text_label_ids: Optional[List[Optional[List[int]]]] = None,
        skip_aux_flow_mask: Optional[List[bool]] = None,
        cross_modal_masked_flow: bool = False,
        avail_v_mask: Optional[torch.Tensor] = None,
        avail_a_mask: Optional[torch.Tensor] = None,
        drop_text_in_mask: Optional[torch.Tensor] = None,
        cross_modal_masked_state: bool = False,
        cross_modal_state_nce_weight: float = 0.0,
        cross_modal_state_nce_temp: float = 0.07,
        xmodal_a2v_centered: bool = False,
        return_xmodal_state_preds: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Apply Foveal Resampler + Conv1D, pack [S x D], run Transformer & Flow.

        Supports live (frames_list+wavs) and consumer (v_patches_list+a_feats) inputs.
        v13 extensions (all default-off for 100% v12 backward compatibility):
          - audio_target_hz / vision_num_queries / vision_pool_mode (sets N_A/N_V/N_SENSORY)
          - delta_flow_target + flow_horizons (multi-horizon normalized delta targets)
          - cross_modal_infonce_weight / pair_swap_weight auxiliary cross-modal losses
          - pure_text_mask: clips packed with ONLY text slots (true zero sensory tokens)
          - modality_decoupled_norm / modality_lora_rank input adapters
          - v15 cross_modal_masked_flow / avail_*_mask / drop_text_in_mask:
            masked V<->A<->W cross-modal predictive flow (default OFF).
          - v15b cross_modal_masked_state / cross_modal_state_nce_weight / temp:
            masked current-state prediction V->A_t, A->V_t + tick InfoNCE (default OFF).
          - xmodal_a2v_centered: center A->V_t visual state targets per clip
            (V_t - mean(V_clip), L2-normalized, skipping frozen ticks) (default OFF).
        """
        if a_ml13 is None and a_ml13_12hz is not None:
            a_ml13 = a_ml13_12hz
        if a_ml13 is not None:
            device = a_ml13.device
        elif a_feats is not None:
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
        pure_text = [bool(x) for x in pure_text_mask] if pure_text_mask is not None else [False] * B
        if len(pure_text) != B:
            raise ValueError(f"pure_text_mask length {len(pure_text)} != batch size {B}")
        skip_aux = [bool(x) for x in skip_aux_flow_mask] if skip_aux_flow_mask is not None else [False] * B
        if len(skip_aux) != B:
            raise ValueError(f"skip_aux_flow_mask length {len(skip_aux)} != batch size {B}")
        cross_modal_masked_flow = bool(cross_modal_masked_flow)
        cross_modal_masked_state = bool(cross_modal_masked_state)
        cross_modal_state_nce_weight = float(cross_modal_state_nce_weight or 0.0)
        cross_modal_state_nce_temp = float(cross_modal_state_nce_temp or 0.07)
        if cross_modal_state_nce_temp <= 0.0:
            raise ValueError(f"cross_modal_state_nce_temp must be > 0, got {cross_modal_state_nce_temp}")
        xmodal_a2v_centered = bool(xmodal_a2v_centered)
        return_xmodal_state_preds = bool(return_xmodal_state_preds)

        def _as_bool_list(x) -> List[bool]:
            if isinstance(x, torch.Tensor):
                vals = x.detach().to("cpu").reshape(-1).tolist()
            else:
                vals = list(x)
            out = [bool(v) for v in vals]
            if len(out) != B:
                raise ValueError(f"availability/text-mask length {len(out)} != batch size {B}")
            return out

        if avail_a_mask is not None:
            avail_a = _as_bool_list(avail_a_mask)
        elif cross_modal_masked_flow or cross_modal_masked_state:
            # Assume real audio unless the caller explicitly marks clips silent.
            avail_a = [not pure_text[i] for i in range(B)]
        else:
            avail_a = [
                (not pure_text[i])
                and (not (drop_a_mask is not None and bool(drop_a_mask[i].item())))
                for i in range(B)
            ]
        if drop_text_in_mask is not None:
            drop_text_in = _as_bool_list(drop_text_in_mask)
        else:
            drop_text_in = [False] * B
        avail_v = _as_bool_list(avail_v_mask) if avail_v_mask is not None else None
        effective_S_ticks = [0 if pure_text[i] else S_ticks[i] for i in range(B)]
        S_max = max(effective_S_ticks) if effective_S_ticks else 0
        want_v_div = (
            self.vision_pool_mode == "fovea"
            and self.vision_resampler_version == "v2"
            and v_query_div_weight > 0.0
        )
        l_v_div = torch.zeros((), device=device, dtype=torch.float32)

        # 1. Audio encoding: live WavLM (single or all-13 layers) OR pre-extracted features.
        audio_ml_norm_all = None
        a_skip_flat = None
        if S_max <= 0:
            a_in_all = torch.zeros((B, 0, self.N_A, D), device=device, dtype=torch.float32)
            a_tgt_all = torch.zeros((B, 0, self.N_A, 768), device=device, dtype=torch.float32)
        elif self.audio_num_layers > 1:
            need_frames = S_max * self.N_A
            if a_ml13 is not None:
                raw_ml = self._coerce_ml13_frames(a_ml13.to(device, non_blocking=True), need_frames)
            elif a_feats is not None:
                raw_ml = self._coerce_ml13_frames(a_feats.to(device, non_blocking=True), need_frames)
            else:
                if wavs is None:
                    raise ValueError("audio_num_layers > 1 requires a_ml13, a_feats or live wavs")
                # Encode each clip at its own exact tick length so WavLM context matches
                # the per-clip cached a_ml13 even in variable-length batches, then pad
                # the raw frames to the batch max.
                L_ml = self.audio_num_layers
                raw_ml = torch.zeros((B, need_frames, L_ml, 768), device=device, dtype=torch.float32)
                groups: Dict[int, List[int]] = {}
                for bi in range(B):
                    if pure_text[bi] or int(S_ticks[bi]) <= 0:
                        continue
                    if drop_a_mask is not None and bool(drop_a_mask[bi].item()):
                        if not ((cross_modal_masked_flow or cross_modal_masked_state) and avail_a[bi]):
                            continue
                    groups.setdefault(int(S_ticks[bi]), []).append(bi)
                for Tlen, idxs in groups.items():
                    sub_wav = torch.zeros((len(idxs), Tlen * 8000), dtype=wavs.dtype, device=wavs.device)
                    for k, bi in enumerate(idxs):
                        n = min(int(wavs.shape[1]), Tlen * 8000)
                        if n > 0:
                            sub_wav[k, :n] = wavs[bi, :n]
                    sub_raw = self.extract_live_audio_ml13(sub_wav, Tlen)
                    nf = min(int(sub_raw.shape[1]), need_frames)
                    for k, bi in enumerate(idxs):
                        raw_ml[bi, :nf] = sub_raw[k, :nf].to(device=device, dtype=raw_ml.dtype)
            if raw_ml.shape[1] < need_frames:
                raise ValueError(
                    f"multi-layer audio has {raw_ml.shape[1]} frames, need {need_frames} for {S_max} sensory ticks"
                )
            a_in_all, a_skip_flat = self.audio_tokens_from_ml13(raw_ml, S_max)
            audio_ml_norm_all = self.normalize_audio_ml13(raw_ml, S_max)
            # Backward-compatible default L12 target (used for l12 mode / aux horizon).
            a_tgt_all = audio_ml_norm_all[..., -1, :]
        elif a_feats is not None:
            need_a = S_max * 24
            if a_feats.shape[1] < need_a:
                raise ValueError(f"a_feats has {a_feats.shape[1]} frames, need {need_a} for {S_max} sensory ticks")
            h48 = a_feats[:, :need_a].to(device, non_blocking=True).float()
            a_in_all = self.audio_tokens_from_h48(h48, S_max)
            a_tgt_all = self.audio_target_from_h48(h48, S_max)
        else:
            if wavs is None:
                raise ValueError("live audio requires wavs tensor")
            need_a = S_max * 24
            h48 = torch.zeros((B, need_a, 768), device=device, dtype=torch.float32)
            groups = {}
            for bi in range(B):
                if pure_text[bi] or int(S_ticks[bi]) <= 0:
                    continue
                if drop_a_mask is not None and bool(drop_a_mask[bi].item()):
                    if not ((cross_modal_masked_flow or cross_modal_masked_state) and avail_a[bi]):
                        continue
                groups.setdefault(int(S_ticks[bi]), []).append(bi)
            for Tlen, idxs in groups.items():
                sub_wav = torch.zeros((len(idxs), Tlen * 8000), dtype=wavs.dtype, device=wavs.device)
                for k, bi in enumerate(idxs):
                    n = min(int(wavs.shape[1]), Tlen * 8000)
                    if n > 0:
                        sub_wav[k, :n] = wavs[bi, :n]
                sub_h, _ = self.extract_live_audio(sub_wav, Tlen)
                nf = min(int(sub_h.shape[1]), need_a)
                for k, bi in enumerate(idxs):
                    h48[bi, :nf] = sub_h[k, :nf].to(device=device, dtype=torch.float32)
            a_in_all = self.audio_tokens_from_h48(h48, S_max)
            a_tgt_all = self.audio_target_from_h48(h48, S_max)

        # 2. Vision encoding: live DINOv2 OR pre-extracted patches -> fovea/pool2x2 tokens.
        flat_frames = []
        v_slices = []
        offset = 0
        if v_patches_list is not None:
            flat_patches = []
            for bi in range(B):
                vp = v_patches_list[bi]
                if (not pure_text[bi]) and vp is not None and vp.shape[0] > 0 and S_ticks[bi] > 0:
                    n_f = min(vp.shape[0], S_ticks[bi])
                    flat_patches.append(vp[:n_f].to(device, non_blocking=True))
                    v_slices.append((offset, offset + n_f))
                    offset += n_f
                else:
                    v_slices.append(None)
            if flat_patches:
                all_p = torch.cat(flat_patches, dim=0).float()
                v_tgt_flat = self.patches_to_flow_target(all_p)
                if want_v_div:
                    v_in_flat, v_attn2 = self.vision_tokens_from_patches(all_p, want_attn=True)
                    l_v_div = query_diversity_loss(v_attn2).to(device)
                else:
                    v_in_flat, _ = self.vision_tokens_from_patches(all_p)
            else:
                v_in_flat = a_in_all.new_zeros((0, self.N_V, D))
                v_tgt_flat = a_tgt_all.new_zeros((0, self.N_V, 768))
        else:
            for bi in range(B):
                fr = frames_list[bi] if frames_list is not None else None
                if (not pure_text[bi]) and fr is not None and fr.shape[0] > 0 and S_ticks[bi] > 0:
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
                    v_in_flat, v_attn2 = self.vision_tokens_from_patches(v_patches, want_attn=True)
                    l_v_div = query_diversity_loss(v_attn2).to(device)
                else:
                    v_in_flat, _ = self.vision_tokens_from_patches(v_patches)
            else:
                v_in_flat = a_in_all.new_zeros((0, self.N_V, D))
                v_tgt_flat = a_tgt_all.new_zeros((0, self.N_V, 768))

        if avail_v is None:
            avail_v = [
                (not pure_text[i]) and (v_slices[i] is not None)
                for i in range(B)
            ]

        # Normalized DINOv2 pooled visual state V_t targets (mean over N_V foveal
        # tokens per frame followed by LayerNorm), only needed for state prediction.
        if v_tgt_flat.numel() > 0:
            v_state_tgt_flat = F.layer_norm(v_tgt_flat.float().mean(dim=1), (768,))
        else:
            v_state_tgt_flat = v_tgt_flat.float().new_zeros((0, 768))
        # Optional v15 clip-centered visual dynamics targets for A->V_t:
        # subtract the clip mean (removes static room/clothing) and L2-normalize;
        # ticks whose residual norm is < 1e-4 (frozen frames) are skipped cleanly.
        v_state_dyn_flat = None
        v_state_dyn_active = None
        if xmodal_a2v_centered and v_state_tgt_flat.numel() > 0:
            v_state_dyn_flat = torch.zeros_like(v_state_tgt_flat)
            v_state_dyn_active = torch.zeros(v_state_tgt_flat.shape[0], device=device, dtype=torch.bool)
            for bi in range(B):
                sl = v_slices[bi]
                if sl is None:
                    continue
                s0, s1 = int(sl[0]), int(sl[1])
                if s1 <= s0:
                    continue
                clip_v = v_state_tgt_flat[s0:s1].float()
                dyn = clip_v - clip_v.mean(dim=0, keepdim=True)
                dyn_norm = torch.linalg.vector_norm(dyn, dim=-1)
                active = dyn_norm >= 1e-4
                dyn_unit = F.normalize(dyn, dim=-1, eps=1e-6) * active.to(dyn.dtype).unsqueeze(-1)
                v_state_dyn_flat[s0:s1] = dyn_unit.to(v_state_dyn_flat.dtype)
                v_state_dyn_active[s0:s1] = active

        # 3. Pack unified [B, S, D] sequence
        emb_layer = self.llm.get_input_embeddings()
        out_dtype = emb_layer.weight.dtype
        v_in_flat = v_in_flat.to(out_dtype)
        a_in_all = a_in_all.to(out_dtype)

        seq_lens = []
        used_ticks_list = []
        contiguous_mode = bool(contiguous_text_after_sensory)
        contig_ids: List[List[int]] = [[] for _ in range(B)]
        contig_labels: List[List[int]] = [[] for _ in range(B)]
        contig_keep: List[int] = [0] * B
        if contiguous_mode:
            for bi in range(B):
                S_idx = int(S_ticks[bi])
                chunks_all = (
                    tick_text_ids[bi]
                    if (tick_text_ids is not None and bi < len(tick_text_ids))
                    else []
                )
                post_chunks = (
                    [list(ch or []) for ch in chunks_all[S_idx:]]
                    if S_idx < len(chunks_all)
                    else []
                )
                flat_ids = [int(t) for ch in post_chunks for t in ch]
                explicit = None
                if contiguous_text_label_ids is not None and bi < len(contiguous_text_label_ids):
                    explicit = contiguous_text_label_ids[bi]
                if explicit is not None:
                    labs = [int(x) for x in explicit]
                    if len(labs) != len(flat_ids):
                        raise ValueError(
                            f"contiguous_text_label_ids[{bi}] length {len(labs)} != flat text tokens {len(flat_ids)}"
                        )
                else:
                    post_labs_raw = None
                    if tick_text_label_ids is not None and bi < len(tick_text_label_ids):
                        post_labs_raw = list(tick_text_label_ids[bi][S_idx:])
                    labs = derive_contiguous_causal_labels(
                        flat_ids, post_chunks, post_labs_raw, eot_id
                    )
                contig_ids[bi] = flat_ids
                contig_labels[bi] = labs
                S_pack = 0 if pure_text[bi] else S_idx
                sens_len = S_pack * (self.N_SENSORY + 1)
                if max_seq_len > 0:
                    keep = max(0, min(len(flat_ids), max_seq_len - sens_len))
                else:
                    keep = len(flat_ids)
                contig_keep[bi] = keep
                seq_lens.append(max(1, sens_len + keep))
                used_ticks_list.append(S_pack)
        else:
            for bi in range(B):
                T = ticks_per_clip[bi]
                s = 0; uT = 0
                n_sens_slots = 0 if pure_text[bi] else self.N_SENSORY
                for t in range(T):
                    w_t = tick_text_ids[bi][t][: self.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
                    need = n_sens_slots + 1 + len(w_t)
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
        contig_mask = torch.zeros(B, S, device=device, dtype=torch.bool)
        tgt_w_ids = torch.full((B, S), -100, device=device, dtype=torch.long)

        horizons = self.parse_flow_horizons()
        v_tgts = {hz: torch.zeros(B, S, 768, device=device, dtype=torch.float32) for hz in horizons}
        v_masks = {hz: torch.zeros(B, S, device=device, dtype=torch.bool) for hz in horizons}
        a_tgts = {hz: torch.zeros(B, S, 768, device=device, dtype=torch.float32) for hz in horizons}
        a_prev = {hz: torch.zeros(B, S, 768, device=device, dtype=torch.float32) for hz in horizons}
        a_masks = {hz: torch.zeros(B, S, device=device, dtype=torch.bool) for hz in horizons}
        ml_all_mode = (self.audio_num_layers > 1 and self.audio_ml_target_mode == "all")
        sel_ml_layers = self.select_audio_ml_layers(device) if ml_all_mode else []
        a_tgts_ml = {
            hz: {int(l): torch.zeros(B, S, 768, device=device, dtype=torch.float32) for l in sel_ml_layers}
            for hz in horizons
        }
        skip_seq = (
            torch.zeros(B, S, D, device=device, dtype=out_dtype)
            if a_skip_flat is not None else None
        )
        a_horizon = max(0, int(a_flow_horizon_ticks))
        tgt_a_h = torch.zeros(B, S, 768, device=device, dtype=torch.float32) if a_horizon > 0 else None
        has_tgt_a_h = torch.zeros(B, S, device=device, dtype=torch.bool) if a_horizon > 0 else None
        if cross_modal_masked_flow:
            v2a_tgts = {hz: torch.zeros(B, S, 768, device=device, dtype=torch.float32) for hz in horizons}
            v2a_masks = {hz: torch.zeros(B, S, device=device, dtype=torch.bool) for hz in horizons}
            a2v_tgts = {hz: torch.zeros(B, S, 768, device=device, dtype=torch.float32) for hz in horizons}
            a2v_masks = {hz: torch.zeros(B, S, device=device, dtype=torch.bool) for hz in horizons}
            v2a_tgts_ml = (
                {
                    hz: {
                        int(l): torch.zeros(B, S, 768, device=device, dtype=torch.float32)
                        for l in sel_ml_layers
                    }
                    for hz in horizons
                }
                if ml_all_mode
                else {}
            )
        else:
            v2a_tgts = v2a_masks = a2v_tgts = a2v_masks = v2a_tgts_ml = None

        m_vis = self.mask_tokens[CH_VISION].to(out_dtype)
        m_aud = self.mask_tokens[CH_AUDIO].to(out_dtype)
        bot_e = self.bot_token[0].to(out_dtype)
        n_v_pairs = 0
        n_v_cuts = 0
        v_tick_pos: List[Tuple[int, int, int]] = []
        a_tick_pos: List[Tuple[int, int, int]] = []
        state_v2a_pos: List[Tuple[int, int, int]] = []
        state_a2v_pos: List[Tuple[int, int, int, int]] = []

        for bi in range(B):
            uT = used_ticks_list[bi]
            is_pure = pure_text[bi]
            row_skip_aux = skip_aux[bi]
            v_sl = v_slices[bi]
            has_v = (not is_pure) and (v_sl is not None) and (not (drop_v_mask is not None and bool(drop_v_mask[bi].item())))
            has_a = (not is_pure) and (not (drop_a_mask is not None and bool(drop_a_mask[bi].item())))
            cross_v2a_here = (
                cross_modal_masked_flow
                and has_v
                and (not has_a)
                and bool(avail_a[bi])
                and (not row_skip_aux)
            )
            cross_a2v_here = (
                cross_modal_masked_flow
                and has_a
                and (not has_v)
                and bool(avail_v[bi])
                and (not row_skip_aux)
            )
            cross_v2a_state_here = (
                cross_modal_masked_state
                and has_v
                and (not has_a)
                and bool(avail_a[bi])
                and (not row_skip_aux)
            )
            cross_a2v_state_here = (
                cross_modal_masked_state
                and has_a
                and (not has_v)
                and bool(avail_v[bi])
                and (not row_skip_aux)
            )
            v_clip_in = v_in_flat[v_sl[0] : v_sl[1]] if v_sl is not None else None
            v_clip_tgt = v_tgt_flat[v_sl[0] : v_sl[1]] if v_sl is not None else None
            v_cut_flags = None
            if v_sl is not None and (has_v or cross_a2v_here) and v_cut_cos_thresh >= 0.0 and v_clip_tgt.shape[0] >= 2:
                v_frames = v_clip_tgt.float().mean(dim=1)
                v_cos = F.cosine_similarity(v_frames[1:], v_frames[:-1], dim=-1)
                v_cut_flags = v_cos < float(v_cut_cos_thresh)

            n_sens_here = min(int(S_ticks[bi]), uT)
            pos = 0
            for t in range(uT):
                if not is_pure:
                    # Vision slots
                    if has_v and t < n_sens_here and t < v_clip_in.shape[0]:
                        x[bi, pos : pos + self.N_V] = v_clip_in[t]
                        if not row_skip_aux:
                            for hz in horizons:
                                tt = t + hz
                                if tt < n_sens_here and tt < v_clip_tgt.shape[0]:
                                    nth = 0 if hz == 1 else n_v_pairs
                                    if hz == 1:
                                        n_v_pairs += 1
                                    is_cut = bool(
                                        v_cut_flags is not None
                                        and t < v_cut_flags.shape[0]
                                        and bool(v_cut_flags[t : min(tt, v_cut_flags.shape[0])].any().item())
                                    )
                                    if is_cut:
                                        n_v_cuts += 1
                                    else:
                                        if self.delta_flow_target:
                                            tval = self.normalize_delta(v_clip_tgt[tt] - v_clip_tgt[t])
                                        else:
                                            tval = (v_clip_tgt[tt] - v_clip_tgt[t]) / 0.45
                                        v_tgts[hz][bi, pos : pos + self.N_V] = tval
                                        v_masks[hz][bi, pos : pos + self.N_V] = True
                        v_tick_pos.append((bi, t, pos))
                    else:
                        x[bi, pos : pos + self.N_V] = m_vis
                        if (
                            cross_a2v_state_here
                            and t < n_sens_here
                            and v_clip_tgt is not None
                            and t < v_clip_tgt.shape[0]
                            and v_sl is not None
                            and (v_sl[0] + t) < v_state_tgt_flat.shape[0]
                            and (
                                (not xmodal_a2v_centered)
                                or (
                                    v_state_dyn_active is not None
                                    and (v_sl[0] + t) < v_state_dyn_active.shape[0]
                                    and bool(v_state_dyn_active[v_sl[0] + t].item())
                                )
                            )
                        ):
                            state_a2v_pos.append((bi, t, pos, v_sl[0] + t))
                        if (
                            cross_a2v_here
                            and t < n_sens_here
                            and v_clip_tgt is not None
                            and t < v_clip_tgt.shape[0]
                        ):
                            for hz in horizons:
                                tt = t + hz
                                if tt < n_sens_here and tt < v_clip_tgt.shape[0]:
                                    is_cut = bool(
                                        v_cut_flags is not None
                                        and t < v_cut_flags.shape[0]
                                        and bool(v_cut_flags[t : min(tt, v_cut_flags.shape[0])].any().item())
                                    )
                                    if not is_cut:
                                        tval = self.normalize_delta(v_clip_tgt[tt] - v_clip_tgt[t])
                                        a2v_tgts[hz][bi, pos : pos + self.N_V] = tval
                                        a2v_masks[hz][bi, pos : pos + self.N_V] = True
                    mod_type[bi, pos : pos + self.N_V] = CH_VISION
                    slot_ids[bi, pos : pos + self.N_V] = torch.arange(0, self.N_V, device=device)
                    tick_ids[bi, pos : pos + self.N_V] = t
                    valid_tok[bi, pos : pos + self.N_V] = True
                    pos += self.N_V

                    # Audio slots
                    if has_a and t < n_sens_here and t < a_in_all.shape[1]:
                        a_start = pos
                        x[bi, pos : pos + self.N_A] = a_in_all[bi, t]
                        if skip_seq is not None:
                            skip_seq[bi, pos : pos + self.N_A] = a_skip_flat[bi, t].to(out_dtype)
                        a_tick_pos.append((bi, t, a_start))
                        if not row_skip_aux:
                            for hz in horizons:
                                tt = t + hz
                                if tt < n_sens_here:
                                    if ml_all_mode:
                                        for l in sel_ml_layers:
                                            cur = audio_ml_norm_all[bi, t, :, l, :]
                                            fut = audio_ml_norm_all[bi, tt, :, l, :]
                                            tval = self.normalize_delta(fut - cur)
                                            a_tgts_ml[hz][int(l)][bi, pos : pos + self.N_A] = tval
                                    else:
                                        if self.delta_flow_target:
                                            tval = self.normalize_delta(a_tgt_all[bi, tt] - a_tgt_all[bi, t])
                                            base = torch.zeros_like(tval)
                                        else:
                                            tval = a_tgt_all[bi, tt]
                                            base = a_tgt_all[bi, t]
                                        a_tgts[hz][bi, pos : pos + self.N_A] = tval
                                        a_prev[hz][bi, pos : pos + self.N_A] = base
                                    a_masks[hz][bi, pos : pos + self.N_A] = True
                            if a_horizon > 0 and t + 1 + a_horizon < n_sens_here:
                                tt = t + 1 + a_horizon
                                if self.delta_flow_target or ml_all_mode:
                                    tgt_a_h[bi, pos : pos + self.N_A] = self.normalize_delta(a_tgt_all[bi, tt] - a_tgt_all[bi, t])
                                else:
                                    tgt_a_h[bi, pos : pos + self.N_A] = a_tgt_all[bi, tt]
                                has_tgt_a_h[bi, pos : pos + self.N_A] = True
                    else:
                        x[bi, pos : pos + self.N_A] = m_aud
                        if (
                            cross_v2a_state_here
                            and t < n_sens_here
                            and audio_ml_norm_all is not None
                            and t < audio_ml_norm_all.shape[1]
                        ):
                            state_v2a_pos.append((bi, t, pos))
                        if cross_v2a_here and t < n_sens_here:
                            for hz in horizons:
                                tt = t + hz
                                if tt < n_sens_here:
                                    if ml_all_mode:
                                        for l in sel_ml_layers:
                                            cur = audio_ml_norm_all[bi, t, :, l, :]
                                            fut = audio_ml_norm_all[bi, tt, :, l, :]
                                            v2a_tgts_ml[hz][int(l)][bi, pos : pos + self.N_A] = self.normalize_delta(fut - cur)
                                    else:
                                        tval = self.normalize_delta(a_tgt_all[bi, tt] - a_tgt_all[bi, t])
                                        v2a_tgts[hz][bi, pos : pos + self.N_A] = tval
                                    v2a_masks[hz][bi, pos : pos + self.N_A] = True
                    mod_type[bi, pos : pos + self.N_A] = CH_AUDIO
                    slot_ids[bi, pos : pos + self.N_A] = torch.arange(self.N_V, self.N_SENSORY, device=device)
                    tick_ids[bi, pos : pos + self.N_A] = t
                    valid_tok[bi, pos : pos + self.N_A] = True
                    pos += self.N_A

                # Text slots: BOT + W_t
                if contiguous_mode:
                    w_t = []
                else:
                    w_t = tick_text_ids[bi][t][: self.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
                n_w = 1 + len(w_t)
                x[bi, pos] = bot_e
                if w_t:
                    w_ten = torch.tensor(w_t, device=device, dtype=torch.long).clamp(0, self.vocab_size - 1)
                    x[bi, pos + 1 : pos + n_w] = emb_layer(w_ten)
                if drop_text_in[bi] and (not is_pure) and n_w > 1:
                    x[bi, pos + 1 : pos + n_w] = self.mask_tokens[CH_TEXT].to(device=device, dtype=out_dtype)
                mod_type[bi, pos : pos + n_w] = CH_TEXT
                slot_ids[bi, pos : pos + n_w] = torch.arange(n_w, device=device)
                tick_ids[bi, pos : pos + n_w] = t
                valid_tok[bi, pos : pos + n_w] = True
                if contiguous_mode:
                    # Sensory-tick BOT slots carry no LM target in contiguous mode.
                    tgt_w_ids[bi, pos : pos + n_w] = -100
                else:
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

            if contiguous_mode:
                keep = contig_keep[bi]
                if keep > 0:
                    cids = torch.tensor(contig_ids[bi][:keep], device=device, dtype=torch.long)
                    x[bi, pos : pos + keep] = emb_layer(cids.clamp(0, self.vocab_size - 1))
                    mod_type[bi, pos : pos + keep] = CH_TEXT
                    slot_ids[bi, pos : pos + keep] = torch.arange(keep, device=device)
                    tick_ids[bi, pos : pos + keep] = int(S_ticks[bi])
                    valid_tok[bi, pos : pos + keep] = True
                    contig_mask[bi, pos : pos + keep] = True
                    tgt_w_ids[bi, pos : pos + keep] = torch.tensor(
                        contig_labels[bi][:keep], device=device, dtype=torch.long
                    )
                    pos += keep

        # Add slot embeddings + optional modality input adapters + dropout
        is_w = mod_type == CH_TEXT
        sens_emb = self.sensory_slot_emb[slot_ids.clamp(0, self.N_SENSORY - 1)].to(out_dtype)
        w_emb = self.w_subpos_emb[slot_ids.clamp(0, self.max_w_per_tick + 1)].to(out_dtype)
        slot_emb = torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
        if contiguous_mode:
            # Contiguous post-sensory text keeps SmolLM2's native token embeddings
            # + RoPE positions undisturbed: add ZERO (no w_subpos_emb).
            slot_emb = torch.where(contig_mask.unsqueeze(-1), torch.zeros_like(slot_emb), slot_emb)
        x = x + slot_emb
        x = self.apply_input_adapters(x, mod_type)
        x = self.in_drop(x)

        # Unified Transformer forward with exact overclock attention mask
        allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        neg_inf = torch.finfo(out_dtype).min
        attn_mask_4d = torch.where(allowed, torch.zeros(1, device=device, dtype=out_dtype), torch.tensor(neg_inf, device=device, dtype=out_dtype))
        pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
        inject_layer = int(getattr(self, "audio_skip_inject_layer", -1))
        inject_hook = None
        if skip_seq is not None and inject_layer >= 0:
            layers = self.llm.model.layers
            def _add_skip(t: torch.Tensor) -> torch.Tensor:
                sk = skip_seq.to(device=t.device, dtype=t.dtype)
                return t + sk
            if inject_layer == len(layers) - 1:
                # Edge case: injecting after the final layer would be indistinguishable
                # from the legacy post-L31 trap (zero lm_head gradient). Add the skip
                # to the final layer's input instead so text tokens attend to it.
                def _inject_audio_skip_pre_hook(_module, args, kwargs):
                    if args:
                        args_list = list(args)
                        args_list[0] = _add_skip(args_list[0])
                        return tuple(args_list), kwargs
                    if "hidden_states" in kwargs:
                        kw = dict(kwargs)
                        kw["hidden_states"] = _add_skip(kw["hidden_states"])
                        return args, kw
                    return args, kwargs

                inject_hook = layers[inject_layer].register_forward_pre_hook(
                    _inject_audio_skip_pre_hook, with_kwargs=True
                )
            else:
                def _inject_audio_skip_hook(_module, _inputs, output):
                    if isinstance(output, tuple):
                        return (_add_skip(output[0]),) + output[1:]
                    if isinstance(output, list):
                        out_list = list(output)
                        out_list[0] = _add_skip(out_list[0])
                        return out_list
                    return _add_skip(output)

                inject_hook = layers[inject_layer].register_forward_hook(_inject_audio_skip_hook)
        kv_hooks = self._install_kv_lora_hooks(mod_type) if self.modality_kv_lora_rank > 0 else []
        try:
            h = self.llm.model(inputs_embeds=x, attention_mask=attn_mask_4d, position_ids=pos_ids, use_cache=False, return_dict=True).last_hidden_state
        finally:
            if inject_hook is not None:
                inject_hook.remove()
            for _kv_h in kv_hooks:
                _kv_h.remove()
        # Legacy/default v14 residual skip wire: post-Layer-31 addition only.
        # When audio_skip_inject_layer >= 0 the temporary hook above already
        # injected skip_seq mid-stack, so do NOT add it again after the last layer.
        if skip_seq is not None and inject_layer < 0:
            h = h + skip_seq

        # Losses
        m_w = tgt_w_ids != -100
        if m_w.any():
            logits = self.decode_lm_logits(h[m_w])
            l_lm = F.cross_entropy(logits.float(), tgt_w_ids[m_w])
        else:
            l_lm = h.sum() * 0.0

        v_losses = []
        a_losses = []
        v_copy_losses = []
        a_copy_losses = []
        has_v_any = False
        has_a_any = False
        for hz in horizons:
            if v_masks[hz].any():
                has_v_any = True
                v_losses.append(self.flow_loss(self.vision_flow_head, h[v_masks[hz]], v_tgts[hz][v_masks[hz]], huber_beta=v_flow_huber_beta))
                tv = v_tgts[hz][v_masks[hz]].float()
                v_copy_losses.append((tv * tv).mean())
            if a_masks[hz].any():
                has_a_any = True
                if ml_all_mode:
                    m = a_masks[hz]
                    layer_losses = []
                    layer_copies = []
                    for l in sel_ml_layers:
                        tgt_l = a_tgts_ml[hz][int(l)][m]
                        emb = (
                            self.audio_layer_emb.weight[int(l)]
                            + self.audio_horizon_emb.weight[hz - 1]
                        ).unsqueeze(0)
                        layer_losses.append(
                            self.flow_loss(
                                self.audio_flow_head, h[m], tgt_l,
                                huber_beta=0.0, cond_add=emb,
                            )
                        )
                        layer_copies.append((tgt_l.float() * tgt_l.float()).mean())
                    a_losses.append(torch.stack(layer_losses).mean())
                    a_copy_losses.append(torch.stack(layer_copies).mean())
                else:
                    a_losses.append(self.flow_loss(self.audio_flow_head, h[a_masks[hz]], a_tgts[hz][a_masks[hz]], huber_beta=0.0))
                    diff = a_tgts[hz][a_masks[hz]].float() - a_prev[hz][a_masks[hz]].float()
                    a_copy_losses.append((diff * diff).mean())
        l_v = torch.stack(v_losses).mean() if v_losses else h.sum() * 0.0
        l_a = torch.stack(a_losses).mean() if a_losses else h.sum() * 0.0
        l_v_copy = torch.stack(v_copy_losses).mean() if v_copy_losses else h.sum() * 0.0
        l_a_copy = torch.stack(a_copy_losses).mean() if a_copy_losses else h.sum() * 0.0
        if cross_modal_masked_flow:
            v2a_losses = []
            a2v_losses = []
            v2a_copy_losses = []
            a2v_copy_losses = []
            has_v2a_any = False
            has_a2v_any = False
            for hz in horizons:
                if v2a_masks[hz].any():
                    has_v2a_any = True
                    m = v2a_masks[hz]
                    if ml_all_mode:
                        layer_losses = []
                        layer_copies = []
                        for l in sel_ml_layers:
                            tgt_l = v2a_tgts_ml[hz][int(l)][m]
                            emb = (
                                self.audio_layer_emb.weight[int(l)]
                                + self.audio_horizon_emb.weight[hz - 1]
                            ).unsqueeze(0)
                            layer_losses.append(
                                self.flow_loss(
                                    self.audio_flow_head, h[m], tgt_l,
                                    huber_beta=0.0, cond_add=emb,
                                )
                            )
                            layer_copies.append((tgt_l.float() * tgt_l.float()).mean())
                        v2a_losses.append(torch.stack(layer_losses).mean())
                        v2a_copy_losses.append(torch.stack(layer_copies).mean())
                    else:
                        v2a_losses.append(
                            self.flow_loss(self.audio_flow_head, h[m], v2a_tgts[hz][m], huber_beta=0.0)
                        )
                        tv = v2a_tgts[hz][m].float()
                        v2a_copy_losses.append((tv * tv).mean())
                if a2v_masks[hz].any():
                    has_a2v_any = True
                    m = a2v_masks[hz]
                    a2v_losses.append(
                        self.flow_loss(
                            self.vision_flow_head, h[m], a2v_tgts[hz][m],
                            huber_beta=v_flow_huber_beta,
                        )
                    )
                    tv = a2v_tgts[hz][m].float()
                    a2v_copy_losses.append((tv * tv).mean())
            l_v2a = torch.stack(v2a_losses).mean() if v2a_losses else h.sum() * 0.0
            l_a2v = torch.stack(a2v_losses).mean() if a2v_losses else h.sum() * 0.0
            l_v2a_copy = torch.stack(v2a_copy_losses).mean() if v2a_copy_losses else h.sum() * 0.0
            l_a2v_copy = torch.stack(a2v_copy_losses).mean() if a2v_copy_losses else h.sum() * 0.0
            has_v2a_bool = torch.tensor(has_v2a_any, device=device)
            has_a2v_bool = torch.tensor(has_a2v_any, device=device)
        else:
            l_v2a = h.sum() * 0.0
            l_a2v = h.sum() * 0.0
            l_v2a_copy = h.sum() * 0.0
            l_a2v_copy = h.sum() * 0.0
            has_v2a_bool = torch.zeros((), device=device, dtype=torch.bool)
            has_a2v_bool = torch.zeros((), device=device, dtype=torch.bool)
        # ---- v15b Cross-Modal Masked STATE prediction + tick InfoNCE ----
        # V -> A_t (masked audio slots predict current normalized 13-layer WavLM state)
        # and A -> V_t (masked vision slots predict current normalized DINOv2 pooled state).
        # Fully independent of l_v / l_a / l_a_recon / l_v2a / l_a2v (untouched when OFF).
        l_v2a_state = h.sum() * 0.0
        l_a2v_state = h.sum() * 0.0
        l_v2a_nce = h.sum() * 0.0
        l_a2v_nce = h.sum() * 0.0
        has_v2a_state_bool = torch.zeros((), device=device, dtype=torch.bool)
        has_a2v_state_bool = torch.zeros((), device=device, dtype=torch.bool)
        has_v2a_nce_bool = torch.zeros((), device=device, dtype=torch.bool)
        has_a2v_nce_bool = torch.zeros((), device=device, dtype=torch.bool)
        state_ml_layers: List[int] = []
        v2a_pred_tick_t = None
        v2a_tgt_tick_t = None
        a2v_pred_tick_t = None
        a2v_tgt_tick_t = None
        if cross_modal_masked_state:
            if ml_all_mode:
                # Train: sample K=audio_ml_sample_layers per forward (matches flow);
                # Eval: deterministic ALL 13 WavLM layers.
                state_ml_layers = sel_ml_layers if self.training else list(range(self.audio_num_layers))
            else:
                state_ml_layers = [self.audio_num_layers - 1]
            v2a_state_head = (
                self.xmodal_v2a_state_head
                if self.xmodal_v2a_separate_head
                else self.audio_ml_recon_head
            )
            if (
                v2a_state_head is not None
                and audio_ml_norm_all is not None
                and state_v2a_pos
            ):
                conds_a = torch.cat(
                    [h[bi, st : st + self.N_A] for bi, _t, st in state_v2a_pos], dim=0
                ).float()
                pred_a = v2a_state_head(conds_a).view(
                    len(state_v2a_pos), self.N_A, self.audio_num_layers, 768
                )
                tgt_a = torch.stack(
                    [audio_ml_norm_all[bi, t].float() for bi, t, _st in state_v2a_pos], dim=0
                ).detach()
                pred_sel = pred_a[:, :, state_ml_layers, :]
                tgt_sel = tgt_a[:, :, state_ml_layers, :]
                mse_a = F.mse_loss(pred_sel, tgt_sel)
                cos_a = F.cosine_similarity(pred_sel, tgt_sel, dim=-1).mean()
                l_v2a_state = 0.5 * mse_a + 0.5 * (1.0 - cos_a)
                has_v2a_state_bool = torch.tensor(True, device=device)
                v2a_pred_tick_t = pred_sel.mean(dim=(1, 2))
                v2a_tgt_tick_t = tgt_sel.mean(dim=(1, 2))
                n_t = int(v2a_pred_tick_t.shape[0])
                if n_t >= 2:
                    pn = F.normalize(v2a_pred_tick_t.float(), dim=-1, eps=1e-12)
                    tn = F.normalize(v2a_tgt_tick_t.float(), dim=-1, eps=1e-12)
                    logits = (pn @ tn.transpose(0, 1)) / cross_modal_state_nce_temp
                    labels = torch.arange(n_t, device=device)
                    l_v2a_nce = 0.5 * (
                        F.cross_entropy(logits.float(), labels)
                        + F.cross_entropy(logits.t().float(), labels)
                    )
                    has_v2a_nce_bool = torch.tensor(True, device=device)
            if self.vision_state_recon_head is not None and state_a2v_pos:
                conds_v = torch.stack(
                    [h[bi, st : st + self.N_V].float().mean(dim=0) for bi, _t, st, _gi in state_a2v_pos],
                    dim=0,
                )
                pred_v = self.vision_state_recon_head(conds_v)
                tgt_src = (
                    v_state_dyn_flat
                    if (xmodal_a2v_centered and v_state_dyn_flat is not None)
                    else v_state_tgt_flat
                )
                tgt_v = torch.stack(
                    [tgt_src[gi].float() for _bi, _t, _st, gi in state_a2v_pos], dim=0
                ).detach()
                mse_v = F.mse_loss(pred_v, tgt_v)
                cos_v = F.cosine_similarity(pred_v, tgt_v, dim=-1).mean()
                l_a2v_state = 0.5 * mse_v + 0.5 * (1.0 - cos_v)
                has_a2v_state_bool = torch.tensor(True, device=device)
                a2v_pred_tick_t = pred_v
                a2v_tgt_tick_t = tgt_v
                n_t = int(pred_v.shape[0])
                if n_t >= 2:
                    pn = F.normalize(pred_v.float(), dim=-1, eps=1e-12)
                    tn = F.normalize(tgt_v.float(), dim=-1, eps=1e-12)
                    logits = (pn @ tn.transpose(0, 1)) / cross_modal_state_nce_temp
                    labels = torch.arange(n_t, device=device)
                    l_a2v_nce = 0.5 * (
                        F.cross_entropy(logits.float(), labels)
                        + F.cross_entropy(logits.t().float(), labels)
                    )
                    has_a2v_nce_bool = torch.tensor(True, device=device)

        # Current-tick multi-layer reconstruction (masked out on dropped audio / pure text
        # and on non-positive av_necessity rows that requested skip_aux_flow_mask).
        l_a_recon = h.sum() * 0.0
        recon_tick_pos = [(bi, t, st) for bi, t, st in a_tick_pos if not skip_aux[bi]]
        if self.audio_ml_recon_head is not None and audio_ml_norm_all is not None and recon_tick_pos:
            recon_cond = torch.cat([h[bi, st : st + self.N_A] for bi, _t, st in recon_tick_pos], dim=0)
            recon_tgt = torch.cat(
                [audio_ml_norm_all[bi, t].reshape(self.N_A, self.audio_num_layers * 768) for bi, t, _st in recon_tick_pos],
                dim=0,
            ).detach()
            l_a_recon = F.mse_loss(self.audio_ml_recon_head(recon_cond.float()), recon_tgt.float())
        if a_horizon > 0:
            has_a_h_bool = has_tgt_a_h.any()
            if has_a_h_bool and ml_all_mode:
                emb_h = self.audio_layer_emb.weight[self.audio_num_layers - 1].unsqueeze(0)
                l_a_h = self.flow_loss(self.audio_flow_head, h[has_tgt_a_h], tgt_a_h[has_tgt_a_h], huber_beta=0.0, cond_add=emb_h)
            elif has_a_h_bool:
                l_a_h = self.flow_loss(self.audio_flow_head, h[has_tgt_a_h], tgt_a_h[has_tgt_a_h], huber_beta=0.0)
            else:
                l_a_h = h.sum() * 0.0
        else:
            has_a_h_bool = torch.zeros((), device=device, dtype=torch.bool)
            l_a_h = torch.zeros((), device=device, dtype=torch.float32)

        if self.cross_modal_infonce_weight > 0.0 or self.pair_swap_weight > 0.0:
            l_inf, l_pair = self._compute_cross_modal_losses(h, v_tick_pos, a_tick_pos)
        else:
            l_inf = h.sum() * 0.0
            l_pair = h.sum() * 0.0

        v_cut_frac = torch.tensor(n_v_cuts / n_v_pairs if n_v_pairs > 0 else 0.0, device=device, dtype=torch.float32)
        out = {
            "h": h, "l_lm": l_lm, "l_v": l_v, "l_a": l_a, "l_a_horizon": l_a_h,
            "l_a_recon": l_a_recon,
            "l_v_div": l_v_div, "has_v": torch.tensor(has_v_any, device=device),
            "has_a": torch.tensor(has_a_any, device=device),
            "has_a_horizon": has_a_h_bool, "v_cut_frac": v_cut_frac, "lm_tokens": m_w.sum(),
            "l_v_copy": l_v_copy, "l_a_copy": l_a_copy,
            "l_v2a": l_v2a, "l_a2v": l_a2v,
            "has_v2a": has_v2a_bool, "has_a2v": has_a2v_bool,
            "l_v2a_copy": l_v2a_copy, "l_a2v_copy": l_a2v_copy,
            "l_v2a_state": l_v2a_state, "l_a2v_state": l_a2v_state,
            "has_v2a_state": has_v2a_state_bool, "has_a2v_state": has_a2v_state_bool,
            "l_v2a_nce": l_v2a_nce, "l_a2v_nce": l_a2v_nce,
            "has_v2a_nce": has_v2a_nce_bool, "has_a2v_nce": has_a2v_nce_bool,
            "l_infonce": l_inf, "l_pair_swap": l_pair,
        }
        if return_xmodal_state_preds:
            empty_pred = h.new_zeros((0, 768))
            v2a_meta_t = (
                torch.tensor([(bi, t) for bi, t, _st in state_v2a_pos], device=device, dtype=torch.long)
                if state_v2a_pos
                else torch.zeros((0, 2), device=device, dtype=torch.long)
            )
            a2v_meta_t = (
                torch.tensor([(bi, t) for bi, t, _st, _gi in state_a2v_pos], device=device, dtype=torch.long)
                if state_a2v_pos
                else torch.zeros((0, 2), device=device, dtype=torch.long)
            )
            out["xmodal_state_preds"] = {
                "v2a_pred_tick": v2a_pred_tick_t if v2a_pred_tick_t is not None else empty_pred,
                "v2a_tgt_tick": v2a_tgt_tick_t if v2a_tgt_tick_t is not None else empty_pred,
                "v2a_meta": v2a_meta_t,
                "a2v_pred_tick": a2v_pred_tick_t if a2v_pred_tick_t is not None else empty_pred,
                "a2v_tgt_tick": a2v_tgt_tick_t if a2v_tgt_tick_t is not None else empty_pred,
                "a2v_meta": a2v_meta_t,
                "v2a_layers": list(state_ml_layers),
            }
        return out

    def forward(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        """Alias for forward_batch so pre-extracted v_patches / a_feats work via model(...)."""
        return self.forward_batch(*args, **kwargs)
