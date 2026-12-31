"""Pure Audio-Visual Next-Vector Encoder (~40M) shared across the 3060 4-way bakeoff.

Architecture (identical backbone across all 4 objectives):
  - Inputs per 0.5s tick (2 Hz): 4V (DINOv2 2x2) + 4A (WavLM sub4) = 8 tokens/tick.
  - Inputs are ALWAYS full standardized observations (never delta inputs).
  - Per-modality Linear(768->512)+RMSNorm projections, learned channel embedding,
    within-tick slot embedding (0..3), and learned modality mask tokens (mask_v, mask_a).
  - 8 Transformer layers, d_model=512, n_heads=8, SwiGLU ffn_hidden=1408,
    per-head QK-Norm, 1D temporal RoPE (shared by all 8 tokens in tick t),
    block-causal attention mask (bidirectional within tick t, causal t_k <= t_q),
    dropout=0.1, max_ticks=48.
  - Modality dropout during training: p_drop_v=0.15, p_drop_a=0.15 (never both).
  - Exposes encode(v, a, v_mask=None, a_mask=None, return_all_layers=False).

Objectives (same backbone, same seed/batch order/step budget):
  A. raw_flow          : 3-layer AdaLN flow heads predict raw next-tick v_{t+1}, a_{t+1}.
  B. delta_flow        : multi-horizon (h in {1,2}) flow heads predict normalized delta
                         targets (x_{t+h}-x_t)/(rms_delta+1e-4).
  C. delta_flow_xmodal : B + cross-modal future InfoNCE (weight 0.5) + pair-swap sync head
                         (weight 0.25).
  D. jepa_sigreg       : horizon-conditioned predictor MLP for within/cross-modal future
                         observations + delta targets + LeJEPA SIGReg (no flow heads,
                         zero EMA teacher).

Mask convention: v_mask/a_mask are bool [B, T] with True = token present, False = missing
(masked with the learned mask_v/mask_a token). None means all tokens present.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from mimir.model import FlowMatchingHead
from mimir.model_v3 import FixedSwiGLU, RMSNorm

N_V = 4
N_A = 4
N_SENSORY = N_V + N_A
LATENT_DIM = 768
AUDIO_LAYER_NAMES_6 = ("l2", "l4", "l6", "l8", "l10", "l12")


def audio_layer_name(num_layers: int, idx: int) -> str:
    """Canonical RMS key suffix for WavLM layer index idx among num_layers."""
    if int(num_layers) == 6:
        return AUDIO_LAYER_NAMES_6[int(idx)]
    return f"l{2 * (int(idx) + 1)}"


@dataclass
class AVEncoderConfig:
    n_v: int = N_V
    n_a: int = N_A
    latent_dim: int = LATENT_DIM
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_hidden: int = 1408
    dropout: float = 0.1
    max_ticks: int = 48
    p_drop_v: float = 0.15
    p_drop_a: float = 0.15
    # Multi-layer WavLM (SALMONN-2 MLF): 1 = legacy single-layer a_sub4 [B,T,4,768];
    # >1 = [B,T,4,L,768] with per-layer LayerNorm + concat + bottleneck MLP.
    audio_num_layers: int = 1
    audio_mlf_hidden: int = 1024
    # Learned 512-d residual skip wire from ML6 LN+concat around the Transformer blocks.
    residual_skip: bool = False


class AVTemporalRoPE(nn.Module):
    """1D temporal RoPE shared by all 8 tokens in the same tick."""

    def __init__(self, head_dim: int, max_ticks: int = 48, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_ticks + 1).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, num_ticks: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # q, k: [B, H, T*8, head_dim]
        cos = self.cos_cached[:num_ticks].repeat_interleave(N_SENSORY, dim=0)
        sin = self.sin_cached[:num_ticks].repeat_interleave(N_SENSORY, dim=0)
        cos = cos.view(1, 1, -1, cos.shape[-1]).to(q.dtype)
        sin = sin.view(1, 1, -1, sin.shape[-1]).to(q.dtype)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin


class AVBlock(nn.Module):
    """Pre-norm block-causal attention + SwiGLU, per-head QK-Norm, temporal RoPE."""

    def __init__(self, cfg: AVEncoderConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.norm1 = RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.rope = AVTemporalRoPE(self.head_dim, max_ticks=cfg.max_ticks)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = FixedSwiGLU(cfg.d_model, cfg.ffn_hidden, dropout=cfg.dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, num_ticks: int) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rope(q, k, num_ticks)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


class AVEncoder(nn.Module):
    """Shared ~40M pure audio-visual next-vector encoder backbone."""

    def __init__(self, cfg: AVEncoderConfig):
        super().__init__()
        self.cfg = cfg
        if int(cfg.audio_num_layers) < 1:
            raise ValueError("audio_num_layers must be >= 1")
        self.v_in = nn.Linear(cfg.latent_dim, cfg.d_model)
        self.v_norm = RMSNorm(cfg.d_model)
        self.a_layer_norms = nn.ModuleList()
        self.audio_mlf = None
        self.audio_mlf_norm = None
        self.audio_skip_proj = None
        self.audio_skip_norm = None
        self.audio_skip_gate = None
        if int(cfg.audio_num_layers) > 1:
            # SALMONN-2 MLF input module: per-layer LN -> concat -> bottleneck MLP -> RMSNorm.
            # No extra tokens: the 4 audio slots/tick are preserved exactly.
            self.a_in = None
            self.a_norm = None
            self.a_layer_norms = nn.ModuleList(
                [nn.LayerNorm(cfg.latent_dim) for _ in range(int(cfg.audio_num_layers))]
            )
            self.audio_mlf = nn.Sequential(
                nn.Linear(int(cfg.audio_num_layers) * cfg.latent_dim, cfg.audio_mlf_hidden),
                nn.GELU(),
                nn.Linear(cfg.audio_mlf_hidden, cfg.d_model),
            )
            self.audio_mlf_norm = RMSNorm(cfg.d_model)
            if bool(cfg.residual_skip):
                self.audio_skip_proj = nn.Linear(int(cfg.audio_num_layers) * cfg.latent_dim, cfg.d_model)
                self.audio_skip_norm = RMSNorm(cfg.d_model)
                self.audio_skip_gate = nn.Parameter(torch.ones(1))
        else:
            if bool(cfg.residual_skip):
                raise ValueError("residual_skip requires audio_num_layers >= 2")
            self.a_in = nn.Linear(cfg.latent_dim, cfg.d_model)
            self.a_norm = RMSNorm(cfg.d_model)
        self.channel_emb = nn.Parameter(torch.randn(2, cfg.d_model) * 0.02)
        self.slot_emb = nn.Parameter(torch.randn(max(cfg.n_v, cfg.n_a), cfg.d_model) * 0.02)
        self.mask_v = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.mask_a = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([AVBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

    def _build_attn_mask(self, num_ticks: int, device: torch.device) -> torch.Tensor:
        tick_ids = torch.arange(num_ticks, device=device).repeat_interleave(N_SENSORY)
        # allowed[q, k] = key_tick <= query_tick (bidirectional within tick, causal across ticks)
        allowed = tick_ids.unsqueeze(0) <= tick_ids.unsqueeze(1)  # [S, S]
        return allowed.unsqueeze(0).unsqueeze(0)  # [1, 1, S, S]

    def encode(
        self,
        v: torch.Tensor,
        a: torch.Tensor,
        v_mask: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        return_all_layers: bool = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Encode full standardized observations.

        Args:
            v: [B, T, n_v, latent_dim]
            a: [B, T, n_a, latent_dim]
            v_mask, a_mask: optional bool [B, T]; True=present, False=replace with mask_v/mask_a.
            return_all_layers: return list of hidden states at layer 0..n_layers
                (layer 0 = input embeddings; layer n_layers = final_norm(last block)).
        Returns:
            [B, T, n_v+n_a, d_model] (tokens ordered [4V, 4A]) or list thereof.
        """
        if v.ndim != 4:
            raise ValueError(f"Expected v as [B,T,slots,D], got {tuple(v.shape)}")
        if int(self.cfg.audio_num_layers) > 1:
            if a.ndim != 5:
                raise ValueError(
                    f"Expected multi-layer a as [B,T,4,L,D] with L={self.cfg.audio_num_layers}, "
                    f"got {tuple(a.shape)}"
                )
        elif a.ndim != 4:
            raise ValueError(f"Expected single-layer a as [B,T,4,D], got {tuple(a.shape)}")
        B, T, nv, D = v.shape
        na = a.shape[2]
        if nv != N_V or na != N_A:
            raise ValueError(f"Expected 4V+4A slots, got {nv}V+{na}A")
        if int(self.cfg.audio_num_layers) > 1 and (a.shape[3] != int(self.cfg.audio_num_layers) or a.shape[4] != D):
            raise ValueError(
                f"Expected a layer dim {self.cfg.audio_num_layers} and feature dim {D}, got {tuple(a.shape)}"
            )
        if int(self.cfg.audio_num_layers) == 1 and a.shape[3] != D:
            raise ValueError(f"Expected audio feature dim {D}, got {a.shape[3]}")
        if T > self.cfg.max_ticks:
            raise ValueError(f"T={T} exceeds max_ticks={self.cfg.max_ticks}")
        if v_mask is None:
            v_mask = torch.ones(B, T, dtype=torch.bool, device=v.device)
        if a_mask is None:
            a_mask = torch.ones(B, T, dtype=torch.bool, device=v.device)
        v_mask = v_mask.to(device=v.device, dtype=torch.bool)
        a_mask = a_mask.to(device=a.device, dtype=torch.bool)

        d = self.cfg.d_model
        slot = self.slot_emb[:N_V].view(1, 1, N_V, d)
        v_tok = self.v_norm(self.v_in(v.float())) + self.channel_emb[0].view(1, 1, 1, d) + slot
        a_cat = None
        if int(self.cfg.audio_num_layers) > 1:
            af = a.float()
            per_layer = [
                self.a_layer_norms[i](af[..., i, :]) for i in range(int(self.cfg.audio_num_layers))
            ]
            a_cat = torch.stack(per_layer, dim=-2).flatten(-2)  # [B,T,na,L*D]
            a_tok = self.audio_mlf_norm(self.audio_mlf(a_cat))
        else:
            a_tok = self.a_norm(self.a_in(a.float()))
        a_tok = a_tok + self.channel_emb[1].view(1, 1, 1, d) + slot
        v_masked = self.mask_v.view(1, 1, 1, d) + self.channel_emb[0].view(1, 1, 1, d) + slot
        a_masked = self.mask_a.view(1, 1, 1, d) + self.channel_emb[1].view(1, 1, 1, d) + slot
        v_tok = torch.where(v_mask.unsqueeze(-1).unsqueeze(-1), v_tok, v_masked)
        a_tok = torch.where(a_mask.unsqueeze(-1).unsqueeze(-1), a_tok, a_masked)

        skip_a = None
        if self.audio_skip_proj is not None and a_cat is not None:
            skip_a = self.audio_skip_gate * self.audio_skip_norm(self.audio_skip_proj(a_cat))
            skip_a = torch.where(a_mask.view(B, T, 1, 1), skip_a, torch.zeros_like(skip_a))

        x = torch.cat([v_tok, a_tok], dim=2).reshape(B, T * N_SENSORY, d)
        x = self.in_drop(x)
        attn_mask = self._build_attn_mask(T, x.device)

        hidden_states = [x]
        for blk in self.blocks:
            x = blk(x, attn_mask, T)
            hidden_states.append(x)
        final = self.final_norm(x)
        out = final.view(B, T, N_SENSORY, d)
        if skip_a is not None:
            out = torch.cat([out[..., :N_V, :], out[..., N_V:, :] + skip_a], dim=2)
        if return_all_layers:
            hidden_states[-1] = out.reshape(B, T * N_SENSORY, d)
            return [h.view(B, T, N_SENSORY, d) for h in hidden_states]
        return out

    @staticmethod
    def split_modalities(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split [B,T,8,d] -> (h_v [B,T,4,d], h_a [B,T,4,d])."""
        return h[..., :N_V, :], h[..., N_V:, :]


class SIGReg(nn.Module):
    """LeJEPA SIGReg: random 1D projections + Epps-Pulley Gaussian CF test.

    For each random unit projection w_m, compute the empirical characteristic function
    phi_m(t) = mean_n exp(i * t * (z_n . w_m)) and compare it to the isotropic Gaussian
    target exp(-t^2/2), integrated over t with Gaussian weight exp(-t^2/2):
        L_m = integral |phi_m(t) - exp(-t^2/2)|^2 * exp(-t^2/2) dt
    No EMA teacher is used.
    """

    def __init__(self, d_model: int = 512, num_slices: int = 64, t_max: float = 5.0, num_t: int = 17, seed: int = 1234):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(d_model, num_slices, generator=g)
        w = F.normalize(w, dim=0, eps=1e-8)
        self.register_buffer("proj", w, persistent=False)
        t = torch.linspace(0.0, t_max, num_t)
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("weight", torch.exp(-0.5 * t * t), persistent=False)
        self.register_buffer("target", torch.exp(-0.5 * t * t), persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 2:
            z = z.reshape(-1, z.shape[-1])
        n = z.shape[0]
        if n < 2:
            return z.sum() * 0.0
        s = z.float() @ self.proj.float()  # [N, M]
        ts = s.unsqueeze(-1) * self.t.view(1, 1, -1)  # [N, M, T]
        re = torch.cos(ts).mean(dim=0)  # [M, T]
        im = torch.sin(ts).mean(dim=0)
        diff2 = (re - self.target.view(1, -1)) ** 2 + im ** 2
        integ = torch.trapezoid(diff2 * self.weight.view(1, -1), self.t, dim=-1)  # [M]
        return integ.mean()


class AVNextVecModel(nn.Module):
    """Shared AV encoder + one of the four bakeoff objective heads."""

    OBJECTIVES = ("raw_flow", "delta_flow", "delta_flow_xmodal", "jepa_sigreg")

    def __init__(
        self,
        cfg: Optional[AVEncoderConfig] = None,
        objective: str = "raw_flow",
        flow_hidden: int = 512,
        flow_layers: int = 3,
        flow_num_samples: int = 4,
        delta_rms: Optional[Dict[str, float]] = None,
        sigreg_slices: int = 64,
        sigreg_lambda: float = 0.1,
        sigreg_t_max: float = 5.0,
        sigreg_num_t: int = 17,
        infonce_weight: float = 0.5,
        pair_swap_weight: float = 0.25,
        pair_swap_p: float = 0.25,
        audio_num_layers: Optional[int] = None,
        audio_target_mode: Optional[str] = None,
        ml6_recon_weight: float = 0.0,
        ml6_residual_skip: bool = False,
    ):
        super().__init__()
        if objective not in self.OBJECTIVES:
            raise ValueError(f"Unknown objective {objective}; choose from {self.OBJECTIVES}")
        self.cfg = cfg or AVEncoderConfig()
        if audio_num_layers is not None:
            self.cfg.audio_num_layers = int(audio_num_layers)
        if int(self.cfg.audio_num_layers) < 1:
            raise ValueError("audio_num_layers must be >= 1")
        self.audio_num_layers = int(self.cfg.audio_num_layers)
        if audio_target_mode is None:
            audio_target_mode = "l4_l12" if self.audio_num_layers > 1 else "l12"
        if audio_target_mode not in ("l12", "l4_l12", "all6"):
            raise ValueError(f"Unknown audio_target_mode {audio_target_mode}; choose l12, l4_l12 or all6")
        if audio_target_mode in ("l4_l12", "all6") and self.audio_num_layers < 2:
            raise ValueError(f"audio_target_mode={audio_target_mode} requires audio_num_layers >= 2")
        self.audio_target_mode = audio_target_mode
        self.objective = objective
        self.ml6_residual_skip = bool(ml6_residual_skip) or bool(getattr(self.cfg, "residual_skip", False))
        if self.ml6_residual_skip and self.audio_num_layers < 2:
            raise ValueError("ml6_residual_skip requires audio_num_layers >= 2")
        self.cfg.residual_skip = self.ml6_residual_skip
        self.ml6_recon_weight = float(ml6_recon_weight)
        if self.ml6_recon_weight < 0.0:
            raise ValueError("ml6_recon_weight must be >= 0")

        self.flow_num_samples = int(flow_num_samples)
        self.flow_hidden = int(flow_hidden)
        self.flow_layers = int(flow_layers)
        self.delta_rms = dict(delta_rms or {})
        self.sigreg_lambda = float(sigreg_lambda)
        self.sigreg_slices = int(sigreg_slices)
        self.infonce_weight = float(infonce_weight)
        self.pair_swap_weight = float(pair_swap_weight)
        self.pair_swap_p = float(pair_swap_p)
        self.infonce_tau = 0.07

        self.encoder = AVEncoder(self.cfg)
        d = self.cfg.d_model
        self.horizons: List[int] = [1] if objective == "raw_flow" else [1, 2]

        self.v_flow = None
        self.a_flow = None
        self.flow_horizon_emb = None
        self.flow_layer_emb = None
        if objective in ("raw_flow", "delta_flow", "delta_flow_xmodal"):
            self.v_flow = FlowMatchingHead(d, LATENT_DIM, hidden_dim=flow_hidden, n_layers=flow_layers)
            self.a_flow = FlowMatchingHead(d, self.audio_target_dim, hidden_dim=flow_hidden, n_layers=flow_layers)
            if objective != "raw_flow":
                self.flow_horizon_emb = nn.Embedding(2, d)
            if self.audio_target_mode == "all6":
                self.flow_layer_emb = nn.Embedding(self.audio_num_layers, d)
        self.ml6_recon_head = None
        if self.ml6_recon_weight > 0.0:
            self.ml6_recon_head = nn.Linear(d, self.audio_num_layers * LATENT_DIM)

        if objective == "delta_flow_xmodal":
            self.proj_v2a = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.proj_a2v = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.pair_swap_head = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 1))

        if objective == "jepa_sigreg":
            self.sigreg = SIGReg(d, num_slices=sigreg_slices, t_max=sigreg_t_max, num_t=sigreg_num_t)
            self.jepa_horizon_emb = nn.Embedding(2, 64)
            self.jepa_dir_emb = nn.Embedding(4, 64)  # 0:VV, 1:VA, 2:AV, 3:AA
            self.jepa_predictor = nn.Sequential(
                nn.Linear(d + 128, 1024),
                nn.GELU(),
                nn.Linear(1024, 1024),
                nn.GELU(),
                nn.Linear(1024, 2 * LATENT_DIM),
            )
        else:
            self.sigreg = None

    @property
    def audio_target_layers(self) -> List[int]:
        """Indices into the L layer axis used as audio delta-flow targets."""
        if self.audio_target_mode == "l4_l12":
            return [1, self.audio_num_layers - 1]
        if self.audio_target_mode == "all6":
            return list(range(self.audio_num_layers))
        return [self.audio_num_layers - 1]

    @property
    def audio_target_names(self) -> List[str]:
        if self.audio_target_mode == "l4_l12":
            return ["l4", "l12"]
        if self.audio_target_mode == "all6":
            return [audio_layer_name(self.audio_num_layers, i) for i in range(self.audio_num_layers)]
        return ["l12"]

    @property
    def audio_target_dim(self) -> int:
        if self.audio_target_mode == "all6":
            # One 768-d Flow head is shared by all 6 layers via learned layer_emb conditioning.
            return LATENT_DIM
        return LATENT_DIM * len(self.audio_target_layers)

    def audio_rms_values(self, horizon: int) -> List[float]:
        """Per-target-layer delta RMS (l4/l12 keys with legacy a_h fallback)."""
        vals: List[float] = []
        for nm in self.audio_target_names:
            key = f"a_{nm}_h{horizon}"
            if key not in self.delta_rms:
                key = f"a_h{horizon}"
            vals.append(max(float(self.delta_rms.get(key, 1.0)), 1e-4))
        return vals

    def audio_rms_tensor(self, horizon: int) -> torch.Tensor:
        """[audio_target_dim] per-feature RMS vector for reconstructing normalized deltas."""
        vals = self.audio_rms_values(horizon)
        return torch.cat([torch.full((LATENT_DIM,), float(v)) for v in vals], dim=0)

    def encode(self, v, a, v_mask=None, a_mask=None, return_all_layers=False):
        return self.encoder.encode(v, a, v_mask=v_mask, a_mask=a_mask, return_all_layers=return_all_layers)

    @staticmethod
    def pooled_from_hidden(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hv, ha = AVEncoder.split_modalities(h)
        return hv.mean(dim=2), ha.mean(dim=2)

    # ------------------------------------------------------------------ flow
    def _flow_head(self, modality: str) -> FlowMatchingHead:
        return self.v_flow if modality == "v" else self.a_flow

    def _flow_cond(self, cond: torch.Tensor, horizon: Optional[int], layer_idx: Optional[int] = None) -> torch.Tensor:
        if self.flow_horizon_emb is not None and horizon is not None:
            hidx = torch.full((cond.shape[0],), int(horizon) - 1, dtype=torch.long, device=cond.device)
            cond = cond + self.flow_horizon_emb(hidx)
        if self.flow_layer_emb is not None:
            if layer_idx is None:
                layer_idx = self.audio_num_layers - 1
            lidx = torch.full((cond.shape[0],), int(layer_idx), dtype=torch.long, device=cond.device)
            cond = cond + self.flow_layer_emb(lidx)
        return cond

    def flow_loss(
        self,
        cond: torch.Tensor,
        target: torch.Tensor,
        modality: str,
        horizon: Optional[int] = None,
        num_samples: Optional[int] = None,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Rectified-flow velocity MSE loss. cond: [N, d_model], target: [N, 768]."""
        if cond.shape[0] == 0:
            return cond.sum() * 0.0
        k = int(num_samples or self.flow_num_samples)
        c = self._flow_cond(cond, horizon, layer_idx=layer_idx if modality == "a" else None)
        n = c.shape[0]
        ce = c.unsqueeze(1).expand(n, k, -1).reshape(n * k, -1)
        x1 = target.unsqueeze(1).expand(n, k, -1).reshape(n * k, -1).float()
        x0 = torch.randn_like(x1)
        tau = torch.rand(x1.shape[0], 1, device=x1.device, dtype=x1.dtype)
        xt = (1.0 - tau) * x0 + tau * x1
        pred = self._flow_head(modality)(xt, tau.squeeze(-1), ce)
        return F.mse_loss(pred.float(), (x1 - x0).float())

    def _flow_out_dim(self, modality: str) -> int:
        return LATENT_DIM if modality == "v" else int(self.audio_target_dim)

    @torch.inference_mode()
    def sample_flow(
        self,
        cond: torch.Tensor,
        modality: str,
        horizon: Optional[int] = None,
        num_steps: int = 8,
        num_samples: int = 4,
        seed: int = 42,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Deterministic flow predictor: fixed-seed K-sample Euler/midpoint ODE mean."""
        out_dim = self._flow_out_dim(modality)
        if cond.shape[0] == 0:
            return cond.new_zeros((0, out_dim))
        c = self._flow_cond(cond, horizon, layer_idx=layer_idx if modality == "a" else None)
        n = c.shape[0]
        k = int(num_samples)
        ce = c.unsqueeze(1).expand(n, k, -1).reshape(n * k, -1)
        gen = torch.Generator(device=cond.device)
        gen.manual_seed(int(seed))
        x = torch.randn((n * k, out_dim), generator=gen, device=cond.device, dtype=torch.float32)
        head = self._flow_head(modality)
        dt = 1.0 / num_steps
        for s in range(num_steps):
            tau = torch.full((x.shape[0],), s * dt, device=x.device, dtype=torch.float32)
            v1 = head(x, tau, ce.float())
            if num_steps >= 8:
                x_mid = x + 0.5 * dt * v1
                v_mid = head(x_mid, tau + 0.5 * dt, ce.float())
                x = x + dt * v_mid
            else:
                x = x + dt * v1
        return x.view(n, k, out_dim).mean(dim=1)

    # ------------------------------------------------------------------ jepa
    def jepa_predict(self, h_pooled: torch.Tensor, direction: int, horizon: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict future standardized observation [768] and normalized delta [768]."""
        n = h_pooled.shape[0]
        hidx = torch.full((n,), int(horizon) - 1, dtype=torch.long, device=h_pooled.device)
        didx = torch.full((n,), int(direction), dtype=torch.long, device=h_pooled.device)
        cond = torch.cat([h_pooled, self.jepa_horizon_emb(hidx), self.jepa_dir_emb(didx)], dim=-1)
        out = self.jepa_predictor(cond)
        return out[:, :LATENT_DIM], out[:, LATENT_DIM:]

    def delta_rms_value(self, modality: str, horizon: int) -> float:
        key = f"{modality}_h{horizon}"
        val = float(self.delta_rms.get(key, 1.0))
        return max(val, 1e-4)

    @staticmethod
    def normalized_delta(x_t: torch.Tensor, x_future: torch.Tensor, rms: float) -> torch.Tensor:
        return (x_future - x_t) / (float(rms) + 1e-4)

    def parameter_count(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        enc = sum(p.numel() for p in self.encoder.parameters())
        return {"total": int(total), "encoder": int(enc), "heads": int(total - enc)}

    def config_dict(self) -> dict:
        return {
            "objective": self.objective,
            "encoder_cfg": asdict(self.cfg),
            "audio_num_layers": self.audio_num_layers,
            "audio_target_mode": self.audio_target_mode,
            "flow_num_samples": self.flow_num_samples,
            "flow_hidden": self.flow_hidden,
            "flow_layers": self.flow_layers,
            "delta_rms": dict(self.delta_rms),
            "sigreg_slices": self.sigreg_slices,
            "sigreg_lambda": self.sigreg_lambda,
            "infonce_weight": self.infonce_weight,
            "pair_swap_weight": self.pair_swap_weight,
            "pair_swap_p": self.pair_swap_p,
            "ml6_recon_weight": self.ml6_recon_weight,
            "ml6_residual_skip": self.ml6_residual_skip,
        }


def save_av_checkpoint(model: AVNextVecModel, path: str, extra: Optional[dict] = None) -> None:
    """Save model weights + config only (no optimizer state)."""
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "objective": model.objective,
        "config": model.config_dict(),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "param_count": model.parameter_count(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_av_checkpoint(path: str, map_location: str = "cpu") -> Tuple[AVNextVecModel, dict]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    cfgd = payload["config"]
    cfg = AVEncoderConfig(**cfgd["encoder_cfg"])
    model = AVNextVecModel(
        cfg=cfg,
        objective=cfgd.get("objective", payload.get("objective", "raw_flow")),
        flow_num_samples=cfgd.get("flow_num_samples", 4),
        flow_hidden=cfgd.get("flow_hidden", 512),
        flow_layers=cfgd.get("flow_layers", 3),
        delta_rms=cfgd.get("delta_rms", {}),
        sigreg_slices=cfgd.get("sigreg_slices", 64),
        sigreg_lambda=cfgd.get("sigreg_lambda", 0.1),
        infonce_weight=cfgd.get("infonce_weight", 0.5),
        pair_swap_weight=cfgd.get("pair_swap_weight", 0.25),
        pair_swap_p=cfgd.get("pair_swap_p", 0.25),
        audio_num_layers=cfgd.get("audio_num_layers"),
        audio_target_mode=cfgd.get("audio_target_mode"),
        ml6_recon_weight=cfgd.get("ml6_recon_weight", 0.0),
        ml6_residual_skip=cfgd.get("ml6_residual_skip", False),
    )
    model.load_state_dict(payload["model"], strict=True)
    return model, payload
