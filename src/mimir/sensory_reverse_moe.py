"""Mimir v11: Context-Conditioned Sensory Reverse-MoE (Zero-Init Multi-Layer Grafting).

Given a 4-band encoder pyramid [L3, L6, L9, L12] per sensory token (Audio WavLM or Vision SigLIP/DINOv2):
  - Standard v10 path:  base = base_proj(L12)
  - Reverse-MoE path:   delta = sum_{k in {L3, L6, L9}} g_k * proj_k(L_k)
  - Fused output:       x = base + tanh(alpha) * delta

Key properties:
  1. Zero-init grafting (alpha = 0): exact mathematical identity to pretrained v10 at step 0.
  2. Context-conditioned sigmoid gating (DeepSeek-V3 style): allows simultaneous access to
     prosodic/spatial mid-layers (L3/L6/L9) AND semantic final layer (L12).
  3. Aux-loss-free dynamic bias (b_k): tracks batch-mean gate activation across mixed tasks
     and nudges b_k += gamma * sign(target - mean_g) without polluting task gradients.
  4. L12 Layer-Dropout during training: forces router to actively learn L3/L6/L9 representations.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class SensoryReverseMoE(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        out_dim: int = 960,
        n_mid_layers: int = 3,  # L3, L6, L9 (L12 is handled by pretrained base_proj)
        router_hidden: int = 256,
        bias_gamma: float = 1e-3,
        target_gate: float = 0.5,
        l12_drop_p: float = 0.20,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_mid_layers = n_mid_layers
        self.bias_gamma = bias_gamma
        self.target_gate = target_gate
        self.l12_drop_p = l12_drop_p

        # Per-layer lightweight projections for mid-layers (L3, L6, L9)
        self.mid_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(in_dim),
                    nn.Linear(in_dim, out_dim, bias=False),
                )
                for _ in range(n_mid_layers)
            ]
        )

        # Router reads concatenated 4-band pyramid [L3, L6, L9, L12] (+ optional prev_ctx)
        self.router_in = nn.Sequential(
            nn.LayerNorm(in_dim * (n_mid_layers + 1)),
            nn.Linear(in_dim * (n_mid_layers + 1), router_hidden),
            nn.SiLU(),
            nn.Linear(router_hidden, n_mid_layers),
        )
        self.ctx_proj = nn.Linear(out_dim, n_mid_layers, bias=False)
        nn.init.zeros_(self.ctx_proj.weight)

        # Zero-initialized residual scale (exact identity to pretrained v10 at step 0!)
        self.alpha = nn.Parameter(torch.zeros(1))

        # DeepSeek-V3 aux-loss-free dynamic routing bias (non-gradient buffer)
        self.register_buffer("router_bias", torch.zeros(n_mid_layers))
        self.register_buffer("last_gate_means", torch.full((n_mid_layers,), 0.5))

    def forward(
        self,
        base_out: torch.Tensor,          # [..., out_dim] output from pretrained v10 L12 projector
        pyramid_feats: torch.Tensor,     # [..., 4, in_dim] = [L3, L6, L9, L12]
        prev_ctx: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        orig_shape = pyramid_feats.shape[:-2]
        flat_pyr = pyramid_feats.reshape(-1, self.n_mid_layers + 1, self.in_dim)
        out_dtype = base_out.dtype

        router_inp = flat_pyr.reshape(-1, (self.n_mid_layers + 1) * self.in_dim)
        logits = self.router_in(router_inp)  # [N, 3]
        if prev_ctx is not None:
            logits = logits + self.ctx_proj(prev_ctx.reshape(-1, self.out_dim))

        # Sigmoid gating with DeepSeek-V3 aux-loss-free bias
        gates = torch.sigmoid(logits + self.router_bias.unsqueeze(0).to(logits.dtype))  # [N, 3]

        delta = torch.zeros_like(base_out.reshape(-1, self.out_dim))
        for k in range(self.n_mid_layers):
            proj_k = self.mid_projs[k](flat_pyr[:, k, :]).to(out_dtype)
            delta = delta + gates[:, k : k + 1].to(out_dtype) * proj_k
        delta = delta.reshape(*orig_shape, self.out_dim)

        # L12 layer-dropout during training (only once alpha has opened slightly)
        eff_base = base_out
        if self.training and self.l12_drop_p > 0.0 and torch.abs(self.alpha).item() > 1e-3:
            drop_mask = (torch.rand(orig_shape, device=base_out.device) < self.l12_drop_p).unsqueeze(-1)
            eff_base = torch.where(drop_mask, torch.zeros_like(base_out), base_out)

        fused = eff_base + torch.tanh(self.alpha).to(out_dtype) * delta

        # Update aux-loss-free bias without touching autograd
        with torch.no_grad():
            if valid_mask is not None:
                vm = valid_mask.reshape(-1).bool()
                g_mean = gates[vm].float().mean(dim=0) if vm.any() else gates.float().mean(dim=0)
            else:
                g_mean = gates.float().mean(dim=0)
            self.last_gate_means.copy_(g_mean.detach())
            if self.training and self.bias_gamma > 0.0:
                self.router_bias.add_(self.bias_gamma * torch.sign(self.target_gate - g_mean))
                self.router_bias.clamp_(-2.0, 2.0)

        stats = {
            "gates": gates.detach().float().reshape(*orig_shape, self.n_mid_layers),
            "alpha": torch.tanh(self.alpha).detach().float(),
            "gate_means": self.last_gate_means.detach().float(),
            "router_bias": self.router_bias.detach().float(),
        }
        return fused, stats
