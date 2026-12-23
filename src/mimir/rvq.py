"""Clean GPU Residual Vector Quantizer (RVQ) for Mimir v6 Block A paradigm ablation.

4-level RVQ (4 codebooks x 1024 codes x 768-d) trained with EMA updates + dead-code revival.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EMAQuantizer(nn.Module):
    def __init__(self, n_codes: int = 1024, dim: int = 768, decay: float = 0.99, eps: float = 1e-5):
        super().__init__()
        self.n_codes = n_codes
        self.dim = dim
        self.decay = decay
        self.eps = eps
        self.register_buffer("codebook", torch.randn(n_codes, dim) * 0.1)
        self.register_buffer("ema_count", torch.zeros(n_codes))
        self.register_buffer("ema_sum", torch.zeros(n_codes, dim))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def init_from_data(self, x: torch.Tensor):
        # x: [N, D]
        N = x.shape[0]
        if N >= self.n_codes:
            idx = torch.randperm(N, device=x.device)[: self.n_codes]
            cb = x[idx].clone()
        else:
            idx = torch.randint(0, N, (self.n_codes,), device=x.device)
            cb = x[idx].clone() + torch.randn(self.n_codes, self.dim, device=x.device) * 0.01
        self.codebook.copy_(cb)
        self.ema_sum.copy_(cb)
        self.ema_count.fill_(1.0)
        self.initialized.fill_(True)

    @torch.no_grad()
    def assign(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Fast squared L2 distance: ||x||^2 + ||c||^2 - 2 x.c^T
        x_f = x.float()
        c_f = self.codebook.float()
        dist = (
            x_f.pow(2).sum(dim=-1, keepdim=True)
            + c_f.pow(2).sum(dim=-1).unsqueeze(0)
            - 2.0 * (x_f @ c_f.T)
        )
        codes = dist.argmin(dim=-1)
        quant = F.embedding(codes, c_f)
        return codes, quant

    @torch.no_grad()
    def ema_update(self, x: torch.Tensor, codes: torch.Tensor):
        if not bool(self.initialized.item()):
            self.init_from_data(x)
            return
        x_f = x.float()
        counts = torch.bincount(codes, minlength=self.n_codes).float()
        sums = torch.zeros_like(self.codebook, dtype=torch.float32)
        sums.index_add_(0, codes, x_f)

        self.ema_count.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
        self.ema_sum.mul_(self.decay).add_(sums, alpha=1.0 - self.decay)

        # Laplace smoothing
        n = self.ema_count.sum()
        smoothed = (self.ema_count + self.eps) / (n + self.n_codes * self.eps) * n
        self.codebook.copy_(self.ema_sum / smoothed.unsqueeze(-1).clamp(min=self.eps))

        # Revive dead codes with random samples from current batch
        dead = counts == 0
        if dead.any() and x_f.shape[0] > 0:
            n_dead = int(dead.sum().item())
            rep_idx = torch.randint(0, x_f.shape[0], (n_dead,), device=x_f.device)
            self.codebook[dead] = x_f[rep_idx] + torch.randn(n_dead, self.dim, device=x_f.device) * 0.01
            self.ema_sum[dead] = self.codebook[dead]
            self.ema_count[dead] = 1.0


class ResidualVQ(nn.Module):
    def __init__(self, n_levels: int = 4, n_codes: int = 1024, dim: int = 768, decay: float = 0.99):
        super().__init__()
        self.n_levels = n_levels
        self.n_codes = n_codes
        self.dim = dim
        self.levels = nn.ModuleList(
            [EMAQuantizer(n_codes=n_codes, dim=dim, decay=decay) for _ in range(n_levels)]
        )

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode [N, D] -> (codes [N, L] long, quantized [N, D] float32)."""
        res = x.float()
        codes_list = []
        quant_sum = torch.zeros_like(res)
        for q in self.levels:
            c, qv = q.assign(res)
            codes_list.append(c)
            quant_sum = quant_sum + qv
            res = res - qv
        return torch.stack(codes_list, dim=-1), quant_sum

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode [..., L] long -> [..., D] float32."""
        out = torch.zeros(*codes.shape[:-1], self.dim, device=codes.device, dtype=torch.float32)
        for l_idx, q in enumerate(self.levels):
            out = out + F.embedding(codes[..., l_idx], q.codebook.float())
        return out

    @torch.no_grad()
    def fit(self, data: torch.Tensor, batch_size: int = 4096, epochs: int = 6, seed: int = 42):
        """Fast GPU EMA fitting of all 4 RVQ levels on standardized vectors."""
        gen = torch.Generator(device=data.device).manual_seed(seed)
        N = data.shape[0]
        # Init first level from random subset
        init_n = min(N, 8192)
        init_idx = torch.randperm(N, generator=gen, device=data.device)[:init_n]
        res_init = data[init_idx].float()
        for q in self.levels:
            q.init_from_data(res_init)
            _, qv = q.assign(res_init)
            res_init = res_init - qv

        for ep in range(epochs):
            perm = torch.randperm(N, generator=gen, device=data.device)
            for i in range(0, N, batch_size):
                xb = data[perm[i : i + batch_size]].float()
                res = xb
                for q in self.levels:
                    c, qv = q.assign(res)
                    q.ema_update(res, c)
                    res = res - qv
