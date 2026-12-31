#!/usr/bin/env python3
"""Train one of the four ~40M Pure-AV Next-Vector objectives on the local RTX 3060.

Objectives: raw_flow | delta_flow | delta_flow_xmodal | jepa_sigreg
- Same backbone, seed=42, batch order, and exact same step budget across all 4 runs.
- Inputs are ALWAYS full standardized 4V+4A observations (never delta inputs).
- Rolling shard loading (--max-ram-gb 4.0) from data/features_a100_mt paired shards.
- Saves weights+config only (best.pt, no optimizer states) under
  runs/av_nextvec_3060/<objective>/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mimir.model_av_encoder import (  # noqa: E402
    AVEncoder,
    AVEncoderConfig,
    AVNextVecModel,
    LATENT_DIM,
    N_A,
    N_V,
    audio_layer_name,
    save_av_checkpoint,
)

DATA_DIR = ROOT / "data" / "features_a100_mt"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_data_paths(data_dir: Path) -> Tuple[Path, Path]:
    """Resolve stats/val paths for either features_a100_mt (a_sub4) or multilayer_wavlm_pilot (a_ml6)."""
    data_dir = Path(data_dir)
    stats_path = data_dir / "stats_ml6.pt"
    if not stats_path.exists():
        stats_path = data_dir / "stats_mt.pt"
    val_path = data_dir / "val_ml6.pt"
    if not val_path.exists():
        val_path = data_dir / "val_mt.pt"
    return stats_path, val_path


def list_train_shards(data_dir: Path) -> List[Path]:
    data_dir = Path(data_dir)
    exclude = (
        "val_mt", "val_ml6", "stats_mt", "stats_ml6", "cremad_", "voxparadox_",
        "librispeech_", "fineweb_", "speech_w", "README",
    )
    sh_dir = data_dir / "train_shards"
    root = sh_dir if sh_dir.is_dir() else data_dir
    return sorted(p for p in root.glob("*.pt") if not p.name.startswith(exclude))


def is_paired_record(r: dict) -> bool:
    if not (r.get("has_v", True) and r.get("has_a", True)):
        return False
    if r.get("v_2x2") is None:
        return False
    return (r.get("a_ml6") is not None) or (r.get("a_sub4") is not None)


def _audio_src(r: dict) -> torch.Tensor:
    a = r.get("a_ml6")
    if a is None:
        a = r.get("a_sub4")
    if a is None:
        raise KeyError("record has neither 'a_ml6' nor 'a_sub4'")
    return a


def audio_num_ticks(r: dict) -> int:
    n = int(r.get("num_ticks", 0) or 0)
    if n <= 0:
        n = int(_audio_src(r).shape[0])
    return n


def normalize_audio_all_layers(r: dict, stats: dict, start: int, T: int) -> torch.Tensor:
    """Normalize audio to [T,4,L,768]. L=6 for a_ml6, L=1 for legacy a_sub4."""
    a = _audio_src(r)[start : start + T].float()
    if r.get("a_ml6") is not None:
        if "a_ml6_mean" in stats:
            am = stats["a_ml6_mean"].float()
            as_ = stats["a_ml6_std"].float().clamp(min=1e-5)
            L_avail = int(a.shape[2])
            if am.ndim == 1:
                am = am.view(1, 1, 1, -1).expand(1, 1, L_avail, -1)
            if as_.ndim == 1:
                as_ = as_.view(1, 1, 1, -1).expand(1, 1, L_avail, -1)
            L = min(L_avail, int(am.shape[0]))
            a = (a[:, :, :L, :] - am[:L].view(1, 1, L, -1)) / as_[:L].view(1, 1, L, -1)
        else:
            am = stats["a_mean"].float()
            as_ = stats["a_std"].float().clamp(min=1e-5)
            a = (a - am.view(1, 1, 1, -1)) / as_.view(1, 1, 1, -1)
    else:
        am = stats["a_mean"].float()
        as_ = stats["a_std"].float().clamp(min=1e-5)
        a = (a - am) / as_
        a = a.unsqueeze(2)  # [T,4,1,768]
    return a


def normalize_clip_slice(r: dict, stats: dict, audio_num_layers: int, start: int, T: int) -> Tuple[torch.Tensor, torch.Tensor]:
    vm, vs = stats["v_mean"].float(), stats["v_std"].float().clamp(min=1e-5)
    v = (r["v_2x2"][start : start + T].float() - vm) / vs
    a_all = normalize_audio_all_layers(r, stats, start, T)
    if int(audio_num_layers) == 1:
        a = a_all[:, :, -1, :]
    else:
        if a_all.shape[2] < int(audio_num_layers):
            raise ValueError(
                f"Requested audio_num_layers={audio_num_layers} but record has only {a_all.shape[2]} layer(s)"
            )
        a = a_all[:, :, : int(audio_num_layers), :]
    return v, a


def compute_delta_rms(data_dir: Path = DATA_DIR, stats: Optional[dict] = None, max_clips: int = 300) -> Dict[str, float]:
    """Deterministic global RMS of raw standardized delta targets for h=1,2 (V,A[,L4,L12])."""
    data_dir = Path(data_dir)
    stats_path, _ = resolve_data_paths(data_dir)
    if stats is None:
        stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    vm, vs = stats["v_mean"].float(), stats["v_std"].float().clamp(min=1e-5)
    ss: Dict[str, float] = {}
    nn_: Dict[str, int] = {}

    def _acc(key: str, x: torch.Tensor) -> None:
        for h in (1, 2):
            delta = x[h:] - x[:-h]
            k = f"{key}_h{h}"
            ss[k] = ss.get(k, 0.0) + float((delta.float() ** 2).sum().item())
            nn_[k] = nn_.get(k, 0) + int(delta.numel())

    for p in list_train_shards(data_dir):
        d = torch.load(p, map_location="cpu", weights_only=False)
        paired = [r for r in d if is_paired_record(r)]
        for r in paired[:max_clips]:
            T = min(int(r.get("num_ticks", 0) or 0), int(r["v_2x2"].shape[0]), int(_audio_src(r).shape[0]), 32)
            if T < 4:
                continue
            v = (r["v_2x2"][:T].float() - vm) / vs
            _acc("v", v)
            a_all = normalize_audio_all_layers(r, stats, 0, T)  # [T,4,L,768]
            _acc("a", a_all[:, :, -1, :])
            L_layers = int(a_all.shape[2])
            if L_layers >= 2:
                for li in range(L_layers):
                    _acc(f"a_{audio_layer_name(L_layers, li)}", a_all[:, :, li, :])
                _acc("a_l12", a_all[:, :, -1, :])
                _acc("a_l4", a_all[:, :, 1, :])
        del d
    out: Dict[str, float] = {}
    for k in ss:
        out[k] = math.sqrt(ss.get(k, 0.0) / max(nn_.get(k, 0), 1))
    for k in ("v_h1", "v_h2", "a_h1", "a_h2"):
        out.setdefault(k, 0.0)
    return out


def close_stream_state(state: Optional[str], epoch: int) -> None:
    pass


class AVPairStream:
    """Deterministic rolling-shard stream of paired A+V training clips."""

    EXCLUDE_PREFIXES = (
        "val_mt", "val_ml6", "stats_mt", "stats_ml6", "cremad_", "voxparadox_",
        "librispeech_", "fineweb_", "speech_w", "README",
    )

    def __init__(
        self,
        data_dir: Path,
        stats: dict,
        max_ram_gb: float = 4.0,
        seed: int = 42,
        max_ticks: int = 32,
        audio_num_layers: int = 1,
    ):
        self.data_dir = Path(data_dir)
        self.stats = stats
        self.vm, self.vs = stats["v_mean"].float(), stats["v_std"].float().clamp(min=1e-5)
        self.max_ticks = int(max_ticks)
        self.audio_num_layers = int(audio_num_layers)
        self.max_ram_bytes = int(max_ram_gb * (1024 ** 3))
        self.rng = np.random.default_rng(int(seed))
        files = list_train_shards(self.data_dir)
        self.files = files
        self.cache: "OrderedDict[str, List[dict]]" = OrderedDict()
        self.cache_sizes: Dict[str, int] = {}
        self.cache_bytes = 0
        self.epoch = 0
        self._iter = None
        log(f"[data] {len(self.files)} paired-candidate shards, rolling cache <= {max_ram_gb:.1f} GiB")

    def _load_shard(self, path: Path) -> List[dict]:
        key = str(path)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        size = path.stat().st_size
        while self.cache and (self.cache_bytes + size > self.max_ram_bytes):
            old_key, _ = self.cache.popitem(last=False)
            self.cache_bytes -= self.cache_sizes.pop(old_key, 0)
        raw = torch.load(path, map_location="cpu", weights_only=False)
        paired = [r for r in raw if is_paired_record(r) and int(r.get("num_ticks", 0)) >= 4]
        del raw
        self.cache[key] = paired
        self.cache_sizes[key] = size
        self.cache_bytes += size
        return paired

    def _prep_clip(self, r: dict) -> dict:
        T_full = min(int(r["num_ticks"]), int(r["v_2x2"].shape[0]), int(_audio_src(r).shape[0]))
        if T_full < 4:
            return None
        start = 0
        T = T_full
        if T_full > self.max_ticks:
            start = int(self.rng.integers(0, T_full - self.max_ticks + 1))
            T = self.max_ticks
        v, a = normalize_clip_slice(r, self.stats, self.audio_num_layers, start, T)
        return {"v": v, "a": a, "T": T}

    def _iter_epoch(self):
        files = list(self.files)
        self.rng.shuffle(files)
        for path in files:
            paired = self._load_shard(path)
            if not paired:
                continue
            order = self.rng.permutation(len(paired))
            for idx in order:
                clip = self._prep_clip(paired[int(idx)])
                if clip is not None:
                    yield clip

    def next_clip(self) -> dict:
        while True:
            if self._iter is None:
                self._iter = self._iter_epoch()
            try:
                return next(self._iter)
            except StopIteration:
                self._iter = self._iter_epoch()
                self.epoch += 1

    def get_batch(self, batch_size: int) -> dict:
        clips = [self.next_clip() for _ in range(batch_size)]
        return _collate_clips(clips)


def _collate_clips(clips: List[dict]) -> dict:
    Tmax = max(c["T"] for c in clips)
    B = len(clips)
    v = torch.zeros(B, Tmax, N_V, LATENT_DIM, dtype=torch.float32)
    a_shape = tuple(clips[0]["a"].shape[1:])  # (4,768) or (4,L,768)
    a = torch.zeros((B, Tmax) + a_shape, dtype=torch.float32)
    valid = torch.zeros(B, Tmax, dtype=torch.bool)
    lengths = torch.zeros(B, dtype=torch.long)
    for i, c in enumerate(clips):
        T = c["T"]
        v[i, :T] = c["v"]
        a[i, :T] = c["a"]
        valid[i, :T] = True
        lengths[i] = T
    return {"v": v, "a": a, "valid": valid, "lengths": lengths, "T": Tmax}


def _cache_bytes_fix(stream: AVPairStream, path: Path) -> None:
    pass


def collate_val_clips(
    data_dir: Path = DATA_DIR,
    stats: Optional[dict] = None,
    max_clips: int = 32,
    max_ticks: int = 32,
    audio_num_layers: int = 1,
) -> dict:
    data_dir = Path(data_dir)
    stats_path, val_path = resolve_data_paths(data_dir)
    if stats is None:
        stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    val = torch.load(val_path, map_location="cpu", weights_only=False)
    paired = [r for r in val if is_paired_record(r)][:max_clips]
    clips = []
    for r in paired:
        T = min(int(r["num_ticks"]), int(r["v_2x2"].shape[0]), int(_audio_src(r).shape[0]), max_ticks)
        if T < 2:
            continue
        v, a = normalize_clip_slice(r, stats, audio_num_layers, 0, T)
        clips.append({"v": v, "a": a, "T": T})
    if not clips:
        raise ValueError(f"No paired validation clips found in {val_path}")
    return _collate_clips(clips)


# ---------------------------------------------------------------------------
# Objective losses
# ---------------------------------------------------------------------------

def _select_pairs(mask: torch.Tensor, lengths: torch.Tensor, horizon: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """mask: [B,T] bool; returns (b_idx, t_idx) where mask[b,t] and t+h < lengths[b]."""
    B, T = mask.shape
    t_idx = torch.arange(T - horizon, device=mask.device)
    valid = mask[:, : T - horizon] & (t_idx.view(1, -1) + horizon < lengths.view(B, 1))
    return torch.nonzero(valid, as_tuple=True)


def _masked_mean_tokens(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """h: [B,T,4,D], mask: [B,T] bool -> [B,T,D] mean over 4 slots."""
    return h.mean(dim=2)


def sample_modality_dropout(B: int, p_drop_v: float, p_drop_a: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample per-clip modality dropout; never drop both V and A on the same clip."""
    dv = torch.rand(B, device=device) < p_drop_v
    da = torch.rand(B, device=device) < p_drop_a
    both = dv & da
    if both.any():
        flip = torch.rand(B, device=device) < 0.5
        dv = torch.where(both, flip, dv)
        da = torch.where(both, ~flip, da)
    return dv, da


def compute_losses(
    model: AVNextVecModel,
    batch: dict,
    device: torch.device,
    training: bool = True,
    p_drop_v: float = 0.15,
    p_drop_a: float = 0.15,
    df_noise_p: float = 0.5,
    use_df_noise: bool = True,
    num_samples: int = 4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    v = batch["v"].to(device, non_blocking=True)
    a = batch["a"].to(device, non_blocking=True)
    valid = batch["valid"].to(device, non_blocking=True)
    lengths = batch["lengths"].to(device, non_blocking=True)
    B, T, _, _ = v.shape
    objective = model.objective

    # ---- Modality dropout (train only; never drop both on the same clip)
    v_present = valid.clone()
    a_present = valid.clone()
    if training and (p_drop_v > 0 or p_drop_a > 0):
        dv, da = sample_modality_dropout(B, p_drop_v, p_drop_a, device)
        v_present = v_present & ~dv.unsqueeze(1)
        a_present = a_present & ~da.unsqueeze(1)

    v_in = v
    a_in = a

    # ---- Run C pair-swap audio construction (before DF noise)
    swapped = torch.zeros(B, dtype=torch.bool, device=device)
    if objective == "delta_flow_xmodal" and training:
        swapped = torch.rand(B, device=device) < model.pair_swap_p
        if swapped.any():
            a_in = a_in.clone()
            Tmax = a.shape[1]
            idxs = torch.nonzero(swapped, as_tuple=True)[0].tolist()
            for i in idxs:
                Ti = int(lengths[i].item())
                if torch.rand(1, device=device).item() < 0.5:
                    sign = 1 if torch.rand(1, device=device).item() < 0.5 else -1
                    mag = int(torch.randint(2, 7, (1,), device=device).item())
                    shift = sign * mag
                    if shift % Ti == 0:
                        shift = 2 if Ti != 2 else 1
                    a_sw = torch.roll(a[i, :Ti], shifts=shift, dims=0)
                else:
                    j = int(torch.randint(0, B - 1, (1,), device=device).item())
                    if j >= i:
                        j += 1
                    Tj = int(lengths[j].item())
                    if Tj >= Ti:
                        a_sw = a[j, :Ti].clone()
                    else:
                        idx_t = torch.arange(Ti, device=device).clamp(max=Tj - 1)
                        a_sw = a[j][idx_t].clone()
                if a_sw.shape[0] < Tmax:
                    pad = a_sw[-1:].expand((Tmax - a_sw.shape[0],) + tuple(a_sw.shape[1:]))
                    a_sw = torch.cat([a_sw, pad], dim=0)
                a_in[i, :Tmax] = a_sw[:Tmax]

    # ---- Diffusion-Forcing input noise (flow runs A/B/C; p=0.5, sigma ~ U(0.02,0.15))
    if training and use_df_noise and objective != "jepa_sigreg" and df_noise_p > 0:
        noisy = torch.rand(B, device=device) < df_noise_p
        if noisy.any():
            sigma = torch.empty(B, device=device).uniform_(0.02, 0.15)
            sigma = torch.where(noisy, sigma, torch.zeros_like(sigma))
            v_in = v_in + sigma.view(B, 1, 1, 1) * torch.randn_like(v_in)
            sigma_a = sigma.view((B,) + (1,) * (a_in.ndim - 1))
            a_in = a_in + sigma_a * torch.randn_like(a_in)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        h = model.encode(v_in, a_in, v_mask=v_present, a_mask=a_present)
    h_v, h_a = AVEncoder.split_modalities(h)  # [B,T,4,d]
    hv_pool = h_v.mean(dim=2)
    ha_pool = h_a.mean(dim=2)

    zero = h.sum() * 0.0
    metrics: Dict[str, float] = {}

    if objective in ("raw_flow", "delta_flow", "delta_flow_xmodal"):
        l_mod = {}
        for mod, x_clean, present, h_mod in (
            ("v", v, v_present, h_v),
            ("a", a, a_present, h_a),
        ):
            losses_h = []
            for hz in model.horizons:
                pair_mask = present & torch.roll(valid, shifts=-hz, dims=1)
                # prevent wrap-around from last valid tick
                pair_mask[:, -hz:] = False
                bidx, tidx = _select_pairs(pair_mask, lengths, hz)
                if bidx.numel() == 0:
                    continue
                cond = h_mod[bidx, tidx].reshape(-1, model.cfg.d_model).float()
                hz_arg = None if objective == "raw_flow" else hz
                if mod == "a" and x_clean.ndim == 5 and model.audio_target_mode == "all6":
                    # Layer-conditioned all-6-layer delta flow: one shared 768-d Flow head,
                    # conditioned on learned layer_emb[l] + horizon_emb[h]. Train on 2
                    # uniformly sampled layers per batch for speed; validate on all 6.
                    L_layers = int(x_clean.shape[3])
                    if training:
                        n_sel = min(2, L_layers)
                        sel_layers = torch.randperm(L_layers, device=device)[:n_sel].tolist()
                    else:
                        sel_layers = list(range(L_layers))
                    layer_losses = []
                    for l_idx in sel_layers:
                        l_name = audio_layer_name(L_layers, int(l_idx))
                        xi = x_clean[..., int(l_idx), :]
                        target_raw = xi[bidx, tidx + hz].reshape(-1, LATENT_DIM).float()
                        x_t = xi[bidx, tidx].reshape(-1, LATENT_DIM).float()
                        key = f"a_{l_name}_h{hz}"
                        rms = float(model.delta_rms.get(key, model.delta_rms.get(f"a_h{hz}", 1.0)))
                        target = (target_raw - x_t) / (rms + 1e-4) if objective != "raw_flow" else target_raw
                        lh_l = model.flow_loss(
                            cond, target, "a", horizon=hz_arg, num_samples=num_samples,
                            layer_idx=int(l_idx),
                        )
                        layer_losses.append(lh_l)
                    lh = torch.stack(layer_losses).mean() if layer_losses else zero
                else:
                    if mod == "a":
                        if x_clean.ndim == 5:
                            layer_items = list(zip(model.audio_target_layers, model.audio_target_names))
                        else:
                            layer_items = [(None, "l12")]
                        target_parts = []
                        for l_idx, l_name in layer_items:
                            xi = x_clean[..., l_idx, :] if l_idx is not None else x_clean
                            target_raw = xi[bidx, tidx + hz].reshape(-1, LATENT_DIM).float()
                            if objective == "raw_flow":
                                target_parts.append(target_raw)
                            else:
                                x_t = xi[bidx, tidx].reshape(-1, LATENT_DIM).float()
                                key = f"a_{l_name}_h{hz}"
                                rms = float(model.delta_rms.get(key, model.delta_rms.get(f"a_h{hz}", 1.0)))
                                target_parts.append((target_raw - x_t) / (rms + 1e-4))
                        target = torch.cat(target_parts, dim=-1)
                    else:
                        target_raw = x_clean[bidx, tidx + hz].reshape(-1, LATENT_DIM).float()
                        if objective == "raw_flow":
                            target = target_raw
                        else:
                            x_t = x_clean[bidx, tidx].reshape(-1, LATENT_DIM).float()
                            rms = float(model.delta_rms.get(f"v_h{hz}", 1.0))
                            target = (target_raw - x_t) / (rms + 1e-4)
                    lh = model.flow_loss(cond, target, mod, horizon=hz_arg, num_samples=num_samples)
                losses_h.append(lh)
                metrics[f"flow_{mod}_h{hz}"] = float(lh.detach().item())
            if losses_h:
                l_mod[mod] = torch.stack(losses_h).mean()
            else:
                l_mod[mod] = zero
        l_flow = 0.5 * (l_mod["v"] + l_mod["a"])
        loss = l_flow
        metrics["l_flow"] = float(l_flow.detach().item())

        if objective == "delta_flow_xmodal":
            # ---- Cross-Modal Future InfoNCE (weight 0.5)
            clip_ok = (v_present.any(dim=1) & a_present.any(dim=1) & ~swapped)  # [B]
            tick_ok = clip_ok.unsqueeze(1) & valid & v_present & a_present
            key_flat = tick_ok.reshape(-1)  # [B*T]
            key_flat_idx = torch.nonzero(key_flat, as_tuple=True)[0]
            if key_flat_idx.numel() >= 2:
                # key coordinates
                key_b = key_flat_idx // T
                key_t = key_flat_idx % T
                flat_to_pos = {int(f): pos for pos, f in enumerate(key_flat_idx.tolist())}
                inf_losses = []
                for direction in ("v2a", "a2v"):
                    proj = model.proj_v2a if direction == "v2a" else model.proj_a2v
                    q_src = hv_pool if direction == "v2a" else ha_pool
                    k_src = ha_pool if direction == "v2a" else hv_pool
                    keys = F.normalize(k_src.reshape(-1, model.cfg.d_model)[key_flat_idx].float(), dim=-1)
                    keys = keys.detach()
                    for hz in (1, 2):
                        bidx, tidx = _select_pairs(tick_ok, lengths, hz)
                        if bidx.numel() == 0:
                            continue
                        q = F.normalize(proj(q_src[bidx, tidx].float()), dim=-1)
                        logits = (q @ keys.t()) / model.infonce_tau  # [Nq, K]
                        tgt_pos = []
                        keep = []
                        for row, (b_i, t_i) in enumerate(zip(bidx.tolist(), tidx.tolist())):
                            flat_pos = b_i * T + (t_i + hz)
                            pos = flat_to_pos.get(flat_pos)
                            if pos is None:
                                keep.append(False)
                                tgt_pos.append(0)
                                continue
                            keep.append(True)
                            tgt_pos.append(pos)
                        if not all(keep):
                            keep_idx = [i for i, k in enumerate(keep) if k]
                            if not keep_idx:
                                continue
                            logits = logits[keep_idx]
                            q_b = bidx[keep_idx]
                            q_target_t = (tidx[keep_idx] + hz)
                            tgt_pos = [tgt_pos[i] for i in keep_idx]
                        else:
                            q_b = bidx
                            q_target_t = tidx + hz
                        allowed = (key_b.unsqueeze(0) != q_b.unsqueeze(1)) | (
                            (key_t.unsqueeze(0) - q_target_t.unsqueeze(1)).abs() >= 3
                        )
                        pos_t = torch.tensor(tgt_pos, device=device, dtype=torch.long)
                        allowed.scatter_(1, pos_t.unsqueeze(1), True)
                        logits = logits.masked_fill(~allowed, -1e4)
                        inf_losses.append(F.cross_entropy(logits.float(), pos_t))
                if inf_losses:
                    l_inf = torch.stack(inf_losses).mean()
                else:
                    l_inf = zero
            else:
                l_inf = zero
            loss = loss + model.infonce_weight * l_inf
            metrics["l_infonce"] = float(l_inf.detach().item())

            # ---- Pair-Swap Sync Head (weight 0.25; training only)
            both_clip = v_present.any(dim=1) & a_present.any(dim=1) & valid.any(dim=1)
            if training and both_clip.sum() >= 1:
                # masked mean over valid ticks per clip
                vm_ = valid.float().unsqueeze(-1)
                hv_clip = (h_v * vm_.unsqueeze(-1)).sum(dim=(1, 2)) / vm_.sum(dim=1).clamp(min=1) / 4.0
                ha_clip = (h_a * vm_.unsqueeze(-1)).sum(dim=(1, 2)) / vm_.sum(dim=1).clamp(min=1) / 4.0
                rows = torch.cat([hv_clip, ha_clip], dim=-1)[both_clip].float()
                labels = swapped[both_clip].float()
                logits = model.pair_swap_head(rows).squeeze(-1).float()
                l_pair = F.binary_cross_entropy_with_logits(logits, labels)
            else:
                l_pair = zero + 0.0 * sum(p.sum() for p in model.pair_swap_head.parameters())
            loss = loss + model.pair_swap_weight * l_pair
            metrics["l_pair_swap"] = float(l_pair.detach().item())

    else:  # jepa_sigreg
        def clip_tok_mean(x: torch.Tensor) -> torch.Tensor:
            return x.mean(dim=2)  # [B,T,768]

        v_mean_tok = clip_tok_mean(v)
        a_for_tok = a if a.ndim == 4 else a[..., -1, :]
        a_mean_tok = clip_tok_mean(a_for_tok)
        dirs = [("v", "v", 0), ("v", "a", 1), ("a", "v", 2), ("a", "a", 3)]
        jepa_losses = []
        fut_losses, del_losses = [], []
        for src_name, tgt_name, dir_idx in dirs:
            src_present = v_present if src_name == "v" else a_present
            src_pool = hv_pool if src_name == "v" else ha_pool
            tgt_tok = v_mean_tok if tgt_name == "v" else a_mean_tok
            for hz in (1, 2):
                pair_mask = src_present & torch.roll(valid, shifts=-hz, dims=1)
                pair_mask[:, -hz:] = False
                bidx, tidx = _select_pairs(pair_mask, lengths, hz)
                if bidx.numel() == 0:
                    continue
                h_in = src_pool[bidx, tidx].float()
                fut_hat, del_hat = model.jepa_predict(h_in, dir_idx, hz)
                fut_tgt = tgt_tok[bidx, tidx + hz].float()
                cur_tgt = tgt_tok[bidx, tidx].float()
                rms = float(model.delta_rms.get(f"{tgt_name}_h{hz}", 1.0))
                del_tgt = (fut_tgt - cur_tgt) / (rms + 1e-4)
                l_fut = (1.0 - F.cosine_similarity(fut_hat, fut_tgt, dim=-1)).mean() + 0.5 * F.mse_loss(fut_hat, fut_tgt)
                l_del = F.mse_loss(del_hat, del_tgt)
                jepa_losses.append(l_fut + l_del)
                fut_losses.append(l_fut.detach())
                del_losses.append(l_del.detach())
        l_jepa = torch.stack(jepa_losses).mean() if jepa_losses else zero
        metrics["l_jepa"] = float(l_jepa.detach().item())
        metrics["l_jepa_future"] = float(torch.stack(fut_losses).mean().item()) if fut_losses else 0.0
        metrics["l_jepa_delta"] = float(torch.stack(del_losses).mean().item()) if del_losses else 0.0

        # SIGReg on backbone pooled representations across flattened valid (B*T) tokens
        z_v = hv_pool[v_present]
        z_a = ha_pool[a_present]
        sig_terms = []
        if z_v.shape[0] >= 2:
            sig_terms.append(model.sigreg(z_v.float()))
        if z_a.shape[0] >= 2:
            sig_terms.append(model.sigreg(z_a.float()))
        if sig_terms:
            l_sig = torch.stack(sig_terms).mean()
        else:
            l_sig = zero
        loss = l_jepa + model.sigreg_lambda * l_sig
        metrics["l_sigreg"] = float(l_sig.detach().item())

    # ---- Current-tick multi-layer WavLM preservation recon head (masked on audio drop)
    if model.ml6_recon_head is not None and model.ml6_recon_weight > 0.0:
        pred_recon = model.ml6_recon_head(h_a.float())  # [B,T,4,L*768]
        target_a = a if a.ndim == 5 else a.unsqueeze(2)  # [B,T,4,L,768]
        L_layers = int(target_a.shape[3])
        pred_recon = pred_recon.view(B, T, N_A, L_layers, LATENT_DIM)
        recon_mask = a_present.view(B, T, 1, 1, 1).expand_as(pred_recon)
        if bool(recon_mask.any()):
            l_recon = F.mse_loss(pred_recon[recon_mask], target_a.float()[recon_mask])
        else:
            l_recon = zero + 0.0 * sum(p.sum() for p in model.ml6_recon_head.parameters())
        loss = loss + model.ml6_recon_weight * l_recon
        metrics["l_recon"] = float(l_recon.detach().item())

    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss: {loss.item()} metrics={metrics}")
    return loss, metrics


def get_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.05, min_ratio: float = 0.05) -> float:
    warmup = max(1, int(total_steps * warmup_frac))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def setup_wandb(args, param_count: dict, delta_rms: dict):
    if args.wandb_mode == "disabled":
        return None
    try:
        import wandb
        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"av_nextvec_3060_{args.objective}",
            mode=args.wandb_mode,
            config={
                "objective": args.objective,
                "steps": args.steps,
                "micro_bs": args.micro_bs,
                "grad_accum": args.grad_accum,
                "max_ticks": args.max_ticks,
                "lr": args.lr,
                "wd": args.wd,
                "seed": args.seed,
                "param_count": param_count,
                "delta_rms": delta_rms,
                "audio_num_layers": args.audio_num_layers,
                "ml6_target_mode": args.ml6_target_mode,
                "ml6_recon_weight": args.ml6_recon_weight,
                "ml6_residual_skip": args.ml6_residual_skip,
                "num_samples": args.num_samples,
                "data_dir": args.data_dir,
            },
        )
        return run
    except Exception as e:
        log(f"[wandb] init failed: {e}")
        return None


def run_validation(model, val_batch, device, args, delta_rms) -> float:
    model.eval()
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed(1234)
        with torch.no_grad():
            loss, _ = compute_losses(
                model, val_batch, device, training=False,
                p_drop_v=0.0, p_drop_a=0.0, df_noise_p=0.0, use_df_noise=False,
                num_samples=args.num_samples,
            )
    model.train()
    return float(loss.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", required=True, choices=list(AVNextVecModel.OBJECTIVES))
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--audio-num-layers", type=int, default=1)
    ap.add_argument("--ml6-target-mode", choices=["l12", "l4_l12", "all6"], default=None)
    ap.add_argument("--ml6-recon-weight", type=float, default=0.0)
    ap.add_argument("--ml6-residual-skip", action="store_true")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-ticks", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-samples", type=int, default=4)
    ap.add_argument("--p-drop-v", type=float, default=0.15)
    ap.add_argument("--p-drop-a", type=float, default=0.15)
    ap.add_argument("--df-noise-p", type=float, default=0.5)
    ap.add_argument("--max-ram-gb", type=float, default=4.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--wandb-project", default="mimir")
    ap.add_argument("--wandb-run-name", default=None)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    data_dir = Path(args.data_dir)
    if args.ml6_target_mode is None:
        args.ml6_target_mode = "l4_l12" if args.audio_num_layers > 1 else "l12"
    if args.ml6_target_mode in ("l4_l12", "all6") and args.audio_num_layers < 2:
        raise ValueError(f"--ml6-target-mode {args.ml6_target_mode} requires --audio-num-layers >= 2")
    if args.ml6_residual_skip and args.audio_num_layers < 2:
        raise ValueError("--ml6-residual-skip requires --audio-num-layers >= 2")

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "runs" / "av_nextvec_3060" / args.objective)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_path, _val_path = resolve_data_paths(data_dir)
    stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    delta_rms = compute_delta_rms(data_dir, stats) if args.objective != "raw_flow" else {}
    cfg = AVEncoderConfig(max_ticks=48, audio_num_layers=args.audio_num_layers)
    model = AVNextVecModel(
        cfg=cfg,
        objective=args.objective,
        flow_num_samples=args.num_samples,
        delta_rms=delta_rms,
        audio_target_mode=args.ml6_target_mode,
        ml6_recon_weight=args.ml6_recon_weight,
        ml6_residual_skip=args.ml6_residual_skip,
    ).to(device)
    param_count = model.parameter_count()
    log(f"[model] objective={args.objective} params={param_count} audio_layers={args.audio_num_layers} target={args.ml6_target_mode} recon_w={args.ml6_recon_weight} skip={args.ml6_residual_skip} delta_rms={delta_rms}")
    if device.type == "cuda":
        log(f"[cuda] {torch.cuda.get_device_name(device)} VRAM={torch.cuda.get_device_properties(device).total_memory/1e9:.2f}GB")

    wb = setup_wandb(args, param_count, delta_rms)
    stream = AVPairStream(
        data_dir, stats, max_ram_gb=args.max_ram_gb, seed=args.seed,
        max_ticks=args.max_ticks, audio_num_layers=args.audio_num_layers,
    )
    val_batch = collate_val_clips(
        data_dir, stats, max_clips=32, max_ticks=args.max_ticks,
        audio_num_layers=args.audio_num_layers,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    best_val = float("inf")
    best_step = -1
    model.train()
    t_start = time.time()
    t_last = t_start
    running = {}
    run_count = 0
    last_saved_step = -1

    for step in range(args.steps):
        lr = get_lr(step, args.steps, args.lr, args.warmup_frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_metrics = {}
        accum_loss = 0.0
        for k in range(args.grad_accum):
            batch = stream.get_batch(args.micro_bs)
            loss, metrics = compute_losses(
                model, batch, device, training=True,
                p_drop_v=args.p_drop_v, p_drop_a=args.p_drop_a,
                df_noise_p=args.df_noise_p, use_df_noise=(args.objective != "jepa_sigreg"),
                num_samples=args.num_samples,
            )
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.detach().item()) / args.grad_accum
            for mk, mv in metrics.items():
                step_metrics[mk] = step_metrics.get(mk, 0.0) + mv / args.grad_accum
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        optimizer.step()
        step_metrics["loss"] = accum_loss
        step_metrics["grad_norm"] = grad_norm
        step_metrics["lr"] = lr

        if run_count == 0:
            running = dict(step_metrics)
        else:
            alpha = 0.1
            for mk, mv in step_metrics.items():
                running[mk] = running.get(mk, mv) * (1.0 - alpha) + mv * alpha
        run_count += 1

        if (step + 1) % args.log_every == 0 or step == 0 or step == args.steps - 1:
            now = time.time()
            s_per_step = (now - t_last) / max(1, (args.log_every if step > 0 else 1))
            t_last = now
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            msg = (
                f"step {step+1}/{args.steps} loss={accum_loss:.4f} "
                + " ".join(f"{k}={v:.4f}" for k, v in step_metrics.items() if k not in ("loss",))
                + f" s/step={s_per_step:.3f} peak_vram={peak_gb:.2f}GB"
            )
            log(msg)
            if wb is not None:
                wb.log({**{k: v for k, v in step_metrics.items()}, "step": step + 1, "s_per_step": s_per_step, "peak_vram_gb": peak_gb}, step=step + 1)

        # validation + best checkpoint
        if ((step + 1) % args.eval_every == 0 or step == args.steps - 1) and not args.no_save:
            val_loss = run_validation(model, val_batch, device, args, delta_rms)
            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
                best_step = step + 1
                save_av_checkpoint(
                    model,
                    str(out_dir / "best.pt"),
                    extra={
                        "step": best_step,
                        "val_loss": best_val,
                        "train_args": vars(args),
                        "delta_rms": delta_rms,
                    },
                )
                last_saved_step = step + 1
            log(f"[val] step={step+1} val_loss={val_loss:.4f} best={best_val:.4f}@{best_step} saved_best={is_best}")
            if wb is not None:
                wb.log({"val_loss": val_loss, "best_val_loss": best_val, "best_step": best_step}, step=step + 1)

    elapsed = time.time() - t_start
    through = args.steps / max(elapsed, 1e-6)
    log(f"[done] objective={args.objective} steps={args.steps} elapsed={elapsed:.1f}s ({elapsed/60:.2f} min) throughput={through:.2f} steps/s peak_vram={torch.cuda.max_memory_allocated(device)/1e9 if device.type=='cuda' else 0:.2f}GB")
    summary = {
        "objective": args.objective,
        "steps": args.steps,
        "elapsed_sec": elapsed,
        "steps_per_sec": through,
        "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0,
        "param_count": param_count,
        "best_val_loss": best_val,
        "best_step": best_step,
        "audio_num_layers": args.audio_num_layers,
        "audio_target_mode": model.audio_target_mode,
        "ml6_recon_weight": args.ml6_recon_weight,
        "ml6_residual_skip": args.ml6_residual_skip,
        "num_samples": args.num_samples,
        "delta_rms": delta_rms,
        "out_dir": str(out_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    if wb is not None:
        wb.log({"final_steps_per_sec": through, "final_elapsed_sec": elapsed})
        wb.finish()


if __name__ == "__main__":
    main()
