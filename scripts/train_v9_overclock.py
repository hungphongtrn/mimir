"""DDP-ready training script for Mimir v9 (Overclocked RoBERTa-Vector AR + Continuous Flow).

Key upgrades over v8 (train_a100_multitoken.py):
  - Overclocked full-backbone AR text inside each 0.5s clock tick:
      Tick t = [4V | 4A | <BOT>, e(w_1), ..., e(w_{N_t})] -> predicts [w_1, ..., w_{N_t}, <EOT>]
  - Unified Next-Vector Prediction via MAR Flow-Matching on ALL 3 modalities (V, A, W),
    where W vectors are normalized frozen roberta-base word_embeddings (~N(0, 1)).
  - Tied RoBERTa-embedding decoder (lm_proj(h) @ E_roberta.T) on ALL overclocked text
    positions (no 128-token truncation!) for sharp discrete token decoding & fair val_ppl.
  - 50-step running average logging for smooth, low-noise W&B curves.
  - 100% compatible with existing 1,226h shards (hungphongtrn/mimir-multitoken-2hz) —
    zero data re-extraction required!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import MimirV9Overclock, OverclockConfig, ROBERTA_EOT_ID

PRESETS = {
    "60m": dict(n_v=4, n_a=4, latent_dim=768, d_model=512, n_layers=10, n_heads=8, ffn_hidden=1408, flow_hidden_dim=512, flow_layers=3, dropout=0.1, max_ticks=64, max_w_per_tick=12),
    "120m": dict(n_v=4, n_a=4, latent_dim=768, d_model=768, n_layers=12, n_heads=12, ffn_hidden=2048, flow_hidden_dim=640, flow_layers=3, dropout=0.1, max_ticks=64, max_w_per_tick=12),
    "150m": dict(n_v=4, n_a=4, latent_dim=768, d_model=896, n_layers=14, n_heads=14, ffn_hidden=2432, flow_hidden_dim=768, flow_layers=3, dropout=0.1, max_ticks=64, max_w_per_tick=12),
    "250m": dict(n_v=4, n_a=4, latent_dim=768, d_model=1024, n_layers=16, n_heads=16, ffn_hidden=2816, flow_hidden_dim=896, flow_layers=3, dropout=0.1, max_ticks=64, max_w_per_tick=12),
}


def unwrap(model):
    m = model.module if isinstance(model, DDP) else model
    return m._orig_mod if hasattr(m, "_orig_mod") else m


def flow_loss_tokens(head, h: torch.Tensor, target: torch.Tensor, num_samples: int = 4) -> torch.Tensor:
    N, H_dim = h.shape
    D_tgt = target.shape[-1]
    if N == 0:
        return h.sum() * 0.0
    hr = h.unsqueeze(1).expand(N, num_samples, H_dim).reshape(N * num_samples, H_dim)
    tr = target.unsqueeze(1).expand(N, num_samples, D_tgt).reshape(N * num_samples, D_tgt)
    eps = torch.randn_like(tr)
    tau = torch.rand(N * num_samples, device=tr.device, dtype=tr.dtype)
    tau_col = tau.unsqueeze(-1)
    x_tau = tau_col * tr + (1.0 - tau_col) * eps
    v_target = tr - eps
    v_pred = head(x_tau, tau, hr)
    return F.mse_loss(v_pred, v_target)


def classify_shard_path(p: Path) -> str:
    n = p.name.lower()
    if n.startswith(("shofo", "finevideo")):
        return "sync"
    if n.startswith(("librispeech", "speech")):
        return "aw"
    return "w"


def discover_shards(data_dir: Path, rank: int, world_size: int):
    all_paths: Dict[str, List[Path]] = {"sync": [], "aw": [], "w": []}
    for p in sorted(data_dir.glob("*.pt")):
        if p.name in ("val_mt.pt", "stats_mt.pt"):
            continue
        all_paths[classify_shard_path(p)].append(p)

    my_paths: Dict[str, List[Path]] = {}
    for k in ("sync", "aw", "w"):
        if len(all_paths[k]) >= world_size:
            my_paths[k] = all_paths[k][rank::world_size]
        else:
            my_paths[k] = list(all_paths[k])

    val_p = data_dir / "val_mt.pt"
    val_recs = torch.load(val_p, map_location="cpu", weights_only=False) if val_p.exists() else []
    if rank == 0:
        print(
            f"Discovered shards (total): sync={len(all_paths['sync'])}, aw={len(all_paths['aw'])}, w={len(all_paths['w'])}, val={len(val_recs)} | "
            f"rank0 share: sync={len(my_paths['sync'])}, aw={len(my_paths['aw'])}, w={len(my_paths['w'])}",
            flush=True,
        )
    return all_paths, my_paths, val_recs


def load_ram_pool(my_paths: Dict[str, List[Path]], max_ram_gb: float, rank: int):
    gc.collect()
    tot_gb = sum(p.stat().st_size for lst in my_paths.values() for p in lst) / (1024 ** 3)
    preload_all = tot_gb <= max_ram_gb
    by_mod: Dict[str, List[dict]] = {"sync": [], "aw": [], "w": []}
    budget_bytes = int(max_ram_gb * (1024 ** 3))

    if preload_all:
        for k in ("sync", "aw", "w"):
            for p in my_paths[k]:
                recs = torch.load(p, map_location="cpu", weights_only=False)
                by_mod[k].extend(recs)
                del recs
    else:
        caps = {"sync": max(1, int(budget_bytes * 0.50)), "aw": max(1, int(budget_bytes * 0.30)), "w": max(1, int(budget_bytes * 0.20))}
        for k in ("sync", "aw", "w"):
            cands = list(my_paths[k])
            random.shuffle(cands)
            used = 0
            for p in cands:
                sz = p.stat().st_size
                if used > 0 and used + sz > caps[k]:
                    break
                recs = torch.load(p, map_location="cpu", weights_only=False)
                by_mod[k].extend(recs)
                del recs
                used += sz
    gc.collect()
    if rank == 0:
        tag = "PRELOADED_ALL" if preload_all else f"ROTATING(<={max_ram_gb:.1f}GB)"
        print(f"  [POOL {tag}] rank0: sync={len(by_mod['sync'])}, aw={len(by_mod['aw'])}, w={len(by_mod['w'])} (disk_share={tot_gb:.2f} GB)", flush=True)
    return by_mod, preload_all


def estimate_residual_v_std(recs: List[dict], stats: dict, max_clips: int = 200) -> float:
    """Estimate empirical std of normalized (V_{t+1} - V_t) for unit-variance residual Flow."""
    vm, vs = stats["v_mean"], stats["v_std"]
    diffs = []
    for r in recs:
        if r.get("v_2x2") is None or int(r["num_ticks"]) < 2:
            continue
        vn = (r["v_2x2"].float() - vm) / vs
        diffs.append((vn[1:] - vn[:-1]).reshape(-1))
        if len(diffs) >= max_clips:
            break
    if not diffs:
        return 0.40
    all_d = torch.cat(diffs, dim=0)
    return float(all_d.std(unbiased=False).clamp(min=1e-3).item())


def collate_overclock(
    recs: List[dict],
    stats: dict,
    max_ticks: int = 48,
    max_w_per_tick: int = 12,
    max_seq_len: int = 768,
    residual_v: bool = False,
    residual_v_std: float = 0.40,
) -> dict:
    """Pack variable-rate overclocked sequences [B, S_max, ...] on CPU.

    Inside each tick t:
      [V0..V3 (4) | A0..A3 (4) | <BOT> (1), w_1, ..., w_{N_t}]
    Targets:
      - V_t (t < T-1) -> V_{t+1}
      - A_t (t < T-1) -> A_{t+1}
      - W_{t, k} (k=0..N_t) -> w_{t, k+1} (with w_{t, N_t+1} = ROBERTA_EOT_ID)
    """
    vm, vs = stats["v_mean"], stats["v_std"]
    am, as_ = stats["a_mean"], stats["a_std"]

    # First pass: determine per-clip sequence length and build lightweight lists
    clips_meta = []
    max_s = 1
    for r in recs:
        T = min(int(r["num_ticks"]), max_ticks)
        has_v = r.get("v_2x2") is not None
        has_a = r.get("a_sub4") is not None
        ht = r["has_text"][:T].bool()
        bpe = r.get("bpe_ids", [])

        v_norm = ((r["v_2x2"][:T].float() - vm) / vs) if has_v else None
        a_norm = ((r["a_sub4"][:T].float() - am) / as_) if has_a else None

        tick_toks = []
        s_len = 0
        used_T = 0
        for t in range(T):
            toks = [int(x) for x in bpe[t][:max_w_per_tick]] if (t < len(bpe) and bool(ht[t])) else []
            need = 8 + 1 + len(toks)
            if s_len + need > max_seq_len and used_T > 0:
                break
            tick_toks.append(toks)
            s_len += need
            used_T += 1

        clips_meta.append((used_T, has_v, has_a, v_norm, a_norm, tick_toks, s_len))
        if s_len > max_s:
            max_s = s_len

    B = len(recs)
    S = max_s
    feat_vecs = torch.zeros(B, S, 768)
    tgt_sensory = torch.zeros(B, S, 768)
    mod_type = torch.zeros(B, S, dtype=torch.long)
    slot_ids = torch.zeros(B, S, dtype=torch.long)
    tick_ids = torch.zeros(B, S, dtype=torch.long)
    is_bot = torch.zeros(B, S, dtype=torch.bool)
    is_masked = torch.zeros(B, S, dtype=torch.bool)
    valid_tok = torch.zeros(B, S, dtype=torch.bool)

    has_tgt_v = torch.zeros(B, S, dtype=torch.bool)
    has_tgt_a = torch.zeros(B, S, dtype=torch.bool)
    in_w_ids = torch.zeros(B, S, dtype=torch.long)
    tgt_w_ids = torch.full((B, S), -100, dtype=torch.long)

    for bi, (used_T, has_v, has_a, v_norm, a_norm, tick_toks, _) in enumerate(clips_meta):
        pos = 0
        for t in range(used_T):
            # 4 Vision slots
            if has_v:
                feat_vecs[bi, pos : pos + 4] = v_norm[t]
                if t + 1 < used_T:
                    if residual_v:
                        tgt_sensory[bi, pos : pos + 4] = (v_norm[t + 1] - v_norm[t]) / residual_v_std
                    else:
                        tgt_sensory[bi, pos : pos + 4] = v_norm[t + 1]
                    has_tgt_v[bi, pos : pos + 4] = True
            else:
                is_masked[bi, pos : pos + 4] = True
            mod_type[bi, pos : pos + 4] = CH_VISION
            slot_ids[bi, pos : pos + 4] = torch.arange(4)
            tick_ids[bi, pos : pos + 4] = t
            valid_tok[bi, pos : pos + 4] = True
            pos += 4

            # 4 Audio slots
            if has_a:
                feat_vecs[bi, pos : pos + 4] = a_norm[t]
                if t + 1 < used_T:
                    tgt_sensory[bi, pos : pos + 4] = a_norm[t + 1]
                    has_tgt_a[bi, pos : pos + 4] = True
            else:
                is_masked[bi, pos : pos + 4] = True
            mod_type[bi, pos : pos + 4] = CH_AUDIO
            slot_ids[bi, pos : pos + 4] = torch.arange(4, 8)
            tick_ids[bi, pos : pos + 4] = t
            valid_tok[bi, pos : pos + 4] = True
            pos += 4

            # Overclocked Text slots: [<BOT>, w_1, ..., w_{N_t}] -> targets [w_1, ..., w_{N_t}, <EOT>]
            toks = tick_toks[t]
            n_w = len(toks)
            n_slots = 1 + n_w
            mod_type[bi, pos : pos + n_slots] = CH_TEXT
            slot_ids[bi, pos : pos + n_slots] = torch.arange(n_slots)
            tick_ids[bi, pos : pos + n_slots] = t
            valid_tok[bi, pos : pos + n_slots] = True
            is_bot[bi, pos] = True
            if n_w > 0:
                in_w_ids[bi, pos + 1 : pos + n_slots] = torch.tensor(toks, dtype=torch.long)
            tgt_list = toks + [ROBERTA_EOT_ID]
            tgt_w_ids[bi, pos : pos + n_slots] = torch.tensor(tgt_list, dtype=torch.long)
            pos += n_slots

    return {
        "feat_vecs": feat_vecs,
        "tgt_sensory": tgt_sensory,
        "mod_type": mod_type,
        "slot_ids": slot_ids,
        "tick_ids": tick_ids,
        "is_bot": is_bot,
        "is_masked": is_masked,
        "valid_tok": valid_tok,
        "has_tgt_v": has_tgt_v,
        "has_tgt_a": has_tgt_a,
        "in_w_ids": in_w_ids,
        "tgt_w_ids": tgt_w_ids,
    }


class MemmapDataset:
    """Zero-copy OS-paged memmap reader for converted Mimir shards (~0 MB heap RAM)."""

    def __init__(self, memmap_dir: Path):
        self.meta = torch.load(memmap_dir / "meta.pt", map_location="cpu", weights_only=False)
        n_v = int(self.meta["n_v_ticks"])
        n_a = int(self.meta["n_a_ticks"])
        n_t = int(self.meta["n_all_ticks"])
        n_b = int(self.meta["n_bpe_tokens"])

        self.v_mm = np.memmap(memmap_dir / "v_2x2.bin", dtype=np.float16, mode="r", shape=(n_v, 4, 768)) if n_v > 0 else None
        self.a_mm = np.memmap(memmap_dir / "a_sub4.bin", dtype=np.float16, mode="r", shape=(n_a, 4, 768)) if n_a > 0 else None
        self.ht_mm = np.memmap(memmap_dir / "has_text.bin", dtype=np.uint8, mode="r", shape=(n_t,))
        self.bpe_mm = np.memmap(memmap_dir / "bpe_ids.bin", dtype=np.int32, mode="r", shape=(n_b,)) if n_b > 0 else None
        self.boff_mm = np.memmap(memmap_dir / "bpe_off.bin", dtype=np.int64, mode="r", shape=(n_t + 1,))

        self.num_ticks = self.meta["clip_num_ticks"]
        self.v_off = self.meta["clip_v_off"]
        self.a_off = self.meta["clip_a_off"]
        self.t_off = self.meta["clip_t_off"]
        self.mod_indices = self.meta["mod_indices"]

    def get_clip(self, cid: int) -> dict:
        T = int(self.num_ticks[cid])
        vo = int(self.v_off[cid])
        ao = int(self.a_off[cid])
        to = int(self.t_off[cid])

        v_t = torch.from_numpy(np.array(self.v_mm[vo : vo + T], copy=True)) if (vo >= 0 and self.v_mm is not None) else None
        a_t = torch.from_numpy(np.array(self.a_mm[ao : ao + T], copy=True)) if (ao >= 0 and self.a_mm is not None) else None
        ht_t = torch.from_numpy(np.array(self.ht_mm[to : to + T], copy=True)).bool()
        offs = self.boff_mm[to : to + T + 1]
        bpe_ids = []
        for t in range(T):
            s, e = int(offs[t]), int(offs[t + 1])
            bpe_ids.append(self.bpe_mm[s:e].tolist() if (e > s and self.bpe_mm is not None) else [])
        return {"num_ticks": T, "v_2x2": v_t, "a_sub4": a_t, "has_text": ht_t, "bpe_ids": bpe_ids}

    def sample_batch(self, bs: int) -> List[dict]:
        sync_idx = self.mod_indices["sync"]
        aw_idx = self.mod_indices["aw"]
        w_idx = self.mod_indices["w"]
        fallback = sync_idx if len(sync_idx) > 0 else (aw_idx if len(aw_idx) > 0 else w_idx)
        out = []
        for _ in range(bs):
            u = random.random()
            if u < 0.50 and len(sync_idx) > 0:
                cid = int(sync_idx[random.randrange(len(sync_idx))])
            elif u < 0.75 and len(aw_idx) > 0:
                cid = int(aw_idx[random.randrange(len(aw_idx))])
            elif len(w_idx) > 0:
                cid = int(w_idx[random.randrange(len(w_idx))])
            else:
                cid = int(fallback[random.randrange(len(fallback))])
            out.append(self.get_clip(cid))
        return out


def compute_batch_loss(
    model,
    batch: dict,
    flow_num_samples: int,
    lm_weight: float,
    device: torch.device,
    label_smoothing: float = 0.0,
    span_blackout: bool = False,
    sync_text_drop: float = 0.0,
):
    raw_m = unwrap(model)
    feat_vecs = batch["feat_vecs"].to(device, non_blocking=True)
    tgt_sensory = batch["tgt_sensory"].to(device, non_blocking=True)
    mod_type = batch["mod_type"].to(device, non_blocking=True)
    slot_ids = batch["slot_ids"].to(device, non_blocking=True)
    tick_ids = batch["tick_ids"].to(device, non_blocking=True)
    is_bot = batch["is_bot"].to(device, non_blocking=True)
    is_masked = batch["is_masked"].to(device, non_blocking=True)
    valid_tok = batch["valid_tok"].to(device, non_blocking=True)
    has_tgt_v = batch["has_tgt_v"].to(device, non_blocking=True)
    has_tgt_a = batch["has_tgt_a"].to(device, non_blocking=True)
    in_w_ids = batch["in_w_ids"].to(device, non_blocking=True)
    tgt_w_ids = batch["tgt_w_ids"].to(device, non_blocking=True)

    # Populate normalized frozen RoBERTa word vectors on GPU for overclocked text inputs
    w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
    if w_in_mask.any():
        feat_vecs = feat_vecs.clone()
        feat_vecs[w_in_mask] = raw_m.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)

    # Diffusion-Forcing continuous noise augmentation across ALL 3 modalities (V, A, W)
    if random.random() < 0.5:
        sig = random.uniform(0.02, 0.15)
        feat_vecs = feat_vecs + torch.randn_like(feat_vecs) * sig

    # Sensory channel dropout: v10 contiguous span blackout (2-6 ticks) OR v9 i.i.d. (p=0.25)
    B, S = mod_type.shape
    max_t = int(tick_ids.max().item()) + 1
    if span_blackout:
        drop_va = torch.rand(B, max_t, 2, device=device) < 0.10
        for bi in range(B):
            for ch in range(2):
                if max_t >= 6 and random.random() < 0.50:
                    span_len = random.randint(2, min(6, max_t - 1))
                    t_start = random.randint(1, max(1, max_t - span_len))
                    drop_va[bi, t_start : t_start + span_len, ch] = True
    else:
        drop_va = torch.rand(B, max_t, 2, device=device) < 0.25
    drop_v_tok = drop_va[:, :, 0].gather(1, tick_ids) & (mod_type == CH_VISION)
    drop_a_tok = drop_va[:, :, 1].gather(1, tick_ids) & (mod_type == CH_AUDIO)
    eff_masked = is_masked | drop_v_tok | drop_a_tok

    # v10 whole-clip text dropout on sync (V+A) clips to force pure V <-> A binding
    if sync_text_drop > 0.0:
        is_sync_clip = has_tgt_v.any(dim=1) & has_tgt_a.any(dim=1)
        drop_w_clip = is_sync_clip & (torch.rand(B, device=device) < sync_text_drop)
        if drop_w_clip.any():
            eff_masked = eff_masked | (w_in_mask & drop_w_clip.unsqueeze(1))
            tgt_w_ids = tgt_w_ids.masked_fill(drop_w_clip.unsqueeze(1), -100)

    if isinstance(model, DDP):
        h = model.module.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, eff_masked, tick_ids, valid_tok)
    else:
        h = model.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, eff_masked, tick_ids, valid_tok)

    # 1. Vision & Audio Next-Vector Flow-Matching losses
    lv = flow_loss_tokens(raw_m.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], flow_num_samples)
    la = flow_loss_tokens(raw_m.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], flow_num_samples)

    # 2. Overclocked Text Next-Vector Flow-Matching + Tied RoBERTa CE on ALL text positions
    m_w = tgt_w_ids != -100
    if m_w.any():
        h_w = h[m_w]
        y_w = tgt_w_ids[m_w]
        w_tgt_vecs = raw_m.norm_tok_emb(y_w).to(h_w.dtype)
        lw = flow_loss_tokens(raw_m.next_heads[CH_TEXT], h_w, w_tgt_vecs, flow_num_samples)
        logits = raw_m.decode_lm_logits(h_w)
        lm_loss = F.cross_entropy(logits, y_w, label_smoothing=label_smoothing)
    else:
        lw = h.sum() * 0.0
        lm_loss = h.sum() * 0.0

    loss = lv + la + lw + lm_weight * lm_loss
    return loss, {
        "flow_v": float(lv.item()),
        "flow_a": float(la.item()),
        "flow_w": float(lw.item()),
        "lm": float(lm_loss.item()),
    }


@torch.no_grad()
def evaluate_val(
    model,
    val_recs: List[dict],
    stats: dict,
    device: torch.device,
    batch_size: int = 16,
    flow_num_samples: int = 2,
    max_w_per_tick: int = 12,
    residual_v: bool = False,
    residual_v_std: float = 0.40,
) -> dict:
    raw_m = unwrap(model)
    was_training = raw_m.training
    raw_m.eval()
    rng_state = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed(0)

    sum_v = sum_a = sum_w = sum_lm_content = sum_lm_all = 0.0
    n_v = n_a = n_w = n_lm_content = n_lm_all = 0

    for i in range(0, len(val_recs), batch_size):
        chunk = val_recs[i : i + batch_size]
        b = collate_overclock(chunk, stats, max_w_per_tick=max_w_per_tick, residual_v=residual_v, residual_v_std=residual_v_std)
        feat_vecs = b["feat_vecs"].to(device)
        tgt_sensory = b["tgt_sensory"].to(device)
        mod_type = b["mod_type"].to(device)
        slot_ids = b["slot_ids"].to(device)
        tick_ids = b["tick_ids"].to(device)
        is_bot = b["is_bot"].to(device)
        is_masked = b["is_masked"].to(device)
        valid_tok = b["valid_tok"].to(device)
        has_tgt_v = b["has_tgt_v"].to(device)
        has_tgt_a = b["has_tgt_a"].to(device)
        in_w_ids = b["in_w_ids"].to(device)
        tgt_w_ids = b["tgt_w_ids"].to(device)

        w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
        if w_in_mask.any():
            feat_vecs[w_in_mask] = raw_m.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = raw_m.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok)
            if has_tgt_v.any():
                lv = flow_loss_tokens(raw_m.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], flow_num_samples)
                cnt = int(has_tgt_v.sum().item())
                sum_v += float(lv.item()) * cnt
                n_v += cnt
            if has_tgt_a.any():
                la = flow_loss_tokens(raw_m.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], flow_num_samples)
                cnt = int(has_tgt_a.sum().item())
                sum_a += float(la.item()) * cnt
                n_a += cnt
            m_w = tgt_w_ids != -100
            if m_w.any():
                h_w = h[m_w]
                y_w = tgt_w_ids[m_w]
                w_tgt_vecs = raw_m.norm_tok_emb(y_w).to(h_w.dtype)
                lw = flow_loss_tokens(raw_m.next_heads[CH_TEXT], h_w, w_tgt_vecs, flow_num_samples)
                cnt_w = int(m_w.sum().item())
                sum_w += float(lw.item()) * cnt_w
                n_w += cnt_w

                logits = raw_m.decode_lm_logits(h_w)
                ce_per_tok = F.cross_entropy(logits, y_w, reduction="none")
                sum_lm_all += float(ce_per_tok.sum().item())
                n_lm_all += cnt_w

                # Fair content-only PPL (excludes <EOT> so directly comparable to v8!)
                content_mask = y_w != ROBERTA_EOT_ID
                if content_mask.any():
                    sum_lm_content += float(ce_per_tok[content_mask].sum().item())
                    n_lm_content += int(content_mask.sum().item())

    torch.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    if was_training:
        raw_m.train()

    fv = sum_v / max(1, n_v)
    fa = sum_a / max(1, n_a)
    fw = sum_w / max(1, n_w)
    lm_c = sum_lm_content / max(1, n_lm_content)
    lm_a = sum_lm_all / max(1, n_lm_all)
    return {
        "val_flow_v": round(fv, 4),
        "val_flow_a": round(fa, 4),
        "val_flow_w": round(fw, 4),
        "val_flow_mean": round((fv + fa + fw) / 3.0, 4),
        "val_lm": round(lm_c, 4),
        "val_ppl": round(math.exp(min(lm_c, 20.0)), 2),
        "val_lm_all": round(lm_a, 4),
        "val_ppl_all": round(math.exp(min(lm_a, 20.0)), 2),
    }


@torch.no_grad()
def evaluate_av_sync(
    model,
    val_recs: List[dict],
    stats: dict,
    device: torch.device,
    max_w_per_tick: int = 12,
    residual_v: bool = False,
    residual_v_std: float = 0.40,
) -> dict:
    raw_m = unwrap(model)
    was_training = raw_m.training
    raw_m.eval()
    sync_recs = [r for r in val_recs if r.get("has_v") and r.get("has_a") and r["num_ticks"] >= 12]
    res = {}
    all_ok = all_tot = 0
    torch.manual_seed(123)
    for delta in (-4, -2, 2, 4):
        ok = tot = 0
        for ci, r in enumerate(sync_recs):
            r_shift = dict(r)
            r_shift["a_sub4"] = torch.roll(r["a_sub4"], shifts=delta, dims=0)
            losses = []
            for rec in (r, r_shift):
                # Common Random Numbers (CRN): identical flow (eps, t) for real vs shifted clip
                torch.manual_seed(1000 + ci)
                if device.type == "cuda":
                    torch.cuda.manual_seed(1000 + ci)
                b = collate_overclock([rec], stats, max_w_per_tick=max_w_per_tick, residual_v=residual_v, residual_v_std=residual_v_std)
                feat_vecs = b["feat_vecs"].to(device)
                tgt_sensory = b["tgt_sensory"].to(device)
                mod_type = b["mod_type"].to(device)
                slot_ids = b["slot_ids"].to(device)
                tick_ids = b["tick_ids"].to(device)
                is_bot = b["is_bot"].to(device)
                is_masked = b["is_masked"].to(device)
                valid_tok = b["valid_tok"].to(device)
                has_tgt_v = b["has_tgt_v"].to(device)
                has_tgt_a = b["has_tgt_a"].to(device)
                in_w_ids = b["in_w_ids"].to(device)
                w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
                if w_in_mask.any():
                    feat_vecs[w_in_mask] = raw_m.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h = raw_m.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok)
                    l_va = (
                        flow_loss_tokens(raw_m.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], 4)
                        + flow_loss_tokens(raw_m.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], 4)
                    )
                losses.append(float(l_va.item()))
            if losses[0] < losses[1]:
                ok += 1
            tot += 1
        res[f"delta_{delta:+d}"] = round(ok / max(1, tot), 4)
        all_ok += ok
        all_tot += tot
    res["overall"] = round(all_ok / max(1, all_tot), 4)
    res["n_clips"] = len(sync_recs)
    if was_training:
        raw_m.train()
    return res


def push_to_hf(ckpt_path: Path, hf_repo: str, step: int):
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(hf_repo, exist_ok=True, private=True)
        api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo=f"v9_step_{step:06d}.pt", repo_id=hf_repo)
        print(f"  [HF] Pushed {ckpt_path} -> {hf_repo}/v9_step_{step:06d}.pt", flush=True)
    except Exception as e:
        print(f"  [HF WARN] Push failed: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="60m")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional checkpoint path to initialize model weights from (continued pretraining)")
    ap.add_argument("--data-dir", type=str, default="data/features_a100_mt")
    ap.add_argument("--out-dir", type=str, default="checkpoints/v9_overclock_60m")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lm-weight", type=float, default=0.5)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--residual-v", action="store_true", help="v10: predict normalized residual dV=(V_{t+1}-V_t)/sigma_dv")
    ap.add_argument("--residual-v-std", type=float, default=0.0, help="Empirical std of (V_{t+1}-V_t); <=0 auto-estimates from val_mt.pt")
    ap.add_argument("--span-blackout", action="store_true", help="v10: contiguous 2-6 tick sensory blackout spans during training")
    ap.add_argument("--sync-text-drop", type=float, default=0.0, help="v10: probability of dropping all text on sync (V+A) clips (e.g. 0.30)")
    ap.add_argument("--memmap-dir", type=str, default="", help="Optional explicit memmap dir (auto-detects <data-dir>/memmap)")
    ap.add_argument("--rotate-every", type=int, default=200, help="Shard pool rotation interval when using .pt rotating pool")
    ap.add_argument("--flow-num-samples", type=int, default=4)
    ap.add_argument("--max-ram-gb", type=float, default=2.0)
    ap.add_argument("--max-wall-minutes", type=float, default=0.0)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--push-every", type=int, default=10000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--wandb-project", type=str, default="")
    ap.add_argument("--wandb-name", type=str, default="")
    ap.add_argument("--wandb-entity", type=str, default="")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(42 + rank * 100003)
    torch.manual_seed(42 + rank * 100003)

    cfg = OverclockConfig(**PRESETS[args.preset], grad_checkpoint=args.grad_checkpoint)
    model = MimirV9Overclock(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if rank == 0:
        print(
            f"Mimir v9 Overclock [{args.preset}]: {n_params/1e6:.2f}M trainable params | world_size={world_size} | device={device}",
            flush=True,
        )

    # Load frozen RoBERTa-base word embeddings on ALL ranks BEFORE DDP wrap
    from transformers import AutoModel
    _rob = AutoModel.from_pretrained("roberta-base")
    model.load_roberta_embeddings(_rob.embeddings.word_embeddings.weight.to(device))
    del _rob
    tok_norm = float(model.tok_emb.abs().sum().item())
    assert tok_norm > 0.0, "tok_emb is all zeros!"
    if rank == 0:
        print(f"Loaded roberta-base word embeddings (L1 sum={tok_norm:.1f})", flush=True)

    if args.init_ckpt:
        ckpt_obj = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd = ckpt_obj["model"] if isinstance(ckpt_obj, dict) and "model" in ckpt_obj else ckpt_obj
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if rank == 0:
            print(
                f"[INIT CKPT] Loaded {args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})",
                flush=True,
            )

    if args.smoke_test:
        dummy_stats = {
            "v_mean": torch.zeros(768), "v_std": torch.ones(768),
            "a_mean": torch.zeros(768), "a_std": torch.ones(768),
        }
        dummy_recs = [
            {
                "num_ticks": 8,
                "has_v": True, "has_a": True,
                "v_2x2": torch.randn(8, 4, 768),
                "a_sub4": torch.randn(8, 4, 768),
                "has_text": torch.tensor([True, False, True, True, False, True, True, True]),
                "bpe_ids": [[133, 4758, 4005], [], [20, 99], [10, 20, 30, 40, 50], [], [7], [8, 9], [11]],
            },
            {
                "num_ticks": 6,
                "has_v": False, "has_a": False,
                "v_2x2": None, "a_sub4": None,
                "has_text": torch.ones(6, dtype=torch.bool),
                "bpe_ids": [[100, 200, 300, 400], [500, 600], [700], [800, 900, 1000], [1100], [1200, 1300]],
            },
        ]
        batch = collate_overclock(dummy_recs, dummy_stats)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for s in range(2):
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, info = compute_batch_loss(model, batch, 2, args.lm_weight, device)
            loss.backward()
            opt.step()
            print(f"  [smoke step {s+1}] S={batch['feat_vecs'].shape[1]} loss={loss.item():.4f} {info}", flush=True)

        # Verify overclocked inference loop in BOTH modes ("flow" and "lm")
        model.eval()
        b1 = collate_overclock([dummy_recs[0]], dummy_stats)
        # Take first 9 tokens of tick 0: [4V, 4A, <BOT>]
        sl = slice(0, 9)
        for mode in ("flow", "lm"):
            gen = model.generate_tick_text(
                b1["feat_vecs"][:, sl].to(device),
                b1["mod_type"][:, sl].to(device),
                b1["slot_ids"][:, sl].to(device),
                b1["is_bot"][:, sl].to(device),
                b1["is_masked"][:, sl].to(device),
                b1["tick_ids"][:, sl].to(device),
                current_tick=0,
                mode=mode,
                max_tokens=4,
                flow_steps=4,
            )
            print(f"  [smoke generate mode={mode}] generated_ids={gen}", flush=True)
        print("Mimir v9 smoke test PASSED!", flush=True)
        if is_ddp:
            dist.destroy_process_group()
        return

    out_dir = Path(args.out_dir)
    data_dir = Path(args.data_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    val_p = data_dir / "val_mt.pt"
    val_recs = torch.load(val_p, map_location="cpu", weights_only=False) if val_p.exists() else []
    stats = torch.load(data_dir / "stats_mt.pt", map_location="cpu", weights_only=False)

    residual_v_std = args.residual_v_std
    if args.residual_v and residual_v_std <= 0.0:
        residual_v_std = estimate_residual_v_std(val_recs, stats)
    if rank == 0 and args.residual_v:
        print(f"[v10 RESIDUAL-V] Enabled: target=(V_{{t+1}} - V_t) / {residual_v_std:.4f} | span_blackout={args.span_blackout} | sync_text_drop={args.sync_text_drop}", flush=True)

    mmap_dir = Path(args.memmap_dir) if args.memmap_dir else (data_dir / "memmap")
    mmap_ds: Optional[MemmapDataset] = None
    by_mod = None
    preload_all = True
    if (mmap_dir / "meta.pt").exists():
        mmap_ds = MemmapDataset(mmap_dir)
        if rank == 0:
            mi = mmap_ds.mod_indices
            print(
                f"[MEMMAP] Zero-copy global access from {mmap_dir}: "
                f"n_clips={mmap_ds.meta['n_clips']} (sync={len(mi['sync'])}, aw={len(mi['aw'])}, w={len(mi['w'])}) | val={len(val_recs)}",
                flush=True,
            )
    else:
        all_paths, my_paths, val_recs = discover_shards(data_dir, rank, world_size)
        by_mod, preload_all = load_ram_pool(my_paths, args.max_ram_gb, rank)

    if args.compile and device.type == "cuda":
        model = torch.compile(model)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    start_step = 0
    latest_p = out_dir / "latest.pt"
    if latest_p.exists():
        ck = torch.load(latest_p, map_location=device, weights_only=False)
        unwrap(model).load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        if rank == 0:
            print(f"Resumed from {latest_p} at step {start_step}", flush=True)

    def _lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def _sample_batch(bs: int):
        if mmap_ds is not None:
            return collate_overclock(
                mmap_ds.sample_batch(bs),
                stats,
                max_w_per_tick=cfg.max_w_per_tick,
                residual_v=args.residual_v,
                residual_v_std=residual_v_std,
            )
        out = []
        for _ in range(bs):
            u = random.random()
            if u < 0.50 and by_mod["sync"]:
                out.append(random.choice(by_mod["sync"]))
            elif u < 0.75 and by_mod["aw"]:
                out.append(random.choice(by_mod["aw"]))
            elif by_mod["w"]:
                out.append(random.choice(by_mod["w"]))
            else:
                out.append(random.choice(by_mod["sync"] or by_mod["aw"] or by_mod["w"]))
        return collate_overclock(
            out,
            stats,
            max_w_per_tick=cfg.max_w_per_tick,
            residual_v=args.residual_v,
            residual_v_std=residual_v_std,
        )

    log_path = out_dir / "train_log.jsonl"
    best_val = float("inf")
    if rank == 0 and (out_dir / "best.pt").exists():
        bck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
        best_val = float(bck.get("val", {}).get("val_flow_mean", float("inf")))
        del bck

    wandb_run = None
    if rank == 0 and args.wandb_project:
        try:
            import wandb
            wb_cfg = {**vars(args), "arch": "v9_overclock", "n_params": n_params, "world_size": world_size, "global_bs": args.micro_bs * args.grad_accum * world_size}
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name or Path(args.out_dir).name,
                entity=args.wandb_entity or None,
                config=wb_cfg,
                resume="allow",
            )
            print(f"[WANDB] Logging enabled -> project={args.wandb_project}, run={wandb_run.name}", flush=True)
        except Exception as e:
            print(f"[WANDB WARN] wandb.init failed ({e}); continuing without W&B.", flush=True)

    t0 = time.time()
    last_step = start_step
    last_log_t = t0
    last_log_step = start_step
    global_bs = args.micro_bs * args.grad_accum * world_size

    # 50-step running accumulators for smooth W&B logging
    win_n = 0
    win_sum = {"loss": 0.0, "flow_v": 0.0, "flow_a": 0.0, "flow_w": 0.0, "lm": 0.0}

    for step in range(start_step, args.steps):
        lr = _lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)

        step_loss = step_v = step_a = step_w = step_lm = 0.0
        for _ in range(args.grad_accum):
            batch = _sample_batch(args.micro_bs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, info = compute_batch_loss(
                    model,
                    batch,
                    args.flow_num_samples,
                    args.lm_weight,
                    device,
                    label_smoothing=args.label_smoothing,
                    span_blackout=args.span_blackout,
                    sync_text_drop=args.sync_text_drop,
                )
                (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
            step_v += info["flow_v"] / args.grad_accum
            step_a += info["flow_a"] / args.grad_accum
            step_w += info["flow_w"] / args.grad_accum
            step_lm += info["lm"] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_step = step + 1

        win_n += 1
        win_sum["loss"] += step_loss
        win_sum["flow_v"] += step_v
        win_sum["flow_a"] += step_a
        win_sum["flow_w"] += step_w
        win_sum["lm"] += step_lm

        if rank == 0 and ((step + 1) % 50 == 0 or step == start_step):
            now = time.time()
            elapsed = now - t0
            step_time_s = (now - last_log_t) / max(1, (step + 1) - last_log_step)
            last_log_t = now
            last_log_step = step + 1
            avg = {k: v / max(1, win_n) for k, v in win_sum.items()}
            win_n = 0
            for k in win_sum:
                win_sum[k] = 0.0
            print(
                f"step {step+1:5d}/{args.steps} | lr={lr:.2e} | loss={avg['loss']:.4f} | "
                f"v={avg['flow_v']:.3f} a={avg['flow_a']:.3f} w={avg['flow_w']:.3f} lm={avg['lm']:.3f} | "
                f"global_bs={global_bs} | {elapsed:.0f}s",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": avg["loss"],
                        "train/flow_v": avg["flow_v"],
                        "train/flow_a": avg["flow_a"],
                        "train/flow_w": avg["flow_w"],
                        "train/lm": avg["lm"],
                        "train/lr": lr,
                        "train/step_time_s": step_time_s,
                        "train/clips_seen": (step + 1) * global_bs,
                    },
                    step=step + 1,
                )

        if (mmap_ds is None) and (not preload_all) and (step + 1) % args.rotate_every == 0 and (step + 1) < args.steps:
            del by_mod
            by_mod, _ = load_ram_pool(my_paths, args.max_ram_gb, rank)

        if rank == 0 and ((step + 1) % args.eval_every == 0 or (step + 1) == args.steps) and val_recs:
            gc.collect()
            ev = evaluate_val(
                model,
                val_recs,
                stats,
                device,
                batch_size=16,
                max_w_per_tick=cfg.max_w_per_tick,
                residual_v=args.residual_v,
                residual_v_std=residual_v_std,
            )
            rec = {"step": step + 1, "lr": round(lr, 8), "elapsed_s": round(time.time() - t0, 1), **ev}
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(
                f"  [EVAL step {step+1:5d}] flow_mean={ev['val_flow_mean']:.4f} "
                f"(v={ev['val_flow_v']:.4f} a={ev['val_flow_a']:.4f} w={ev['val_flow_w']:.4f}) "
                f"| lm={ev['val_lm']:.4f} | ppl={ev['val_ppl']:.2f} (all={ev['val_ppl_all']:.2f})",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "val/flow_v": ev["val_flow_v"],
                        "val/flow_a": ev["val_flow_a"],
                        "val/flow_w": ev["val_flow_w"],
                        "val/flow_mean": ev["val_flow_mean"],
                        "val/lm": ev["val_lm"],
                        "val/ppl": ev["val_ppl"],
                        "val/ppl_all": ev["val_ppl_all"],
                    },
                    step=step + 1,
                )
            if ev["val_flow_mean"] < best_val:
                best_val = ev["val_flow_mean"]
                best_p = out_dir / "best.pt"
                torch.save({"step": step + 1, "arch": "v10_overclock" if args.residual_v else "v9_overclock", "cfg": PRESETS[args.preset], "residual_v": args.residual_v, "residual_v_std": residual_v_std, "val": ev, "model": unwrap(model).state_dict()}, best_p)
                print(f"  [BEST] Saved {best_p} @ step {step+1} (val_flow_mean={best_val:.4f})", flush=True)

        if rank == 0 and ((step + 1) % args.save_every == 0 or (step + 1) == args.steps):
            gc.collect()
            torch.save({"step": step + 1, "arch": "v10_overclock" if args.residual_v else "v9_overclock", "cfg": PRESETS[args.preset], "residual_v": args.residual_v, "residual_v_std": residual_v_std, "model": unwrap(model).state_dict(), "opt": opt.state_dict()}, latest_p)
            print(f"  Saved {latest_p} @ step {step+1}", flush=True)

        if rank == 0 and args.hf_repo and (step + 1) % args.push_every == 0:
            push_to_hf(latest_p, args.hf_repo, step + 1)

        if args.max_wall_minutes > 0:
            stop_flag = torch.tensor([1 if (time.time() - t0) >= args.max_wall_minutes * 60.0 else 0], dtype=torch.int32, device=device)
            if is_ddp:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                break

    if rank == 0:
        final_ev = evaluate_val(model, val_recs, stats, device, batch_size=16, max_w_per_tick=cfg.max_w_per_tick, residual_v=args.residual_v, residual_v_std=residual_v_std) if val_recs else {}
        av_sync = evaluate_av_sync(model, val_recs, stats, device, max_w_per_tick=cfg.max_w_per_tick, residual_v=args.residual_v, residual_v_std=residual_v_std) if val_recs else {}
        final_p = out_dir / "final_ckpt.pt"
        torch.save({"step": last_step, "arch": "v10_overclock" if args.residual_v else "v9_overclock", "cfg": PRESETS[args.preset], "residual_v": args.residual_v, "residual_v_std": residual_v_std, "val": final_ev, "av_sync": av_sync, "model": unwrap(model).state_dict()}, final_p)
        summary = {
            "arch": "v10_overclock" if args.residual_v else "v9_overclock",
            "preset": args.preset,
            "residual_v": args.residual_v,
            "residual_v_std": round(residual_v_std, 5) if args.residual_v else None,
            "span_blackout": args.span_blackout,
            "sync_text_drop": args.sync_text_drop,
            "n_params": n_params,
            "world_size": world_size,
            "global_bs": global_bs,
            "final_step": last_step,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "val_metrics": final_ev,
            "av_sync": av_sync,
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[FINAL] Saved {final_p} & train_summary.json:\n{json.dumps(summary, indent=2)}", flush=True)
        if wandb_run is not None:
            wb_final = {f"val/{k.replace('val_', '')}": v for k, v in final_ev.items()}
            if av_sync:
                wb_final["val/av_sync_overall"] = av_sync["overall"]
            wandb_run.log(wb_final, step=last_step)
            wandb_run.finish()

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
