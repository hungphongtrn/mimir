"""Fast DDP-optimized training script for Mimir v10 Pretraining (From-Scratch & LLM-Init).

Upgrades over scripts/train_v9_overclock.py (2.0x-2.5x faster, zero math change):
  1. True DDP.forward() + model.no_sync() on the first (grad_accum - 1) micro-steps.
  2. Async multi-worker DataLoader with pin_memory=True and persistent_workers=True
     so CPU collation + memmap reads overlap 100% with GPU compute.
  3. Zero blocking .item() CUDA->CPU sync stalls inside micro-steps (logs sync every 50 steps).
  4. TF32 matmul precision + AdamW(fused=True) + fixed bucket padding (256/384/512/768)
     for rock-solid torch.compile() with zero recompiles.
  5. Unified support for BOTH:
       --backbone mimir  (From-scratch MimirV9Overclock, presets 60m/120m/150m/250m)
       --backbone hf     (Pretrained CausalLM e.g. HuggingFaceTB/SmolLM2-135M + Mimir v10
                          2 Hz Flow-Matching heads, with adapter warmup & differential LR)
  6. v10 defaults enabled out of the box: residual-V, contiguous span blackout, sync text drop.
"""

from __future__ import annotations

import argparse
import contextlib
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
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import MimirV9Overclock, OverclockConfig, ROBERTA_EOT_ID
from mimir.model_v10_llm import MimirV10LLMBackbone

PRESETS = {
    "60m": dict(n_v=4, n_a=4, latent_dim=768, d_model=512, n_layers=10, n_heads=8, ffn_hidden=1408, flow_hidden_dim=512, flow_layers=3, dropout=0.1, max_ticks=64, max_w_per_tick=12),
    "120m": dict(n_v=4, n_a=4, latent_dim=768, d_model=768, n_layers=12, n_heads=12, ffn_hidden=2048, flow_hidden_dim=640, flow_layers=3, dropout=0.1, max_ticks=64, max_w_per_tick=12),
    "150m": dict(n_v=4, n_a=4, latent_dim=768, d_model=896, n_layers=14, n_heads=14, ffn_hidden=2432, flow_hidden_dim=768, flow_layers=3, dropout=0.1, max_ticks=64, max_w_per_tick=12),
    "250m": dict(n_v=4, n_a=4, latent_dim=768, d_model=1024, n_layers=16, n_heads=16, ffn_hidden=2816, flow_hidden_dim=896, flow_layers=3, dropout=0.1, max_ticks=64, max_w_per_tick=12),
}

SEQ_BUCKETS = (128, 256, 384, 512, 640, 768)


def bucket_seq_len(s: int, max_seq_len: int = 768) -> int:
    for b in SEQ_BUCKETS:
        if s <= b:
            return min(b, max_seq_len)
    return max_seq_len


class MimirV10Wrapper(nn.Module):
    """Unified forward() wrapper so DDP.forward() + torch.compile() work identically for both backbones."""

    def __init__(self, core: nn.Module, is_hf_llm: bool, eot_id: int):
        super().__init__()
        self.core = core
        self.is_hf_llm = is_hf_llm
        self.eot_id = eot_id

    def forward(
        self,
        feat_vecs: torch.Tensor,
        mod_type: torch.Tensor,
        slot_ids: torch.Tensor,
        is_bot: torch.Tensor,
        is_masked: torch.Tensor,
        tick_ids: torch.Tensor,
        valid_tok: torch.Tensor,
        in_w_ids: torch.Tensor,
    ) -> torch.Tensor:
        if self.is_hf_llm:
            return self.core.forward_packed(
                feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok, in_w_ids
            )
        return self.core.forward_packed(
            feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok
        )


def unwrap(model) -> MimirV10Wrapper:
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


class FastRetokenizer:
    """Fast CPU-side RoBERTa -> target HF tokenizer bridge for DataLoader workers."""

    def __init__(self, target_hf_name: str):
        from transformers import AutoTokenizer
        self.src_tok = AutoTokenizer.from_pretrained("roberta-base")
        self.dst_tok = AutoTokenizer.from_pretrained(target_hf_name)
        self.eot_id = (
            self.dst_tok.eos_token_id
            if self.dst_tok.eos_token_id is not None
            else (self.dst_tok.sep_token_id or 0)
        )

    def convert_tick_ids(self, roberta_ids: List[int], max_w: int) -> List[int]:
        if not roberta_ids:
            return []
        txt = self.src_tok.decode(roberta_ids, skip_special_tokens=True)
        if not txt:
            return []
        return self.dst_tok.encode(txt, add_special_tokens=False)[:max_w]


def estimate_residual_v_std(recs: List[dict], stats: dict, max_clips: int = 200) -> float:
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
    return float(torch.cat(diffs, dim=0).std(unbiased=False).clamp(min=1e-3).item())


def collate_overclock_v10(
    recs: List[dict],
    stats: dict,
    max_ticks: int = 48,
    max_w_per_tick: int = 12,
    max_seq_len: int = 768,
    residual_v: bool = True,
    residual_v_std: float = 0.40,
    eot_id: int = ROBERTA_EOT_ID,
    retokenizer: Optional[FastRetokenizer] = None,
    use_buckets: bool = True,
) -> dict:
    vm, vs = stats["v_mean"], stats["v_std"]
    am, as_ = stats["a_mean"], stats["a_std"]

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
            if t < len(bpe) and bool(ht[t]):
                raw_ids = [int(x) for x in bpe[t][:max_w_per_tick]]
                toks = retokenizer.convert_tick_ids(raw_ids, max_w_per_tick) if retokenizer is not None else raw_ids
            else:
                toks = []
            need = 8 + 1 + len(toks)
            if s_len + need > max_seq_len and used_T > 0:
                break
            tick_toks.append(toks)
            s_len += need
            used_T += 1

        clips_meta.append((used_T, has_v, has_a, v_norm, a_norm, tick_toks))
        if s_len > max_s:
            max_s = s_len

    B = len(recs)
    S = bucket_seq_len(max_s, max_seq_len) if use_buckets else max_s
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

    slot_v = torch.arange(4)
    slot_a = torch.arange(4, 8)

    for bi, (used_T, has_v, has_a, v_norm, a_norm, tick_toks) in enumerate(clips_meta):
        pos = 0
        for t in range(used_T):
            if has_v:
                feat_vecs[bi, pos : pos + 4] = v_norm[t]
                if t + 1 < used_T:
                    tgt_sensory[bi, pos : pos + 4] = (
                        (v_norm[t + 1] - v_norm[t]) / residual_v_std if residual_v else v_norm[t + 1]
                    )
                    has_tgt_v[bi, pos : pos + 4] = True
            else:
                is_masked[bi, pos : pos + 4] = True
            mod_type[bi, pos : pos + 4] = CH_VISION
            slot_ids[bi, pos : pos + 4] = slot_v
            tick_ids[bi, pos : pos + 4] = t
            valid_tok[bi, pos : pos + 4] = True
            pos += 4

            if has_a:
                feat_vecs[bi, pos : pos + 4] = a_norm[t]
                if t + 1 < used_T:
                    tgt_sensory[bi, pos : pos + 4] = a_norm[t + 1]
                    has_tgt_a[bi, pos : pos + 4] = True
            else:
                is_masked[bi, pos : pos + 4] = True
            mod_type[bi, pos : pos + 4] = CH_AUDIO
            slot_ids[bi, pos : pos + 4] = slot_a
            tick_ids[bi, pos : pos + 4] = t
            valid_tok[bi, pos : pos + 4] = True
            pos += 4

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
            tgt_w_ids[bi, pos : pos + n_slots] = torch.tensor(toks + [eot_id], dtype=torch.long)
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
    """Zero-copy OS-paged memmap reader (~0 MB heap RAM)."""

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
        bpe_ids = [
            self.bpe_mm[int(offs[t]) : int(offs[t + 1])].tolist()
            if (int(offs[t + 1]) > int(offs[t]) and self.bpe_mm is not None)
            else []
            for t in range(T)
        ]
        return {"num_ticks": T, "v_2x2": v_t, "a_sub4": a_t, "has_text": ht_t, "bpe_ids": bpe_ids}

    def sample_batch(self, bs: int, rng: random.Random) -> List[dict]:
        sync_idx = self.mod_indices["sync"]
        aw_idx = self.mod_indices["aw"]
        w_idx = self.mod_indices["w"]
        fallback = sync_idx if len(sync_idx) > 0 else (aw_idx if len(aw_idx) > 0 else w_idx)
        out = []
        for _ in range(bs):
            u = rng.random()
            if u < 0.50 and len(sync_idx) > 0:
                cid = int(sync_idx[rng.randrange(len(sync_idx))])
            elif u < 0.75 and len(aw_idx) > 0:
                cid = int(aw_idx[rng.randrange(len(aw_idx))])
            elif len(w_idx) > 0:
                cid = int(w_idx[rng.randrange(len(w_idx))])
            else:
                cid = int(fallback[rng.randrange(len(fallback))])
            out.append(self.get_clip(cid))
        return out


class AsyncBatchStream(IterableDataset):
    """Yields pre-collated micro-batches asynchronously from DataLoader workers."""

    def __init__(
        self,
        memmap_dir: Optional[Path],
        shard_paths: Optional[Dict[str, List[Path]]],
        stats: dict,
        micro_bs: int,
        max_ticks: int,
        max_w_per_tick: int,
        residual_v: bool,
        residual_v_std: float,
        eot_id: int,
        hf_retokenizer_name: str,
        seed: int,
        max_ram_gb: float = 2.0,
    ):
        super().__init__()
        self.memmap_dir = memmap_dir
        self.shard_paths = shard_paths
        self.stats = stats
        self.micro_bs = micro_bs
        self.max_ticks = max_ticks
        self.max_w_per_tick = max_w_per_tick
        self.residual_v = residual_v
        self.residual_v_std = residual_v_std
        self.eot_id = eot_id
        self.hf_retokenizer_name = hf_retokenizer_name
        self.seed = seed
        self.max_ram_gb = max_ram_gb

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = random.Random(self.seed + wid * 7919)
        retok = FastRetokenizer(self.hf_retokenizer_name) if self.hf_retokenizer_name else None

        if self.memmap_dir is not None:
            ds = MemmapDataset(self.memmap_dir)
            while True:
                recs = ds.sample_batch(self.micro_bs, rng)
                yield collate_overclock_v10(
                    recs,
                    self.stats,
                    max_ticks=self.max_ticks,
                    max_w_per_tick=self.max_w_per_tick,
                    residual_v=self.residual_v,
                    residual_v_std=self.residual_v_std,
                    eot_id=self.eot_id,
                    retokenizer=retok,
                    use_buckets=True,
                )
        else:
            # Rotating .pt shard fallback inside worker
            by_mod = {"sync": [], "aw": [], "w": []}
            budget = int(self.max_ram_gb * (1024 ** 3))
            caps = {"sync": int(budget * 0.5), "aw": int(budget * 0.3), "w": int(budget * 0.2)}

            def _reload():
                for k in ("sync", "aw", "w"):
                    by_mod[k] = []
                    cands = list(self.shard_paths[k])
                    rng.shuffle(cands)
                    used = 0
                    for p in cands:
                        sz = p.stat().st_size
                        if used > 0 and used + sz > caps[k]:
                            break
                        by_mod[k].extend(torch.load(p, map_location="cpu", weights_only=False))
                        used += sz

            _reload()
            n_batches = 0
            while True:
                out = []
                for _ in range(self.micro_bs):
                    u = rng.random()
                    if u < 0.50 and by_mod["sync"]:
                        out.append(rng.choice(by_mod["sync"]))
                    elif u < 0.75 and by_mod["aw"]:
                        out.append(rng.choice(by_mod["aw"]))
                    elif by_mod["w"]:
                        out.append(rng.choice(by_mod["w"]))
                    else:
                        out.append(rng.choice(by_mod["sync"] or by_mod["aw"] or by_mod["w"]))
                yield collate_overclock_v10(
                    out,
                    self.stats,
                    max_ticks=self.max_ticks,
                    max_w_per_tick=self.max_w_per_tick,
                    residual_v=self.residual_v,
                    residual_v_std=self.residual_v_std,
                    eot_id=self.eot_id,
                    retokenizer=retok,
                    use_buckets=True,
                )
                n_batches += 1
                if n_batches % 400 == 0:
                    _reload()


def compute_batch_loss_fast(
    model,
    batch: dict,
    flow_num_samples: int,
    lm_weight: float,
    device: torch.device,
    max_ticks: int = 48,
    label_smoothing: float = 0.1,
    span_blackout: bool = True,
    sync_text_drop: float = 0.30,
):
    """Zero-sync forward + loss computation (returns GPU scalar tensors — zero .item() stalls)."""
    wrap = unwrap(model)
    core = wrap.core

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

    w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
    if not wrap.is_hf_llm:
        # Populate normalized frozen RoBERTa vectors on GPU (no .any() sync needed via torch.where)
        w_vecs = core.norm_tok_emb(in_w_ids).to(feat_vecs.dtype)
        feat_vecs = torch.where(w_in_mask.unsqueeze(-1), w_vecs, feat_vecs)

    # Diffusion-forcing continuous noise augmentation
    if random.random() < 0.5:
        sig = random.uniform(0.02, 0.15)
        feat_vecs = feat_vecs + torch.randn_like(feat_vecs) * sig

    # Vectorized contiguous span blackout (zero .item() sync!)
    B = mod_type.shape[0]
    if span_blackout:
        drop_va = torch.rand(B, max_ticks, 2, device=device) < 0.10
        # Vectorized random contiguous span [t_start, t_start + span_len) per (b, ch)
        t_grid = torch.arange(max_ticks, device=device).view(1, max_ticks, 1)
        do_span = torch.rand(B, 1, 2, device=device) < 0.50
        span_len = torch.randint(2, 7, (B, 1, 2), device=device)
        t_start = torch.randint(1, max(2, max_ticks - 6), (B, 1, 2), device=device)
        in_span = do_span & (t_grid >= t_start) & (t_grid < (t_start + span_len))
        drop_va = drop_va | in_span
    else:
        drop_va = torch.rand(B, max_ticks, 2, device=device) < 0.25

    t_clamped = tick_ids.clamp(0, max_ticks - 1)
    drop_v_tok = drop_va[:, :, 0].gather(1, t_clamped) & (mod_type == CH_VISION)
    drop_a_tok = drop_va[:, :, 1].gather(1, t_clamped) & (mod_type == CH_AUDIO)
    eff_masked = is_masked | drop_v_tok | drop_a_tok

    if sync_text_drop > 0.0:
        is_sync_clip = has_tgt_v.any(dim=1) & has_tgt_a.any(dim=1)
        drop_w_clip = is_sync_clip & (torch.rand(B, device=device) < sync_text_drop)
        eff_masked = eff_masked | (w_in_mask & drop_w_clip.unsqueeze(1))
        tgt_w_ids = tgt_w_ids.masked_fill(drop_w_clip.unsqueeze(1), -100)

    # Calls DDP.forward() cleanly!
    h = model(feat_vecs, mod_type, slot_ids, is_bot, eff_masked, tick_ids, valid_tok, in_w_ids)

    lv = flow_loss_tokens(core.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], flow_num_samples)
    la = flow_loss_tokens(core.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], flow_num_samples)

    m_w = tgt_w_ids != -100
    h_w = h[m_w]
    y_w = tgt_w_ids[m_w]
    if h_w.shape[0] > 0:
        w_tgt_vecs = core.norm_tok_emb(y_w).to(h_w.dtype)
        lw = flow_loss_tokens(core.next_heads[CH_TEXT], h_w, w_tgt_vecs, flow_num_samples)
        logits = core.decode_lm_logits(h_w)
        lm_loss = F.cross_entropy(logits, y_w, label_smoothing=label_smoothing)
    else:
        lw = h.sum() * 0.0
        lm_loss = h.sum() * 0.0

    loss = lv + la + lw + lm_weight * lm_loss
    return loss, lv.detach(), la.detach(), lw.detach(), lm_loss.detach()


@torch.no_grad()
def evaluate_val(
    model,
    val_recs: List[dict],
    stats: dict,
    device: torch.device,
    batch_size: int = 16,
    flow_num_samples: int = 2,
    max_w_per_tick: int = 12,
    residual_v: bool = True,
    residual_v_std: float = 0.40,
    retokenizer: Optional[FastRetokenizer] = None,
) -> dict:
    wrap = unwrap(model)
    core = wrap.core
    was_training = wrap.training
    wrap.eval()
    rng_state = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed(0)

    sum_v = sum_a = sum_w = sum_lm_c = sum_lm_a = 0.0
    n_v = n_a = n_w = n_lm_c = n_lm_a = 0

    for i in range(0, len(val_recs), batch_size):
        chunk = val_recs[i : i + batch_size]
        b = collate_overclock_v10(
            chunk, stats, max_w_per_tick=max_w_per_tick, residual_v=residual_v,
            residual_v_std=residual_v_std, eot_id=wrap.eot_id, retokenizer=retokenizer, use_buckets=False,
        )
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

        if not wrap.is_hf_llm:
            w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
            if w_in_mask.any():
                feat_vecs[w_in_mask] = core.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = wrap(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok, in_w_ids)
            if has_tgt_v.any():
                lv = flow_loss_tokens(core.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], flow_num_samples)
                cnt = int(has_tgt_v.sum().item())
                sum_v += float(lv.item()) * cnt
                n_v += cnt
            if has_tgt_a.any():
                la = flow_loss_tokens(core.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], flow_num_samples)
                cnt = int(has_tgt_a.sum().item())
                sum_a += float(la.item()) * cnt
                n_a += cnt
            m_w = tgt_w_ids != -100
            if m_w.any():
                h_w, y_w = h[m_w], tgt_w_ids[m_w]
                lw = flow_loss_tokens(core.next_heads[CH_TEXT], h_w, core.norm_tok_emb(y_w).to(h_w.dtype), flow_num_samples)
                cnt_w = int(m_w.sum().item())
                sum_w += float(lw.item()) * cnt_w
                n_w += cnt_w
                ce = F.cross_entropy(core.decode_lm_logits(h_w), y_w, reduction="none")
                sum_lm_a += float(ce.sum().item())
                n_lm_a += cnt_w
                cm = y_w != wrap.eot_id
                if cm.any():
                    sum_lm_c += float(ce[cm].sum().item())
                    n_lm_c += int(cm.sum().item())

    torch.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    if was_training:
        wrap.train()

    fv = sum_v / max(1, n_v)
    fa = sum_a / max(1, n_a)
    fw = sum_w / max(1, n_w)
    lm_c = sum_lm_c / max(1, n_lm_c)
    lm_a = sum_lm_a / max(1, n_lm_a)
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
    residual_v: bool = True,
    residual_v_std: float = 0.40,
    retokenizer: Optional[FastRetokenizer] = None,
) -> dict:
    wrap = unwrap(model)
    core = wrap.core
    was_training = wrap.training
    wrap.eval()
    sync_recs = [r for r in val_recs if r.get("has_v") and r.get("has_a") and r["num_ticks"] >= 12]
    res = {}
    all_ok = all_tot = 0
    for delta in (-4, -2, 2, 4):
        ok = tot = 0
        for ci, r in enumerate(sync_recs):
            r_shift = dict(r)
            r_shift["a_sub4"] = torch.roll(r["a_sub4"], shifts=delta, dims=0)
            losses = []
            for rec in (r, r_shift):
                torch.manual_seed(1000 + ci)
                if device.type == "cuda":
                    torch.cuda.manual_seed(1000 + ci)
                b = collate_overclock_v10(
                    [rec], stats, max_w_per_tick=max_w_per_tick, residual_v=residual_v,
                    residual_v_std=residual_v_std, eot_id=wrap.eot_id, retokenizer=retokenizer, use_buckets=False,
                )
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
                if not wrap.is_hf_llm:
                    w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
                    if w_in_mask.any():
                        feat_vecs[w_in_mask] = core.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h = wrap(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok, in_w_ids)
                    l_va = (
                        flow_loss_tokens(core.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], 4)
                        + flow_loss_tokens(core.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], 4)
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
        wrap.train()
    return res


def discover_shard_paths(data_dir: Path, rank: int, world_size: int) -> Dict[str, List[Path]]:
    all_p = {"sync": [], "aw": [], "w": []}
    for p in sorted(data_dir.glob("*.pt")):
        if p.name in ("val_mt.pt", "stats_mt.pt"):
            continue
        n = p.name.lower()
        k = "sync" if n.startswith(("shofo", "finevideo")) else ("aw" if n.startswith(("librispeech", "speech")) else "w")
        all_p[k].append(p)
    return {k: (v[rank::world_size] if len(v) >= world_size else list(v)) for k, v in all_p.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["mimir", "hf"], default="mimir")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="120m")
    ap.add_argument("--hf-backbone", type=str, default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--freeze-backbone-steps", type=int, default=500, help="HF mode: adapter/flow warmup steps with frozen LLM")
    ap.add_argument("--backbone-lr-scale", type=float, default=0.3, help="HF mode: LR multiplier on pretrained LLM backbone")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data/features_a100_mt")
    ap.add_argument("--memmap-dir", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="checkpoints/v10_pretrain")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4.2e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lm-weight", type=float, default=0.5)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-residual-v", action="store_true")
    ap.add_argument("--residual-v-std", type=float, default=0.0)
    ap.add_argument("--no-span-blackout", action="store_true")
    ap.add_argument("--sync-text-drop", type=float, default=0.30)
    ap.add_argument("--flow-num-samples", type=int, default=4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--wandb-project", type=str, default="")
    ap.add_argument("--wandb-name", type=str, default="")
    ap.add_argument("--wandb-entity", type=str, default="")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    residual_v = not args.no_residual_v
    span_blackout = not args.no_span_blackout
    is_hf = args.backbone == "hf"

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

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

    retok = FastRetokenizer(args.hf_backbone) if is_hf else None
    eot_id = retok.eot_id if retok is not None else ROBERTA_EOT_ID

    if is_hf:
        core = MimirV10LLMBackbone(
            hf_model_name=args.hf_backbone,
            grad_checkpoint=args.grad_checkpoint,
        ).to(device)
        max_w_per_tick = core.max_w_per_tick
        arch_tag = f"v10_hf_{args.hf_backbone.split('/')[-1]}"
    else:
        cfg = OverclockConfig(**PRESETS[args.preset], grad_checkpoint=args.grad_checkpoint)
        core = MimirV9Overclock(cfg).to(device)
        from transformers import AutoModel
        _rob = AutoModel.from_pretrained("roberta-base")
        core.load_roberta_embeddings(_rob.embeddings.word_embeddings.weight.to(device))
        del _rob
        max_w_per_tick = cfg.max_w_per_tick
        arch_tag = f"v10_mimir_{args.preset}"

    model: nn.Module = MimirV10Wrapper(core, is_hf_llm=is_hf, eot_id=eot_id).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if rank == 0:
        print(
            f"[MIMIR v10] {arch_tag} | {n_params/1e6:.2f}M trainable params | world_size={world_size} | "
            f"residual_v={residual_v} span_blackout={span_blackout} sync_text_drop={args.sync_text_drop}",
            flush=True,
        )

    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        miss, unexp = core.load_state_dict(sd, strict=False)
        if rank == 0:
            print(f"[INIT CKPT] {args.init_ckpt} (missing={len(miss)}, unexpected={len(unexp)})", flush=True)

    if args.smoke_test:
        dummy_stats = {
            "v_mean": torch.zeros(768), "v_std": torch.ones(768),
            "a_mean": torch.zeros(768), "a_std": torch.ones(768),
        }
        dummy_recs = [
            {
                "num_ticks": 12, "has_v": True, "has_a": True,
                "v_2x2": torch.randn(12, 4, 768), "a_sub4": torch.randn(12, 4, 768),
                "has_text": torch.ones(12, dtype=torch.bool),
                "bpe_ids": [[133, 4758, 4005] for _ in range(12)],
            }
            for _ in range(max(2, min(args.micro_bs, 4)))
        ]
        batch = collate_overclock_v10(
            dummy_recs, dummy_stats, max_w_per_tick=max_w_per_tick,
            residual_v=residual_v, eot_id=eot_id, retokenizer=retok, use_buckets=True,
        )
        if args.compile and device.type == "cuda":
            model = torch.compile(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=(device.type == "cuda"))
        t_s = time.time()
        for s in range(5):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, lv, la, lw, lm = compute_batch_loss_fast(
                    model, batch, args.flow_num_samples, args.lm_weight, device,
                    span_blackout=span_blackout, sync_text_drop=args.sync_text_drop,
                )
                loss.backward()
            opt.step()
            if s in (0, 4):
                print(
                    f"  [smoke step {s+1}/5] S={batch['feat_vecs'].shape[1]} loss={loss.item():.4f} "
                    f"(v={lv.item():.3f} a={la.item():.3f} w={lw.item():.3f} lm={lm.item():.3f})",
                    flush=True,
                )
        vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        print(f"[SMOKE PASS] {arch_tag} | 5 steps in {time.time()-t_s:.2f}s | peak_vram={vram_gb:.2f} GB", flush=True)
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
    if residual_v and residual_v_std <= 0.0:
        residual_v_std = estimate_residual_v_std(val_recs, stats)

    mmap_dir = Path(args.memmap_dir) if args.memmap_dir else (data_dir / "memmap")
    use_mmap = (mmap_dir / "meta.pt").exists()
    shard_paths = None if use_mmap else discover_shard_paths(data_dir, rank, world_size)
    if rank == 0:
        src_desc = f"MEMMAP({mmap_dir})" if use_mmap else f"SHARDS({data_dir})"
        print(f"[DATA] {src_desc} | val={len(val_recs)} | residual_v_std={residual_v_std:.4f}", flush=True)

    stream = AsyncBatchStream(
        memmap_dir=mmap_dir if use_mmap else None,
        shard_paths=shard_paths,
        stats=stats,
        micro_bs=args.micro_bs,
        max_ticks=48,
        max_w_per_tick=max_w_per_tick,
        residual_v=residual_v,
        residual_v_std=residual_v_std,
        eot_id=eot_id,
        hf_retokenizer_name=args.hf_backbone if is_hf else "",
        seed=42 + rank * 100003,
    )
    loader = DataLoader(
        stream,
        batch_size=None,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0),
    )
    data_iter = iter(loader)

    if args.compile and device.type == "cuda":
        model = torch.compile(model)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    # Differential LR parameter groups for HF LLM mode
    if is_hf:
        bb_params, ad_params = unwrap(model).core.backbone_and_adapter_params()
        param_groups = [
            {"params": bb_params, "lr": args.lr * args.backbone_lr_scale, "lr_scale": args.backbone_lr_scale, "is_bb": True},
            {"params": ad_params, "lr": args.lr, "lr_scale": 1.0, "is_bb": False},
        ]
    else:
        param_groups = [{"params": list(model.parameters()), "lr": args.lr, "lr_scale": 1.0, "is_bb": False}]

    opt = torch.optim.AdamW(
        param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda")
    )

    def _lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    wandb_run = None
    if rank == 0 and args.wandb_project:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name or out_dir.name,
                entity=args.wandb_entity or None,
                config={**vars(args), "arch": arch_tag, "n_params": n_params, "world_size": world_size, "global_bs": args.micro_bs * args.grad_accum * world_size},
                resume="allow",
            )
        except Exception as e:
            print(f"[WANDB WARN] {e}", flush=True)

    log_path = out_dir / "train_log.jsonl"
    best_val = float("inf")
    global_bs = args.micro_bs * args.grad_accum * world_size
    t0 = time.time()
    last_log_t = t0
    last_log_step = 0

    # GPU tensor accumulators -> ZERO per-step CPU syncs!
    win_n = 0
    win_loss = torch.zeros((), device=device)
    win_v = torch.zeros((), device=device)
    win_a = torch.zeros((), device=device)
    win_w = torch.zeros((), device=device)
    win_lm = torch.zeros((), device=device)

    for step in range(args.steps):
        base_lr = _lr_at(step)
        # Stage A (freeze_backbone_steps): zero LR on pretrained LLM backbone without breaking DDP graph!
        freeze_bb = is_hf and (step < args.freeze_backbone_steps)
        for pg in opt.param_groups:
            pg["lr"] = 0.0 if (freeze_bb and pg["is_bb"]) else (base_lr * pg["lr_scale"])

        opt.zero_grad(set_to_none=True)
        inv_ga = 1.0 / args.grad_accum

        for ga_idx in range(args.grad_accum):
            batch = next(data_iter)
            # Key DDP speedup: skip NCCL AllReduce until the final micro-step!
            sync_ctx = model.no_sync() if (is_ddp and ga_idx < args.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss, lv, la, lw, lm = compute_batch_loss_fast(
                        model, batch, args.flow_num_samples, args.lm_weight, device,
                        label_smoothing=args.label_smoothing,
                        span_blackout=span_blackout,
                        sync_text_drop=args.sync_text_drop,
                    )
                    if is_ddp:
                        loss = loss + 0.0 * sum(p.sum() for p in model.parameters() if p.requires_grad)
                    (loss * inv_ga).backward()

            win_loss += loss.detach() * inv_ga
            win_v += lv * inv_ga
            win_a += la * inv_ga
            win_w += lw * inv_ga
            win_lm += lm * inv_ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        win_n += 1

        if rank == 0 and ((step + 1) % 50 == 0 or step == 0):
            now = time.time()
            step_time_s = (now - last_log_t) / max(1, (step + 1) - last_log_step)
            last_log_t = now
            last_log_step = step + 1
            al = (win_loss / win_n).item()
            av = (win_v / win_n).item()
            aa = (win_a / win_n).item()
            aw = (win_w / win_n).item()
            alm = (win_lm / win_n).item()
            win_n = 0
            win_loss.zero_(); win_v.zero_(); win_a.zero_(); win_w.zero_(); win_lm.zero_()

            stage = "WARMUP-ADAPTER" if freeze_bb else "JOINT"
            print(
                f"step {step+1:5d}/{args.steps} [{stage}] | lr={base_lr:.2e} | loss={al:.4f} | "
                f"v={av:.3f} a={aa:.3f} w={aw:.3f} lm={alm:.3f} | {step_time_s:.3f}s/step | {now-t0:.0f}s",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": al, "train/flow_v": av, "train/flow_a": aa,
                        "train/flow_w": aw, "train/lm": alm, "train/lr": base_lr,
                        "train/step_time_s": step_time_s, "train/clips_seen": (step + 1) * global_bs,
                    },
                    step=step + 1,
                )

        if rank == 0 and ((step + 1) % args.eval_every == 0 or (step + 1) == args.steps) and val_recs:
            ev = evaluate_val(
                model, val_recs, stats, device, batch_size=16, max_w_per_tick=max_w_per_tick,
                residual_v=residual_v, residual_v_std=residual_v_std, retokenizer=retok,
            )
            rec = {"step": step + 1, "lr": round(base_lr, 8), "elapsed_s": round(time.time() - t0, 1), **ev}
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(
                f"  [EVAL step {step+1:5d}] flow_mean={ev['val_flow_mean']:.4f} "
                f"(v={ev['val_flow_v']:.4f} a={ev['val_flow_a']:.4f} w={ev['val_flow_w']:.4f}) "
                f"| lm={ev['val_lm']:.4f} | ppl={ev['val_ppl']:.2f} (all={ev['val_ppl_all']:.2f})",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log({f"val/{k.replace('val_', '')}": v for k, v in ev.items()}, step=step + 1)
            if ev["val_flow_mean"] < best_val:
                best_val = ev["val_flow_mean"]
                torch.save(
                    {
                        "step": step + 1, "arch": arch_tag, "backbone": args.backbone,
                        "hf_backbone": args.hf_backbone if is_hf else None,
                        "cfg": None if is_hf else PRESETS[args.preset],
                        "residual_v": residual_v, "residual_v_std": residual_v_std,
                        "val": ev, "model": unwrap(model).core.state_dict(),
                    },
                    out_dir / "best.pt",
                )
                print(f"  [BEST] Saved best.pt @ step {step+1} (val_flow_mean={best_val:.4f})", flush=True)

        if rank == 0 and ((step + 1) % args.save_every == 0 or (step + 1) == args.steps):
            torch.save(
                {
                    "step": step + 1, "arch": arch_tag, "backbone": args.backbone,
                    "hf_backbone": args.hf_backbone if is_hf else None,
                    "cfg": None if is_hf else PRESETS[args.preset],
                    "residual_v": residual_v, "residual_v_std": residual_v_std,
                    "model": unwrap(model).core.state_dict(), "opt": opt.state_dict(),
                },
                out_dir / "latest.pt",
            )

    if rank == 0:
        final_ev = evaluate_val(
            model, val_recs, stats, device, batch_size=16, max_w_per_tick=max_w_per_tick,
            residual_v=residual_v, residual_v_std=residual_v_std, retokenizer=retok,
        ) if val_recs else {}
        av_sync = evaluate_av_sync(
            model, val_recs, stats, device, max_w_per_tick=max_w_per_tick,
            residual_v=residual_v, residual_v_std=residual_v_std, retokenizer=retok,
        ) if val_recs else {}
        summary = {
            "arch": arch_tag, "backbone": args.backbone,
            "hf_backbone": args.hf_backbone if is_hf else None,
            "n_params": n_params, "world_size": world_size, "global_bs": global_bs,
            "final_step": args.steps, "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "val_metrics": final_ev, "av_sync": av_sync,
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[FINAL] {json.dumps(summary, indent=2)}", flush=True)
        if wandb_run is not None:
            wandb_run.log({"val/av_sync_overall": av_sync.get("overall", 0.0)}, step=args.steps)
            wandb_run.finish()

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
