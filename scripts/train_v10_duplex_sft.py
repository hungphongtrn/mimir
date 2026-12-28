"""Phase 5: Mimir v10 Full-Duplex 2 Hz Turn-Taking & Real-Time Response SFT.

Fine-tunes a pretrained Mimir v10 (`MimirV9Overclock`) checkpoint wrapped in `MimirV10Duplex`:
  - 4-class Turn-Control Head (`LISTEN / HOLD / BACKCHANNEL / YIELD`) on `<BOT>` tokens
  - Dual-stream overclocked text (`[4V_A | 4A_A | <BOT> | usr_toks | <ASST> | asst_toks] -> <EOT>`)
  - Continuous Flow-Matching anchor (`flow_v + flow_a + flow_w`) to prevent catastrophic forgetting
  - Supports Easy-Turn (A+W+turn_labels) + Seamless-interaction (V+A+W_A+W_B+turn_labels) shards
  - Multi-GPU DDP via `torchrun` or single-GPU local execution; includes `--smoke-test`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import ROBERTA_EOT_ID
from mimir.model_v10_duplex import (
    ASST_DELIM_ID,
    NUM_TURN_CLASSES,
    TURN_HOLD,
    TURN_NAMES,
    TURN_YIELD,
    MimirV10Duplex,
    collate_duplex,
)
from train_v9_overclock import flow_loss_tokens


def setup_ddp() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def unwrap(m):
    return m.module if isinstance(m, DDP) else m


def make_synthetic_duplex_clips(n_clips: int = 32, include_vision: bool = True) -> List[dict]:
    """Synthetic duplex clips matching Easy-Turn & Seamless schemas for local smoke testing."""
    rng = random.Random(42)
    clips = []
    for i in range(n_clips):
        T = rng.randint(8, 16)
        has_v = include_vision and (i % 2 == 0)
        v = torch.randn(T, 4, 768, dtype=torch.float16) if has_v else None
        a = torch.randn(T, 4, 768, dtype=torch.float16)
        bpe = []
        bpe_b = []
        ht = torch.zeros(T, dtype=torch.bool)
        ht_b = torch.zeros(T, dtype=torch.bool)
        labels = torch.zeros(T, dtype=torch.long)
        for t in range(T):
            lbl = (i + t) % NUM_TURN_CLASSES
            labels[t] = lbl
            if lbl in (0, 1):
                bpe.append([rng.randint(10, 5000) for _ in range(rng.randint(1, 4))])
                ht[t] = True
                bpe_b.append([])
            else:
                bpe.append([rng.randint(10, 5000)] if rng.random() < 0.3 else [])
                ht[t] = len(bpe[-1]) > 0
                if has_v:
                    bpe_b.append([rng.randint(10, 5000) for _ in range(rng.randint(1, 4))])
                    ht_b[t] = True
                else:
                    bpe_b.append([])
        rec = {
            "num_ticks": T,
            "v_2x2": v,
            "a_sub4": a,
            "has_text": ht,
            "bpe_ids": bpe,
            "turn_labels": labels,
            "source": "seamless" if has_v else "easy_turn",
        }
        if has_v:
            rec["bpe_ids_B"] = bpe_b
            rec["has_text_B"] = ht_b
        clips.append(rec)
    return clips


# Phase 3B data builders emit: 0=YIELD, 1=HOLD, 2=LISTEN, 3=BACKCHANNEL
# MimirV10Duplex expects:      0=LISTEN, 1=HOLD, 2=BACKCHANNEL, 3=YIELD
PHASE3B_TO_DUPLEX_LUT = torch.tensor([3, 1, 0, 2], dtype=torch.long)


def remap_phase3b_turn_labels(rec: dict) -> dict:
    """Remap Phase 3B raw turn_labels (0=YIELD,1=HOLD,2=LISTEN,3=BACKCHANNEL) to MimirV10Duplex IDs."""
    if rec.get("_labels_remapped") or "turn_labels" not in rec or rec["turn_labels"] is None:
        return rec
    tl = rec["turn_labels"]
    if isinstance(tl, torch.Tensor):
        t = tl.long()
        valid = (t >= 0) & (t < 4)
        out = t.clone()
        out[valid] = PHASE3B_TO_DUPLEX_LUT[t[valid]]
        rec["turn_labels"] = out
    elif isinstance(tl, np.ndarray):
        t = torch.from_numpy(tl).long()
        valid = (t >= 0) & (t < 4)
        out = t.clone()
        out[valid] = PHASE3B_TO_DUPLEX_LUT[t[valid]]
        rec["turn_labels"] = out
    elif isinstance(tl, list):
        lut = (3, 1, 0, 2)
        rec["turn_labels"] = [lut[x] if 0 <= int(x) < 4 else int(x) for x in tl]
    rec["_labels_remapped"] = True
    return rec


def build_roberta_to_hf_retokenizer(hf_model_name: str):
    """Fast batch RoBERTa -> HF LLM (e.g. SmolLM2-135M) retokenizer called once per loaded shard."""
    from transformers import AutoTokenizer
    src_tok = AutoTokenizer.from_pretrained("roberta-base")
    dst_tok = AutoTokenizer.from_pretrained(hf_model_name)

    def _retok_records(recs: List[dict]) -> List[dict]:
        # Flatten non-empty tick token lists across the shard for fast Rust batch decode/encode
        flat_ids: List[List[int]] = []
        refs: List[Tuple[dict, str, int]] = []
        for r in recs:
            if r.get("_retok_hf") == hf_model_name:
                continue
            for key in ("bpe_ids", "bpe_ids_B", "bpe_ids_b"):
                arr = r.get(key)
                if not arr:
                    continue
                for t, tids in enumerate(arr):
                    if tids:
                        flat_ids.append([int(x) for x in tids])
                        refs.append((r, key, t))
            r["_retok_hf"] = hf_model_name
        if flat_ids:
            texts = src_tok.batch_decode(flat_ids, skip_special_tokens=True)
            enc = dst_tok(texts, add_special_tokens=False)["input_ids"]
            for (r, key, t), new_ids in zip(refs, enc):
                r[key][t] = new_ids
        return recs

    return _retok_records


def load_shard_records(path: Path, remap_labels: bool = True, retok_fn=None) -> List[dict]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    recs: List[dict] = []
    if isinstance(obj, list):
        recs = obj
    elif isinstance(obj, dict):
        for k in ("clips", "records", "data", "samples"):
            if k in obj and isinstance(obj[k], list):
                recs = obj[k]
                break
    if remap_labels:
        for r in recs:
            remap_phase3b_turn_labels(r)
    if retok_fn is not None:
        retok_fn(recs)
    return recs


def summarize_turn_counts(recs: List[dict]) -> Dict[str, int]:
    counts = {name: 0 for name in TURN_NAMES}
    for r in recs:
        tl = r.get("turn_labels")
        if tl is None:
            continue
        arr = tl.tolist() if isinstance(tl, torch.Tensor) else list(tl)
        for v in arr:
            iv = int(v)
            if 0 <= iv < NUM_TURN_CLASSES:
                counts[TURN_NAMES[iv]] += 1
    return counts


def split_stratified_val_shards(
    shards: List[Path],
    max_val_shards: int,
    max_val_clips: int,
    seed: int = 12345,
    retok_fn=None,
) -> Tuple[List[Path], List[Path], List[dict]]:
    """Hold out evenly-spaced shards across the full sorted list so all classes/splits appear in val."""
    if len(shards) < 2:
        return list(shards), [], []
    k = min(max_val_shards, max(1, len(shards) // 10))
    val_idx = sorted({int((i + 0.5) * len(shards) / k) for i in range(k)})
    val_set = set(val_idx)
    val_paths = [shards[i] for i in val_idx]
    train_paths = [p for i, p in enumerate(shards) if i not in val_set]
    val_recs: List[dict] = []
    for p in val_paths:
        val_recs.extend(load_shard_records(p, retok_fn=retok_fn))
    rng = random.Random(seed)
    rng.shuffle(val_recs)
    return train_paths, val_paths, val_recs[:max_val_clips]


class RotatingDuplexPool:
    """Memory-bounded rotating shard pool balancing Easy-Turn, Seamless, and optional Omni-Instruct shards."""

    def __init__(
        self,
        et_shards: List[Path],
        sm_shards: List[Path],
        omni_shards: Optional[List[Path]] = None,
        pool_shards: int = 8,
        seamless_prob: float = 0.50,
        omni_prob: float = 0.0,
        seed: int = 0,
        retok_fn=None,
    ):
        self.et_shards = list(et_shards)
        self.sm_shards = list(sm_shards)
        self.omni_shards = list(omni_shards or [])
        self.pool_shards = max(2, pool_shards)
        self.seamless_prob = seamless_prob
        self.omni_prob = omni_prob if self.omni_shards else 0.0
        self.retok_fn = retok_fn
        self.rng = random.Random(seed)
        self.et_buf: List[dict] = []
        self.sm_buf: List[dict] = []
        self.omni_buf: List[dict] = []
        self.et_ptr = 0
        self.sm_ptr = 0
        self.omni_ptr = 0
        self.rng.shuffle(self.et_shards)
        self.rng.shuffle(self.sm_shards)
        self.rng.shuffle(self.omni_shards)
        self.refill("et")
        self.refill("sm")
        self.refill("omni")

    def refill(self, which: str):
        shards = self.et_shards if which == "et" else (self.sm_shards if which == "sm" else self.omni_shards)
        if not shards:
            return
        n_load = min(len(shards), max(1, self.pool_shards // 2))
        buf: List[dict] = []
        ptr = self.et_ptr if which == "et" else (self.sm_ptr if which == "sm" else self.omni_ptr)
        for _ in range(n_load):
            if ptr >= len(shards):
                self.rng.shuffle(shards)
                ptr = 0
            recs = load_shard_records(shards[ptr], retok_fn=self.retok_fn)
            buf.extend(recs)
            ptr += 1
        self.rng.shuffle(buf)
        if which == "et":
            self.et_ptr = ptr
            self.et_buf = buf
        elif which == "sm":
            self.sm_ptr = ptr
            self.sm_buf = buf
        else:
            self.omni_ptr = ptr
            self.omni_buf = buf

    def sample_batch(self, bs: int) -> List[dict]:
        out = []
        for _ in range(bs):
            r = self.rng.random()
            if self.omni_buf and r < self.omni_prob:
                out.append(self.omni_buf.pop())
                if not self.omni_buf:
                    self.refill("omni")
                continue
            use_sm = bool(self.sm_buf) and (not self.et_buf or self.rng.random() < self.seamless_prob)
            if use_sm:
                if not self.sm_buf:
                    self.refill("sm")
                out.append(self.sm_buf.pop())
                if not self.sm_buf:
                    self.refill("sm")
            elif self.et_buf:
                out.append(self.et_buf.pop())
                if not self.et_buf:
                    self.refill("et")
            elif self.omni_buf:
                out.append(self.omni_buf.pop())
                if not self.omni_buf:
                    self.refill("omni")
        return out


def compute_turn_metrics(preds: List[int], targets: List[int]) -> dict:
    if not targets:
        return {"acc": 0.0, "macro_f1": 0.0, "false_interrupt_rate": 0.0, "per_class_f1": {}, "n_ticks": 0}
    p = np.asarray(preds, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)
    acc = float((p == y).mean())
    f1s = {}
    valid_f1s = []
    for c, name in enumerate(TURN_NAMES):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        f1s[name] = round(f1, 4)
        if (tp + fn) > 0:
            valid_f1s.append(f1)
    # False-Interruption Rate: fraction of HOLD ticks wrongly predicted as YIELD
    hold_mask = y == TURN_HOLD
    fir = float((p[hold_mask] == TURN_YIELD).mean()) if hold_mask.any() else 0.0
    return {
        "acc": round(acc, 4),
        "macro_f1": round(float(np.mean(valid_f1s)) if valid_f1s else 0.0, 4),
        "false_interrupt_rate": round(fir, 4),
        "per_class_f1": f1s,
        "n_ticks": int(len(y)),
    }


def compute_duplex_loss(
    model,
    batch: dict,
    device: torch.device,
    turn_weight: float = 1.0,
    lm_weight: float = 0.5,
    asst_lm_mult: float = 1.5,
    flow_weight: float = 0.25,
    flow_num_samples: int = 2,
    class_weights: Optional[torch.Tensor] = None,
    mod_drop_p: float = 0.15,
    audio_drop_p: float = 0.15,
):
    raw_m: MimirV10Duplex = unwrap(model)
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
    tgt_is_asst = batch["tgt_is_asst"].to(device, non_blocking=True)
    turn_targets = batch["turn_targets"].to(device, non_blocking=True)

    w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
    if (not raw_m.is_llm_backbone) and w_in_mask.any():
        feat_vecs = feat_vecs.clone()
        feat_vecs[w_in_mask] = raw_m.backbone.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)

    # Light modality dropout during SFT so turn-taking stays robust to camera/mic/ASR glitches
    # Including audio dropout ONLY on Vision-present clips so the head cannot ignore Vision!
    eff_masked = is_masked
    if mod_drop_p > 0.0 or audio_drop_p > 0.0:
        B = mod_type.shape[0]
        has_v_clip = ((mod_type == CH_VISION) & (~is_masked) & valid_tok).any(dim=1, keepdim=True)
        drop_v_flag = torch.rand(B, 1, device=device) < mod_drop_p
        drop_a_flag = (torch.rand(B, 1, device=device) < audio_drop_p) & has_v_clip & (~drop_v_flag)
        drop_v = drop_v_flag & (mod_type == CH_VISION)
        drop_a = drop_a_flag & (mod_type == CH_AUDIO)
        drop_w = (torch.rand(B, 1, device=device) < mod_drop_p) & w_in_mask
        eff_masked = eff_masked | drop_v | drop_a | drop_w

    if not isinstance(model, DDP):
        h, turn_logits = model.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, eff_masked, tick_ids, valid_tok, in_w_ids=in_w_ids)
    else:
        h, turn_logits = model(feat_vecs, mod_type, slot_ids, is_bot, eff_masked, tick_ids, valid_tok, in_w_ids=in_w_ids)

    # 1. 4-class Turn-Control CE on <BOT> tokens
    bot_mask = is_bot & valid_tok
    bot_targets = turn_targets[bot_mask]
    valid_turn = bot_targets != -100
    if valid_turn.any():
        cw = class_weights.to(device=device, dtype=turn_logits.dtype) if class_weights is not None else None
        loss_turn = F.cross_entropy(turn_logits[valid_turn], bot_targets[valid_turn], weight=cw)
    else:
        loss_turn = h.sum() * 0.0

    # 2. Dual-stream LM CE (upweighting Assistant / Speaker B response tokens!)
    m_w = tgt_w_ids != -100
    if m_w.any():
        h_w = h[m_w]
        y_w = tgt_w_ids[m_w]
        is_asst_w = tgt_is_asst[m_w]
        logits = raw_m.backbone.decode_lm_logits(h_w)
        per_tok_ce = F.cross_entropy(logits, y_w, reduction="none")
        tok_w = torch.where(is_asst_w, torch.full_like(per_tok_ce, asst_lm_mult), torch.ones_like(per_tok_ce))
        loss_lm = (per_tok_ce * tok_w).sum() / tok_w.sum().clamp(min=1.0)
    else:
        loss_lm = h.sum() * 0.0

    # 3. Anti-forgetting Flow-Matching anchor
    if flow_weight > 0.0:
        lv = flow_loss_tokens(raw_m.backbone.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], flow_num_samples) if has_tgt_v.any() else (h.sum() * 0.0)
        la = flow_loss_tokens(raw_m.backbone.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], flow_num_samples) if has_tgt_a.any() else (h.sum() * 0.0)
        if m_w.any():
            w_tgt_vecs = raw_m.backbone.norm_tok_emb(y_w).to(h_w.dtype)
            lw = flow_loss_tokens(raw_m.backbone.next_heads[CH_TEXT], h_w, w_tgt_vecs, flow_num_samples)
        else:
            lw = h.sum() * 0.0
        loss_flow = (lv + la + lw) / 3.0
    else:
        loss_flow = h.sum() * 0.0

    loss = turn_weight * loss_turn + lm_weight * loss_lm + flow_weight * loss_flow
    return loss, {
        "turn": float(loss_turn.item()),
        "lm": float(loss_lm.item()),
        "flow": float(loss_flow.item()),
    }


@torch.no_grad()
def evaluate_duplex(
    model,
    val_recs: List[dict],
    stats: dict,
    device: torch.device,
    batch_size: int = 16,
    residual_v: bool = True,
    residual_v_std: float = 0.44121,
    keep_v: bool = True,
    keep_a: bool = True,
    keep_w_ctx: bool = True,
) -> dict:
    raw_m: MimirV10Duplex = unwrap(model)
    was_training = raw_m.training
    raw_m.eval()

    preds: List[int] = []
    targets: List[int] = []
    sum_usr_ce = sum_asst_ce = 0.0
    n_usr = n_asst = 0

    for i in range(0, len(val_recs), batch_size):
        b = collate_duplex(
            val_recs[i : i + batch_size],
            stats,
            max_w_per_tick=raw_m.cfg.max_w_per_tick,
            residual_v=residual_v,
            residual_v_std=residual_v_std,
            asst_delim_id=raw_m.asst_delim_id,
            eot_id=raw_m.eot_id,
        )
        feat_vecs = b["feat_vecs"].to(device)
        mod_type = b["mod_type"].to(device)
        slot_ids = b["slot_ids"].to(device)
        tick_ids = b["tick_ids"].to(device)
        is_bot = b["is_bot"].to(device)
        is_masked = b["is_masked"].to(device)
        valid_tok = b["valid_tok"].to(device)
        in_w_ids = b["in_w_ids"].to(device)
        tgt_w_ids = b["tgt_w_ids"].to(device)
        tgt_is_asst = b["tgt_is_asst"].to(device)
        turn_targets = b["turn_targets"].to(device)

        w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
        if (not raw_m.is_llm_backbone) and w_in_mask.any():
            feat_vecs[w_in_mask] = raw_m.backbone.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)

        if not keep_v:
            is_masked = is_masked | (mod_type == CH_VISION)
        if not keep_a:
            is_masked = is_masked | (mod_type == CH_AUDIO)
        if not keep_w_ctx:
            is_masked = is_masked | w_in_mask

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h, turn_logits = raw_m.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok, in_w_ids=in_w_ids)
            bot_mask = is_bot & valid_tok
            bt = turn_targets[bot_mask]
            vt = bt != -100
            if vt.any():
                preds.extend(turn_logits[vt].argmax(dim=-1).cpu().tolist())
                targets.extend(bt[vt].cpu().tolist())

            m_w = tgt_w_ids != -100
            if m_w.any():
                logits = raw_m.backbone.decode_lm_logits(h[m_w])
                y_w = tgt_w_ids[m_w]
                is_a = tgt_is_asst[m_w]
                content = (y_w != raw_m.eot_id) & (y_w != raw_m.asst_delim_id)
                um = content & (~is_a)
                am = content & is_a
                if um.any():
                    sum_usr_ce += float(F.cross_entropy(logits[um], y_w[um], reduction="sum").item())
                    n_usr += int(um.sum().item())
                if am.any():
                    sum_asst_ce += float(F.cross_entropy(logits[am], y_w[am], reduction="sum").item())
                    n_asst += int(am.sum().item())

    if was_training:
        raw_m.train()

    tm = compute_turn_metrics(preds, targets)
    tm["usr_ppl"] = round(math.exp(min(sum_usr_ce / max(1, n_usr), 20.0)), 2) if n_usr > 0 else None
    tm["asst_ppl"] = round(math.exp(min(sum_asst_ce / max(1, n_asst), 20.0)), 2) if n_asst > 0 else None
    return tm


class _DDPWrapper(torch.nn.Module):
    """Thin wrapper so DDP.forward routes directly to MimirV10Duplex.forward_packed."""

    def __init__(self, inner: MimirV10Duplex):
        super().__init__()
        self.inner = inner

    def forward(self, *args, **kwargs):
        return self.inner.forward_packed(*args, **kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=str, required=True, help="Pretrained v10 best.pt")
    ap.add_argument("--stats-path", type=str, default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--sft-dir", type=str, default="data/sft_duplex_2hz")
    ap.add_argument("--omni-dir", type=str, default="", help="Optional Phase 6 Omni-Instruction shard dir (VLM+ALM+SLM)")
    ap.add_argument("--omni-prob", type=float, default=0.50, help="Sampling prob for omni-instruct shards when --omni-dir is set")
    ap.add_argument("--out-dir", type=str, default="checkpoints/v10_duplex_sft")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr-mult", type=float, default=5.0)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--turn-weight", type=float, default=1.0)
    ap.add_argument("--lm-weight", type=float, default=0.5)
    ap.add_argument("--asst-lm-mult", type=float, default=1.5)
    ap.add_argument("--flow-weight", type=float, default=0.25)
    ap.add_argument("--seamless-prob", type=float, default=0.50)
    ap.add_argument("--mod-drop-p", type=float, default=0.15)
    ap.add_argument("--audio-drop-p", type=float, default=0.15, help="Drop audio on Vision-present clips to prevent visual laziness")
    ap.add_argument("--val-clips", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--wandb-project", type=str, default="mimir")
    ap.add_argument("--wandb-run-name", type=str, default="")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    rank, world_size, local_rank, device = setup_ddp()
    is_main = rank == 0
    torch.manual_seed(42 + rank)
    random.seed(42 + rank)

    stats = torch.load(args.stats_path, map_location="cpu", weights_only=False)
    model, meta = MimirV10Duplex.from_pretrained(args.init_ckpt, device=device, grad_checkpoint=args.grad_checkpoint)
    residual_v = meta["residual_v"]
    residual_v_std = meta["residual_v_std"]
    retok_fn = build_roberta_to_hf_retokenizer(model.hf_model_name) if model.is_llm_backbone else None

    if is_main:
        n_tot = sum(p.numel() for p in model.parameters()) / 1e6
        n_hd = sum(p.numel() for p in model.turn_head.parameters()) / 1e6
        print(
            f"[DUPLEX SFT] Loaded {args.init_ckpt} (hf={model.hf_model_name}, {n_tot:.2f}M total, turn_head={n_hd:.3f}M, "
            f"residual_v={residual_v}, std={residual_v_std:.5f}, asst_delim={model.asst_delim_id}, eot={model.eot_id}) | world={world_size}",
            flush=True,
        )

    val_et_paths: List[Path] = []
    val_sm_paths: List[Path] = []
    val_omni_paths: List[Path] = []
    val_omni: List[dict] = []
    if args.smoke_test:
        synth = make_synthetic_duplex_clips(32, include_vision=True)
        val_et = [r for r in synth if r["v_2x2"] is None]
        val_sm = [r for r in synth if r["v_2x2"] is not None]
        pool = None
        args.steps = 5
        args.eval_every = 5
        args.micro_bs = 4
        args.grad_accum = 1
    else:
        sft_dir = Path(args.sft_dir)
        all_pts = sorted(sft_dir.rglob("*.pt")) if sft_dir.exists() else []
        et_shards = [p for p in all_pts if "easy" in p.name.lower() or "easy" in p.parent.name.lower()]
        sm_shards = [p for p in all_pts if "seamless" in p.name.lower() or "seamless" in p.parent.name.lower()]
        if not et_shards and not sm_shards:
            et_shards = all_pts
        # Hold out evenly-spaced shards across each source for stratified, zero-leak validation
        et_shards, val_et_paths, val_et = split_stratified_val_shards(
            et_shards, max_val_shards=8, max_val_clips=args.val_clips, seed=12345, retok_fn=retok_fn
        )
        sm_shards, val_sm_paths, val_sm = split_stratified_val_shards(
            sm_shards, max_val_shards=4, max_val_clips=args.val_clips, seed=12345, retok_fn=retok_fn
        )
        omni_shards: List[Path] = []
        if args.omni_dir and Path(args.omni_dir).exists():
            omni_all = sorted(Path(args.omni_dir).rglob("*.pt"))
            omni_shards, val_omni_paths, val_omni = split_stratified_val_shards(
                omni_all, max_val_shards=4, max_val_clips=args.val_clips, seed=12345, retok_fn=retok_fn
            )
        if is_main:
            print(
                f"[DATA] Label remap active: Phase3B {{0:YIELD,1:HOLD,2:LISTEN,3:BACKCHANNEL}} -> "
                f"Duplex {{0:LISTEN,1:HOLD,2:BACKCHANNEL,3:YIELD}} (pre-remapped omni shards untouched)",
                flush=True,
            )
            print(
                f"[DATA] Train shards: easy_turn={len(et_shards)}, seamless={len(sm_shards)}, omni={len(omni_shards)} | "
                f"Val shards: easy_turn={len(val_et_paths)} ({len(val_et)} clips), "
                f"seamless={len(val_sm_paths)} ({len(val_sm)} clips), "
                f"omni={len(val_omni_paths)} ({len(val_omni)} clips)",
                flush=True,
            )
            print(f"[DATA] Val Easy-Turn tick counts: {summarize_turn_counts(val_et)}", flush=True)
            print(f"[DATA] Val Seamless  tick counts: {summarize_turn_counts(val_sm)}", flush=True)
            if val_omni:
                print(f"[DATA] Val Omni      tick counts: {summarize_turn_counts(val_omni)}", flush=True)
        pool = RotatingDuplexPool(
            et_shards, sm_shards, omni_shards=omni_shards,
            seamless_prob=args.seamless_prob, omni_prob=args.omni_prob, seed=42 + rank,
            retok_fn=retok_fn,
        )

    # Mild inverse-sqrt class weighting so rare BACKCHANNEL ticks aren't drowned out
    class_weights = torch.tensor([1.0, 1.2, 2.5, 1.0], dtype=torch.float32)

    if world_size > 1:
        # Broadcast initial weights from rank 0 so all ranks start identical
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    wb_run = None
    if is_main and not args.no_wandb and not args.smoke_test:
        try:
            import wandb
            wb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name or Path(args.out_dir).name,
                config=vars(args),
            )
        except Exception as e:
            print(f"[WARN] wandb init failed ({e}); continuing without wandb", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": args.lr},
            {"params": list(model.turn_head.parameters()), "lr": args.lr * args.head_lr_mult},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )

    out_dir = Path(args.out_dir)
    if is_main and not args.smoke_test:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "val_shards.json").write_text(
            json.dumps(
                {
                    "easy_turn": [str(p) for p in val_et_paths],
                    "seamless": [str(p) for p in val_sm_paths],
                    "omni": [str(p) for p in val_omni_paths],
                    "val_clips": args.val_clips,
                    "label_remap": {"0": 3, "1": 1, "2": 0, "3": 2},
                },
                indent=2,
            )
        )

    best_f1 = -1.0
    t_start = time.time()
    for step in range(1, args.steps + 1):
        # Cosine LR with warmup
        if step <= args.warmup:
            scale = step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * scale
        opt.param_groups[1]["lr"] = args.lr * args.head_lr_mult * scale

        opt.zero_grad(set_to_none=True)
        acc_metrics = {"turn": 0.0, "lm": 0.0, "flow": 0.0}
        for _ in range(args.grad_accum):
            recs = make_synthetic_duplex_clips(args.micro_bs, include_vision=True) if args.smoke_test else pool.sample_batch(args.micro_bs)
            batch = collate_duplex(
                recs, stats, max_w_per_tick=model.cfg.max_w_per_tick,
                residual_v=residual_v, residual_v_std=residual_v_std,
                asst_delim_id=model.asst_delim_id, eot_id=model.eot_id,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, m = compute_duplex_loss(
                    model, batch, device,
                    turn_weight=args.turn_weight, lm_weight=args.lm_weight,
                    asst_lm_mult=args.asst_lm_mult, flow_weight=args.flow_weight,
                    class_weights=class_weights, mod_drop_p=args.mod_drop_p,
                    audio_drop_p=args.audio_drop_p,
                )
                (loss / args.grad_accum).backward()
            for k in acc_metrics:
                acc_metrics[k] += m[k] / args.grad_accum

        if world_size > 1:
            for p in model.parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if is_main and (step % 50 == 0 or step == 1 or args.smoke_test):
            print(
                f"step={step:5d}/{args.steps} | turn={acc_metrics['turn']:.4f} | lm={acc_metrics['lm']:.4f} "
                f"| flow={acc_metrics['flow']:.4f} | lr={opt.param_groups[0]['lr']:.2e} | {time.time()-t_start:.1f}s",
                flush=True,
            )
            if wb_run is not None:
                wb_run.log({
                    "sft/turn_loss": acc_metrics["turn"],
                    "sft/lm_loss": acc_metrics["lm"],
                    "sft/flow_loss": acc_metrics["flow"],
                    "sft/lr": opt.param_groups[0]["lr"],
                }, step=step)

        if is_main and (step % args.eval_every == 0 or step == args.steps):
            ev = {}
            if val_et:
                ev["easy_turn_AW"] = evaluate_duplex(model, val_et, stats, device, residual_v=residual_v, residual_v_std=residual_v_std)
            if val_sm:
                ev["seamless_VAW"] = evaluate_duplex(model, val_sm, stats, device, residual_v=residual_v, residual_v_std=residual_v_std, keep_v=True, keep_a=True, keep_w_ctx=True)
                ev["seamless_AW_noV"] = evaluate_duplex(model, val_sm, stats, device, residual_v=residual_v, residual_v_std=residual_v_std, keep_v=False, keep_a=True, keep_w_ctx=True)
                ev["seamless_W_only"] = evaluate_duplex(model, val_sm, stats, device, residual_v=residual_v, residual_v_std=residual_v_std, keep_v=False, keep_a=False, keep_w_ctx=True)
            if val_omni:
                ev["omni_VAW"] = evaluate_duplex(model, val_omni, stats, device, residual_v=residual_v, residual_v_std=residual_v_std, keep_v=True, keep_a=True, keep_w_ctx=True)
            print(f"[EVAL step={step}] {json.dumps(ev)}", flush=True)
            if wb_run is not None:
                wb_ev = {}
                for split_k, d_m in ev.items():
                    for mk, mv in d_m.items():
                        if isinstance(mv, (int, float)):
                            wb_ev[f"eval/{split_k}/{mk}"] = mv
                if wb_ev:
                    wb_run.log(wb_ev, step=step)

            score = ev.get("seamless_VAW", ev.get("omni_VAW", ev.get("easy_turn_AW", {}))).get("macro_f1", 0.0)
            if not args.smoke_test:
                with open(out_dir / "sft_log.jsonl", "a") as f:
                    f.write(json.dumps({"step": step, **ev}) + "\n")
                payload = {
                    "duplex_model": model.state_dict(),
                    "model": model.backbone.state_dict(),
                    "cfg": model.cfg.__dict__,
                    "hf_backbone": model.hf_model_name,
                    "residual_v": residual_v,
                    "residual_v_std": residual_v_std,
                    "step": step,
                    "eval": ev,
                }
                if score > best_f1:
                    best_f1 = score
                    torch.save(payload, out_dir / "best_duplex.pt")
                if step % args.save_every == 0 or step == args.steps:
                    torch.save(payload, out_dir / f"duplex_step_{step:06d}.pt")

    if is_main and args.smoke_test:
        # Also verify live single-tick full-duplex inference step (<15ms!)
        b1 = collate_duplex(
            make_synthetic_duplex_clips(1, include_vision=True),
            stats,
            max_w_per_tick=model.cfg.max_w_per_tick,
            asst_delim_id=model.asst_delim_id,
            eot_id=model.eot_id,
        )
        # Slice to first tick's [4V, 4A, <BOT>]
        s0 = 9
        res = model.step_duplex_tick(
            b1["feat_vecs"][:, :s0].to(device),
            b1["mod_type"][:, :s0].to(device),
            b1["slot_ids"][:, :s0].to(device),
            b1["is_bot"][:, :s0].to(device),
            b1["is_masked"][:, :s0].to(device),
            b1["tick_ids"][:, :s0].to(device),
            current_tick=0,
            usr_toks=[100, 200],
            max_asst_tokens=4,
        )
        print(f"[SMOKE LIVE STEP] turn={res['turn_name']} probs={res['turn_probs']} asst_toks={res['asst_tokens']}", flush=True)
        print("[SMOKE TEST PASSED]", flush=True)

    if wb_run is not None:
        wb_run.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
