"""Mimir v3 dataset loader, train-split z-score stats, and anti-gravity-well balanced sampler."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, Sampler

from mimir.data_v2 import BPE_EOS, BPE_PAD

MAX_BPE_LEN_V3 = 11  # up to 10 subwords + <EOS>
SOURCES = ("shofo", "finevideo", "qualcomm", "epic", "librispeech", "tinystories")
SYNC_SOURCES = ("shofo", "finevideo", "qualcomm")


def load_v3_all(features_dir: str | Path) -> Tuple[List[dict], List[dict], dict, dict]:
    """Load all available v3 .pt sources, split into train/val, compute train stats."""
    fdir = Path(features_dir)
    train_recs: List[dict] = []
    val_recs: List[dict] = []
    counts: Dict[str, dict] = {}

    for src in SOURCES:
        p = fdir / f"{src}.pt"
        if not p.exists():
            continue
        recs = torch.load(p, weights_only=False)
        tr = [r for r in recs if not r["is_val"]]
        va = [r for r in recs if r["is_val"]]
        train_recs.extend(tr)
        val_recs.extend(va)
        tot_ticks = sum(r["num_ticks"] for r in recs)
        counts[src] = {
            "train": len(tr),
            "val": len(va),
            "total": len(recs),
            "ticks": tot_ticks,
            "duration_min": round(tot_ticks * 0.5 / 60.0, 2),
            "has_v": bool(recs[0]["has_v"]) if recs else False,
            "has_a": bool(recs[0]["has_a"]) if recs else False,
            "has_w": bool(recs[0]["has_w"]) if recs else False,
        }

    # Compute per-modality z-score stats strictly on PRESENT modalities in train split
    v_list = [r["vision"].float() for r in train_recs if r["has_v"]]
    a_list = [r["audio"].float() for r in train_recs if r["has_a"]]
    w_list = [r["text"][r["has_text"]].float() for r in train_recs if r["has_w"] and r["has_text"].any()]

    def _ms(lst):
        x = torch.cat(lst, dim=0)
        return x.mean(dim=0), x.std(dim=0, unbiased=False).clamp(min=1e-4)

    vm, vs = _ms(v_list)
    am, ast = _ms(a_list)
    wm, ws = _ms(w_list)
    stats = {
        "vision_mean": vm, "vision_std": vs,
        "audio_mean": am, "audio_std": ast,
        "text_mean": wm, "text_std": ws,
    }
    return train_recs, val_recs, stats, counts


class MimirV3Dataset(Dataset):
    def __init__(self, recs: List[dict], stats: dict, max_ticks: int = 64):
        self.recs = recs
        self.stats = stats
        self.max_ticks = max_ticks

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int) -> dict:
        r = self.recs[idx]
        T = min(r["num_ticks"], self.max_ticks)
        has_v = bool(r["has_v"])
        has_a = bool(r["has_a"])
        has_w = bool(r["has_w"])

        v = r["vision"][:T].float()
        a = r["audio"][:T].float()
        w = r["text"][:T].float()
        ht = r["has_text"][:T].bool()
        if has_v:
            v = (v - self.stats["vision_mean"]) / self.stats["vision_std"]
        else:
            v = torch.zeros_like(v)
        if has_a:
            a = (a - self.stats["audio_mean"]) / self.stats["audio_std"]
        else:
            a = torch.zeros_like(a)
        if has_w:
            wn = (w - self.stats["text_mean"]) / self.stats["text_std"]
            w = torch.where(ht.unsqueeze(-1), wn, torch.zeros_like(wn))
        else:
            w = torch.zeros_like(w)
            ht = torch.zeros(T, dtype=torch.bool)

        bpe_tgt = torch.full((T, MAX_BPE_LEN_V3), BPE_PAD, dtype=torch.long)
        if has_w:
            for t in range(T):
                ids = r["bpe_ids"][t][: MAX_BPE_LEN_V3 - 1]
                if ids:
                    bpe_tgt[t, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                    bpe_tgt[t, len(ids)] = BPE_EOS

        return {
            "source": r["source"],
            "clip_id": r["clip_id"],
            "vision": v,
            "audio": a,
            "text": w,
            "has_v": has_v,
            "has_a": has_a,
            "has_w": has_w,
            "has_text": ht,
            "bpe_tgt": bpe_tgt,
            "tick_texts": r["tick_texts"][:T],
            "length": T,
        }


def collate_v3(batch: List[dict]) -> dict:
    B = len(batch)
    max_T = max(item["length"] for item in batch)

    vision = torch.zeros(B, max_T, 768)
    audio = torch.zeros(B, max_T, 768)
    text = torch.zeros(B, max_T, 768)
    has_text = torch.zeros(B, max_T, dtype=torch.bool)
    valid_tick = torch.zeros(B, max_T, dtype=torch.bool)
    # Modality presence [B, 3] (True = PRESENT in this sequence)
    mod_present = torch.zeros(B, 3, dtype=torch.bool)
    bpe_tgt = torch.full((B, max_T, MAX_BPE_LEN_V3), BPE_PAD, dtype=torch.long)
    sources, clip_ids, tick_texts = [], [], []

    for i, it in enumerate(batch):
        T = it["length"]
        vision[i, :T] = it["vision"]
        audio[i, :T] = it["audio"]
        text[i, :T] = it["text"]
        has_text[i, :T] = it["has_text"]
        valid_tick[i, :T] = True
        mod_present[i, 0] = it["has_v"]
        mod_present[i, 1] = it["has_a"]
        mod_present[i, 2] = it["has_w"]
        bpe_tgt[i, :T] = it["bpe_tgt"]
        sources.append(it["source"])
        clip_ids.append(it["clip_id"])
        tick_texts.append(it["tick_texts"])

    return {
        "sources": sources,
        "clip_ids": clip_ids,
        "vision": vision,
        "audio": audio,
        "text": text,
        "has_text": has_text,
        "valid_tick": valid_tick,
        "mod_present": mod_present,
        "bpe_tgt": bpe_tgt,
        "tick_texts": tick_texts,
    }


class BalancedInterleavedBatchSampler(Sampler[List[int]]):
    """Yields batches with exact target source-group proportions to prevent the Text Gravity Well.

    Default mix (per batch):
      - 50% sync anchor ([V,A,W] + [V,W]: shofo, finevideo, qualcomm)
      - 20% V+A physics (epic)
      - 15% A+W speech (librispeech)
      - 15% W-only language (tinystories)
    """

    def __init__(
        self,
        recs: List[dict],
        batch_size: int = 32,
        steps_per_epoch: int = 60,
        seed: int = 42,
    ):
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.rng = random.Random(seed)

        self.groups: Dict[str, List[int]] = {
            "sync": [i for i, r in enumerate(recs) if r["source"] in SYNC_SOURCES],
            "va": [i for i, r in enumerate(recs) if r["source"] == "epic"],
            "aw": [i for i, r in enumerate(recs) if r["source"] == "librispeech"],
            "w": [i for i, r in enumerate(recs) if r["source"] == "tinystories"],
        }
        self.quotas = {
            "sync": int(round(batch_size * 0.50)),
            "va": int(round(batch_size * 0.20)),
            "aw": int(round(batch_size * 0.15)),
            "w": batch_size - int(round(batch_size * 0.50)) - int(round(batch_size * 0.20)) - int(round(batch_size * 0.15)),
        }
        # Re-normalize if any group is empty
        active = {k: v for k, v in self.quotas.items() if self.groups[k]}
        if len(active) < len(self.quotas):
            tot = sum(active.values())
            self.quotas = {k: (batch_size if k == list(active.keys())[0] and len(active) == 1 else int(round(batch_size * v / tot))) for k, v in active.items()}

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self):
        for _ in range(self.steps_per_epoch):
            batch = []
            for g, q in self.quotas.items():
                pool = self.groups[g]
                if not pool or q <= 0:
                    continue
                if len(pool) >= q:
                    batch.extend(self.rng.sample(pool, q))
                else:
                    batch.extend(self.rng.choices(pool, k=q))
            self.rng.shuffle(batch)
            yield batch[: self.batch_size]
