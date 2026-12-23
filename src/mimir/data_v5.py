"""Mimir v5 loader: merges v3 + strictly disjoint v5 shards, verifies 0% val overlap."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch

from mimir.data_v3 import SOURCES, SYNC_SOURCES


def load_v5_all(
    v3_dir: str | Path = "data/features_v3",
    v5_dir: str | Path = "data/features_v5",
) -> Tuple[List[dict], List[dict], dict, dict]:
    d3 = Path(v3_dir)
    d5 = Path(v5_dir)
    train_recs: List[dict] = []
    val_recs: List[dict] = []
    counts: Dict[str, dict] = {}

    def _add(recs: List[dict], label: str):
        nonlocal train_recs, val_recs
        tr = [r for r in recs if not r["is_val"]]
        va = [r for r in recs if r["is_val"]]
        train_recs.extend(tr)
        val_recs.extend(va)
        tk = sum(r["num_ticks"] for r in recs)
        if label not in counts:
            counts[label] = {"train": 0, "val": 0, "total": 0, "ticks": 0, "duration_min": 0.0}
        counts[label]["train"] += len(tr)
        counts[label]["val"] += len(va)
        counts[label]["total"] += len(recs)
        counts[label]["ticks"] += tk
        counts[label]["duration_min"] = round(counts[label]["ticks"] * 0.5 / 60.0, 2)

    # 1. Reuse all existing v3 shards (including exact held-out v3 val splits!)
    for src in SOURCES:
        p = d3 / f"{src}.pt"
        if p.exists():
            _add(torch.load(p, weights_only=False), src)

    # 2. Add strictly disjoint v5 new shards
    v5_map = {
        "shofo_new.pt": "shofo",
        "finevideo_new.pt": "finevideo",
        "librispeech_360.pt": "librispeech",
        "fineweb_edu.pt": "fineweb_edu",
    }
    for fn, label in v5_map.items():
        p = d5 / fn
        if p.exists():
            _add(torch.load(p, weights_only=False), label)

    # 3. Strict ID-overlap assertion between train and val
    tr_ids = {r["clip_id"] for r in train_recs}
    va_ids = {r["clip_id"] for r in val_recs}
    overlap = tr_ids & va_ids
    assert not overlap, f"VAL LEAKAGE DETECTED! {len(overlap)} overlapping IDs: {list(overlap)[:5]}"

    # 4. Compute train-split per-dim z-score stats (subsample stride for huge shards to stay fast/light)
    v_list = [r["vision"].float() for r in train_recs if r["has_v"]]
    a_list = [r["audio"].float() for r in train_recs if r["has_a"]][::2]
    w_list = [r["text"][r["has_text"]].float() for r in train_recs if r["has_w"] and r["has_text"].any()][::3]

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


class V5BalancedBatchSampler:
    """50% sync / 20% V+A / 15% A+W / 15% W-only (TinyStories + FineWeb-Edu)."""

    def __init__(self, recs: List[dict], batch_size: int = 24, steps_per_epoch: int = 4000, seed: int = 42):
        import random
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.rng = random.Random(seed)
        self.groups = {
            "sync": [i for i, r in enumerate(recs) if r["source"] in SYNC_SOURCES],
            "va": [i for i, r in enumerate(recs) if r["source"] == "epic"],
            "aw": [i for i, r in enumerate(recs) if r["source"] == "librispeech"],
            "w": [i for i, r in enumerate(recs) if r["source"] in ("tinystories", "fineweb_edu")],
        }
        q_sync = int(round(batch_size * 0.50))
        q_va = int(round(batch_size * 0.20))
        q_aw = int(round(batch_size * 0.15))
        q_w = batch_size - q_sync - q_va - q_aw
        self.quotas = {"sync": q_sync, "va": q_va, "aw": q_aw, "w": q_w}

    def __len__(self):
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
