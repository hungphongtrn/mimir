"""Dataset & collation for Mimir v2."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset


BPE_BOS = 0
BPE_PAD = 1
BPE_EOS = 2
MAX_BPE_LEN = 13  # up to 12 subwords + <EOS>


def load_v2_dataset(features_dir: str | Path) -> Tuple[List[dict], List[dict], dict]:
    fdir = Path(features_dir)
    train_clips = torch.load(fdir / "train_clips.pt", weights_only=False)
    val_clips = torch.load(fdir / "val_clips.pt", weights_only=False)
    stats = torch.load(fdir / "stats.pt", weights_only=False)
    return train_clips, val_clips, stats


class MimirV2Dataset(Dataset):
    def __init__(self, clips: List[dict], stats: dict, max_ticks: int = 24):
        self.clips = clips
        self.stats = stats
        self.max_ticks = max_ticks

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        c = self.clips[idx]
        v = c["vision_pool"].float()[: self.max_ticks]
        vg4 = c["vision_grid4"].float()[: self.max_ticks]
        a = c["audio_pool"].float()[: self.max_ticks]
        af = c["audio_frames"].float()[: self.max_ticks]
        w = c["text"].float()[: self.max_ticks]
        ht = c["has_text"].bool()[: self.max_ticks]
        bpe_raw = c["bpe_ids"][: self.max_ticks]
        tick_texts = c["tick_texts"][: self.max_ticks]
        T = v.shape[0]

        # Z-score standardize with train-split stats
        v = (v - self.stats["vision_mean"]) / self.stats["vision_std"]
        vg4 = (vg4 - self.stats["vision_grid4_mean"]) / self.stats["vision_grid4_std"]
        a = (a - self.stats["audio_mean"]) / self.stats["audio_std"]
        af = (af - self.stats["audio_frames_mean"]) / self.stats["audio_frames_std"]
        w_norm = (w - self.stats["text_mean"]) / self.stats["text_std"]
        w = torch.where(ht.unsqueeze(-1), w_norm, torch.zeros_like(w_norm))

        # Pack BPE target sequences [T, MAX_BPE_LEN]
        bpe_tgt = torch.full((T, MAX_BPE_LEN), BPE_PAD, dtype=torch.long)
        for t in range(T):
            ids = bpe_raw[t][: MAX_BPE_LEN - 1]
            if ids:
                bpe_tgt[t, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                bpe_tgt[t, len(ids)] = BPE_EOS

        return {
            "clip_id": c["clip_id"],
            "vision": v,
            "vision_grid4": vg4,
            "audio": a,
            "audio_frames": af,
            "text": w,
            "has_text": ht,
            "bpe_tgt": bpe_tgt,
            "tick_texts": tick_texts,
            "length": T,
        }


def collate_v2(batch: List[dict]) -> dict:
    B = len(batch)
    max_T = max(item["length"] for item in batch)

    vision = torch.zeros(B, max_T, 768)
    vision_grid4 = torch.zeros(B, max_T, 16, 768)
    audio = torch.zeros(B, max_T, 1024)
    audio_frames = torch.zeros(B, max_T, 25, 1024)
    text = torch.zeros(B, max_T, 768)
    has_text = torch.zeros(B, max_T, dtype=torch.bool)
    valid_tick = torch.zeros(B, max_T, dtype=torch.bool)
    bpe_tgt = torch.full((B, max_T, MAX_BPE_LEN), BPE_PAD, dtype=torch.long)
    tick_texts = []
    clip_ids = []

    for i, item in enumerate(batch):
        T = item["length"]
        vision[i, :T] = item["vision"]
        vision_grid4[i, :T] = item["vision_grid4"]
        audio[i, :T] = item["audio"]
        audio_frames[i, :T] = item["audio_frames"]
        text[i, :T] = item["text"]
        has_text[i, :T] = item["has_text"]
        valid_tick[i, :T] = True
        bpe_tgt[i, :T] = item["bpe_tgt"]
        tick_texts.append(item["tick_texts"])
        clip_ids.append(item["clip_id"])

    return {
        "clip_ids": clip_ids,
        "vision": vision,
        "vision_grid4": vision_grid4,
        "audio": audio,
        "audio_frames": audio_frames,
        "text": text,
        "has_text": has_text,
        "valid_tick": valid_tick,
        "bpe_tgt": bpe_tgt,
        "tick_texts": tick_texts,
    }
