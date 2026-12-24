"""Dataset, z-score standardization, and word vocabulary for Mimir."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

PAD_ID = 0
SILENCE_ID = 1
UNK_ID = 2
SPECIAL_TOKENS = ["<PAD>", "<SILENCE>", "<UNK>"]


def normalize_word(w: str) -> str:
    w = w.strip().lower()
    w = re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", w)
    return w


def build_word_vocab(
    clips: List[dict], max_vocab: int = 2048, min_freq: int = 2
) -> Tuple[Dict[str, int], List[str]]:
    counter: Counter[str] = Counter()
    for clip in clips:
        for txt in clip["tick_texts"]:
            for raw_w in txt.split():
                w = normalize_word(raw_w)
                if w:
                    counter[w] += 1
    itos = list(SPECIAL_TOKENS)
    for w, freq in counter.most_common(max_vocab - len(SPECIAL_TOKENS)):
        if freq < min_freq:
            break
        itos.append(w)
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi, itos


def compute_zscore_stats(train_clips: List[dict]) -> dict:
    """Compute per-modality per-dimension mean and std strictly on train split."""
    v_all = torch.cat([c["vision"].float() for c in train_clips], dim=0)
    a_all = torch.cat([c["audio"].float() for c in train_clips], dim=0)
    w_list = [
        c["text"][c["has_text"]].float()
        for c in train_clips
        if c["has_text"].any()
    ]
    w_all = torch.cat(w_list, dim=0) if w_list else torch.zeros(1, v_all.shape[-1])

    def _stats(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=0)
        std = x.std(dim=0, unbiased=False).clamp(min=1e-4)
        return mean, std

    v_mean, v_std = _stats(v_all)
    a_mean, a_std = _stats(a_all)
    w_mean, w_std = _stats(w_all)
    return {
        "vision_mean": v_mean,
        "vision_std": v_std,
        "audio_mean": a_mean,
        "audio_std": a_std,
        "text_mean": w_mean,
        "text_std": w_std,
    }


def load_cached_dataset(
    features_dir: str | Path,
) -> Tuple[List[dict], List[dict], dict, Dict[str, int], List[str]]:
    """Load train/val clips, train z-score stats, and word vocab."""
    fdir = Path(features_dir)
    train_clips = torch.load(fdir / "train_clips.pt", weights_only=False)
    val_clips = torch.load(fdir / "val_clips.pt", weights_only=False)
    stats = torch.load(fdir / "stats.pt", weights_only=False)
    with open(fdir / "vocab.json", "r") as f:
        vocab_data = json.load(f)
    stoi = vocab_data["stoi"]
    itos = vocab_data["itos"]
    return train_clips, val_clips, stats, stoi, itos


class MimirClipDataset(Dataset):
    """Clip-level dataset returning z-score standardized multimodal tick sequences."""

    def __init__(
        self,
        clips: List[dict],
        stats: dict,
        stoi: Dict[str, int],
        max_ticks: int = 40,
        random_crop: bool = False,
    ):
        self.clips = clips
        self.stats = stats
        self.stoi = stoi
        self.max_ticks = max_ticks
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.clips)

    def _encode_primary_word(self, txt: str) -> int:
        words = [normalize_word(w) for w in txt.split()]
        words = [w for w in words if w]
        if not words:
            return SILENCE_ID
        # Prefer first in-vocab content word, else first word mapped to UNK
        for w in words:
            if w in self.stoi:
                return self.stoi[w]
        return UNK_ID

    def __getitem__(self, idx: int) -> dict:
        c = self.clips[idx]
        v = c["vision"].float()
        a = c["audio"].float()
        w = c["text"].float()
        has_text = c["has_text"].bool()
        tick_texts = c["tick_texts"]
        T = v.shape[0]

        # Crop if longer than max_ticks
        if T > self.max_ticks:
            if self.random_crop:
                start = int(torch.randint(0, T - self.max_ticks + 1, (1,)).item())
            else:
                start = 0
            end = start + self.max_ticks
            v = v[start:end]
            a = a[start:end]
            w = w[start:end]
            has_text = has_text[start:end]
            tick_texts = tick_texts[start:end]
            T = self.max_ticks

        # Apply train-split z-score standardization
        v = (v - self.stats["vision_mean"]) / self.stats["vision_std"]
        a = (a - self.stats["audio_mean"]) / self.stats["audio_std"]
        w_norm = (w - self.stats["text_mean"]) / self.stats["text_std"]
        w = torch.where(has_text.unsqueeze(-1), w_norm, torch.zeros_like(w_norm))

        word_ids = torch.tensor(
            [self._encode_primary_word(t) for t in tick_texts], dtype=torch.long
        )

        return {
            "clip_id": c["clip_id"],
            "vision": v,
            "audio": a,
            "text": w,
            "has_text": has_text,
            "word_ids": word_ids,
            "tick_texts": tick_texts,
            "length": T,
        }


def collate_clips(batch: List[dict]) -> dict:
    B = len(batch)
    max_T = max(item["length"] for item in batch)
    D = batch[0]["vision"].shape[-1]

    vision = torch.zeros(B, max_T, D, dtype=torch.float32)
    audio = torch.zeros(B, max_T, D, dtype=torch.float32)
    text = torch.zeros(B, max_T, D, dtype=torch.float32)
    has_text = torch.zeros(B, max_T, dtype=torch.bool)
    valid_tick = torch.zeros(B, max_T, dtype=torch.bool)
    word_ids = torch.full((B, max_T), PAD_ID, dtype=torch.long)
    tick_texts: List[List[str]] = []
    clip_ids: List[str] = []

    for i, item in enumerate(batch):
        T = item["length"]
        vision[i, :T] = item["vision"]
        audio[i, :T] = item["audio"]
        text[i, :T] = item["text"]
        has_text[i, :T] = item["has_text"]
        valid_tick[i, :T] = True
        word_ids[i, :T] = item["word_ids"]
        tick_texts.append(item["tick_texts"])
        clip_ids.append(item["clip_id"])

    return {
        "clip_ids": clip_ids,
        "vision": vision,
        "audio": audio,
        "text": text,
        "has_text": has_text,
        "valid_tick": valid_tick,
        "word_ids": word_ids,
        "tick_texts": tick_texts,
    }
