"""Frozen purely-unimodal encoders for Mimir.

STRICT SCIENTIFIC CONSTRAINT:
All three modality encoders are purely unimodal (no CLIP, SigLIP, CLAP, etc.):
  - Vision: facebook/dinov2-with-registers-base (768-d)
  - Audio:  microsoft/wavlm-base-plus (768-d)
  - Text:   roberta-base (768-d)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    Wav2Vec2FeatureExtractor,
)


VISION_MODEL_ID = "facebook/dinov2-with-registers-base"
AUDIO_MODEL_ID = "microsoft/wavlm-base-plus"
TEXT_MODEL_ID = "roberta-base"
LATENT_DIM = 768
AUDIO_SAMPLE_RATE = 16000


@dataclass
class EncoderBundle:
    vision_model: nn.Module
    vision_processor: AutoImageProcessor
    audio_model: nn.Module
    audio_processor: Wav2Vec2FeatureExtractor
    text_model: nn.Module
    text_tokenizer: AutoTokenizer
    device: torch.device


def load_unimodal_encoders(device: str | torch.device = "cuda") -> EncoderBundle:
    """Load all three frozen purely-unimodal encoders onto `device`."""
    dev = torch.device(device)

    vision_processor = AutoImageProcessor.from_pretrained(VISION_MODEL_ID)
    vision_model = AutoModel.from_pretrained(
        VISION_MODEL_ID, torch_dtype=torch.float16
    ).to(dev)
    vision_model.eval()
    for p in vision_model.parameters():
        p.requires_grad_(False)

    audio_processor = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL_ID)
    audio_model = AutoModel.from_pretrained(
        AUDIO_MODEL_ID, torch_dtype=torch.float16
    ).to(dev)
    audio_model.eval()
    for p in audio_model.parameters():
        p.requires_grad_(False)

    text_tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_ID)
    text_model = AutoModel.from_pretrained(
        TEXT_MODEL_ID, torch_dtype=torch.float16
    ).to(dev)
    text_model.eval()
    for p in text_model.parameters():
        p.requires_grad_(False)

    return EncoderBundle(
        vision_model=vision_model,
        vision_processor=vision_processor,
        audio_model=audio_model,
        audio_processor=audio_processor,
        text_model=text_model,
        text_tokenizer=text_tokenizer,
        device=dev,
    )


@torch.inference_mode()
def encode_vision_frames(
    bundle: EncoderBundle, frames: Sequence[Image.Image], batch_size: int = 32
) -> torch.Tensor:
    """Encode a list of PIL frames into [T, 768] float32 DINOv2 embeddings.

    Uses the CLS token (index 0) from facebook/dinov2-with-registers-base,
    which captures global scene/object semantics cleanly.
    """
    feats: List[torch.Tensor] = []
    for i in range(0, len(frames), batch_size):
        batch = frames[i : i + batch_size]
        inputs = bundle.vision_processor(images=batch, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(bundle.device, dtype=torch.float16)
        outputs = bundle.vision_model(pixel_values=pixel_values)
        # last_hidden_state: [B, 1 + 4_reg + N_patches, 768]
        cls = outputs.last_hidden_state[:, 0, :]
        feats.append(cls.float().cpu())
    return torch.cat(feats, dim=0)


@torch.inference_mode()
def encode_audio_ticks(
    bundle: EncoderBundle,
    waveform_16k: np.ndarray,
    num_ticks: int,
    tick_sec: float = 0.5,
    sr: int = AUDIO_SAMPLE_RATE,
) -> torch.Tensor:
    """Encode a full clip's 16kHz mono waveform via WavLM and pool within each tick.

    Running WavLM over the full clip (rather than isolated 0.5s slices) preserves
    acoustic continuity while mean-pooling strictly inside each [t, t+tick_sec) window.
    Returns [num_ticks, 768] float32.
    """
    target_len = int(round(num_ticks * tick_sec * sr))
    wav = np.asarray(waveform_16k, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if len(wav) < target_len:
        wav = np.pad(wav, (0, target_len - len(wav)))
    else:
        wav = wav[:target_len]

    inputs = bundle.audio_processor(
        wav, sampling_rate=sr, return_tensors="pt", padding=False
    )
    input_values = inputs["input_values"].to(bundle.device, dtype=torch.float16)
    outputs = bundle.audio_model(input_values=input_values)
    hidden = outputs.last_hidden_state[0].float().cpu()  # [F, 768], ~50 Hz

    total_frames = hidden.shape[0]
    total_dur = num_ticks * tick_sec
    tick_feats = []
    for t in range(num_ticks):
        start_f = int(round((t * tick_sec) / total_dur * total_frames))
        end_f = int(round(((t + 1) * tick_sec) / total_dur * total_frames))
        start_f = max(0, min(start_f, total_frames - 1))
        end_f = max(start_f + 1, min(end_f, total_frames))
        tick_feats.append(hidden[start_f:end_f].mean(dim=0))
    return torch.stack(tick_feats, dim=0)


@torch.inference_mode()
def encode_text_ticks(
    bundle: EncoderBundle,
    tick_texts: Sequence[str],
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode per-tick transcript strings with RoBERTa-base (zero future leakage).

    Returns:
      feats:    [num_ticks, 768] float32 (zeros where tick text is empty)
      has_text: [num_ticks] bool (True where at least one word fell in that tick)
    """
    num_ticks = len(tick_texts)
    feats = torch.zeros(num_ticks, LATENT_DIM, dtype=torch.float32)
    has_text = torch.zeros(num_ticks, dtype=torch.bool)

    active_indices = [i for i, s in enumerate(tick_texts) if s.strip()]
    if not active_indices:
        return feats, has_text

    active_texts = [tick_texts[i].strip() for i in active_indices]
    for i in range(0, len(active_texts), batch_size):
        batch_idx = active_indices[i : i + batch_size]
        batch_txt = active_texts[i : i + batch_size]
        enc = bundle.text_tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(bundle.device)
        attention_mask = enc["attention_mask"].to(bundle.device)
        outputs = bundle.text_model(
            input_ids=input_ids, attention_mask=attention_mask
        )
        hidden = outputs.last_hidden_state.float()  # [B, L, 768]

        # Exclude <s> (pos 0) and </s> / <pad> tokens when mean-pooling
        pool_mask = attention_mask.clone().bool()
        pool_mask[:, 0] = False  # drop CLS / <s>
        lengths = attention_mask.sum(dim=1)
        for b in range(pool_mask.shape[0]):
            eos_pos = int(lengths[b].item()) - 1
            if eos_pos > 0:
                pool_mask[b, eos_pos] = False
            if not pool_mask[b].any():
                pool_mask[b, 0] = True  # fallback to <s>

        mask_f = pool_mask.unsqueeze(-1).float()
        pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = pooled.cpu()
        for j, orig_i in enumerate(batch_idx):
            feats[orig_i] = pooled[j]
            has_text[orig_i] = True

    return feats, has_text
