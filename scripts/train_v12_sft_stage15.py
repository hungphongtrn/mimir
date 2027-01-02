#!/usr/bin/env python3
"""Mimir v12 Stage 1.5 Multimodal Instruction + Affective SFT (4x RTX 3090 DDP).

Builds on MimirV12Live (frozen DINOv2 L12 + WavLM L12, Foveal Resampler v1/v2,
SmolLM2-360M backbone) and trains on strictly real-human TRAIN splits only:
  - omnivideo:   MiG-NJU/OmniVideo-100K (Apache-2.0 real A+V QA; adaptive long-video sampling)
  - meld:        declare-lab/MELD TRAIN split only (never dev/test)
  - mosei:       CMU-MOSEI TRAIN split only if raw AV is staged locally (graceful skip otherwise)
  - ssb_human:   Interhuman/social-signal-bench TRAIN split, label_source == 'human' ONLY
  - text_inst:   optional HuggingFaceTB/smol-smoltalk TRAIN split (both V and A cleanly masked,
                 aux flow skipped on text-only rows) to retain instruction-following fluency.

Sequence format per example:
  [Sensory ticks V_t + A_t] -> [Question / Affective Prompt] -> [Answer <eos>]
LM cross-entropy is computed ONLY on assistant answer tokens; prompt targets are -100.
Optional light vision/audio flow regularization keeps sensory alignment from drifting.

Pre-cached feature mode (optional, backward compatible):
  Run scripts/precache_v12_sft.py first to encode each unique media clip once
  into <cache>/<dataset>/shard_*.pt, then pass --sft-cache-dir <cache>. Cached
  omnivideo/meld/ssb_human rows skip live decode and frozen DINOv2/WavLM
  (load_frozen_encoders=False), while text_inst continues to work unchanged.
  Omit --sft-cache-dir for exact legacy live-decode behavior.

Launch (hanoi 4x RTX 3090, indices 0,1,2,4):
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export TOKENIZERS_PARALLELISM=false
  export PYTHONUNBUFFERED=1
  CUDA_VISIBLE_DEVICES=0,1,2,4 /data/extrahome/miniconda3/envs/JP310/bin/torchrun \
      --nproc_per_node=4 scripts/train_v12_sft_stage15.py \
      --init-ckpt checkpoints/v12_smollm2_360m_wave2_real_cache/step_15000.pt \
      --sft-mix omnivideo:0.55,meld:0.20,ssb_human:0.15,text_inst:0.10 \
      ...
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import tarfile
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
    resolve_resampler_version,
)

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"
DEFAULT_LLM = "HuggingFaceTB/SmolLM2-360M"
OMNIVIDEO_REPO = "MiG-NJU/OmniVideo-100K"
OMNIVIDEO_JSONLS = ("train_oe_70k_formatted.jsonl", "train_mcq_30k_formatted.jsonl")
OMNIVIDEO_PARTS = [f"videos.tar.part_{s}" for s in ("aa", "ab", "ac", "ad", "ae")]
MELD_REPO = "declare-lab/MELD"
SMOLTALK_REPO = "HuggingFaceTB/smol-smoltalk"
SMOLTALK_PARQUETS = [f"data/train-{i:05d}-of-00004.parquet" for i in range(4)]
SSB_REPO = "Interhuman/social-signal-bench"


# ---------------------------------------------------------------------------
# Distributed / logging / generic helpers
# ---------------------------------------------------------------------------
def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def log_main(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def parse_mix(mix_str: str) -> "OrderedDict[str, float]":
    mix: "OrderedDict[str, float]" = OrderedDict()
    for part in (mix_str or "").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid --sft-mix entry (expected name:weight): {part!r}")
        name, w = part.rsplit(":", 1)
        name = name.strip()
        weight = float(w)
        if not name or weight < 0.0:
            raise ValueError(f"Invalid --sft-mix entry: {part!r}")
        mix[name] = weight
    if not mix or sum(v for v in mix.values() if v > 0.0) <= 0.0:
        raise ValueError(f"--sft-mix must contain at least one positive weight: {mix_str!r}")
    return mix


def load_tokenizer(name: str):
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)


def stable_u64(text: str) -> int:
    return int(hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:16], 16)


def is_val_group(key: str, val_frac: float) -> bool:
    if val_frac <= 0.0:
        return False
    return (stable_u64(key) % 100000) < int(val_frac * 100000)


def hf_download(repo_id: str, filename: str, local_dir: Path, repo_type: str = "dataset") -> Path:
    from huggingface_hub import hf_hub_download

    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    last_err = None
    for token in (None, False):
        try:
            kw = {"token": token} if token is not None else {}
            p = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                local_dir=str(local_dir),
                **kw,
            )
            return Path(p)
        except Exception as e:  # auth revoked/401, offline, gated, etc.
            last_err = e
    raise last_err  # type: ignore[misc]


def safe_load_hf_dataset(repo_id: str, config: Optional[str], split: str):
    from datasets import load_dataset

    last_err = None
    for token in (None, False):
        try:
            kw = {"token": token} if token is not None else {}
            if config:
                return load_dataset(repo_id, config, split=split, **kw)
            return load_dataset(repo_id, split=split, **kw)
        except Exception as e:
            last_err = e
    raise last_err  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Model checkpoint loading (auto-detect resampler v1/v2 from metadata)
# ---------------------------------------------------------------------------
def model_config_from_checkpoint(ckpt: dict) -> dict:
    """Full v12/v13/v14 architecture config used to instantiate MimirV12Live.

    Delegates to model_v12_live.resolve_model_config so SFT loading matches the
    eval/probe scripts (metadata + state-dict shape fallback for legacy ckpts).
    """
    cfg = resolve_model_config(ckpt)
    # Normalize to the exact constructor kwarg names.
    return {
        "llm": cfg.get("llm", DEFAULT_LLM),
        "vision_resampler": cfg.get("vision_resampler", "v1"),
        "audio_target_hz": cfg.get("audio_target_hz", 0.0),
        "vision_num_queries": cfg.get("vision_num_queries", 16),
        "vision_pool_mode": cfg.get("vision_pool_mode", "fovea"),
        "delta_flow_target": cfg.get("delta_flow_target", False),
        "flow_horizons": cfg.get("flow_horizons", "1"),
        "v_cut_cos_thresh": cfg.get("v_cut_cos_thresh", 0.50),
        "v_flow_huber_beta": cfg.get("v_flow_huber_beta", 1.0),
        "modality_decoupled_norm": cfg.get("modality_decoupled_norm", False),
        "modality_lora_rank": cfg.get("modality_lora_rank", 0),
        "modality_kv_lora_rank": cfg.get("modality_kv_lora_rank", 0),
        "cross_modal_infonce_weight": cfg.get("cross_modal_infonce_weight", 0.0),
        "pair_swap_weight": cfg.get("pair_swap_weight", 0.0),
        "audio_num_layers": cfg.get("audio_num_layers", 1),
        "audio_ml_target_mode": cfg.get("audio_ml_target_mode", "l12"),
        "audio_ml_sample_layers": cfg.get("audio_ml_sample_layers", 3),
        "audio_ml_recon_weight": cfg.get("audio_ml_recon_weight", 0.0),
        "audio_ml_residual_skip": cfg.get("audio_ml_residual_skip", False),
        "audio_skip_inject_layer": cfg.get("audio_skip_inject_layer", -1),
        "contiguous_text": cfg.get("contiguous_text", False),
        "vision_state_recon": cfg.get("vision_state_recon", False),
        "xmodal_v2a_separate_head": cfg.get("xmodal_v2a_separate_head", False),
        "cross_modal_masked_state": cfg.get("cross_modal_masked_state", False),
        "xmodal_state_weight": cfg.get("xmodal_state_weight", 0.0),
        "xmodal_state_nce_weight": cfg.get("xmodal_state_nce_weight", 0.0),
        "xmodal_state_nce_temp": cfg.get("xmodal_state_nce_temp", 0.07),
        "xmodal_a2v_centered": cfg.get("xmodal_a2v_centered", False),
        "leading_space_text": cfg.get("leading_space_text", False),
    }


def load_v12_model_from_checkpoint(
    init_ckpt: str,
    llm_name: str = DEFAULT_LLM,
    load_frozen_encoders: bool = True,
    grad_checkpoint: bool = False,
    device: Optional[torch.device] = None,
    encoder_dtype: Optional[torch.dtype] = None,
    audio_skip_inject_layer: Optional[int] = None,
    modality_kv_lora_rank: Optional[int] = None,
) -> Tuple[MimirV12Live, dict, dict]:
    """Load MimirV12Live from --init-ckpt, auto-detecting v12/v13/v14 metadata."""
    ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("state", ckpt)
    resampler_version = resolve_resampler_version(ckpt)
    mcfg = model_config_from_checkpoint(ckpt)
    model = MimirV12Live(
        hf_model_name=llm_name,
        grad_checkpoint=grad_checkpoint,
        load_frozen_encoders=load_frozen_encoders,
        vision_resampler=resampler_version,
        audio_target_hz=mcfg["audio_target_hz"],
        vision_num_queries=mcfg["vision_num_queries"],
        vision_pool_mode=mcfg["vision_pool_mode"],
        modality_decoupled_norm=mcfg["modality_decoupled_norm"],
        modality_lora_rank=mcfg["modality_lora_rank"],
        modality_kv_lora_rank=(
            int(modality_kv_lora_rank)
            if modality_kv_lora_rank is not None
            else int(mcfg.get("modality_kv_lora_rank", 0))
        ),
        cross_modal_infonce_weight=mcfg["cross_modal_infonce_weight"],
        pair_swap_weight=mcfg["pair_swap_weight"],
        delta_flow_target=mcfg["delta_flow_target"],
        flow_horizons=mcfg["flow_horizons"],
        audio_num_layers=mcfg["audio_num_layers"],
        audio_ml_target_mode=mcfg["audio_ml_target_mode"],
        audio_ml_sample_layers=mcfg["audio_ml_sample_layers"],
        audio_ml_recon_weight=mcfg["audio_ml_recon_weight"],
        audio_ml_residual_skip=mcfg["audio_ml_residual_skip"],
        audio_skip_inject_layer=(
            int(audio_skip_inject_layer)
            if audio_skip_inject_layer is not None
            else int(mcfg.get("audio_skip_inject_layer", -1))
        ),
        vision_state_recon=bool(mcfg.get("vision_state_recon", False)),
        xmodal_v2a_separate_head=bool(mcfg.get("xmodal_v2a_separate_head", False)),
        encoder_dtype=(
            encoder_dtype
            if encoder_dtype is not None
            else (torch.float32 if (device is not None and device.type == "cpu") else None)
        ),
    )
    info = load_checkpoint_state_safe(model, state, ckpt_resampler_version=resampler_version)
    info["model_config"] = mcfg
    info["n_sensory"] = int(model.N_SENSORY)
    if device is not None:
        model = model.to(device)
    return model, info, ckpt


# ---------------------------------------------------------------------------
# SFT text-tick packing & strict prompt-token masking (-100)
# ---------------------------------------------------------------------------
def chunk_ids(ids: List[int], k: int) -> List[List[int]]:
    if not ids:
        return []
    return [list(ids[i : i + k]) for i in range(0, len(ids), k)]


def build_sft_text_ticks(
    prompt_ids: List[int],
    answer_ids: List[int],
    eos_id: int,
    max_w_per_tick: int = 16,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Pack prompt + answer into per-tick text chunks and aligned LM target labels.

    Each tick occupies (1 + len(chunk)) text slots: [BOT, w_0, ..., w_{k-1}].
    A label list of the same length gives the target token for each slot (-100 = masked).
    Only assistant answer tokens (and final <eos>) are unmasked; all prompt predictions
    are -100.
    """
    if max_w_per_tick <= 0:
        raise ValueError("max_w_per_tick must be positive")
    prompt_ids = [int(t) for t in prompt_ids]
    answer_ids = [int(t) for t in answer_ids]
    if not answer_ids:
        return [], []
    flat = prompt_ids + answer_ids
    p_len = len(prompt_ids)
    chunks = chunk_ids(flat, max_w_per_tick)
    tick_tokens: List[List[int]] = []
    tick_labels: List[List[int]] = []
    for ci, c in enumerate(chunks):
        L = len(c)
        g0 = ci * max_w_per_tick
        labels = [-100] * (1 + L)
        # Slot 0 = BOT predicts c[0].
        if g0 >= p_len:
            labels[0] = c[0]
        # Slot 1+i = token c[i] predicts c[i+1] within the same tick chunk.
        for i in range(L - 1):
            gidx = g0 + i + 1
            if gidx >= p_len:
                labels[1 + i] = c[i + 1]
        # Last text token slot predicts <eos> only on the final answer chunk.
        if ci == len(chunks) - 1:
            labels[L] = int(eos_id)
        tick_tokens.append(c)
        tick_labels.append(labels)
    return tick_tokens, tick_labels


def build_contiguous_sft_text(
    prompt_ids: List[int],
    answer_ids: List[int],
    eos_id: int,
) -> Tuple[List[int], List[int]]:
    """Flatten prompt+answer into ONE contiguous text stream with exact causal labels.

    Labels are -100 on prompt tokens 0..len(prompt)-2, answer_ids[0] at the last
    prompt token, then answer_ids[1:] + [eos_id] on answer positions.
    """
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    if not a:
        return [], []
    flat = p + a
    labels = [-100] * len(flat)
    start = max(0, len(p) - 1)
    for j in range(start, len(flat) - 1):
        labels[j] = flat[j + 1]
    if start < len(flat):
        labels[-1] = int(eos_id)
    return flat, labels


def fit_sft_example_contiguous(
    prompt_ids: List[int],
    answer_ids: List[int],
    eos_id: int,
    max_seq_len: int = 1024,
    desired_sensory_ticks: int = 20,
    n_sensory: int = 28,
) -> Optional[Tuple[int, List[int], List[int], List[int], List[int]]]:
    """Fit one contiguous-text SFT example: S sensory ticks + one flat text stream.

    Returns (sensory_ticks, flat_ids, flat_labels, prompt_ids, answer_ids) or None.
    """
    if not answer_ids:
        return None
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    desired = max(0, int(desired_sensory_ticks))
    min_s = 0 if desired == 0 else 1
    S = max(min_s, desired)
    while True:
        flat, labels = build_contiguous_sft_text(p, a, eos_id)
        total = S * (n_sensory + 1) + len(flat)
        if flat and total <= max_seq_len:
            return S, flat, labels, p, a
        if S > min_s:
            excess = total - max_seq_len
            dec = max(1, (excess + (n_sensory + 1) - 1) // (n_sensory + 1))
            S = max(min_s, S - dec)
            continue
        excess = total - max_seq_len
        if excess <= 0 and flat:
            return S, flat, labels, p, a
        if len(p) > 16:
            p = p[: max(16, len(p) - max(1, excess // 2))]
        elif len(a) > 1:
            a = a[: max(1, len(a) - max(1, excess // 2))]
        elif len(p) > 1:
            p = p[: max(1, len(p) - max(1, excess // 2))]
        else:
            return None
        if not a:
            return None


def _text_ticks_seq_len(sensory_ticks: int, ticks: List[List[int]], n_sensory: int = 28) -> int:
    # Each tick adds N_SENSORY + 1 (BOT) + len(tick_text_tokens).
    return (sensory_ticks + len(ticks)) * (n_sensory + 1) + sum(len(c) for c in ticks)


def fit_sft_example(
    prompt_ids: List[int],
    answer_ids: List[int],
    eos_id: int,
    max_seq_len: int = 1024,
    desired_sensory_ticks: int = 20,
    n_sensory: int = 28,
    max_w_per_tick: int = 16,
) -> Optional[Tuple[int, List[List[int]], List[List[int]], List[int], List[int]]]:
    """Fit one SFT example into max_seq_len, adaptively reducing media ticks/truncating.

    Returns (sensory_ticks, tick_text_ids, tick_text_label_ids, prompt_ids, answer_ids)
    or None if impossible. For text-only rows pass desired_sensory_ticks=0.
    """
    if not answer_ids:
        return None
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    desired = max(0, int(desired_sensory_ticks))
    min_s = 0 if desired == 0 else 1
    S = max(min_s, desired)
    while True:
        ticks, labels = build_sft_text_ticks(p, a, eos_id, max_w_per_tick)
        total = _text_ticks_seq_len(S, ticks, n_sensory=n_sensory)
        if ticks and total <= max_seq_len:
            return S, ticks, labels, p, a
        if S > min_s:
            excess = total - max_seq_len
            dec = max(1, (excess + (n_sensory + 1) - 1) // (n_sensory + 1))
            S = max(min_s, S - dec)
            continue
        # No media ticks left to trim: truncate tokens (prefer trimming prompt first,
        # then answer tail, always keeping at least one token in each).
        excess = total - max_seq_len
        if excess <= 0 and ticks:
            return S, ticks, labels, p, a
        if len(p) > 16:
            p = p[: max(16, len(p) - max(1, excess // 2))]
        elif len(a) > 1:
            a = a[: max(1, len(a) - max(1, excess // 2))]
        elif len(p) > 1:
            p = p[: max(1, len(p) - max(1, excess // 2))]
        elif len(a) > 1:
            a = a[: max(1, len(a) - max(1, excess // 2))]
        else:
            # Single prompt + single answer token still exceeds max_seq_len (tiny budget).
            return None
        if not a:
            return None


def compute_sft_loss(out: dict, aux_flow_weight: float = 0.1,
                     aux_recon_weight: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """LM loss + optional light flow/recon regularization; aux skipped on text-only rows."""
    l_lm = out["l_lm"]
    has_any_flow = False
    if "has_v" in out:
        hv = out["has_v"]
        has_any_flow = bool(hv.item()) if torch.is_tensor(hv) else bool(hv)
    if not has_any_flow and "has_a" in out:
        ha = out["has_a"]
        has_any_flow = bool(ha.item()) if torch.is_tensor(ha) else bool(ha)
    zero = l_lm.new_zeros(())
    loss = l_lm
    l_aux = zero
    if aux_flow_weight > 0.0 and has_any_flow:
        l_flow = 0.5 * (out["l_v"] + out["l_a"])
        loss = loss + aux_flow_weight * l_flow
        l_aux = l_flow
    if aux_recon_weight > 0.0 and has_any_flow and "l_a_recon" in out:
        l_recon = out["l_a_recon"]
        loss = loss + aux_recon_weight * l_recon
        l_aux = l_aux + l_recon
    return loss, l_aux


# ---------------------------------------------------------------------------
# Media decoding (adaptive temporal sampling for long videos >10s)
# ---------------------------------------------------------------------------
def _media_container(source):
    import av

    if isinstance(source, (bytes, bytearray, memoryview)):
        return av.open(io.BytesIO(bytes(source)))
    return av.open(str(source))


def _video_frame_to_tensor(frame) -> torch.Tensor:
    img = frame.to_ndarray(format="rgb24")
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    if t.shape[-2:] != (224, 224):
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    return t.squeeze(0)


def decode_video_frames_adaptive(video: object, num_ticks: int) -> Optional[torch.Tensor]:
    """Sample num_ticks RGB frames evenly across the FULL clip duration (2 Hz-adapted)."""
    if video is None or num_ticks <= 0:
        return None
    frames_out: List[torch.Tensor] = []
    try:
        with _media_container(video) as container:
            if not container.streams.video:
                return None
            vstream = container.streams.video[0]
            dur = 0.0
            if container.duration:
                dur = float(container.duration) / 1_000_000.0  # PyAV container.duration is in AV_TIME_BASE (us)
            if dur <= 0.0:
                dur = float(getattr(vstream, "duration", 0) or 0) * float(getattr(vstream, "time_base", 1) or 1)
            if dur <= 0.0:
                dur = max(0.5, num_ticks * 0.5)
            centers = [min(max(0.0, dur - 1e-3), (i + 0.5) * dur / float(num_ticks)) for i in range(num_ticks)]
            last_img = None
            for target in centers:
                seek_s = max(0.0, target - 0.75)
                try:
                    container.seek(int(seek_s / float(vstream.time_base or 1)), stream=vstream, backward=True)
                except Exception:
                    pass
                picked = None
                try:
                    for frame in container.decode(vstream):
                        ft = float(frame.time) if frame.time is not None else target
                        if ft + 1e-6 >= target:
                            picked = _video_frame_to_tensor(frame)
                            break
                except Exception:
                    picked = None
                if picked is None:
                    picked = last_img if last_img is not None else torch.zeros(3, 224, 224)
                frames_out.append(picked)
                last_img = picked
    except Exception:
        return None
    if not frames_out:
        return None
    return torch.stack(frames_out, dim=0)


def _decode_full_audio_16k(audio: object) -> Optional[np.ndarray]:
    if audio is None:
        return None
    # Fast path for local .wav files.
    if isinstance(audio, (str, Path)) and str(audio).lower().endswith(".wav"):
        try:
            import soundfile as sf

            arr, sr = sf.read(str(audio), dtype="float32", always_2d=False)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            if sr != 16000:
                t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
                n = max(1, int(round(len(arr) * 16000.0 / float(sr))))
                arr = F.interpolate(t, size=n, mode="linear", align_corners=False).squeeze().numpy()
            return arr.astype(np.float32, copy=False)
        except Exception:
            pass
    try:
        import av

        chunks: List[np.ndarray] = []
        with _media_container(audio) as container:
            if not container.streams.audio:
                return None
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in container.decode(container.streams.audio[0]):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray().reshape(-1)
                    if arr.size:
                        chunks.append(arr.astype(np.float32, copy=False))
            try:
                for rf in resampler.resample(None):
                    arr = rf.to_ndarray().reshape(-1)
                    if arr.size:
                        chunks.append(arr.astype(np.float32, copy=False))
            except Exception:
                pass
        if not chunks:
            return None
        return np.concatenate(chunks).astype(np.float32, copy=False)
    except Exception:
        return None


def decode_audio_adaptive(audio: object, num_ticks: int, duration_hint: float = 0.0) -> Optional[np.ndarray]:
    """Sample num_ticks 0.5s audio chunks evenly across clip duration -> [T*8000] float32."""
    if audio is None or num_ticks <= 0:
        return None
    full = _decode_full_audio_16k(audio)
    if full is None or full.size == 0:
        return None
    dur = float(duration_hint) if duration_hint and duration_hint > 0 else float(full.size) / 16000.0
    dur = max(0.5, dur)
    out = np.zeros(num_ticks * 8000, dtype=np.float32)
    max_start = max(0.0, dur - 0.5)
    for i in range(num_ticks):
        center = (i + 0.5) * dur / float(num_ticks)
        st = min(max(0.0, center - 0.25), max_start) if dur > 0.5 else 0.0
        sidx = int(round(st * 16000.0))
        if sidx >= full.size:
            continue
        chunk = full[sidx : sidx + 8000]
        out[i * 8000 : i * 8000 + chunk.size] = chunk
    return out


def decode_spec_media(spec: dict, num_ticks: int) -> dict:
    """Decode live media for one SFT spec. Returns {frames, wav, has_v, has_a, duration}."""
    if spec.get("text_only"):
        return {"frames": None, "wav": None, "has_v": False, "has_a": False, "duration": 0.0}
    video = spec.get("video_bytes") if spec.get("video_bytes") is not None else spec.get("video_path")
    audio = spec.get("audio_bytes") if spec.get("audio_bytes") is not None else spec.get("audio_path")
    # If only an mp4 is present, use it for both audio and video.
    if audio is None and video is not None and (spec.get("video_is_av", True)):
        audio = video
    if video is None and spec.get("audio_path") is None and spec.get("audio_bytes") is None:
        audio = None
    duration_hint = float(spec.get("duration") or 0.0)
    frames = decode_video_frames_adaptive(video, num_ticks) if video is not None else None
    wav = decode_audio_adaptive(audio, num_ticks, duration_hint=duration_hint) if audio is not None else None
    if spec.get("audio_path") is not None and spec.get("video_path") is not None:
        # Separate audio/video files (e.g. MELD wav + mp4): avoid pulling mp4 audio twice.
        pass
    return {
        "frames": frames,
        "wav": torch.from_numpy(wav) if wav is not None else None,
        "has_v": frames is not None,
        "has_a": wav is not None,
        "duration": duration_hint,
    }


# ---------------------------------------------------------------------------
# SSB strict human-label filter (unit-tested)
# ---------------------------------------------------------------------------
def filter_ssb_human(rows: Iterable[dict]) -> List[dict]:
    """Keep ONLY rows with label_source exactly 'human'; drop all pseudo-labeled rows."""
    out: List[dict] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        src = r.get("label_source")
        if isinstance(src, str) and src == "human":
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Dataset preparation / index builders (TRAIN splits only)
# ---------------------------------------------------------------------------
def prepare_omnivideo(omnivideo_dir: Path, download: bool = True, extract_videos: bool = True) -> bool:
    omnivideo_dir = Path(omnivideo_dir)
    omnivideo_dir.mkdir(parents=True, exist_ok=True)
    if download:
        for fname in OMNIVIDEO_JSONLS:
            if not (omnivideo_dir / fname).exists():
                try:
                    hf_download(OMNIVIDEO_REPO, fname, omnivideo_dir)
                    print(f"[prep] OmniVideo metadata ready: {fname}", flush=True)
                except Exception as e:
                    print(f"[prep] WARN OmniVideo metadata {fname}: {e}", flush=True)
    vids_dir = omnivideo_dir / "videos"
    if extract_videos and (not vids_dir.is_dir() or not any(vids_dir.glob("*.mp4"))):
        parts = [omnivideo_dir / p for p in OMNIVIDEO_PARTS]
        if download and not all(p.exists() for p in parts):
            for p in parts:
                if p.exists():
                    continue
                try:
                    hf_download(OMNIVIDEO_REPO, p.name, omnivideo_dir)
                    print(f"[prep] downloaded {p.name}", flush=True)
                except Exception as e:
                    print(f"[prep] WARN OmniVideo {p.name}: {e}", flush=True)
                    return False
        if all(p.exists() for p in parts):
            tar_path = omnivideo_dir / "videos.tar"
            print(f"[prep] concatenating {len(parts)} OmniVideo tar parts -> {tar_path}", flush=True)
            with open(tar_path, "wb") as out_f:
                for p in parts:
                    with open(p, "rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)
            vids_dir.mkdir(parents=True, exist_ok=True)
            print(f"[prep] extracting OmniVideo mp4s -> {vids_dir}", flush=True)
            with tarfile.open(tar_path, "r:") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    base = os.path.basename(m.name)
                    if not base.lower().endswith(".mp4"):
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    with open(vids_dir / base, "wb") as wf:
                        shutil.copyfileobj(f, wf)
                    f.close()
            try:
                tar_path.unlink()
            except OSError:
                pass
            print(f"[prep] OmniVideo extraction done ({len(list(vids_dir.glob('*.mp4')))} mp4s)", flush=True)
            return True
    return vids_dir.is_dir()


def prepare_meld(meld_dir: Path, download: bool = True) -> bool:
    meld_dir = Path(meld_dir)
    meld_dir.mkdir(parents=True, exist_ok=True)
    csv_hits = list(meld_dir.rglob("train_sent_emo.csv"))
    if csv_hits:
        return True
    if not download:
        return False
    tar_path = meld_dir / "MELD.Raw.tar.gz"
    if not tar_path.exists():
        try:
            hf_download(MELD_REPO, "MELD.Raw.tar.gz", meld_dir)
            print("[prep] downloaded MELD.Raw.tar.gz", flush=True)
        except Exception as e:
            print(f"[prep] WARN MELD download: {e}", flush=True)
            return False
    print("[prep] streaming-extracting MELD TRAIN split only (never dev/test)...", flush=True)
    root = meld_dir.resolve()
    n_extracted = 0
    try:
        with tarfile.open(tar_path, "r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name.replace("\\", "/")
                low = "/" + name.lower()
                if "/dev/" in low or "/test/" in low or "dev_sent_emo" in low or "test_sent_emo" in low:
                    continue
                if ("/train/" not in low) and not name.endswith("train_sent_emo.csv"):
                    continue
                dest = (meld_dir / name).resolve()
                try:
                    dest.relative_to(root)
                except ValueError:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                f = tf.extractfile(m)
                if f is None:
                    continue
                with open(dest, "wb") as wf:
                    shutil.copyfileobj(f, wf)
                f.close()
                n_extracted += 1
                if n_extracted % 500 == 0:
                    print(f"[prep] MELD train files extracted: {n_extracted}", flush=True)
    except Exception as e:
        print(f"[prep] WARN MELD extraction failed: {e}", flush=True)
    print(f"[prep] MELD train extraction done: {n_extracted} files", flush=True)
    return bool(list(meld_dir.rglob("train_sent_emo.csv")))


def prepare_smoltalk(data_root: Path, download: bool = True) -> bool:
    d = Path(data_root) / "smol_smoltalk"
    d.mkdir(parents=True, exist_ok=True)
    if any(d.glob("*.parquet")):
        return True
    if not download:
        return False
    for fname in SMOLTALK_PARQUETS:
        base = os.path.basename(fname)
        if (d / base).exists():
            continue
        try:
            hf_download(SMOLTALK_REPO, fname, d)
            print(f"[prep] smol-smoltalk ready: {base}", flush=True)
        except Exception as e:
            print(f"[prep] WARN smol-smoltalk {base}: {e}", flush=True)
    return any(d.glob("*.parquet"))


def _make_prompt_answer_spec(
    dataset: str,
    clip_id: str,
    question: str,
    answer: str,
    group: str,
    **media,
) -> dict:
    q = str(question or "").strip()
    a = str(answer or "").strip()
    sp = {
        "dataset": dataset,
        "clip_id": str(clip_id),
        "prompt": PROMPT_TEMPLATE.format(question=q),
        "answer": a,
        "group": str(group),
    }
    sp.update(media)
    return sp


def build_omnivideo_specs(omnivideo_dir: Path, auto_download: bool = False) -> Optional[List[dict]]:
    omnivideo_dir = Path(omnivideo_dir)
    if auto_download:
        prepare_omnivideo(omnivideo_dir, download=True, extract_videos=False)
    meta_files: List[Path] = []
    for fname in OMNIVIDEO_JSONLS:
        p = omnivideo_dir / fname
        if p.exists():
            meta_files.append(p)
    if not meta_files:
        # try one level nested
        for fname in OMNIVIDEO_JSONLS:
            hits = list(omnivideo_dir.rglob(fname)) if omnivideo_dir.is_dir() else []
            if hits:
                meta_files.append(hits[0])
                break
    if not meta_files:
        print(f"[data] OmniVideo-100K metadata not found under {omnivideo_dir}; skipping (run --prepare-data or stage train_*_formatted.jsonl + videos/)", flush=True)
        return None
    video_map: Dict[str, Path] = {}
    for sub in (omnivideo_dir / "videos", omnivideo_dir, omnivideo_dir / "OmniVideo-100K" / "videos", omnivideo_dir / "OmniVideo-100K"):
        if sub.is_dir():
            for p in sub.glob("*.mp4"):
                video_map[p.stem] = p
    if not video_map:
        print(f"[data] OmniVideo-100K raw mp4 videos not found under {omnivideo_dir}; skipping (stage videos/ or run --prepare-data)", flush=True)
        return None
    specs: List[dict] = []
    seen_ids = set()
    for mf in meta_files:
        try:
            with open(mf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    vid = str(r.get("video_id") or "")
                    vp = video_map.get(vid)
                    if vp is None:
                        vpath = str(r.get("video_path") or "")
                        stem = Path(vpath).stem if vpath else ""
                        vp = video_map.get(stem)
                    if vp is None:
                        continue
                    q = r.get("question")
                    a = r.get("answer")
                    if q is None or a is None:
                        continue
                    if isinstance(a, (list, dict)):
                        a = json.dumps(a, ensure_ascii=False)
                    qid = str(r.get("question_id") or f"{vid}:{len(specs)}")
                    if qid in seen_ids:
                        continue
                    seen_ids.add(qid)
                    sp = _make_prompt_answer_spec(
                        "omnivideo",
                        f"omnivideo:{qid}",
                        str(q),
                        str(a),
                        vid,
                        video_path=str(vp),
                        audio_path=str(vp),
                        duration=float(r.get("duration") or 0.0),
                    )
                    if len(sp["answer"]) < 1 or len(sp["prompt"]) < 8:
                        continue
                    specs.append(sp)
        except Exception as e:
            print(f"[data] WARN OmniVideo metadata read error {mf}: {e}", flush=True)
    if not specs:
        print("[data] OmniVideo-100K: 0 samples matched staged videos; skipping", flush=True)
        return None
    print(f"[data] OmniVideo-100K: {len(specs)} QA rows over {len({s['group'] for s in specs})} staged videos", flush=True)
    return specs


def build_meld_specs(meld_dir: Path, auto_download: bool = False) -> Optional[List[dict]]:
    meld_dir = Path(meld_dir)
    if auto_download:
        prepare_meld(meld_dir, download=True)
    csv_hits = [p for p in meld_dir.rglob("train_sent_emo.csv") if "/dev/" not in str(p) and "/test/" not in str(p)]
    if not csv_hits:
        print(f"[data] MELD train_sent_emo.csv not found under {meld_dir}; skipping (run --prepare-data)", flush=True)
        return None
    csv_path = csv_hits[0]
    # Build maps of TRAIN files only.
    wav_map: Dict[str, Path] = {}
    mp4_map: Dict[str, Path] = {}
    for p in meld_dir.rglob("*.wav"):
        s = str(p).lower()
        if "/train/" in s or "train_audio" in s:
            if "/dev/" not in s and "/test/" not in s:
                wav_map[p.name] = p
    for p in meld_dir.rglob("*.mp4"):
        s = str(p).lower()
        if "/train/" in s or "train_video" in s:
            if "/dev/" not in s and "/test/" not in s:
                mp4_map[p.name] = p
    if not wav_map and not mp4_map:
        print(f"[data] MELD train audio/video files not found under {meld_dir}; skipping", flush=True)
        return None
    specs: List[dict] = []
    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                did = str(r.get("Dialogue_ID") or r.get("Dialogue_ID ".strip()) or "").strip()
                uid = str(r.get("Utterance_ID") or "").strip()
                utt = str(r.get("Utterance") or "").strip()
                emo = str(r.get("Emotion") or "").strip()
                sen = str(r.get("Sentiment") or "").strip()
                spk = str(r.get("Speaker") or "").strip()
                if not did or not uid or not utt or not emo:
                    continue
                base = f"dia{did}_utt{uid}"
                wav_p = wav_map.get(base + ".wav")
                mp4_p = mp4_map.get(base + ".mp4")
                if wav_p is None and mp4_p is None:
                    continue
                q = (
                    f'The speaker {spk} says: "{utt}". '
                    "Based on their facial expression and vocal tone, what emotion and sentiment are they expressing?"
                )
                a = f"Emotion: {emo}. Sentiment: {sen}."
                sp = _make_prompt_answer_spec(
                    "meld",
                    f"meld:train:{base}",
                    q,
                    a,
                    f"meld_dia{did}",
                    video_path=str(mp4_p) if mp4_p is not None else None,
                    audio_path=str(wav_p) if wav_p is not None else None,
                    duration=0.0,
                )
                specs.append(sp)
    except Exception as e:
        print(f"[data] WARN MELD CSV read error {csv_path}: {e}", flush=True)
        return None
    if not specs:
        print("[data] MELD: 0 usable TRAIN rows with audio/video; skipping", flush=True)
        return None
    print(f"[data] MELD TRAIN (only): {len(specs)} utterances from {len({s['group'] for s in specs})} dialogues", flush=True)
    return specs


def build_mosei_specs(mosei_dir: Path, auto_download: bool = False) -> Optional[List[dict]]:
    """CMU-MOSEI loader: only if a local raw-AV TRAIN manifest/audio/video exists.

    Public HF mirrors checked (2026-12): cairocode/cmu_mosei_wav has audio+text ONLY
    (no video), cairocode/CMU_MOSEI is image emotion classification, and the raw official
    CMU-MOSEI AV release is not hosted as a train split with raw AV on HF. Follow the
    brief: skip gracefully when raw AV is unavailable.
    """
    mosei_dir = Path(mosei_dir)
    if not mosei_dir.is_dir():
        print(f"[data] CMU-MOSEI: raw AV dir {mosei_dir} absent / unavailable on HF (only feature/audio mirrors); skipping gracefully", flush=True)
        return None
    cand_csvs = [p for p in mosei_dir.rglob("*.csv") if "train" in p.name.lower() and "dev" not in p.name.lower() and "test" not in p.name.lower()]
    if not cand_csvs:
        print(f"[data] CMU-MOSEI: no train*.csv raw-AV manifest under {mosei_dir}; skipping gracefully", flush=True)
        return None
    specs: List[dict] = []
    for csv_path in cand_csvs:
        try:
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fields = {c.lower(): c for c in (reader.fieldnames or [])}
                text_col = next((fields[k] for k in ("text", "utterance", "transcript", "sentence") if k in fields), None)
                audio_col = next((fields[k] for k in ("audio_path", "audio", "wav_path", "wav") if k in fields), None)
                video_col = next((fields[k] for k in ("video_path", "video", "mp4_path", "mp4") if k in fields), None)
                sent_col = next((fields[k] for k in ("sentiment", "sentiment_label", "label", "emotion") if k in fields), None)
                if not text_col or not sent_col or (not audio_col and not video_col):
                    continue
                base_dir = csv_path.parent
                for i, r in enumerate(reader):
                    txt = str(r.get(text_col) or "").strip()
                    lab = str(r.get(sent_col) or "").strip()
                    if not txt or not lab:
                        continue
                    aw = str(r.get(audio_col) or "").strip() if audio_col else ""
                    vp = str(r.get(video_col) or "").strip() if video_col else ""
                    ap = Path(aw) if aw and Path(aw).is_absolute() else (base_dir / aw if aw else None)
                    vpp = Path(vp) if vp and Path(vp).is_absolute() else (base_dir / vp if vp else None)
                    if ap is not None and not ap.exists():
                        ap_hit = next(mosei_dir.rglob(Path(aw).name), None)
                        ap = ap_hit
                    if vpp is not None and not vpp.exists():
                        vp_hit = next(mosei_dir.rglob(Path(vp).name), None)
                        vpp = vp_hit
                    if (ap is None or not ap.exists()) and (vpp is None or not vpp.exists()):
                        continue
                    q = f'The speaker says: "{txt}". Based on their facial expression and vocal tone, what sentiment and emotion are they expressing?'
                    specs.append(_make_prompt_answer_spec(
                        "mosei", f"mosei:train:{csv_path.stem}:{i}", q,
                        f"Sentiment: {lab}.",
                        f"mosei:{csv_path.stem}:{i}",
                        video_path=str(vpp) if vpp is not None and vpp.exists() else None,
                        audio_path=str(ap) if ap is not None and ap.exists() else None,
                        duration=0.0,
                    ))
        except Exception:
            continue
    if not specs:
        print(f"[data] CMU-MOSEI: no raw AV train rows resolved under {mosei_dir}; skipping gracefully", flush=True)
        return None
    print(f"[data] CMU-MOSEI TRAIN: {len(specs)} raw-AV rows", flush=True)
    return specs


def _flatten_ssb_answer(val) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (list, tuple)):
        return ", ".join(str(x) for x in val if str(x).strip())
    if isinstance(val, dict):
        return ", ".join(f"{k}: {v}" for k, v in val.items() if v not in (None, "", [], {}))
    return str(val)


class SSBSource:
    """Lazy gated Interhuman/social-signal-bench TRAIN source with strict human filter."""

    def __init__(self, dataset, config: str, val_frac: float):
        self.ds = dataset
        self.config = config
        self.train_ids: List[int] = []
        self.val_ids: List[int] = []
        if "label_source" not in getattr(dataset, "column_names", []):
            raise RuntimeError("SSB schema has no label_source column; cannot guarantee human-only")
        srcs = dataset["label_source"] if len(dataset) > 0 else []
        for i, s in enumerate(srcs):
            if isinstance(s, str) and s == "human":
                key = f"ssb:{config}:{i}"
                if is_val_group(key, val_frac):
                    self.val_ids.append(i)
                else:
                    self.train_ids.append(i)

    def __len__(self):
        return len(self.train_ids)

    def count_val(self):
        return len(self.val_ids)

    def _row_to_spec(self, idx: int) -> Optional[dict]:
        try:
            r = self.ds[idx]
        except Exception:
            return None
        src = r.get("label_source")
        if not (isinstance(src, str) and src == "human"):
            return None  # defense in depth: never emit pseudo-labeled rows
        q = None
        for k in ("prompt", "question", "text", "transcript"):
            if r.get(k):
                q = str(r[k]).strip()
                break
        if not q:
            q = "What social signals, emotional cues, and engagement level is the speaker showing in this clip?"
        ans = ""
        for k in ("answer", "label", "labels", "target", "signals", "engagement"):
            if k in r and r.get(k) not in (None, "", [], {}):
                ans = _flatten_ssb_answer(r.get(k))
                if ans:
                    break
        if not ans:
            return None
        video_bytes = None
        audio_bytes = None
        for k in ("video", "audio"):
            v = r.get(k)
            if v is None:
                continue
            raw = None
            if isinstance(v, dict):
                raw = v.get("bytes")
            elif isinstance(v, (bytes, bytearray, memoryview)):
                raw = bytes(v)
            if raw is not None:
                if k == "video":
                    video_bytes = raw
                else:
                    audio_bytes = raw
        if video_bytes is None and audio_bytes is None:
            return None
        return _make_prompt_answer_spec(
            "ssb_human",
            f"ssb_human:{self.config}:{idx}",
            q,
            ans,
            f"ssb:{self.config}:{idx}",
            video_bytes=video_bytes,
            audio_bytes=audio_bytes,
            video_is_av=(video_bytes is not None and audio_bytes is None),
            duration=0.0,
        )


def build_ssb_source(val_frac: float) -> Optional[SSBSource]:
    """Try TRAIN split of SSB; graceful skip on gated/401/unavailable."""
    for config in ("video", "audio"):
        try:
            ds = safe_load_hf_dataset(SSB_REPO, config, "train")
            src = SSBSource(ds, config, val_frac)
            if len(src) > 0:
                print(f"[data] SSB {config} TRAIN human-only: {len(src)} train rows (pseudo-labeled dropped)", flush=True)
                return src
            print(f"[data] SSB {config}: no human-labeled rows; skipping", flush=True)
        except Exception as e:
            msg = str(e).replace("\n", " ")[:240]
            print(f"[data] SSB {config} unavailable/gated ({type(e).__name__}: {msg}); skipping gracefully", flush=True)
    return None


def _smoltalk_row_to_pair(messages) -> Optional[Tuple[str, str]]:
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except Exception:
            return None
    if not isinstance(messages, list) or not messages:
        return None
    last_asst = None
    for i, m in enumerate(messages):
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "assistant" and str(m.get("content", "")).strip():
            last_asst = i
    if last_asst is None:
        return None
    last_user = None
    for i in range(last_asst - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "user" and str(m.get("content", "")).strip():
            last_user = i
            break
    if last_user is None:
        return None
    sys_txt = ""
    for m in messages[:last_user]:
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "system" and str(m.get("content", "")).strip():
            sys_txt = str(m["content"]).strip()
    q = str(messages[last_user]["content"]).strip()
    if sys_txt:
        q = f"{sys_txt}\n{q}"
    a = str(messages[last_asst]["content"]).strip()
    if not q or not a:
        return None
    return q, a


def build_text_inst_specs(data_root: Path, auto_download: bool = False, max_samples: int = 100000) -> Optional[List[dict]]:
    """Load smol-smoltalk TRAIN split -> text-only instruction specs (both V+A masked)."""
    d = Path(data_root) / "smol_smoltalk"
    pairs: List[Tuple[str, str, str]] = []
    parquets = sorted(d.glob("*.parquet")) if d.is_dir() else []
    if not parquets and auto_download:
        prepare_smoltalk(data_root, download=True)
        parquets = sorted(d.glob("*.parquet")) if d.is_dir() else []
    if parquets:
        try:
            import pyarrow.parquet as pq

            per_file = max(1, int(max_samples // max(1, len(parquets))))
            global_row = 0
            for fi, p in enumerate(parquets):
                kept = 0
                row_base = 0
                pf = pq.ParquetFile(str(p))
                for batch in pf.iter_batches(batch_size=1024, columns=["messages"]):
                    col = batch.column(0)
                    for ri in range(batch.num_rows):
                        gidx = row_base + ri
                        try:
                            msgs = col[ri].as_py()
                        except Exception:
                            continue
                        pair = _smoltalk_row_to_pair(msgs)
                        if pair is None:
                            continue
                        q, a = pair
                        pairs.append((q, a, f"text_inst:{fi}:{gidx}"))
                        kept += 1
                        if kept >= per_file:
                            break
                    row_base += int(batch.num_rows)
                    if kept >= per_file:
                        break
                global_row += row_base
                if len(pairs) >= max_samples:
                    break
        except Exception as e:
            print(f"[data] WARN smol-smoltalk parquet read error: {e}", flush=True)
    if not pairs:
        try:
            ds = safe_load_hf_dataset(SMOLTALK_REPO, None, "train")
            cols = ds.column_names if hasattr(ds, "column_names") else []
            if "messages" not in cols:
                raise RuntimeError(f"smol-smoltalk train has no 'messages' column (cols={cols[:8]})")
            n = min(len(ds), int(max_samples))
            for i in range(n):
                pair = _smoltalk_row_to_pair(ds[i].get("messages"))
                if pair is None:
                    continue
                q, a = pair
                pairs.append((q, a, f"text_inst:hf:{i}"))
        except Exception as e:
            msg = str(e).replace("\n", " ")[:240]
            print(f"[data] smol-smoltalk train unavailable ({type(e).__name__}: {msg}); skipping text_inst gracefully", flush=True)
            return None
    if not pairs:
        print("[data] smol-smoltalk train produced 0 usable pairs; skipping text_inst", flush=True)
        return None
    specs = []
    for q, a, cid in pairs:
        sp = _make_prompt_answer_spec("text_inst", cid, q, a, cid, text_only=True)
        specs.append(sp)
    print(f"[data] smol-smoltalk TRAIN text-only instructions: {len(specs)} pairs", flush=True)
    return specs


# ---------------------------------------------------------------------------
# Mixture dataset (live raw media OR cached features)
# ---------------------------------------------------------------------------
class ListSftSource:
    def __init__(self, name: str, items: List[dict], val_frac: float):
        self.name = name
        self.train_items: List[dict] = []
        self.val_items: List[dict] = []
        for sp in items:
            key = sp.get("group") or sp.get("clip_id") or ""
            if is_val_group(str(name) + ":" + str(key), val_frac):
                self.val_items.append(sp)
            else:
                self.train_items.append(sp)

    def __len__(self):
        return len(self.train_items)

    def count_val(self):
        return len(self.val_items)

    def sample(self, rng: random.Random, split: str) -> Optional[dict]:
        pool = self.val_items if split == "val" else self.train_items
        if not pool:
            return None
        return pool[rng.randrange(len(pool))]


class CachedSftSource:
    """Source reading pre-extracted SFT cache shards <cache_dir>/<name>/shard_*.pt.

    Supports both legacy one-QA-per-clip shards and the precache_v12_sft.py
    format where one clip entry carries deduplicated media features plus a
    `qas` list sharing those features. Validation splits use the same
    dataset:group hash as ListSftSource and exclude val groups from train.
    """

    def __init__(self, name: str, cache_dir: Path, val_frac: float, max_val_clips: int = 128,
                 expected_audio_num_layers: Optional[int] = None,
                 expected_audio_tokens_per_tick: Optional[int] = None):
        self.name = name
        self.cache_dir = Path(cache_dir) / name
        self.val_frac = float(val_frac)
        self.max_val_clips = int(max_val_clips)
        self._observed_audio_layers: set = set()
        self._observed_audio_tokens_per_tick: set = set()
        self._shard_audio_meta: Dict[str, dict] = {}
        self.shard_paths = sorted(str(p) for p in self.cache_dir.glob("shard_*.pt")) if self.cache_dir.is_dir() else []
        self.shard_counts: List[Tuple[str, int]] = []
        self.train_shards: List[Tuple[str, int]] = []
        self.n_train_examples = 0
        self.val_clips: List[dict] = []
        self._shard_refs: Dict[str, List[Tuple[int, int]]] = {}
        self._shard_train_counts: List[int] = []
        self._cache: "OrderedDict[str, dict]" = OrderedDict()
        self._max_open = 4
        for p in self.shard_paths:
            try:
                try:
                    obj = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
                except Exception:
                    obj = torch.load(p, map_location="cpu", weights_only=False)
                clips = obj.get("clips") or []
            except Exception:
                continue
            if not clips:
                continue
            meta_l = obj.get("audio_num_layers")
            meta_tpt = obj.get("audio_tokens_per_tick")
            self._shard_audio_meta[p] = {
                "version": int(obj.get("version", 1) or 1),
                "audio_num_layers": int(meta_l) if meta_l is not None else None,
                "audio_target_hz": float(obj["audio_target_hz"]) if obj.get("audio_target_hz") is not None else None,
                "audio_tokens_per_tick": int(meta_tpt) if meta_tpt is not None else None,
            }
            if meta_l is not None:
                self._observed_audio_layers.add(int(meta_l))
            if meta_tpt is not None:
                self._observed_audio_tokens_per_tick.add(int(meta_tpt))
            for clip in clips:
                af = clip.get("a_feats") if isinstance(clip, dict) else None
                if not (torch.is_tensor(af) and af.numel() > 0):
                    continue
                if af.ndim == 3:
                    obs_l = int(af.shape[1])
                elif af.ndim == 2:
                    obs_l = 1
                else:
                    continue
                self._observed_audio_layers.add(obs_l)
                vp = clip.get("v_patches")
                if torch.is_tensor(vp) and int(vp.shape[0]) > 0:
                    n_ticks = int(vp.shape[0])
                    if int(af.shape[0]) % n_ticks == 0:
                        self._observed_audio_tokens_per_tick.add(int(af.shape[0]) // n_ticks)
            n_examples = 0
            n_train_here = 0
            refs: List[Tuple[int, int]] = []
            for ci, clip in enumerate(clips):
                qas = clip.get("qas")
                if isinstance(qas, list) and qas:
                    for qi, qa in enumerate(qas):
                        if not isinstance(qa, dict):
                            continue
                        refs.append((ci, qi))
                        n_examples += 1
                        merged = dict(clip)
                        merged.pop("qas", None)
                        merged.update(qa)
                        if self._is_val_qa(merged):
                            if len(self.val_clips) < self.max_val_clips:
                                self.val_clips.append(merged)
                        else:
                            self.n_train_examples += 1
                            n_train_here += 1
                else:
                    refs.append((ci, -1))
                    n_examples += 1
                    if self._is_val_qa(clip):
                        if len(self.val_clips) < self.max_val_clips:
                            self.val_clips.append(clip)
                    else:
                        self.n_train_examples += 1
                        n_train_here += 1
            if not refs:
                continue
            self._shard_refs[p] = refs
            self._shard_train_counts.append(n_train_here)
            self.shard_counts.append((p, n_examples))
            self.train_shards.append((p, n_examples))
        if expected_audio_num_layers is not None or expected_audio_tokens_per_tick is not None:
            self.validate_audio_contract(
                int(expected_audio_num_layers if expected_audio_num_layers is not None else 1),
                int(expected_audio_tokens_per_tick if expected_audio_tokens_per_tick is not None else 24),
            )

    def validate_audio_contract(self, expected_audio_num_layers: int,
                                expected_audio_tokens_per_tick: int) -> None:
        """Fail loudly if cache audio layer/rate metadata/tensors mismatch the model."""
        exp_l = int(expected_audio_num_layers)
        exp_tpt = int(expected_audio_tokens_per_tick)
        obs_l = sorted(self._observed_audio_layers)
        obs_tpt = sorted(self._observed_audio_tokens_per_tick)
        if obs_l and any(x != exp_l for x in obs_l):
            raise ValueError(
                f"SFT cache '{self.name}' under {self.cache_dir} has audio_num_layers={obs_l} "
                f"but loaded checkpoint expects audio_num_layers={exp_l}. Rebuild the cache with "
                f"scripts/precache_v12_sft.py --audio-num-layers {exp_l} "
                f"(and matching --audio-target-hz)."
            )
        if obs_tpt and any(x != exp_tpt for x in obs_tpt):
            raise ValueError(
                f"SFT cache '{self.name}' under {self.cache_dir} has audio_tokens_per_tick={obs_tpt} "
                f"but loaded checkpoint expects audio_tokens_per_tick={exp_tpt}. Rebuild the cache with "
                f"scripts/precache_v12_sft.py --audio-target-hz {exp_tpt * 2.0} "
                f"and matching --audio-num-layers {exp_l}."
            )

    def _qa_key(self, qa: dict) -> str:
        return str(qa.get("group") or qa.get("clip_id") or "")

    def _is_val_qa(self, qa: dict) -> bool:
        if self.val_frac <= 0.0:
            return False
        return is_val_group(f"{self.name}:{self._qa_key(qa)}", self.val_frac)

    def __len__(self):
        return self.n_train_examples

    def count_val(self):
        return len(self.val_clips)

    def _load_shard(self, path: str) -> dict:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        while len(self._cache) >= self._max_open:
            self._cache.popitem(last=False)
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        self._cache[path] = obj
        return obj

    def normalize_clip(self, clip: dict, suffix: str = "") -> Optional[dict]:
        out = dict(clip)
        out.pop("qas", None)
        out.setdefault("dataset", self.name)
        out.setdefault("clip_id", f"{self.name}:{suffix}:{len(out)}")
        raw_prompt = out.get("prompt")
        raw_question = out.get("question")
        a = out.get("answer")
        if a is None:
            a = out.get("response")
        if (raw_prompt is None and raw_question is None) or a is None:
            # Pretrain-only cache clip has no QA -> skip.
            return None
        if isinstance(a, (list, dict)):
            a = json.dumps(a, ensure_ascii=False)
        if raw_prompt is not None:
            p = str(raw_prompt)
            # precache_v12_sft.py stores the already-formatted prompt; legacy
            # caches stored a raw question/prompt and expect formatting here.
            if p.startswith("Question: ") and p.endswith("\nAnswer:"):
                out["prompt"] = p
            else:
                out["prompt"] = PROMPT_TEMPLATE.format(question=p.strip())
        else:
            out["prompt"] = PROMPT_TEMPLATE.format(question=str(raw_question).strip())
        out["answer"] = str(a).strip()
        if not out["answer"]:
            return None
        out["text_only"] = bool(out.get("text_only", False))
        return out

    def _pick_train_shard(self, rng: random.Random) -> Optional[str]:
        total = sum(self._shard_train_counts)
        if total <= 0 or not self.train_shards:
            return None
        u = rng.randrange(total)
        acc = 0
        for (p, _), w in zip(self.train_shards, self._shard_train_counts):
            acc += w
            if u < acc:
                return p
        return self.train_shards[-1][0]

    def sample(self, rng: random.Random, split: str) -> Optional[dict]:
        if split == "val":
            if not self.val_clips:
                return None
            clip = self.val_clips[rng.randrange(len(self.val_clips))]
            return self.normalize_clip(clip, "val")
        if not self.train_shards or self.n_train_examples <= 0:
            return None
        for _ in range(64):
            p = self._pick_train_shard(rng)
            refs = self._shard_refs.get(p or "")
            if not refs:
                continue
            ci, qi = refs[rng.randrange(len(refs))]
            try:
                clips = self._load_shard(p).get("clips") or []
                if ci < 0 or ci >= len(clips):
                    continue
                clip = clips[ci]
            except Exception:
                continue
            merged = dict(clip)
            qas = merged.pop("qas", None)
            if qi >= 0:
                if not isinstance(qas, list) or qi >= len(qas) or not isinstance(qas[qi], dict):
                    continue
                merged.update(qas[qi])
            # Zero-overlap with val: never train on a QA whose group is in val.
            if self._is_val_qa(merged):
                continue
            norm = self.normalize_clip(merged, "train")
            if norm is not None:
                return norm
        return None


def _select_cached_features(vp, af, S: int, audio_num_layers: Optional[int] = None,
                            audio_tokens_per_tick: Optional[int] = None):
    """Select S ticks from cached features; supports legacy 2D and v14 3D audio."""
    if S <= 0:
        return None, None
    if vp is None and af is None:
        return None, None
    tpt = 24
    if af is not None:
        if not torch.is_tensor(af):
            raise ValueError(f"a_feats must be a tensor, got {type(af).__name__}")
        if af.ndim == 3:
            obs_l = int(af.shape[1])
            tpt = int(audio_tokens_per_tick if audio_tokens_per_tick is not None else 6)
            if audio_num_layers is not None and obs_l != int(audio_num_layers):
                raise ValueError(
                    f"Cached a_feats has audio_num_layers={obs_l} but expected {int(audio_num_layers)}"
                )
        elif af.ndim == 2:
            obs_l = 1
            tpt = int(audio_tokens_per_tick if audio_tokens_per_tick is not None else 24)
            if audio_num_layers is not None and int(audio_num_layers) != 1:
                raise ValueError(
                    f"Cached a_feats is legacy 2D (audio_num_layers=1) but expected {int(audio_num_layers)}"
                )
        else:
            raise ValueError(f"Unsupported cached a_feats shape {tuple(af.shape)}; expected [F,768] or [F,L,768]")
        if tpt < 1:
            raise ValueError(f"audio_tokens_per_tick must be >= 1, got {tpt}")
    t_vp = int(vp.shape[0]) if vp is not None else 0
    t_af = int(af.shape[0]) // tpt if af is not None else 0
    T = max(t_vp, t_af)
    if T <= 0:
        return None, None
    if S >= T:
        idxs = [min(T - 1, i) for i in range(S)]
    elif S == 1:
        idxs = [T // 2]
    else:
        idxs = sorted({int(round(k * (T - 1) / float(S - 1))) for k in range(S)})
        while len(idxs) < S:
            idxs.append(idxs[-1])
        idxs = idxs[:S]
    vp_s = vp[idxs].contiguous() if vp is not None else None
    if af is not None:
        parts = []
        for i in idxs:
            i = min(i, max(0, t_af - 1))
            parts.append(af[i * tpt : (i + 1) * tpt])
        af_s = torch.cat(parts, dim=0).contiguous() if parts else None
    else:
        af_s = None
    return vp_s, af_s


class SftMixedDataset(Dataset):
    def __init__(
        self,
        sources: Dict[str, object],
        weights: Dict[str, float],
        tok,
        *,
        split: str = "train",
        num_ticks: int = 20,
        max_seq_len: int = 1024,
        max_w_per_tick: int = 16,
        length: int = 1000000,
        rank: int = 0,
        cache_mode: bool = False,
        n_sensory: Optional[int] = None,
        audio_num_layers: int = 1,
        audio_tokens_per_tick: int = 24,
        contiguous_text: bool = False,
    ):
        self.sources = {k: v for k, v in sources.items() if weights.get(k, 0.0) > 0.0}
        self.weights = {k: float(weights[k]) for k in self.sources}
        self.tok = tok
        self.split = split
        self.num_ticks = int(num_ticks)
        self.max_seq_len = int(max_seq_len)
        self.max_w_per_tick = int(max_w_per_tick)
        self.length = int(length)
        self.rank = int(rank)
        self.cache_mode = bool(cache_mode)
        self.n_sensory = int(n_sensory if n_sensory is not None else MimirV12Live.N_SENSORY)
        self.audio_num_layers = int(audio_num_layers)
        self.audio_tokens_per_tick = int(audio_tokens_per_tick)
        self.contiguous_text = bool(contiguous_text)
        if not self.sources:
            raise ValueError("SftMixedDataset has no available sources")
        self.names = list(self.sources.keys())
        self.cum_w: List[float] = []
        acc = 0.0
        for k in self.names:
            acc += self.weights[k]
            self.cum_w.append(acc)
        self.total_w = acc
        # deterministic val list for exact reproducible eval
        self._val_flat: Optional[List[Tuple[str, dict]]] = None

    def __len__(self):
        return self.length

    def _source_name(self, rng: random.Random) -> str:
        u = rng.random() * self.total_w
        for k, cw in zip(self.names, self.cum_w):
            if u <= cw:
                return k
        return self.names[-1]

    def _build_val_flat(self) -> List[Tuple[str, dict]]:
        flat: List[Tuple[str, dict]] = []
        for name, src in self.sources.items():
            if isinstance(src, ListSftSource):
                for sp in src.val_items:
                    flat.append((name, sp))
            elif isinstance(src, SSBSource):
                for idx in src.val_ids:
                    sp = src._row_to_spec(idx)
                    if sp is not None:
                        flat.append((name, sp))
            elif isinstance(src, CachedSftSource):
                for ci, clip in enumerate(src.val_clips):
                    norm = src.normalize_clip(clip, f"val{ci}")
                    if norm is not None:
                        flat.append((name, norm))
        return flat

    def __getitem__(self, idx: int):
        rng = random.Random(
            (int(idx) + 1) * 1000003
            + self.rank * 7919
            + os.getpid() * 9176
            + (int(time.time() * 1000) & 0xFFFFF if self.split == "train" else 0)
        )
        if self.split == "val":
            if self._val_flat is None:
                self._val_flat = self._build_val_flat()
            if not self._val_flat:
                raise RuntimeError("No validation examples available")
            name, sp = self._val_flat[int(idx) % len(self._val_flat)]
            ex = self._make_example(name, sp)
            if ex is None:
                # fallback try next deterministic index
                for off in range(1, min(8, len(self._val_flat))):
                    name2, sp2 = self._val_flat[(int(idx) + off) % len(self._val_flat)]
                    ex = self._make_example(name2, sp2)
                    if ex is not None:
                        return ex
                raise RuntimeError("Failed to build validation example")
            return ex

        last_err = None
        for _ in range(8):
            name = self._source_name(rng)
            src = self.sources[name]
            try:
                if isinstance(src, ListSftSource):
                    sp = src.sample(rng, "train")
                elif isinstance(src, SSBSource):
                    if not src.train_ids:
                        sp = None
                    else:
                        idx_row = src.train_ids[rng.randrange(len(src.train_ids))]
                        sp = src._row_to_spec(idx_row)
                elif isinstance(src, CachedSftSource):
                    sp = src.sample(rng, "train")
                else:
                    sp = None
            except Exception as e:
                last_err = e
                sp = None
            if sp is None:
                continue
            try:
                ex = self._make_example(name, sp)
            except Exception as e:
                last_err = e
                ex = None
            if ex is not None:
                ex["dataset"] = name
                return ex
        raise RuntimeError(f"Failed to sample a valid SFT example after 8 tries: {last_err}")

    def _make_example(self, name: str, sp: dict) -> Optional[dict]:
        prompt = sp.get("prompt")
        answer = sp.get("answer")
        if prompt is None or answer is None:
            return None
        pids = self.tok.encode(str(prompt), add_special_tokens=False)
        aids = self.tok.encode(str(answer), add_special_tokens=False)
        if not aids:
            return None
        text_only = bool(sp.get("text_only", False)) or (name == "text_inst")
        desired = 0 if text_only else self.num_ticks
        contig_labels = None
        if self.contiguous_text:
            fitted_c = fit_sft_example_contiguous(
                pids, aids, self.tok.eos_token_id,
                max_seq_len=self.max_seq_len,
                desired_sensory_ticks=desired,
                n_sensory=self.n_sensory,
            )
            if fitted_c is None:
                return None
            S, flat_ids, flat_labels, p_used, a_used = fitted_c
            text_tokens = [flat_ids]
            text_labels = [flat_labels]
            contig_labels = list(flat_labels)
        else:
            fitted = fit_sft_example(
                pids, aids, self.tok.eos_token_id,
                max_seq_len=self.max_seq_len,
                desired_sensory_ticks=desired,
                n_sensory=self.n_sensory,
                max_w_per_tick=self.max_w_per_tick,
            )
            if fitted is None:
                return None
            S, text_tokens, text_labels, p_used, a_used = fitted
        if self.cache_mode and not text_only:
            vp = sp.get("v_patches")
            af = sp.get("a_feats")
            vp_s, af_s = _select_cached_features(
                vp, af, S,
                audio_num_layers=self.audio_num_layers,
                audio_tokens_per_tick=self.audio_tokens_per_tick,
            )
            frames = None
            wav = None
            drop_v = vp_s is None
            drop_a = af_s is None
            if drop_v and drop_a:
                return None
        else:
            media = decode_spec_media(sp, S)
            frames = media["frames"]
            wav = media["wav"]
            vp_s, af_s = None, None
            if text_only:
                drop_v = True
                drop_a = True
            else:
                drop_v = frames is None
                drop_a = wav is None
                if drop_v and drop_a:
                    return None
        total_ticks = S + len(text_tokens)
        tick_text_ids = [[] for _ in range(S)] + text_tokens
        tick_labels = [[-100] for _ in range(S)] + text_labels
        return {
            "dataset": name,
            "clip_id": str(sp.get("clip_id", "")),
            "frames": frames,
            "wav": wav,
            "v_patches": vp_s,
            "a_feats": af_s,
            "ticks_per_clip": total_ticks,
            "sensory_ticks": S,
            "tick_text_ids": tick_text_ids,
            "tick_text_label_ids": tick_labels,
            "contiguous_text_label_ids": contig_labels,
            "drop_v": bool(drop_v),
            "drop_a": bool(drop_a),
            "text_only": bool(total_ticks > 0 and S == 0),
            "audio_num_layers": self.audio_num_layers,
            "audio_tokens_per_tick": self.audio_tokens_per_tick,
            "n_answer_tokens": len(a_used),
            "n_prompt_tokens": len(p_used),
        }


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------
def _collate_common(batch: List[dict]) -> dict:
    B = len(batch)
    max_sens = max(int(b.get("sensory_ticks", 0)) for b in batch)
    return {
        "B": B,
        "max_sens": max_sens,
        "ticks_per_clip": [int(b["ticks_per_clip"]) for b in batch],
        "sensory_ticks": [int(b["sensory_ticks"]) for b in batch],
        "tick_text_ids": [b["tick_text_ids"] for b in batch],
        "tick_text_label_ids": [b["tick_text_label_ids"] for b in batch],
        "contiguous_text_label_ids": [b.get("contiguous_text_label_ids") for b in batch],
        "drop_v_mask": torch.tensor([bool(b["drop_v"]) for b in batch], dtype=torch.bool),
        "drop_a_mask": torch.tensor([bool(b["drop_a"]) for b in batch], dtype=torch.bool),
        "skip_aux_flow": torch.tensor([bool(b.get("skip_aux_flow", False)) for b in batch], dtype=torch.bool),
        "datasets": [b.get("dataset", "") for b in batch],
        "text_only": torch.tensor([bool(b.get("text_only", False)) for b in batch], dtype=torch.bool),
        "n_answer_tokens": int(sum(int(b.get("n_answer_tokens", 0)) for b in batch)),
    }


def collate_sft_live(batch: List[dict]) -> dict:
    out = _collate_common(batch)
    B = out["B"]
    max_sens = out["max_sens"]
    max_wav = max_sens * 8000
    wavs = torch.zeros(B, max_wav, dtype=torch.float32)
    frames_list: List[Optional[torch.Tensor]] = []
    for i, b in enumerate(batch):
        w = b.get("wav")
        if w is not None and torch.is_tensor(w) and w.numel() > 0 and max_wav > 0:
            n = min(int(w.shape[0]), max_wav)
            wavs[i, :n] = w[:n].float()
        fr = b.get("frames")
        frames_list.append(fr if (fr is not None and torch.is_tensor(fr) and fr.numel() > 0) else None)
    out["frames_list"] = frames_list
    out["wavs"] = wavs
    return out


def collate_sft_cache(batch: List[dict]) -> dict:
    """Collate cached SFT examples for both legacy 2D and v14 3D audio features."""
    out = _collate_common(batch)
    B = out["B"]
    max_sens = out["max_sens"]
    layers_seen: List[int] = []
    tpts_seen: List[int] = []
    for b in batch:
        af = b.get("a_feats")
        if af is not None and torch.is_tensor(af) and af.numel() > 0:
            if af.ndim == 3:
                layers_seen.append(int(af.shape[1]))
                tpt = b.get("audio_tokens_per_tick")
                if tpt is None:
                    s_ticks = int(b.get("sensory_ticks", 0))
                    tpt = int(af.shape[0]) // s_ticks if s_ticks > 0 and int(af.shape[0]) % s_ticks == 0 else 6
                tpts_seen.append(int(tpt))
            elif af.ndim == 2:
                layers_seen.append(1)
                tpts_seen.append(24)
            else:
                raise ValueError(f"Unsupported a_feats shape in batch: {tuple(af.shape)}")
        else:
            if b.get("audio_num_layers") is not None:
                layers_seen.append(int(b["audio_num_layers"]))
            if b.get("audio_tokens_per_tick") is not None:
                tpts_seen.append(int(b["audio_tokens_per_tick"]))
    if layers_seen and len(set(layers_seen)) != 1:
        raise ValueError(f"Mixed audio_num_layers in SFT batch: {sorted(set(layers_seen))}")
    L = int(layers_seen[0]) if layers_seen else 1
    if L > 1:
        if tpts_seen and len(set(tpts_seen)) != 1:
            raise ValueError(f"Mixed audio_tokens_per_tick in SFT batch: {sorted(set(tpts_seen))}")
        tpt = int(tpts_seen[0]) if tpts_seen else 6
        max_wav = max_sens * tpt
        a_ml13 = torch.zeros(B, max_wav, L, 768, dtype=torch.float16)
        for i, b in enumerate(batch):
            af = b.get("a_feats")
            if af is not None and torch.is_tensor(af) and af.numel() > 0 and max_wav > 0:
                if af.ndim != 3 or int(af.shape[1]) != L:
                    raise ValueError(
                        f"Expected multi-layer cached a_feats [F,{L},768] for v14 batch, got {tuple(af.shape)}"
                    )
                n = min(int(af.shape[0]), max_wav)
                a_ml13[i, :n] = af[:n].to(torch.float16)
        out["a_feats"] = None
        out["a_ml13"] = a_ml13
    else:
        tpt = 24
        max_wav = max_sens * tpt
        a_feats = torch.zeros(B, max_wav, 768, dtype=torch.float16)
        for i, b in enumerate(batch):
            af = b.get("a_feats")
            if af is not None and torch.is_tensor(af) and af.numel() > 0 and max_wav > 0:
                if af.ndim != 2:
                    raise ValueError(
                        f"Expected legacy cached a_feats [F,768], got {tuple(af.shape)}"
                    )
                n = min(int(af.shape[0]), max_wav)
                a_feats[i, :n] = af[:n].to(torch.float16)
        out["a_feats"] = a_feats
        out["a_ml13"] = None
    out["audio_num_layers"] = L
    out["audio_tokens_per_tick"] = tpt
    v_patches_list: List[Optional[torch.Tensor]] = []
    for b in batch:
        vp = b.get("v_patches")
        v_patches_list.append(vp.to(torch.float16) if (vp is not None and torch.is_tensor(vp) and vp.numel() > 0) else None)
    out["v_patches_list"] = v_patches_list
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.inference_mode()
def eval_sft_loss(
    model: MimirV12Live,
    loader: DataLoader,
    eot_id: int,
    device: torch.device,
    max_seq_len: int,
    cache_mode: bool,
    max_batches: int = 0,
    contiguous_text: bool = False,
    reset_val_streams: bool = False,
) -> dict:
    model.eval()
    if reset_val_streams and hasattr(loader, "dataset") and hasattr(loader.dataset, "reset_streams"):
        loader.dataset.reset_streams()
    total_ce = 0.0
    total_tok = 0
    total_v = 0.0
    n_v = 0
    total_a = 0.0
    n_a = 0
    per_ds_ce: Dict[str, float] = {}
    per_ds_tok: Dict[str, int] = {}
    n_batches = 0
    for b in loader:
        if max_batches and n_batches >= max_batches:
            break
        B = b["B"]
        dv = b["drop_v_mask"].to(device)
        da = b["drop_a_mask"].to(device)
        contig_kwargs = (
            {
                "contiguous_text_after_sensory": True,
                "contiguous_text_label_ids": b.get("contiguous_text_label_ids"),
            }
            if contiguous_text
            else {}
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if cache_mode:
                audio_kw = (
                    {"a_ml13": b["a_ml13"].to(device)}
                    if b.get("a_ml13") is not None
                    else {"a_feats": b["a_feats"].to(device) if b.get("a_feats") is not None else None}
                )
                out = model.forward_batch(
                    None, None, b["ticks_per_clip"], b["tick_text_ids"], eot_id,
                    drop_v_mask=dv, drop_a_mask=da, max_seq_len=max_seq_len,
                    v_patches_list=b["v_patches_list"], **audio_kw,
                    sensory_ticks=b["sensory_ticks"],
                    tick_text_label_ids=b["tick_text_label_ids"],
                    **contig_kwargs,
                    skip_aux_flow_mask=b.get("skip_aux_flow"),
                )
            else:
                out = model.forward_batch(
                    b["frames_list"], b["wavs"].to(device), b["ticks_per_clip"], b["tick_text_ids"], eot_id,
                    drop_v_mask=dv, drop_a_mask=da, max_seq_len=max_seq_len,
                    sensory_ticks=b["sensory_ticks"],
                    tick_text_label_ids=b["tick_text_label_ids"],
                    **contig_kwargs,
                    skip_aux_flow_mask=b.get("skip_aux_flow"),
                )
        n_tok = int(out["lm_tokens"].item()) if "lm_tokens" in out else b["n_answer_tokens"]
        l_lm = float(out["l_lm"].item())
        ce = l_lm * max(1, n_tok)
        total_ce += ce
        total_tok += max(1, n_tok)
        if bool(out["has_v"].item()):
            total_v += float(out["l_v"].item()); n_v += 1
        if bool(out["has_a"].item()):
            total_a += float(out["l_a"].item()); n_a += 1
        # rough per-dataset attribution (uniform within batch)
        ds_counts: Dict[str, int] = {}
        for ds in b["datasets"]:
            ds_counts[ds] = ds_counts.get(ds, 0) + 1
        for ds, c in ds_counts.items():
            per_ds_ce[ds] = per_ds_ce.get(ds, 0.0) + ce * (c / max(1, B))
            per_ds_tok[ds] = per_ds_tok.get(ds, 0) + max(1, int(round(n_tok * (c / max(1, B)))))
        n_batches += 1
    avg_lm = total_ce / max(1, total_tok)
    res = {
        "lm_loss": round(avg_lm, 5),
        "ppl": round(math.exp(min(20.0, avg_lm)), 4),
        "v_flow": round(total_v / max(1, n_v), 5) if n_v else 0.0,
        "a_flow": round(total_a / max(1, n_a), 5) if n_a else 0.0,
        "n_tokens": total_tok,
        "n_batches": n_batches,
    }
    per_ds = {}
    for ds in per_ds_tok:
        l = per_ds_ce[ds] / max(1, per_ds_tok[ds])
        per_ds[ds] = {"lm_loss": round(l, 5), "ppl": round(math.exp(min(20.0, l)), 4), "n_tokens": per_ds_tok[ds]}
    res["per_dataset"] = per_ds
    model.train()
    return res


# ---------------------------------------------------------------------------
# WDS SFT + av_necessity deterministic weighted mix
# ---------------------------------------------------------------------------
class _AvNecessityMixDataset(Dataset):
    """Mix MimirWdsSftDataset with MimirWdsAvNecessityDataset at exact weight.

    Uses a deterministic Bresenham schedule over item indices so any full pass
    over `0..len-1` contains exactly floor(len * av_weight) necessity samples
    (and the remaining `1 - av_weight` from the renormalized SFT WDS mix).
    `weights` reflects the effective per-dataset weights including `av_necessity`.
    """

    def __init__(self, base_ds, av_ds, av_weight: float, length: Optional[int] = None):
        w = float(av_weight)
        if not (0.0 <= w < 1.0):
            raise ValueError(f"av_necessity_weight must be in [0, 1), got {av_weight}")
        self.base_ds = base_ds
        self.av_ds = av_ds
        self.av_weight = w
        self.length = max(1, int(length if length is not None else len(base_ds)))
        self.weights: "OrderedDict[str, float]" = OrderedDict()
        base_weights = getattr(base_ds, "weights", None)
        if isinstance(base_weights, dict) and base_weights:
            total = sum(float(v) for v in base_weights.values()) or 1.0
            for k, v in base_weights.items():
                self.weights[str(k)] = float(v) / total * (1.0 - w)
        else:
            self.weights["sft_wds"] = 1.0 - w
        if w > 0.0:
            self.weights["av_necessity"] = w

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        idx = int(idx)
        take_av = (math.floor((idx + 1) * self.av_weight) > math.floor(idx * self.av_weight))
        if take_av:
            return self.av_ds[idx]
        return self.base_ds[idx]


class _ExtraSourceMixDataset(Dataset):
    """Mix a base SFT dataset with weighted extra live datasets deterministically.

    Extra weights together must be < 1.0; the base source receives the remaining
    probability.  A Smooth Weighted Round-Robin schedule is precomputed for the
    full pass so counts match weights closely and per-index access is stateless.
    """

    def __init__(self, base_ds, extras, length: Optional[int] = None):
        self.base_ds = base_ds
        self.extras = [(str(name), ds, float(w)) for name, ds, w in extras if float(w) > 0.0]
        if not self.extras:
            raise ValueError("_ExtraSourceMixDataset requires at least one positive extra weight")
        total_extra = sum(w for _n, _ds, w in self.extras)
        if total_extra <= 0.0 or total_extra >= 1.0:
            raise ValueError(f"sum of extra SFT weights must be in (0, 1), got {total_extra}")
        self.length = max(1, int(length if length is not None else len(base_ds)))
        base_remaining = 1.0 - total_extra
        self.weights: "OrderedDict[str, float]" = OrderedDict()
        base_weights = getattr(base_ds, "weights", None)
        if isinstance(base_weights, dict) and base_weights:
            total = sum(float(v) for v in base_weights.values()) or 1.0
            for k, v in base_weights.items():
                self.weights[str(k)] = float(v) / total * base_remaining
        else:
            self.weights["base_sft"] = base_remaining
        for name, _ds, w in self.extras:
            self.weights[name] = float(w)
        # Smooth weighted round robin schedule over [extra_0, ..., extra_k-1, base].
        probs = [w for _n, _ds, w in self.extras] + [base_remaining]
        current = [0.0] * len(probs)
        sched: List[int] = []
        for _ in range(self.length):
            for k in range(len(probs)):
                current[k] += probs[k]
            pick = max(range(len(probs)), key=lambda k: current[k])
            current[pick] -= 1.0
            sched.append(int(pick))
        self._schedule = sched

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        i = int(idx) % self.length
        pick = self._schedule[i]
        if pick < len(self.extras):
            _name, ds, _w = self.extras[pick]
            return ds[idx]
        return self.base_ds[idx]


class _ConcatValDataset(Dataset):
    """Deterministic concatenation of validation datasets (index modulo per-set)."""

    def __init__(self, datasets_list):
        self.datasets = [d for d in datasets_list if d is not None and len(d) > 0]
        if not self.datasets:
            raise ValueError("_ConcatValDataset requires at least one non-empty dataset")
        self._offsets = []
        total = 0
        for d in self.datasets:
            self._offsets.append((total, len(d)))
            total += len(d)
        self.length = total
        self.weights = {}

    def __len__(self) -> int:
        return self.length

    def reset_streams(self):
        for d in self.datasets:
            if hasattr(d, "reset_streams"):
                d.reset_streams()

    def __getitem__(self, idx: int):
        i = int(idx) % self.length
        for d, (off, L) in zip(self.datasets, self._offsets):
            if off <= i < off + L:
                return d[i - off]
        return self.datasets[-1][0]


def _build_extra_train_val_sources(
    args, tok, name: str, weight: float, train_len: int,
    n_sensory: int, audio_num_layers: int, audio_tokens_per_tick: int,
):
    if weight <= 0.0:
        return None, None
    if name == "ssb":
        if not getattr(args, "ssb_dir", None):
            raise ValueError("--ssb-weight > 0 requires --ssb-dir")
        from mimir.ssb_sft_dataset import SSBSftDataset
        tr = SSBSftDataset(
            args.ssb_dir, tok,
            config=str(getattr(args, "ssb_config", "both") or "both"),
            human_only=bool(getattr(args, "ssb_human_only", False)),
            split="train",
            num_ticks=args.num_ticks, max_seq_len=args.max_seq_len,
            n_sensory=n_sensory, audio_num_layers=audio_num_layers,
            audio_tokens_per_tick=audio_tokens_per_tick,
            seed=args.seed, length=train_len,
        )
        val = None
        try:
            val = SSBSftDataset(
                args.ssb_dir, tok,
                config=str(getattr(args, "ssb_config", "both") or "both"),
                human_only=bool(getattr(args, "ssb_human_only", False)),
                split="val",
                num_ticks=args.num_ticks, max_seq_len=args.max_seq_len,
                n_sensory=n_sensory, audio_num_layers=audio_num_layers,
                audio_tokens_per_tick=audio_tokens_per_tick,
                seed=args.seed,
            )
        except Exception:
            val = None
        return tr, val
    if name == "expresso":
        if not getattr(args, "expresso_dir", None):
            raise ValueError("--expresso-weight > 0 requires --expresso-dir")
        from mimir.expresso_sft_dataset import ExpressoSftDataset
        tr = ExpressoSftDataset(
            args.expresso_dir, tok, split="train",
            num_ticks=args.num_ticks, max_seq_len=args.max_seq_len,
            n_sensory=n_sensory, audio_num_layers=audio_num_layers,
            audio_tokens_per_tick=audio_tokens_per_tick,
            length=train_len,
        )
        val = None
        try:
            val = ExpressoSftDataset(
                args.expresso_dir, tok, split="val",
                num_ticks=args.num_ticks, max_seq_len=args.max_seq_len,
                n_sensory=n_sensory, audio_num_layers=audio_num_layers,
                audio_tokens_per_tick=audio_tokens_per_tick,
            )
        except Exception:
            val = None
        return tr, val
    return None, None


def _slice_collated_batch(b: dict, indices: List[int]) -> dict:
    """Slice a collated SFT batch to selected row indices for lightweight aux pass."""
    B = int(b.get("B", len(indices)))
    out = dict(b)
    list_per_row = {
        "frames_list", "v_patches_list", "tick_text_ids", "tick_text_label_ids",
        "contiguous_text_label_ids", "datasets", "ticks_per_clip", "sensory_ticks",
    }
    for k, v in b.items():
        if k in list_per_row:
            if isinstance(v, list) and len(v) == B:
                out[k] = [v[i] for i in indices]
        elif torch.is_tensor(v):
            if v.ndim >= 1 and int(v.shape[0]) == B:
                out[k] = v[indices].clone()
        elif isinstance(v, list) and len(v) == B:
            out[k] = [v[i] for i in indices]
    out["B"] = len(indices)
    st = out.get("sensory_ticks")
    if isinstance(st, list) and st:
        out["max_sens"] = max(int(x) for x in st)
    return out


def _model_supports_xmodal_state_anchor(model: MimirV12Live) -> bool:
    v2a_ok = (
        getattr(model, "xmodal_v2a_state_head", None) is not None
        or getattr(model, "audio_ml_recon_head", None) is not None
    )
    a2v_ok = getattr(model, "vision_state_recon_head", None) is not None
    return bool(v2a_ok or a2v_ok)


def _run_xmodal_aux_anchor(
    model: MimirV12Live,
    b: dict,
    device: torch.device,
    args,
    eot_id: int,
    cache_mode: bool,
    contig_kwargs: dict,
    v_div_w: float,
    step: int,
):
    """Lightweight v15 cross-modal masked state + tick InfoNCE anchor.

    Uses at most 2 sensory A+V clips from the SFT batch.  When >=2 clips are
    available both directions run in one forward (V->A_t with audio masked and
    A->V_t with vision masked); with 1 clip the direction alternates by step.
    Returns (loss_tensor_or_None, stats_dict).
    """
    state_w = float(getattr(args, "aux_xmodal_state_weight", 0.0) or 0.0)
    nce_w = float(getattr(args, "aux_xmodal_nce_weight", 0.0) or 0.0)
    if state_w <= 0.0 and nce_w <= 0.0:
        return None, {}
    if not _model_supports_xmodal_state_anchor(model):
        return None, {"supported": 0}
    B = int(b.get("B", 0))
    tv = b.get("text_only")
    dv = b["drop_v_mask"]
    da = b["drop_a_mask"]
    st = b.get("sensory_ticks") or []
    eligible = []
    for i in range(B):
        is_text = bool(tv[i].item()) if torch.is_tensor(tv) and i < len(tv) else False
        if is_text:
            continue
        if bool(dv[i].item()) or bool(da[i].item()):
            continue
        if i >= len(st) or int(st[i]) <= 0:
            continue
        eligible.append(i)
    if not eligible:
        return None, {"eligible": 0}
    chosen = eligible[:2]
    sub = _slice_collated_batch(b, chosen)
    n = len(chosen)
    v2a_ok = (
        getattr(model, "xmodal_v2a_state_head", None) is not None
        or getattr(model, "audio_ml_recon_head", None) is not None
    )
    a2v_ok = getattr(model, "vision_state_recon_head", None) is not None
    drop_v_local = [False] * n
    drop_a_local = [False] * n
    if n >= 2 and v2a_ok and a2v_ok:
        # half V->A_t (keep V, mask A), half A->V_t (keep A, mask V)
        half = max(1, n // 2)
        for j in range(n):
            if j < half:
                drop_a_local[j] = True
            else:
                drop_v_local[j] = True
    else:
        want_v2a = bool((step % 2) == 1)
        if want_v2a and not v2a_ok:
            want_v2a = False
        if (not want_v2a) and not a2v_ok:
            want_v2a = True
        if not (v2a_ok or a2v_ok):
            return None, {"supported": 0}
        for j in range(n):
            if want_v2a:
                drop_a_local[j] = True
            else:
                drop_v_local[j] = True
    sub["drop_v_mask"] = torch.tensor(drop_v_local, dtype=torch.bool)
    sub["drop_a_mask"] = torch.tensor(drop_a_local, dtype=torch.bool)
    sub["skip_aux_flow"] = torch.zeros(n, dtype=torch.bool)
    sub["text_only"] = torch.zeros(n, dtype=torch.bool)
    dv_sub = sub["drop_v_mask"].to(device)
    da_sub = sub["drop_a_mask"].to(device)
    avail_v = torch.ones(n, dtype=torch.bool, device=device)
    avail_a = torch.ones(n, dtype=torch.bool, device=device)
    aux_contig_kwargs = dict(contig_kwargs)
    if "contiguous_text_label_ids" in aux_contig_kwargs:
        aux_contig_kwargs["contiguous_text_label_ids"] = sub.get("contiguous_text_label_ids")
    aux_kwargs = dict(
        cross_modal_masked_state=True,
        cross_modal_state_nce_weight=float(nce_w),
        cross_modal_state_nce_temp=float((getattr(model, "model_config", {}) or {}).get("xmodal_state_nce_temp", 0.07)) if isinstance(getattr(model, "model_config", None), dict) else 0.07,
        avail_v_mask=avail_v,
        avail_a_mask=avail_a,
    )
    if cache_mode:
        audio_kw = (
            {"a_ml13": sub["a_ml13"].to(device, non_blocking=True)}
            if sub.get("a_ml13") is not None
            else {"a_feats": sub["a_feats"].to(device, non_blocking=True) if sub.get("a_feats") is not None else None}
        )
        out_aux = model.forward_batch(
            None, None, sub["ticks_per_clip"], sub["tick_text_ids"], eot_id,
            drop_v_mask=dv_sub, drop_a_mask=da_sub, max_seq_len=args.max_seq_len,
            v_patches_list=sub["v_patches_list"], **audio_kw,
            sensory_ticks=sub["sensory_ticks"],
            tick_text_label_ids=sub["tick_text_label_ids"],
            **aux_contig_kwargs,
            skip_aux_flow_mask=sub.get("skip_aux_flow"),
            **aux_kwargs,
        )
    else:
        out_aux = model.forward_batch(
            sub["frames_list"], sub["wavs"].to(device, non_blocking=True),
            sub["ticks_per_clip"], sub["tick_text_ids"], eot_id,
            drop_v_mask=dv_sub, drop_a_mask=da_sub, max_seq_len=args.max_seq_len,
            v_query_div_weight=v_div_w,
            sensory_ticks=sub["sensory_ticks"],
            tick_text_label_ids=sub["tick_text_label_ids"],
            **aux_contig_kwargs,
            skip_aux_flow_mask=sub.get("skip_aux_flow"),
            **aux_kwargs,
        )
    state_terms = []
    if "has_v2a_state" in out_aux and bool(out_aux["has_v2a_state"].item()):
        state_terms.append(out_aux["l_v2a_state"])
    if "has_a2v_state" in out_aux and bool(out_aux["has_a2v_state"].item()):
        state_terms.append(out_aux["l_a2v_state"])
    nce_terms = []
    if "has_v2a_nce" in out_aux and bool(out_aux["has_v2a_nce"].item()):
        nce_terms.append(out_aux["l_v2a_nce"])
    if "has_a2v_nce" in out_aux and bool(out_aux["has_a2v_nce"].item()):
        nce_terms.append(out_aux["l_a2v_nce"])
    loss_aux = None
    stats = {"eligible": len(eligible), "used": n, "state_terms": len(state_terms), "nce_terms": len(nce_terms)}
    if state_w > 0.0 and state_terms:
        st_loss = sum(state_terms) / float(len(state_terms))
        stats["state"] = float(st_loss.detach().item())
        loss_aux = state_w * st_loss if loss_aux is None else loss_aux + state_w * st_loss
    if nce_w > 0.0 and nce_terms:
        nc_loss = sum(nce_terms) / float(len(nce_terms))
        stats["nce"] = float(nc_loss.detach().item())
        loss_aux = nce_w * nc_loss if loss_aux is None else loss_aux + nce_w * nc_loss
    return loss_aux, stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def resolve_cache_dir(args) -> Optional[str]:
    return args.sft_cache_dir or args.cache_dir


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Mimir v12 Stage 1.5 Multimodal Instruction + Affective SFT")
    ap.add_argument("--init-ckpt", default="checkpoints/v12_smollm2_360m_wave2_real_cache/best.pt")
    ap.add_argument("--llm", default=DEFAULT_LLM)
    ap.add_argument("--data-root", default="data/raw_sft")
    ap.add_argument("--omnivideo-dir", default=None)
    ap.add_argument("--meld-dir", default=None)
    ap.add_argument("--mosei-dir", default=None)
    ap.add_argument("--sft-cache-dir", default=None,
                    help="Optional pre-cached feature root from precache_v12_sft.py (<dir>/<dataset>/shard_*.pt); skips live decode and frozen DINOv2/WavLM")
    ap.add_argument("--cache-dir", default=None,
                    help="Deprecated alias for --sft-cache-dir")

    ap.add_argument("--sft-mix", default="omnivideo:0.60,meld:0.20,ssb_human:0.20",
                    help="dataset:weight,... available: omnivideo,meld,mosei,ssb_human,text_inst")
    ap.add_argument("--text-inst-max-samples", type=int, default=100000)
    ap.add_argument("--auto-download", action="store_true", help="Allow dataset download/extraction at startup if missing")
    ap.add_argument("--prepare-data", action="store_true", help="Download/extract train data for enabled mix and exit")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--num-ticks", type=int, default=20)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--aux-flow-weight", type=float, default=0.1)
    ap.add_argument("--aux-recon-weight", type=float, default=0.0,
                    help="Optional multi-layer audio reconstruction aux loss weight (e.g. 0.10 for v14)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--val-max-examples", type=int, default=128)
    ap.add_argument("--val-max-batches", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--out-dir", default="checkpoints/v12_stage15_sft")
    ap.add_argument("--wandb-project", default="mimir")
    ap.add_argument("--wandb-name", default="v12-stage15-sft")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v-query-div-weight", type=float, default=None)
    ap.add_argument("--contiguous-text", action="store_true", default=False,
                    help="Pack post-sensory prompt+answer as one contiguous text stream (no dummy sensory/BOT)")
    ap.add_argument("--audio-skip-inject-layer", type=int, default=-1,
                    help="Inject audio residual skip at this LLM layer (default -1 = legacy post-L31)")
    # ---- Standardized Mimir WebDataset SFT streaming (raw MP4+FLAC+JSON, live encoders) ----
    ap.add_argument("--sft-wds-dir", default=None, help="Local mimir_wds root (SFT task shards; enables live DINOv2+WavLM)")
    ap.add_argument("--sft-wds-hf-repo", default=None, help="Private HF dataset repo id for direct SFT WebDataset tar streaming")
    ap.add_argument("--sft-wds-mix", default=None,
                    help="WDS SFT dataset mix name:weight,... (default: omnivideo:0.60,meld:0.20,smol_smoltalk:0.20)")
    ap.add_argument("--sft-wds-shuffle-buf", type=int, default=256, help="Per-worker raw clip shuffle buffer size for WDS SFT")
    ap.add_argument("--av-necessity-weight", type=float, default=0.0,
                    help="Mix weight for MimirWdsAvNecessityDataset in WDS SFT train loader (e.g. 0.35); remaining 1-w renormalizes --sft-wds-mix")
    ap.add_argument("--av-necessity-wds-dir", default=None,
                    help="Local mimir_wds root containing pretrain/{realtalk,seamless_interaction,finevideo,realtalk_val} (defaults to --sft-wds-dir)")
    ap.add_argument("--modality-kv-lora-rank", type=int, default=0,
                    help="Per-modality K/V LoRA rank (MaLoRA-style; 0=off, >0 warm-adds zero-init adapters onto init ckpt)")
    # ---- mimir-27 Stage-2 zero-text-cheat additions (all default OFF) ----
    ap.add_argument("--av-sync-mode", choices=["crop", "roll"], default="crop",
                    help="av_necessity av_sync shift mode: crop (leak-free crop-offset, default) or roll (legacy circular)")
    ap.add_argument("--ssb-dir", default=None,
                    help="Local Social Signal Bench root (parquet/{video,audio}, splits/{video,audio}); enables zero-transcript SSB SFT")
    ap.add_argument("--ssb-weight", type=float, default=0.0,
                    help="Mix weight for zero-transcript SSB train SFT dataset (0.0=off)")
    ap.add_argument("--ssb-config", choices=["video", "audio", "both"], default="both",
                    help="SSB config to train on (video|audio|both)")
    ap.add_argument("--ssb-human-only", action="store_true", default=False,
                    help="Keep only label_source == 'human' rows in SSB SFT dataset")
    ap.add_argument("--expresso-dir", default=None,
                    help="Local ylacombe/expresso parquet shard directory; enables audio-only style SFT")
    ap.add_argument("--expresso-weight", type=float, default=0.0,
                    help="Mix weight for speaker-disjoint Expresso style SFT dataset (0.0=off)")
    ap.add_argument("--aux-xmodal-state-weight", type=float, default=0.0,
                    help="Optional v15 cross-modal masked state anchor weight during SFT (0.0=off)")
    ap.add_argument("--aux-xmodal-nce-weight", type=float, default=0.0,
                    help="Optional v15 cross-modal tick InfoNCE anchor weight during SFT (0.0=off)")
    return ap.parse_args(argv)


def prepare_data_only(args):
    mix = parse_mix(args.sft_mix)
    data_root = Path(args.data_root)
    omnivideo_dir = Path(args.omnivideo_dir) if args.omnivideo_dir else data_root / "omnivideo"
    meld_dir = Path(args.meld_dir) if args.meld_dir else data_root / "meld"
    print(f"[prep] --prepare-data for mix={dict(mix)} root={data_root}", flush=True)
    if mix.get("omnivideo", 0) > 0:
        prepare_omnivideo(omnivideo_dir, download=True, extract_videos=True)
    if mix.get("meld", 0) > 0:
        prepare_meld(meld_dir, download=True)
    if mix.get("text_inst", 0) > 0:
        prepare_smoltalk(data_root, download=True)
    if mix.get("mosei", 0) > 0:
        print("[prep] CMU-MOSEI raw AV not on HF; stage local raw AV under --mosei-dir (loader will skip gracefully otherwise)", flush=True)
    if mix.get("ssb_human", 0) > 0:
        print("[prep] SSB is gated/auto on HF; authenticate before run or loader will skip gracefully", flush=True)
    print("[prep] DONE", flush=True)


def build_sources(args, mix, tokenizer, rank: int, cache_mode: bool, cache_dir: Optional[str] = None):
    if cache_dir is None:
        cache_dir = resolve_cache_dir(args)
    data_root = Path(args.data_root)
    omnivideo_dir = Path(args.omnivideo_dir) if args.omnivideo_dir else data_root / "omnivideo"
    meld_dir = Path(args.meld_dir) if args.meld_dir else data_root / "meld"
    mosei_dir = Path(args.mosei_dir) if args.mosei_dir else data_root / "mosei"
    sources: Dict[str, object] = {}
    available_weights: Dict[str, float] = {}
    for name, w in mix.items():
        if w <= 0:
            continue
        if name == "text_inst":
            specs = build_text_inst_specs(data_root, auto_download=args.auto_download, max_samples=args.text_inst_max_samples)
            if specs:
                src = ListSftSource(name, specs, args.val_frac)
                if len(src) > 0:
                    sources[name] = src
                    available_weights[name] = w
                    log_main(rank, f"[mix] text_inst: train={len(src)} val={src.count_val()}")
            continue
        if cache_mode and name in ("omnivideo", "meld", "mosei", "ssb_human"):
            src = CachedSftSource(name, Path(cache_dir), args.val_frac)
            if len(src) > 0:
                sources[name] = src
                available_weights[name] = w
                log_main(rank, f"[mix] {name} (cached): train={len(src)} val={src.count_val()} shards={len(src.train_shards)}")
            else:
                log_main(rank, f"[mix] {name}: no cached SFT shards under {Path(cache_dir)/name}; skipping")
            continue
        if name == "omnivideo":
            specs = build_omnivideo_specs(omnivideo_dir, auto_download=args.auto_download)
            if specs:
                src = ListSftSource(name, specs, args.val_frac)
                if len(src) > 0:
                    sources[name] = src; available_weights[name] = w
                    log_main(rank, f"[mix] omnivideo: train={len(src)} val={src.count_val()}")
        elif name == "meld":
            specs = build_meld_specs(meld_dir, auto_download=args.auto_download)
            if specs:
                src = ListSftSource(name, specs, args.val_frac)
                if len(src) > 0:
                    sources[name] = src; available_weights[name] = w
                    log_main(rank, f"[mix] meld: train={len(src)} val={src.count_val()}")
        elif name == "mosei":
            specs = build_mosei_specs(mosei_dir, auto_download=args.auto_download)
            if specs:
                src = ListSftSource(name, specs, args.val_frac)
                if len(src) > 0:
                    sources[name] = src; available_weights[name] = w
                    log_main(rank, f"[mix] mosei: train={len(src)} val={src.count_val()}")
        elif name == "ssb_human":
            src = build_ssb_source(args.val_frac)
            if src is not None and len(src) > 0:
                sources[name] = src; available_weights[name] = w
                log_main(rank, f"[mix] ssb_human: train={len(src)} val={src.count_val()}")
        elif name == "text_inst":
            pass
        else:
            log_main(rank, f"[mix] WARN unknown dataset '{name}' in --sft-mix; skipping")
    return sources, available_weights


def make_sft_checkpoint(model: MimirV12Live, args, step: int, val: dict,
                         init_mcfg: Optional[dict] = None) -> dict:
    """Build a reloadable SFT checkpoint with full v12/v13/v14 architecture metadata."""
    mcfg = {
        "llm": str(getattr(model, "hf_model_name", getattr(args, "llm", DEFAULT_LLM))),
        "vision_resampler": str(getattr(model, "vision_resampler_version", "v1")),
        "audio_target_hz": float(getattr(model, "audio_target_hz", 0.0)),
        "vision_num_queries": int(model.N_V),
        "vision_pool_mode": str(model.vision_pool_mode),
        "delta_flow_target": bool(model.delta_flow_target),
        "flow_horizons": str(model.flow_horizons),
        "v_cut_cos_thresh": float((init_mcfg or {}).get("v_cut_cos_thresh", 0.50)),
        "v_flow_huber_beta": float((init_mcfg or {}).get("v_flow_huber_beta", 1.0)),
        "modality_decoupled_norm": bool(model.modality_decoupled_norm),
        "modality_lora_rank": int(model.modality_lora_rank),
        "modality_kv_lora_rank": int(getattr(model, "modality_kv_lora_rank", 0)),
        "cross_modal_infonce_weight": float(model.cross_modal_infonce_weight),
        "pair_swap_weight": float(model.pair_swap_weight),
        "audio_num_layers": int(model.audio_num_layers),
        "audio_ml_target_mode": str(model.audio_ml_target_mode),
        "audio_ml_sample_layers": int(model.audio_ml_sample_layers),
        "audio_ml_recon_weight": float(model.audio_ml_recon_weight),
        "audio_ml_residual_skip": bool(model.audio_ml_residual_skip),
        "audio_skip_inject_layer": int(getattr(model, "audio_skip_inject_layer", getattr(args, "audio_skip_inject_layer", -1))),
        "contiguous_text": bool(getattr(args, "contiguous_text", (init_mcfg or {}).get("contiguous_text", False))),
        "vision_state_recon": bool(getattr(model, "vision_state_recon", (init_mcfg or {}).get("vision_state_recon", False))),
        "xmodal_v2a_separate_head": bool(getattr(model, "xmodal_v2a_separate_head", (init_mcfg or {}).get("xmodal_v2a_separate_head", False))),
        "cross_modal_masked_state": bool((init_mcfg or {}).get("cross_modal_masked_state", False)),
        "xmodal_state_weight": float((init_mcfg or {}).get("xmodal_state_weight", 0.0)),
        "xmodal_state_nce_weight": float((init_mcfg or {}).get("xmodal_state_nce_weight", 0.0)),
        "xmodal_state_nce_temp": float((init_mcfg or {}).get("xmodal_state_nce_temp", 0.07)),
        "xmodal_a2v_centered": bool((init_mcfg or {}).get("xmodal_a2v_centered", False)),
        "leading_space_text": bool((init_mcfg or {}).get("leading_space_text", getattr(args, "leading_space_text", False))),
        "av_sync_mode": str(getattr(args, "av_sync_mode", "crop")),
        "ssb_config": str(getattr(args, "ssb_config", "both")),
        "ssb_human_only": bool(getattr(args, "ssb_human_only", False)),
        "ssb_weight": float(getattr(args, "ssb_weight", 0.0) or 0.0),
        "expresso_weight": float(getattr(args, "expresso_weight", 0.0) or 0.0),
        "aux_xmodal_state_weight": float(getattr(args, "aux_xmodal_state_weight", 0.0) or 0.0),
        "aux_xmodal_nce_weight": float(getattr(args, "aux_xmodal_nce_weight", 0.0) or 0.0),
        "n_sensory": int(model.N_SENSORY),
    }
    args_meta = dict(vars(args))
    args_meta.update(mcfg)
    args_meta["llm"] = mcfg["llm"]
    trainable_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if not k.startswith(("dino.", "wavlm."))
    }
    ckpt_obj = {
        "step": int(step),
        "args": args_meta,
        "config": mcfg,
        "val": val,
        "resampler_version": mcfg["vision_resampler"],
        "state": trainable_state,
    }
    ckpt_obj.update(mcfg)
    return ckpt_obj


def main():
    args = parse_args()
    if args.prepare_data:
        prepare_data_only(args)
        return

    rank, world_size, _, device = setup_ddp()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    mix = parse_mix(args.sft_mix)
    cache_dir = resolve_cache_dir(args)
    wds_mode = bool(args.sft_wds_dir or args.sft_wds_hf_repo)
    cache_mode = bool(cache_dir) and not wds_mode
    if bool(cache_dir) and wds_mode:
        log_main(rank, "[SFT] NOTE: --sft-wds-dir/--sft-wds-hf-repo set; using WDS mode (ignoring --sft-cache-dir)")
    tok = load_tokenizer(args.llm)
    eot_id = tok.eos_token_id

    # Sources must be indexed identically on all ranks so val sets match; build on every
    # rank (data lists are cheap metadata; workers fork after dataset construction).
    if not wds_mode:
        sources, avail_w = build_sources(args, mix, tok, rank, cache_mode, cache_dir=cache_dir)
        if not sources:
            log_main(rank, f"[SFT] ERROR: no usable SFT datasets among mix={dict(mix)} (data dirs empty or gated). Aborting.")
            if world_size > 1:
                dist.destroy_process_group()
            raise SystemExit(1)
        present = {k: (v if k in sources else 0.0) for k, v in avail_w.items()}
        log_main(rank, f"[SFT] active mix weights={present} (renormalized over available; world={world_size})")
    else:
        sources = {}
        present = {}
        log_main(rank, f"[SFT] STANDARDIZED WDS mode: dir={args.sft_wds_dir} hf_repo={args.sft_wds_hf_repo} | live DINOv2+WavLM | world={world_size}")

    log_main(rank, f"[SFT] loading init ckpt: {args.init_ckpt} (cache_mode={cache_mode})")
    load_kwargs = {}
    if int(getattr(args, "audio_skip_inject_layer", -1)) != -1:
        load_kwargs["audio_skip_inject_layer"] = int(args.audio_skip_inject_layer)
    kv_lora_rank = int(getattr(args, "modality_kv_lora_rank", 0) or 0)
    if kv_lora_rank < 0:
        raise ValueError(f"--modality-kv-lora-rank must be >= 0, got {kv_lora_rank}")
    if kv_lora_rank > 0:
        load_kwargs["modality_kv_lora_rank"] = kv_lora_rank
    model, load_info, init_ckpt = load_v12_model_from_checkpoint(
        args.init_ckpt,
        llm_name=args.llm,
        load_frozen_encoders=not cache_mode,
        grad_checkpoint=args.grad_checkpoint,
        device=device,
        encoder_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        **load_kwargs,
    )
    if int(getattr(args, "audio_skip_inject_layer", -1)) != -1:
        n_llm_layers = int(getattr(model.llm.config, "num_hidden_layers", 0))
        if int(args.audio_skip_inject_layer) >= n_llm_layers:
            raise ValueError(
                f"--audio-skip-inject-layer={args.audio_skip_inject_layer} out of range for {n_llm_layers} LLM layers"
            )
        model.audio_skip_inject_layer = int(args.audio_skip_inject_layer)
    if device.type == "cpu":
        model.float()
    init_mcfg = load_info.get("model_config", {})
    resampler_version = model.vision_resampler_version
    n_sensory = int(model.N_SENSORY)
    audio_num_layers = int(model.audio_num_layers)
    # Legacy v12 1-layer caches store h48 frames (24/tick); v14 3D caches store target-Hz frames.
    audio_tokens_per_tick = int(model.N_A) if audio_num_layers > 1 else 24
    if cache_mode:
        for _name, _src in sources.items():
            if isinstance(_src, CachedSftSource):
                _src.validate_audio_contract(audio_num_layers, audio_tokens_per_tick)
    log_main(
        rank,
        f"[SFT] v14 feature contract: n_sensory={n_sensory} (V={model.N_V}+A={model.N_A}) "
        f"audio_num_layers={audio_num_layers} audio_tokens_per_tick={audio_tokens_per_tick}",
    )

    extra_weights = {
        "av_necessity": float(getattr(args, "av_necessity_weight", 0.0) or 0.0),
        "ssb": float(getattr(args, "ssb_weight", 0.0) or 0.0),
        "expresso": float(getattr(args, "expresso_weight", 0.0) or 0.0),
    }
    for _name, _w in extra_weights.items():
        if _w < 0.0:
            raise ValueError(f"--{_name.replace('_', '-')}-weight must be >= 0, got {_w}")
    if cache_mode and (extra_weights["ssb"] > 0.0 or extra_weights["expresso"] > 0.0):
        raise ValueError("--ssb-weight/--expresso-weight require live SFT mode (not --sft-cache-dir)")

    if wds_mode:
        from mimir.wds_dataset import MimirWdsSftDataset

        wds_mix_str = args.sft_wds_mix or "omnivideo:0.60,meld:0.20,smol_smoltalk:0.20"
        av_w = extra_weights["av_necessity"]
        ssb_w = extra_weights["ssb"]
        exp_w = extra_weights["expresso"]
        total_extra = av_w + ssb_w + exp_w
        if total_extra >= 1.0:
            raise ValueError(f"sum of SFT extra mix weights (av/ssb/expresso) must be < 1, got {total_extra}")
        train_len = args.steps * args.micro_bs * args.grad_accum + 1024
        legacy_av_only = (av_w > 0.0 and ssb_w == 0.0 and exp_w == 0.0)
        wds_mix = wds_mix_str
        if legacy_av_only:
            base_mix = parse_mix(wds_mix_str)
            pos_mix = OrderedDict((k, float(v)) for k, v in base_mix.items() if float(v) > 0.0)
            total_w = sum(pos_mix.values())
            if total_w <= 0.0:
                raise ValueError(f"--sft-wds-mix has no positive weights: {wds_mix_str!r}")
            remaining = 1.0 - av_w
            wds_mix = OrderedDict((k, (v / total_w) * remaining) for k, v in pos_mix.items())
        base_train_ds = MimirWdsSftDataset(
            wds_dir=args.sft_wds_dir,
            hf_repo=args.sft_wds_hf_repo,
            mix=wds_mix,
            split="train",
            val_frac=float(args.val_frac),
            tokenizer=tok,
            num_ticks=args.num_ticks,
            max_seq_len=args.max_seq_len,
            max_w_per_tick=16,
            n_sensory=n_sensory,
            audio_num_layers=audio_num_layers,
            audio_tokens_per_tick=audio_tokens_per_tick,
            contiguous_text=args.contiguous_text,
            shuffle_buf=args.sft_wds_shuffle_buf,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
            length=train_len,
        )
        extra_specs = []
        extra_val_ds = []
        if av_w > 0.0:
            from mimir.wds_av_necessity import (
                DEFAULT_AV_DATASETS,
                MimirWdsAvNecessityDataset,
            )

            av_wds_dir = args.av_necessity_wds_dir or args.sft_wds_dir
            if not av_wds_dir:
                raise ValueError("--av-necessity-weight > 0 requires --av-necessity-wds-dir (or --sft-wds-dir)")
            av_train_ds = MimirWdsAvNecessityDataset(
                av_wds_dir,
                datasets=DEFAULT_AV_DATASETS,
                split="train",
                tokenizer=tok,
                num_ticks=args.num_ticks,
                max_seq_len=args.max_seq_len,
                n_sensory=n_sensory,
                audio_num_layers=audio_num_layers,
                audio_tokens_per_tick=audio_tokens_per_tick,
                shuffle_buf=args.sft_wds_shuffle_buf,
                rank=rank,
                world_size=world_size,
                seed=args.seed,
                length=train_len,
                contiguous_text=args.contiguous_text,
                av_sync_mode=str(getattr(args, "av_sync_mode", "crop") or "crop"),
            )
            extra_specs.append(("av_necessity", av_train_ds, av_w))
        for extra_name, extra_w in (("ssb", ssb_w), ("expresso", exp_w)):
            if extra_w > 0.0:
                tr, va = _build_extra_train_val_sources(
                    args, tok, extra_name, extra_w, train_len,
                    n_sensory, audio_num_layers, audio_tokens_per_tick,
                )
                if tr is not None:
                    extra_specs.append((extra_name, tr, extra_w))
                    if va is not None:
                        extra_val_ds.append(va)
        if legacy_av_only:
            _n, _ds, _w = extra_specs[0]
            train_ds = _AvNecessityMixDataset(base_train_ds, _ds, _w, length=train_len)
        elif extra_specs:
            train_ds = _ExtraSourceMixDataset(base_train_ds, extra_specs, length=train_len)
        else:
            train_ds = base_train_ds
        val_ds = MimirWdsSftDataset(
            wds_dir=args.sft_wds_dir,
            hf_repo=args.sft_wds_hf_repo,
            mix=wds_mix,
            split="val",
            val_frac=float(args.val_frac),
            tokenizer=tok,
            num_ticks=args.num_ticks,
            max_seq_len=args.max_seq_len,
            max_w_per_tick=16,
            n_sensory=n_sensory,
            audio_num_layers=audio_num_layers,
            audio_tokens_per_tick=audio_tokens_per_tick,
            contiguous_text=args.contiguous_text,
            shuffle_buf=0,
            rank=0,
            world_size=1,
            seed=args.seed,
        )
        if args.val_max_examples and args.val_max_examples > 0:
            val_ds._explicit_length = max(1, min(int(args.val_max_examples), len(val_ds)))
        if extra_val_ds:
            val_ds = _ConcatValDataset([val_ds] + extra_val_ds)
        log_main(rank, f"[SFT] WDS active mix={dict(train_ds.weights)} train~{len(train_ds)} val~{len(val_ds)}")
    else:
        train_ds = SftMixedDataset(
            sources, present, tok, split="train", num_ticks=args.num_ticks,
            max_seq_len=args.max_seq_len, max_w_per_tick=16,
            length=args.steps * args.micro_bs * args.grad_accum + 1024,
            rank=rank, cache_mode=cache_mode,
            n_sensory=n_sensory, audio_num_layers=audio_num_layers,
            audio_tokens_per_tick=audio_tokens_per_tick,
            contiguous_text=args.contiguous_text,
        )
        val_ds = SftMixedDataset(
            sources, present, tok, split="val", num_ticks=args.num_ticks,
            max_seq_len=args.max_seq_len, max_w_per_tick=16,
            length=max(1, args.val_max_examples), rank=rank, cache_mode=cache_mode,
            n_sensory=n_sensory, audio_num_layers=audio_num_layers,
            audio_tokens_per_tick=audio_tokens_per_tick,
            contiguous_text=args.contiguous_text,
        )
        # Cap validation examples deterministically if available > cap.
        val_flat = val_ds._build_val_flat()
        if len(val_flat) > args.val_max_examples:
            val_flat = val_flat[: args.val_max_examples]
        val_ds._val_flat = val_flat
        val_ds.length = max(1, min(args.val_max_examples, len(val_flat) or 1))
        log_main(rank, f"[SFT] validation held-out (zero-overlap hash of train groups): {len(val_ds._val_flat)} examples")
        extra_specs = []
        extra_val_ds = []
        train_len_nw = args.steps * args.micro_bs * args.grad_accum + 1024
        for extra_name, extra_w in (("ssb", extra_weights["ssb"]), ("expresso", extra_weights["expresso"])):
            if extra_w > 0.0:
                tr, va = _build_extra_train_val_sources(
                    args, tok, extra_name, extra_w, train_len_nw,
                    n_sensory, audio_num_layers, audio_tokens_per_tick,
                )
                if tr is not None:
                    extra_specs.append((extra_name, tr, extra_w))
                    if va is not None:
                        extra_val_ds.append(va)
        if extra_specs:
            train_ds = _ExtraSourceMixDataset(train_ds, extra_specs, length=train_len_nw)
            if extra_val_ds:
                val_ds = _ConcatValDataset([val_ds] + extra_val_ds)
            log_main(rank, f"[SFT] live extra mix weights={dict(train_ds.weights)}")

    collate_fn = collate_sft_cache if cache_mode else collate_sft_live
    train_loader = DataLoader(
        train_ds, batch_size=args.micro_bs, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(4 if args.num_workers > 0 else None),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.micro_bs, shuffle=False,
        num_workers=0, pin_memory=True, collate_fn=collate_fn,
    )

    if args.v_query_div_weight is None:
        v_div_w = 0.02 if resampler_version == "v2" else 0.0
    else:
        v_div_w = float(args.v_query_div_weight)
    log_main(
        rank,
        f"[SFT] model ready: resampler={resampler_version} | loaded={load_info['loaded']} "
        f"(non_resampler={load_info['loaded_non_resampler']}) | skipped_resampler={load_info['skipped_resampler_count']} "
        f"skipped_shape={load_info['skipped_shape_count']} missing_required={load_info['missing_required_count']} "
        f"frozen_encoders={not cache_mode} | init_step={init_ckpt.get('step')}",
    )
    if world_size > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    if load_info["missing_required_count"] > 0:
        log_main(rank, f"[SFT] WARNING missing required keys: {load_info['missing_required_keys'][:10]}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable) / 1e6
    n_tot = sum(p.numel() for p in model.parameters()) / 1e6
    log_main(rank, f"[SFT] trainable={n_train:.2f}M / total={n_tot:.2f}M | micro_bs={args.micro_bs} x accum={args.grad_accum} x gpus={world_size} = global_bs={args.micro_bs*args.grad_accum*world_size}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    wb = None
    if is_main and not args.no_wandb:
        try:
            import wandb

            wb = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name,
                config=vars(args),
                tags=["v12", "stage15-sft", resampler_version],
            )
        except Exception as e:
            print(f"[SFT] WARN wandb init failed ({e}); continuing without wandb", flush=True)

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    it = iter(train_loader)
    t0 = time.time()
    best_val = 1e9
    win_lm = deque(maxlen=25)
    win_v = deque(maxlen=25)
    win_a = deque(maxlen=25)
    win_aux = deque(maxlen=25)
    win_xmodal = deque(maxlen=25)
    win_loss = deque(maxlen=25)
    model.train()
    if model.dino is not None:
        model.dino.eval()
    if model.wavlm is not None:
        model.wavlm.eval()

    for step in range(1, args.steps + 1):
        model.train()
        if model.dino is not None:
            model.dino.eval()
        if model.wavlm is not None:
            model.wavlm.eval()
        # warmup + cosine LR
        if step <= args.warmup_steps:
            lr_scale = float(step) / float(max(1, args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_scale

        opt.zero_grad(set_to_none=True)
        acc = {"lm": 0.0, "v": 0.0, "a": 0.0, "aux": 0.0, "xmodal": 0.0, "loss": 0.0}
        n_lm = n_v = n_a = 0
        for _ in range(args.grad_accum):
            try:
                b = next(it)
            except StopIteration:
                it = iter(train_loader)
                b = next(it)
            dv = b["drop_v_mask"].to(device)
            da = b["drop_a_mask"].to(device)
            contig_kwargs = (
                {
                    "contiguous_text_after_sensory": True,
                    "contiguous_text_label_ids": b.get("contiguous_text_label_ids"),
                }
                if args.contiguous_text
                else {}
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if cache_mode:
                    audio_kw = (
                        {"a_ml13": b["a_ml13"].to(device, non_blocking=True)}
                        if b.get("a_ml13") is not None
                        else {"a_feats": b["a_feats"].to(device, non_blocking=True) if b.get("a_feats") is not None else None}
                    )
                    out = model.forward_batch(
                        None, None, b["ticks_per_clip"], b["tick_text_ids"], eot_id,
                        drop_v_mask=dv, drop_a_mask=da, max_seq_len=args.max_seq_len,
                        v_patches_list=b["v_patches_list"], **audio_kw,
                        v_query_div_weight=v_div_w,
                        sensory_ticks=b["sensory_ticks"],
                        tick_text_label_ids=b["tick_text_label_ids"],
                        **contig_kwargs,
                        skip_aux_flow_mask=b.get("skip_aux_flow"),
                    )
                else:
                    out = model.forward_batch(
                        b["frames_list"], b["wavs"].to(device, non_blocking=True),
                        b["ticks_per_clip"], b["tick_text_ids"], eot_id,
                        drop_v_mask=dv, drop_a_mask=da, max_seq_len=args.max_seq_len,
                        v_query_div_weight=v_div_w,
                        sensory_ticks=b["sensory_ticks"],
                        tick_text_label_ids=b["tick_text_label_ids"],
                        **contig_kwargs,
                        skip_aux_flow_mask=b.get("skip_aux_flow"),
                    )
                loss, l_aux = compute_sft_loss(
                    out, args.aux_flow_weight,
                    aux_recon_weight=getattr(args, "aux_recon_weight", 0.0),
                )
                if v_div_w > 0.0 and "l_v_div" in out:
                    loss = loss + v_div_w * out["l_v_div"]
                xmodal_loss = None
                xmodal_stats = {}
                if (
                    float(getattr(args, "aux_xmodal_state_weight", 0.0) or 0.0) > 0.0
                    or float(getattr(args, "aux_xmodal_nce_weight", 0.0) or 0.0) > 0.0
                ):
                    xmodal_loss, xmodal_stats = _run_xmodal_aux_anchor(
                        model, b, device, args, eot_id, cache_mode,
                        contig_kwargs, v_div_w, step,
                    )
                    if xmodal_loss is not None:
                        loss = loss + xmodal_loss
                if not torch.isfinite(loss):
                    log_main(rank, f"[SFT] WARNING non-finite loss at step {step}; skipping micro-batch")
                    continue
                if world_size > 1:
                    loss = loss + 0.0 * sum(p.sum() for p in trainable)
                (loss / args.grad_accum).backward()
            acc["lm"] += float(out["l_lm"].item())
            acc["loss"] += float(loss.item())
            n_lm += 1
            if bool(out["has_v"].item()):
                acc["v"] += float(out["l_v"].item()); n_v += 1
            if bool(out["has_a"].item()):
                acc["a"] += float(out["l_a"].item()); n_a += 1
            acc["aux"] += float(l_aux.item())
            if xmodal_loss is not None and torch.is_tensor(xmodal_loss):
                acc["xmodal"] += float(xmodal_loss.detach().item())

        if world_size > 1:
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        denom = max(1, n_lm)
        avg_lm = acc["lm"] / denom
        avg_loss = acc["loss"] / denom
        win_lm.append(avg_lm)
        win_loss.append(avg_loss)
        win_aux.append(acc["aux"] / denom)
        win_xmodal.append(acc["xmodal"] / denom if acc["xmodal"] else 0.0)
        if n_v:
            win_v.append(acc["v"] / n_v)
        if n_a:
            win_a.append(acc["a"] / n_a)

        if is_main and step % 25 == 0:
            el = time.time() - t0
            log_d = {
                "train/loss": sum(win_loss) / len(win_loss),
                "train/lm_loss": sum(win_lm) / len(win_lm),
                "train/aux_flow_loss": sum(win_aux) / len(win_aux),
                "train/v_flow": sum(win_v) / max(1, len(win_v)),
                "train/a_flow": sum(win_a) / max(1, len(win_a)),
                "train/xmodal_aux": sum(win_xmodal) / max(1, len(win_xmodal)),
                "train/lr": args.lr * lr_scale,
            }
            print(
                f"[v12-sft] step={step:4d}/{args.steps} | lr={args.lr*lr_scale:.2e} | loss={log_d['train/loss']:.4f} | "
                f"lm={log_d['train/lm_loss']:.4f} | aux={log_d['train/aux_flow_loss']:.4f} | "
                f"v={log_d['train/v_flow']:.4f} a={log_d['train/a_flow']:.4f} | "
                f"{el:.1f}s ({el/max(1,step):.2f}s/st)",
                flush=True,
            )
            if wb is not None:
                wb.log(log_d, step=step)

        if step % args.eval_every == 0 or step == args.steps:
            ev = None
            if is_main:
                ev = eval_sft_loss(
                    model, val_loader, eot_id, device, args.max_seq_len,
                    cache_mode=cache_mode, max_batches=args.val_max_batches,
                    contiguous_text=args.contiguous_text,
                    reset_val_streams=wds_mode,
                )
                print(
                    f"\n[v12-sft VAL step={step}] lm={ev['lm_loss']:.4f} ppl={ev['ppl']:.3f} "
                    f"v_flow={ev['v_flow']:.4f} a_flow={ev['a_flow']:.4f} | per_ds={ev['per_dataset']}\n",
                    flush=True,
                )
                if wb is not None:
                    wb.log({
                        "val/lm_loss": ev["lm_loss"],
                        "val/ppl": ev["ppl"],
                        "val/v_flow": ev["v_flow"],
                        "val/a_flow": ev["a_flow"],
                    }, step=step)
                ckpt_obj = make_sft_checkpoint(model, args, step, ev, init_mcfg=init_mcfg)
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.save(ckpt_obj, out_dir / f"step_{step:05d}.pt")
                if ev["lm_loss"] < best_val:
                    best_val = ev["lm_loss"]
                    torch.save(ckpt_obj, out_dir / "best.pt")
                    print(f"[v12-sft] saved best.pt (val lm_loss={best_val:.5f}, ppl={ev['ppl']})", flush=True)
            if world_size > 1:
                dist.barrier()

    if is_main:
        final_val = None
        try:
            final_val = eval_sft_loss(
                model, val_loader, eot_id, device, args.max_seq_len,
                cache_mode=cache_mode, max_batches=args.val_max_batches,
                contiguous_text=args.contiguous_text,
                reset_val_streams=wds_mode,
            )
        except Exception as e:
            print(f"[v12-sft] WARN final eval skipped ({e}); saving final.pt with last val", flush=True)
        final_ckpt = make_sft_checkpoint(model, args, args.steps, final_val, init_mcfg=init_mcfg)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(final_ckpt, out_dir / "final.pt")
        print(f"[v12-sft] saved final.pt (step={args.steps})", flush=True)
    if is_main and wb is not None:
        wb.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
