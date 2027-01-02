#!/usr/bin/env python3
"""Decisive 3-Arm Multimodal -> Text-Output Litmus Test (mimir-19).

Loads a MimirV12Live checkpoint (e.g. v14 step_05000.pt), pre-extracts frozen
DINOv2 + 13-layer WavLM features ONCE per process, runs strictly zero-leakage
fine-tuning for one of three interface arms, and evaluates direct lm_head text
output (option log-likelihood accuracy + macro-F1 + greedy generation exact
match) on:
  Task 1: ESD same-word unseen-speaker emotion (train 0011..0018, test 0019/0020)
          Audio-Present vs Text-Only (mathematical 20% chance check)
  Task 2: MUStARD speaker-disjoint sarcasm (80/20 unseen-speaker test fold)
          Full / Blind / Deaf / Text-only / Swapped counterfactual conditions.

Arms:
  legacy_masks        contiguous_text_after_sensory=False, audio_skip_inject_layer=-1
  clean_text          contiguous_text_after_sensory=True,  audio_skip_inject_layer=-1
  clean_text_midskip  contiguous_text_after_sensory=True,  audio_skip_inject_layer=24

--smoke-test builds an offline tiny synthetic model/features end-to-end and runs
2 steps per arm for fast CPU verification.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION  # noqa: E402
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
    resolve_resampler_version,
)
import train_v12_sft_stage15 as sft  # noqa: E402

ESD_EMOTIONS = ["anger", "happiness", "neutral", "sadness", "surprise"]
ESD_PROMPT = (
    "Question: What emotion is the speaker expressing in their voice? "
    "Choose one: anger, happiness, neutral, sadness, surprise.\nAnswer:"
)
ESD_TARGETS = [" anger", " happiness", " neutral", " sadness", " surprise"]
MUSTARD_PROMPT_TEMPLATE = (
    "Utterance: {transcript}\n"
    "Question: Is the speaker being sarcastic? Answer yes or no.\nAnswer:"
)
MUSTARD_TARGETS = [" no", " yes"]  # index = label (0=no, 1=yes)

ARMS = {
    "legacy_masks": {"contiguous": False, "inject": -1},
    "clean_text": {"contiguous": True, "inject": -1},
    "clean_text_midskip": {"contiguous": True, "inject": None},  # resolved to midskip_layer
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Mimir v14 multimodal -> text-output litmus test")
    ap.add_argument("--init-ckpt", default="checkpoints/v14_step_05000.pt")
    ap.add_argument("--arm", choices=sorted(ARMS.keys()), default="clean_text_midskip")
    ap.add_argument("--task", choices=["esd", "mustard", "both"], default="both")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--aux-recon-weight", type=float, default=0.10)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--out-json", default="docs/results/v14_readout_litmus.json")
    ap.add_argument("--midskip-layer", type=int, default=24)
    ap.add_argument("--smoke-test", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--gen-max-new-tokens", type=int, default=4)
    ap.add_argument("--esd-dir", default="")
    ap.add_argument("--mustard-dir", default="")
    ap.add_argument("--mustard-cache-dir", default="")
    ap.add_argument("--allow-hf-download", action="store_true", default=False)
    ap.add_argument("--no-aud-probe", action="store_true", default=False)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--wandb-project", default="mimir")
    ap.add_argument("--wandb-name", default="")
    ap.add_argument("--no-wandb", action="store_true", default=False)
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _encode(tok, text: str) -> List[int]:
    return [int(x) for x in tok.encode(str(text), add_special_tokens=False)]


def _resolve_arm_cfg(args, model: Optional[MimirV12Live] = None) -> dict:
    base = ARMS[args.arm]
    inject = base["inject"]
    if inject is None:
        inject = int(args.midskip_layer)
    n_layers = 32
    if model is not None:
        n_layers = int(getattr(model.llm.config, "num_hidden_layers", 32))
    if inject >= 0 and n_layers > 0 and inject >= n_layers:
        # Only possible for tiny smoke models; keep a valid layer index.
        inject = min(inject, max(0, n_layers - 2)) if n_layers >= 2 else 0
    return {
        "arm": args.arm,
        "contiguous": bool(base["contiguous"]),
        "audio_skip_inject_layer": int(inject),
        "requested_midskip_layer": int(args.midskip_layer),
    }


def _log(msg: str) -> None:
    print(f"[litmus] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Tiny offline smoke model + synthetic features
# ---------------------------------------------------------------------------
def _save_tiny_smoke_llama(tmpdir: str, vocab: int = 96, hidden: int = 64, layers: int = 32) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmpdir)
    tok_vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, vocab):
        tok_vocab[f"tok{i}"] = i
    tk = Tokenizer(WordLevel(vocab=tok_vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>",
        eos_token="</s>", pad_token="<unk>",
    )
    fast.save_pretrained(tmpdir)


def _create_smoke_model(args, device: torch.device, arm_cfg: dict):
    torch.manual_seed(args.seed)
    tmpdir = tempfile.mkdtemp(prefix="mimir_litmus_smoke_")
    _save_tiny_smoke_llama(tmpdir)
    model = MimirV12Live(
        hf_model_name=tmpdir,
        load_frozen_encoders=False,
        grad_checkpoint=False,
        vision_resampler="v1",
        audio_target_hz=12.0,
        vision_num_queries=4,
        vision_pool_mode="fovea",
        modality_decoupled_norm=True,
        audio_num_layers=2,
        audio_ml_target_mode="all",
        audio_ml_sample_layers=2,
        audio_ml_recon_weight=0.25,
        audio_ml_residual_skip=True,
        audio_skip_inject_layer=arm_cfg["audio_skip_inject_layer"],
    ).float()
    tok = AutoTokenizer.from_pretrained(tmpdir, local_files_only=True)
    model = model.to(device)
    return model, tok, {"smoke": True}


def _smoke_features(model: MimirV12Live, S: int, seed: int, label_shift: float = 0.0) -> dict:
    g = torch.Generator().manual_seed(seed)
    vp = (torch.randn(S, 256, 768, generator=g) * 0.15).to(torch.float16)
    if model.audio_num_layers > 1:
        ml = (torch.randn(S * model.N_A, model.audio_num_layers, 768, generator=g) * 0.15
              + float(label_shift)).to(torch.float16)
        return {"v_patches": vp, "a_ml13": ml, "a_feats": None}
    af = (torch.randn(S * 24, 768, generator=g) * 0.15 + float(label_shift)).to(torch.float16)
    return {"v_patches": vp, "a_ml13": None, "a_feats": af}


def _build_smoke_tasks(model: MimirV12Live, tok, args) -> Dict[str, dict]:
    eos_id = int(tok.eos_token_id)
    prompt_esd = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    targets_esd = [[20 + i] for i in range(5)]
    esd_records = []
    for spk_i in range(10):
        spk = f"{11 + spk_i:04d}"
        for emo in range(5):
            S = 2 + ((spk_i + emo) % 2)
            rec = {
                "id": f"esd_{spk}_{emo}",
                "speaker": spk,
                "label": emo,
                "prompt_ids": prompt_esd,
                "target_ids_all": targets_esd,
                "S": S,
                "features": _smoke_features(model, S, 1000 + spk_i * 17 + emo, label_shift=0.05 * emo),
                "drop_v": True,
            }
            esd_records.append(rec)
    esd_train = [r for r in esd_records if r["speaker"] not in ("0019", "0020")]
    esd_test = [r for r in esd_records if r["speaker"] in ("0019", "0020")]

    prompt_mustard = [3, 4, 5, 6, 7, 8, 9, 10]
    targets_mustard = [[30], [31]]
    mustard_records = []
    for spk_i in range(5):
        spk = f"SMOKE_SPK_{spk_i}"
        for j in range(4):
            label = j % 2
            S = 2 + (j % 2)
            rec = {
                "id": f"mustard_{spk_i}_{j}",
                "speaker": spk,
                "show": f"SHOW_{spk_i}",
                "group": f"SHOW_{spk_i}::{spk}",
                "label": label,
                "text": f"syn transcript {j}",
                "prompt_ids": prompt_mustard,
                "target_ids_all": targets_mustard,
                "S": S,
                "features": _smoke_features(model, S, 5000 + spk_i * 23 + j, label_shift=0.05 * label),
                "drop_v": False,
            }
            mustard_records.append(rec)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    speakers = np.array([r["speaker"] for r in mustard_records])
    idx_tr, idx_te = next(gss.split(mustard_records, [r["label"] for r in mustard_records], speakers))
    mustard_train = [mustard_records[int(i)] for i in idx_tr]
    mustard_test = [mustard_records[int(i)] for i in idx_te]
    tasks = {}
    if args.task in ("esd", "both"):
        tasks["esd"] = {
            "train": esd_train,
            "test": esd_test,
            "n_classes": 5,
            "targets": ESD_TARGETS,
            "protocol": {
                "dataset": "synthetic-smoke ESD",
                "split": "unseen speaker held-out 0019/0020",
                "train_speakers": sorted({r["speaker"] for r in esd_train}),
                "test_speakers": sorted({r["speaker"] for r in esd_test}),
            },
        }
    if args.task in ("mustard", "both"):
        tasks["mustard"] = {
            "train": mustard_train,
            "test": mustard_test,
            "n_classes": 2,
            "targets": MUSTARD_TARGETS,
            "protocol": {
                "dataset": "synthetic-smoke MUStARD",
                "split": "speaker-disjoint 80/20",
                "train_speakers": sorted({r["speaker"] for r in mustard_train}),
                "test_speakers": sorted({r["speaker"] for r in mustard_test}),
            },
        }
    return tasks


# ---------------------------------------------------------------------------
# Real data preparation + frozen feature pre-extraction
# ---------------------------------------------------------------------------
def _audio_ticks(len_samples: int) -> int:
    dur_s = max(0.5, min(10.0, len_samples / 16000.0))
    return max(2, min(20, int(math.ceil(dur_s * 2.0 - 1e-6))))


@torch.inference_mode()
def _extract_audio_feats(model: MimirV12Live, wav_np_batch: np.ndarray, S: int, device: torch.device):
    wav_t = torch.from_numpy(wav_np_batch.astype(np.float32)).to(device)
    if int(model.audio_num_layers) > 1:
        raw = model.extract_live_audio_ml13(wav_t, S)  # [B, S*N_A, L, 768] float32
        return {"a_ml13": raw.detach().cpu().to(torch.float16), "a_feats": None}
    h48, _ = model.extract_live_audio(wav_t, S)
    return {"a_ml13": None, "a_feats": h48.detach().cpu().to(torch.float16)}


@torch.inference_mode()
def _extract_vision_feats(model: MimirV12Live, frames_batch: torch.Tensor, device: torch.device):
    """frames [B,T,3,224,224] -> patches [B,T,256,768] fp16."""
    B, T = frames_batch.shape[0], frames_batch.shape[1]
    flat = frames_batch.reshape(B * T, 3, 224, 224).float().to(device)
    patches, _ = model.extract_live_vision(flat)
    patches = patches.detach().cpu().reshape(B, T, 256, 768)
    if patches.dtype != torch.float16:
        patches = patches.to(torch.float16)
    return patches


def _load_esd_dataset(args):
    from datasets import Audio, load_dataset

    cands = []
    if args.esd_dir:
        cands.append(Path(args.esd_dir).expanduser())
    cands += [ROOT / "data" / "eval_esd", Path("data/eval_esd")]
    for p in cands:
        if p.exists() and p.is_dir():
            try:
                from datasets import load_from_disk

                ds = load_from_disk(str(p))
                if hasattr(ds, "keys") and "train" in ds:
                    ds = ds["train"]
                _log(f"ESD loaded from local disk {p}")
                return ds
            except Exception:
                pass
    ds = load_dataset("jspaulsen/esd", split="train")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    return ds


def _decode_wav_16k(aud) -> np.ndarray:
    import soundfile as sf

    if isinstance(aud, dict) and aud.get("array") is not None:
        arr = np.asarray(aud["array"], dtype=np.float32)
        sr = int(aud.get("sampling_rate", 16000))
    else:
        raw = aud["bytes"] if isinstance(aud, dict) else aud
        arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        arr = F.interpolate(
            t, size=max(1, int(round(len(arr) * 16000.0 / sr))), mode="linear", align_corners=False
        ).squeeze().numpy()
    return arr.astype(np.float32)[: 16000 * 10]


def prepare_esd_task(args, model: MimirV12Live, tok, device: torch.device) -> dict:
    from probe_v12_audio_prosody import select_same_transcript_rows

    t0 = time.time()
    ds = _load_esd_dataset(args)
    row_info, speakers, n_valid = select_same_transcript_rows(ds, n_transcripts=16, seed=args.seed)
    prompt_ids = _encode(tok, ESD_PROMPT)
    target_ids_all = [_encode(tok, t) for t in ESD_TARGETS]
    eos_id = int(tok.eos_token_id)

    raw_records = []
    for idx, tr, spk, emo, emo_id in row_info:
        row = ds[int(idx)]
        wav = _decode_wav_16k(row["audio"])
        if len(wav) < 3200:
            continue
        S = _audio_ticks(len(wav))
        n_samp = S * 8000
        w = np.zeros(n_samp, dtype=np.float32)
        m = min(len(wav), n_samp)
        w[:m] = wav[:m]
        raw_records.append({
            "id": f"esd_{spk}_{emo}_{len(raw_records)}",
            "speaker": spk,
            "emotion": emo,
            "label": int(emo_id),
            "transcript": str(tr),
            "S": int(S),
            "wav": w,
        })
    # Extract audio features once, bucketed by tick length.
    buckets: Dict[int, List[int]] = {}
    for i, r in enumerate(raw_records):
        buckets.setdefault(r["S"], []).append(i)
    n_extracted = 0
    for S, idxs in sorted(buckets.items()):
        for j in range(0, len(idxs), 16):
            sub = idxs[j : j + 16]
            wavs = np.stack([raw_records[i]["wav"] for i in sub], axis=0)
            feats = _extract_audio_feats(model, wavs, S, device)
            for k, i in enumerate(sub):
                rec = raw_records[i]
                rec["features"] = {
                    "v_patches": None,
                    "a_ml13": feats["a_ml13"][k] if feats["a_ml13"] is not None else None,
                    "a_feats": feats["a_feats"][k] if feats["a_feats"] is not None else None,
                }
                rec["prompt_ids"] = prompt_ids
                rec["target_ids_all"] = target_ids_all
                rec["drop_v"] = True
                rec.pop("wav", None)
                n_extracted += 1
    train_recs = [r for r in raw_records if r["speaker"] not in ("0019", "0020")]
    test_recs = [r for r in raw_records if r["speaker"] in ("0019", "0020")]
    train_speakers = sorted({r["speaker"] for r in train_recs})
    test_speakers = sorted({r["speaker"] for r in test_recs})
    if set(train_speakers) & set(test_speakers):
        raise RuntimeError("ESD speaker leakage detected")
    _log(
        f"ESD ready: train={len(train_recs)} speakers={train_speakers} "
        f"test={len(test_recs)} speakers={test_speakers} "
        f"transcripts={len(set(r['transcript'] for r in raw_records))} ({time.time()-t0:.1f}s)"
    )
    return {
        "train": train_recs,
        "test": test_recs,
        "n_classes": len(ESD_EMOTIONS),
        "targets": ESD_TARGETS,
        "protocol": {
            "dataset": "ESD (jspaulsen/esd)",
            "split": "strict unseen-speaker: train 0011..0018 (8 speakers), test 0019/0020 (2 speakers)",
            "n_transcript_groups": int(len(set(r["transcript"] for r in raw_records))),
            "valid_parallel_transcripts": int(n_valid),
            "train_speakers": train_speakers,
            "test_speakers": test_speakers,
            "text_prior_chance_acc": 0.20,
        },
    }


def prepare_mustard_task(args, model: MimirV12Live, tok, device: torch.device) -> dict:
    from probe_v12_av_affect import build_mustard_records, decode_media_clip

    t0 = time.time()
    cache_dir = (
        Path(args.mustard_cache_dir).expanduser()
        if args.mustard_cache_dir
        else (Path.home() / ".cache" / "mimir" / "mustard")
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    mustard_dir = Path(args.mustard_dir).expanduser() if args.mustard_dir else None
    if mustard_dir is not None and not mustard_dir.exists():
        raise FileNotFoundError(f"--mustard-dir does not exist: {mustard_dir}")
    allow_hf = bool(args.allow_hf_download or mustard_dir is None)
    records = build_mustard_records(
        mustard_dir, cache_dir, allow_hf_download=allow_hf,
        max_samples=0, seed=args.seed, text_mode="context_utterance", max_ticks=20,
    )
    target_ids_all = [_encode(tok, t) for t in MUSTARD_TARGETS]

    # Decode + extract features grouped by tick count.
    buckets: Dict[int, List[int]] = {}
    for i, r in enumerate(records):
        buckets.setdefault(int(r["n_ticks"]), []).append(i)
    for S, idxs in sorted(buckets.items()):
        for j in range(0, len(idxs), 8):
            sub = idxs[j : j + 8]
            frames_list = []
            wav_list = []
            for i in sub:
                frames, wav, _valid = decode_media_clip(str(records[i]["clip_path"]), S)
                frames_list.append(frames)
                wav_list.append(wav[: S * 8000])
            frames_batch = torch.stack(frames_list, dim=0)
            wav_np = np.stack(wav_list, axis=0)
            v_feats = _extract_vision_feats(model, frames_batch, device)
            a_feats = _extract_audio_feats(model, wav_np, S, device)
            for k, i in enumerate(sub):
                rec = records[i]
                transcript = str(rec.get("text", "") or "")
                rec["prompt_ids"] = _encode(tok, MUSTARD_PROMPT_TEMPLATE.format(transcript=transcript))
                rec["target_ids_all"] = target_ids_all
                rec["label"] = int(rec["label"])
                rec["S"] = int(S)
                rec["features"] = {
                    "v_patches": v_feats[k],
                    "a_ml13": a_feats["a_ml13"][k] if a_feats["a_ml13"] is not None else None,
                    "a_feats": a_feats["a_feats"][k] if a_feats["a_feats"] is not None else None,
                }
                rec["drop_v"] = False
    # Speaker-disjoint 80/20 split (zero speaker overlap, deterministic).
    speakers = np.array([str(r.get("speaker", "UNKNOWN")) for r in records])
    labels = np.array([int(r["label"]) for r in records])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    idx_tr, idx_te = next(gss.split(records, labels, speakers))
    train_recs = [records[int(i)] for i in idx_tr]
    test_recs = [records[int(i)] for i in idx_te]
    train_sp = sorted({str(r.get("speaker", "UNKNOWN")) for r in train_recs})
    test_sp = sorted({str(r.get("speaker", "UNKNOWN")) for r in test_recs})
    if set(train_sp) & set(test_sp):
        raise RuntimeError("MUStARD speaker leakage detected")
    _log(
        f"MUStARD ready: train={len(train_recs)} test={len(test_recs)} "
        f"speakers train={len(train_sp)} test={len(test_sp)} ({time.time()-t0:.1f}s)"
    )
    return {
        "train": train_recs,
        "test": test_recs,
        "n_classes": 2,
        "targets": MUSTARD_TARGETS,
        "protocol": {
            "dataset": "MUStARD (MichiganNLP/MUStARD)",
            "split": "strict speaker-disjoint 80/20 (GroupShuffleSplit by speaker)",
            "train_speakers": train_sp,
            "test_speakers": test_sp,
            "n_test_pos": int(sum(r["label"] for r in test_recs)),
            "n_test_neg": int(sum(1 - r["label"] for r in test_recs)),
        },
    }


# ---------------------------------------------------------------------------
# Feature adaptation / collation / packing
# ---------------------------------------------------------------------------
def _adapt_features(feat: dict, S_target: int, model: MimirV12Live) -> dict:
    vp = feat.get("v_patches")
    if vp is not None:
        if int(vp.shape[0]) >= S_target:
            vp2 = vp[:S_target]
        else:
            reps = [vp] + [vp[-1:].expand(S_target - int(vp.shape[0]), -1, -1)]
            vp2 = torch.cat(reps, dim=0)
    else:
        vp2 = None
    if model.audio_num_layers > 1:
        a = feat.get("a_ml13")
        need = S_target * model.N_A
        if a is not None:
            if int(a.shape[0]) >= need:
                a2 = a[:need]
            else:
                reps = [a] + [a[-1:].expand(need - int(a.shape[0]), -1, -1)]
                a2 = torch.cat(reps, dim=0)
        else:
            a2 = None
        return {"v_patches": vp2, "a_ml13": a2, "a_feats": None}
    a = feat.get("a_feats")
    need = S_target * 24
    if a is not None:
        if int(a.shape[0]) >= need:
            a2 = a[:need]
        else:
            reps = [a] + [a[-1:].expand(need - int(a.shape[0]), -1)]
            a2 = torch.cat(reps, dim=0)
    else:
        a2 = None
    return {"v_patches": vp2, "a_ml13": None, "a_feats": a2}


def _collate_feature_batch(items: List[dict], model: MimirV12Live) -> dict:
    B = len(items)
    S_max = max(int(it["S"]) for it in items)
    v_list = []
    if model.audio_num_layers > 1:
        L = int(model.audio_num_layers)
        max_frames = S_max * model.N_A
        a_ml = torch.zeros(B, max_frames, L, 768, dtype=torch.float16)
        for i, it in enumerate(items):
            f = it["features"]
            vp = f.get("v_patches")
            v_list.append(vp if vp is not None else None)
            a = f.get("a_ml13")
            if a is not None and max_frames > 0:
                n = min(int(a.shape[0]), max_frames)
                a_ml[i, :n] = a[:n].to(torch.float16)
        return {"v_patches_list": v_list, "a_ml13": a_ml, "a_feats": None}
    max_frames = S_max * 24
    a_f = torch.zeros(B, max_frames, 768, dtype=torch.float16)
    for i, it in enumerate(items):
        f = it["features"]
        vp = f.get("v_patches")
        v_list.append(vp if vp is not None else None)
        a = f.get("a_feats")
        if a is not None and max_frames > 0:
            n = min(int(a.shape[0]), max_frames)
            a_f[i, :n] = a[:n].to(torch.float16)
    return {"v_patches_list": v_list, "a_ml13": None, "a_feats": a_f}


def _run_forward(
    model: MimirV12Live,
    items: List[dict],
    arm_cfg: dict,
    eot_id: int,
    max_seq_len: int,
    device: torch.device,
    drop_v: Optional[List[bool]] = None,
    drop_a: Optional[List[bool]] = None,
):
    B = len(items)
    feats = _collate_feature_batch(items, model)
    v_list = [v.to(device) if (v is not None and torch.is_tensor(v)) else None for v in feats["v_patches_list"]]
    audio_kw = {}
    if feats["a_ml13"] is not None:
        audio_kw["a_ml13"] = feats["a_ml13"].to(device)
    else:
        audio_kw["a_feats"] = feats["a_feats"].to(device) if feats["a_feats"] is not None else None
    dv = torch.tensor(drop_v if drop_v is not None else [bool(it.get("drop_v", False)) for it in items], dtype=torch.bool, device=device)
    da = torch.tensor(drop_a if drop_a is not None else [bool(it.get("drop_a", False)) for it in items], dtype=torch.bool, device=device)
    kwargs = {}
    if arm_cfg["contiguous"]:
        kwargs["contiguous_text_after_sensory"] = True
        kwargs["contiguous_text_label_ids"] = [it.get("contiguous_labels") for it in items]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with amp_ctx:
        return model.forward_batch(
            None, None,
            [int(it["ticks_per_clip"]) for it in items],
            [it["tick_text_ids"] for it in items],
            eot_id,
            drop_v_mask=dv,
            drop_a_mask=da,
            max_seq_len=max_seq_len,
            v_patches_list=v_list,
            **audio_kw,
            sensory_ticks=[int(it["S"]) for it in items],
            tick_text_label_ids=[it["tick_text_label_ids"] for it in items],
            **kwargs,
        )


def _truncate_prompt(prompt_ids: List[int], S: int, n_sensory: int, target_len: int,
                     max_seq_len: int, contiguous: bool) -> List[int]:
    if contiguous:
        budget = max_seq_len - S * (n_sensory + 1) - target_len - 1
    else:
        # Legacy adds N_SENSORY+1 dummy/BOT per text chunk tick.
        budget = max_seq_len - S * (n_sensory + 1) - target_len - 4 * (n_sensory + 1)
    if budget >= len(prompt_ids):
        return prompt_ids
    if budget <= 0:
        return prompt_ids[:1]
    return prompt_ids[-int(budget):]


def _prepare_train_item(model: MimirV12Live, rec: dict, arm_cfg: dict, eos_id: int,
                        max_seq_len: int) -> dict:
    S = int(rec["S"])
    prompt_ids = list(rec["prompt_ids"])
    target_ids = list(rec["target_ids_all"][int(rec["label"])])
    prompt_ids = _truncate_prompt(
        prompt_ids, S, model.N_SENSORY, len(target_ids), max_seq_len, arm_cfg["contiguous"]
    )
    if arm_cfg["contiguous"]:
        flat, labels = sft.build_contiguous_sft_text(prompt_ids, target_ids, eos_id)
        item = {
            "S": S,
            "features": rec["features"],
            "drop_v": bool(rec.get("drop_v", False)),
            "drop_a": False,
            "tick_text_ids": [[] for _ in range(S)] + [flat],
            "tick_text_label_ids": [[-100] for _ in range(S)] + [labels],
            "contiguous_labels": labels,
            "ticks_per_clip": S + 1,
        }
    else:
        chunks, chunk_labels = sft.build_sft_text_ticks(
            prompt_ids, target_ids, eos_id, max_w_per_tick=model.max_w_per_tick
        )
        item = {
            "S": S,
            "features": rec["features"],
            "drop_v": bool(rec.get("drop_v", False)),
            "drop_a": False,
            "tick_text_ids": [[] for _ in range(S)] + chunks,
            "tick_text_label_ids": [[-100] for _ in range(S)] + chunk_labels,
            "contiguous_labels": None,
            "ticks_per_clip": S + len(chunks),
        }
    return item


def _prepare_eval_item(
    model: MimirV12Live,
    features: dict,
    S: int,
    prompt_ids: List[int],
    target_ids: List[int],
    target_ids_all: List[List[int]],
    arm_cfg: dict,
    eos_id: int,
    max_seq_len: int,
    score_candidate: bool = True,
) -> dict:
    P = len(prompt_ids)
    K = len(target_ids)
    if arm_cfg["contiguous"]:
        flat = list(prompt_ids) + (list(target_ids) if score_candidate else [])
        if score_candidate:
            labels = [-100] * len(flat)
            for j in range(max(0, P - 1), len(flat) - 1):
                labels[j] = flat[j + 1]
            active_positions = [S * (model.N_SENSORY + 1) + j for j in range(P - 1, P + K - 1)]
            active_targets = list(target_ids)
        else:
            labels = [-100] * len(flat)
            active_positions = []
            active_targets = []
        item = {
            "S": S,
            "features": features,
            "drop_v": False,
            "drop_a": False,
            "tick_text_ids": [[] for _ in range(S)] + [flat],
            "tick_text_label_ids": [[-100] for _ in range(S)] + [labels],
            "contiguous_labels": labels,
            "ticks_per_clip": S + 1,
            "active_positions": active_positions,
            "active_targets": active_targets,
            "text_flat": flat,
        }
    else:
        flat = list(prompt_ids) + (list(target_ids) if score_candidate else [])
        chunks = sft.chunk_ids(flat, model.max_w_per_tick)
        tick_text_ids = [[] for _ in range(S)] + chunks
        if score_candidate:
            # Target labels only on the candidate tokens (exclude final <eos>).
            labels_chunks = []
            # Global offset in flat tokens for each chunk.
            g0 = 0
            for c in chunks:
                L = len(c)
                labs = [-100] * (1 + L)
                # Slot 0 (BOT) predicts c[0]; slot i predicts c[i] (flat g0+i).
                # The final slot (token c[L-1]) predicts eos/-100 in legacy
                # packing, so it is not part of candidate log-likelihood scoring.
                for slot in range(L):
                    target_flat_idx = g0 + slot
                    if P <= target_flat_idx < P + K:
                        labs[slot] = flat[target_flat_idx]
                labels_chunks.append(labs)
                g0 += L
            tick_text_label_ids = [[-100] for _ in range(S)] + labels_chunks
            # Compute sequence positions of active label slots.
            pos = S * (model.N_SENSORY + 1)
            active_positions: List[int] = []
            active_targets: List[int] = []
            for c, labs in zip(chunks, labels_chunks):
                L = len(c)
                for slot in range(1 + L):
                    if labs[slot] != -100:
                        active_positions.append(pos + model.N_SENSORY + slot)
                        active_targets.append(int(labs[slot]))
                pos += model.N_SENSORY + 1 + L
        else:
            labels_chunks = [[-100] * (1 + len(c)) for c in chunks]
            tick_text_label_ids = [[-100] for _ in range(S)] + labels_chunks
            active_positions = []
            active_targets = []
        item = {
            "S": S,
            "features": features,
            "drop_v": False,
            "drop_a": False,
            "tick_text_ids": tick_text_ids,
            "tick_text_label_ids": tick_text_label_ids,
            "contiguous_labels": None,
            "ticks_per_clip": S + len(chunks),
            "active_positions": active_positions,
            "active_targets": active_targets,
            "text_flat": flat,
        }
    return item


def _logits_and_last_positions(
    model: MimirV12Live,
    items: List[dict],
    arm_cfg: dict,
    eot_id: int,
    max_seq_len: int,
    device: torch.device,
    drop_v: List[bool],
    drop_a: List[bool],
    mode: str,
):
    """Return per-item log-probs (mode='logprob') or last-token logits (mode='last')."""
    out = _run_forward(
        model, items, arm_cfg, eot_id, max_seq_len, device,
        drop_v=drop_v, drop_a=drop_a,
    )
    h = out["h"].float()
    results = []
    if mode == "logprob":
        for bi, it in enumerate(items):
            pos = it.get("active_positions") or []
            tgts = it.get("active_targets") or []
            if not pos:
                results.append(float("-inf"))
                continue
            valid = [(p, t) for p, t in zip(pos, tgts) if 0 <= p < h.shape[1]]
            if not valid:
                results.append(float("-inf"))
                continue
            ps = torch.tensor([p for p, _ in valid], dtype=torch.long, device=h.device)
            ts = torch.tensor([t for _, t in valid], dtype=torch.long, device=h.device)
            logits = model.decode_lm_logits(h[bi, ps]).float()
            lp = F.log_softmax(logits, dim=-1).gather(1, ts.unsqueeze(1)).sum().item()
            results.append(float(lp))
    else:
        for bi, it in enumerate(items):
            if arm_cfg["contiguous"]:
                last_pos = int(it["S"]) * (model.N_SENSORY + 1) + len(it["text_flat"]) - 1
            else:
                pos = int(it["S"]) * (model.N_SENSORY + 1)
                for c in it["tick_text_ids"][int(it["S"]):]:
                    pos += model.N_SENSORY + 1 + len(c)
                last_pos = pos - 1
            last_pos = max(0, min(int(last_pos), h.shape[1] - 1))
            logits = model.decode_lm_logits(h[bi, last_pos : last_pos + 1]).float()
            results.append(logits[0])
    return results


# ---------------------------------------------------------------------------
# Training + evaluation
# ---------------------------------------------------------------------------
def _macro_f1(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> float:
    if not y_true:
        return 0.0
    return float(f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0))


def _metrics_block(y_true, y_pred, logprobs_mat, gen_exact, targets, n_classes) -> dict:
    acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
    per_class = {}
    for ci in range(n_classes):
        idx = [i for i, y in enumerate(y_true) if int(y) == ci]
        if idx:
            per_class[targets[ci].strip()] = {
                "n": len(idx),
                "accuracy": float(np.mean([1.0 if int(y_pred[i]) == ci else 0.0 for i in idx])),
            }
    mean_lp = None
    if logprobs_mat:
        try:
            arr = np.asarray(logprobs_mat, dtype=np.float32)
            mean_lp = float(arr[[i for i, y in enumerate(y_true)], [int(y) for y in y_true]].mean())
        except Exception:
            mean_lp = None
    return {
        "n": len(y_true),
        "accuracy": round(acc, 5),
        "option_loglik_accuracy": round(acc, 5),
        "macro_f1": round(_macro_f1(y_true, y_pred, n_classes), 5),
        "generation_exact_match": round(float(np.mean(gen_exact)) if gen_exact else 0.0, 5),
        "mean_target_logprob": round(mean_lp, 5) if mean_lp is not None else None,
        "per_class": per_class,
    }


@torch.inference_mode()
def _greedy_generate(
    model: MimirV12Live,
    records: List[dict],
    arm_cfg: dict,
    features_for: List[dict],
    S_for: List[int],
    drop_v: bool,
    drop_a: bool,
    tok,
    eos_id: int,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
    batch_size: int = 32,
) -> List[str]:
    model.eval()
    generated: List[List[int]] = [[] for _ in records]
    done = [False] * len(records)
    for _step in range(max_new_tokens):
        active = [i for i in range(len(records)) if not done[i]]
        if not active:
            break
        for j in range(0, len(active), batch_size):
            sub = active[j : j + batch_size]
            items = []
            for i in sub:
                prompt = list(records[i]["prompt_ids"])
                flat = prompt + generated[i]
                P = len(prompt)
                features = features_for[i]
                S = int(S_for[i])
                # Trim prompt if needed to respect max_seq_len.
                over = S * (model.N_SENSORY + 1) + len(flat) - max_seq_len + 8
                if over > 0 and len(prompt) > 1:
                    keep = max(1, len(prompt) - over)
                    prompt = prompt[-keep:]
                    flat = prompt + generated[i]
                item = _prepare_eval_item(
                    model, features, S, prompt, [], records[i]["target_ids_all"],
                    arm_cfg, eos_id, max_seq_len, score_candidate=False,
                )
                item["text_flat"] = flat
                if not arm_cfg["contiguous"]:
                    chunks = sft.chunk_ids(flat, model.max_w_per_tick)
                    item["tick_text_ids"] = [[] for _ in range(S)] + chunks
                    item["tick_text_label_ids"] = [[-100] for _ in range(S)] + [
                        [-100] * (1 + len(c)) for c in chunks
                    ]
                    item["ticks_per_clip"] = S + len(chunks)
                items.append(item)
            logits_list = _logits_and_last_positions(
                model, items, arm_cfg, eos_id, max_seq_len, device,
                drop_v=[drop_v] * len(items), drop_a=[drop_a] * len(items), mode="last",
            )
            for local_k, i in enumerate(sub):
                nxt = int(torch.argmax(logits_list[local_k]).item())
                generated[i].append(nxt)
                if nxt == eos_id or len(generated[i]) >= max_new_tokens:
                    done[i] = True
    out_texts = []
    for ids in generated:
        try:
            out_texts.append(tok.decode(ids, skip_special_tokens=True).strip())
        except Exception:
            out_texts.append("")
    return out_texts


@torch.inference_mode()
def evaluate_task(
    model: MimirV12Live,
    task_name: str,
    task: dict,
    arm_cfg: dict,
    args,
    tok,
    eos_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    model.eval()
    records = task["test"]
    targets = task["targets"]
    n_classes = int(task["n_classes"])
    target_ids_all = records[0]["target_ids_all"] if records else [[] for _ in range(n_classes)]

    if task_name == "esd":
        conditions = {
            "Audio-Present": {"drop_v": True, "drop_a": False, "swap": False},
            "Text-Only": {"drop_v": True, "drop_a": True, "swap": False},
        }
    else:
        conditions = {
            "Full": {"drop_v": False, "drop_a": False, "swap": False},
            "Blind": {"drop_v": True, "drop_a": False, "swap": False},
            "Deaf": {"drop_v": False, "drop_a": True, "swap": False},
            "Text-only": {"drop_v": True, "drop_a": True, "swap": False},
            "Swapped": {"drop_v": False, "drop_a": False, "swap": True},
        }

    # Deterministic pair-swap donors (next clip in the same held-out fold).
    swapped_features = []
    swapped_S = []
    for i, rec in enumerate(records):
        donor = records[(i + 1) % len(records)] if len(records) > 1 else rec
        S = int(rec["S"])
        swapped_features.append(_adapt_features(donor["features"], S, model))
        swapped_S.append(S)

    final = {}
    for cond_name, cond in conditions.items():
        feats_for = swapped_features if cond["swap"] else [r["features"] for r in records]
        S_for = swapped_S if cond["swap"] else [int(r["S"]) for r in records]
        # Option log-likelihood scoring for every (clip, candidate).
        flat_items = []
        flat_meta = []
        for ri, rec in enumerate(records):
            prompt = _truncate_prompt(
                list(rec["prompt_ids"]), int(S_for[ri]), model.N_SENSORY,
                max(len(x) for x in target_ids_all), args.max_seq_len, arm_cfg["contiguous"],
            )
            for ci in range(n_classes):
                item = _prepare_eval_item(
                    model, feats_for[ri], int(S_for[ri]), prompt, target_ids_all[ci],
                    target_ids_all, arm_cfg, eos_id, args.max_seq_len, score_candidate=True,
                )
                item["drop_v"] = bool(cond["drop_v"] or rec.get("drop_v", False))
                item["drop_a"] = bool(cond["drop_a"])
                flat_items.append(item)
                flat_meta.append((ri, ci))
        logprobs = []
        for j in range(0, len(flat_items), batch_size):
            sub_items = flat_items[j : j + batch_size]
            sub_meta = flat_meta[j : j + batch_size]
            vals = _logits_and_last_positions(
                model, sub_items, arm_cfg, eos_id, args.max_seq_len, device,
                drop_v=[it["drop_v"] for it in sub_items],
                drop_a=[it["drop_a"] for it in sub_items],
                mode="logprob",
            )
            for (ri, ci), val in zip(sub_meta, vals):
                while len(logprobs) <= ri:
                    logprobs.append([float("-inf")] * n_classes)
                logprobs[ri][ci] = float(val)
        y_true = [int(r["label"]) for r in records]
        y_pred = [int(np.argmax(logprobs[i])) for i in range(len(records))]
        # Greedy generation under the exact same condition.
        gen_feats = swapped_features if cond["swap"] else [r["features"] for r in records]
        gen_texts = _greedy_generate(
            model, records, arm_cfg, gen_feats, S_for,
            drop_v=bool(cond["drop_v"]), drop_a=bool(cond["drop_a"]),
            tok=tok, eos_id=eos_id, max_new_tokens=args.gen_max_new_tokens,
            max_seq_len=args.max_seq_len, device=device, batch_size=batch_size,
        )
        gen_exact = []
        for i, txt in enumerate(gen_texts):
            gold = targets[int(records[i]["label"])].strip()
            gen_exact.append(1.0 if txt.strip().lower() == gold.strip().lower() else 0.0)
        block = _metrics_block(y_true, y_pred, logprobs, gen_exact, targets, n_classes)
        block["generated_samples"] = gen_texts[: min(12, len(gen_texts))]
        final[cond_name] = block
        _log(
            f"{task_name} [{cond_name}] n={len(records)} acc={block['accuracy']:.4f} "
            f"f1={block['macro_f1']:.4f} gen_exact={block['generation_exact_match']:.4f}"
        )
    return final


@torch.inference_mode()
def run_aud_probe(
    model: MimirV12Live,
    task: dict,
    arm_cfg: dict,
    args,
    eos_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> Optional[dict]:
    """Frozen-checkpoint AUD mean-hidden linear probe on the exact ESD test fold."""
    try:
        model.eval()
        train_recs = task["train"]
        test_recs = task["test"]

        def extract_hidden(records):
            X = []
            for j in range(0, len(records), batch_size):
                sub = records[j : j + batch_size]
                items = []
                for rec in sub:
                    S = int(rec["S"])
                    prompt = list(rec["prompt_ids"])
                    P = len(prompt)
                    if arm_cfg["contiguous"]:
                        flat = prompt
                        labs = [-100] * len(flat)
                        item = {
                            "S": S,
                            "features": rec["features"],
                            "tick_text_ids": [[] for _ in range(S)] + [flat],
                            "tick_text_label_ids": [[-100] for _ in range(S)] + [labs],
                            "contiguous_labels": labs,
                            "ticks_per_clip": S + 1,
                            "drop_v": True,
                            "drop_a": False,
                        }
                    else:
                        chunks = sft.chunk_ids(prompt, model.max_w_per_tick)
                        item = {
                            "S": S,
                            "features": rec["features"],
                            "tick_text_ids": [[] for _ in range(S)] + chunks,
                            "tick_text_label_ids": [[-100] for _ in range(S)] + [
                                [-100] * (1 + len(c)) for c in chunks
                            ],
                            "contiguous_labels": None,
                            "ticks_per_clip": S + len(chunks),
                            "drop_v": True,
                            "drop_a": False,
                        }
                    items.append(item)
                out = _run_forward(
                    model, items, arm_cfg, eos_id, args.max_seq_len, device,
                    drop_v=[True] * len(items), drop_a=[False] * len(items),
                )
                h = out["h"].float()
                for bi, item in enumerate(items):
                    S = int(item["S"])
                    pos = []
                    for t in range(S):
                        base = t * (model.N_SENSORY + 1)
                        pos.extend(range(base + model.N_V, base + model.N_SENSORY))
                    pos = [p for p in pos if p < h.shape[1]]
                    X.append(h[bi, pos].mean(dim=0).cpu().numpy() if pos else np.zeros(h.shape[-1], dtype=np.float32))
            return np.stack(X, axis=0) if X else np.zeros((0, model.d_model), dtype=np.float32)

        Xtr = extract_hidden(train_recs)
        Xte = extract_hidden(test_recs)
        ytr = np.array([int(r["label"]) for r in train_recs], dtype=np.int64)
        yte = np.array([int(r["label"]) for r in test_recs], dtype=np.int64)
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=0.1)
        clf.fit(scaler.transform(Xtr), ytr)
        pred = clf.predict(scaler.transform(Xte))
        return {
            "protocol": "frozen-checkpoint AUD mean hidden probe on exact same speaker-disjoint test fold",
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
            "accuracy": round(float(accuracy_score(yte, pred)), 5),
            "macro_f1": round(float(f1_score(yte, pred, average="macro", zero_division=0)), 5),
        }
    except Exception as e:
        return {"error": str(e)}


def train_all_tasks(
    model: MimirV12Live,
    tasks: Dict[str, dict],
    arm_cfg: dict,
    args,
    tok,
    eos_id: int,
    device: torch.device,
    wb=None,
) -> Dict[str, List[dict]]:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = random.Random(args.seed)
    train_pool = []
    # Per-task record tagging keeps evaluation scoped to active tasks.
    for name, task in tasks.items():
        for rec in task["train"]:
            train_pool.append((name, rec))
    if not train_pool:
        raise RuntimeError("No training records available")
    order: List[int] = []
    history: Dict[str, List[dict]] = {name: [] for name in tasks}
    t0 = time.time()

    for step in range(1, int(args.steps) + 1):
        model.train()
        if getattr(model, "dino", None) is not None:
            model.dino.eval()
        if getattr(model, "wavlm", None) is not None:
            model.wavlm.eval()
        batch = []
        if not order:
            order = list(range(len(train_pool)))
            rng.shuffle(order)
        while len(batch) < int(args.bs):
            if not order:
                order = list(range(len(train_pool)))
                rng.shuffle(order)
            batch.append(train_pool[order.pop()])
        items = [
            _prepare_train_item(model, rec, arm_cfg, eos_id, args.max_seq_len)
            for _name, rec in batch
        ]
        opt.zero_grad(set_to_none=True)
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False)
        with ctx:
            out = _run_forward(
                model, items, arm_cfg, eos_id, args.max_seq_len, device,
                drop_v=[it["drop_v"] for it in items],
                drop_a=[it["drop_a"] for it in items],
            )
            loss = out["l_lm"]
            if float(args.aux_recon_weight) > 0.0 and "l_a_recon" in out:
                loss = loss + float(args.aux_recon_weight) * out["l_a_recon"]
        if not torch.isfinite(loss):
            _log(f"WARNING non-finite loss at step {step}; skipping")
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step == 1 or step % 25 == 0:
            _log(
                f"step={step}/{args.steps} loss={float(loss.item()):.4f} "
                f"lm={float(out['l_lm'].item()):.4f} ({time.time()-t0:.1f}s)"
            )
        if wb is not None:
            try:
                wb.log({
                    "train/loss": float(loss.item()),
                    "train/lm_loss": float(out["l_lm"].item()),
                    "train/aux_recon": float(out["l_a_recon"].item()) if "l_a_recon" in out else 0.0,
                    "train/lr": float(args.lr),
                }, step=step)
            except Exception:
                pass
        if step % int(args.eval_every) == 0 or step == int(args.steps):
            for name, task in tasks.items():
                res = evaluate_task(model, name, task, arm_cfg, args, tok, eos_id, device)
                history[name].append({"step": int(step), **res})
                if wb is not None:
                    try:
                        flat = {}
                        for cname, cblock in res.items():
                            flat[f"eval/{name}/{cname}/accuracy"] = cblock["accuracy"]
                            flat[f"eval/{name}/{cname}/macro_f1"] = cblock["macro_f1"]
                            flat[f"eval/{name}/{cname}/gen_exact"] = cblock["generation_exact_match"]
                        wb.log(flat, step=step)
                    except Exception:
                        pass
            model.train()
    return history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    if args.smoke_test:
        args.steps = min(int(args.steps), 2)
        args.eval_every = min(int(args.eval_every), max(1, args.steps))
        args.bs = max(1, min(int(args.bs), 4))
        args.no_wandb = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    _log(f"arm={args.arm} task={args.task} smoke={args.smoke_test} device={device}")

    # Build model for arm first (needed to know effective inject layer in smoke).
    provisional_cfg = _resolve_arm_cfg(args)
    if args.smoke_test:
        model, tok, load_info = _create_smoke_model(args, device, provisional_cfg)
        arm_cfg = _resolve_arm_cfg(args, model)
        model.audio_skip_inject_layer = arm_cfg["audio_skip_inject_layer"]
    else:
        ckpt_path = Path(args.init_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"--init-ckpt not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state = ckpt.get("state", ckpt) if isinstance(ckpt, dict) else ckpt
        mcfg = resolve_model_config(ckpt)
        resampler_version = resolve_resampler_version(ckpt)
        arm_cfg = _resolve_arm_cfg(args)
        model = MimirV12Live(
            hf_model_name=mcfg.get("llm", "HuggingFaceTB/SmolLM2-360M"),
            grad_checkpoint=False,
            load_frozen_encoders=True,
            vision_resampler=resampler_version,
            audio_target_hz=mcfg.get("audio_target_hz", 0.0),
            vision_num_queries=mcfg.get("vision_num_queries", 16),
            vision_pool_mode=mcfg.get("vision_pool_mode", "fovea"),
            modality_decoupled_norm=mcfg.get("modality_decoupled_norm", False),
            modality_lora_rank=mcfg.get("modality_lora_rank", 0),
            modality_kv_lora_rank=mcfg.get("modality_kv_lora_rank", 0),
            cross_modal_infonce_weight=mcfg.get("cross_modal_infonce_weight", 0.0),
            pair_swap_weight=mcfg.get("pair_swap_weight", 0.0),
            delta_flow_target=mcfg.get("delta_flow_target", False),
            flow_horizons=mcfg.get("flow_horizons", "1"),
            audio_num_layers=mcfg.get("audio_num_layers", 1),
            audio_ml_target_mode=mcfg.get("audio_ml_target_mode", "l12"),
            audio_ml_sample_layers=mcfg.get("audio_ml_sample_layers", 3),
            audio_ml_recon_weight=mcfg.get("audio_ml_recon_weight", 0.0),
            audio_ml_residual_skip=mcfg.get("audio_ml_residual_skip", False),
            audio_skip_inject_layer=arm_cfg["audio_skip_inject_layer"],
            encoder_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        ).to(device)
        load_info = load_checkpoint_state_safe(model, state, ckpt_resampler_version=resampler_version)
        if device.type == "cpu":
            model.float()
        try:
            tok = AutoTokenizer.from_pretrained(mcfg.get("llm", "HuggingFaceTB/SmolLM2-360M"), local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(mcfg.get("llm", "HuggingFaceTB/SmolLM2-360M"))
        arm_cfg = _resolve_arm_cfg(args, model)
        model.audio_skip_inject_layer = arm_cfg["audio_skip_inject_layer"]
        _log(
            f"loaded ckpt={ckpt_path} step={ckpt.get('step') if isinstance(ckpt, dict) else None} "
            f"missing_required={load_info.get('missing_required_count')} "
            f"skipped_shape={load_info.get('skipped_shape_count')} "
            f"inject_layer={model.audio_skip_inject_layer}"
        )
    eos_id = int(tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 2)
    model.eval()

    t_prep = time.time()
    if args.smoke_test:
        tasks = _build_smoke_tasks(model, tok, args)
    else:
        tasks = {}
        if args.task in ("esd", "both"):
            tasks["esd"] = prepare_esd_task(args, model, tok, device)
        if args.task in ("mustard", "both"):
            tasks["mustard"] = prepare_mustard_task(args, model, tok, device)
    # Strict zero-overlap assertion for all tasks.
    for name, task in tasks.items():
        tr_sp = set(str(r.get("speaker", "")) for r in task["train"])
        te_sp = set(str(r.get("speaker", "")) for r in task["test"])
        if tr_sp & te_sp:
            raise RuntimeError(f"{name}: speaker train/test overlap: {sorted(tr_sp & te_sp)}")
    _log(f"feature prep done in {time.time()-t_prep:.1f}s")

    # Optional frozen-checkpoint AUD linear-probe reference on same ESD fold.
    aud_probe = None
    if "esd" in tasks and not args.no_aud_probe:
        aud_probe = run_aud_probe(model, tasks["esd"], arm_cfg, args, eos_id, device)
        _log(f"frozen AUD probe: {aud_probe}")

    wb = None
    if not args.no_wandb:
        try:
            import wandb

            run_name = args.wandb_name or f"readout-litmus-{args.arm}-{args.task}"
            wb = wandb.init(project=args.wandb_project, name=run_name, config={
                "arm": args.arm, "task": args.task, "steps": args.steps, "bs": args.bs,
                "lr": args.lr, "aux_recon_weight": args.aux_recon_weight,
                **arm_cfg,
            })
        except Exception as e:
            _log(f"WARN wandb init failed ({e}); continuing without wandb")

    history = train_all_tasks(model, tasks, arm_cfg, args, tok, eos_id, device, wb=wb)
    if wb is not None:
        try:
            wb.finish()
        except Exception:
            pass

    task_results = {}
    for name, task in tasks.items():
        hist = history.get(name, [])
        final = hist[-1] if hist else {}
        final_metrics = {k: v for k, v in final.items() if k != "step"}
        task_results[name] = {
            "protocol": task.get("protocol", {}),
            "n_train": int(len(task["train"])),
            "n_test": int(len(task["test"])),
            "eval_history": hist,
            "final": final_metrics,
        }
        if name == "esd":
            task_results[name]["aud_linear_probe"] = aud_probe
    result = {
        "script": "eval_readout_litmus",
        "version": 1,
        "arm": args.arm,
        "config": {
            "arm": args.arm,
            "contiguous_text_after_sensory": bool(arm_cfg["contiguous"]),
            "audio_skip_inject_layer": int(arm_cfg["audio_skip_inject_layer"]),
            "requested_midskip_layer": int(args.midskip_layer),
            "task": args.task,
            "steps": int(args.steps),
            "bs": int(args.bs),
            "lr": float(args.lr),
            "aux_recon_weight": float(args.aux_recon_weight),
            "eval_every": int(args.eval_every),
            "seed": int(args.seed),
            "smoke_test": bool(args.smoke_test),
        },
        "init_ckpt": str(args.init_ckpt),
        "smoke_test": bool(args.smoke_test),
        "load_info": {
            "loaded": int(load_info.get("loaded", 0)) if isinstance(load_info, dict) else 0,
            "missing_required_count": int(load_info.get("missing_required_count", 0)) if isinstance(load_info, dict) else 0,
            "skipped_shape_count": int(load_info.get("skipped_shape_count", 0)) if isinstance(load_info, dict) else 0,
        },
        "device": str(device),
        "tasks": task_results,
        "elapsed_s": None,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
