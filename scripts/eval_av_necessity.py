#!/usr/bin/env python3
"""Standalone held-out V<->A necessity evaluator (mimir-20).

Evaluates the zero-leakage RealTalk VAL split of `MimirWdsAvNecessityDataset`
(384 items: 192 av_match + 192 av_sync) via direct lm_head log-prob scoring and
greedy text output under all four conditions:

  Full (A+V), Blind (A-only), Deaf (V-only), Text-only

Auto-detects `contiguous_text`, `audio_skip_inject_layer` and
`modality_kv_lora_rank` from the checkpoint via `resolve_model_config`.
Supports `--smoke-test` (offline tiny synthetic model/features, CPU-friendly).
"""
from __future__ import annotations

import argparse
import json
import math
import os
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
from mimir.wds_av_necessity import (  # noqa: E402
    AV_MATCH_PROMPT,
    AV_MATCH_TARGETS,
    AV_SYNC_PROMPT,
    AV_SYNC_TARGETS,
    DEFAULT_AV_DATASETS,
    MimirWdsAvNecessityDataset,
)
import train_v12_sft_stage15 as sft  # noqa: E402

TASK_TARGETS: Dict[str, List[str]] = {
    "av_match": list(AV_MATCH_TARGETS),
    "av_sync": list(AV_SYNC_TARGETS),
}
TASK_PROMPTS: Dict[str, str] = {
    "av_match": AV_MATCH_PROMPT,
    "av_sync": AV_SYNC_PROMPT,
}
CONDITIONS: Dict[str, Dict[str, bool]] = {
    "Full": {"drop_v": False, "drop_a": False},
    "Blind": {"drop_v": True, "drop_a": False},
    "Deaf": {"drop_v": False, "drop_a": True},
    "Text-only": {"drop_v": True, "drop_a": True},
}


def _log(msg: str) -> None:
    print(f"[av_necessity] {msg}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Mimir v14.5 held-out V<->A necessity evaluator")
    ap.add_argument("--ckpt", default="checkpoints/v14_step_05000.pt")
    ap.add_argument("--wds-dir", default="data/mimir_wds", help="Packed Mimir WDS root (contains pretrain/realtalk_val)")
    ap.add_argument("--out-json", default="docs/results/eval_av_necessity.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--num-ticks", type=int, default=20)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--gen-max-new-tokens", type=int, default=6)
    ap.add_argument("--max-items", type=int, default=0, help="Optional cap on val items (0=all 384)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--av-sync-mode", choices=["crop", "roll"], default="crop",
                    help="av_sync shift construction: crop (leak-free crop-offset default) or roll (legacy circular)")
    ap.add_argument("--smoke-test", action="store_true", default=False)
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Small offline smoke model
# ---------------------------------------------------------------------------
def _save_tiny_smoke_llama(tmpdir: str, vocab: int = 96, hidden: int = 64, layers: int = 2) -> None:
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
    tok_vocab: Dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2}
    idx = 3
    for w in ("yes", "no", "synchronized", "shifted"):
        tok_vocab[w] = idx
        idx += 1
    while idx < vocab:
        tok_vocab[f"tok{idx}"] = idx
        idx += 1
    tk = Tokenizer(WordLevel(vocab=tok_vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>",
        eos_token="</s>", pad_token="<unk>",
    )
    fast.save_pretrained(tmpdir)


def _create_smoke_model(args, device: torch.device):
    torch.manual_seed(args.seed)
    tmpdir = tempfile.mkdtemp(prefix="mimir_av_necessity_smoke_")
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
        modality_kv_lora_rank=4,
        audio_num_layers=2,
        audio_ml_target_mode="l12",
        audio_ml_sample_layers=2,
        audio_ml_recon_weight=0.25,
        audio_ml_residual_skip=True,
        audio_skip_inject_layer=-1,
    ).float().to(device)
    tok = AutoTokenizer.from_pretrained(tmpdir, local_files_only=True)
    mcfg = {
        "llm": tmpdir,
        "vision_resampler": "v1",
        "audio_target_hz": 12.0,
        "vision_num_queries": 4,
        "vision_pool_mode": "fovea",
        "modality_decoupled_norm": True,
        "modality_lora_rank": 0,
        "modality_kv_lora_rank": 4,
        "audio_num_layers": 2,
        "audio_ml_target_mode": "l12",
        "audio_ml_sample_layers": 2,
        "audio_ml_recon_weight": 0.25,
        "audio_ml_residual_skip": True,
        "audio_skip_inject_layer": -1,
        "contiguous_text": True,
    }
    return model, tok, mcfg, {"smoke": True}, tmpdir


def _create_real_model(ckpt_path: str, device: torch.device):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    mcfg = resolve_model_config(ck)
    resampler_version = resolve_resampler_version(ck)
    model = MimirV12Live(
        hf_model_name=mcfg["llm"],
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
        audio_skip_inject_layer=mcfg.get("audio_skip_inject_layer", -1),
        encoder_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    load_info = load_checkpoint_state_safe(model, ck.get("state", ck), ckpt_resampler_version=resampler_version)
    if device.type == "cpu":
        model.float()
    model.eval()
    tok = AutoTokenizer.from_pretrained(mcfg["llm"])
    return model, tok, mcfg, load_info, None


# ---------------------------------------------------------------------------
# Records (prompt/target ids + pre-extracted features)
# ---------------------------------------------------------------------------
def _encode(tok, text: str) -> List[int]:
    return [int(x) for x in tok.encode(str(text), add_special_tokens=False)]


def _build_smoke_records(model: MimirV12Live, tok, args) -> List[dict]:
    records: List[dict] = []
    S = 2
    N_clips = 2
    L = int(model.audio_num_layers)
    for task in ("av_match", "av_sync"):
        prompt_ids = _encode(tok, TASK_PROMPTS[task])
        target_ids = [_encode(tok, t) for t in TASK_TARGETS[task]]
        for i in range(N_clips):
            for pos in (True, False):
                g = torch.Generator().manual_seed(args.seed + 101 * i + (7 if pos else 13) + (31 if task == "av_sync" else 0))
                vp = (torch.randn(S, 256, 768, generator=g) * 0.15).to(torch.float16)
                am = (torch.randn(S * model.N_A, L, 768, generator=g) * 0.15).to(torch.float16)
                records.append({
                    "task": task,
                    "label": 1 if pos else 0,
                    "prompt_ids": list(prompt_ids),
                    "targets_ids": [list(x) for x in target_ids],
                    "targets_text": list(TASK_TARGETS[task]),
                    "S": S,
                    "v_patches": vp,
                    "a_ml13": am,
                    "a_feats": None,
                })
    return records


def _build_val_records(model: MimirV12Live, tok, mcfg: dict, args, device: torch.device) -> Tuple[List[dict], int]:
    contiguous = bool(mcfg.get("contiguous_text", False))
    L = int(model.audio_num_layers)
    tpt = int(model.N_A) if L > 1 else 24
    ds = MimirWdsAvNecessityDataset(
        args.wds_dir,
        datasets=DEFAULT_AV_DATASETS,
        split="val",
        tokenizer=tok,
        num_ticks=args.num_ticks,
        max_seq_len=args.max_seq_len,
        n_sensory=model.N_SENSORY,
        audio_num_layers=L,
        audio_tokens_per_tick=tpt,
        shuffle_buf=0,
        contiguous_text=contiguous,
        mp4_size=224,
        av_sync_mode=str(getattr(args, "av_sync_mode", "crop") or "crop"),
    )
    n_total = len(ds)
    n_items = n_total if not args.max_items or args.max_items <= 0 else min(n_total, int(args.max_items))
    v_cache: Dict[Tuple[str, Optional[int], int], torch.Tensor] = {}
    a_cache: Dict[Tuple[str, Optional[int], Optional[int], int], torch.Tensor] = {}
    records: List[dict] = []
    model.eval()
    for idx in range(n_items):
        item = ds[idx]
        S = int(item["sensory_ticks"])
        t_v = item.get("t_v_ticks")
        t_a = item.get("t_a_ticks")
        v_key = (str(item.get("v_clip_id", "")), int(t_v) if t_v is not None else None, S)
        shift_s = round(float(item.get("shift_s", 0.0)), 3)
        a_key = (str(item.get("a_clip_id", "")), int(t_a) if t_a is not None else None, int(item.get("crop_ticks") or 0) or None, S)
        if v_key not in v_cache:
            frames = item["frames"].to(device)
            with torch.no_grad():
                patches, _ = model.extract_live_vision(frames)
            v_cache[v_key] = patches.detach().to(torch.float16).cpu()
        if a_key not in a_cache:
            wav = item["wav"].to(device).unsqueeze(0)
            with torch.no_grad():
                if L > 1:
                    a_feat = model.extract_live_audio_ml13(wav, S).squeeze(0)
                else:
                    h48, _ = model.extract_live_audio(wav, S)
                    a_feat = h48.squeeze(0)
            a_cache[a_key] = a_feat.detach().to(torch.float16).cpu()
        task = str(item["task"])
        target_ids = [_encode(tok, t) for t in TASK_TARGETS[task]]
        rec = {
            "task": task,
            "label": int(item["label"]),
            "prompt_ids": [int(x) for x in item.get("prompt_ids", _encode(tok, TASK_PROMPTS[task]))],
            "targets_ids": target_ids,
            "targets_text": list(TASK_TARGETS[task]),
            "S": S,
            "v_patches": v_cache[v_key],
            "a_ml13": a_cache[a_key] if L > 1 else None,
            "a_feats": a_cache[a_key] if L <= 1 else None,
            "v_clip_id": item.get("v_clip_id"),
            "a_clip_id": item.get("a_clip_id"),
            "shift_s": item.get("shift_s", 0.0),
            "shift_ticks": item.get("shift_ticks"),
            "t_v_ticks": item.get("t_v_ticks"),
            "t_a_ticks": item.get("t_a_ticks"),
            "crop_ticks": item.get("crop_ticks"),
            "av_sync_mode": item.get("av_sync_mode"),
            "skip_aux_flow": item.get("skip_aux_flow", False),
        }
        records.append(rec)
        if (idx + 1) % 64 == 0 or idx + 1 == n_items:
            _log(f"prepared features {idx + 1}/{n_items} items (v_cache={len(v_cache)}, a_cache={len(a_cache)})")
    return records, len(v_cache)


# ---------------------------------------------------------------------------
# Eval item preparation + batched forward
# ---------------------------------------------------------------------------
def _truncate_prompt(prompt_ids: List[int], S: int, n_sensory: int, target_len: int,
                     max_seq_len: int, contiguous: bool) -> List[int]:
    if contiguous:
        budget = max_seq_len - S * (n_sensory + 1) - target_len - 1
    else:
        budget = max_seq_len - S * (n_sensory + 1) - target_len - 4 * (n_sensory + 1)
    if budget >= len(prompt_ids):
        return list(prompt_ids)
    if budget <= 0:
        return list(prompt_ids[-1:])
    return list(prompt_ids[-int(budget):])


def _prepare_eval_item(
    model: MimirV12Live,
    rec: dict,
    prompt_ids: List[int],
    target_ids: Optional[List[int]],
    contiguous: bool,
    max_seq_len: int,
) -> dict:
    S = int(rec["S"])
    features_v = rec["v_patches"]
    features_a = rec["a_ml13"] if rec.get("a_ml13") is not None else rec.get("a_feats")
    labels_for_contig = None
    if contiguous:
        flat = list(prompt_ids) + (list(target_ids) if target_ids is not None else [])
        P = len(prompt_ids)
        K = len(target_ids) if target_ids is not None else 0
        labels = [-100] * len(flat)
        active_positions: List[int] = []
        active_targets: List[int] = []
        if target_ids is not None and K > 0:
            for j in range(max(0, P - 1), len(flat) - 1):
                labels[j] = flat[j + 1]
            labels_for_contig = list(labels)
            active_positions = [S * (model.N_SENSORY + 1) + j for j in range(P - 1, P + K - 1)]
            active_targets = list(target_ids)
        else:
            labels_for_contig = list(labels)
        tick_text_ids = [[] for _ in range(S)] + [flat]
        tick_text_label_ids = [[-100] for _ in range(S)] + [labels]
        ticks_per_clip = S + 1
        text_flat = flat
        contiguous_labels = labels_for_contig
    else:
        flat = list(prompt_ids) + (list(target_ids) if target_ids is not None else [])
        P = len(prompt_ids)
        K = len(target_ids) if target_ids is not None else 0
        chunks = sft.chunk_ids(flat, model.max_w_per_tick)
        labels_chunks = []
        active_positions = []
        active_targets = []
        g0 = 0
        for c in chunks:
            Lc = len(c)
            labs = [-100] * (1 + Lc)
            if target_ids is not None:
                for slot in range(Lc):
                    tgt_flat_idx = g0 + slot
                    if P <= tgt_flat_idx < P + K:
                        labs[slot] = flat[tgt_flat_idx]
            labels_chunks.append(labs)
            g0 += Lc
        if target_ids is not None and K > 0:
            pos = S * (model.N_SENSORY + 1)
            for c, labs in zip(chunks, labels_chunks):
                Lc = len(c)
                for slot in range(1 + Lc):
                    if labs[slot] != -100:
                        active_positions.append(pos + model.N_SENSORY + slot)
                        active_targets.append(int(labs[slot]))
                pos += model.N_SENSORY + 1 + Lc
        tick_text_ids = [[] for _ in range(S)] + chunks
        tick_text_label_ids = [[-100] for _ in range(S)] + labels_chunks
        ticks_per_clip = S + len(chunks)
        text_flat = flat
        contiguous_labels = None
    return {
        "S": S,
        "v_patches": features_v,
        "a_ml13": rec.get("a_ml13"),
        "a_feats": rec.get("a_feats"),
        "tick_text_ids": tick_text_ids,
        "tick_text_label_ids": tick_text_label_ids,
        "contiguous_labels": contiguous_labels,
        "ticks_per_clip": ticks_per_clip,
        "active_positions": active_positions,
        "active_targets": active_targets,
        "text_flat": text_flat,
        "prompt_ids": list(prompt_ids),
    }


def _collate_feature_batch(items: List[dict], model: MimirV12Live) -> dict:
    B = len(items)
    max_sens = max(int(it["S"]) for it in items) if items else 0
    v_list = []
    for it in items:
        vp = it.get("v_patches")
        v_list.append(vp if (vp is not None and torch.is_tensor(vp)) else None)
    a_feats = None
    a_ml13 = None
    if int(model.audio_num_layers) > 1:
        L = int(model.audio_num_layers)
        max_frames = max_sens * int(model.N_A)
        a_ml13 = torch.zeros(B, max_frames, L, 768, dtype=torch.float16)
        for i, it in enumerate(items):
            af = it.get("a_ml13")
            if af is not None and torch.is_tensor(af) and max_frames > 0:
                n = min(int(af.shape[0]), max_frames)
                a_ml13[i, :n] = af[:n].to(torch.float16)
    else:
        max_frames = max_sens * 24
        a_feats = torch.zeros(B, max_frames, 768, dtype=torch.float16)
        for i, it in enumerate(items):
            af = it.get("a_feats")
            if af is not None and torch.is_tensor(af) and max_frames > 0:
                n = min(int(af.shape[0]), max_frames)
                a_feats[i, :n] = af[:n].to(torch.float16)
    return {"v_patches_list": v_list, "a_ml13": a_ml13, "a_feats": a_feats}


@torch.inference_mode()
def _forward_and_extract(
    model: MimirV12Live,
    items: List[dict],
    contiguous: bool,
    eot_id: int,
    max_seq_len: int,
    device: torch.device,
    drop_v: Optional[List[bool]] = None,
    drop_a: Optional[List[bool]] = None,
    mode: str = "logprob",
):
    if not items:
        return []
    feats = _collate_feature_batch(items, model)
    v_list = [
        v.to(device) if (v is not None and torch.is_tensor(v)) else None
        for v in feats["v_patches_list"]
    ]
    audio_kw = {}
    if feats["a_ml13"] is not None:
        audio_kw["a_ml13"] = feats["a_ml13"].to(device)
    else:
        audio_kw["a_feats"] = feats["a_feats"].to(device) if feats["a_feats"] is not None else None
    dv = torch.tensor(
        drop_v if drop_v is not None else [False] * len(items),
        dtype=torch.bool, device=device,
    )
    da = torch.tensor(
        drop_a if drop_a is not None else [False] * len(items),
        dtype=torch.bool, device=device,
    )
    kwargs = {}
    if contiguous:
        kwargs["contiguous_text_after_sensory"] = True
        kwargs["contiguous_text_label_ids"] = [it.get("contiguous_labels") for it in items]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with amp_ctx:
        out = model.forward_batch(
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
    h = out["h"].float()
    results = []
    if mode == "logprob":
        for bi, it in enumerate(items):
            pos = it.get("active_positions") or []
            tgts = it.get("active_targets") or []
            valid = [(p, t) for p, t in zip(pos, tgts) if 0 <= p < h.shape[1]]
            if not valid:
                results.append({"sum_lp": float("-inf"), "mean_lp": float("-inf"), "count": 0})
                continue
            ps = torch.tensor([p for p, _ in valid], dtype=torch.long, device=h.device)
            ts = torch.tensor([t for _, t in valid], dtype=torch.long, device=h.device)
            logits = model.decode_lm_logits(h[bi, ps]).float()
            lp = F.log_softmax(logits, dim=-1).gather(1, ts.unsqueeze(1)).sum().item()
            results.append({
                "sum_lp": float(lp),
                "mean_lp": float(lp) / float(len(valid)),
                "count": len(valid),
            })
    else:
        for bi, it in enumerate(items):
            if contiguous:
                last_pos = int(it["S"]) * (model.N_SENSORY + 1) + len(it["text_flat"]) - 1
            else:
                pos = int(it["S"]) * (model.N_SENSORY + 1)
                for c in it["tick_text_ids"][int(it["S"]):]:
                    pos += model.N_SENSORY + 1 + len(c)
                last_pos = pos - 1
            last_pos = max(0, min(int(last_pos), h.shape[1] - 1))
            logits = model.decode_lm_logits(h[bi, last_pos:last_pos + 1]).float()
            results.append(logits[0])
    return results


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _macro_f1_binary(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    f1s = []
    for c in (0, 1):
        tp = sum(1 for y, p in zip(y_true, y_pred) if y == c and p == c)
        fp = sum(1 for y, p in zip(y_true, y_pred) if y != c and p == c)
        fn = sum(1 for y, p in zip(y_true, y_pred) if y == c and p != c)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(f1s))


def _metrics_block(y_true: Sequence[int], y_pred: Sequence[int], gen_exact: Sequence[float],
                   gold_lps: Sequence[float], targets: Sequence[str]) -> dict:
    n = len(y_true)
    acc = float(np.mean([1.0 if y == p else 0.0 for y, p in zip(y_true, y_pred)])) if n else 0.0
    per_class = {}
    for ci, tgt in enumerate(targets):
        idx = [i for i, y in enumerate(y_true) if int(y) == ci]
        if idx:
            per_class[str(tgt).strip()] = {
                "n": len(idx),
                "accuracy": round(float(np.mean([1.0 if int(y_pred[i]) == ci else 0.0 for i in idx])), 5),
            }
    return {
        "n": n,
        "accuracy": round(acc, 5),
        "option_loglik_accuracy": round(acc, 5),
        "macro_f1": round(_macro_f1_binary(y_true, y_pred), 5),
        "generation_exact_match": round(float(np.mean(gen_exact)) if gen_exact else 0.0, 5),
        "mean_target_logprob": round(float(np.mean(gold_lps)) if gold_lps else 0.0, 5),
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_records(
    model: MimirV12Live,
    tok,
    records: List[dict],
    mcfg: dict,
    args,
    device: torch.device,
) -> dict:
    t0 = time.time()
    model.eval()
    contiguous = bool(mcfg.get("contiguous_text", False))
    eot_id = int(getattr(tok, "eos_token_id", 0) or 0)
    batch_size = max(1, int(args.batch_size))
    if not records:
        return {
            "script": "eval_av_necessity",
            "n_items": 0,
            "conditions": {},
            "tasks": {},
            "config": {
                "contiguous_text": contiguous,
                "audio_skip_inject_layer": int(mcfg.get("audio_skip_inject_layer", -1)),
                "modality_kv_lora_rank": int(mcfg.get("modality_kv_lora_rank", 0)),
                "av_sync_mode": str(getattr(args, "av_sync_mode", "crop") or "crop"),
            },
        }
    tasks_present = sorted(set(str(r["task"]) for r in records))
    per_task: Dict[str, dict] = {}
    agg: Dict[str, dict] = {}

    for cond_name, cond in CONDITIONS.items():
        drop_v_flag = bool(cond["drop_v"])
        drop_a_flag = bool(cond["drop_a"])
        # ----- option log-prob scoring (two candidate answers per item) -----
        rows = []
        row_meta = []
        for ri, rec in enumerate(records):
            task = str(rec["task"])
            tgt_ids_all = rec["targets_ids"]
            max_tgt_len = max((len(x) for x in tgt_ids_all), default=1)
            prompt = _truncate_prompt(
                list(rec["prompt_ids"]), int(rec["S"]), model.N_SENSORY,
                max_tgt_len, int(args.max_seq_len), contiguous,
            )
            for ci, tgt_ids in enumerate(tgt_ids_all):
                item = _prepare_eval_item(model, rec, prompt, tgt_ids, contiguous, int(args.max_seq_len))
                rows.append(item)
                row_meta.append((ri, ci))
        best_lp: List[List[float]] = [[float("-inf")] * len(rec["targets_ids"]) for rec in records]
        best_sum: List[List[float]] = [[float("-inf")] * len(rec["targets_ids"]) for rec in records]
        for j in range(0, len(rows), batch_size):
            sub = rows[j:j + batch_size]
            sub_meta = row_meta[j:j + batch_size]
            res = _forward_and_extract(
                model, sub, contiguous, eot_id, int(args.max_seq_len), device,
                drop_v=[drop_v_flag] * len(sub), drop_a=[drop_a_flag] * len(sub),
                mode="logprob",
            )
            for (ri, ci), rr in zip(sub_meta, res):
                best_lp[ri][ci] = float(rr["mean_lp"])
                best_sum[ri][ci] = float(rr["sum_lp"])
        y_pred = [int(np.argmax(best_lp[i])) for i in range(len(records))]

        # ----- greedy text output -----
        gen_ids: List[List[int]] = [[] for _ in records]
        done = [False] * len(records)
        max_new = int(args.gen_max_new_tokens)
        for _step in range(max_new):
            active = [i for i in range(len(records)) if not done[i]]
            if not active:
                break
            for j in range(0, len(active), batch_size):
                sub_idx = active[j:j + batch_size]
                sub_rows = []
                for i in sub_idx:
                    rec = records[i]
                    prompt = list(rec["prompt_ids"])
                    flat = prompt + gen_ids[i]
                    # Trim prompt if needed to keep sequence within max_seq_len.
                    over = int(rec["S"]) * (model.N_SENSORY + 1) + len(flat) - int(args.max_seq_len) + 8
                    if over > 0 and len(prompt) > 1:
                        prompt = prompt[-max(1, len(prompt) - over):]
                    sub_rows.append(
                        _prepare_eval_item(model, rec, prompt, None, contiguous, int(args.max_seq_len))
                    )
                    # _prepare_eval_item(None) builds prompt-only text; extend with generated tokens.
                    sub_rows[-1]["text_flat"] = prompt + gen_ids[i]
                    if contiguous:
                        flat_all = prompt + gen_ids[i]
                        sub_rows[-1]["tick_text_ids"] = [[] for _ in range(int(rec["S"]))] + [flat_all]
                        sub_rows[-1]["tick_text_label_ids"] = [[-100] for _ in range(int(rec["S"]))] + [[-100] * len(flat_all)]
                        sub_rows[-1]["contiguous_labels"] = [-100] * len(flat_all)
                        sub_rows[-1]["ticks_per_clip"] = int(rec["S"]) + 1
                    else:
                        chunks = sft.chunk_ids(prompt + gen_ids[i], model.max_w_per_tick)
                        sub_rows[-1]["tick_text_ids"] = [[] for _ in range(int(rec["S"]))] + chunks
                        sub_rows[-1]["tick_text_label_ids"] = [[-100] for _ in range(int(rec["S"]))] + [[-100] * (1 + len(c)) for c in chunks]
                        sub_rows[-1]["ticks_per_clip"] = int(rec["S"]) + len(chunks)
                logits_list = _forward_and_extract(
                    model, sub_rows, contiguous, eot_id, int(args.max_seq_len), device,
                    drop_v=[drop_v_flag] * len(sub_rows), drop_a=[drop_a_flag] * len(sub_rows),
                    mode="last",
                )
                for local_k, i in enumerate(sub_idx):
                    nxt = int(torch.argmax(logits_list[local_k]).item())
                    gen_ids[i].append(nxt)
                    if nxt == eot_id or len(gen_ids[i]) >= max_new:
                        done[i] = True
        gen_texts = []
        for ids in gen_ids:
            try:
                gen_texts.append(tok.decode(ids, skip_special_tokens=True).strip())
            except Exception:
                gen_texts.append("")

        # ----- metrics per task + aggregate -----
        cond_tasks = {}
        for task in tasks_present:
            idxs = [i for i, r in enumerate(records) if str(r["task"]) == task]
            y_true = [int(records[i]["label"]) for i in idxs]
            y_p = [int(y_pred[i]) for i in idxs]
            targets = TASK_TARGETS[task]
            gen_exact = []
            gold_lps = []
            for k, i in enumerate(idxs):
                gold = int(records[i]["label"])
                gold_text = records[i]["targets_text"][gold]
                gen_exact.append(1.0 if gen_texts[i].strip().lower() == gold_text.strip().lower() else 0.0)
                gold_lps.append(float(best_lp[i][gold]))
            block = _metrics_block(y_true, y_p, gen_exact, gold_lps, targets)
            block["generated_samples"] = gen_texts[idxs[0]] if idxs else ""
            block["generated_samples"] = [gen_texts[i] for i in idxs[: min(8, len(idxs))]]
            cond_tasks[task] = block
            per_task.setdefault(task, {"n_items": len(idxs), "conditions": {}})["conditions"][cond_name] = block
        # aggregate (binary label across both tasks still 0/1)
        y_true_all = [int(r["label"]) for r in records]
        gen_exact_all = []
        gold_lps_all = []
        for i, r in enumerate(records):
            gold = int(r["label"])
            gold_text = r["targets_text"][gold]
            gen_exact_all.append(1.0 if gen_texts[i].strip().lower() == gold_text.strip().lower() else 0.0)
            gold_lps_all.append(float(best_lp[i][gold]))
        agg_block = _metrics_block(y_true_all, y_pred, gen_exact_all, gold_lps_all, ["negative", "positive"])
        agg_block["per_task"] = {t: {k: v for k, v in cond_tasks[t].items() if k != "generated_samples"} for t in cond_tasks}
        agg[cond_name] = agg_block
        _log(
            f"[{cond_name}] n={agg_block['n']} acc={agg_block['accuracy']:.4f} "
            f"f1={agg_block['macro_f1']:.4f} gen_exact={agg_block['generation_exact_match']:.4f} "
            f"per_task={ {t: cond_tasks[t]['accuracy'] for t in cond_tasks} }"
        )
    return {
        "script": "eval_av_necessity",
        "smoke_test": bool(args.smoke_test),
        "config": {
            "contiguous_text": contiguous,
            "audio_skip_inject_layer": int(mcfg.get("audio_skip_inject_layer", -1)),
            "modality_kv_lora_rank": int(mcfg.get("modality_kv_lora_rank", 0)),
            "audio_num_layers": int(model.audio_num_layers),
            "audio_target_hz": float(model.audio_target_hz),
            "vision_num_queries": int(model.N_V),
            "av_sync_mode": str(getattr(args, "av_sync_mode", "crop") or "crop"),
        },
        "n_items": len(records),
        "av_sync_mode": str(getattr(args, "av_sync_mode", "crop") or "crop"),
        "n_clips_used": len(set(
            (str(r.get("v_clip_id", "")), str(r.get("a_clip_id", ""))) for r in records
        )) if any("v_clip_id" in r for r in records) else None,
        "task_counts": {t: sum(1 for r in records if str(r["task"]) == t) for t in tasks_present},
        "chance_level": 0.5,
        "conditions": agg,
        "tasks": per_task,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        _log("CUDA requested but unavailable; falling back to CPU")
        device = torch.device("cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.smoke_test:
        model, tok, mcfg, load_info, _tmpdir = _create_smoke_model(args, device)
        records = _build_smoke_records(model, tok, args)
        n_clips = 2
    else:
        ckpt_path = Path(args.ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"--ckpt not found: {ckpt_path}")
        model, tok, mcfg, load_info, _tmpdir = _create_real_model(str(ckpt_path), device)
        records, n_clips = _build_val_records(model, tok, mcfg, args, device)
    model.eval()
    res = evaluate_records(model, tok, records, mcfg, args, device)
    res["ckpt"] = None if args.smoke_test else str(args.ckpt)
    res["smoke_test"] = bool(args.smoke_test)
    res["load_info"] = {
        "loaded": int(load_info.get("loaded", 0)) if isinstance(load_info, dict) else 0,
        "missing_required_count": int(load_info.get("missing_required_count", 0)) if isinstance(load_info, dict) else 0,
        "missing_kv_lora_count": int(load_info.get("missing_kv_lora_count", 0)) if isinstance(load_info, dict) else 0,
    }
    res["num_val_clips"] = n_clips
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    _log(f"SAVED {out_path} (n_items={res.get('n_items')}, elapsed={res.get('elapsed_s')}s)")
    for cond_name in CONDITIONS:
        b = res["conditions"].get(cond_name)
        if b:
            print(
                f"  {cond_name:10s}: n={b['n']} acc={b['accuracy']:.4f} f1={b['macro_f1']:.4f} "
                f"gen_exact={b['generation_exact_match']:.4f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
