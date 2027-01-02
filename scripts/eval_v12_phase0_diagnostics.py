#!/usr/bin/env python3
"""Mimir v13 Step 0 — Zero-Training Diagnostic Eval Suite.

Single CLI diagnostic covering:
  1. Persistence Skill Score & Anti-Cheat Flow Audit on held-out RealTalk val:
     model flow loss vs copy-last-observation baseline on raw and delta targets at
     h=1 tick (0.5s), h=2 ticks (1.0s), plus 1-frame (41ms) audio; in-clip temporal
     and cross-modal R@1/R@5 on pooled hidden states; SmolLM2 effective rank at
     Layers 0, 16, 31.
  2. DataDecide continuous MCQ scoring (length-normalized option log-likelihood
     averaged over 4 cyclic option permutations + PMI calibration + margin gap)
     across a 6-condition counterfactual grid:
        Full (A,V,T), Blind (A,0,T), Deaf (0,V,T), Text-Only (0,0,T),
        Pair-Swapped (A_other,V,T), Time-Shifted (A +/-2s,V,T)
     plus zero-training MSCD (logits_Full - alpha * logits_Text) for
     alpha in [0.0, 0.5, 1.0].
  3. 4-level Hinted Scaling Probe (0%, 25%, 50%, 75% hints) for Full vs Text-Only.

Auto-detects checkpoint resampler (v1/v2) and all Step-1 v13 flags from ckpt
args/config (audio_target_hz, vision_num_queries, vision_pool_mode,
delta_flow_target, modality_decoupled_norm, modality_lora_rank, ...).

Usage:
  .venv/bin/python scripts/eval_v12_phase0_diagnostics.py \
      --ckpt checkpoints/v12_smollm2_360m_wave2_real_cache/step_06500_best.pt \
      --out-json docs/results/v12_phase0_step0_diagnostics.json --max-n 200
"""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import io
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import build_overclock_attn_mask
from mimir.model_v12_live import (
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
    resolve_resampler_version,
)

CONDITIONS = ["full", "blind", "deaf", "text_only", "pair_swapped", "time_shifted"]
COND_MODALITIES = {
    "full": (True, True),
    "blind": (False, True),
    "deaf": (True, False),
    "text_only": (False, False),
    "pair_swapped": (True, True),
    "time_shifted": (True, True),
}
COND_LABELS = {
    "full": "Full (A,V,T)",
    "blind": "Blind (A,0,T)",
    "deaf": "Deaf (0,V,T)",
    "text_only": "Text-Only (0,0,T)",
    "pair_swapped": "Pair-Swapped (A_other,V,T)",
    "time_shifted": "Time-Shifted (A shifted +/-2s,V,T)",
}
MSCD_ALPHAS = [0.0, 0.5, 1.0]
HINT_LEVELS = [0.0, 0.25, 0.5, 0.75]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _amp_ctx(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext
    return nullcontext()


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable)
# ---------------------------------------------------------------------------

def persistence_skill(l_model: float, l_copy: float) -> float:
    """1 - L_model / L_copy (0 => no better than copy; >0 => beats copy)."""
    if not math.isfinite(l_model) or not math.isfinite(l_copy) or l_copy <= 1e-12:
        return 0.0
    return float(1.0 - (l_model / l_copy))


def effective_rank(features) -> float:
    """SVD-entropy effective rank exp(-sum p_i log p_i) of feature matrix [N,D]."""
    x = features.detach().float().cpu().numpy() if torch.is_tensor(features) else np.asarray(features, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.shape[0] < 2:
        return 0.0
    x = x.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    try:
        s = np.linalg.svd(x, compute_uv=False)
    except Exception:
        return 0.0
    s = s[np.isfinite(s) & (s > 1e-12)]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    ent = float(-(p * np.log(p)).sum())
    return float(math.exp(ent))


def cyclic_permutations(n: int = 4) -> List[List[int]]:
    """4 cyclic rotations of option indices [0..n-1]."""
    return [list(range(r, n)) + list(range(0, r)) for r in range(n)]


def pmi_calibrated_scores(full_scores: List[float], text_scores: List[float]) -> List[float]:
    """PMI score log P(y|A,V,T) - log P(y|0,0,T) per option."""
    return [float(f) - float(t) for f, t in zip(full_scores, text_scores)]


def option_margin(scores: List[float], gold_index: int) -> float:
    """Gold score minus best wrong-option score (larger = more confident & correct)."""
    if not scores:
        return 0.0
    gold = float(scores[int(gold_index)])
    wrong = [float(s) for j, s in enumerate(scores) if j != int(gold_index)]
    if not wrong:
        return 0.0
    return float(gold - max(wrong))


def mscd_contrast_logits(logits_full: torch.Tensor, logits_text: torch.Tensor, alpha: float) -> torch.Tensor:
    """Zero-training Modality-Shift Contrastive Decoding: logits_Full - alpha*logits_Text."""
    return logits_full.float() - float(alpha) * logits_text.float()


def _length_norm_logp_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    if logits.numel() == 0:
        return 0.0
    logp = F.log_softmax(logits.float(), dim=-1)
    gathered = logp.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    return float(gathered.mean().item())


def _strip_option_prefix(s: str) -> str:
    return re.sub(r"^[A-Z]\.\s*", "", str(s).strip()).strip()


# ---------------------------------------------------------------------------
# Checkpoint / model loading
# ---------------------------------------------------------------------------

def load_model_from_ckpt(ckpt_path: str, device: torch.device, precision: str = "bf16"):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = resolve_model_config(ck)
    model = MimirV12Live(
        hf_model_name=cfg["llm"],
        grad_checkpoint=False,
        load_frozen_encoders=True,
        vision_resampler=cfg["vision_resampler"],
        audio_target_hz=cfg["audio_target_hz"],
        vision_num_queries=cfg["vision_num_queries"],
        vision_pool_mode=cfg["vision_pool_mode"],
        modality_decoupled_norm=cfg["modality_decoupled_norm"],
        modality_lora_rank=cfg["modality_lora_rank"],
        modality_kv_lora_rank=cfg.get("modality_kv_lora_rank", 0),
        delta_flow_target=cfg["delta_flow_target"],
        flow_horizons=cfg["flow_horizons"],
        cross_modal_infonce_weight=cfg["cross_modal_infonce_weight"],
        pair_swap_weight=cfg["pair_swap_weight"],
        audio_num_layers=cfg.get("audio_num_layers", 1),
        audio_ml_target_mode=cfg.get("audio_ml_target_mode", "l12"),
        audio_ml_sample_layers=cfg.get("audio_ml_sample_layers", 3),
        audio_ml_recon_weight=cfg.get("audio_ml_recon_weight", 0.0),
        audio_ml_residual_skip=cfg.get("audio_ml_residual_skip", False),
        audio_skip_inject_layer=cfg.get("audio_skip_inject_layer", -1),
    ).to(device)
    load_info = load_checkpoint_state_safe(model, ck.get("state", ck), ckpt_resampler_version=cfg["vision_resampler"])
    if precision == "fp32":
        model.float()
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    model.eval()
    tok = AutoTokenizer.from_pretrained(cfg["llm"])
    _log(
        f"loaded {ckpt_path} step={ck.get('step')} cfg={{llm={cfg['llm']}, resampler={cfg['vision_resampler']}, "
        f"audio_hz={cfg['audio_target_hz']}, vis_q={cfg['vision_num_queries']}, pool={cfg['vision_pool_mode']}, "
        f"delta={cfg['delta_flow_target']}, horizons={cfg['flow_horizons']}, mod_norm={cfg['modality_decoupled_norm']}}} | "
        f"loaded={load_info['loaded']} skipped_shape={load_info['skipped_shape_count']} "
        f"skipped_resampler={load_info['skipped_resampler_count']} missing_required={load_info['missing_required_count']}"
    )
    return model, ck, cfg, tok, load_info


# ---------------------------------------------------------------------------
# Held-out RealTalk val loading + anti-cheat flow audit
# ---------------------------------------------------------------------------

def find_val_shards(cache_dir: Optional[str]) -> List[Path]:
    candidates: List[Path] = []
    roots = []
    if cache_dir:
        roots.append(Path(cache_dir))
    roots += [Path("data/v12_fullres_cache"), Path("data/v12_val_probe"), Path("data")]
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        pats = []
        if root.is_dir():
            pats += list(root.glob("realtalk_val/shard_*.pt"))
            pats += list(root.glob("realtalk_val_shard_*.pt"))
            pats += list(root.glob("*realtalk_val*.pt"))
            pats += list(root.glob("*/realtalk_val_shard_*.pt"))
        for p in pats:
            rp = str(p.resolve())
            if rp not in seen and p.is_file():
                seen.add(rp)
                candidates.append(p)
        if candidates:
            break
    return sorted(candidates)


def load_val_clips(shards: List[Path], max_clips: int) -> List[dict]:
    clips: List[dict] = []
    for p in shards:
        try:
            try:
                obj = torch.load(str(p), map_location="cpu", weights_only=False, mmap=True)
            except Exception:
                obj = torch.load(str(p), map_location="cpu", weights_only=False)
        except Exception as e:
            _log(f"[val] failed to load {p}: {e}")
            continue
        for c in (obj.get("clips") or []):
            if c.get("v_patches") is None and c.get("a_feats") is None:
                continue
            clips.append(c)
            if len(clips) >= max_clips:
                return clips
    return clips


@torch.inference_mode()
def audit_forward(model: MimirV12Live, batch_clips: List[dict], device: torch.device, precision: str,
                  max_seq_len: int = 768, collect_layer_idxs: Optional[List[int]] = None) -> dict:
    """Replicate forward_batch packing while returning hidden states + flow targets/positions."""
    B = len(batch_clips)
    D = model.d_model
    ticks = [int(c.get("num_ticks", len(c.get("tick_text", []))) or 1) for c in batch_clips]
    tick_text_ids = [c.get("tick_text") or [[] for _ in range(ticks[i])] for i, c in enumerate(batch_clips)]
    for i in range(B):
        if len(tick_text_ids[i]) < ticks[i]:
            tick_text_ids[i] = list(tick_text_ids[i]) + [[] for _ in range(ticks[i] - len(tick_text_ids[i]))]
    S_max = max(ticks)

    # Audio
    skip_flat = None
    if int(getattr(model, "audio_num_layers", 1)) > 1:
        L = int(model.audio_num_layers)
        raw_ml = torch.zeros(B, S_max * model.N_A, L, 768, dtype=torch.float32, device=device)
        for i, c in enumerate(batch_clips):
            aml = c.get("a_ml13_12hz")
            if aml is not None and torch.is_tensor(aml) and aml.numel() > 0:
                aml = aml.float()
                if aml.ndim == 2 and aml.shape[1] == L * 768:
                    aml = aml.reshape(aml.shape[0], L, 768)
                n = min(int(aml.shape[0]), S_max * model.N_A)
                if aml.ndim == 3 and aml.shape[1] == L and aml.shape[2] == 768:
                    raw_ml[i, :n] = aml[:n].to(device)
        a_in_all, skip_flat = model.audio_tokens_from_ml13(raw_ml, S_max)
        a_in_all = a_in_all.float()
        a_norm_ml = model.normalize_audio_ml13(raw_ml, S_max)
        a_tgt_all = a_norm_ml[..., -1, :].float()  # [B,S,N_A,768] (L12 default)
    else:
        a_feats = torch.zeros(B, S_max * 24, 768, dtype=torch.float32, device=device)
        for i, c in enumerate(batch_clips):
            af = c.get("a_feats")
            if af is not None and torch.is_tensor(af) and af.numel() > 0:
                n = min(int(af.shape[0]), S_max * 24)
                a_feats[i, :n] = af[:n].float().to(device)
        h48 = a_feats
        a_in_all = model.audio_tokens_from_h48(h48, S_max).float()
        a_tgt_all = model.audio_target_from_h48(h48, S_max).float()  # [B,S,N_A,768]
    a_tgt_frames = a_tgt_all.reshape(B, S_max * model.N_A, 768)

    # Vision
    flat_patches = []
    v_slices = []
    offset = 0
    for i, c in enumerate(batch_clips):
        vp = c.get("v_patches")
        if vp is not None and torch.is_tensor(vp) and vp.numel() > 0:
            n = min(int(vp.shape[0]), ticks[i])
            flat_patches.append(vp[:n].float().to(device))
            v_slices.append((offset, offset + n))
            offset += n
        else:
            v_slices.append(None)
    if flat_patches:
        all_p = torch.cat(flat_patches, dim=0)
        v_tgt_flat = model.patches_to_flow_target(all_p).float()
        v_in_flat, _ = model.vision_tokens_from_patches(all_p)
        v_in_flat = v_in_flat.float()
    else:
        v_tgt_flat = torch.zeros(0, model.N_V, 768, device=device)
        v_in_flat = torch.zeros(0, model.N_V, D, device=device)

    emb_layer = model.llm.get_input_embeddings()
    out_dtype = emb_layer.weight.dtype
    seq_lens, used_ticks_list = [], []
    for i in range(B):
        s = 0; uT = 0
        for t in range(ticks[i]):
            w_t = tick_text_ids[i][t][: model.max_w_per_tick] if t < len(tick_text_ids[i]) else []
            need = model.N_SENSORY + 1 + len(w_t)
            if s + need > max_seq_len and uT > 0:
                break
            s += need; uT += 1
        seq_lens.append(max(1, s)); used_ticks_list.append(uT)
    S = max(seq_lens)
    x = torch.zeros(B, S, D, device=device, dtype=out_dtype)
    mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
    slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    valid_tok = torch.zeros(B, S, device=device, dtype=torch.bool)
    m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
    m_aud = model.mask_tokens[CH_AUDIO].to(out_dtype)
    bot_e = model.bot_token[0].to(out_dtype)
    skip_seq = (
        torch.zeros(B, S, D, device=device, dtype=out_dtype)
        if skip_flat is not None else None
    )

    v_pos: List[Dict[int, Tuple[int, int]]] = []
    a_pos: List[Dict[int, Tuple[int, int]]] = []
    for bi in range(B):
        uT = used_ticks_list[bi]
        v_sl = v_slices[bi]
        v_clip_in = v_in_flat[v_sl[0]:v_sl[1]].to(out_dtype) if v_sl is not None else None
        pos = 0
        bi_v, bi_a = {}, {}
        for t in range(uT):
            if v_clip_in is not None and t < v_clip_in.shape[0]:
                x[bi, pos:pos + model.N_V] = v_clip_in[t]
                bi_v[t] = (pos, pos + model.N_V)
            else:
                x[bi, pos:pos + model.N_V] = m_vis
            mod_type[bi, pos:pos + model.N_V] = CH_VISION
            slot_ids[bi, pos:pos + model.N_V] = torch.arange(0, model.N_V, device=device)
            tick_ids[bi, pos:pos + model.N_V] = t
            valid_tok[bi, pos:pos + model.N_V] = True
            pos += model.N_V
            if t < a_in_all.shape[1]:
                x[bi, pos:pos + model.N_A] = a_in_all[bi, t].to(out_dtype)
                if skip_seq is not None:
                    skip_seq[bi, pos:pos + model.N_A] = skip_flat[bi, t].to(out_dtype)
                bi_a[t] = (pos, pos + model.N_A)
            else:
                x[bi, pos:pos + model.N_A] = m_aud
            mod_type[bi, pos:pos + model.N_A] = CH_AUDIO
            slot_ids[bi, pos:pos + model.N_A] = torch.arange(model.N_V, model.N_SENSORY, device=device)
            tick_ids[bi, pos:pos + model.N_A] = t
            valid_tok[bi, pos:pos + model.N_A] = True
            pos += model.N_A
            w_t = tick_text_ids[bi][t][: model.max_w_per_tick] if t < len(tick_text_ids[bi]) else []
            n_w = 1 + len(w_t)
            x[bi, pos] = bot_e
            if w_t:
                w_ten = torch.tensor(w_t, device=device, dtype=torch.long).clamp(0, model.vocab_size - 1)
                x[bi, pos + 1:pos + n_w] = emb_layer(w_ten)
            mod_type[bi, pos:pos + n_w] = CH_TEXT
            slot_ids[bi, pos:pos + n_w] = torch.arange(n_w, device=device)
            tick_ids[bi, pos:pos + n_w] = t
            valid_tok[bi, pos:pos + n_w] = True
            pos += n_w
        v_pos.append(bi_v); a_pos.append(bi_a)

    is_w = mod_type == CH_TEXT
    sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, model.N_SENSORY - 1)].to(out_dtype)
    w_emb = model.w_subpos_emb[slot_ids.clamp(0, model.max_w_per_tick + 1)].to(out_dtype)
    x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
    x = model.apply_input_adapters(x, mod_type)

    allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
    neg_inf = torch.finfo(out_dtype).min
    attn_mask_4d = torch.where(allowed, torch.zeros(1, device=device, dtype=out_dtype),
                               torch.tensor(neg_inf, device=device, dtype=out_dtype))
    pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)

    captured: Dict[int, torch.Tensor] = {}
    handles = []
    layers = getattr(model.llm.model, "layers", None)
    if collect_layer_idxs and layers is not None:
        for idx in collect_layer_idxs:
            if 0 <= idx < len(layers):
                def _hook(mod, inp, out, idx=idx):
                    t = out[0] if isinstance(out, tuple) else out
                    captured[idx] = t.detach()
                handles.append(layers[idx].register_forward_hook(_hook))
    try:
        with _amp_ctx(device, precision):
            h = model.llm.model(
                inputs_embeds=x, attention_mask=attn_mask_4d, position_ids=pos_ids,
                use_cache=False, return_dict=True,
            ).last_hidden_state
            if skip_seq is not None:
                h = h + skip_seq
    finally:
        for hd in handles:
            hd.remove()
    layer_feats = {}
    for idx, t in captured.items():
        vals = t[valid_tok].float()
        layer_feats[idx] = vals
    return {
        "h": h.float(), "valid_tok": valid_tok, "tick_ids": tick_ids,
        "used_ticks": used_ticks_list, "v_pos": v_pos, "a_pos": a_pos,
        "v_tgt_flat": v_tgt_flat, "v_slices": v_slices,
        "a_tgt_all": a_tgt_all, "a_tgt_frames": a_tgt_frames,
        "ticks": ticks, "layer_feats": layer_feats,
    }


def _accumulate_flow_pair(model, head, cond_chunks, target_chunks, baseline_chunks, stats, key, normalize_delta: bool = False):
    """Accumulate flow matching MSE and copy-baseline MSE over token chunks."""
    if not cond_chunks:
        return
    cond = torch.cat([x.reshape(-1, x.shape[-1]) for x in cond_chunks], dim=0)
    tgt = torch.cat([x.reshape(-1, 768) for x in target_chunks], dim=0)
    base = torch.cat([x.reshape(-1, 768) for x in baseline_chunks], dim=0)
    if cond.shape[0] != tgt.shape[0]:
        raise RuntimeError(f"flow audit shape mismatch cond={tuple(cond.shape)} tgt={tuple(tgt.shape)} key={key}")
    n = int(cond.shape[0])
    if n <= 0:
        return
    if normalize_delta:
        # Match training's per-token unit-RMS delta target normalization when active.
        tgt = model.normalize_delta(tgt)
        base = model.normalize_delta(base)
    l_model = float(model.flow_loss(head, cond, tgt, num_samples=2, huber_beta=0.0).item())
    l_copy = float(F.mse_loss(tgt.float(), base.float()).item())
    rec = stats.setdefault(key, {"model_sum": 0.0, "copy_sum": 0.0, "n": 0})
    rec["model_sum"] += l_model * n
    rec["copy_sum"] += l_copy * n
    rec["n"] += n


def run_persistence_audit(model: MimirV12Live, clips: List[dict], device: torch.device, precision: str,
                          batch_size: int = 8, max_seq_len: int = 768) -> dict:
    _log(f"[persistence] auditing {len(clips)} held-out RealTalk val clips")
    stats: dict = {}
    ret_feats = []
    layer_chunks: Dict[int, List[torch.Tensor]] = defaultdict(list)
    layer_tokens_collected: Dict[int, int] = defaultdict(int)
    n_config = model.llm.config
    total_layers = int(getattr(n_config, "num_hidden_layers", 0) or 0)
    layer_idxs = [i for i in [0, 16, 31] if i < total_layers]

    for start in range(0, len(clips), max(1, batch_size)):
        bclips = clips[start:start + max(1, batch_size)]
        out = audit_forward(model, bclips, device, precision, max_seq_len=max_seq_len, collect_layer_idxs=layer_idxs)
        h = out["h"]
        for idx in layer_idxs:
            lf = out["layer_feats"].get(idx)
            if lf is not None and layer_tokens_collected[idx] < 4096:
                take = min(lf.shape[0], 4096 - layer_tokens_collected[idx])
                layer_chunks[idx].append(lf[:take].cpu())
                layer_tokens_collected[idx] += take
        for bi in range(len(bclips)):
            uT = out["used_ticks"][bi]
            v_sl = out["v_slices"][bi]
            v_tgt = out["v_tgt_flat"][v_sl[0]:v_sl[1]] if v_sl is not None else None
            # ---- Vision horizons 1,2 ticks: raw + delta ----
            for hz in (1, 2):
                cond_chunks, raw_chunks, raw_base, delta_chunks, delta_base = [], [], [], [], []
                for t, (vs, ve) in out["v_pos"][bi].items():
                    if t + hz >= uT or t + hz >= int(out["ticks"][bi]):
                        continue
                    if v_tgt is None or t + hz >= v_tgt.shape[0] or t >= v_tgt.shape[0]:
                        continue
                    cond_chunks.append(h[bi, vs:ve])
                    raw_t = v_tgt[t + hz]
                    prev_t = v_tgt[t]
                    raw_chunks.append(raw_t)
                    raw_base.append(prev_t)
                    delta = raw_t - prev_t
                    delta_chunks.append(delta)
                    delta_base.append(torch.zeros_like(delta))
                _accumulate_flow_pair(model, model.vision_flow_head, cond_chunks, raw_chunks, raw_base, stats, f"v_h{hz}_raw")
                _accumulate_flow_pair(model, model.vision_flow_head, cond_chunks, delta_chunks, delta_base, stats, f"v_h{hz}_delta", normalize_delta=bool(getattr(model, "delta_flow_target", False)))
            # ---- Audio horizons 1,2 ticks + 1-frame 41ms ----
            for hz in (1, 2):
                cond_chunks, raw_chunks, raw_base, delta_chunks, delta_base = [], [], [], [], []
                for t, (as_, ae) in out["a_pos"][bi].items():
                    if t + hz >= uT or t + hz >= out["a_tgt_all"].shape[1]:
                        continue
                    cond_chunks.append(h[bi, as_:ae])
                    raw_t = out["a_tgt_all"][bi, t + hz]
                    prev_t = out["a_tgt_all"][bi, t]
                    raw_chunks.append(raw_t)
                    raw_base.append(prev_t)
                    delta = raw_t - prev_t
                    delta_chunks.append(delta)
                    delta_base.append(torch.zeros_like(delta))
                _accumulate_flow_pair(model, model.audio_flow_head, cond_chunks, raw_chunks, raw_base, stats, f"a_h{hz}_raw")
                _accumulate_flow_pair(model, model.audio_flow_head, cond_chunks, delta_chunks, delta_base, stats, f"a_h{hz}_delta", normalize_delta=bool(getattr(model, "delta_flow_target", False)) or (int(getattr(model, "audio_num_layers", 1)) > 1 and str(getattr(model, "audio_ml_target_mode", "l12")).lower() == "all"))
            # audio 1-frame (41ms) horizon
            cond_chunks, raw_chunks, raw_base, delta_chunks, delta_base = [], [], [], [], []
            n_a = model.N_A
            n_frames = out["a_tgt_frames"].shape[1]
            for t, (as_, ae) in out["a_pos"][bi].items():
                for k in range(min(n_a, ae - as_)):
                    fi = t * n_a + k
                    if fi + 1 >= n_frames:
                        continue
                    cond_chunks.append(h[bi, as_ + k: as_ + k + 1])
                    raw_t = out["a_tgt_frames"][bi, fi + 1]
                    prev_t = out["a_tgt_frames"][bi, fi]
                    raw_chunks.append(raw_t)
                    raw_base.append(prev_t)
                    delta = raw_t - prev_t
                    delta_chunks.append(delta)
                    delta_base.append(torch.zeros_like(delta))
            _accumulate_flow_pair(model, model.audio_flow_head, cond_chunks, raw_chunks, raw_base, stats, "a_frame1_raw")
            _accumulate_flow_pair(model, model.audio_flow_head, cond_chunks, delta_chunks, delta_base, stats, "a_frame1_delta", normalize_delta=bool(getattr(model, "delta_flow_target", False)) or (int(getattr(model, "audio_num_layers", 1)) > 1 and str(getattr(model, "audio_ml_target_mode", "l12")).lower() == "all"))

            # ---- Pooled hidden states for in-clip retrieval ----
            if uT >= 2:
                v_list = [h[bi, out["v_pos"][bi][t][0]:out["v_pos"][bi][t][1]].mean(0) for t in range(uT) if t in out["v_pos"][bi]]
                a_list = [h[bi, out["a_pos"][bi][t][0]:out["a_pos"][bi][t][1]].mean(0) for t in range(uT) if t in out["a_pos"][bi]]
                if len(v_list) >= 2 and len(a_list) >= 2:
                    ret_feats.append((torch.stack(v_list).cpu().numpy(), torch.stack(a_list).cpu().numpy()))

    # Finalize persistence stats
    results = {}
    for key, rec in stats.items():
        if rec["n"] <= 0:
            continue
        lm = rec["model_sum"] / rec["n"]
        lc = rec["copy_sum"] / rec["n"]
        results[key] = {
            "model_loss": round(float(lm), 6),
            "copy_loss": round(float(lc), 6),
            "persistence_skill": round(persistence_skill(lm, lc), 6),
            "n_tokens": int(rec["n"]),
        }

    # Retrieval R@1/R@5
    def _eval_retrieval(pairs):
        r1 = r5 = n = 0
        for q, keys, pos in pairs:
            qn = q / max(float(np.linalg.norm(q)), 1e-8)
            kn = keys / np.maximum(np.linalg.norm(keys, axis=-1, keepdims=True), 1e-8)
            sim = kn @ qn
            rank = int((sim > sim[pos] + 1e-12).sum()) + 1
            r1 += int(rank <= 1); r5 += int(rank <= min(5, len(sim))); n += 1
        return {"r1": round(r1 / max(1, n), 4), "r5": round(r5 / max(1, n), 4), "n": n}
    pairs_temporal_v, pairs_temporal_a, pairs_v2a, pairs_a2v = [], [], [], []
    for v, a in ret_feats:
        T = min(len(v), len(a))
        for t in range(T):
            pairs_v2a.append((v[t], a, t))
            pairs_a2v.append((a[t], v, t))
            if t + 1 < T:
                pairs_temporal_v.append((v[t], v, t + 1))
                pairs_temporal_a.append((a[t], a, t + 1))
    ret = {
        "temporal_vision": _eval_retrieval(pairs_temporal_v),
        "temporal_audio": _eval_retrieval(pairs_temporal_a),
        "cross_modal_v2a": _eval_retrieval(pairs_v2a),
        "cross_modal_a2v": _eval_retrieval(pairs_a2v),
    }
    tv = ret["temporal_vision"]; ta = ret["temporal_audio"]
    v2a = ret["cross_modal_v2a"]; a2v = ret["cross_modal_a2v"]
    ret["temporal"] = {"r1": round((tv["r1"] + ta["r1"]) / 2.0, 4), "r5": round((tv["r5"] + ta["r5"]) / 2.0, 4)}
    ret["cross_modal"] = {"r1": round((v2a["r1"] + a2v["r1"]) / 2.0, 4), "r5": round((v2a["r5"] + a2v["r5"]) / 2.0, 4)}

    # Effective rank
    eff_rank = {}
    for idx in layer_idxs:
        if layer_chunks[idx]:
            feats = torch.cat(layer_chunks[idx], dim=0)
            eff_rank[str(idx)] = round(effective_rank(feats), 4)
        else:
            eff_rank[str(idx)] = None

    # Flatten convenience aliases
    aliases = {}
    for key, rec in results.items():
        aliases[key + "_skill"] = rec["persistence_skill"]
    return {
        "n_clips": len(clips),
        "horizons_ticks": [1, 2],
        "flow_audit": results,
        "aliases": aliases,
        "retrieval": ret,
        "effective_rank": {"layers": eff_rank, "layers_available": layer_idxs},
    }


# ---------------------------------------------------------------------------
# MCQ data loading + media encoding + scoring
# ---------------------------------------------------------------------------

def _find_daily_subset(path_arg: Optional[str]) -> Optional[Path]:
    cands = []
    if path_arg:
        p = Path(path_arg)
        if p.is_file():
            return p
        cands += [p / "subset.json", p / "daily_omni" / "subset.json"]
    cands += [
        Path("data/frontier_mcq/daily_omni/subset.json"),
        Path("data/frontier_mcq_daily_omni/subset.json"),
        Path("data/daily_omni/subset.json"),
    ]
    cands += sorted(Path("data").glob("frontier_mcq*/*/subset.json"))
    for p in cands:
        if p.exists():
            return p
    # HF cache qa.json fallback (metadata only; media path resolved later / synthetic fallback)
    hf_root = Path.home() / ".cache/huggingface/hub/datasets--liarliar--Daily-Omni/snapshots"
    if hf_root.exists():
        for q in sorted(hf_root.glob("*/qa.json")):
            return q
    return None


def _normalize_items(raw_items: List[dict], max_n: int, source: str) -> List[dict]:
    items = []
    for it in raw_items:
        choices = it.get("choices")
        if not choices and isinstance(it.get("Choice"), list):
            choices = it["Choice"]
        if not choices:
            continue
        choices = [_strip_option_prefix(c) for c in choices]
        if len(choices) < 2:
            continue
        gi = it.get("gold_index")
        if gi is None:
            ans = it.get("answer_letter") or it.get("Answer")
            if ans is not None:
                a = str(ans).strip().upper()
                if a in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" and len(a) == 1:
                    gi = ord(a) - ord("A")
            if gi is None and it.get("answer") is not None:
                try:
                    gi = [c.lower() for c in choices].index(str(it["answer"]).strip().lower())
                except Exception:
                    gi = None
        if gi is None or not (0 <= int(gi) < len(choices)):
            continue
        row = dict(it)
        row["choices"] = choices
        row["gold_index"] = int(gi)
        row.setdefault("question", str(it.get("Question", "")))
        row.setdefault("id", f"{source}:{len(items)}")
        items.append(row)
        if len(items) >= max_n:
            break
    return items


def load_mcq_items(path_arg: Optional[str], max_n: int, seed: int = 42) -> Tuple[List[dict], str]:
    p = _find_daily_subset(path_arg)
    if p is None:
        raise RuntimeError("No Daily-Omni subset.json or HF qa.json found; pass --daily-omni-dir")
    if p.name == "qa.json":
        qa = json.loads(p.read_text(encoding="utf-8"))
        items = []
        for i, row in enumerate(qa):
            choices = row.get("Choice") or []
            if len(choices) != 4:
                continue
            ans = str(row.get("Answer", "")).strip().upper()
            if ans not in ("A", "B", "C", "D"):
                continue
            items.append({
                "id": f"daily:{i}", "idx": i, "video_id": str(row.get("video_id", "")),
                "question": str(row.get("Question", "")), "choices": [_strip_option_prefix(c) for c in choices],
                "gold_index": ord(ans) - ord("A"), "video_duration": str(row.get("video_duration", "")),
            })
            if len(items) >= max_n:
                break
        return _normalize_items(items, max_n, "daily_omni"), str(p)
    subset = json.loads(p.read_text(encoding="utf-8"))
    items = _normalize_items(list(subset.get("items") or []), max_n, "daily_omni")
    return items, str(p)


def _synthetic_media(item: dict, model: MimirV12Live, device: torch.device, max_seconds: int):
    """Deterministic synthetic audio+video for offline smoke when media files are absent."""
    T = 4  # 2 seconds @ 2 Hz
    seed = abs(hash(str(item.get("id", item.get("video_id", "syn"))))) % (2 ** 31)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # deterministic time-varying audio (sum of sines)
    n = T * 8000
    tt = np.arange(n, dtype=np.float32) / 16000.0
    f0 = 180.0 + (seed % 120)
    wav = (0.35 * np.sin(2 * np.pi * f0 * tt) + 0.2 * np.sin(2 * np.pi * (f0 * 1.5) * tt + 0.7)).astype(np.float32)
    frames = torch.rand(T, 3, 224, 224, generator=gen)
    return frames, wav


def _decode_media(item: dict, max_seconds: int):
    """Decode Daily-Omni/StressTest item media if present; returns (frames, wav, T) or None."""
    audio_path = item.get("audio_path") or item.get("audio_local_path")
    video_path = item.get("video_path") or item.get("video_local_path")
    if not audio_path or not Path(str(audio_path)).exists():
        return None
    try:
        arr, sr = sf.read(str(audio_path), dtype="float32")
    except Exception:
        return None
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        arr = F.interpolate(t, size=max(1, int(round(len(arr) * 16000.0 / sr))), mode="linear", align_corners=False).squeeze().numpy()
    dur_s = len(arr) / 16000.0
    T = max(2, min(int(max_seconds) * 2, int(math.ceil(dur_s * 2.0))))
    wav = np.zeros(T * 8000, dtype=np.float32)
    n = min(len(arr), T * 8000)
    wav[:n] = arr[:n]
    frames = None
    if video_path and Path(str(video_path)).exists():
        try:
            import av
            frames_u8 = np.zeros((T, 224, 224, 3), dtype=np.uint8)
            targets = [i * 0.5 for i in range(T)]
            ti = 0
            last = None
            with av.open(str(video_path)) as container:
                if container.streams.video:
                    for frame in container.decode(container.streams.video[0]):
                        ft = frame.time
                        if ft is None:
                            continue
                        if ti >= T:
                            break
                        if float(ft) + 1e-6 < targets[ti]:
                            continue
                        img = frame.reformat(width=224, height=224, format="rgb24").to_ndarray()
                        last = img
                        while ti < T and float(ft) + 1e-6 >= targets[ti]:
                            frames_u8[ti] = img
                            ti += 1
            if ti == 0:
                frames = None
            else:
                if ti < T and last is not None:
                    frames_u8[ti:] = last
                frames = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 255.0
        except Exception:
            frames = None
    if frames is None:
        gen = torch.Generator(device="cpu").manual_seed(abs(hash(str(item.get("id", "v")))) % (2 ** 31))
        frames = torch.rand(T, 3, 224, 224, generator=gen)
    return frames, wav, T


@torch.inference_mode()
def encode_media_tokens(model: MimirV12Live, item: dict, device: torch.device, precision: str,
                        max_seconds: int = 30) -> Tuple[dict, str]:
    """Encode item audio/video into model {v_tokens,a_tokens,T} (or synthetic fallback)."""
    dec = _decode_media(item, max_seconds)
    if dec is not None:
        frames, wav, T = dec
        mode = "real"
    else:
        frames, wav = _synthetic_media(item, model, device, max_seconds)
        T = int(frames.shape[0])
        mode = "synthetic_fallback"
    out_dtype = model.llm.get_input_embeddings().weight.dtype
    # Vision
    if frames is not None and model.dino is not None:
        x = (frames.float().to(device) - model.img_mean) / model.img_std
        with _amp_ctx(device, precision):
            patches = model.dino(pixel_values=x.to(torch.bfloat16 if precision == "bf16" else torch.float32)).last_hidden_state[:, 5:, :]
        v_tokens, _ = model.vision_tokens_from_patches(patches.float())
        v_tokens = v_tokens.to(out_dtype)
    elif frames is not None:
        gen = torch.Generator(device="cpu").manual_seed(1234 + T)
        v_tokens = torch.rand(T, model.N_V, model.d_model, generator=gen).to(device=device, dtype=out_dtype)
    else:
        v_tokens = None
    # Audio
    a_skip = None
    if wav is not None and model.wavlm is not None:
        wav_t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0).to(device)
        if int(getattr(model, "audio_num_layers", 1)) > 1:
            with _amp_ctx(device, precision):
                wout = model.wavlm(wav_t, output_hidden_states=True)
            a_ml = model.audio_ml13_from_hidden_states(wout.hidden_states, T)
            a_tok_b, a_skip_b = model.audio_tokens_from_ml13(a_ml, T)
            a_tokens = a_tok_b[0].to(out_dtype)
            a_skip = a_skip_b[0].to(out_dtype) if a_skip_b is not None else None
        else:
            with _amp_ctx(device, precision):
                h50 = model.wavlm(wav_t).last_hidden_state.float()
            h48 = F.interpolate(h50.transpose(1, 2), size=T * 24, mode="linear", align_corners=False).transpose(1, 2)
            a_tokens = model.audio_tokens_from_h48(h48, T)[0].to(out_dtype)
    elif wav is not None:
        gen = torch.Generator(device="cpu").manual_seed(4321 + T)
        a_tokens = torch.rand(T, model.N_A, model.d_model, generator=gen).to(device=device, dtype=out_dtype)
    else:
        a_tokens = None
    return {"v_tokens": v_tokens, "a_tokens": a_tokens, "a_skip": a_skip, "T": int(T)}, mode


def _resize_time_tokens(tok_tensor: Optional[torch.Tensor], T: int) -> Optional[torch.Tensor]:
    if tok_tensor is None:
        return None
    if tok_tensor.shape[0] == T:
        return tok_tensor
    if tok_tensor.shape[0] > T:
        return tok_tensor[:T]
    pad = tok_tensor[-1:].repeat(T - tok_tensor.shape[0], *([1] * (tok_tensor.ndim - 1)))
    return torch.cat([tok_tensor, pad], dim=0)


def _shift_time_tokens(tok_tensor: Optional[torch.Tensor], delta_ticks: int, pad_token: torch.Tensor) -> Optional[torch.Tensor]:
    if tok_tensor is None:
        return None
    T = tok_tensor.shape[0]
    tail = tuple(tok_tensor.shape[1:])
    pad = pad_token
    if tuple(pad.shape) != tail:
        if pad.ndim == len(tail):
            pad = pad.reshape(tail).expand(tail)
        elif pad.ndim == 1 and len(tail) >= 1 and tail[-1] == pad.shape[0]:
            pad = pad.reshape(*([1] * (len(tail) - 1)), -1).expand(tail)
        else:
            pad = pad.reshape(-1).expand(tail)
    out = pad.unsqueeze(0).expand(T, *tail).clone()
    if delta_ticks > 0:
        keep = max(0, T - delta_ticks)
        if keep > 0:
            out[delta_ticks:] = tok_tensor[:keep]
    elif delta_ticks < 0:
        s = -delta_ticks
        if s < T:
            out[:T - s] = tok_tensor[s:]
    else:
        out = tok_tensor.clone()
    return out


def _chunk_ids(ids: List[int], k: int) -> List[List[int]]:
    if not ids:
        return [[]]
    return [ids[i:i + k] for i in range(0, len(ids), k)]


def _build_prompt(question: str, choices: List[str], hint: str = "") -> str:
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    opts = "\n".join(f"{labels[i]}. {c}" for i, c in enumerate(choices))
    if hint:
        return f"Question: {question}\n{opts}\nHint: {hint}\nAnswer:"
    return f"Question: {question}\n{opts}\nAnswer:"


@torch.inference_mode()
def score_rows_logits(
    model: MimirV12Live,
    tok,
    eot_id: int,
    device: torch.device,
    precision: str,
    rows: List[dict],
    batch_size: int = 8,
    return_logits: bool = False,
    contiguous_text: bool = False,
) -> List[dict]:
    """Score option rows [prompt + candidate chunks] conditioned on per-row media tokens.

    Each row: {"prompt_chunks": [...], "cand_chunks": [...], "media_tokens": dict|None, "T_media": int,
               "item_i": int, "oi": int}.
    When contiguous_text=True, post-sensory prompt+candidate text is packed as ONE
    clean contiguous stream (no dummy sensory mask tokens / BOTs between the
    prompt's "Answer:" and the candidate option), matching forward_batch's
    contiguous_text_after_sensory=True layout exactly.
    Returns list of {"sum_lp", "mean_lp", "count", "logits", "targets"} aligned with rows.
    """
    results: List[dict] = [None] * len(rows)  # type: ignore
    emb_layer = model.llm.get_input_embeddings()
    out_dtype = emb_layer.weight.dtype
    N_V, N_A, N_SENSORY = model.N_V, model.N_A, model.N_SENSORY
    D = model.d_model
    m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
    m_aud = model.mask_tokens[CH_AUDIO].to(out_dtype)
    bot_e = model.bot_token[0].to(out_dtype)

    for start in range(0, len(rows), max(1, batch_size)):
        sub = rows[start:start + max(1, batch_size)]
        B = len(sub)
        seq_lens = []
        for r in sub:
            prompt_chunks = r["prompt_chunks"]
            cand_chunks = r["cand_chunks"]
            text_chunks = prompt_chunks + cand_chunks
            T_media = int(r.get("T_media", 0))
            if contiguous_text:
                flat_len = sum(len(c) for c in text_chunks)
                S_i = T_media * (N_SENSORY + 1) + flat_len
            else:
                S_i = (T_media + len(text_chunks)) * (N_SENSORY + 1) + sum(len(c) for c in text_chunks)
            seq_lens.append(S_i)
        S = max(seq_lens)
        x = torch.zeros(B, S, D, device=device, dtype=out_dtype)
        mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
        slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
        tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
        valid_tok = torch.zeros(B, S, device=device, dtype=torch.bool)
        contig_mask = torch.zeros(B, S, device=device, dtype=torch.bool)
        tgt_w_ids = torch.full((B, S), -100, device=device, dtype=torch.long)
        score_mask = torch.zeros(B, S, device=device, dtype=torch.bool)
        has_skip = any(
            (r.get("media_tokens") or {}).get("a_skip") is not None for r in sub
        )
        skip_seq = torch.zeros(B, S, D, device=device, dtype=out_dtype) if has_skip else None

        for bi, r in enumerate(sub):
            prompt_chunks = r["prompt_chunks"]
            cand_chunks = r["cand_chunks"]
            text_chunks = prompt_chunks + cand_chunks
            n_prompt = len(prompt_chunks)
            media = r.get("media_tokens") or {}
            T_media = int(r.get("T_media", 0))
            v_tokens = media.get("v_tokens") if T_media > 0 else None
            a_tokens = media.get("a_tokens") if T_media > 0 else None
            a_skip = media.get("a_skip") if T_media > 0 else None
            pos = 0
            if contiguous_text:
                # Media ticks: [V][A][BOT] with no LM loss.
                for t in range(T_media):
                    if v_tokens is not None:
                        x[bi, pos:pos + N_V] = v_tokens[t].to(device=device, dtype=out_dtype)
                    else:
                        x[bi, pos:pos + N_V] = m_vis
                    mod_type[bi, pos:pos + N_V] = CH_VISION
                    slot_ids[bi, pos:pos + N_V] = torch.arange(0, N_V, device=device)
                    tick_ids[bi, pos:pos + N_V] = t
                    valid_tok[bi, pos:pos + N_V] = True
                    pos += N_V
                    if a_tokens is not None:
                        x[bi, pos:pos + N_A] = a_tokens[t].to(device=device, dtype=out_dtype)
                        if skip_seq is not None and a_skip is not None and t < a_skip.shape[0]:
                            skip_seq[bi, pos:pos + N_A] = a_skip[t].to(device=device, dtype=out_dtype)
                    else:
                        x[bi, pos:pos + N_A] = m_aud
                    mod_type[bi, pos:pos + N_A] = CH_AUDIO
                    slot_ids[bi, pos:pos + N_A] = torch.arange(N_V, N_SENSORY, device=device)
                    tick_ids[bi, pos:pos + N_A] = t
                    valid_tok[bi, pos:pos + N_A] = True
                    pos += N_A
                    x[bi, pos] = bot_e
                    mod_type[bi, pos] = CH_TEXT
                    slot_ids[bi, pos] = 0
                    tick_ids[bi, pos] = t
                    valid_tok[bi, pos] = True
                    pos += 1
                # One clean contiguous post-sensory text stream (no dummy masks/BOTs).
                prompt_flat = [int(t) for c in prompt_chunks for t in c]
                cand_flat = [int(t) for c in cand_chunks for t in c]
                flat = prompt_flat + cand_flat
                M = len(flat)
                P = len(prompt_flat)
                L_cand = len(cand_flat)
                if M > 0:
                    pos_base = pos
                    x[bi, pos_base:pos_base + M] = emb_layer(
                        torch.tensor(flat, device=device, dtype=torch.long)
                    )
                    mod_type[bi, pos_base:pos_base + M] = CH_TEXT
                    slot_ids[bi, pos_base:pos_base + M] = torch.arange(M, device=device)
                    tick_ids[bi, pos_base:pos_base + M] = T_media
                    valid_tok[bi, pos_base:pos_base + M] = True
                    contig_mask[bi, pos_base:pos_base + M] = True
                    if P > 0 and L_cand > 0:
                        # Position P-1 predicts cand[0], candidate positions predict
                        # the next candidate token, final position predicts <eos>.
                        for j in range(P - 1, M - 1):
                            tgt_w_ids[bi, pos_base + j] = int(flat[j + 1])
                            score_mask[bi, pos_base + j] = True
                        tgt_w_ids[bi, pos_base + M - 1] = int(eot_id)
                        score_mask[bi, pos_base + M - 1] = True
                    pos += M
                assert pos == seq_lens[bi], (pos, seq_lens[bi])
                continue

            T_total = T_media + len(text_chunks)
            for t in range(T_total):
                if t < T_media and v_tokens is not None:
                    x[bi, pos:pos + N_V] = v_tokens[t].to(device=device, dtype=out_dtype)
                else:
                    x[bi, pos:pos + N_V] = m_vis
                mod_type[bi, pos:pos + N_V] = CH_VISION
                slot_ids[bi, pos:pos + N_V] = torch.arange(0, N_V, device=device)
                tick_ids[bi, pos:pos + N_V] = t
                valid_tok[bi, pos:pos + N_V] = True
                pos += N_V
                if t < T_media and a_tokens is not None:
                    x[bi, pos:pos + N_A] = a_tokens[t].to(device=device, dtype=out_dtype)
                    if skip_seq is not None and a_skip is not None and t < a_skip.shape[0]:
                        skip_seq[bi, pos:pos + N_A] = a_skip[t].to(device=device, dtype=out_dtype)
                else:
                    x[bi, pos:pos + N_A] = m_aud
                mod_type[bi, pos:pos + N_A] = CH_AUDIO
                slot_ids[bi, pos:pos + N_A] = torch.arange(N_V, N_SENSORY, device=device)
                tick_ids[bi, pos:pos + N_A] = t
                valid_tok[bi, pos:pos + N_A] = True
                pos += N_A
                if t < T_media:
                    w_t: List[int] = []
                    is_cand_tick = False
                else:
                    k = t - T_media
                    w_t = text_chunks[k]
                    is_cand_tick = k >= n_prompt
                n_w = 1 + len(w_t)
                x[bi, pos] = bot_e
                if w_t:
                    w_ten = torch.tensor(w_t, device=device, dtype=torch.long)
                    x[bi, pos + 1:pos + n_w] = emb_layer(w_ten)
                mod_type[bi, pos:pos + n_w] = CH_TEXT
                slot_ids[bi, pos:pos + n_w] = torch.arange(n_w, device=device)
                tick_ids[bi, pos:pos + n_w] = t
                valid_tok[bi, pos:pos + n_w] = True
                if is_cand_tick:
                    tgt_w_ids[bi, pos:pos + n_w] = torch.tensor(list(w_t) + [eot_id], device=device, dtype=torch.long)
                    score_mask[bi, pos:pos + n_w] = True
                pos += n_w
            assert pos == seq_lens[bi], (pos, seq_lens[bi])

        is_w = mod_type == CH_TEXT
        sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, N_SENSORY - 1)].to(out_dtype)
        w_emb = model.w_subpos_emb[slot_ids.clamp(0, model.max_w_per_tick + 1)].to(out_dtype)
        slot_emb = torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
        if contiguous_text:
            slot_emb = torch.where(contig_mask.unsqueeze(-1), torch.zeros_like(slot_emb), slot_emb)
        x = x + slot_emb
        x = model.apply_input_adapters(x, mod_type)
        allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        neg_inf = torch.finfo(out_dtype).min
        attn_mask_4d = torch.where(allowed, torch.zeros(1, device=device, dtype=out_dtype),
                                   torch.tensor(neg_inf, device=device, dtype=out_dtype))
        pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
        with _amp_ctx(device, precision):
            h = model.llm.model(
                inputs_embeds=x,
                attention_mask=attn_mask_4d,
                position_ids=pos_ids,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            if skip_seq is not None:
                h = h + skip_seq

        for bi in range(B):
            mask = score_mask[bi]
            cnt = int(mask.sum().item())
            if cnt == 0:
                results[start + bi] = {"sum_lp": 0.0, "mean_lp": 0.0, "count": 0, "logits": None, "targets": None}
                continue
            logits = model.decode_lm_logits(h[bi][mask]).float()
            targets = tgt_w_ids[bi][mask]
            logp = F.log_softmax(logits, dim=-1)
            gathered = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            results[start + bi] = {
                "sum_lp": float(gathered.sum().item()),
                "mean_lp": float(gathered.mean().item()),
                "count": cnt,
                "logits": logits if return_logits else None,
                "targets": targets if return_logits else None,
            }
    return results


def _make_hint_text(item: dict, frac: float) -> str:
    src = ""
    for k in ("hint", "transcript", "text"):
        v = item.get(k)
        if isinstance(v, str) and v.strip():
            src = v.strip(); break
    if not src:
        src = str(item.get("question", ""))
    words = src.split()
    if not words or frac <= 0.0:
        return ""
    k = int(round(frac * len(words)))
    k = max(1, min(len(words), k)) if frac > 0 else 0
    return " ".join(words[:k])


def _build_condition_media(media: dict, condition: str, partner_media: Optional[dict],
                           model: MimirV12Live) -> Tuple[dict, int]:
    T = int(media.get("T", 0))
    v = media.get("v_tokens")
    a = media.get("a_tokens")
    askip = media.get("a_skip")
    pskip = partner_media.get("a_skip") if partner_media else None
    if condition == "full":
        return {"v_tokens": v, "a_tokens": a, "a_skip": askip, "T": T}, T
    if condition == "blind":
        return {"v_tokens": None, "a_tokens": a, "a_skip": askip, "T": T}, T
    if condition == "deaf":
        return {"v_tokens": v, "a_tokens": None, "a_skip": None, "T": T}, T
    if condition == "text_only":
        return {"v_tokens": None, "a_tokens": None, "a_skip": None, "T": 0}, 0
    if condition == "pair_swapped":
        pa = partner_media.get("a_tokens") if partner_media else None
        pa = _resize_time_tokens(pa, T)
        ps = _resize_time_tokens(pskip, T) if pskip is not None else None
        return {"v_tokens": v, "a_tokens": pa, "a_skip": ps, "T": T}, T
    if condition == "time_shifted":
        pad = model.mask_tokens[CH_AUDIO]
        shifted = _shift_time_tokens(a, 4, pad)  # +2.0s = 4 ticks @ 2Hz
        sskip = None
        if askip is not None:
            zero_pad = torch.zeros(askip.shape[-1], device=askip.device, dtype=askip.dtype)
            sskip = _shift_time_tokens(askip, 4, zero_pad)
        return {"v_tokens": v, "a_tokens": shifted, "a_skip": sskip, "T": T}, T
    raise ValueError(condition)


def evaluate_mcq(
    model: MimirV12Live,
    tok,
    eot_id: int,
    device: torch.device,
    precision: str,
    items: List[dict],
    batch_size: int = 8,
    max_seconds: int = 30,
    run_hints: bool = True,
    benchmark_name: str = "Daily-Omni",
    contiguous_text: bool = False,
) -> dict:
    t0 = time.time()
    N = len(items)
    if N == 0:
        return {"benchmark": benchmark_name, "n_items": 0, "conditions": {}, "error": "no items"}
    n_choices = len(items[0]["choices"])
    max_w = int(getattr(model, "max_w_per_tick", 12))

    _log(f"[mcq:{benchmark_name}] scoring {N} items x {n_choices} options x 4 cyclic permutations x 6 conditions")
    media_cache: Dict[int, dict] = {}
    item_mode: Dict[int, str] = {}
    modes_count = defaultdict(int)

    def get_media(i: int) -> dict:
        if i not in media_cache:
            mt, mode = encode_media_tokens(model, items[i], device, precision, max_seconds=max_seconds)
            media_cache[i] = mt
            item_mode[i] = mode
            modes_count[mode] += 1
        return media_cache[i]

    scores = {c: [[[] for _ in range(len(items[i]["choices"]))] for i in range(N)] for c in CONDITIONS}
    mscd_scores = {a: [[[] for _ in range(len(items[i]["choices"]))] for i in range(N)] for a in MSCD_ALPHAS}
    perms = cyclic_permutations(n_choices)
    group_size = max(1, int(batch_size) // max(1, n_choices))

    for rot, order in enumerate(perms):
        for gs in range(0, N, group_size):
            gidx = list(range(gs, min(N, gs + group_size)))
            cond_results: Dict[str, Tuple[List[dict], List[Tuple[int, int]]]] = {}
            for cond in CONDITIONS:
                rows = []
                row_meta = []
                for i in gidx:
                    item = items[i]
                    choices = item["choices"]
                    rotated = [choices[j] for j in order]
                    prompt = _build_prompt(str(item.get("question", "")), rotated)
                    prompt_chunks = _chunk_ids(tok.encode(prompt, add_special_tokens=False), max_w)
                    media = get_media(i)
                    partner_media = get_media((i + 1) % N) if cond == "pair_swapped" and N > 1 else None
                    cm, Tm = _build_condition_media(media, cond, partner_media, model)
                    for oi, ch in enumerate(choices):
                        cand_ids = tok.encode(" " + str(ch).strip(), add_special_tokens=False)
                        rows.append({
                            "prompt_chunks": prompt_chunks,
                            "cand_chunks": _chunk_ids(cand_ids, max_w),
                            "media_tokens": cm,
                            "T_media": Tm,
                        })
                        row_meta.append((i, oi))
                res = score_rows_logits(
                    model, tok, eot_id, device, precision, rows,
                    batch_size=batch_size, return_logits=(cond in ("full", "text_only")),
                    contiguous_text=contiguous_text,
                )
                cond_results[cond] = (res, row_meta)
                for k, rr in enumerate(res):
                    i, oi = row_meta[k]
                    scores[cond][i][oi].append(rr["mean_lp"])
            full_res, full_meta = cond_results["full"]
            text_res, text_meta = cond_results["text_only"]
            assert full_meta == text_meta
            for k in range(len(full_res)):
                rl_f, rl_t = full_res[k], text_res[k]
                if rl_f["logits"] is None or rl_t["logits"] is None:
                    continue
                if rl_f["logits"].shape != rl_t["logits"].shape:
                    continue
                i, oi = full_meta[k]
                for alpha in MSCD_ALPHAS:
                    comb = mscd_contrast_logits(rl_f["logits"], rl_t["logits"], alpha)
                    mscd_scores[alpha][i][oi].append(_length_norm_logp_from_logits(comb, rl_f["targets"]))
        _log(f"[mcq:{benchmark_name}] finished permutation {rot + 1}/4")

    avg_scores = {}
    for cond in CONDITIONS:
        avg_scores[cond] = [[
            float(np.mean(scores[cond][i][oi])) if scores[cond][i][oi] else 0.0
            for oi in range(len(items[i]["choices"]))
        ] for i in range(N)]
    avg_mscd = {}
    for alpha in MSCD_ALPHAS:
        avg_mscd[alpha] = [[
            float(np.mean(mscd_scores[alpha][i][oi])) if mscd_scores[alpha][i][oi] else 0.0
            for oi in range(len(items[i]["choices"]))
        ] for i in range(N)]

    def _summarize(score_list):
        correct = 0
        margins = []
        gold_lps = []
        for i in range(N):
            sc = score_list[i]
            gi = int(items[i]["gold_index"])
            pred = int(np.argmax(sc))
            correct += int(pred == gi)
            margins.append(option_margin(sc, gi))
            gold_lps.append(float(sc[gi]))
        return {
            "n": N,
            "accuracy_pct": round(100.0 * correct / max(1, N), 2),
            "correct": int(correct),
            "mean_margin": round(float(np.mean(margins)) if margins else 0.0, 6),
            "mean_gold_logprob": round(float(np.mean(gold_lps)) if gold_lps else 0.0, 6),
        }

    conditions_out = {c: {**_summarize(avg_scores[c]), "label": COND_LABELS[c]} for c in CONDITIONS}
    pmi_scores = [pmi_calibrated_scores(avg_scores["full"][i], avg_scores["text_only"][i]) for i in range(N)]
    pmi_out = _summarize(pmi_scores)
    pmi_out["definition"] = "log P(y|A,V,T) - log P(y|0,0,T)"

    deltas_pp = {
        "full_minus_blind": round(conditions_out["full"]["accuracy_pct"] - conditions_out["blind"]["accuracy_pct"], 2),
        "full_minus_deaf": round(conditions_out["full"]["accuracy_pct"] - conditions_out["deaf"]["accuracy_pct"], 2),
        "full_minus_text_only": round(conditions_out["full"]["accuracy_pct"] - conditions_out["text_only"]["accuracy_pct"], 2),
        "full_minus_pair_swapped": round(conditions_out["full"]["accuracy_pct"] - conditions_out["pair_swapped"]["accuracy_pct"], 2),
        "full_minus_time_shifted": round(conditions_out["full"]["accuracy_pct"] - conditions_out["time_shifted"]["accuracy_pct"], 2),
    }
    delta_fusion = round(conditions_out["full"]["accuracy_pct"] - max(
        conditions_out["blind"]["accuracy_pct"], conditions_out["deaf"]["accuracy_pct"]), 2)
    delta_shift = round(conditions_out["full"]["accuracy_pct"] - conditions_out["time_shifted"]["accuracy_pct"], 2)

    mscd_out = {f"alpha_{alpha}": _summarize(avg_mscd[alpha]) for alpha in MSCD_ALPHAS}
    mscd_out["definition"] = "logits_Full - alpha * logits_Text (zero-training contrastive decoding on candidate token logits)"
    mscd_out["alphas"] = list(MSCD_ALPHAS)

    hinted = {"levels": {}}
    if run_hints:
        hint_items = items[:min(N, 200)]
        for frac in HINT_LEVELS:
            level_res = {}
            for cond in ("full", "text_only"):
                rows = []
                meta = []
                for gi in range(len(hint_items)):
                    item = hint_items[gi]
                    choices = item["choices"]
                    hint_text = _make_hint_text(item, frac)
                    prompt = _build_prompt(str(item.get("question", "")), choices, hint_text)
                    prompt_chunks = _chunk_ids(tok.encode(prompt, add_special_tokens=False), max_w)
                    media = get_media(gi)
                    cm, Tm = _build_condition_media(media, cond, None, model)
                    for oi, ch in enumerate(choices):
                        cand_ids = tok.encode(" " + str(ch).strip(), add_special_tokens=False)
                        rows.append({
                            "prompt_chunks": prompt_chunks,
                            "cand_chunks": _chunk_ids(cand_ids, max_w),
                            "media_tokens": cm,
                            "T_media": Tm,
                        })
                        meta.append((gi, oi))
                res = score_rows_logits(
                    model, tok, eot_id, device, precision, rows,
                    batch_size=batch_size, contiguous_text=contiguous_text,
                )
                lps = [[0.0] * len(hint_items[gi]["choices"]) for gi in range(len(hint_items))]
                for k, rr in enumerate(res):
                    gi, oi = meta[k]
                    lps[gi][oi] = rr["mean_lp"]
                correct = 0
                margins = []
                gold_lps = []
                for gi in range(len(hint_items)):
                    sc = lps[gi]
                    gold = int(hint_items[gi]["gold_index"])
                    correct += int(int(np.argmax(sc)) == gold)
                    margins.append(option_margin(sc, gold))
                    gold_lps.append(float(sc[gold]))
                level_res[cond] = {
                    "n": len(hint_items),
                    "accuracy_pct": round(100.0 * correct / max(1, len(hint_items)), 2),
                    "correct": int(correct),
                    "mean_margin": round(float(np.mean(margins)) if margins else 0.0, 6),
                    "mean_gold_logprob": round(float(np.mean(gold_lps)) if gold_lps else 0.0, 6),
                }
            hinted["levels"][str(frac)] = level_res
        hinted["slice_n"] = len(hint_items)

    per_item = []
    for i, it in enumerate(items):
        per_item.append({
            "id": it.get("id"),
            "gold_index": int(it["gold_index"]),
            "media_mode": item_mode.get(i, "unused"),
            "full_scores": [round(float(x), 6) for x in avg_scores["full"][i]],
            "text_only_scores": [round(float(x), 6) for x in avg_scores["text_only"][i]],
            "pmi_scores": [round(float(x), 6) for x in pmi_scores[i]],
        })

    media_mode = "real" if modes_count.get("real", 0) > 0 and modes_count.get("synthetic_fallback", 0) == 0 else (
        "mixed" if modes_count.get("real", 0) > 0 else "synthetic_fallback"
    )
    return {
        "benchmark": benchmark_name,
        "n_items": N,
        "n_choices": n_choices,
        "cyclic_permutations": 4,
        "media_mode": media_mode,
        "media_mode_counts": dict(modes_count),
        "scoring": (
            "length-normalized conditional option log-likelihood (mean token log P) averaged over 4 cyclic option permutations"
            + (" [clean contiguous post-sensory text]" if contiguous_text else " [legacy tick-masked text]")
        ),
        "contiguous_text": bool(contiguous_text),
        "conditions": conditions_out,
        "pmi_calibrated": pmi_out,
        "deltas_pp": deltas_pp,
        "delta_fusion": delta_fusion,
        "delta_shift": delta_shift,
        "mscd": mscd_out,
        "hinted_scaling": hinted,
        "per_item": per_item,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Mimir v13 Step 0 zero-training diagnostic eval suite")
    ap.add_argument("--ckpt", default="checkpoints/v12_smollm2_360m_wave2_real_cache/step_06500_best.pt")
    ap.add_argument("--out-json", default="docs/results/v12_phase0_step0_diagnostics.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--cache-dir", default=None, help="Cache root containing realtalk_val/shard_*.pt (auto-detects data/v12_val_probe)")
    ap.add_argument("--daily-omni-dir", default=None, help="Daily-Omni dir / frontier_mcq root / subset.json (auto-detected)")
    ap.add_argument("--max-n", type=int, default=200, help="Max MCQ items (Daily-Omni slice)")
    ap.add_argument("--batch-size", type=int, default=8, help="Batched option rows per forward")
    ap.add_argument("--max-val-clips", type=int, default=16, help="Max held-out RealTalk val clips for flow/retrieval/rank audit")
    ap.add_argument("--max-media-seconds", type=int, default=30, help="Max media seconds decoded per MCQ item")
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-persistence", action="store_true")
    ap.add_argument("--skip-mcq", action="store_true")
    ap.add_argument("--skip-hints", action="store_true")
    ap.add_argument("--contiguous-text", action="store_true", default=False,
                    help="Force clean contiguous post-sensory text scoring for Daily-Omni/StressTest MCQ (auto-enabled when checkpoint config has contiguous_text=True)")
    args = ap.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        _log("CUDA requested but unavailable; falling back to cpu")
        device = torch.device("cpu")
        args.precision = "fp32"
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    t_all = time.time()
    model, ck, cfg, tok, load_info = load_model_from_ckpt(args.ckpt, device, precision=args.precision)
    eot_id = int(tok.eos_token_id)
    use_contiguous = bool(args.contiguous_text or cfg.get("contiguous_text", False))
    _log(f"[mcq] contiguous_text_scoring={use_contiguous} (flag={args.contiguous_text} ckpt={cfg.get('contiguous_text', False)})")
    res = {
        "ckpt": str(args.ckpt),
        "step": ck.get("step", -1) if isinstance(ck, dict) else -1,
        "model_config": cfg,
        "load_info": {
            "loaded": load_info["loaded"],
            "loaded_non_resampler": load_info["loaded_non_resampler"],
            "skipped_shape_count": load_info["skipped_shape_count"],
            "skipped_shape_keys": load_info["skipped_shape_keys"],
            "skipped_resampler_count": load_info["skipped_resampler_count"],
            "missing_required_count": load_info["missing_required_count"],
        },
        "device": str(device),
        "precision": args.precision,
        "contiguous_text_scoring": bool(use_contiguous),
    }

    if not args.skip_persistence:
        shards = find_val_shards(args.cache_dir)
        if not shards:
            res["persistence"] = {"error": "no held-out RealTalk val shards found", "searched_cache_dir": args.cache_dir}
            _log("[persistence] WARNING: no held-out RealTalk val shards found")
        else:
            _log(f"[persistence] val shards={[str(s) for s in shards]}")
            clips = load_val_clips(shards, max(1, args.max_val_clips))
            res["persistence"] = run_persistence_audit(
                model, clips, device, args.precision, batch_size=args.batch_size, max_seq_len=args.max_seq_len
            )
            _log(f"[persistence] done clips={len(clips)} keys={list(res['persistence']['flow_audit'].keys())}")
    if not args.skip_mcq:
        items, source = load_mcq_items(args.daily_omni_dir, max(1, args.max_n), seed=args.seed)
        _log(f"[mcq] loaded {len(items)} items from {source}")
        res["mcq"] = evaluate_mcq(
            model, tok, eot_id, device, args.precision, items,
            batch_size=args.batch_size, max_seconds=args.max_media_seconds,
            run_hints=not args.skip_hints, benchmark_name="Daily-Omni",
            contiguous_text=use_contiguous,
        )
        # Optional StressTest MCQ subset if present locally
        stress_candidates = []
        if args.daily_omni_dir:
            sp = Path(args.daily_omni_dir)
            stress_candidates += [sp / "stress_test" / "subset.json", sp / "stress_test.json"]
        stress_candidates += [
            Path("data/frontier_mcq/stress_test/subset.json"),
            Path("data/frontier_mcq_stress_test/subset.json"),
            Path("data/stress_test_mcq/subset.json"),
        ]
        stress_path = next((p for p in stress_candidates if p.exists()), None)
        if stress_path is not None:
            try:
                subset = json.loads(stress_path.read_text(encoding="utf-8"))
                raw = subset.get("items") if isinstance(subset, dict) else subset
                s_items = _normalize_items(list(raw or []), max(1, args.max_n), "stress_test")
                if s_items:
                    res["stress_test"] = evaluate_mcq(
                        model, tok, eot_id, device, args.precision, s_items,
                        batch_size=args.batch_size, max_seconds=args.max_media_seconds,
                        run_hints=False, benchmark_name="StressTest",
                        contiguous_text=use_contiguous,
                    )
                else:
                    res["stress_test"] = {"present": False, "reason": f"no valid MCQ items in {stress_path}"}
            except Exception as e:
                res["stress_test"] = {"present": False, "reason": str(e)}
        else:
            res["stress_test"] = {"present": False, "reason": "no prepared StressTest MCQ subset found locally"}

    res["elapsed_s"] = round(time.time() - t_all, 2)
    if device.type == "cuda":
        res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    _log(f"SAVED {out_path} (elapsed={res['elapsed_s']}s, peak_vram={res.get('peak_vram_gib')} GiB)")

    print("\n=== MIMIR v13 STEP 0 DIAGNOSTIC SUMMARY ===")
    if "persistence" in res and "flow_audit" in res["persistence"]:
        pa = res["persistence"]
        print("Persistence Skill (1 - L_model/L_copy):")
        for k, v in pa["flow_audit"].items():
            print(f"  {k:14s}: skill={v['persistence_skill']:+.4f} (model={v['model_loss']:.4f}, copy={v['copy_loss']:.4f})")
        print("Retrieval:", pa["retrieval"])
        print("Effective rank:", pa["effective_rank"])
    if "mcq" in res and res["mcq"].get("n_items", 0) > 0:
        m = res["mcq"]
        print(f"\nDaily-Omni MCQ n={m['n_items']} media_mode={m['media_mode']} (random=25%)")
        for c in CONDITIONS:
            cc = m["conditions"][c]
            print(f"  {c:14s}: acc={cc['accuracy_pct']:6.2f}% margin={cc['mean_margin']:+.4f}")
        print(f"  PMI-calibrated : acc={m['pmi_calibrated']['accuracy_pct']:6.2f}% margin={m['pmi_calibrated']['mean_margin']:+.4f}")
        print(f"  delta_fusion={m['delta_fusion']:+.2f}pp delta_shift={m['delta_shift']:+.2f}pp")
        print("  MSCD:", {k: m["mscd"][k]["accuracy_pct"] for k in m["mscd"] if k.startswith("alpha_")})
        print("  Hinted:", {lv: {c: m["hinted_scaling"]["levels"][lv][c]["accuracy_pct"] for c in ("full", "text_only")} for lv in m["hinted_scaling"]["levels"]})


if __name__ == "__main__":
    main()
