#!/usr/bin/env python3
"""Mimir v12 Audio Prosody Emergent Probe (ESD same-words kill-test + layer retention).

Probe A (Same-Words, Different-Emotion Kill-Test on ESD):
  - English ESD only, unseen speakers 0011..0020.
  - Every kept transcript appears with ALL 5 emotions (anger, happiness, neutral,
    sadness, surprise) for every kept speaker AND across all 10 speakers, so every
    utterance's transcript is 100% identical across the 5 classes -> text prior is
    exactly chance (20%).
  - Compare 5-class accuracy & macro-F1 (speaker-grouped 5-fold OOF) of:
        raw frozen WavLM L12 mean-pool
        Mimir v12 AUD hidden states (final LLM layer, mean over AUD slots)
        Mimir v12 BOT hidden states (final LLM layer, mean+last BOT slot, as showdown)

Probe B (Layer-by-Layer Prosody Retention):
  - Fit lightweight Ridge regression (GroupKFold by speaker, 5 folds) to predict
    per-utterance prosody targets from hidden states at LLM layers 0, 8, 16, 24, 31
    and raw WavLM L12:
        mean/std RMS loudness (dB), median F0 (Hz, autocorrelation), voiced fraction,
        speaking-rate (energy-envelope peak rate per second).
  - Reports out-of-fold R^2 per layer, so we see whether SmolLM2 preserves or strips
    prosody in upper layers.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import build_overclock_attn_mask
from mimir.model_v12_live import MimirV12Live, resolve_model_config, resolve_resampler_version, load_checkpoint_state_safe
from eval_v12_live_showdown import decode_wav_16k

EMOTIONS = ["anger", "happiness", "neutral", "sadness", "surprise"]
EMO_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}


def audio_ticks_ceil(wav_len: int) -> int:
    dur_s = max(0.5, min(10.0, wav_len / 16000.0))
    return max(2, min(20, int(math.ceil(dur_s * 2.0 - 1e-6))))


def select_same_transcript_rows(ds, n_transcripts: int = 16, seed: int = 42):
    """Select exact-parallel ESD English rows, unseen speakers > 0010.

    Returns (row_indices, meta_rows) where each chosen transcript has 10 speakers x
    5 emotions = 50 rows (or fewer only if dataset has missing combos, which we
    filter out by requiring completeness).
    """
    meta = ds.select_columns(["transcript", "emotion", "speaker_id", "language"])
    combos: Dict[str, set] = {}
    for r in meta:
        lang = str(r.get("language", "")).lower()
        if "en" not in lang or "zh" in lang:
            continue
        spk = str(r.get("speaker_id", ""))
        if not spk.isdigit() or int(spk) <= 10:
            continue
        emo = str(r.get("emotion", "")).strip().lower()
        if emo not in EMO_TO_ID:
            continue
        tr = str(r.get("transcript", "")).strip()
        if not tr:
            continue
        combos.setdefault(tr, set()).add((spk, emo))

    speakers = sorted({s for cs in combos.values() for s, _ in cs})
    valid_transcripts = sorted(
        tr for tr, cs in combos.items()
        if len(cs) == len(speakers) * len(EMOTIONS)
        and all((s, e) in cs for s in speakers for e in EMOTIONS)
    )
    if not valid_transcripts:
        raise RuntimeError("No complete same-transcript 5-emotion ESD groups found")
    rng = random.Random(seed)
    chosen = rng.sample(valid_transcripts, min(n_transcripts, len(valid_transcripts)))
    chosen_set = set(chosen)

    row_indices = []
    seen = set()
    for i, r in enumerate(meta):
        lang = str(r.get("language", "")).lower()
        if "en" not in lang or "zh" in lang:
            continue
        spk = str(r.get("speaker_id", ""))
        if not spk.isdigit() or int(spk) <= 10:
            continue
        tr = str(r.get("transcript", "")).strip()
        emo = str(r.get("emotion", "")).strip().lower()
        if tr not in chosen_set or emo not in EMO_TO_ID:
            continue
        key = (tr, spk, emo)
        if key in seen:
            continue
        seen.add(key)
        row_indices.append((i, tr, spk, emo, EMO_TO_ID[emo]))
    return row_indices, speakers, len(valid_transcripts)


def extract_prosody_targets(wav: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    """Compute per-utterance prosody targets from a 16 kHz mono waveform."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    dur = max(1e-3, len(wav) / float(sr))

    # --- RMS loudness (25 ms frames, 10 ms hop) ---
    fl, hop = 400, 160
    wav_pad = np.pad(wav, (0, fl - len(wav))) if len(wav) < fl else wav
    n_rms_frames = max(1, 1 + (len(wav_pad) - fl) // hop)
    frames = np.lib.stride_tricks.sliding_window_view(wav_pad, fl)[::hop][:n_rms_frames]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-6)
    rms_mean_db = float(np.mean(rms_db))
    rms_std_db = float(np.std(rms_db))

    # --- F0 & voiced fraction via normalized autocorrelation (40 ms frames) ---
    fl_f0 = 640
    win = np.hanning(fl_f0).astype(np.float32)
    wav_pad_f0 = np.pad(wav, (0, fl_f0 - len(wav))) if len(wav) < fl_f0 else wav
    n_f0_frames = max(1, 1 + (len(wav_pad_f0) - fl_f0) // hop)
    f_frames = np.lib.stride_tricks.sliding_window_view(wav_pad_f0, fl_f0)[::hop][:n_f0_frames] * win
    f_dc = f_frames - f_frames.mean(axis=1, keepdims=True)
    f_rms = np.sqrt(np.mean(f_frames * f_frames, axis=1) + 1e-12)
    f_rms_db = 20.0 * np.log10(f_rms + 1e-6)
    nfft = 1024
    spec = np.fft.rfft(f_dc, n=nfft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=1)
    ac0 = np.maximum(ac[:, 0], 1e-9)
    ac_norm = ac / ac0[:, None]
    lag_min = max(1, int(sr / 400.0))
    lag_max = min(nfft // 2, int(sr / 50.0))
    seg = ac_norm[:, lag_min : lag_max + 1]
    best_idx = np.argmax(seg, axis=1)
    best_corr = seg[np.arange(len(seg)), best_idx]
    best_lag = best_idx + lag_min
    voiced_mask = (f_rms_db > -50.0) & (best_corr >= 0.35) & (f_rms > 1e-4)
    voiced_fraction = float(np.mean(voiced_mask))
    if bool(voiced_mask.any()):
        f0s = sr / best_lag[voiced_mask].astype(np.float64)
        f0_med = float(np.median(f0s))
    else:
        f0_med = float("nan")

    # --- Speaking-rate proxy: energy-envelope peak rate (syllable-like) ---
    amp = 10.0 ** (rms_db / 20.0)
    if len(amp) >= 5:
        k = np.ones(5, dtype=np.float32) / 5.0
        amp_s = np.convolve(amp, k, mode="same")
    else:
        amp_s = amp
    prom = max(1e-6, 0.05 * float(amp_s.max() - amp_s.min()))
    min_dist_frames = max(1, int(round(0.08 * sr / hop)))
    peaks, _ = find_peaks(amp_s, distance=min_dist_frames, prominence=prom)
    speaking_rate = float(len(peaks) / dur)

    return {
        "rms_mean_db": rms_mean_db,
        "rms_std_db": rms_std_db,
        "f0_median_hz": f0_med,
        "voiced_fraction": voiced_fraction,
        "speaking_rate_syl_per_s": speaking_rate,
    }


@torch.inference_mode()
def encode_batch(
    model: MimirV12Live,
    wavs: List[np.ndarray],
    device: torch.device,
    layers: List[int],
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Encode equal-tick-length audio clips in one batched forward."""
    B = len(wavs)
    T = audio_ticks_ceil(len(wavs[0]))
    for w in wavs[1:]:
        assert audio_ticks_ceil(len(w)) == T, "batch must be bucketed by identical tick count"
    n_samp = T * 8000
    wav_np = np.zeros((B, n_samp), dtype=np.float32)
    valid_lens = []
    for i, w in enumerate(wavs):
        clip = w[: min(len(w), n_samp)]
        valid_lens.append(len(clip))
        wav_np[i, : len(clip)] = clip
    wav_t = torch.from_numpy(wav_np).to(device)

    # Raw frozen WavLM L12 mean pool over valid frames.
    if device.type == "cuda":
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    else:
        ctx = torch.amp.autocast("cpu", enabled=False)
    a_skip = None
    with ctx:
        if int(getattr(model, "audio_num_layers", 1)) > 1:
            wout = model.wavlm(wav_t, output_hidden_states=True)
            h50 = wout.hidden_states[-1].float()
            a_ml = model.audio_ml13_from_hidden_states(wout.hidden_states, T)
            a_in, a_skip = model.audio_tokens_from_ml13(a_ml, T)
        else:
            h50 = model.wavlm(wav_t).last_hidden_state.float()
    raw_list = []
    T50 = h50.shape[1]
    for i in range(B):
        n_valid = max(1, min(T50, int(math.ceil(max(1, valid_lens[i]) / 320.0))))
        raw_list.append(h50[i, :n_valid].mean(dim=0).cpu().numpy())
    raw_wavlm = np.stack(raw_list, axis=0)

    # Mimir v12/v14 live audio front-end.
    if a_skip is None:
        h48 = F.interpolate(
            h50.transpose(1, 2), size=T * 24, mode="linear", align_corners=False
        ).transpose(1, 2)
        a_in = model.audio_tokens_from_h48(h48, T)

    D = model.d_model
    out_dtype = model.llm.get_input_embeddings().weight.dtype
    a_in = a_in.to(out_dtype)
    m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
    bot_e = model.bot_token[0].to(out_dtype)

    S = T * (model.N_SENSORY + 1)
    x = torch.zeros(B, S, D, device=device, dtype=out_dtype)
    skip_seq = torch.zeros(B, S, D, device=device, dtype=out_dtype) if a_skip is not None else None
    mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
    slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
    valid_tok = torch.ones(B, S, device=device, dtype=torch.bool)
    pos = 0
    bot_idxs: List[int] = []
    aud_idxs: List[int] = []
    for t in range(T):
        x[:, pos : pos + model.N_V] = m_vis
        mod_type[:, pos : pos + model.N_V] = CH_VISION
        slot_ids[:, pos : pos + model.N_V] = torch.arange(0, model.N_V, device=device)
        tick_ids[:, pos : pos + model.N_V] = t
        pos += model.N_V

        x[:, pos : pos + model.N_A] = a_in[:, t]
        if skip_seq is not None:
            skip_seq[:, pos : pos + model.N_A] = a_skip[:, t].to(out_dtype)
        mod_type[:, pos : pos + model.N_A] = CH_AUDIO
        slot_ids[:, pos : pos + model.N_A] = torch.arange(model.N_V, model.N_SENSORY, device=device)
        tick_ids[:, pos : pos + model.N_A] = t
        aud_idxs.extend(range(pos, pos + model.N_A))
        pos += model.N_A

        x[:, pos] = bot_e
        mod_type[:, pos] = CH_TEXT
        slot_ids[:, pos] = 0
        tick_ids[:, pos] = t
        bot_idxs.append(pos)
        pos += 1

    is_w = mod_type == CH_TEXT
    sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, model.N_SENSORY - 1)].to(out_dtype)
    w_emb = model.w_subpos_emb[slot_ids.clamp(0, model.max_w_per_tick + 1)].to(out_dtype)
    x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
    x = model.apply_input_adapters(x, mod_type)
    allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
    neg_inf = torch.finfo(out_dtype).min
    attn_mask_4d = torch.where(
        allowed,
        torch.zeros(1, device=device, dtype=out_dtype),
        torch.tensor(neg_inf, device=device, dtype=out_dtype),
    )
    pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)

    out = model.llm.model(
        inputs_embeds=x,
        attention_mask=attn_mask_4d,
        position_ids=pos_ids,
        use_cache=False,
        return_dict=True,
        output_hidden_states=True,
    )
    hidden_states = out.hidden_states
    if hidden_states is None or len(hidden_states) < (max(layers) + 2):
        raise RuntimeError(f"Unexpected hidden_states len={None if hidden_states is None else len(hidden_states)}")

    aud_layers: Dict[int, np.ndarray] = {}
    bot_layers: Dict[int, np.ndarray] = {}
    last_h = hidden_states[-1]
    if skip_seq is not None:
        last_h = last_h + skip_seq
    for layer in layers:
        hs = hidden_states[layer + 1]
        aud_layers[layer] = hs[:, aud_idxs].float().mean(dim=1).cpu().numpy()
        bot_layers[layer] = hs[:, bot_idxs].float().mean(dim=1).cpu().numpy()

    aud_last = last_h[:, aud_idxs].float().mean(dim=1).cpu().numpy()
    bot_meanlast = torch.cat(
        [last_h[:, bot_idxs].float().mean(dim=1), last_h[:, -1].float()], dim=-1
    ).cpu().numpy()
    return raw_wavlm, aud_layers, bot_layers, aud_last, bot_meanlast


def compute_killtest(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> dict:
    gkf = GroupKFold(n_splits=min(n_splits, len(set(groups.tolist()))))
    accs, f1s = [], []
    oof = np.full(len(y), -1, dtype=np.int64)
    for tr, va in gkf.split(X, y, groups):
        assert len(set(groups[tr].tolist()) & set(groups[va].tolist())) == 0
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=2000, C=0.1)
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        pr = clf.predict(sc.transform(X[va]))
        oof[va] = pr
        accs.append(accuracy_score(y[va], pr))
        f1s.append(f1_score(y[va], pr, average="macro"))
    return {
        "n": int(len(y)),
        "n_speakers": int(len(set(groups.tolist()))),
        "folds": int(gkf.get_n_splits()),
        "acc": round(100.0 * float(np.mean(accs)), 2),
        "acc_std": round(100.0 * float(np.std(accs)), 2),
        "macro_f1": round(100.0 * float(np.mean(f1s)), 2),
        "macro_f1_std": round(100.0 * float(np.std(f1s)), 2),
        "oof_acc": round(100.0 * float(accuracy_score(y, oof)), 2),
        "oof_macro_f1": round(100.0 * float(f1_score(y, oof, average="macro")), 2),
        "per_fold_acc": [round(100.0 * float(a), 2) for a in accs],
        "per_fold_macro_f1": [round(100.0 * float(f), 2) for f in f1s],
    }


def compute_ridge_r2(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alpha: float = 100.0,
    n_splits: int = 5,
) -> dict:
    gkf = GroupKFold(n_splits=min(n_splits, len(set(groups.tolist()))))
    oof = np.zeros_like(y, dtype=np.float64)
    per_fold = []
    for tr, va in gkf.split(X, y, groups):
        assert len(set(groups[tr].tolist()) & set(groups[va].tolist())) == 0
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xva = sc.transform(X[va])
        reg = Ridge(alpha=alpha)
        reg.fit(Xtr, y[tr])
        pr = reg.predict(Xva)
        oof[va] = pr
        per_fold.append(float(r2_score(y[va], pr)))
    return {
        "oof_r2": round(float(r2_score(y, oof)), 4),
        "per_fold_r2": [round(v, 4) for v in per_fold],
        "fold_r2_mean": round(float(np.mean(per_fold)), 4),
        "fold_r2_std": round(float(np.std(per_fold)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v12_smollm2_360m_wave2_real_cache/step_06500_best.pt")
    ap.add_argument("--out-json", default="docs/results/v12_wave2_step6500_audio_prosody_probe.json")
    ap.add_argument("--n-transcripts", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--layers", default="0,8,16,24,31")
    ap.add_argument("--ridge-alpha", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = [int(x) for x in args.layers.split(",")]
    if 31 not in layers:
        layers = sorted(set(layers + [31]))

    print(f"[probe] device={device} ckpt={args.ckpt}", flush=True)

    ds = load_dataset("jspaulsen/esd", split="train")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    row_info, speakers, n_valid_transcripts = select_same_transcript_rows(
        ds, n_transcripts=args.n_transcripts, seed=args.seed
    )
    if not row_info:
        raise RuntimeError("Empty same-transcript selection")
    print(
        f"[probe] ESD chosen rows={len(row_info)} transcripts={len(set(r[1] for r in row_info))} "
        f"speakers={len(speakers)} valid_parallel_transcripts={n_valid_transcripts}",
        flush=True,
    )

    wavs: List[np.ndarray] = []
    ys: List[int] = []
    gs: List[str] = []
    transcripts: List[str] = []
    prosody_rows: List[Dict[str, float]] = []
    for (idx, tr, spk, emo, emo_id) in row_info:
        r = ds[idx]
        wav = decode_wav_16k(r["audio"])
        if len(wav) < 3200:
            continue
        wavs.append(wav)
        ys.append(emo_id)
        gs.append(spk)
        transcripts.append(tr)
        prosody_rows.append(extract_prosody_targets(wav, 16000))
    n = len(wavs)
    y = np.array(ys, dtype=np.int64)
    groups = np.array(gs)
    print(f"[probe] decoded usable clips={n} | unique transcripts={len(set(transcripts))}", flush=True)

    target_names = ["rms_mean_db", "rms_std_db", "f0_median_hz", "voiced_fraction", "speaking_rate_syl_per_s"]
    y_targets: Dict[str, np.ndarray] = {}
    missing_f0 = 0
    for tn in target_names:
        vals = np.array([row[tn] for row in prosody_rows], dtype=np.float64)
        if np.isnan(vals).any():
            if tn == "f0_median_hz":
                missing_f0 = int(np.isnan(vals).sum())
            med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            vals = np.where(np.isfinite(vals), vals, med)
        y_targets[tn] = vals
    print(f"[probe] missing_f0={missing_f0} | target means={ {k: round(float(v.mean()), 3) for k, v in y_targets.items()} }", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = resolve_model_config(ck)
    llm_name = mcfg["llm"]
    resampler_version = resolve_resampler_version(ck)
    model = MimirV12Live(
        hf_model_name=llm_name,
        grad_checkpoint=False,
        vision_resampler=resampler_version,
        audio_target_hz=mcfg["audio_target_hz"],
        vision_num_queries=mcfg["vision_num_queries"],
        vision_pool_mode=mcfg["vision_pool_mode"],
        modality_decoupled_norm=mcfg["modality_decoupled_norm"],
        modality_lora_rank=mcfg["modality_lora_rank"],
        modality_kv_lora_rank=mcfg.get("modality_kv_lora_rank", 0),
        audio_num_layers=mcfg.get("audio_num_layers", 1),
        audio_ml_target_mode=mcfg.get("audio_ml_target_mode", "l12"),
        audio_ml_sample_layers=mcfg.get("audio_ml_sample_layers", 3),
        audio_ml_recon_weight=mcfg.get("audio_ml_recon_weight", 0.0),
        audio_ml_residual_skip=mcfg.get("audio_ml_residual_skip", False),
        audio_skip_inject_layer=mcfg.get("audio_skip_inject_layer", -1),
    ).to(device)
    load_info = load_checkpoint_state_safe(model, ck.get("state", ck), ckpt_resampler_version=resampler_version)
    missing = list(load_info.get("missing_required_keys", []))
    unexpected = list(load_info.get("skipped_shape_keys", [])) + list(load_info.get("skipped_unexpected_keys", []))
    model.float()
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model.eval()
    print(
        f"[probe] ckpt step={ck.get('step')} llm={llm_name} missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )

    Bsz = max(1, int(args.batch_size))
    buckets: Dict[int, List[int]] = {}
    for i, w in enumerate(wavs):
        buckets.setdefault(audio_ticks_ceil(len(w)), []).append(i)

    raw_wavlm = np.zeros((n, 768), dtype=np.float32)
    aud_layers = {L: np.zeros((n, model.d_model), dtype=np.float32) for L in layers}
    bot_layers = {L: np.zeros((n, model.d_model), dtype=np.float32) for L in layers}
    aud_last = np.zeros((n, model.d_model), dtype=np.float32)
    bot_meanlast = np.zeros((n, 2 * model.d_model), dtype=np.float32)

    t_enc = time.time()
    done = 0
    for T in sorted(buckets):
        idxs = buckets[T]
        for j in range(0, len(idxs), Bsz):
            sub = idxs[j : j + Bsz]
            raw_b, aud_b, bot_b, audl_b, botml_b = encode_batch(
                model, [wavs[i] for i in sub], device, layers
            )
            for k, i in enumerate(sub):
                raw_wavlm[i] = raw_b[k]
                for L in layers:
                    aud_layers[L][i] = aud_b[L][k]
                    bot_layers[L][i] = bot_b[L][k]
                aud_last[i] = audl_b[k]
                bot_meanlast[i] = botml_b[k]
            done += len(sub)
        print(f"[probe] T={T} done={done}/{n} elapsed={time.time()-t_enc:.1f}s", flush=True)

    killtest = {
        "protocol": "ESD English unseen speakers 0011..0020; exact same transcript across all 5 emotions per speaker; speaker-grouped 5-fold GroupKFold; StandardScaler + LogisticRegression(C=0.1); text prior is exactly chance (20%).",
        "n": int(n),
        "n_transcript_groups": int(len(set(transcripts))),
        "n_speakers": int(len(set(gs))),
        "classes": EMOTIONS,
        "chance_acc": 20.0,
        "text_prior_redundant": True,
        "WavLM_L12_meanpool": compute_killtest(raw_wavlm, y, groups),
        "Mimir_v12_AUD_hidden_last": compute_killtest(aud_last, y, groups),
        "Mimir_v12_BOT_hidden_last": compute_killtest(bot_meanlast, y, groups),
    }
    print(f"[probe] KILLTEST {json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('acc','macro_f1')} for k, v in killtest.items() if isinstance(v, dict)})}", flush=True)

    def ridge_block(X: np.ndarray) -> Dict[str, dict]:
        return {
            tn: compute_ridge_r2(X, y_targets[tn], groups, alpha=args.ridge_alpha)
            for tn in target_names
        }

    layer_retention = {
        "protocol": "GroupKFold by speaker (5 folds); StandardScaler + Ridge(alpha=%.1f); R^2 computed on pooled OOF predictions. LLM layer L = output of transformer layer L (hidden_states[L+1])." % args.ridge_alpha,
        "targets": target_names,
        "sources": {
            "raw_wavlm_L12": ridge_block(raw_wavlm),
            **{f"llm_layer_{L:02d}_AUD": ridge_block(aud_layers[L]) for L in layers},
            **{f"llm_layer_{L:02d}_BOT": ridge_block(bot_layers[L]) for L in layers},
        },
    }

    summary_table = {}
    for src, res in layer_retention["sources"].items():
        summary_table[src] = {tn: res[tn]["oof_r2"] for tn in target_names}

    out = {
        "probe": "v12_audio_prosody_emergent_probe",
        "ckpt": args.ckpt,
        "step": ck.get("step"),
        "device": str(device),
        "seed": args.seed,
        "batch_size": Bsz,
        "elapsed_s": round(time.time() - t0, 1),
        "same_transcript_esd": {
            "n_utterances": int(n),
            "n_transcript_groups": int(len(set(transcripts))),
            "n_speakers": int(len(set(gs))),
            "speakers": sorted(set(gs)),
            "emotions": EMOTIONS,
            "per_class_counts": {EMOTIONS[i]: int((y == i).sum()) for i in range(len(EMOTIONS))},
            "all_groups_span_all_5_emotions": True,
            "text_prior_chance_acc": 20.0,
            "missing_f0_filled": int(missing_f0),
        },
        "killtest_same_words": killtest,
        "layer_prosody_retention_r2": layer_retention,
        "layer_prosody_retention_summary_oof_r2": summary_table,
        "prosody_target_stats": {
            tn: {
                "mean": round(float(v.mean()), 4),
                "std": round(float(v.std()), 4),
                "min": round(float(v.min()), 4),
                "max": round(float(v.max()), 4),
            } for tn, v in y_targets.items()
        },
        "timings_s": {"encode": round(time.time() - t_enc, 1), "total": round(time.time() - t0, 1)},
    }
    if device.type == "cuda":
        out["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    print("\n=== LAYER PROSODY RETENTION (OOF R^2) ===", flush=True)
    header = "source".ljust(24) + "".join(t[:12].rjust(14) for t in target_names)
    print(header, flush=True)
    for src, row in summary_table.items():
        print(src.ljust(24) + "".join(f"{row[t]:14.4f}" for t in target_names), flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\n[SAVED] {args.out_json} in {out['elapsed_s']}s | peak_vram={out.get('peak_vram_gib')} GiB", flush=True)


if __name__ == "__main__":
    main()
