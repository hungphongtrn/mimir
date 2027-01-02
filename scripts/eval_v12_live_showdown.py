#!/usr/bin/env python3
"""Mimir v12 Live-Encoder Zero-Leakage Showdown Evaluator.

Evaluates a MimirV12Live checkpoint on:
  1. Strict LOSO IEMOCAP (5 sessions, zero speaker overlap) — live 24 Hz WavLM Conv1D inside SmolLM2!
  2. Strict Unseen-Speaker ESD (10 speakers, zero speaker overlap) — live 24 Hz WavLM Conv1D!
  3. Zero-Shot Official StressTest (218) & StressPresso (202) SSD (Full Audio vs Deaf No-Audio,
     candidate-word **bold** log-likelihood scoring over all words in exact transcript).

All sections support length-bucketed batched forward passes via --batch-size
(default 16) with exact numerical parity vs --batch-size 1 (max abs diff < 1e-3 in
the default deterministic fp32 mode; optional --precision bf16 is faster but approximate).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import build_overclock_attn_mask
from mimir.model_v12_live import (
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
    resolve_resampler_version,
)
from eval_v10_ssd_benchmark import build_candidate_sentence, parse_intonation

# Numerical precision mode. fp32 (default) + cuDNN disabled + TF32 disabled gives
# batch-shape-independent GEMM/conv math so --batch-size 16 matches --batch-size 1
# to well under 1e-3. bf16 is faster (~2-3x) but cuBLAS/cuDNN batch rounding shifts
# features/scores by O(0.1-1), so it is opt-in approximate mode only.
_PRECISION = "fp32"


def _amp_ctx(device: torch.device):
    if _PRECISION == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _live_wavlm_h48(model: MimirV12Live, wav_t: torch.Tensor, T: int) -> torch.Tensor:
    """WavLM hidden states at 48 Hz; fp32 path bypasses model.extract_live_audio's bf16 autocast."""
    if _PRECISION == "bf16":
        h48, _ = model.extract_live_audio(wav_t, T)
        return h48
    h50 = model.wavlm(wav_t).last_hidden_state
    return F.interpolate(h50.float().transpose(1, 2), size=T * 24, mode="linear", align_corners=False).transpose(1, 2)


def _live_audio_frontend(model: MimirV12Live, wav_t: torch.Tensor, T: int):
    """Return (a_in [B,T,N_A,D], skip [B,T,N_A,D] or None) for v12 L12 or v14 all-13-layer."""
    if int(getattr(model, "audio_num_layers", 1)) > 1:
        out = model.wavlm(wav_t, output_hidden_states=True)
        a_ml = model.audio_ml13_from_hidden_states(out.hidden_states, T)
        a_in, skip = model.audio_tokens_from_ml13(a_ml, T)
        return a_in, skip
    h48 = _live_wavlm_h48(model, wav_t, T)
    return model.audio_tokens_from_h48(h48, T), None


def decode_wav_16k(aud) -> np.ndarray:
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
        arr = F.interpolate(t, size=max(1, int(round(len(arr) * 16000.0 / sr))), mode="linear", align_corners=False).squeeze().numpy()
    return arr[: 16000 * 10]


def _audio_ticks(wav_len: int) -> int:
    dur_s = max(1.0, min(10.0, wav_len / 16000.0))
    return max(2, int(round(dur_s * 2.0)))


@torch.inference_mode()
def encode_audio_only_hidden(model: MimirV12Live, wav: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run live 24 Hz WavLM -> Conv1D -> SmolLM2 (vision masked) and return (BOT_feat, AUD_feat)."""
    T = _audio_ticks(len(wav))
    n_samp = T * 8000
    w = np.pad(wav, (0, max(0, n_samp - len(wav))))[:n_samp]
    wav_t = torch.from_numpy(w).unsqueeze(0).to(device)

    with _amp_ctx(device):
        a_in, a_skip = _live_audio_frontend(model, wav_t, T)
        D = model.d_model
        out_dtype = model.llm.get_input_embeddings().weight.dtype
        a_in = a_in.to(out_dtype)
        m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
        bot_e = model.bot_token[0].to(out_dtype)

        S = T * (model.N_SENSORY + 1)
        x = torch.zeros(1, S, D, device=device, dtype=out_dtype)
        skip_seq = torch.zeros(1, S, D, device=device, dtype=out_dtype) if a_skip is not None else None
        mod_type = torch.zeros(1, S, device=device, dtype=torch.long)
        slot_ids = torch.zeros(1, S, device=device, dtype=torch.long)
        tick_ids = torch.zeros(1, S, device=device, dtype=torch.long)
        valid_tok = torch.ones(1, S, device=device, dtype=torch.bool)
        pos = 0
        bot_idxs, aud_idxs = [], []
        for t in range(T):
            x[0, pos : pos + model.N_V] = m_vis
            mod_type[0, pos : pos + model.N_V] = CH_VISION
            slot_ids[0, pos : pos + model.N_V] = torch.arange(0, model.N_V, device=device)
            tick_ids[0, pos : pos + model.N_V] = t
            pos += model.N_V

            x[0, pos : pos + model.N_A] = a_in[0, t]
            if skip_seq is not None:
                skip_seq[0, pos : pos + model.N_A] = a_skip[0, t].to(out_dtype)
            mod_type[0, pos : pos + model.N_A] = CH_AUDIO
            slot_ids[0, pos : pos + model.N_A] = torch.arange(model.N_V, model.N_SENSORY, device=device)
            tick_ids[0, pos : pos + model.N_A] = t
            aud_idxs.extend(range(pos, pos + model.N_A))
            pos += model.N_A

            x[0, pos] = bot_e
            mod_type[0, pos] = CH_TEXT
            slot_ids[0, pos] = 0
            tick_ids[0, pos] = t
            bot_idxs.append(pos)
            pos += 1

        is_w = mod_type == CH_TEXT
        sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, model.N_SENSORY - 1)].to(out_dtype)
        w_emb = model.w_subpos_emb[slot_ids.clamp(0, model.max_w_per_tick + 1)].to(out_dtype)
        x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
        x = model.apply_input_adapters(x, mod_type)
        allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        neg_inf = torch.finfo(out_dtype).min
        attn_mask_4d = torch.where(allowed, torch.zeros(1, device=device, dtype=out_dtype), torch.tensor(neg_inf, device=device, dtype=out_dtype))
        pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0)
        h = model.llm.model(inputs_embeds=x, attention_mask=attn_mask_4d, position_ids=pos_ids, use_cache=False, return_dict=True).last_hidden_state
        if skip_seq is not None:
            h = h + skip_seq

    bot_f = torch.cat([h[0, bot_idxs].float().mean(0), h[0, -1].float()], dim=-1).cpu().numpy()
    aud_f = h[0, aud_idxs].float().mean(0).cpu().numpy()
    return bot_f, aud_f


@torch.inference_mode()
def encode_audio_only_hidden_batch(
    model: MimirV12Live, wavs: List[np.ndarray], device: torch.device
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Batched live 24 Hz WavLM -> Conv1D -> SmolLM2 for equal-tick-length audio clips.

    Caller buckets all clips by _audio_ticks so every sequence in the batch has the
    identical tick count T and packed length S = T * (N_SENSORY + 1) (no padding).
    """
    B = len(wavs)
    if B == 0:
        return []
    if B == 1:
        return [encode_audio_only_hidden(model, wavs[0], device)]
    T = _audio_ticks(len(wavs[0]))
    for w in wavs[1:]:
        assert _audio_ticks(len(w)) == T, "batch must be length-bucketed to identical tick counts"
    n_samp = T * 8000
    wav_np = np.zeros((B, n_samp), dtype=np.float32)
    for i, w in enumerate(wavs):
        w2 = np.pad(w, (0, max(0, n_samp - len(w))))[:n_samp]
        wav_np[i] = w2
    wav_t = torch.from_numpy(wav_np).to(device)

    with _amp_ctx(device):
        a_in, a_skip = _live_audio_frontend(model, wav_t, T)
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
        bot_idxs, aud_idxs = [], []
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
        h = model.llm.model(
            inputs_embeds=x,
            attention_mask=attn_mask_4d,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        if skip_seq is not None:
            h = h + skip_seq

    bot_all = torch.cat([h[:, bot_idxs].float().mean(1), h[:, -1].float()], dim=-1).cpu().numpy()
    aud_all = h[:, aud_idxs].float().mean(1).cpu().numpy()
    return [(bot_all[i], aud_all[i]) for i in range(B)]


def _encode_bucketed(
    model: MimirV12Live, wavs: List[np.ndarray], device: torch.device, batch_size: int
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Length-bucket clips by tick count T and run batched live audio-only encoding."""
    Bsz = max(1, int(batch_size))
    buckets: Dict[int, List[int]] = {}
    for i, w in enumerate(wavs):
        buckets.setdefault(_audio_ticks(len(w)), []).append(i)
    bots: List[Optional[np.ndarray]] = [None] * len(wavs)
    auds: List[Optional[np.ndarray]] = [None] * len(wavs)
    for T in sorted(buckets):
        idxs = buckets[T]
        for j in range(0, len(idxs), Bsz):
            sub = idxs[j : j + Bsz]
            res = encode_audio_only_hidden_batch(model, [wavs[i] for i in sub], device)
            for i, (bf, af) in zip(sub, res):
                bots[i] = bf
                auds[i] = af
    return bots, auds  # type: ignore[return-value]


def _run_grouped_probe(bots: List[np.ndarray], auds: List[np.ndarray], ys: List[int], gs: List[str]) -> dict:
    y, g = np.array(ys), np.array(gs)
    gkf = GroupKFold(n_splits=min(5, len(set(g.tolist()))))
    out = {"n": len(ys)}
    for k, X in [("BOT", np.stack(bots)), ("AUD", np.stack(auds))]:
        accs, f1s = [], []
        for tr, va in gkf.split(X, y, g):
            assert len(set(g[tr]) & set(g[va])) == 0
            sc = StandardScaler()
            pr = LogisticRegression(max_iter=500, C=0.1).fit(sc.fit_transform(X[tr]), y[tr]).predict(sc.transform(X[va]))
            accs.append(accuracy_score(y[va], pr)); f1s.append(f1_score(y[va], pr, average="macro"))
        out[k] = {"acc": round(100.0 * float(np.mean(accs)), 2), "macro_f1": round(100.0 * float(np.mean(f1s)), 2)}
    return out


@torch.inference_mode()
def eval_iemocap_loso(model: MimirV12Live, device: torch.device, max_n: int = 700, batch_size: int = 16) -> dict:
    ds = load_dataset("AbstractTTS/IEMOCAP", split="train")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    keep_emo = {"ang": 0, "hap": 1, "exc": 1, "sad": 2, "neu": 3}
    wavs, ys, gs = [], [], []
    # Match exact 4-class balanced LOSO sampling
    per_sess = {}
    for i in range(len(ds)):
        r = ds[i]
        emo = str(r.get("major_emotion", r.get("emotion", ""))).lower()[:3]
        if emo not in keep_emo:
            continue
        fname = str(r.get("file", r.get("id", f"Ses0{(i%5)+1}")))
        m = re.search(r"(Ses0[1-5])", fname)
        sess = m.group(1) if m else f"Ses0{(i%5)+1}"
        if per_sess.get(sess, 0) >= max_n // 5:
            continue
        per_sess[sess] = per_sess.get(sess, 0) + 1
        wav = decode_wav_16k(r["audio"])
        wavs.append(wav); ys.append(keep_emo[emo]); gs.append(sess)
        if len(ys) >= max_n:
            break
    bots, auds = _encode_bucketed(model, wavs, device, batch_size)
    return _run_grouped_probe(bots, auds, ys, gs)


@torch.inference_mode()
def eval_esd_unseen_speaker(model: MimirV12Live, device: torch.device, max_n: int = 800, batch_size: int = 16) -> dict:
    """Strict unseen-speaker ESD (10 English speakers 0011..0020, 5 classes, GroupKFold)."""
    ds = load_dataset("jspaulsen/esd", split="train")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    lmap: Dict[str, int] = {}
    counts: Dict[str, int] = {}
    wavs, ys, gs = [], [], []
    for row in ds:
        if "zh" in str(row.get("language", "")).lower():
            continue
        spk = str(row.get("speaker_id", ""))
        if spk.isdigit() and int(spk) <= 10:
            continue
        raw_e = str(row.get("emotion", "")).strip().lower()
        if not raw_e:
            continue
        if raw_e not in lmap:
            if len(lmap) >= 5:
                continue
            lmap[raw_e] = len(lmap)
        lbl = lmap[raw_e]
        key = f"{spk}_{lbl}"
        if counts.get(key, 0) >= 16:  # 10 speakers * 5 classes * 16 = 800 items
            continue
        wav = decode_wav_16k(row["audio"])
        if len(wav) < 3200:
            continue
        wavs.append(wav); ys.append(lbl); gs.append(spk)
        counts[key] = counts.get(key, 0) + 1
        if len(wavs) >= max_n:
            break
    if not wavs:
        return {"n": 0}
    bots, auds = _encode_bucketed(model, wavs, device, batch_size)
    return _run_grouped_probe(bots, auds, ys, gs)


def _prepare_ssd_rows(ds, tok, max_n: int = 0, n_tick_base: int = 29) -> List[dict]:
    rows: List[dict] = []
    for row in ds:
        words, gt = parse_intonation(row["intonation"])
        if not words or sum(gt) == 0:
            continue
        wav = decode_wav_16k(row["audio"])
        dur_s = max(1.0, min(8.0, len(wav) / 16000.0))
        T_aud = max(2, int(round(dur_s * 2.0)))
        plain = " ".join(w.lower() for w in words)
        p_ids = tok.encode(f"Highlight stressed word: {plain} ->", add_special_tokens=False)
        p_chunks = [p_ids[i : i + 12] for i in range(0, len(p_ids), 12)]

        # Score every candidate word position in candidate-sentence form.
        cands = [tok.encode(" " + build_candidate_sentence(words, i), add_special_tokens=False) for i in range(len(words))]
        t_chunks_list = [[c[i : i + 12] for i in range(0, len(c), 12)] for c in cands]
        max_tc = max(len(tc) for tc in t_chunks_list)
        T_tot = min(20, max(T_aud, len(p_chunks)) + max_tc)
        p_start = max(0, T_aud - len(p_chunks))
        t_start = max(T_aud, len(p_chunks))

        cand_tick_texts: List[List[List[int]]] = []
        seq_lens: List[int] = []
        for tc in t_chunks_list:
            tt: List[List[int]] = [[] for _ in range(T_tot)]
            for k, pc in enumerate(p_chunks):
                if p_start + k < T_tot:
                    tt[p_start + k] = pc
            for k, tck in enumerate(tc):
                if t_start + k < T_tot:
                    tt[t_start + k] = tck
            cand_tick_texts.append(tt)
            seq_lens.append(sum(n_tick_base + len(tt[t]) for t in range(T_tot)))

        rows.append({
            "wav": wav, "words": words, "gt": gt, "plain": plain,
            "T_aud": T_aud, "T_tot": T_tot, "t_start": t_start,
            "cand_tick_texts": cand_tick_texts, "seq_lens": seq_lens,
        })
        if max_n and len(rows) >= max_n:
            break
    return rows


@torch.inference_mode()
def _extract_ssd_audio(model: MimirV12Live, rows: List[dict], device: torch.device, batch_size: int, deaf: bool):
    """Length-bucketed batched WavLM audio extraction per T_tot (None when deaf)."""
    if deaf:
        return [None] * len(rows), [None] * len(rows)
    Bsz = max(1, int(batch_size))
    out_dtype = model.llm.get_input_embeddings().weight.dtype
    out: List[Optional[torch.Tensor]] = [None] * len(rows)
    out_skip: List[Optional[torch.Tensor]] = [None] * len(rows)
    groups: Dict[int, List[int]] = {}
    for ri, r in enumerate(rows):
        groups.setdefault(int(r["T_tot"]), []).append(ri)
    for T_tot in sorted(groups):
        idxs = groups[T_tot]
        n_samp = T_tot * 8000
        for j in range(0, len(idxs), Bsz):
            sub = idxs[j : j + Bsz]
            wav_np = np.zeros((len(sub), n_samp), dtype=np.float32)
            for k, ri in enumerate(sub):
                w = rows[ri]["wav"]
                m = min(len(w), n_samp)
                wav_np[k, :m] = w[:m]
            wav_t = torch.from_numpy(wav_np).to(device)
            with _amp_ctx(device):
                a_in, a_skip = _live_audio_frontend(model, wav_t, T_tot)
            a_in = a_in.to(out_dtype)
            if a_skip is not None:
                a_skip = a_skip.to(out_dtype)
            for k, ri in enumerate(sub):
                out[ri] = a_in[k]
                out_skip[ri] = a_skip[k] if a_skip is not None else None
    return out, out_skip


@torch.inference_mode()
def _score_ssd_candidates(
    model: MimirV12Live,
    rows: List[dict],
    a_feats: List[Optional[torch.Tensor]],
    eot_id: int,
    device: torch.device,
    batch_size: int,
    deaf: bool,
    a_skip_feats: Optional[List[Optional[torch.Tensor]]] = None,
) -> List[List[float]]:
    emb_layer = model.llm.get_input_embeddings()
    out_dtype = emb_layer.weight.dtype
    m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
    m_aud = model.mask_tokens[CH_AUDIO].to(out_dtype)
    bot_e = model.bot_token[0].to(out_dtype)
    N_V, N_A, N_SENSORY = model.N_V, model.N_A, model.N_SENSORY

    items: List[Tuple[int, int, int]] = []  # (seq_len, row_idx, cand_idx)
    for ri, r in enumerate(rows):
        for ci, sl in enumerate(r["seq_lens"]):
            items.append((int(sl), ri, ci))
    items.sort(key=lambda x: x[0])

    Bsz = max(1, int(batch_size))
    scores: List[List[float]] = [[0.0] * len(r["seq_lens"]) for r in rows]
    for start in range(0, len(items), Bsz):
        group = items[start : start + Bsz]
        B = len(group)
        S = max(g[0] for g in group)
        x = torch.zeros(B, S, model.d_model, device=device, dtype=out_dtype)
        has_skip = (not deaf) and a_skip_feats is not None and any(
            a_skip_feats[ri] is not None for _sl, ri, _ci in group
        )
        skip_seq = torch.zeros(B, S, model.d_model, device=device, dtype=out_dtype) if has_skip else None
        mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
        slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
        tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
        valid_tok = torch.zeros(B, S, device=device, dtype=torch.bool)
        tgt_w_ids = torch.full((B, S), -100, device=device, dtype=torch.long)
        score_mask = torch.zeros(B, S, device=device, dtype=torch.bool)

        for bi, (_sl, ri, ci) in enumerate(group):
            r = rows[ri]
            tt_all = r["cand_tick_texts"][ci]
            T_tot = int(r["T_tot"])
            t_start = int(r["t_start"])
            a_in = None if deaf else a_feats[ri]
            a_sk = None if deaf or a_skip_feats is None else a_skip_feats[ri]
            pos = 0
            for t in range(T_tot):
                x[bi, pos : pos + N_V] = m_vis
                mod_type[bi, pos : pos + N_V] = CH_VISION
                slot_ids[bi, pos : pos + N_V] = torch.arange(0, N_V, device=device)
                tick_ids[bi, pos : pos + N_V] = t
                valid_tok[bi, pos : pos + N_V] = True
                pos += N_V

                # Match training (_sample_stress): padded prompt/target ticks carry silence audio
                # embeddings from the zero-padded waveform, not the audio mask token.
                x[bi, pos : pos + N_A] = m_aud if deaf else a_in[t]
                if skip_seq is not None and a_sk is not None:
                    skip_seq[bi, pos : pos + N_A] = a_sk[t].to(out_dtype)
                mod_type[bi, pos : pos + N_A] = CH_AUDIO
                slot_ids[bi, pos : pos + N_A] = torch.arange(N_V, N_SENSORY, device=device)
                tick_ids[bi, pos : pos + N_A] = t
                valid_tok[bi, pos : pos + N_A] = True
                pos += N_A

                w_t = tt_all[t]
                n_w = 1 + len(w_t)
                x[bi, pos] = bot_e
                if w_t:
                    x[bi, pos + 1 : pos + n_w] = emb_layer(torch.tensor(w_t, device=device, dtype=torch.long))
                mod_type[bi, pos : pos + n_w] = CH_TEXT
                slot_ids[bi, pos : pos + n_w] = torch.arange(n_w, device=device)
                tick_ids[bi, pos : pos + n_w] = t
                valid_tok[bi, pos : pos + n_w] = True
                tgt_w_ids[bi, pos : pos + n_w] = torch.tensor(w_t + [eot_id], device=device, dtype=torch.long)
                if t >= t_start and w_t:
                    score_mask[bi, pos : pos + n_w] = True
                pos += n_w

        is_w = mod_type == CH_TEXT
        sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, N_SENSORY - 1)].to(out_dtype)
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

        with _amp_ctx(device):
            h = model.llm.model(
                inputs_embeds=x,
                attention_mask=attn_mask_4d,
                position_ids=pos_ids,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            if skip_seq is not None:
                h = h + skip_seq
            logits = model.decode_lm_logits(h[score_mask]).float()
            tok_nll = F.cross_entropy(logits, tgt_w_ids[score_mask], reduction="none")

        off = 0
        for bi, (_sl, ri, ci) in enumerate(group):
            cnt = int(score_mask[bi].sum().item())
            scores[ri][ci] = -float(tok_nll[off : off + cnt].sum().item())
            off += cnt
    return scores


def _ssd_metrics(rows: List[dict], scores: List[List[float]]) -> dict:
    tp = fp = fn = exact = total = 0
    by_sent: Dict[str, List[bool]] = {}
    for r, sc in zip(rows, scores):
        gt = r["gt"]
        pred_idx = int(max(range(len(sc)), key=lambda i: sc[i]))
        pred = [1 if i == pred_idx else 0 for i in range(len(sc))]
        for p, g in zip(pred, gt):
            if p == 1 and g == 1: tp += 1
            elif p == 1 and g == 0: fp += 1
            elif p == 0 and g == 1: fn += 1
        ok = (gt[pred_idx] == 1)
        exact += int(ok); total += 1
        by_sent.setdefault(r["plain"], []).append(ok)

    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    pairs = [v for v in by_sent.values() if len(v) >= 2]
    pair_acc = sum(1 for v in pairs if all(v)) / max(1, len(pairs))
    return {"n": total, "word_f1": round(100.0 * f1, 2), "top1_acc": round(100.0 * exact / max(1, total), 2), "pair_acc": round(100.0 * pair_acc, 2)}


def _load_ssd_rows(hf_name: str, tok, model: MimirV12Live, max_n: int = 0) -> List[dict]:
    ds = load_dataset(hf_name, split="test")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    return _prepare_ssd_rows(ds, tok, max_n=max_n, n_tick_base=model.N_SENSORY + 1)


@torch.inference_mode()
def _eval_ssd_rows(
    model: MimirV12Live, rows: List[dict], eot_id: int, device: torch.device,
    deaf: bool, batch_size: int,
) -> dict:
    a_feats, a_skips = _extract_ssd_audio(model, rows, device, batch_size, deaf)
    scores = _score_ssd_candidates(model, rows, a_feats, eot_id, device, batch_size, deaf, a_skip_feats=a_skips)
    return _ssd_metrics(rows, scores)


@torch.inference_mode()
def eval_ssd_v12(
    model: MimirV12Live,
    tok,
    hf_name: str,
    device: torch.device,
    deaf: bool = False,
    batch_size: int = 16,
    max_n: int = 0,
) -> dict:
    rows = _load_ssd_rows(hf_name, tok, model, max_n=max_n)
    return _eval_ssd_rows(model, rows, tok.eos_token_id, device, deaf, batch_size)


@torch.inference_mode()
def eval_ssd_v12_pair(
    model: MimirV12Live, tok, hf_name: str, device: torch.device,
    batch_size: int = 16, max_n: int = 0,
) -> Tuple[dict, dict]:
    """Load/decode/tokenize each SSD row once, then score FULL and DEAF counterfactuals."""
    rows = _load_ssd_rows(hf_name, tok, model, max_n=max_n)
    full = _eval_ssd_rows(model, rows, tok.eos_token_id, device, False, batch_size)
    deaf = _eval_ssd_rows(model, rows, tok.eos_token_id, device, True, batch_size)
    return full, deaf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--batch-size", type=int, default=16, help="Batched forward size (default 16; 1 = parity reference)")
    ap.add_argument("--max-n-iemocap", type=int, default=700)
    ap.add_argument("--max-n-esd", type=int, default=800)
    ap.add_argument("--max-n-ssd", type=int, default=0, help="Debug/smoke cap rows per SSD benchmark (0=all)")
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32",
                    help="fp32 = deterministic batch-shape-invariant parity (default); bf16 = faster approximate")
    ap.add_argument("--skip-iemocap", action="store_true")
    ap.add_argument("--skip-esd", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = resolve_model_config(ck)
    llm_name = mcfg["llm"]
    resampler_version = mcfg["vision_resampler"]
    global _PRECISION
    _PRECISION = args.precision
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
    load_info = load_checkpoint_state_safe(model, ck["state"], ckpt_resampler_version=resampler_version)
    print(
        f"[v12 eval] resampler_version={resampler_version} loaded={load_info['loaded']} "
        f"skipped_resampler={load_info['skipped_resampler_count']} "
        f"missing_required={load_info['missing_required_count']}",
        flush=True,
    )
    if args.precision == "fp32":
        model.float()
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    model.eval()
    tok = AutoTokenizer.from_pretrained(llm_name)

    t0 = time.time()
    timings: Dict[str, float] = {}
    res = {"ckpt": args.ckpt, "step": ck.get("step", -1), "resampler_version": resampler_version, "val_realtalk": ck.get("val", {}), "batch_size": args.batch_size, "precision": args.precision}
    if not args.skip_iemocap:
        t = time.time()
        res["iemocap_loso"] = eval_iemocap_loso(model, device, max_n=args.max_n_iemocap, batch_size=args.batch_size)
        timings["iemocap_loso"] = round(time.time() - t, 2)
        print(f"[v12 step={res['step']}] LOSO IEMOCAP: {res['iemocap_loso']} ({timings['iemocap_loso']}s)", flush=True)

    if not args.skip_esd and args.max_n_esd > 0:
        t = time.time()
        res["esd_unseen_speaker"] = eval_esd_unseen_speaker(model, device, max_n=args.max_n_esd, batch_size=args.batch_size)
        timings["esd_unseen_speaker"] = round(time.time() - t, 2)
        print(f"[v12 step={res['step']}] UNSEEN-SPK ESD: {res['esd_unseen_speaker']} ({timings['esd_unseen_speaker']}s)", flush=True)

    for name, hf_ds in [("StressTest", "slprl/StressTest"), ("StressPresso", "slprl/StressPresso")]:
        t = time.time()
        full, deaf = eval_ssd_v12_pair(model, tok, hf_ds, device, batch_size=args.batch_size, max_n=args.max_n_ssd)
        timings[name] = round(time.time() - t, 2)
        res[name] = {"full": full, "deaf": deaf, "gain": round(full["word_f1"] - deaf["word_f1"], 2)}
        print(f"[v12 step={res['step']}] {name}: FULL F1={full['word_f1']:.2f}% (pair={full['pair_acc']:.2f}%) | DEAF={deaf['word_f1']:.2f}% | Gain={res[name]['gain']:+.2f}% ({timings[name]}s)", flush=True)

    res["timings_s"] = timings
    res["elapsed_s"] = round(time.time() - t0, 1)
    if device.type == "cuda":
        res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"[SAVED] {args.out_json} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
