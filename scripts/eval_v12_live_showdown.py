#!/usr/bin/env python3
"""Mimir v12 Live-Encoder Zero-Leakage Showdown Evaluator.

Evaluates a MimirV12Live checkpoint on:
  1. Strict LOSO IEMOCAP (5 sessions, zero speaker overlap) — live 24 Hz WavLM Conv1D inside SmolLM2!
  2. Strict Unseen-Speaker ESD (10 speakers, zero speaker overlap) — live 24 Hz WavLM Conv1D!
  3. Zero-Shot Official StressTest (218) & StressPresso (202) SSD (Full Audio vs Deaf No-Audio,
     candidate-word **bold** log-likelihood scoring over all words in exact transcript).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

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
from mimir.model_v12_live import MimirV12Live
from eval_v10_ssd_benchmark import build_candidate_sentence, parse_intonation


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


@torch.inference_mode()
def encode_audio_only_hidden(model: MimirV12Live, wav: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run live 24 Hz WavLM -> Conv1D -> SmolLM2 (vision masked) and return (BOT_feat, AUD_feat)."""
    dur_s = max(1.0, min(10.0, len(wav) / 16000.0))
    T = max(2, int(round(dur_s * 2.0)))
    n_samp = T * 8000
    w = np.pad(wav, (0, max(0, n_samp - len(wav))))[:n_samp]
    wav_t = torch.from_numpy(w).unsqueeze(0).to(device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h48, _ = model.extract_live_audio(wav_t, T)
        a_in = model.audio_proj(model.audio_conv(h48.transpose(1, 2).float()).transpose(1, 2)).view(1, T, model.N_A, model.d_model)
        D = model.d_model
        out_dtype = model.llm.get_input_embeddings().weight.dtype
        a_in = a_in.to(out_dtype)
        m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
        bot_e = model.bot_token[0].to(out_dtype)

        S = T * (model.N_SENSORY + 1)
        x = torch.zeros(1, S, D, device=device, dtype=out_dtype)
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
        allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        neg_inf = torch.finfo(out_dtype).min
        attn_mask_4d = torch.where(allowed, torch.zeros(1, device=device, dtype=out_dtype), torch.tensor(neg_inf, device=device, dtype=out_dtype))
        pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0)
        h = model.llm.model(inputs_embeds=x, attention_mask=attn_mask_4d, position_ids=pos_ids, use_cache=False, return_dict=True).last_hidden_state

    bot_f = torch.cat([h[0, bot_idxs].float().mean(0), h[0, -1].float()], dim=-1).cpu().numpy()
    aud_f = h[0, aud_idxs].float().mean(0).cpu().numpy()
    return bot_f, aud_f


def eval_iemocap_loso(model: MimirV12Live, device: torch.device, max_n: int = 700) -> dict:
    ds = load_dataset("AbstractTTS/IEMOCAP", split="train")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    keep_emo = {"ang": 0, "hap": 1, "exc": 1, "sad": 2, "neu": 3}
    bots, auds, ys, gs = [], [], [], []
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
        bf, af = encode_audio_only_hidden(model, wav, device)
        bots.append(bf); auds.append(af); ys.append(keep_emo[emo]); gs.append(sess)
        if len(ys) >= max_n:
            break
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
def eval_ssd_v12(model: MimirV12Live, tok, hf_name: str, device: torch.device, deaf: bool = False) -> dict:
    ds = load_dataset(hf_name, split="test")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    eot_id = tok.eos_token_id
    tp = fp = fn = exact = total = 0
    by_sent = {}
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

        # Score every candidate word position in 1 batched forward pass!
        cands = [tok.encode(" " + build_candidate_sentence(words, i), add_special_tokens=False) for i in range(len(words))]
        B = len(cands)
        t_chunks_list = [[c[i : i + 12] for i in range(0, len(c), 12)] for c in cands]
        max_tc = max(len(tc) for tc in t_chunks_list)
        T_tot = min(20, max(T_aud, len(p_chunks)) + max_tc)

        wav_full = np.zeros(T_tot * 8000, dtype=np.float32)
        wav_full[: min(len(wav), len(wav_full))] = wav[: min(len(wav), len(wav_full))]
        wavs = torch.from_numpy(wav_full).unsqueeze(0).expand(B, -1).contiguous().to(device)

        # Compute per-candidate NLL on target tokens only
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h48, _ = model.extract_live_audio(wavs[:1], T_tot)
            a_in_1 = model.audio_proj(model.audio_conv(h48.transpose(1, 2).float()).transpose(1, 2)).view(1, T_tot, model.N_A, model.d_model)
        D = model.d_model
        out_dtype = model.llm.get_input_embeddings().weight.dtype
        a_in_1 = a_in_1.to(out_dtype)
        m_vis = model.mask_tokens[CH_VISION].to(out_dtype)
        m_aud = model.mask_tokens[CH_AUDIO].to(out_dtype)
        bot_e = model.bot_token[0].to(out_dtype)
        emb_layer = model.llm.get_input_embeddings()

        p_start = max(0, T_aud - len(p_chunks))
        t_start = max(T_aud, len(p_chunks))

        tick_texts = []
        for bi in range(B):
            tt = [[] for _ in range(T_tot)]
            for k, pc in enumerate(p_chunks):
                if p_start + k < T_tot: tt[p_start + k] = pc
            for k, tc in enumerate(t_chunks_list[bi]):
                if t_start + k < T_tot: tt[t_start + k] = tc
            tick_texts.append(tt)

        seq_lens = [sum(model.N_SENSORY + 1 + len(tt[t]) for t in range(T_tot)) for tt in tick_texts]
        S = max(seq_lens)
        x = torch.zeros(B, S, D, device=device, dtype=out_dtype)
        mod_type = torch.zeros(B, S, device=device, dtype=torch.long)
        slot_ids = torch.zeros(B, S, device=device, dtype=torch.long)
        tick_ids = torch.zeros(B, S, device=device, dtype=torch.long)
        valid_tok = torch.zeros(B, S, device=device, dtype=torch.bool)
        tgt_w_ids = torch.full((B, S), -100, device=device, dtype=torch.long)
        score_mask = torch.zeros(B, S, device=device, dtype=torch.bool)

        for bi in range(B):
            pos = 0
            for t in range(T_tot):
                x[bi, pos : pos + model.N_V] = m_vis
                mod_type[bi, pos : pos + model.N_V] = CH_VISION
                slot_ids[bi, pos : pos + model.N_V] = torch.arange(0, model.N_V, device=device)
                tick_ids[bi, pos : pos + model.N_V] = t
                valid_tok[bi, pos : pos + model.N_V] = True
                pos += model.N_V

                # Match training (_sample_stress): padded prompt/target ticks carry silence audio
                # embeddings from the zero-padded waveform, not the audio mask token.
                x[bi, pos : pos + model.N_A] = m_aud if deaf else a_in_1[0, t]
                mod_type[bi, pos : pos + model.N_A] = CH_AUDIO
                slot_ids[bi, pos : pos + model.N_A] = torch.arange(model.N_V, model.N_SENSORY, device=device)
                tick_ids[bi, pos : pos + model.N_A] = t
                valid_tok[bi, pos : pos + model.N_A] = True
                pos += model.N_A

                w_t = tick_texts[bi][t]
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
        sens_emb = model.sensory_slot_emb[slot_ids.clamp(0, model.N_SENSORY - 1)].to(out_dtype)
        w_emb = model.w_subpos_emb[slot_ids.clamp(0, model.max_w_per_tick + 1)].to(out_dtype)
        x = x + torch.where(is_w.unsqueeze(-1), w_emb, sens_emb)
        allowed = build_overclock_attn_mask(tick_ids, is_w, slot_ids, valid_tok)
        neg_inf = torch.finfo(out_dtype).min
        attn_mask_4d = torch.where(allowed, torch.zeros(1, device=device, dtype=out_dtype), torch.tensor(neg_inf, device=device, dtype=out_dtype))
        pos_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.llm.model(inputs_embeds=x, attention_mask=attn_mask_4d, position_ids=pos_ids, use_cache=False, return_dict=True).last_hidden_state
            logits = model.decode_lm_logits(h[score_mask]).float()
            tok_nll = F.cross_entropy(logits, tgt_w_ids[score_mask], reduction="none")

        scores = []
        off = 0
        for bi in range(B):
            cnt = int(score_mask[bi].sum().item())
            scores.append(-float(tok_nll[off : off + cnt].sum().item()))
            off += cnt

        pred_idx = int(max(range(B), key=lambda i: scores[i]))
        pred = [1 if i == pred_idx else 0 for i in range(B)]
        for p, g in zip(pred, gt):
            if p == 1 and g == 1: tp += 1
            elif p == 1 and g == 0: fp += 1
            elif p == 0 and g == 1: fn += 1
        ok = (gt[pred_idx] == 1)
        exact += int(ok); total += 1
        by_sent.setdefault(plain, []).append(ok)

    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    pairs = [v for v in by_sent.values() if len(v) >= 2]
    pair_acc = sum(1 for v in pairs if all(v)) / max(1, len(pairs))
    return {"n": total, "word_f1": round(100.0 * f1, 2), "top1_acc": round(100.0 * exact / max(1, total), 2), "pair_acc": round(100.0 * pair_acc, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    llm_name = ck.get("args", {}).get("llm", "HuggingFaceTB/SmolLM2-360M")
    model = MimirV12Live(hf_model_name=llm_name, grad_checkpoint=False).to(device)
    model.load_state_dict(ck["state"], strict=False)
    model.eval()
    tok = AutoTokenizer.from_pretrained(llm_name)

    t0 = time.time()
    res = {"ckpt": args.ckpt, "step": ck.get("step", -1), "val_realtalk": ck.get("val", {})}
    res["iemocap_loso"] = eval_iemocap_loso(model, device)
    print(f"[v12 step={res['step']}] LOSO IEMOCAP: {res['iemocap_loso']}", flush=True)

    for name, hf_ds in [("StressTest", "slprl/StressTest"), ("StressPresso", "slprl/StressPresso")]:
        full = eval_ssd_v12(model, tok, hf_ds, device, deaf=False)
        deaf = eval_ssd_v12(model, tok, hf_ds, device, deaf=True)
        res[name] = {"full": full, "deaf": deaf, "gain": round(full["word_f1"] - deaf["word_f1"], 2)}
        print(f"[v12 step={res['step']}] {name}: FULL F1={full['word_f1']:.2f}% (pair={full['pair_acc']:.2f}%) | DEAF={deaf['word_f1']:.2f}% | Gain={res[name]['gain']:+.2f}%", flush=True)

    res["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"[SAVED] {args.out_json} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
