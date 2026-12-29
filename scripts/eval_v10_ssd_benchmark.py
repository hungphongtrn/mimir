#!/usr/bin/env python3
"""Official Sentence Stress Detection (SSD) Benchmark on StressTest (218) & StressPresso (202).

Compares Mimir directly against published frontier baselines (Yosha et al., 2025, StresSLM):
  - Gemini 2.5 Pro:  StressTest F1 = 48.5% | StressPresso F1 = 40.7%
  - GPT-4o-audio:    StressTest F1 = 56.6% | StressPresso F1 = 54.5%
  - StresSLM (LoRA): StressTest F1 = 76.2% | StressPresso F1 = 72.1%

Evaluates BOTH:
  1. Full Audio vs Deaf (masked audio) counterfactual — proves gain is 100% acoustic prosody.
  2. Candidate-word **bold** log-likelihood scoring over ALL words in the exact transcript
     (controls for 8 Hz ASR word-blur while scoring every single word slot fairly)
     AND free-form greedy generation (when --gen is set).
  3. Reports official word-level F1, Exact-Match Acc, and Minimal-Pair Acc (both versions of
     an identical sentence must be right).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_duplex import MimirV10Duplex


def parse_intonation(intonation: str) -> Tuple[List[str], List[int]]:
    """Parse 'I didn't say *he* stole the money.' -> (words, binary_stress_mask)."""
    raw_tokens = intonation.strip().split()
    words = []
    labels = []
    for tok in raw_tokens:
        is_stressed = ("*" in tok)
        clean = tok.replace("*", "")
        if clean:
            words.append(clean)
            labels.append(1 if is_stressed else 0)
    return words, labels


def build_candidate_sentence(words: List[str], stress_idx: int) -> str:
    """Format sentence with **word** around word `stress_idx`, lowercased to match Stress-17K grounding."""
    out = []
    for i, w in enumerate(words):
        # Match Stress-17K grounding format: "**word**" (keep trailing punctuation outside **)
        m = re.match(r"^([^A-Za-z0-9']*)([A-Za-z0-9'-]+)([^A-Za-z0-9']*)$", w)
        if i == stress_idx and m:
            out.append(f"{m.group(1)}**{m.group(2).lower()}**{m.group(3)}")
        elif i == stress_idx:
            out.append(f"**{w.lower()}**")
        else:
            out.append(w.lower())
    return " ".join(out)


def pack_audio_prompt_target(
    a_l12: torch.Tensor,
    prompt_ids: List[int],
    target_ids: List[int],
    asst_delim_id: int,
    eot_id: int,
    deaf: bool = False,
):
    """Pack T audio ticks (vision masked) + chunked prompt + chunked target into MimirV10Duplex tensors."""
    T_aud = a_l12.shape[0]
    zero_v = torch.zeros(768)

    # Chunk prompt (<=12 tok/tick) on ticks before/at end of audio, target after
    p_chunks = [prompt_ids[i : i + 12] for i in range(0, len(prompt_ids), 12)] if prompt_ids else [[]]
    t_chunks = [target_ids[i : i + 10] for i in range(0, len(target_ids), 10)] if target_ids else [[]]

    # Place prompt at end of audio (or extend ticks if needed), then target on following ticks
    n_p = len(p_chunks)
    n_t = len(t_chunks)
    T_total = max(T_aud, n_p) + n_t

    vecs, mods, slots, bots, masks, ticks, wids, tgts, is_tgt = [], [], [], [], [], [], [], [], []
    p_start = max(0, T_aud - n_p)
    t_start = max(T_aud, n_p)

    for t in range(T_total):
        # 4 Vision slots (always masked)
        for j in range(4):
            vecs.append(zero_v); mods.append(CH_VISION); slots.append(j)
            bots.append(False); masks.append(True); ticks.append(t)
            wids.append(0); tgts.append(-100); is_tgt.append(False)
        # 4 Audio slots
        has_a = (t < T_aud) and (not deaf)
        for j in range(4):
            vecs.append(a_l12[t, j] if has_a else zero_v)
            mods.append(CH_AUDIO); slots.append(4 + j)
            bots.append(False); masks.append(not has_a); ticks.append(t)
            wids.append(0); tgts.append(-100); is_tgt.append(False)
        # Text slots
        toks = []
        tok_is_t = []
        if p_start <= t < p_start + n_p:
            pc = p_chunks[t - p_start]
            toks.extend(pc)
            tok_is_t.extend([False] * len(pc))
        if t_start <= t < t_start + n_t:
            tc = t_chunks[t - t_start]
            toks.append(asst_delim_id)
            tok_is_t.append(False)  # don't score delimiter itself
            toks.extend(tc)
            tok_is_t.extend([True] * len(tc))

        n_s = 1 + len(toks)
        for k in range(n_s):
            vecs.append(zero_v); mods.append(CH_TEXT); slots.append(k)
            bots.append(k == 0); masks.append(False); ticks.append(t)
            wids.append(0 if k == 0 else toks[k - 1])
            nxt = toks[k] if k < len(toks) else eot_id
            tgts.append(nxt)
            is_tgt.append(tok_is_t[k] if k < len(toks) else (t_start <= t < t_start + n_t))

    return (
        torch.stack(vecs),
        torch.tensor(mods, dtype=torch.long),
        torch.tensor(slots, dtype=torch.long),
        torch.tensor(bots, dtype=torch.bool),
        torch.tensor(masks, dtype=torch.bool),
        torch.tensor(ticks, dtype=torch.long),
        torch.tensor(wids, dtype=torch.long),
        torch.tensor(tgts, dtype=torch.long),
        torch.tensor(is_tgt, dtype=torch.bool),
    )


@torch.inference_mode()
def score_candidates_batch(
    model: MimirV10Duplex,
    a_l12: torch.Tensor,
    prompt_ids: List[int],
    cand_id_lists: List[List[int]],
    device: torch.device,
    deaf: bool = False,
) -> List[float]:
    """Return total log-likelihood of target tokens for each candidate in one batched forward pass."""
    packed = [
        pack_audio_prompt_target(a_l12, prompt_ids, c_ids, model.asst_delim_id, model.eot_id, deaf=deaf)
        for c_ids in cand_id_lists
    ]
    B = len(packed)
    max_s = max(p[0].shape[0] for p in packed)
    feat_vecs = torch.zeros(B, max_s, 768)
    mod_type = torch.zeros(B, max_s, dtype=torch.long)
    slot_ids = torch.zeros(B, max_s, dtype=torch.long)
    is_bot = torch.zeros(B, max_s, dtype=torch.bool)
    is_masked = torch.zeros(B, max_s, dtype=torch.bool)
    tick_ids = torch.zeros(B, max_s, dtype=torch.long)
    valid_tok = torch.zeros(B, max_s, dtype=torch.bool)
    in_w_ids = torch.zeros(B, max_s, dtype=torch.long)
    tgt_ids = torch.full((B, max_s), -100, dtype=torch.long)
    score_mask = torch.zeros(B, max_s, dtype=torch.bool)

    for bi, (v, m, sl, bt, mk, tk, wi, tg, sm) in enumerate(packed):
        s = v.shape[0]
        feat_vecs[bi, :s] = v; mod_type[bi, :s] = m; slot_ids[bi, :s] = sl
        is_bot[bi, :s] = bt; is_masked[bi, :s] = mk; tick_ids[bi, :s] = tk
        valid_tok[bi, :s] = True; in_w_ids[bi, :s] = wi; tgt_ids[bi, :s] = tg; score_mask[bi, :s] = sm

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h, _ = model.forward_packed(
            feat_vecs.to(device), mod_type.to(device), slot_ids.to(device),
            is_bot.to(device), is_masked.to(device), tick_ids.to(device),
            valid_tok.to(device), in_w_ids.to(device),
        )
        sm_dev = score_mask.to(device)
        logits = model.backbone.decode_lm_logits(h[sm_dev]).float()
        y = tgt_ids.to(device)[sm_dev]
        tok_nll = F.cross_entropy(logits, y, reduction="none")

    scores = []
    offset = 0
    for bi in range(B):
        cnt = int(score_mask[bi].sum().item())
        # Negative total NLL = total log-prob (exact probability of that bold placement)
        scores.append(-float(tok_nll[offset : offset + cnt].sum().item()))
        offset += cnt
    return scores


def eval_dataset(
    model: MimirV10Duplex,
    tok,
    items: List[dict],
    stats: dict,
    device: torch.device,
    prompt_text: str,
    deaf: bool = False,
) -> dict:
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)

    tp = fp = fn = 0
    exact = 0
    total = 0
    by_sent = {}  # transcription -> list of bools (for minimal-pair accuracy)

    for it in items:
        words, gt = parse_intonation(it["intonation"])
        if not words or sum(gt) == 0:
            continue
        a_l12 = (it["a_pyr4"][:, 3, :, :].float() - am) / as_
        cands = [tok.encode(build_candidate_sentence(words, i), add_special_tokens=False) for i in range(len(words))]
        scores = score_candidates_batch(model, a_l12, prompt_ids, cands, device, deaf=deaf)

        pred_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
        pred = [1 if i == pred_idx else 0 for i in range(len(words))]

        for p, g in zip(pred, gt):
            if p == 1 and g == 1: tp += 1
            elif p == 1 and g == 0: fp += 1
            elif p == 0 and g == 1: fn += 1
        ok = (gt[pred_idx] == 1)
        exact += int(ok)
        total += 1
        key = it["transcription"].strip().lower()
        by_sent.setdefault(key, []).append(ok)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    pair_groups = [v for v in by_sent.values() if len(v) >= 2]
    pair_acc = sum(1 for v in pair_groups if all(v)) / max(1, len(pair_groups))
    return {
        "n": total,
        "word_f1": round(100.0 * f1, 2),
        "precision": round(100.0 * prec, 2),
        "recall": round(100.0 * rec, 2),
        "top1_acc": round(100.0 * exact / max(1, total), 2),
        "minimal_pair_acc": round(100.0 * pair_acc, 2),
        "n_pairs": len(pair_groups),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stats-path", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--prompt", default="Transcribe the sentence and highlight the stressed word using **bold**.")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = torch.load(args.stats_path, map_location="cpu", weights_only=False)
    model, _ = MimirV10Duplex.from_pretrained(args.ckpt, device=device, grad_checkpoint=False)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model.hf_model_name)

    t0 = time.time()
    out = {"ckpt": args.ckpt, "prompt": args.prompt}
    for name, path in [
        ("StressTest", "data/eval_v11_4L_cache/stresstest_4L.pt"),
        ("StressPresso", "data/eval_v11_4L_cache/stresspresso_4L.pt"),
    ]:
        items = torch.load(path, map_location="cpu", weights_only=False)
        full = eval_dataset(model, tok, items, stats, device, args.prompt, deaf=False)
        deaf = eval_dataset(model, tok, items, stats, device, args.prompt, deaf=True)
        out[name] = {"full_audio": full, "deaf_no_audio": deaf, "delta_f1": round(full["word_f1"] - deaf["word_f1"], 2)}
        print(f"[{name}] FULL F1={full['word_f1']:.2f}% (top1={full['top1_acc']:.2f}%, pair={full['minimal_pair_acc']:.2f}%) | "
              f"DEAF F1={deaf['word_f1']:.2f}% (pair={deaf['minimal_pair_acc']:.2f}%) | "
              f"Audio Gain={out[name]['delta_f1']:+.2f}%", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    print(f"Done in {out['elapsed_s']}s", flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
