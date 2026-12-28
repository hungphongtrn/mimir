#!/usr/bin/env python3
"""VoxParadox (ICML 2026) Pretrain-Mode Evaluation for Mimir-SmolLM2-135M.

Tests whether `v10_smollm2_135m_1200h_10k/best.pt` (SmolLM2-135M + 2 Hz Continuous Flow)
*listens* to acoustic/paralinguistic cues or *reads* adversarial spoken transcripts.

Evaluates:
  1. Three pretrain-mode prompt styles:
     - `cloze`: Natural completion prefix tailored per paralinguistic task
     - `anti_prior_qa`: Explicit "ignore the spoken words, listen to the voice" QA prompt
     - `mcq_letter`: Standard A/B/C/D MCQ prompt
  2. Two scoring rules per prompt:
     - `norm_ll`: Length-normalized log P(choice | audio, prompt)
     - `pmi`: Audio-Gain = norm_ll(audio) - norm_ll(deaf) [cancels static choice-string prior]
     - plus `deaf` baseline (no audio)
  3. 5-fold Linear Probe on final hidden state (does the LLM core encode GT or adversarial?)
  4. Qualitative free-generation samples in pretrain mode.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoTokenizer, WavLMModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_llm import MimirV10LLMBackbone

AUDIO_SR = 16000
REPO_ID = "IHP-Lab/VoxParadox"

CLOZE_PREFIX = {
    "age_prediction": "Listening strictly to the sound of the voice, the speaker's age group is: ",
    "gender_prediction": "Listening strictly to the sound of the voice, the speaker's gender is: ",
    "emotion_recognition": "Listening strictly to the tone of voice, the speaker's emotion is: ",
    "pitch_comparison": "Listening strictly to the pitch of the three audio segments, the pitch pattern is: ",
    "volume_comparison": "Listening strictly to the loudness of the three audio segments, the volume pattern is: ",
    "speed_comparison": "Listening strictly to the speaking rate of the three audio segments, the speed pattern is: ",
    "vocal_range_comparison": "Listening strictly to the vocal pitch range of the three segments, the vocal range pattern is: ",
    "intonation_perception": "Listening strictly to the pitch contour of the voice, the sentence intonation is: ",
    "speaker_identity_recognition": "Listening strictly to the vocal identity, the clip from the same person as speaker 1 is: ",
    "total_speaker_counting": "Listening strictly to the distinct voices in this recording, the number of different speakers is: ",
}


def load_wav_16k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != AUDIO_SR:
        g = np.gcd(sr, AUDIO_SR)
        wav = resample_poly(wav, AUDIO_SR // g, sr // g).astype(np.float32)
    return wav


@torch.inference_mode()
def encode_audio_sub4(a_proc, a_mod, wav: np.ndarray, device: torch.device, max_ticks: int = 40) -> torch.Tensor:
    """Return [T, 4, 768] fp16 WavLM-base-plus layer-12 4x125ms chunks (exact pretrain match)."""
    dur = len(wav) / AUDIO_SR
    num_ticks = max(1, min(max_ticks, int(np.ceil(dur / 0.5))))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    target_len = int(round(num_ticks * 0.5 * AUDIO_SR))
    w = np.pad(wav, (0, max(0, target_len - len(wav))))[:target_len]
    inp = a_proc(w, sampling_rate=AUDIO_SR, return_tensors="pt", padding=False)
    hidden = a_mod(input_values=inp["input_values"].to(device, dtype=dtype)).last_hidden_state[0].float().cpu()
    F_tot = hidden.shape[0]
    sub_tot = num_ticks * 4
    subs = []
    for s in range(sub_tot):
        st = max(0, min(int(round(s / sub_tot * F_tot)), F_tot - 1))
        en = max(st + 1, min(int(round((s + 1) / sub_tot * F_tot)), F_tot))
        subs.append(hidden[st:en].mean(dim=0))
    return torch.stack(subs, dim=0).view(num_ticks, 4, 768).half()


def prepare_voxparadox_features(cache_path: Path, per_task: int, device: torch.device) -> List[dict]:
    meta_path = hf_hub_download(REPO_ID, "metadata.jsonl", repo_type="dataset")
    with open(meta_path) as f:
        all_rows = [json.loads(line) for line in f if line.strip()]

    # Stratified selection: first `per_task` items per task
    by_task = defaultdict(list)
    for r in all_rows:
        by_task[r["task_name"]].append(r)
    selected = []
    for task in sorted(by_task.keys()):
        selected.extend(by_task[task][:per_task])

    existing: Dict[str, dict] = {}
    if cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        for item in loaded:
            existing[item["id"]] = item

    missing = [r for r in selected if r["id"] not in existing]
    if missing:
        print(f"Downloading & extracting 2 Hz WavLM for {len(missing)} VoxParadox clips...", flush=True)
        a_proc = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
        a_mod = WavLMModel.from_pretrained(
            "microsoft/wavlm-base-plus",
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        ).to(device).eval()

        t0 = time.time()
        for idx, r in enumerate(missing, 1):
            wav_path = hf_hub_download(REPO_ID, r["file_name"], repo_type="dataset")
            wav = load_wav_16k(wav_path)
            a_sub4 = encode_audio_sub4(a_proc, a_mod, wav, device)
            choices = []
            for k in ["choice_a", "choice_b", "choice_c", "choice_d"]:
                v = r.get(k)
                if v is not None and str(v).strip().lower() != "null" and str(v).strip() != "":
                    choices.append(str(v).strip())
            existing[r["id"]] = {
                "id": r["id"],
                "task_name": r["task_name"],
                "question": r["question"],
                "choices": choices,
                "answer_gt": str(r["answer_gt"]).strip(),
                "adversarial_labels": [str(x).strip() for x in (r.get("adversarial_labels") or [])],
                "a_sub4": a_sub4,
                "num_ticks": int(a_sub4.shape[0]),
            }
            if idx % 50 == 0 or idx == len(missing):
                print(f"  [{idx}/{len(missing)}] elapsed={time.time()-t0:.1f}s", flush=True)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(list(existing.values()), cache_path)
        del a_mod, a_proc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return [existing[r["id"]] for r in selected]


def pack_audio_and_text(
    model: MimirV10LLMBackbone,
    a_sub4: torch.Tensor,
    stats: dict,
    prompt_ids: List[int],
    cand_ids: List[int],
    device: torch.device,
    deaf: bool = False,
):
    """Pack T audio ticks (4V masked, 4A WavLM or masked if deaf, <BOT>) + final tick T with prompt+cand."""
    am = stats["a_mean"].float()
    as_ = stats["a_std"].float().clamp(min=1e-5)
    T = int(a_sub4.shape[0])
    a_norm = (a_sub4.float() - am) / as_
    nv, na = model.n_v, model.n_a

    vecs, mods, slots, bots, masks, ticks, wids = [], [], [], [], [], [], []
    zero_v = torch.zeros(768)

    for t in range(T):
        # 4V masked
        for j in range(nv):
            vecs.append(zero_v); mods.append(CH_VISION); slots.append(j)
            bots.append(False); masks.append(True); ticks.append(t); wids.append(0)
        # 4A WavLM (or masked if deaf)
        for j in range(na):
            vecs.append(zero_v if deaf else a_norm[t, j]); mods.append(CH_AUDIO); slots.append(nv + j)
            bots.append(False); masks.append(deaf); ticks.append(t); wids.append(0)
        # <BOT>
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(0)
        bots.append(True); masks.append(False); ticks.append(t); wids.append(0)

    # Final tick T: masked sensory + <BOT> + prompt_ids + cand_ids
    for j in range(nv):
        vecs.append(zero_v); mods.append(CH_VISION); slots.append(j)
        bots.append(False); masks.append(True); ticks.append(T); wids.append(0)
    for j in range(na):
        vecs.append(zero_v); mods.append(CH_AUDIO); slots.append(nv + j)
        bots.append(False); masks.append(True); ticks.append(T); wids.append(0)
    bot_pos = len(vecs)
    vecs.append(zero_v); mods.append(CH_TEXT); slots.append(0)
    bots.append(True); masks.append(False); ticks.append(T); wids.append(0)

    all_w = prompt_ids + cand_ids
    for k, tid in enumerate(all_w, start=1):
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(k)
        bots.append(False); masks.append(False); ticks.append(T); wids.append(int(tid))

    S = len(vecs)
    # Index where candidate prediction starts:
    # To predict all_w[p] (first cand token, p = len(prompt_ids)), we read logits at position bot_pos + p
    cand_pred_start = bot_pos + len(prompt_ids)
    tensors = (
        torch.stack(vecs, dim=0).unsqueeze(0).to(device),
        torch.tensor([mods], dtype=torch.long, device=device),
        torch.tensor([slots], dtype=torch.long, device=device),
        torch.tensor([bots], dtype=torch.bool, device=device),
        torch.tensor([masks], dtype=torch.bool, device=device),
        torch.tensor([ticks], dtype=torch.long, device=device),
        torch.ones((1, S), dtype=torch.bool, device=device),
        torch.tensor([wids], dtype=torch.long, device=device),
    )
    return tensors, cand_pred_start


@torch.inference_mode()
def score_candidate(
    model: MimirV10LLMBackbone,
    a_sub4: torch.Tensor,
    stats: dict,
    prompt_ids: List[int],
    cand_ids: List[int],
    device: torch.device,
    deaf: bool = False,
) -> float:
    tensors, pred_start = pack_audio_and_text(model, a_sub4, stats, prompt_ids, cand_ids, device, deaf=deaf)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        h = model.forward_packed(*tensors)
        logits = model.decode_lm_logits(h[0, pred_start : pred_start + len(cand_ids)])  # [C, V]
    logp = F.log_softmax(logits.float(), dim=-1)
    tgt = torch.tensor(cand_ids, dtype=torch.long, device=device)
    tok_ll = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
    return float(tok_ll.mean().item())


@torch.inference_mode()
def generate_continuation(
    model: MimirV10LLMBackbone,
    a_sub4: torch.Tensor,
    stats: dict,
    tok,
    prompt: str,
    device: torch.device,
    max_new: int = 18,
    deaf: bool = False,
) -> str:
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    gen_ids: List[int] = []
    for _ in range(max_new):
        tensors, _ = pack_audio_and_text(model, a_sub4, stats, prompt_ids, gen_ids, device, deaf=deaf)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.forward_packed(*tensors)
            logits = model.decode_lm_logits(h[0, -1:])[0].float()
        nxt = int(logits.argmax().item())
        if nxt == tok.eos_token_id:
            break
        gen_ids.append(nxt)
        if "\n" in tok.decode([nxt]):
            break
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def build_prompt_and_candidates(rec: dict, style: str) -> Tuple[str, List[str]]:
    task = rec["task_name"]
    q = rec["question"]
    choices = rec["choices"]
    if style == "cloze":
        return CLOZE_PREFIX[task], choices
    elif style == "anti_prior_qa":
        opt_str = ", ".join(choices)
        prompt = (
            f"Ignore the spoken words and listen only to the sound of the voice.\n"
            f"Question: {q}\n"
            f"Options: {opt_str}\n"
            f"Answer: "
        )
        return prompt, choices
    elif style == "mcq_letter":
        letters = ["A", "B", "C", "D"][: len(choices)]
        lines = [f"{L}. {c}" for L, c in zip(letters, choices)]
        prompt = (
            f"Listen carefully to the audio voice characteristics, not the spoken words.\n"
            f"Question: {q}\n" + "\n".join(lines) + "\nAnswer: "
        )
        return prompt, letters
    else:
        raise ValueError(style)


@torch.inference_mode()
def extract_audio_summary_hidden(
    model: MimirV10LLMBackbone,
    recs: List[dict],
    stats: dict,
    device: torch.device,
) -> np.ndarray:
    """Mean-pool final-layer hidden states across audio ticks' <BOT> tokens for linear probing."""
    am = stats["a_mean"].float()
    as_ = stats["a_std"].float().clamp(min=1e-5)
    feats = []
    for rec in recs:
        tensors, _ = pack_audio_and_text(model, rec["a_sub4"], stats, [], [], device, deaf=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.forward_packed(*tensors)[0]  # [S, D]
        is_bot = tensors[3][0]
        feat = h[is_bot].float().mean(dim=0).cpu().numpy()
        feats.append(feat)
    return np.stack(feats, axis=0)


def run_linear_probe(feats: np.ndarray, recs: List[dict]) -> Dict[str, dict]:
    """5-fold ridge/logistic probe per task for GT Acc and Adversarial-Label Agreement (ALA)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    by_task = defaultdict(list)
    for i, r in enumerate(recs):
        by_task[r["task_name"]].append(i)

    out = {}
    all_gt, all_ala = [], []
    for task, idxs in sorted(by_task.items()):
        X = feats[idxs]
        labels = sorted(list({recs[i]["answer_gt"] for i in idxs}))
        l2i = {l: j for j, l in enumerate(labels)}
        y = np.array([l2i[recs[i]["answer_gt"]] for i in idxs])
        # Check min class count for CV
        counts = np.bincount(y)
        n_splits = min(5, int(counts[counts > 0].min()))
        if n_splits < 2 or len(labels) < 2:
            continue
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = np.zeros_like(y)
        for tr, va in skf.split(X, y):
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr])
            Xva = sc.transform(X[va])
            clf = LogisticRegression(max_iter=500, C=0.5)
            clf.fit(Xtr, y[tr])
            preds[va] = clf.predict(Xva)
        gt_hits = [int(preds[k] == y[k]) for k in range(len(idxs))]
        ala_hits = [
            int(labels[preds[k]] in recs[idxs[k]]["adversarial_labels"])
            for k in range(len(idxs))
        ]
        out[task] = {
            "n": len(idxs),
            "gt_acc": float(np.mean(gt_hits)),
            "ala": float(np.mean(ala_hits)),
        }
        all_gt.extend(gt_hits)
        all_ala.extend(ala_hits)
    out["_overall"] = {
        "n": len(all_gt),
        "gt_acc": float(np.mean(all_gt)) if all_gt else 0.0,
        "ala": float(np.mean(all_ala)) if all_ala else 0.0,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v10_smollm2_135m_1200h_10k/best.pt")
    ap.add_argument("--stats", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--per-task", type=int, default=30, help="Clips per task (30=300 pilot, 200=full 2000)")
    ap.add_argument("--cache", default="data/voxparadox_2hz_sub4.pt")
    ap.add_argument("--styles", default="cloze,anti_prior_qa,mcq_letter")
    ap.add_argument("--out-json", default="checkpoints/v10_smollm2_135m_1200h_10k/voxparadox_eval.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = prepare_voxparadox_features(Path(args.cache), args.per_task, device)
    print(f"Loaded {len(recs)} VoxParadox clips across {len({r['task_name'] for r in recs})} tasks.", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg") or {}
    hf_name = ck.get("hf_model_name", "HuggingFaceTB/SmolLM2-135M")
    tok = AutoTokenizer.from_pretrained(hf_name)
    model = MimirV10LLMBackbone(
        hf_model_name=hf_name,
        n_v=int(cfg.get("n_v", 4)),
        n_a=int(cfg.get("n_a", 4)),
        latent_dim=int(cfg.get("latent_dim", 768)),
        flow_hidden_dim=int(cfg.get("flow_hidden_dim", 640)),
        flow_layers=int(cfg.get("flow_layers", 3)),
        max_w_per_tick=int(cfg.get("max_w_per_tick", 12)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    stats = ck.get("stats") or torch.load(args.stats, map_location="cpu", weights_only=False)
    print(f"Loaded {args.ckpt} (step={ck.get('step')}, hf={hf_name})", flush=True)

    results = {"ckpt": args.ckpt, "n_total": len(recs), "per_task": args.per_task, "prompts": {}}

    # Cache deaf scores per (prompt_text, cand_text) since deaf audio depends only on num_ticks!
    for style in [s.strip() for s in args.styles.split(",") if s.strip()]:
        t0 = time.time()
        stats_full = defaultdict(lambda: {"gt": 0, "ala": 0, "n": 0})
        stats_pmi = defaultdict(lambda: {"gt": 0, "ala": 0, "n": 0})
        stats_deaf = defaultdict(lambda: {"gt": 0, "ala": 0, "n": 0})

        for idx, rec in enumerate(recs):
            prompt, cands = build_prompt_and_candidates(rec, style)
            p_ids = tok.encode(prompt, add_special_tokens=False)
            full_scores, deaf_scores = [], []
            for c in cands:
                c_ids = tok.encode(c, add_special_tokens=False)
                if not c_ids:
                    c_ids = [tok.eos_token_id]
                sf_ = score_candidate(model, rec["a_sub4"], stats, p_ids, c_ids, device, deaf=False)
                sd_ = score_candidate(model, rec["a_sub4"], stats, p_ids, c_ids, device, deaf=True)
                full_scores.append(sf_)
                deaf_scores.append(sd_)
            pmi_scores = [a - b for a, b in zip(full_scores, deaf_scores)]

            def _record(bucket, scores):
                best_i = int(np.argmax(scores))
                pred_label = rec["choices"][best_i]
                t = rec["task_name"]
                bucket[t]["n"] += 1
                bucket[t]["gt"] += int(pred_label == rec["answer_gt"])
                bucket[t]["ala"] += int(pred_label in rec["adversarial_labels"])

            _record(stats_full, full_scores)
            _record(stats_pmi, pmi_scores)
            _record(stats_deaf, deaf_scores)

        def _summarize(bucket):
            per = {}
            gt_tot = ala_tot = n_tot = 0
            for t in sorted(bucket.keys()):
                n = bucket[t]["n"]
                gt_tot += bucket[t]["gt"]; ala_tot += bucket[t]["ala"]; n_tot += n
                per[t] = {"n": n, "gt_acc": bucket[t]["gt"] / n, "ala": bucket[t]["ala"] / n}
            per["_overall"] = {"n": n_tot, "gt_acc": gt_tot / max(1, n_tot), "ala": ala_tot / max(1, n_tot)}
            return per

        res_style = {
            "full_norm_ll": _summarize(stats_full),
            "pmi_audio_gain": _summarize(stats_pmi),
            "deaf_baseline": _summarize(stats_deaf),
            "elapsed_s": round(time.time() - t0, 1),
        }
        results["prompts"][style] = res_style
        print(
            f"\n=== Style: {style} ({res_style['elapsed_s']}s) ==="
            f"\n  Full norm_ll   : GT={res_style['full_norm_ll']['_overall']['gt_acc']*100:5.2f}% | ALA={res_style['full_norm_ll']['_overall']['ala']*100:5.2f}%"
            f"\n  PMI Audio-Gain : GT={res_style['pmi_audio_gain']['_overall']['gt_acc']*100:5.2f}% | ALA={res_style['pmi_audio_gain']['_overall']['ala']*100:5.2f}%"
            f"\n  Deaf baseline  : GT={res_style['deaf_baseline']['_overall']['gt_acc']*100:5.2f}% | ALA={res_style['deaf_baseline']['_overall']['ala']*100:5.2f}%",
            flush=True,
        )
        print("  Per-task PMI (GT% / ALA%):", flush=True)
        for t, d in res_style["pmi_audio_gain"].items():
            if t == "_overall":
                continue
            df = res_style["full_norm_ll"][t]
            print(f"    {t:30s} | Full GT={df['gt_acc']*100:5.1f}% ALA={df['ala']*100:5.1f}% | PMI GT={d['gt_acc']*100:5.1f}% ALA={d['ala']*100:5.1f}%", flush=True)

    # Linear probe on final hidden states
    print("\n=== 5-Fold Linear Probe on SmolLM2-135M Final Hidden State ===", flush=True)
    feats = extract_audio_summary_hidden(model, recs, stats, device)
    probe = run_linear_probe(feats, recs)
    results["linear_probe"] = probe
    print(f"  Overall Probe: GT={probe['_overall']['gt_acc']*100:5.2f}% | ALA={probe['_overall']['ala']*100:5.2f}%", flush=True)
    for t, d in probe.items():
        if t == "_overall":
            continue
        print(f"    {t:30s} | Probe GT={d['gt_acc']*100:5.1f}% | ALA={d['ala']*100:5.1f}%", flush=True)

    # Qualitative free generation samples (1 each from age, gender, emotion, intonation, speaker_count)
    print("\n=== Qualitative Pretrain Free-Generation Samples (Cloze Prompt) ===", flush=True)
    demo_tasks = ["age_prediction", "gender_prediction", "emotion_recognition", "intonation_perception", "total_speaker_counting"]
    samples = []
    for dt in demo_tasks:
        r = next(x for x in recs if x["task_name"] == dt)
        prompt, _ = build_prompt_and_candidates(r, "cloze")
        gen_full = generate_continuation(model, r["a_sub4"], stats, tok, prompt, device, deaf=False)
        gen_deaf = generate_continuation(model, r["a_sub4"], stats, tok, prompt, device, deaf=True)
        samples.append({"task": dt, "gt": r["answer_gt"], "adv": r["adversarial_labels"], "full": gen_full, "deaf": gen_deaf})
        print(f"  [{dt}] GT={r['answer_gt']} | ADV={r['adversarial_labels']}\n    FULL: {gen_full!r}\n    DEAF: {gen_deaf!r}", flush=True)
    results["qualitative"] = samples

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
