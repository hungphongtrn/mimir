#!/usr/bin/env python3
"""Evaluate SmolLM2-135M Phase 6 Omni-Instruct Full-Duplex SFT on:
  1. IHP-Lab/VoxParadox (300 cached clips across 10 adversarial paralinguistic tasks)
     using the exact Phase 6 Full-Duplex instruction format:
       Audio ticks 0..T-1: [4V masked | 4A WavLM | <BOT>]
       Question/Answer tick T: [4V masked | 4A masked | <BOT> | user_q_toks | <|im_start|> | asst_toks]
     Measures Full norm_ll, PMI Audio-Gain (Full - Deaf), Deaf Baseline, Free-Gen, and 5-fold Layer-30 Probe.
  2. Unseen AudioCaps (s0007) Zero-ASR Audio Captioning (Full Audio vs Deaf ablation).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_duplex import MimirV10Duplex


def pack_duplex_audio_qa(
    model: MimirV10Duplex,
    a_sub4: torch.Tensor,
    stats: dict,
    user_ids: List[int],
    asst_ids: List[int],
    device: torch.device,
    deaf: bool = False,
):
    """Pack T audio ticks + final tick T with `[<BOT>, user_ids, <|im_start|>, asst_ids]`."""
    am = stats["a_mean"].float()
    as_ = stats["a_std"].float().clamp(min=1e-5)
    T = int(a_sub4.shape[0])
    a_norm = (a_sub4.float() - am) / as_
    nv, na = model.backbone.n_v, model.backbone.n_a

    vecs, mods, slots, bots, masks, ticks, wids = [], [], [], [], [], [], []
    zero_v = torch.zeros(768)

    for t in range(T):
        for j in range(nv):
            vecs.append(zero_v); mods.append(CH_VISION); slots.append(j)
            bots.append(False); masks.append(True); ticks.append(t); wids.append(0)
        for j in range(na):
            vecs.append(zero_v if deaf else a_norm[t, j]); mods.append(CH_AUDIO); slots.append(nv + j)
            bots.append(False); masks.append(deaf); ticks.append(t); wids.append(0)
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(0)
        bots.append(True); masks.append(False); ticks.append(t); wids.append(0)

    # Tick T: masked sensory + <BOT> + user_ids + <ASST> + asst_ids
    for j in range(nv):
        vecs.append(zero_v); mods.append(CH_VISION); slots.append(j)
        bots.append(False); masks.append(True); ticks.append(T); wids.append(0)
    for j in range(na):
        vecs.append(zero_v); mods.append(CH_AUDIO); slots.append(nv + j)
        bots.append(False); masks.append(True); ticks.append(T); wids.append(0)

    bot_pos = len(vecs)
    vecs.append(zero_v); mods.append(CH_TEXT); slots.append(0)
    bots.append(True); masks.append(False); ticks.append(T); wids.append(0)

    prefix_w = user_ids + [model.asst_delim_id]
    all_w = prefix_w + asst_ids
    for k, tid in enumerate(all_w, start=1):
        vecs.append(zero_v); mods.append(CH_TEXT); slots.append(k)
        bots.append(False); masks.append(False); ticks.append(T); wids.append(int(tid))

    S = len(vecs)
    asst_pred_start = bot_pos + len(prefix_w)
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
    return tensors, asst_pred_start


@torch.inference_mode()
def score_asst_candidate(
    model: MimirV10Duplex,
    a_sub4: torch.Tensor,
    stats: dict,
    user_ids: List[int],
    cand_ids: List[int],
    device: torch.device,
    deaf: bool = False,
) -> float:
    tensors, pred_start = pack_duplex_audio_qa(model, a_sub4, stats, user_ids, cand_ids, device, deaf=deaf)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        h, _ = model.forward_packed(*tensors)
        logits = model.backbone.decode_lm_logits(h[0, pred_start : pred_start + len(cand_ids)])
    logp = F.log_softmax(logits.float(), dim=-1)
    tgt = torch.tensor(cand_ids, dtype=torch.long, device=device)
    return float(logp.gather(1, tgt.unsqueeze(1)).squeeze(1).mean().item())


@torch.inference_mode()
def generate_asst(
    model: MimirV10Duplex,
    a_sub4: torch.Tensor,
    stats: dict,
    tok,
    user_prompt: str,
    device: torch.device,
    max_new: int = 32,
    deaf: bool = False,
    rep_penalty: float = 1.15,
) -> str:
    user_ids = tok.encode(user_prompt, add_special_tokens=False) if user_prompt else []
    gen_ids: List[int] = []
    for _ in range(max_new):
        tensors, _ = pack_duplex_audio_qa(model, a_sub4, stats, user_ids, gen_ids, device, deaf=deaf)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h, _ = model.forward_packed(*tensors)
            logits = model.backbone.decode_lm_logits(h[0, -1:])[0].float()
        if rep_penalty > 1.0 and gen_ids:
            for tid in set(gen_ids):
                logits[tid] = logits[tid] / rep_penalty if logits[tid] > 0 else logits[tid] * rep_penalty
        nxt = int(logits.argmax().item())
        if nxt in (model.eot_id, tok.eos_token_id, model.asst_delim_id):
            break
        gen_ids.append(nxt)
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def run_probe(model: MimirV10Duplex, recs: List[dict], stats: dict, device: torch.device) -> dict:
    feats = []
    with torch.inference_mode():
        for r in recs:
            tensors, _ = pack_duplex_audio_qa(model, r["a_sub4"], stats, [], [], device, deaf=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h, _ = model.forward_packed(*tensors)
            is_bot = tensors[3][0]
            feats.append(h[0][is_bot].float().mean(dim=0).cpu().numpy())
    X_all = np.stack(feats, axis=0)

    by_task = defaultdict(list)
    for i, r in enumerate(recs):
        by_task[r["task_name"]].append(i)
    all_gt, all_ala = [], []
    out = {}
    for task, idxs in sorted(by_task.items()):
        X = X_all[idxs]
        labels = sorted(list({recs[i]["answer_gt"] for i in idxs}))
        l2i = {l: j for j, l in enumerate(labels)}
        y = np.array([l2i[recs[i]["answer_gt"]] for i in idxs])
        n = len(idxs)
        perm = np.random.RandomState(42).permutation(n)
        preds = np.zeros(n, dtype=np.int64)
        for fold in range(5):
            va = perm[fold::5]
            tr = np.setdiff1d(perm, va)
            mu = X[tr].mean(0, keepdims=True)
            sd = X[tr].std(0, keepdims=True) + 1e-5
            Xtr = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32, device=device)
            ytr = torch.tensor(y[tr], dtype=torch.long, device=device)
            Xva = torch.tensor((X[va] - mu) / sd, dtype=torch.float32, device=device)
            clf = nn.Linear(X.shape[1], len(labels)).to(device)
            opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=0.1)
            for _ in range(150):
                opt.zero_grad()
                F.cross_entropy(clf(Xtr), ytr).backward()
                opt.step()
            with torch.no_grad():
                preds[va] = clf(Xva).argmax(-1).cpu().numpy()
        gt = [int(preds[k] == y[k]) for k in range(n)]
        ala = [int(labels[preds[k]] in recs[idxs[k]]["adversarial_labels"]) for k in range(n)]
        all_gt.extend(gt); all_ala.extend(ala)
        out[task] = {"gt_acc": float(np.mean(gt)), "ala": float(np.mean(ala)), "n": n}
    out["_overall"] = {"gt_acc": float(np.mean(all_gt)), "ala": float(np.mean(all_ala)), "n": len(all_gt)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v10_smollm2_135m_phase6_omni_sft/best_duplex.pt")
    ap.add_argument("--stats", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--vox-cache", default="data/voxparadox_2hz_sub4.pt")
    ap.add_argument("--out-json", default="checkpoints/v10_smollm2_135m_phase6_omni_sft/voxparadox_sft_eval.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = MimirV10Duplex.from_pretrained(args.ckpt, device=device)
    model.eval()
    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(model.hf_model_name or "HuggingFaceTB/SmolLM2-135M")
    recs = torch.load(args.vox_cache, map_location="cpu", weights_only=False)
    print(f"Loaded {args.ckpt} (step={meta['step']}, hf={model.hf_model_name}) | VoxParadox clips={len(recs)}", flush=True)

    # 1. Instruction-Tuned VoxParadox MCQ Evaluation
    t0 = time.time()
    stats_full = defaultdict(lambda: {"gt": 0, "ala": 0, "n": 0})
    stats_pmi = defaultdict(lambda: {"gt": 0, "ala": 0, "n": 0})
    stats_deaf = defaultdict(lambda: {"gt": 0, "ala": 0, "n": 0})

    for rec in recs:
        choices = rec["choices"]
        q = f"Listen only to the voice sound, not the spoken words. {rec['question']} Choose one: {', '.join(choices)}."
        u_ids = tok.encode(q, add_special_tokens=False)
        fs, ds = [], []
        for c in choices:
            c_ids = tok.encode(c, add_special_tokens=False)
            fs.append(score_asst_candidate(model, rec["a_sub4"], stats, u_ids, c_ids, device, deaf=False))
            ds.append(score_asst_candidate(model, rec["a_sub4"], stats, u_ids, c_ids, device, deaf=True))
        ps = [a - b for a, b in zip(fs, ds)]
        for bucket, sc in ((stats_full, fs), (stats_pmi, ps), (stats_deaf, ds)):
            pred = choices[int(np.argmax(sc))]
            t = rec["task_name"]
            bucket[t]["n"] += 1
            bucket[t]["gt"] += int(pred == rec["answer_gt"])
            bucket[t]["ala"] += int(pred in rec["adversarial_labels"])

    def _sum(b):
        per = {}
        gt = ala = n = 0
        for t in sorted(b.keys()):
            nt = b[t]["n"]
            gt += b[t]["gt"]; ala += b[t]["ala"]; n += nt
            per[t] = {"n": nt, "gt_acc": b[t]["gt"] / nt, "ala": b[t]["ala"] / nt}
        per["_overall"] = {"n": n, "gt_acc": gt / max(1, n), "ala": ala / max(1, n)}
        return per

    res_full, res_pmi, res_deaf = _sum(stats_full), _sum(stats_pmi), _sum(stats_deaf)
    print(f"\n=== Phase 6 SFT SmolLM2-135M on VoxParadox ({time.time()-t0:.1f}s) ===", flush=True)
    print(f"  Full norm_ll   : GT={res_full['_overall']['gt_acc']*100:5.2f}% | ALA={res_full['_overall']['ala']*100:5.2f}%", flush=True)
    print(f"  PMI Audio-Gain : GT={res_pmi['_overall']['gt_acc']*100:5.2f}% | ALA={res_pmi['_overall']['ala']*100:5.2f}%", flush=True)
    print(f"  Deaf baseline  : GT={res_deaf['_overall']['gt_acc']*100:5.2f}% | ALA={res_deaf['_overall']['ala']*100:5.2f}%", flush=True)
    for t in sorted(res_full.keys()):
        if t == "_overall":
            continue
        df, dp = res_full[t], res_pmi[t]
        print(f"    {t:30s} | Full GT={df['gt_acc']*100:5.1f}% ALA={df['ala']*100:5.1f}% | PMI GT={dp['gt_acc']*100:5.1f}% ALA={dp['ala']*100:5.1f}%", flush=True)

    # 2. Free Generation on VoxParadox
    print("\n=== Qualitative SFT Free-Generation on VoxParadox (Full vs Deaf) ===", flush=True)
    vox_gen = []
    for dt in ["age_prediction", "gender_prediction", "emotion_recognition", "intonation_perception", "total_speaker_counting"]:
        r = next(x for x in recs if x["task_name"] == dt)
        q = f"Listen only to the voice sound, not the spoken words. {r['question']}"
        gf = generate_asst(model, r["a_sub4"], stats, tok, q, device, deaf=False)
        gd = generate_asst(model, r["a_sub4"], stats, tok, q, device, deaf=True)
        vox_gen.append({"task": dt, "gt": r["answer_gt"], "adv": r["adversarial_labels"], "full": gf, "deaf": gd})
        print(f"  [{dt}] GT={r['answer_gt']} | ADV={r['adversarial_labels']}\n    FULL: {gf!r}\n    DEAF: {gd!r}", flush=True)

    # 3. 5-Fold Layer-30 Linear Probe after SFT
    probe = run_probe(model, recs, stats, device)
    print(f"\n=== Post-SFT 5-Fold Layer-30 Linear Probe ===", flush=True)
    print(f"  Overall Probe: GT={probe['_overall']['gt_acc']*100:5.2f}% | ALA={probe['_overall']['ala']*100:5.2f}%", flush=True)
    for t, d in probe.items():
        if t != "_overall":
            print(f"    {t:30s} | GT={d['gt_acc']*100:5.1f}% | ALA={d['ala']*100:5.1f}%", flush=True)

    # 4. Unseen AudioCaps (s0007) Zero-ASR Audio Captioning Showcase (Full vs Deaf)
    ac_path = Path("data/omni_instruct_2hz/omni_alm_audiocaps_s0007.pt")
    ac_samples = []
    if ac_path.exists():
        print("\n=== Unseen AudioCaps (s0007) Zero-ASR Captioning: SmolLM2-135M Phase 6 ===", flush=True)
        rob_tok = AutoTokenizer.from_pretrained("roberta-base")
        ac_recs = torch.load(ac_path, map_location="cpu", weights_only=False)
        if isinstance(ac_recs, dict):
            ac_recs = ac_recs.get("records", ac_recs.get("clips", []))
        for i in range(min(5, len(ac_recs))):
            r = ac_recs[i]
            gt_ids = [x for tick_ids in r.get("bpe_ids_B", []) for x in tick_ids]
            gt_txt = rob_tok.decode(gt_ids, skip_special_tokens=True).strip()
            gf = generate_asst(model, r["a_sub4"], stats, tok, "Describe the audio.", device, max_new=32, deaf=False)
            gd = generate_asst(model, r["a_sub4"], stats, tok, "Describe the audio.", device, max_new=32, deaf=True)
            ac_samples.append({"idx": i, "gt": gt_txt, "full": gf, "deaf": gd})
            print(f"  [AudioCaps #{i}]\n    GT  : {gt_txt!r}\n    FULL: {gf!r}\n    DEAF: {gd!r}", flush=True)

    out = {
        "ckpt": args.ckpt,
        "step": meta["step"],
        "vox_full": res_full,
        "vox_pmi": res_pmi,
        "vox_deaf": res_deaf,
        "vox_gen": vox_gen,
        "probe_post_sft": probe,
        "audiocaps_s0007": ac_samples,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
