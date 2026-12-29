#!/usr/bin/env python3
"""Mimir v11 Sensory Reverse-MoE Unified Evaluation + Task-Adaptive Layer-Routing Heatmap.

Evaluates a v11 checkpoint on all 4-band pyramid caches (data/eval_v11_4L_cache/):
  1. Prof. Provost IEMOCAP (4-class, 5-fold probe: Audio-Only, Full A+T, Deaf)
  2. Prof. Sisman ESD (5-class parallel English, 5-fold probe: Audio-Only, Deaf)
  3. slprl/StressTest & slprl/StressPresso (Full, Deaf, PMI, Minimal-Pair Both-Right)
  4. Logs per-task mean MoE gate activations (L3, L6, L9) and tanh(alpha) for paper Figure 1!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_duplex import MimirV10Duplex


def pack_4L_sequence(
    model: MimirV10Duplex,
    a_pyr4: torch.Tensor,  # [T, 4_layers(L3,L6,L9,L12), 4_slots, 768]
    stats: dict,
    user_ids: List[int],
    asst_ids: List[int],
    device: torch.device,
    use_audio: bool = True,
):
    am = stats["a_mean"].float()
    as_ = stats["a_std"].float().clamp(min=1e-5)
    T = int(a_pyr4.shape[0])
    a_l12 = (a_pyr4[:, 3, :, :].float() - am) / as_
    nv, na = model.backbone.n_v, model.backbone.n_a
    zero_v = torch.zeros(768)
    zero_pyr = torch.zeros(4, 768)

    vecs, pyrs, has_p, mods, slots, bots, masks, ticks, wids = [], [], [], [], [], [], [], [], []

    def add_s(t_idx: int, has_a: bool):
        for j in range(nv):
            vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
            mods.append(CH_VISION); slots.append(j); bots.append(False); masks.append(True); ticks.append(t_idx); wids.append(0)
        for j in range(na):
            ua = has_a and use_audio
            vecs.append(a_l12[t_idx, j] if ua else zero_v)
            pyrs.append(a_pyr4[t_idx, :, j, :].float() if ua else zero_pyr)
            has_p.append(ua)
            mods.append(CH_AUDIO); slots.append(nv + j); bots.append(False); masks.append(not ua); ticks.append(t_idx); wids.append(0)

    for t in range(T):
        add_s(t, has_a=True)
        vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
        mods.append(CH_TEXT); slots.append(0); bots.append(True); masks.append(False); ticks.append(t); wids.append(0)

    cur_t = T
    for i in range(0, len(user_ids), 12):
        ch = user_ids[i : i + 12]
        add_s(cur_t, has_a=False)
        vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
        mods.append(CH_TEXT); slots.append(0); bots.append(True); masks.append(False); ticks.append(cur_t); wids.append(0)
        for k, tid in enumerate(ch, start=1):
            vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
            mods.append(CH_TEXT); slots.append(k); bots.append(False); masks.append(False); ticks.append(cur_t); wids.append(int(tid))
        cur_t += 1

    pred_positions: List[int] = []
    if asst_ids is not None:
        b_chunks = [asst_ids[i : i + 11] for i in range(0, len(asst_ids), 11)] if asst_ids else [[]]
        for ch in b_chunks:
            add_s(cur_t, has_a=False)
            vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
            mods.append(CH_TEXT); slots.append(0); bots.append(True); masks.append(False); ticks.append(cur_t); wids.append(0)
            delim_pos = len(vecs)
            vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
            mods.append(CH_TEXT); slots.append(1); bots.append(False); masks.append(False); ticks.append(cur_t); wids.append(int(model.asst_delim_id))
            if not ch:
                pred_positions.append(delim_pos)
            else:
                for k, tid in enumerate(ch, start=2):
                    pred_positions.append(len(vecs) - 1)
                    vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
                    mods.append(CH_TEXT); slots.append(k); bots.append(False); masks.append(False); ticks.append(cur_t); wids.append(int(tid))
            cur_t += 1

    S = len(vecs)
    tensors = dict(
        feat_vecs=torch.stack(vecs).unsqueeze(0).to(device),
        mod_type=torch.tensor([mods], dtype=torch.long, device=device),
        slot_ids=torch.tensor([slots], dtype=torch.long, device=device),
        is_bot=torch.tensor([bots], dtype=torch.bool, device=device),
        is_masked=torch.tensor([masks], dtype=torch.bool, device=device),
        tick_ids=torch.tensor([ticks], dtype=torch.long, device=device),
        valid_tok=torch.ones((1, S), dtype=torch.bool, device=device),
        in_w_ids=torch.tensor([wids], dtype=torch.long, device=device),
        pyr_vecs=torch.stack(pyrs).unsqueeze(0).to(device),
        has_pyr=torch.tensor([has_p], dtype=torch.bool, device=device),
    )
    return tensors, pred_positions, bots


def probe_5fold(X: np.ndarray, y: np.ndarray) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, f1s = [], []
    for tr, va in skf.split(X, y):
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=500, C=0.1)
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        pr = clf.predict(sc.transform(X[va]))
        accs.append(accuracy_score(y[va], pr))
        f1s.append(f1_score(y[va], pr, average="macro"))
    return {"acc": round(100.0 * float(np.mean(accs)), 2), "macro_f1": round(100.0 * float(np.mean(f1s)), 2), "n": int(len(y))}


@torch.inference_mode()
def eval_ser_probe(name: str, items: List[dict], model, stats, tok, device) -> dict:
    res = {}
    gate_acc = []
    for mode, ua, ut in [("audio_only_zero_asr", True, False), ("full_audio_text", True, True), ("deaf_text_only", False, True)]:
        feats, ys = [], []
        for it in items:
            u_ids = tok.encode(it["text"], add_special_tokens=False)[:36] if (ut and it.get("text")) else []
            tensors, _, bots = pack_4L_sequence(model, it["a_pyr4"], stats, u_ids, None, device, use_audio=ua)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h, _ = model.forward_packed(**tensors)
            if mode == "audio_only_zero_asr" and "audio" in model.backbone.last_moe_stats:
                gate_acc.append(model.backbone.last_moe_stats["audio"]["gate_means"].cpu().numpy())
            bot_idx = [i for i, b in enumerate(bots) if b]
            h_pool = torch.cat([h[0, bot_idx].float().mean(dim=0), h[0, -1].float()], dim=-1).cpu().numpy()
            feats.append(h_pool)
            ys.append(it["label"])
        res[mode] = probe_5fold(np.stack(feats), np.asarray(ys))
        print(f"  [{name}] {mode:20s}: acc={res[mode]['acc']:.2f}% | macro_f1={res[mode]['macro_f1']:.2f}%", flush=True)
    if gate_acc:
        gm = np.mean(gate_acc, axis=0).tolist()
        res["mean_audio_gates_L3_L6_L9"] = [round(x, 4) for x in gm]
        print(f"  [{name}] MoE gates (L3, L6, L9) = {res['mean_audio_gates_L3_L6_L9']}", flush=True)
    return res


@torch.inference_mode()
def eval_stress_4L(name: str, items: List[dict], model, stats, tok, device) -> dict:
    full_ok = deaf_ok = pmi_ok = 0
    by_txt: Dict[str, List[Tuple[int, int, int]]] = {}
    gate_acc = []
    for it in items:
        opts = it["possible_answers"]
        lbl = it["label"]
        if len(opts) < 2:
            continue
        opts_str = "\n".join(f"{i+1}. {o}" for i, o in enumerate(opts))
        prompt = f"Out of the following answers, according to the speaker's stressed words, what is most likely the underlying intention of the speaker?\n{opts_str}"
        u_ids = tok.encode(prompt, add_special_tokens=False)
        f_sc, d_sc = [], []
        for oi, o in enumerate(opts):
            c_ids = tok.encode(str(o).strip(), add_special_tokens=False)
            for ua, arr in [(True, f_sc), (False, d_sc)]:
                tensors, pred_pos, _ = pack_4L_sequence(model, it["a_pyr4"], stats, u_ids, c_ids, device, use_audio=ua)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    h, _ = model.forward_packed(**tensors)
                    logits = model.backbone.decode_lm_logits(h[0, torch.tensor(pred_pos, device=device)])
                if ua and oi == 0 and "audio" in model.backbone.last_moe_stats:
                    gate_acc.append(model.backbone.last_moe_stats["audio"]["gate_means"].cpu().numpy())
                logp = F.log_softmax(logits.float(), dim=-1)
                tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
                arr.append(float(logp.gather(1, tgt.unsqueeze(1)).squeeze(1).mean().item()))
        fp, dp = int(np.argmax(f_sc)), int(np.argmax(d_sc))
        pp = int(np.argmax([f - d for f, d in zip(f_sc, d_sc)]))
        full_ok += int(fp == lbl); deaf_ok += int(dp == lbl); pmi_ok += int(pp == lbl)
        by_txt.setdefault(it["transcription"], []).append((lbl, fp, dp))
    pt = pfb = pdb = 0
    for vals in by_txt.values():
        if len(vals) >= 2 and len({v[0] for v in vals}) >= 2:
            pt += 1
            pfb += int(all(v[1] == v[0] for v in vals))
            pdb += int(all(v[2] == v[0] for v in vals))
    n = len(items)
    res = {
        "n": n,
        "full_acc": round(100.0 * full_ok / max(1, n), 2),
        "deaf_acc": round(100.0 * deaf_ok / max(1, n), 2),
        "pmi_acc": round(100.0 * pmi_ok / max(1, n), 2),
        "minimal_pairs_n": pt,
        "minimal_pair_full_both": round(100.0 * pfb / max(1, pt), 2) if pt else None,
        "minimal_pair_deaf_both": round(100.0 * pdb / max(1, pt), 2) if pt else None,
    }
    if gate_acc:
        res["mean_audio_gates_L3_L6_L9"] = [round(x, 4) for x in np.mean(gate_acc, axis=0).tolist()]
    print(
        f"  [{name}] Full={res['full_acc']}% | Deaf={res['deaf_acc']}% | PMI={res['pmi_acc']}% | "
        f"Pair-Both ({pt}): Full={res['minimal_pair_full_both']}% vs Deaf={res['minimal_pair_deaf_both']}% | "
        f"gates={res.get('mean_audio_gates_L3_L6_L9')}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stats", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--cache-dir", default="data/eval_v11_4L_cache")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    model, meta = MimirV10Duplex.from_pretrained(args.ckpt, device=device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model.hf_model_name)
    a_alpha = float(torch.tanh(model.backbone.audio_moe.alpha).item()) if model.use_reverse_moe else 0.0
    print(f"[V11 EVAL] {args.ckpt} ({model.hf_model_name}, step={meta.get('step')}, reverse_moe={model.use_reverse_moe}, audio_alpha={a_alpha:+.4f})", flush=True)

    cdir = Path(args.cache_dir)
    out = {"ckpt": args.ckpt, "step": meta.get("step"), "use_reverse_moe": model.use_reverse_moe, "audio_alpha": round(a_alpha, 4)}
    if (cdir / "provost_iemocap_4L.pt").exists():
        out["provost_iemocap_4L"] = eval_ser_probe("IEMOCAP-4L", torch.load(cdir / "provost_iemocap_4L.pt", map_location="cpu", weights_only=False), model, stats, tok, device)
    if (cdir / "sisman_esd_4L.pt").exists():
        out["sisman_esd_4L"] = eval_ser_probe("ESD-4L", torch.load(cdir / "sisman_esd_4L.pt", map_location="cpu", weights_only=False), model, stats, tok, device)
    if (cdir / "stresstest_4L.pt").exists():
        out["stresstest_4L"] = eval_stress_4L("StressTest-4L", torch.load(cdir / "stresstest_4L.pt", map_location="cpu", weights_only=False), model, stats, tok, device)
    if (cdir / "stresspresso_4L.pt").exists():
        out["stresspresso_4L"] = eval_stress_4L("StressPresso-4L", torch.load(cdir / "stresspresso_4L.pt", map_location="cpu", weights_only=False), model, stats, tok, device)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[SAVED] {args.out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
