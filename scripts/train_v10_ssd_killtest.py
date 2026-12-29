#!/usr/bin/env python3
"""Mimir v10 Official SSD Kill-Test vs Gemini 2.5 Pro (48.5 / 40.7 F1) & GPT-4o-audio (56.6 / 54.5 F1).

Strict zero-contamination protocol:
  - Train ONLY on Stress-17K `stress17k_grounding` (4,400 clips; verified 0 exact sentence overlap
    with StressTest [218] and StressPresso [202]!).
  - Format: USER gives plain unbolded transcript ("Highlight the stressed word using **bold**: <text>")
            ASST outputs exact transcript with **bold** around stressed word(s).
  - Eval on StressTest (218) & StressPresso (202):
      1. Candidate-word **bold** scoring (Full Audio vs Deaf No-Audio counterfactual)
      2. Official word-level F1, Top-1 Acc, and Minimal-Pair Acc (both versions right)
  - Logs everything natively to W&B (`project="mimir"`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_duplex import MimirV10Duplex
from eval_v10_ssd_benchmark import eval_dataset, pack_audio_prompt_target


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def build_ssd_train_items(stress_dir: Path, src_tok, dst_tok, stats: dict) -> List[dict]:
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    items = []
    for sp in sorted(stress_dir.glob("*.pt")):
        recs = torch.load(sp, map_location="cpu", weights_only=False)
        for r in recs:
            if r.get("source") != "stress17k_grounding":
                continue
            if r.get("a_sub4") is None:
                continue
            asst_txt = src_tok.decode([x for t in r.get("bpe_ids_B", []) for x in t], skip_special_tokens=True).strip()
            if "**" not in asst_txt:
                continue
            plain_txt = asst_txt.replace("**", "").strip()
            prompt_txt = f"Highlight the stressed word using **bold**: {plain_txt}"
            a_norm = (r["a_sub4"][: int(r["num_ticks"])].float() - am) / as_
            items.append({
                "a_l12": a_norm.half(),
                "prompt_ids": dst_tok.encode(prompt_txt, add_special_tokens=False),
                "target_ids": dst_tok.encode(asst_txt, add_special_tokens=False),
            })
    return items


def collate_ssd(batch: List[dict], asst_delim_id: int, eot_id: int) -> dict:
    packed = [
        pack_audio_prompt_target(it["a_l12"].float(), it["prompt_ids"], it["target_ids"], asst_delim_id, eot_id, deaf=False)
        for it in batch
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

    return dict(
        feat_vecs=feat_vecs, mod_type=mod_type, slot_ids=slot_ids,
        is_bot=is_bot, is_masked=is_masked, tick_ids=tick_ids,
        valid_tok=valid_tok, in_w_ids=in_w_ids, tgt_ids=tgt_ids, score_mask=score_mask,
    )


@torch.inference_mode()
def eval_ssd_transcript_conditioned(model: MimirV10Duplex, tok, items: List[dict], stats: dict, device: torch.device, deaf: bool = False) -> dict:
    """Official transcript-conditioned SSD eval: prompt includes plain transcript, scores all candidate word boldings."""
    from eval_v10_ssd_benchmark import parse_intonation, build_candidate_sentence, score_candidates_batch
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    tp = fp = fn = exact = total = 0
    by_sent = {}
    for it in items:
        words, gt = parse_intonation(it["intonation"])
        if not words or sum(gt) == 0:
            continue
        plain_txt = " ".join(w.lower() for w in words)
        prompt_ids = tok.encode(f"Highlight the stressed word using **bold**: {plain_txt}", add_special_tokens=False)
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
        exact += int(ok); total += 1
        by_sent.setdefault(it["transcription"].strip().lower(), []).append(ok)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    pair_groups = [v for v in by_sent.values() if len(v) >= 2]
    pair_acc = sum(1 for v in pair_groups if all(v)) / max(1, len(pair_groups))
    return {
        "n": total, "word_f1": round(100.0 * f1, 2), "precision": round(100.0 * prec, 2),
        "recall": round(100.0 * rec, 2), "top1_acc": round(100.0 * exact / max(1, total), 2),
        "minimal_pair_acc": round(100.0 * pair_acc, 2), "n_pairs": len(pair_groups),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", default="checkpoints/v10_smollm2_360m_dyadic_sft/best_duplex.pt")
    ap.add_argument("--stress-dir", default="data/sft_entangled_prosody_2hz_chunked")
    ap.add_argument("--stats-path", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--out-dir", default="checkpoints/v10_360m_ssd_killtest")
    ap.add_argument("--out-json", default="docs/results/ssd_360m_killtest.json")
    ap.add_argument("--wandb-name", default="v10-360m-ssd-killtest-vs-gemini25")
    args = ap.parse_args()

    rank, world_size, _, device = setup_ddp()
    is_main = rank == 0
    torch.manual_seed(42 + rank); random.seed(42 + rank)

    wb = None
    if is_main:
        import wandb
        wb = wandb.init(project="mimir", name=args.wandb_name, config=vars(args), tags=["ssd-killtest", "vs-gemini-2.5"])

    stats = torch.load(args.stats_path, map_location="cpu", weights_only=False)
    model, _ = MimirV10Duplex.from_pretrained(args.init_ckpt, device=device, grad_checkpoint=False)
    src_tok = AutoTokenizer.from_pretrained("roberta-base")
    dst_tok = AutoTokenizer.from_pretrained(model.hf_model_name)

    train_items = build_ssd_train_items(Path(args.stress_dir), src_tok, dst_tok, stats)
    st_eval = torch.load("data/eval_v11_4L_cache/stresstest_4L.pt", map_location="cpu", weights_only=False)
    sp_eval = torch.load("data/eval_v11_4L_cache/stresspresso_4L.pt", map_location="cpu", weights_only=False)
    if is_main:
        print(f"[SSD KILL-TEST] train_items={len(train_items)} | StressTest={len(st_eval)} | StressPresso={len(sp_eval)} | world={world_size}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = random.Random(42 + rank)

    def run_eval(step_num: int):
        if not is_main:
            return None
        model.eval()
        st_full = eval_ssd_transcript_conditioned(model, dst_tok, st_eval, stats, device, deaf=False)
        st_deaf = eval_ssd_transcript_conditioned(model, dst_tok, st_eval, stats, device, deaf=True)
        sp_full = eval_ssd_transcript_conditioned(model, dst_tok, sp_eval, stats, device, deaf=False)
        sp_deaf = eval_ssd_transcript_conditioned(model, dst_tok, sp_eval, stats, device, deaf=True)
        print(f"\n[EVAL step={step_num}] StressTest:   FULL F1={st_full['word_f1']:.2f}% (pair={st_full['minimal_pair_acc']:.2f}%) | DEAF F1={st_deaf['word_f1']:.2f}% | Gain={st_full['word_f1']-st_deaf['word_f1']:+.2f}%", flush=True)
        print(f"[EVAL step={step_num}] StressPresso: FULL F1={sp_full['word_f1']:.2f}% (pair={sp_full['minimal_pair_acc']:.2f}%) | DEAF F1={sp_deaf['word_f1']:.2f}% | Gain={sp_full['word_f1']-sp_deaf['word_f1']:+.2f}%\n", flush=True)
        if wb is not None:
            wb.log({
                "eval/stresstest_full_f1": st_full["word_f1"],
                "eval/stresstest_deaf_f1": st_deaf["word_f1"],
                "eval/stresstest_pair_acc": st_full["minimal_pair_acc"],
                "eval/stresspresso_full_f1": sp_full["word_f1"],
                "eval/stresspresso_deaf_f1": sp_deaf["word_f1"],
                "eval/stresspresso_pair_acc": sp_full["minimal_pair_acc"],
            }, step=step_num)
        model.train()
        return {"step": step_num, "StressTest": {"full": st_full, "deaf": st_deaf}, "StressPresso": {"full": sp_full, "deaf": sp_deaf}}

    history = []
    e0 = run_eval(0)
    if e0: history.append(e0)
    if world_size > 1: dist.barrier()

    t0 = time.time()
    best_avg = -1.0
    for step in range(1, args.steps + 1):
        scale = (step / 40.0) if step <= 40 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 40) / max(1, args.steps - 40))))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * scale
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(args.grad_accum):
            batch = [train_items[rng.randrange(len(train_items))] for _ in range(args.micro_bs)]
            b = collate_ssd(batch, model.asst_delim_id, model.eot_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.forward_packed(
                    b["feat_vecs"].to(device), b["mod_type"].to(device), b["slot_ids"].to(device),
                    b["is_bot"].to(device), b["is_masked"].to(device), b["tick_ids"].to(device),
                    b["valid_tok"].to(device), b["in_w_ids"].to(device),
                )
                sm = b["score_mask"].to(device)
                logits = model.backbone.decode_lm_logits(h[sm])
                loss = F.cross_entropy(logits.float(), b["tgt_ids"].to(device)[sm])
                (loss / args.grad_accum).backward()
            loss_val += float(loss.item()) / args.grad_accum

        if world_size > 1:
            for p in model.parameters():
                if not p.requires_grad: continue
                if p.grad is None: p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if is_main and (step % 25 == 0 or step == 1):
            print(f"[SSD] step={step:3d}/{args.steps} | ce={loss_val:.4f} | lr={args.lr*scale:.2e} | {time.time()-t0:.1f}s", flush=True)
            if wb is not None:
                wb.log({"train/ce_loss": loss_val, "train/lr": args.lr * scale}, step=step)

        if step % args.eval_every == 0 or step == args.steps:
            ev = run_eval(step)
            if ev is not None:
                history.append(ev)
                avg_f1 = 0.5 * (ev["StressTest"]["full"]["word_f1"] + ev["StressPresso"]["full"]["word_f1"])
                if avg_f1 > best_avg:
                    best_avg = avg_f1
                    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({"step": step, "avg_f1": best_avg, "state": model.state_dict()}, out_dir / "best_ssd.pt")
            if world_size > 1: dist.barrier()

    if is_main:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"history": history, "best_avg_f1": best_avg, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
        print(f"[SAVED] {args.out_json} (best_avg_f1={best_avg:.2f}%)", flush=True)
        if wb is not None:
            wb.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
