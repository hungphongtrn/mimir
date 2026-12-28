#!/usr/bin/env python3
"""Local RTX 3060 Showcase: Phase 6 Omni-Instruct Multimodal QA + Blind/Deaf Ablation.

Evaluates unseen held-out clips across all 4 sources:
  - FineVision (Image QA): Full Vision+Text vs Blind (Vision zeroed)
  - VoiceAssistant (Speech QA): Full Audio+Text vs Deaf (Audio zeroed)
  - AudioCaps (Audio Captioning): Full Audio+Text vs Deaf (Audio zeroed)
  - SmolTalk (Text QA): Pure text instruction following
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_duplex import MimirV10Duplex, ASST_DELIM_ID, ROBERTA_EOT_ID, TURN_NAMES


def build_tick_sensory(
    rec: dict,
    t: int,
    stats: dict,
    residual_v: bool,
    residual_v_std: float,
    ablate_v: bool = False,
    ablate_a: bool = False,
    device: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build [4V, 4A, <BOT>] tokens for tick t matching train_v10_duplex_sft.py."""
    v_mean = stats["v_mean"].float()
    v_std = stats["v_std"].float().clamp(min=1e-5)
    a_mean = stats["a_mean"].float()
    a_std = stats["a_std"].float().clamp(min=1e-5)

    v_raw = rec.get("v_2x2")
    a_raw = rec.get("a_sub4")
    has_v = (v_raw is not None) and (not ablate_v) and (v_raw.abs().sum() > 0)
    has_a = (a_raw is not None) and (not ablate_a) and (a_raw.abs().sum() > 0)

    if has_v and t < v_raw.shape[0]:
        vt = (v_raw[t].float() - v_mean) / v_std
        if residual_v and t > 0:
            vp = (v_raw[t - 1].float() - v_mean) / v_std
            vt = (vt - vp) / max(residual_v_std, 1e-4)
        v_mask = [False] * 4
    else:
        vt = torch.zeros(4, 768)
        v_mask = [True] * 4

    if has_a and t < a_raw.shape[0]:
        at = (a_raw[t].float() - a_mean) / a_std
        a_mask = [False] * 4
    else:
        at = torch.zeros(4, 768)
        a_mask = [True] * 4

    bot_v = torch.zeros(1, 768)
    vecs = torch.cat([vt, at, bot_v], dim=0).unsqueeze(0).to(device)
    mod = torch.tensor([[CH_VISION]*4 + [CH_AUDIO]*4 + [CH_TEXT]], device=device)
    slot = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0]], device=device)
    is_bot = torch.tensor([[False]*8 + [True]], device=device)
    masked = torch.tensor([v_mask + a_mask + [False]], device=device)
    tick = torch.full((1, 9), t, dtype=torch.long, device=device)
    return vecs, mod, slot, is_bot, masked, tick


@torch.no_grad()
def generate_omni_answer(
    model: MimirV10Duplex,
    rec: dict,
    stats: dict,
    meta: dict,
    tok,
    ablate_v: bool = False,
    ablate_a: bool = False,
    max_asst_tokens: int = 32,
    temperature: float = 0.0,
    device: torch.device = torch.device("cuda"),
) -> Tuple[str, List[str], float]:
    """Stream all ticks of `rec` through MimirV10Duplex and collect generated assistant text."""
    T = int(rec["num_ticks"])
    usr_bpe = rec.get("bpe_ids", [[] for _ in range(T)])
    turn_labels = rec.get("turn_labels")
    tl_list = turn_labels.tolist() if isinstance(turn_labels, torch.Tensor) else list(turn_labels or [3]*T)

    vecs = mod = slot = is_bot = masked = tick = None
    all_asst_toks: List[int] = []
    turn_preds: List[str] = []

    t0 = time.time()
    for t in range(T):
        sv, sm, ss, sb, smk, st = build_tick_sensory(
            rec, t, stats,
            residual_v=meta["residual_v"],
            residual_v_std=meta["residual_v_std"],
            ablate_v=ablate_v, ablate_a=ablate_a, device=device,
        )
        if vecs is None:
            vecs, mod, slot, is_bot, masked, tick = sv, sm, ss, sb, smk, st
        else:
            vecs = torch.cat([vecs, sv], dim=1)
            mod = torch.cat([mod, sm], dim=1)
            slot = torch.cat([slot, ss], dim=1)
            is_bot = torch.cat([is_bot, sb], dim=1)
            masked = torch.cat([masked, smk], dim=1)
            tick = torch.cat([tick, st], dim=1)

        u_toks = [int(x) for x in usr_bpe[t]] if t < len(usr_bpe) else []
        # Force generation on YIELD ticks to compare content cleanly, while still recording predicted turn
        res = model.step_duplex_tick(
            vecs, mod, slot, is_bot, masked, tick,
            current_tick=t,
            usr_toks=u_toks,
            mode="lm",
            max_asst_tokens=max_asst_tokens if tl_list[t] == 3 else 0,
            temperature=temperature,
            yield_threshold=0.0 if tl_list[t] == 3 else 2.0,
        )
        turn_preds.append(res["turn_name"])
        # Advance prefix with user tokens + generated assistant tokens
        cur_slot = 0
        max_w = model.cfg.max_w_per_tick
        for tid in u_toks[: max(0, max_w - 2)]:
            cur_slot += 1
            nv = model.backbone.norm_tok_emb(torch.tensor([[tid]], device=device))
            vecs = torch.cat([vecs, nv], dim=1)
            mod = torch.cat([mod, torch.tensor([[CH_TEXT]], device=device)], dim=1)
            slot = torch.cat([slot, torch.tensor([[cur_slot]], device=device)], dim=1)
            is_bot = torch.cat([is_bot, torch.tensor([[False]], device=device)], dim=1)
            masked = torch.cat([masked, torch.tensor([[False]], device=device)], dim=1)
            tick = torch.cat([tick, torch.tensor([[t]], device=device)], dim=1)

        gen = res["asst_tokens"]
        if gen and cur_slot + 1 <= max_w:
            cur_slot += 1
            av = model.backbone.norm_tok_emb(torch.tensor([[ASST_DELIM_ID]], device=device))
            vecs = torch.cat([vecs, av], dim=1)
            mod = torch.cat([mod, torch.tensor([[CH_TEXT]], device=device)], dim=1)
            slot = torch.cat([slot, torch.tensor([[cur_slot]], device=device)], dim=1)
            is_bot = torch.cat([is_bot, torch.tensor([[False]], device=device)], dim=1)
            masked = torch.cat([masked, torch.tensor([[False]], device=device)], dim=1)
            tick = torch.cat([tick, torch.tensor([[t]], device=device)], dim=1)
            for tid in gen:
                if cur_slot >= max_w:
                    break
                cur_slot += 1
                nv = model.backbone.norm_tok_emb(torch.tensor([[tid]], device=device))
                vecs = torch.cat([vecs, nv], dim=1)
                mod = torch.cat([mod, torch.tensor([[CH_TEXT]], device=device)], dim=1)
                slot = torch.cat([slot, torch.tensor([[cur_slot]], device=device)], dim=1)
                is_bot = torch.cat([is_bot, torch.tensor([[False]], device=device)], dim=1)
                masked = torch.cat([masked, torch.tensor([[False]], device=device)], dim=1)
                tick = torch.cat([tick, torch.tensor([[t]], device=device)], dim=1)
            all_asst_toks.extend(gen)

    dt_ms = (time.time() - t0) * 1000.0
    text = tok.decode(all_asst_toks, skip_special_tokens=True).strip()
    return text, turn_preds, dt_ms


def decode_field(tok, bpe_ticks) -> str:
    ids = [int(x) for tick in (bpe_ticks or []) for x in tick]
    return tok.decode(ids, skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v10_120m_phase6_omni_sft/duplex_step_006000.pt")
    ap.add_argument("--stats", default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--sft-dir", default="data/sft_omni_instruct_2hz")
    ap.add_argument("--n-per-source", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LOAD] {args.ckpt} on {device}")
    model, meta = MimirV10Duplex.from_pretrained(args.ckpt, device=device)
    model.eval()
    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained("roberta-base")

    # Pick held-out shards from val_shards.json (plus audiocaps s0007 which was NEVER in training!)
    val_json = Path(args.ckpt).parent / "val_shards.json"
    val_names = []
    if val_json.exists():
        vj = json.loads(val_json.read_text())
        val_names = [Path(p).name for p in vj.get("easy_turn_val", [])]
    print(f"[HELD-OUT VAL SHARDS] {val_names}")

    # Pick one held-out shard per source type
    sft_dir = Path(args.sft_dir)
    target_shards = [
        ("VLM (FineVision Image QA)", next((sft_dir / n for n in val_names if "finevision" in n), sft_dir / "omni_vlm_finevision_s0039.pt"), True, False),
        ("ALM (VoiceAssistant Speech QA)", next((sft_dir / n for n in val_names if "voiceassist" in n), sft_dir / "omni_alm_voiceassist_s0007.pt"), False, True),
        ("ALM (AudioCaps Unseen s0007)", sft_dir / "omni_alm_audiocaps_s0007.pt", False, True),
        ("SLM (SmolTalk Text QA)", next((sft_dir / n for n in val_names if "smoltalk" in n), sft_dir / "omni_slm_smoltalk_s0024.pt"), False, False),
    ]

    for label, sp, test_v_ablate, test_a_ablate in target_shards:
        if not sp.exists():
            print(f"[SKIP] {sp} not found")
            continue
        recs = torch.load(sp, map_location="cpu", weights_only=False)
        print(f"\n{'='*80}\n=== {label} | shard={sp.name} (n={len(recs)}) ===\n{'='*80}")
        shown = 0
        for r in recs:
            if shown >= args.n_per_source:
                break
            gt_q = decode_field(tok, r.get("bpe_ids"))
            gt_a = decode_field(tok, r.get("bpe_ids_B"))
            if len(gt_a) < 8:
                continue
            ans_full, turns_full, ms = generate_omni_answer(
                model, r, stats, meta, tok, temperature=args.temperature, device=device
            )
            print(f"\n[{shown+1}] T={r['num_ticks']} ticks | turns_pred={turns_full[:6]} | {ms:.0f} ms")
            print(f"  USER PROMPT : {gt_q[:180]}")
            print(f"  GROUND TRUTH: {gt_a[:220]}")
            print(f"  MIMIR FULL  : {ans_full[:220]}")
            if test_v_ablate or test_a_ablate:
                ans_abl, _, _ = generate_omni_answer(
                    model, r, stats, meta, tok,
                    ablate_v=test_v_ablate, ablate_a=test_a_ablate,
                    temperature=args.temperature, device=device,
                )
                tag = "BLIND (no V)" if test_v_ablate else "DEAF (no A) "
                print(f"  {tag}: {ans_abl[:220]}")
            shown += 1


if __name__ == "__main__":
    main()
