"""Ruthless scientific audit & qualitative insight suite for Mimir v9 (memmap 15k).

Runs locally on RTX 3060 (100% frozen backbone). Tests:
  1. Split val/ppl & content-only flow_w:
       - sync (Video+Audio+Text): WITH V+A vs. V+A MASKED (blind forecasting)
       - aw (LibriSpeech Audio+Text): WITH Audio vs. Audio MASKED (blind)
       - w (FineWeb-Edu Pure Text): true pure-LM PPL (zero sensory cues)
       - Content-only flow_w (excluding <EOT>) vs. all-token flow_w
  2. AV-Sync (delta = -4, -2, +2, +4): with text vs. sensory-only (text masked).
  3. Native 4V+4A+1W CREMA-D speaker-disjoint probe + Causal Audio-Swap.
  4. Qualitative insights:
       - A: Single-tick LM (greedy & temp=0.7) vs pure continuous FLOW on diverse clips.
       - B: Counterfactual Audio-Masking (same clip WITH audio vs. audio MASKED).
       - C: Multi-tick pure-text continuation (FineWeb-Edu, zero pretrained LLM).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import MimirV9Overclock, OverclockConfig, ROBERTA_EOT_ID, ROBERTA_PAD_ID
from train_v9_overclock import collate_overclock, flow_loss_tokens
from eval_v8_vs_v9_1200h import pack_v9_clip, eval_v9_av_sync
from train_and_eval_v7 import fit_probe_head


@torch.no_grad()
def eval_split_ppl_and_flow(
    model: MimirV9Overclock,
    recs: List[dict],
    stats: dict,
    device: torch.device,
    mask_sensory: bool = False,
    batch_size: int = 16,
    flow_num_samples: int = 2,
) -> dict:
    """Evaluate flow MSE (V, A, W_all, W_content) and PPL (content, all) on a subset of clips."""
    if not recs:
        return {"n_clips": 0}
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed(0)

    sum_v = sum_a = sum_w_all = sum_w_c = sum_lm_c = sum_lm_a = 0.0
    n_v = n_a = n_w_all = n_w_c = n_lm_c = n_lm_a = 0

    for i in range(0, len(recs), batch_size):
        b = collate_overclock(recs[i : i + batch_size], stats, max_w_per_tick=model.cfg.max_w_per_tick)
        feat_vecs = b["feat_vecs"].to(device)
        tgt_sensory = b["tgt_sensory"].to(device)
        mod_type = b["mod_type"].to(device)
        slot_ids = b["slot_ids"].to(device)
        tick_ids = b["tick_ids"].to(device)
        is_bot = b["is_bot"].to(device)
        is_masked = b["is_masked"].to(device)
        valid_tok = b["valid_tok"].to(device)
        has_tgt_v = b["has_tgt_v"].to(device)
        has_tgt_a = b["has_tgt_a"].to(device)
        in_w_ids = b["in_w_ids"].to(device)
        tgt_w_ids = b["tgt_w_ids"].to(device)

        if mask_sensory:
            is_masked = is_masked | (mod_type == CH_VISION) | (mod_type == CH_AUDIO)

        w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
        if w_in_mask.any():
            feat_vecs[w_in_mask] = model.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok)
            if has_tgt_v.any():
                lv = flow_loss_tokens(model.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], flow_num_samples)
                c = int(has_tgt_v.sum().item())
                sum_v += float(lv.item()) * c
                n_v += c
            if has_tgt_a.any():
                la = flow_loss_tokens(model.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], flow_num_samples)
                c = int(has_tgt_a.sum().item())
                sum_a += float(la.item()) * c
                n_a += c
            m_w = tgt_w_ids != -100
            if m_w.any():
                h_w = h[m_w]
                y_w = tgt_w_ids[m_w]
                w_tgt = model.norm_tok_emb(y_w).to(h_w.dtype)
                lw_all = flow_loss_tokens(model.next_heads[CH_TEXT], h_w, w_tgt, flow_num_samples)
                cw = int(m_w.sum().item())
                sum_w_all += float(lw_all.item()) * cw
                n_w_all += cw

                logits = model.decode_lm_logits(h_w)
                ce = F.cross_entropy(logits, y_w, reduction="none")
                sum_lm_a += float(ce.sum().item())
                n_lm_a += cw

                cm = y_w != ROBERTA_EOT_ID
                if cm.any():
                    cc = int(cm.sum().item())
                    sum_lm_c += float(ce[cm].sum().item())
                    n_lm_c += cc
                    lw_c = flow_loss_tokens(model.next_heads[CH_TEXT], h_w[cm], w_tgt[cm], flow_num_samples)
                    sum_w_c += float(lw_c.item()) * cc
                    n_w_c += cc

    lm_c = sum_lm_c / max(1, n_lm_c)
    lm_a = sum_lm_a / max(1, n_lm_a)
    return {
        "n_clips": len(recs),
        "n_content_toks": n_lm_c,
        "n_all_text_pos": n_lm_a,
        "flow_v": round(sum_v / max(1, n_v), 4) if n_v else None,
        "flow_a": round(sum_a / max(1, n_a), 4) if n_a else None,
        "flow_w_all": round(sum_w_all / max(1, n_w_all), 4) if n_w_all else None,
        "flow_w_content": round(sum_w_c / max(1, n_w_c), 4) if n_w_c else None,
        "lm_content": round(lm_c, 4),
        "ppl_content": round(math.exp(min(lm_c, 20.0)), 2),
        "ppl_all": round(math.exp(min(lm_a, 20.0)), 2),
    }


def eval_cremad_v9(v9_model: MimirV9Overclock, stats: dict, tokenizer, device: torch.device) -> dict:
    data = torch.load("data/cremad_mt_4v4a1w.pt", map_location="cpu", weights_only=False)
    tr, va = data["train"], data["val"]
    y_tr_t = torch.tensor([r["label"] for r in tr])
    y_va_t = torch.tensor([r["label"] for r in va])

    by_sent: Dict[str, List[int]] = {}
    for i, r in enumerate(va):
        by_sent.setdefault(r["sentence"], []).append(i)
    rng = np.random.default_rng(42)
    swap_j = [int(rng.choice([k for k in by_sent[r["sentence"]] if va[k]["label"] != r["label"]])) for r in va]
    yo = np.array([r["label"] for r in va])
    ya = np.array([va[j]["label"] for j in swap_j])

    @torch.no_grad()
    def _enc(r, a_ov=None):
        rc = dict(r)
        rc["has_v"] = True
        rc["has_a"] = True
        vecs, mods, slots, bots, masks, ticks = pack_v9_clip(v9_model, rc, stats, tokenizer, device, max_ticks=16, a_override=a_ov)
        val = torch.ones_like(mods, dtype=torch.bool)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = v9_model.forward_packed(vecs, mods, slots, bots, masks, ticks, val)
        return h.float().mean(dim=1)[0].cpu()

    Xm_tr = torch.stack([_enc(r) for r in tr])
    Xm_va = torch.stack([_enc(r) for r in va])
    _, _, _, lm = fit_probe_head(Xm_tr, y_tr_t, Xm_va, y_va_t, 6, "linear", device)
    mlp_head, mu, sd, mm = fit_probe_head(Xm_tr, y_tr_t, Xm_va, y_va_t, 6, "mlp", device)

    Xm_sw = torch.stack([_enc(r, va[swap_j[i]]["a_sub4"]) for i, r in enumerate(va)])
    with torch.no_grad():
        pc = mlp_head(((Xm_va - mu) / sd).to(device)).argmax(-1).cpu().numpy()
        ps = mlp_head(((Xm_sw - mu) / sd).to(device)).argmax(-1).cpu().numpy()

    return {
        "linear": lm,
        "mlp": mm,
        "causal_audio_swap": {
            "clean_acc": round(float((pc == yo).mean()), 4),
            "audio_flip_to_target": round(float((ps == ya).mean()), 4),
            "retain_orig_label": round(float((ps == yo).mean()), 4),
            "any_pred_change": round(float((ps != pc).mean()), 4),
        },
    }


@torch.no_grad()
def run_counterfactual_and_gen(model: MimirV9Overclock, val_recs: List[dict], stats: dict, tokenizer, device: torch.device) -> dict:
    # A & B: Pick diverse active-speech clips + test WITH sensory vs MASKED sensory
    chosen = []
    for want_src in ("shofo", "finevideo", "librispeech", "librispeech", "fineweb_edu", "fineweb_edu"):
        for r in val_recs:
            if r["clip_id"] in {c["clip_id"] for c in chosen}:
                continue
            if r.get("source") != want_src:
                continue
            bpe = r.get("bpe_ids") or []
            active = [ti for ti, ids in enumerate(bpe) if 4 <= ti < min(24, r["num_ticks"]) and len([x for x in ids if x not in (ROBERTA_PAD_ID, ROBERTA_EOT_ID)]) >= 3]
            if active:
                chosen.append({**r, "_t": active[len(active) // 2]})
                break

    single_tick = []
    for r in chosen:
        t = r["_t"]
        tt = r.get("tick_texts") or []
        prev_ctx = " ".join(s.strip() for s in tt[:t] if s.strip())[-140:]
        gt = tt[t].strip() if t < len(tt) else ""
        p_vecs, p_mod, p_slot, p_bot, p_mask, p_tick = pack_v9_clip(model, r, stats, tokenizer, device, max_ticks=t + 1, stop_before_text_at_tick=t)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lm_greedy = model.generate_tick_text(p_vecs, p_mod, p_slot, p_bot, p_mask, p_tick, current_tick=t, mode="lm", max_tokens=12, temperature=0.0)
            lm_sample = model.generate_tick_text(p_vecs, p_mod, p_slot, p_bot, p_mask, p_tick, current_tick=t, mode="lm", max_tokens=12, temperature=0.7)
            flow_ids = model.generate_tick_text(p_vecs, p_mod, p_slot, p_bot, p_mask, p_tick, current_tick=t, mode="flow", max_tokens=12, flow_steps=16)

            # Counterfactual: mask out current-tick V & A (and all V & A)
            p_mask_blind = p_mask | ((p_mod == CH_VISION) | (p_mod == CH_AUDIO))
            lm_blind = model.generate_tick_text(p_vecs, p_mod, p_slot, p_bot, p_mask_blind, p_tick, current_tick=t, mode="lm", max_tokens=12, temperature=0.0)

        ex = {
            "source": r.get("source"),
            "clip_id": r["clip_id"],
            "tick": t,
            "prev": prev_ctx,
            "gt": gt,
            "lm_greedy_with_sensory": tokenizer.decode(lm_greedy, skip_special_tokens=True).strip(),
            "lm_greedy_blind_no_sensory": tokenizer.decode(lm_blind, skip_special_tokens=True).strip(),
            "lm_temp07_with_sensory": tokenizer.decode(lm_sample, skip_special_tokens=True).strip(),
            "flow_16step_with_sensory": tokenizer.decode(flow_ids, skip_special_tokens=True).strip(),
        }
        single_tick.append(ex)
        print(f"\n  [{ex['source']}] {ex['clip_id']} @ tick {t}")
        print(f"    PREV        : ...{prev_ctx[-90:]}")
        print(f"    GT          : {gt!r}")
        print(f"    LM (sensory): {ex['lm_greedy_with_sensory']!r}   (temp=0.7: {ex['lm_temp07_with_sensory']!r})")
        print(f"    LM (BLIND!) : {ex['lm_greedy_blind_no_sensory']!r}")
        print(f"    FLOW (16st) : {ex['flow_16step_with_sensory']!r}")

    # C: Multi-tick pure-text autoregressive rollout (4 consecutive ticks = 2.0s of clock) on FineWeb-Edu
    fw_clips = [r for r in val_recs if r.get("source") == "fineweb_edu" and r["num_ticks"] >= 16][:3]
    rollouts = []
    for r in fw_clips:
        start_t = 6
        tt = r.get("tick_texts") or []
        prompt_txt = " ".join(s.strip() for s in tt[:start_t] if s.strip())
        gt_cont = " ".join(s.strip() for s in tt[start_t : start_t + 5] if s.strip())

        def _rollout(mode: str, temp: float = 0.7):
            p_vecs, p_mod, p_slot, p_bot, p_mask, p_tick = pack_v9_clip(model, r, stats, tokenizer, device, max_ticks=start_t + 1, stop_before_text_at_tick=start_t)
            gen_ticks = []
            for dt in range(5):
                cur_t = start_t + dt
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ids = model.generate_tick_text(p_vecs, p_mod, p_slot, p_bot, p_mask, p_tick, current_tick=cur_t, mode=mode, max_tokens=10, flow_steps=16, temperature=temp)
                gen_ticks.append(tokenizer.decode(ids, skip_special_tokens=True).strip())
                # Append generated tokens + next tick's masked sensory + <BOT>
                if ids:
                    ev = model.norm_tok_emb(torch.tensor([ids], device=device))
                    n_k = len(ids)
                    p_vecs = torch.cat([p_vecs, ev], dim=1)
                    p_mod = torch.cat([p_mod, torch.full((1, n_k), CH_TEXT, dtype=torch.long, device=device)], dim=1)
                    p_slot = torch.cat([p_slot, torch.arange(1, n_k + 1, dtype=torch.long, device=device).unsqueeze(0)], dim=1)
                    p_bot = torch.cat([p_bot, torch.zeros((1, n_k), dtype=torch.bool, device=device)], dim=1)
                    p_mask = torch.cat([p_mask, torch.zeros((1, n_k), dtype=torch.bool, device=device)], dim=1)
                    p_tick = torch.cat([p_tick, torch.full((1, n_k), cur_t, dtype=torch.long, device=device)], dim=1)
                if dt < 4:
                    nt = cur_t + 1
                    z = torch.zeros((1, 9, 768), device=device)
                    m_new = torch.tensor([[CH_VISION]*4 + [CH_AUDIO]*4 + [CH_TEXT]], dtype=torch.long, device=device)
                    s_new = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0]], dtype=torch.long, device=device)
                    b_new = torch.tensor([[False]*8 + [True]], dtype=torch.bool, device=device)
                    mk_new = torch.tensor([[True]*8 + [False]], dtype=torch.bool, device=device)
                    tk_new = torch.full((1, 9), nt, dtype=torch.long, device=device)
                    p_vecs = torch.cat([p_vecs, z], dim=1)
                    p_mod = torch.cat([p_mod, m_new], dim=1)
                    p_slot = torch.cat([p_slot, s_new], dim=1)
                    p_bot = torch.cat([p_bot, b_new], dim=1)
                    p_mask = torch.cat([p_mask, mk_new], dim=1)
                    p_tick = torch.cat([p_tick, tk_new], dim=1)
            return " ".join(x for x in gen_ticks if x)

        lm_r = _rollout("lm", temp=0.7)
        fl_r = _rollout("flow")
        rollouts.append({"clip_id": r["clip_id"], "prompt": prompt_txt[-160:], "gt_next_5ticks": gt_cont, "lm_rollout": lm_r, "flow_rollout": fl_r})
        print(f"\n  [FINEWEB 5-TICK ROLLOUT] {r['clip_id']}")
        print(f"    PROMPT : ...{prompt_txt[-120:]}")
        print(f"    GT     : {gt_cont!r}")
        print(f"    LM     : {lm_r!r}")
        print(f"    FLOW   : {fl_r!r}")

    return {"single_tick_counterfactual": single_tick, "fineweb_5tick_rollouts": rollouts}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = torch.load("data/features_a100_mt/stats_mt.pt", map_location="cpu", weights_only=False)
    val_recs = torch.load("data/features_a100_mt/val_mt.pt", map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    ckpt_path = Path("checkpoints/eval_1200h/v9_overclock_60m_mmap_15k/best.pt")
    if not ckpt_path.exists():
        ckpt_path = Path("checkpoints/eval_1200h/v9_overclock_60m_mmap_15k/final_ckpt.pt")
    print(f"=== Loading {ckpt_path} ===")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MimirV9Overclock(OverclockConfig(**ck["cfg"])).to(device).eval()
    model.load_state_dict(ck["model"])
    nparams = sum(p.numel() for p in model.parameters())
    print(f"  step={ck.get('step')} params={nparams/1e6:.2f}M")

    # Classify val_recs by modality
    sync_recs = [r for r in val_recs if r.get("v_2x2") is not None and r.get("a_sub4") is not None]
    aw_recs = [r for r in val_recs if r.get("v_2x2") is None and r.get("a_sub4") is not None]
    w_recs = [r for r in val_recs if r.get("v_2x2") is None and r.get("a_sub4") is None]
    print(f"  val_mt.pt breakdown: total={len(val_recs)} (sync={len(sync_recs)}, aw={len(aw_recs)}, w={len(w_recs)})")

    print("\n=== 1. SPLIT VAL/PPL & CONTENT-ONLY FLOW_W AUDIT ===")
    splits = {
        "all_with_sensory": eval_split_ppl_and_flow(model, val_recs, stats, device, mask_sensory=False),
        "all_BLIND_no_sensory": eval_split_ppl_and_flow(model, val_recs, stats, device, mask_sensory=True),
        "sync_with_VA": eval_split_ppl_and_flow(model, sync_recs, stats, device, mask_sensory=False),
        "sync_BLIND_no_VA": eval_split_ppl_and_flow(model, sync_recs, stats, device, mask_sensory=True),
        "aw_with_A": eval_split_ppl_and_flow(model, aw_recs, stats, device, mask_sensory=False),
        "aw_BLIND_no_A": eval_split_ppl_and_flow(model, aw_recs, stats, device, mask_sensory=True),
        "w_pure_text_FineWeb": eval_split_ppl_and_flow(model, w_recs, stats, device, mask_sensory=False),
    }
    for k, v in splits.items():
        print(f"  {k:24s} | n={v['n_clips']:3d} | ppl_c={v.get('ppl_content')} | ppl_all={v.get('ppl_all')} | flow_v={v.get('flow_v')} flow_a={v.get('flow_a')} flow_w(all/c)={v.get('flow_w_all')}/{v.get('flow_w_content')}")

    print("\n=== 2. AV-SYNC ===")
    av_sync = eval_v9_av_sync(model, val_recs, stats, tokenizer, device)
    print(f"  AV-Sync: {av_sync}")

    print("\n=== 3. CREMA-D NATIVE 4V+4A+1W + CAUSAL AUDIO-SWAP ===")
    cremad = eval_cremad_v9(model, stats, tokenizer, device)
    print(f"  CREMA-D: lin={cremad['linear']['acc']*100:.1f}% | mlp={cremad['mlp']['acc']*100:.1f}% | flip={cremad['causal_audio_swap']['audio_flip_to_target']*100:.1f}% | change={cremad['causal_audio_swap']['any_pred_change']*100:.1f}%")

    print("\n=== 4. COUNTERFACTUAL & QUALITATIVE GENERATIONS ===")
    qual = run_counterfactual_and_gen(model, val_recs, stats, tokenizer, device)

    out = {
        "ckpt": str(ckpt_path),
        "step": ck.get("step"),
        "n_params": nparams,
        "split_audit": splits,
        "av_sync": av_sync,
        "cremad": cremad,
        "qualitative": qual,
    }
    out_p = Path("docs/results/eval_v9_mmap_15k_audit.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved audit report -> {out_p}")


if __name__ == "__main__":
    main()
