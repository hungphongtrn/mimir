"""Interactive exploration of Mimir v9's structural superpowers vs. standard MLLMs.

Runs locally on RTX 3060 (100% frozen 49.73M v9_overclock_60m_mmap_15k/best.pt):
  Exp 1: 3x3 Cross-Modal Causal Synergy Matrix on 75 held-out sync (V+A+W) clips
         (every subset of {V, A, W} predicting V_{t+1}, A_{t+1}, W_t).
  Exp 2: Trimodal World-Consistency / Mismatch Detection (swap V, swap A, or swap W).
  Exp 3: CREMA-D 3-Way Causal Conflict (Swap Face V only vs Voice A only vs V+A together
         on identical neutral sentences).
  Exp 4: Mid-Clip Sensor Blackout & Instant Recovery (camera blackout / mic mute at ticks 10..15,
         measuring cross-modal prediction of the blacked-out modality + recovery at tick 16).
  Exp 5: Closed-Loop Continuous Imagination (roll forward V & A via 8-step Flow-Matching for 4 ticks
         vs. persistence/copy-last-frame baseline).
  Exp 6: Real-Time Streaming Bandwidth & Latency on RTX 3060 (ms per 0.5s real-world tick).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v9 import MimirV9Overclock, OverclockConfig, ROBERTA_EOT_ID
from train_v9_overclock import collate_overclock, flow_loss_tokens
from eval_v8_vs_v9_1200h import pack_v9_clip
from train_and_eval_v7 import fit_probe_head


@torch.no_grad()
def eval_subset_masking(
    model: MimirV9Overclock,
    sync_recs: List[dict],
    stats: dict,
    device: torch.device,
    keep_v: bool,
    keep_a: bool,
    keep_w_ctx: bool,
    batch_size: int = 16,
    flow_num_samples: int = 2,
    residual_v: bool = False,
    residual_v_std: float = 0.40,
) -> dict:
    """Evaluate V_{t+1}, A_{t+1}, and W_t prediction under arbitrary modality masking.
    If keep_w_ctx=False, past/current text input tokens (not <BOT>) are masked with mask_tokens[W].
    """
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed(0)

    sv = sa = sw = slm = 0.0
    nv = na = nw = nlm = 0
    for i in range(0, len(sync_recs), batch_size):
        b = collate_overclock(
            sync_recs[i : i + batch_size], stats,
            max_w_per_tick=model.cfg.max_w_per_tick,
            residual_v=residual_v, residual_v_std=residual_v_std,
        )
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

        w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
        if w_in_mask.any():
            feat_vecs[w_in_mask] = model.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)

        if not keep_v:
            is_masked = is_masked | (mod_type == CH_VISION)
        if not keep_a:
            is_masked = is_masked | (mod_type == CH_AUDIO)
        if not keep_w_ctx:
            is_masked = is_masked | w_in_mask

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok)
            if has_tgt_v.any():
                lv = flow_loss_tokens(model.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], flow_num_samples)
                c = int(has_tgt_v.sum().item())
                sv += float(lv.item()) * c
                nv += c
            if has_tgt_a.any():
                la = flow_loss_tokens(model.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], flow_num_samples)
                c = int(has_tgt_a.sum().item())
                sa += float(la.item()) * c
                na += c
            m_w = tgt_w_ids != -100
            if m_w.any():
                h_w = h[m_w]
                y_w = tgt_w_ids[m_w]
                cm = y_w != ROBERTA_EOT_ID
                if cm.any():
                    logits = model.decode_lm_logits(h_w[cm])
                    ce = F.cross_entropy(logits, y_w[cm], reduction="sum")
                    cc = int(cm.sum().item())
                    slm += float(ce.item())
                    nlm += cc
                    w_tgt = model.norm_tok_emb(y_w[cm]).to(h_w.dtype)
                    lw = flow_loss_tokens(model.next_heads[CH_TEXT], h_w[cm], w_tgt, flow_num_samples)
                    sw += float(lw.item()) * cc
                    nw += cc

    lm_c = slm / max(1, nlm)
    return {
        "flow_v": round(sv / max(1, nv), 4),
        "flow_a": round(sa / max(1, na), 4),
        "flow_w_c": round(sw / max(1, nw), 4),
        "ppl_c": round(math.exp(min(lm_c, 20.0)), 2),
    }


@torch.no_grad()
def exp2_trimodal_mismatch(
    model: MimirV9Overclock, sync_recs: List[dict], stats: dict, device: torch.device,
    residual_v: bool = False, residual_v_std: float = 0.40,
) -> dict:
    """For each clip i, compare true (V_i, A_i, W_i) against:
       - V_wrong (V_j, A_i, W_i)
       - A_wrong (V_i, A_j, W_i)
       - W_wrong (V_i, A_i, W_j)
    using total joint next-vector loss (flow_v + flow_a + lm_c).
    """
    n = len(sync_recs)

    def _clip_scores(rec: dict) -> dict:
        torch.manual_seed(7)
        if device.type == "cuda":
            torch.cuda.manual_seed(7)
        b = collate_overclock(
            [rec], stats, max_w_per_tick=model.cfg.max_w_per_tick,
            residual_v=residual_v, residual_v_std=residual_v_std,
        )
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
        w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
        if w_in_mask.any():
            feat_vecs[w_in_mask] = model.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok)
            lv = float(flow_loss_tokens(model.next_heads[CH_VISION], h[has_tgt_v], tgt_sensory[has_tgt_v], 2).item()) if has_tgt_v.any() else 0.0
            la = float(flow_loss_tokens(model.next_heads[CH_AUDIO], h[has_tgt_a], tgt_sensory[has_tgt_a], 2).item()) if has_tgt_a.any() else 0.0
            m_w = tgt_w_ids != -100
            logits = model.decode_lm_logits(h[m_w])
            lm = float(F.cross_entropy(logits, tgt_w_ids[m_w]).item()) if m_w.any() else 0.0
        return {"v": lv, "a": la, "lm": lm, "total": lv + la + 0.5 * lm}

    def _fit_len(t: torch.Tensor, T: int) -> torch.Tensor:
        if t.shape[0] >= T:
            return t[:T]
        return torch.cat([t, t[-1:].expand(T - t.shape[0], -1, -1)], dim=0)

    ok_v = ok_a = ok_w = 0
    ok_v_va_only = 0
    for i, r in enumerate(sync_recs):
        j = (i + 17) % n
        rj = sync_recs[j]
        T = int(r["num_ticks"])
        s_true = _clip_scores(r)

        r_v = dict(r); r_v["v_2x2"] = _fit_len(rj["v_2x2"], T)
        r_a = dict(r); r_a["a_sub4"] = _fit_len(rj["a_sub4"], T)
        r_w = dict(r)
        Tj = int(rj["num_ticks"])
        r_w["has_text"] = rj["has_text"][:T] if Tj >= T else torch.cat([rj["has_text"], torch.zeros(T - Tj, dtype=rj["has_text"].dtype)])
        r_w["bpe_ids"] = (rj["bpe_ids"][:T] if len(rj["bpe_ids"]) >= T else (rj["bpe_ids"] + [[] for _ in range(T - len(rj["bpe_ids"]))]))

        sv = _clip_scores(r_v)
        sa = _clip_scores(r_a)
        sw = _clip_scores(r_w)

        if s_true["total"] < sv["total"]:
            ok_v += 1
        if (s_true["v"] + s_true["a"]) < (sv["v"] + sv["a"]):
            ok_v_va_only += 1
        if s_true["total"] < sa["total"]:
            ok_a += 1
        if s_true["total"] < sw["total"]:
            ok_w += 1

    return {
        "n_clips": n,
        "detect_wrong_V_total": round(ok_v / n, 4),
        "detect_wrong_V_va_flow": round(ok_v_va_only / n, 4),
        "detect_wrong_A_total": round(ok_a / n, 4),
        "detect_wrong_W_total": round(ok_w / n, 4),
    }


def exp3_cremad_3way_conflict(model: MimirV9Overclock, stats: dict, tokenizer, device: torch.device) -> dict:
    """Swap Face (V only) vs Voice (A only) vs Both (V+A) on identical neutral CREMA-D sentences."""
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
    yt = np.array([va[j]["label"] for j in swap_j])

    @torch.no_grad()
    def _enc(r, v_ov=None, a_ov=None):
        rc = dict(r)
        rc["has_v"] = True
        rc["has_a"] = True
        if v_ov is not None:
            T = rc["v_2x2"].shape[0]
            rc["v_2x2"] = v_ov[:T] if v_ov.shape[0] >= T else torch.cat([v_ov, v_ov[-1:].expand(T - v_ov.shape[0], -1, -1)], dim=0)
        vecs, mods, slots, bots, masks, ticks = pack_v9_clip(model, rc, stats, tokenizer, device, max_ticks=16, a_override=a_ov)
        val = torch.ones_like(mods, dtype=torch.bool)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_packed(vecs, mods, slots, bots, masks, ticks, val)
        return h.float().mean(dim=1)[0].cpu()

    Xm_tr = torch.stack([_enc(r) for r in tr])
    Xm_va = torch.stack([_enc(r) for r in va])
    mlp_head, mu, sd, mm = fit_probe_head(Xm_tr, y_tr_t, Xm_va, y_va_t, 6, "mlp", device)

    def _eval_swap(X_sw: torch.Tensor) -> dict:
        with torch.no_grad():
            pc = mlp_head(((Xm_va - mu) / sd).to(device)).argmax(-1).cpu().numpy()
            ps = mlp_head(((X_sw - mu) / sd).to(device)).argmax(-1).cpu().numpy()
        return {
            "flip_to_target": round(float((ps == yt).mean()), 4),
            "retain_orig": round(float((ps == yo).mean()), 4),
            "any_change": round(float((ps != pc).mean()), 4),
        }

    X_sw_v = torch.stack([_enc(r, v_ov=va[swap_j[i]]["v_2x2"]) for i, r in enumerate(va)])
    X_sw_a = torch.stack([_enc(r, a_ov=va[swap_j[i]]["a_sub4"]) for i, r in enumerate(va)])
    X_sw_va = torch.stack([_enc(r, v_ov=va[swap_j[i]]["v_2x2"], a_ov=va[swap_j[i]]["a_sub4"]) for i, r in enumerate(va)])

    return {
        "clean_mlp_acc": round(mm["acc"], 4),
        "swap_V_face_only": _eval_swap(X_sw_v),
        "swap_A_voice_only": _eval_swap(X_sw_a),
        "swap_VA_both": _eval_swap(X_sw_va),
    }


@torch.no_grad()
def exp4_midclip_blackout(
    model: MimirV9Overclock, sync_recs: List[dict], stats: dict, device: torch.device,
    residual_v: bool = False, residual_v_std: float = 0.40,
) -> dict:
    """Black out Vision (or Audio) for 3 seconds (ticks 10..15) mid-clip, then restore at tick 16.
    Measure before (ticks 2..9), during blackout (ticks 10..15), and immediately after recovery (ticks 16..23).
    """
    long_recs = [r for r in sync_recs if int(r["num_ticks"]) >= 25]
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed(0)

    def _run(blackout_mod: int | None):
        buckets = {"pre_2_9": [], "during_10_15": [], "post_16_23": []}
        ppl_b = {"pre_2_9": [], "during_10_15": [], "post_16_23": []}
        b = collate_overclock(
            long_recs, stats, max_w_per_tick=model.cfg.max_w_per_tick,
            residual_v=residual_v, residual_v_std=residual_v_std,
        )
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

        w_in_mask = (mod_type == CH_TEXT) & (~is_bot) & valid_tok
        if w_in_mask.any():
            feat_vecs[w_in_mask] = model.norm_tok_emb(in_w_ids[w_in_mask]).to(feat_vecs.dtype)

        if blackout_mod is not None:
            blk = (mod_type == blackout_mod) & (tick_ids >= 10) & (tick_ids <= 15)
            is_masked = is_masked | blk

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok)
            for name, lo, hi in [("pre_2_9", 2, 9), ("during_10_15", 10, 15), ("post_16_23", 16, 23)]:
                tm = (tick_ids >= lo) & (tick_ids <= hi)
                mv = has_tgt_v & tm
                ma = has_tgt_a & tm
                mw = (tgt_w_ids != -100) & (tgt_w_ids != ROBERTA_EOT_ID) & tm
                lv = float(flow_loss_tokens(model.next_heads[CH_VISION], h[mv], tgt_sensory[mv], 2).item()) if mv.any() else 0.0
                la = float(flow_loss_tokens(model.next_heads[CH_AUDIO], h[ma], tgt_sensory[ma], 2).item()) if ma.any() else 0.0
                ce = float(F.cross_entropy(model.decode_lm_logits(h[mw]), tgt_w_ids[mw]).item()) if mw.any() else 0.0
                buckets[name] = {"flow_v": round(lv, 4), "flow_a": round(la, 4), "ppl_c": round(math.exp(min(ce, 20.0)), 2)}
        return buckets

    return {
        "n_clips": len(long_recs),
        "clean_no_blackout": _run(None),
        "camera_blackout_ticks_10_15": _run(CH_VISION),
        "mic_mute_ticks_10_15": _run(CH_AUDIO),
    }


@torch.no_grad()
def exp5_closed_loop_imagination(
    model: MimirV9Overclock,
    sync_recs: List[dict],
    stats: dict,
    tokenizer,
    device: torch.device,
    residual_v: bool = False,
    residual_v_std: float = 0.40,
) -> dict:
    """Given 10 ticks (5s) of real video+audio, roll forward 4 ticks (2s) of V and A
    closed-loop using Flow-Matching (feeding Mimir's own predicted V_hat, A_hat back in!).
    Compare cosine similarity to ground-truth future V/A against copy-last-frame baseline.
    """
    clips = [r for r in sync_recs if int(r["num_ticks"]) >= 16][:20]
    vm, vs = stats["v_mean"].to(device), stats["v_std"].to(device)
    am, as_ = stats["a_mean"].to(device), stats["a_std"].to(device)

    v_cos_pred = [[] for _ in range(4)]
    v_cos_copy = [[] for _ in range(4)]
    a_cos_pred = [[] for _ in range(4)]
    a_cos_copy = [[] for _ in range(4)]

    for r in clips:
        t0 = 10
        vecs, mods, slots, bots, masks, ticks = pack_v9_clip(model, r, stats, tokenizer, device, max_ticks=t0)
        v_gt = (r["v_2x2"][: t0 + 4].float().to(device) - vm) / vs
        a_gt = (r["a_sub4"][: t0 + 4].float().to(device) - am) / as_
        v_last = v_gt[t0 - 1]
        a_last = a_gt[t0 - 1]

        for step in range(4):
            cur_t = t0 + step
            val = torch.ones_like(mods, dtype=torch.bool)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h = model.forward_packed(vecs, mods, slots, bots, masks, ticks, val)[0]
                # Locate last tick's 4V and 4A positions
                prev_t = cur_t - 1
                v_pos = ((ticks[0] == prev_t) & (mods[0] == CH_VISION)).nonzero(as_tuple=False).squeeze(-1)
                a_pos = ((ticks[0] == prev_t) & (mods[0] == CH_AUDIO)).nonzero(as_tuple=False).squeeze(-1)
                v_pred = model.next_heads[CH_VISION].sample(h[v_pos], num_steps=8).float()  # [4, 768]
                v_hat = (vecs[0, v_pos].float() + residual_v_std * v_pred) if residual_v else v_pred
                a_hat = model.next_heads[CH_AUDIO].sample(h[a_pos], num_steps=8).float()   # [4, 768]

            v_cos_pred[step].append(float(F.cosine_similarity(v_hat, v_gt[cur_t], dim=-1).mean().item()))
            v_cos_copy[step].append(float(F.cosine_similarity(v_last, v_gt[cur_t], dim=-1).mean().item()))
            a_cos_pred[step].append(float(F.cosine_similarity(a_hat, a_gt[cur_t], dim=-1).mean().item()))
            a_cos_copy[step].append(float(F.cosine_similarity(a_last, a_gt[cur_t], dim=-1).mean().item()))

            # Feed imagined [v_hat, a_hat, <BOT>] back into Mimir!
            new_vecs = torch.cat([v_hat, a_hat, torch.zeros(1, 768, device=device)], dim=0).unsqueeze(0)
            new_mods = torch.tensor([[CH_VISION]*4 + [CH_AUDIO]*4 + [CH_TEXT]], dtype=torch.long, device=device)
            new_slots = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0]], dtype=torch.long, device=device)
            new_bots = torch.tensor([[False]*8 + [True]], dtype=torch.bool, device=device)
            new_masks = torch.zeros((1, 9), dtype=torch.bool, device=device)
            new_ticks = torch.full((1, 9), cur_t, dtype=torch.long, device=device)
            vecs = torch.cat([vecs, new_vecs], dim=1)
            mods = torch.cat([mods, new_mods], dim=1)
            slots = torch.cat([slots, new_slots], dim=1)
            bots = torch.cat([bots, new_bots], dim=1)
            masks = torch.cat([masks, new_masks], dim=1)
            ticks = torch.cat([ticks, new_ticks], dim=1)

    return {
        "n_clips": len(clips),
        "vision_cos_by_horizon_0.5s_to_2.0s": {
            "mimir_flow_imagination": [round(float(np.mean(x)), 4) for x in v_cos_pred],
            "copy_last_frame_baseline": [round(float(np.mean(x)), 4) for x in v_cos_copy],
        },
        "audio_cos_by_horizon_0.5s_to_2.0s": {
            "mimir_flow_imagination": [round(float(np.mean(x)), 4) for x in a_cos_pred],
            "copy_last_frame_baseline": [round(float(np.mean(x)), 4) for x in a_cos_copy],
        },
    }


@torch.no_grad()
def exp6_streaming_efficiency(model: MimirV9Overclock, sync_recs: List[dict], stats: dict, device: torch.device) -> dict:
    """Measure token compression & inference latency on consumer RTX 3060."""
    b = collate_overclock(sync_recs[:16], stats, max_w_per_tick=model.cfg.max_w_per_tick)
    avg_toks_per_24s = float(b["valid_tok"].sum(dim=1).float().mean().item())
    avg_ticks = float(b["tick_ids"].max(dim=1).values.float().mean().item()) + 1.0

    # Time single-clip full 24s forward pass (without KV-cache, worst-case upper bound!)
    b1 = collate_overclock(sync_recs[:1], stats, max_w_per_tick=model.cfg.max_w_per_tick)
    feat_vecs = b1["feat_vecs"].to(device)
    mod_type = b1["mod_type"].to(device)
    slot_ids = b1["slot_ids"].to(device)
    tick_ids = b1["tick_ids"].to(device)
    is_bot = b1["is_bot"].to(device)
    is_masked = b1["is_masked"].to(device)
    valid_tok = b1["valid_tok"].to(device)

    for _ in range(5):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.forward_packed(feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok)
    torch.cuda.synchronize()
    ms_per_24s_clip = (time.perf_counter() - t0) * 1000.0 / iters
    return {
        "avg_tokens_per_24s_trimodal_clip": round(avg_toks_per_24s, 1),
        "avg_tokens_per_0.5s_tick": round(avg_toks_per_24s / max(1.0, avg_ticks), 2),
        "rtx3060_full_24s_forward_ms": round(ms_per_24s_clip, 2),
        "realtime_speedup_factor": round(24000.0 / ms_per_24s_clip, 1),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/eval_1200h/v9_overclock_60m_mmap_15k/best.pt")
    ap.add_argument("--out", type=str, default="docs/results/eval_v9_trimodal_superpowers.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = torch.load("data/features_a100_mt/stats_mt.pt", map_location="cpu", weights_only=False)
    val_recs = torch.load("data/features_a100_mt/val_mt.pt", map_location="cpu", weights_only=False)
    sync_recs = [r for r in val_recs if r.get("v_2x2") is not None and r.get("a_sub4") is not None]
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    ckpt = Path(args.ckpt)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    residual_v = bool(ck.get("residual_v", False))
    residual_v_std = float(ck.get("residual_v_std", 0.40) or 0.40)
    model = MimirV9Overclock(OverclockConfig(**ck["cfg"])).to(device).eval()
    model.load_state_dict(ck["model"])
    print(f"Loaded {ckpt} (step={ck.get('step')}, {sum(p.numel() for p in model.parameters())/1e6:.2f}M, residual_v={residual_v}, std={residual_v_std:.4f}) | sync_recs={len(sync_recs)}")

    print("\n=== EXP 1: 3x3 CROSS-MODAL CAUSAL SYNERGY MATRIX (75 sync clips) ===")
    exp1 = {}
    for label, kv, ka, kw in [
        ("None (blind)", False, False, False),
        ("W_ctx only", False, False, True),
        ("V only", True, False, False),
        ("A only", False, True, False),
        ("V + W_ctx", True, False, True),
        ("A + W_ctx", False, True, True),
        ("V + A (no W_ctx)", True, True, False),
        ("V + A + W_ctx (FULL)", True, True, True),
    ]:
        r = eval_subset_masking(model, sync_recs, stats, device, kv, ka, kw, residual_v=residual_v, residual_v_std=residual_v_std)
        exp1[label] = r
        print(f"  {label:22s} | flow_v={r['flow_v']:.4f} | flow_a={r['flow_a']:.4f} | flow_w_c={r['flow_w_c']:.4f} | ppl_c={r['ppl_c']:6.2f}")

    print("\n=== EXP 2: TRIMODAL WORLD-CONSISTENCY MISMATCH DETECTION ===")
    exp2 = exp2_trimodal_mismatch(model, sync_recs, stats, device, residual_v=residual_v, residual_v_std=residual_v_std)
    print(f"  {exp2}")

    print("\n=== EXP 3: CREMA-D 3-WAY CAUSAL CONFLICT (FACE V vs VOICE A vs BOTH) ===")
    exp3 = exp3_cremad_3way_conflict(model, stats, tokenizer, device)
    print(f"  {exp3}")

    print("\n=== EXP 4: MID-CLIP SENSOR BLACKOUT & INSTANT RECOVERY (ticks 10..15) ===")
    exp4 = exp4_midclip_blackout(model, sync_recs, stats, device, residual_v=residual_v, residual_v_std=residual_v_std)
    for k, v in exp4.items():
        if isinstance(v, dict):
            print(f"  {k:28s}: {v}")

    print("\n=== EXP 5: CLOSED-LOOP CONTINUOUS IMAGINATION (4 ticks = 2.0s) ===")
    exp5 = exp5_closed_loop_imagination(model, sync_recs, stats, tokenizer, device, residual_v=residual_v, residual_v_std=residual_v_std)
    print(f"  {exp5}")

    print("\n=== EXP 6: STREAMING COMPRESSION & RTX 3060 LATENCY ===")
    exp6 = exp6_streaming_efficiency(model, sync_recs, stats, device)
    print(f"  {exp6}")

    out = {
        "exp1_3x3_synergy_matrix": exp1,
        "exp2_trimodal_mismatch": exp2,
        "exp3_cremad_3way_conflict": exp3,
        "exp4_midclip_blackout": exp4,
        "exp5_closed_loop_imagination": exp5,
        "exp6_streaming_efficiency": exp6,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
