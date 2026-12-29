"""Mimir v10 Full-Duplex 2 Hz Turn-Taking & Real-Time Response Wrapper.

Extends a pretrained `MimirV9Overclock` backbone with:
  1. A lightweight 4-class Turn-Control Head on each tick's `<BOT>` hidden state:
       0 = LISTEN          (user speaking / normal listening)
       1 = HOLD            (user paused mid-thought — do NOT interrupt)
       2 = BACKCHANNEL     (short acknowledgement: "uh-huh", "yeah", "right")
       3 = YIELD_TO_SPEAK  (user finished turn — begin/continue Assistant response)
  2. Dual-stream overclocked text inside the synchronized 2 Hz clock (zero sensory
     masking during Assistant turns!):
       Tick t: [4V_A | 4A_A | <BOT> | usr_1..usr_N | <ASST> | asst_1..asst_M] -> <EOT>
     using RoBERTa's unused BOS id (0) as the `<ASST>` delimiter token so frozen
     RoBERTa embeddings and tied LM decoding work with zero vocab surgery.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v3 import RMSNorm
from mimir.model_v9 import MimirV9Overclock, OverclockConfig, ROBERTA_BOS_ID, ROBERTA_EOT_ID
from mimir.model_v10_llm import MimirV10LLMBackbone

# RoBERTa <s> (id=0) never appears inside mid-tick BPE words, so it serves cleanly as <ASST>
ASST_DELIM_ID = ROBERTA_BOS_ID

TURN_LISTEN = 0
TURN_HOLD = 1
TURN_BACKCHANNEL = 2
TURN_YIELD = 3
TURN_NAMES = ("LISTEN", "HOLD", "BACKCHANNEL", "YIELD")
NUM_TURN_CLASSES = 4


class TurnControlHead(nn.Module):
    """Lightweight 4-class 2 Hz turn-taking classifier reading `<BOT>` hidden states."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        hidden = max(128, d_model // 2)
        self.net = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, NUM_TURN_CLASSES),
        )

    def forward(self, h_bot: torch.Tensor) -> torch.Tensor:
        return self.net(h_bot)


class MimirV10Duplex(nn.Module):
    """Pretrained MimirV9Overclock or MimirV10LLMBackbone + 4-class TurnControlHead."""

    def __init__(
        self,
        cfg: OverclockConfig,
        turn_dropout: float = 0.1,
        hf_model_name: Optional[str] = None,
        grad_checkpoint: bool = False,
        use_reverse_moe: bool = False,
        moe_l12_drop_p: float = 0.20,
    ):
        super().__init__()
        self.cfg = cfg
        self.hf_model_name = hf_model_name
        self.is_llm_backbone = bool(hf_model_name)
        self.use_reverse_moe = bool(use_reverse_moe)
        if self.is_llm_backbone:
            self.backbone = MimirV10LLMBackbone(
                hf_model_name=hf_model_name,
                n_v=cfg.n_v,
                n_a=cfg.n_a,
                latent_dim=cfg.latent_dim,
                flow_hidden_dim=cfg.flow_hidden_dim,
                flow_layers=cfg.flow_layers,
                max_w_per_tick=cfg.max_w_per_tick,
                dropout=cfg.dropout,
                grad_checkpoint=grad_checkpoint,
                use_reverse_moe=self.use_reverse_moe,
                moe_l12_drop_p=moe_l12_drop_p,
            )
            # SmolLM2 / ChatML native special tokens: <|im_start|>=1, <|im_end|>=2
            self.asst_delim_id = 1
            self.eot_id = 2
            d_model = int(self.backbone.d_model)
        else:
            self.backbone = MimirV9Overclock(cfg)
            self.asst_delim_id = ASST_DELIM_ID
            self.eot_id = ROBERTA_EOT_ID
            d_model = cfg.d_model
        self.turn_head = TurnControlHead(d_model, dropout=turn_dropout)

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path,
        device: torch.device | str = "cpu",
        turn_dropout: float = 0.1,
        grad_checkpoint: bool = False,
        use_reverse_moe: Optional[bool] = None,
        moe_l12_drop_p: float = 0.20,
    ) -> Tuple["MimirV10Duplex", dict]:
        """Load a pretrained v9/v10 checkpoint (from-scratch or HF LLM backbone) or duplex/v11 SFT checkpoint."""
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_cfg = ck.get("cfg") or {}
        hf_name = ck.get("hf_backbone") or ck.get("hf_model_name") or raw_cfg.get("hf_model_name")
        ckpt_has_moe = bool(ck.get("use_reverse_moe", False))
        eff_moe = ckpt_has_moe if use_reverse_moe is None else bool(use_reverse_moe)
        valid_fields = {f.name for f in fields(OverclockConfig)}
        cfg_kwargs = {k: v for k, v in raw_cfg.items() if k in valid_fields}
        if hf_name and "flow_hidden_dim" not in cfg_kwargs:
            cfg_kwargs["flow_hidden_dim"] = 640
        cfg = OverclockConfig(**cfg_kwargs)
        model = cls(
            cfg,
            turn_dropout=turn_dropout,
            hf_model_name=hf_name,
            grad_checkpoint=grad_checkpoint,
            use_reverse_moe=eff_moe,
            moe_l12_drop_p=moe_l12_drop_p,
        ).to(device)
        strict_load = False if eff_moe else True
        if "duplex_model" in ck:
            model.load_state_dict(ck["duplex_model"], strict=strict_load)
        elif "model" in ck:
            model.backbone.load_state_dict(ck["model"], strict=strict_load)
        else:
            raise KeyError(f"Checkpoint {ckpt_path} has neither 'duplex_model' nor 'model' key")
        meta = {
            "residual_v": bool(ck.get("residual_v", False)),
            "residual_v_std": float(ck.get("residual_v_std", 0.44121) or 0.44121),
            "step": int(ck.get("step", 0)),
            "hf_backbone": hf_name,
            "use_reverse_moe": eff_moe,
        }
        return model, meta

    def forward_packed(
        self,
        feat_vecs: torch.Tensor,
        mod_type: torch.Tensor,
        slot_ids: torch.Tensor,
        is_bot: torch.Tensor,
        is_masked: torch.Tensor,
        tick_ids: torch.Tensor,
        valid_tok: torch.Tensor,
        in_w_ids: Optional[torch.Tensor] = None,
        pyr_vecs: Optional[torch.Tensor] = None,
        has_pyr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run shared backbone and compute 4-class turn logits on `<BOT>` positions.

        Returns:
          h: [B, S, d_model]
          turn_logits: [N_bot, 4] (indexed by `is_bot & valid_tok`)
        """
        if self.is_llm_backbone:
            if in_w_ids is None:
                in_w_ids = torch.zeros_like(mod_type)
            h = self.backbone.forward_packed(
                feat_vecs,
                mod_type,
                slot_ids,
                is_bot,
                is_masked,
                tick_ids,
                valid_tok,
                in_w_ids=in_w_ids,
                pyr_vecs=pyr_vecs,
                has_pyr=has_pyr,
            )
        else:
            h = self.backbone.forward_packed(
                feat_vecs, mod_type, slot_ids, is_bot, is_masked, tick_ids, valid_tok
            )
        bot_mask = is_bot & valid_tok
        turn_logits = self.turn_head(h[bot_mask]) if bot_mask.any() else h.new_zeros((0, NUM_TURN_CLASSES))
        return h, turn_logits

    @torch.no_grad()
    def step_duplex_tick(
        self,
        prefix_vecs: torch.Tensor,
        prefix_mod: torch.Tensor,
        prefix_slot: torch.Tensor,
        prefix_is_bot: torch.Tensor,
        prefix_masked: torch.Tensor,
        prefix_tick: torch.Tensor,
        current_tick: int,
        usr_toks: Optional[List[int]] = None,
        mode: str = "lm",
        max_asst_tokens: int = 8,
        temperature: float = 0.7,
        yield_threshold: float = 0.5,
        prefix_w_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Single 0.5s live full-duplex step:
          1. Evaluate 4-class Turn-Control probabilities on `<BOT>`.
          2. Append any observed user words `usr_toks` for this tick.
          3. If Turn-Control predicts BACKCHANNEL or YIELD (or prob >= yield_threshold),
             inject `<ASST>` delimiter and autoregressively generate Assistant tokens
             within the same 0.5s tick without masking Vision or Audio.
        """
        device = prefix_vecs.device
        vecs = prefix_vecs.clone()
        mod = prefix_mod.clone()
        slot = prefix_slot.clone()
        is_bot = prefix_is_bot.clone()
        masked = prefix_masked.clone()
        tick = prefix_tick.clone()
        w_ids = prefix_w_ids.clone() if prefix_w_ids is not None else torch.zeros_like(mod)

        def _run_backbone():
            valid = torch.ones_like(mod, dtype=torch.bool)
            if self.is_llm_backbone:
                return self.backbone.forward_packed(vecs, mod, slot, is_bot, masked, tick, valid, in_w_ids=w_ids)
            return self.backbone.forward_packed(vecs, mod, slot, is_bot, masked, tick, valid)

        def _append_tok(tid: int, s_idx: int):
            nonlocal vecs, mod, slot, is_bot, masked, tick, w_ids
            if self.is_llm_backbone:
                nv = torch.zeros((1, 1, vecs.shape[-1]), device=device, dtype=vecs.dtype)
            else:
                nv = self.backbone.norm_tok_emb(torch.tensor([[int(tid)]], device=device))
            vecs = torch.cat([vecs, nv], dim=1)
            mod = torch.cat([mod, torch.tensor([[CH_TEXT]], device=device)], dim=1)
            slot = torch.cat([slot, torch.tensor([[s_idx]], device=device)], dim=1)
            is_bot = torch.cat([is_bot, torch.tensor([[False]], device=device)], dim=1)
            masked = torch.cat([masked, torch.tensor([[False]], device=device)], dim=1)
            tick = torch.cat([tick, torch.tensor([[current_tick]], device=device)], dim=1)
            w_ids = torch.cat([w_ids, torch.tensor([[int(tid)]], device=device)], dim=1)

        h = _run_backbone()
        turn_probs = F.softmax(self.turn_head(h[:, -1, :])[0].float(), dim=-1)
        turn_pred = int(turn_probs.argmax().item())

        # Append observed user tokens in this tick (slot 1..N)
        cur_slot = 0
        max_w = self.cfg.max_w_per_tick
        if usr_toks:
            for tid in usr_toks[: max(0, max_w - 2)]:
                cur_slot += 1
                _append_tok(int(tid), cur_slot)

        should_speak = (
            turn_pred in (TURN_BACKCHANNEL, TURN_YIELD)
            or float(turn_probs[TURN_YIELD].item() + turn_probs[TURN_BACKCHANNEL].item()) >= yield_threshold
        )
        asst_tokens: List[int] = []
        if should_speak and cur_slot + 1 <= max_w:
            # Inject <ASST> delimiter and overclock Assistant response tokens
            cur_slot += 1
            _append_tok(self.asst_delim_id, cur_slot)

            budget = min(max_asst_tokens, max_w - cur_slot)
            for _ in range(budget):
                h = _run_backbone()
                h_last = h[:, -1, :]
                if mode == "flow" and not self.is_llm_backbone:
                    pred_vec = self.backbone.next_heads[CH_TEXT].sample(h_last, num_steps=8)
                    tok_id = int(self.backbone.nearest_roberta_tokens(pred_vec).item())
                else:
                    logits = self.backbone.decode_lm_logits(h_last)[0]
                    if temperature <= 0.0:
                        tok_id = int(logits.argmax().item())
                    else:
                        tok_id = int(torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).item())
                if tok_id == self.eot_id:
                    break
                asst_tokens.append(tok_id)
                cur_slot += 1
                _append_tok(tok_id, cur_slot)

        return {
            "turn_pred": turn_pred,
            "turn_name": TURN_NAMES[turn_pred],
            "turn_probs": [round(float(x), 4) for x in turn_probs.tolist()],
            "asst_tokens": asst_tokens,
            "state": (vecs, mod, slot, is_bot, masked, tick, w_ids),
        }


def _extract_turn_labels(rec: dict, T: int) -> torch.Tensor:
    """Extract per-tick turn labels [T] long in {0..3} or -100 if unlabeled."""
    for key in ("turn_labels", "turn_label", "labels"):
        if key in rec and rec[key] is not None:
            raw = rec[key]
            t = torch.as_tensor(raw, dtype=torch.long)
            if t.ndim == 0:
                out = torch.full((T,), -100, dtype=torch.long)
                out[-1] = int(t.item())
                return out
            if t.shape[0] >= T:
                return t[:T].clone()
            out = torch.full((T,), -100, dtype=torch.long)
            out[: t.shape[0]] = t
            return out
    return torch.full((T,), -100, dtype=torch.long)


def _extract_asst_bpe(rec: dict, T: int, asst_delim_id: int = ASST_DELIM_ID) -> Tuple[List[List[int]], torch.Tensor]:
    """Extract Speaker B / Assistant overclocked BPE tokens if present (Seamless-interaction)."""
    bpe_b = rec.get("bpe_ids_B") if rec.get("bpe_ids_B") is not None else rec.get("bpe_ids_b")
    ht_b = rec.get("has_text_B") if rec.get("has_text_B") is not None else rec.get("has_text_b")
    if bpe_b is None:
        return [[] for _ in range(T)], torch.zeros(T, dtype=torch.bool)
    ht_t = (
        torch.as_tensor(ht_b[:T], dtype=torch.bool)
        if ht_b is not None
        else torch.tensor([len(bpe_b[t]) > 0 if t < len(bpe_b) else False for t in range(T)], dtype=torch.bool)
    )
    out = []
    for t in range(T):
        if t < len(bpe_b) and bool(ht_t[t]):
            out.append([int(x) for x in bpe_b[t] if int(x) != asst_delim_id])
        else:
            out.append([])
    return out, ht_t


def collate_duplex(
    recs: List[dict],
    stats: dict,
    max_ticks: int = 48,
    max_w_per_tick: int = 12,
    max_seq_len: int = 768,
    residual_v: bool = True,
    residual_v_std: float = 0.44121,
    asst_delim_id: int = ASST_DELIM_ID,
    eot_id: int = ROBERTA_EOT_ID,
) -> dict:
    """Pack full-duplex sequences with 4V + 4A + dual-stream (<USR> + <ASST>) overclocked text
    and per-tick 4-class turn-control labels aligned to `<BOT>` tokens.
    """
    vm, vs = stats["v_mean"], stats["v_std"]
    am, as_ = stats["a_mean"], stats["a_std"]

    clips_meta = []
    max_s = 1
    for r in recs:
        T = min(int(r["num_ticks"]), max_ticks)
        has_v = r.get("v_2x2") is not None
        has_a = r.get("a_sub4") is not None
        ht_raw = r.get("has_text")
        bpe = r.get("bpe_ids", [])
        ht = (
            torch.as_tensor(ht_raw[:T], dtype=torch.bool)
            if ht_raw is not None
            else torch.tensor([len(bpe[t]) > 0 if t < len(bpe) else False for t in range(T)], dtype=torch.bool)
        )
        bpe_b, _ = _extract_asst_bpe(r, T, asst_delim_id=asst_delim_id)
        t_labels = _extract_turn_labels(r, T)

        v_norm = ((r["v_2x2"][:T].float() - vm) / vs) if has_v else None
        a_norm = ((r["a_sub4"][:T].float() - am) / as_) if has_a else None
        v_pyr = r.get("v_pyr4")[:T].float() if r.get("v_pyr4") is not None else None
        a_pyr = r.get("a_pyr4")[:T].float() if r.get("a_pyr4") is not None else None

        tick_toks: List[List[int]] = []
        tick_is_asst_tgt: List[List[bool]] = []
        s_len = 0
        used_T = 0
        for t in range(T):
            u_toks = [int(x) for x in bpe[t] if int(x) != asst_delim_id] if (t < len(bpe) and bool(ht[t])) else []
            b_toks = bpe_b[t]
            if b_toks:
                # Reserve room for <ASST> + assistant tokens while staying within max_w_per_tick
                max_u = max(0, max_w_per_tick - 1 - min(len(b_toks), max_w_per_tick // 2))
                u_toks = u_toks[:max_u]
                b_toks = b_toks[: max(1, max_w_per_tick - 1 - len(u_toks))]
                combined = u_toks + [asst_delim_id] + b_toks
                # Targets aligned to [<BOT>, u_1..u_N, <ASST>, b_1..b_M] -> [u_1..u_N, <ASST>, b_1..b_M, <EOT>]
                asst_flags = [False] * len(u_toks) + [True] * (1 + len(b_toks) + 1)
            else:
                u_toks = u_toks[:max_w_per_tick]
                combined = u_toks
                asst_flags = [False] * (len(u_toks) + 1)

            need = 8 + 1 + len(combined)
            if s_len + need > max_seq_len and used_T > 0:
                break
            tick_toks.append(combined)
            tick_is_asst_tgt.append(asst_flags)
            s_len += need
            used_T += 1

        clips_meta.append((used_T, has_v, has_a, v_norm, a_norm, v_pyr, a_pyr, tick_toks, tick_is_asst_tgt, t_labels[:used_T]))
        if s_len > max_s:
            max_s = s_len

    B = len(recs)
    S = max_s
    any_pyr = any((m[5] is not None or m[6] is not None) for m in clips_meta)
    pyr_vecs = torch.zeros(B, S, 4, 768) if any_pyr else None
    has_pyr = torch.zeros(B, S, dtype=torch.bool) if any_pyr else None
    tgt_pyr_a = torch.zeros(B, S, 2, 768) if any_pyr else None
    has_tgt_pyr_a = torch.zeros(B, S, dtype=torch.bool) if any_pyr else None
    feat_vecs = torch.zeros(B, S, 768)
    tgt_sensory = torch.zeros(B, S, 768)
    mod_type = torch.zeros(B, S, dtype=torch.long)
    slot_ids = torch.zeros(B, S, dtype=torch.long)
    tick_ids = torch.zeros(B, S, dtype=torch.long)
    is_bot = torch.zeros(B, S, dtype=torch.bool)
    is_masked = torch.zeros(B, S, dtype=torch.bool)
    valid_tok = torch.zeros(B, S, dtype=torch.bool)

    has_tgt_v = torch.zeros(B, S, dtype=torch.bool)
    has_tgt_a = torch.zeros(B, S, dtype=torch.bool)
    in_w_ids = torch.zeros(B, S, dtype=torch.long)
    tgt_w_ids = torch.full((B, S), -100, dtype=torch.long)
    tgt_is_asst = torch.zeros(B, S, dtype=torch.bool)
    turn_targets = torch.full((B, S), -100, dtype=torch.long)

    for bi, (used_T, has_v, has_a, v_norm, a_norm, v_pyr, a_pyr, tick_toks, tick_asst, t_labels) in enumerate(clips_meta):
        pos = 0
        for t in range(used_T):
            # 4 Vision slots
            if has_v:
                feat_vecs[bi, pos : pos + 4] = v_norm[t]
                if v_pyr is not None and pyr_vecs is not None:
                    # v_pyr[t]: [4_layers, 4_slots, 768] -> [4_slots, 4_layers, 768]
                    pyr_vecs[bi, pos : pos + 4] = v_pyr[t].transpose(0, 1)
                    has_pyr[bi, pos : pos + 4] = True
                if t + 1 < used_T:
                    if residual_v:
                        tgt_sensory[bi, pos : pos + 4] = (v_norm[t + 1] - v_norm[t]) / residual_v_std
                    else:
                        tgt_sensory[bi, pos : pos + 4] = v_norm[t + 1]
                    has_tgt_v[bi, pos : pos + 4] = True
            else:
                is_masked[bi, pos : pos + 4] = True
            mod_type[bi, pos : pos + 4] = CH_VISION
            slot_ids[bi, pos : pos + 4] = torch.arange(4)
            tick_ids[bi, pos : pos + 4] = t
            valid_tok[bi, pos : pos + 4] = True
            pos += 4

            # 4 Audio slots
            if has_a:
                feat_vecs[bi, pos : pos + 4] = a_norm[t]
                if a_pyr is not None and pyr_vecs is not None:
                    # a_pyr[t]: [4_layers, 4_slots, 768] -> [4_slots, 4_layers, 768]
                    pyr_vecs[bi, pos : pos + 4] = a_pyr[t].transpose(0, 1)
                    has_pyr[bi, pos : pos + 4] = True
                    # Next-tick L3(t+1) and L6(t+1) standardized targets for Prosodic Flow
                    if t + 1 < used_T and tgt_pyr_a is not None:
                        nxt_l36 = a_pyr[t + 1, :2, :, :].transpose(0, 1)  # [4_slots, 2_layers(L3,L6), 768]
                        # Only supervise real audio ticks (non-zero padded ticks)
                        if nxt_l36.abs().sum() > 1e-3:
                            mu = nxt_l36.mean(dim=-1, keepdim=True)
                            sd = nxt_l36.std(dim=-1, keepdim=True).clamp(min=1e-4)
                            tgt_pyr_a[bi, pos : pos + 4] = (nxt_l36 - mu) / sd
                            has_tgt_pyr_a[bi, pos : pos + 4] = True
                if t + 1 < used_T:
                    tgt_sensory[bi, pos : pos + 4] = a_norm[t + 1]
                    has_tgt_a[bi, pos : pos + 4] = True
            else:
                is_masked[bi, pos : pos + 4] = True
            mod_type[bi, pos : pos + 4] = CH_AUDIO
            slot_ids[bi, pos : pos + 4] = torch.arange(4, 8)
            tick_ids[bi, pos : pos + 4] = t
            valid_tok[bi, pos : pos + 4] = True
            pos += 4

            # Overclocked dual-stream text slots: [<BOT>, u_1..u_N, (<ASST>, b_1..b_M)]
            toks = tick_toks[t]
            n_w = len(toks)
            n_slots = 1 + n_w
            mod_type[bi, pos : pos + n_slots] = CH_TEXT
            slot_ids[bi, pos : pos + n_slots] = torch.arange(n_slots)
            tick_ids[bi, pos : pos + n_slots] = t
            valid_tok[bi, pos : pos + n_slots] = True
            is_bot[bi, pos] = True
            lbl = int(t_labels[t].item())
            if 0 <= lbl < NUM_TURN_CLASSES:
                turn_targets[bi, pos] = lbl
            if n_w > 0:
                in_w_ids[bi, pos + 1 : pos + n_slots] = torch.tensor(toks, dtype=torch.long)
            tgt_list = toks + [eot_id]
            tgt_w_ids[bi, pos : pos + n_slots] = torch.tensor(tgt_list, dtype=torch.long)
            tgt_is_asst[bi, pos : pos + n_slots] = torch.tensor(tick_asst[t], dtype=torch.bool)
            pos += n_slots

    return {
        "feat_vecs": feat_vecs,
        "tgt_sensory": tgt_sensory,
        "mod_type": mod_type,
        "slot_ids": slot_ids,
        "tick_ids": tick_ids,
        "is_bot": is_bot,
        "is_masked": is_masked,
        "valid_tok": valid_tok,
        "has_tgt_v": has_tgt_v,
        "has_tgt_a": has_tgt_a,
        "in_w_ids": in_w_ids,
        "tgt_w_ids": tgt_w_ids,
        "tgt_is_asst": tgt_is_asst,
        "turn_targets": turn_targets,
        "pyr_vecs": pyr_vecs,
        "has_pyr": has_pyr,
        "tgt_pyr_a": tgt_pyr_a,
        "has_tgt_pyr_a": has_tgt_pyr_a,
    }
