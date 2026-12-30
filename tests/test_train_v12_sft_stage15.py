#!/usr/bin/env python3
"""Unit tests for Stage 1.5 multimodal instruction + affective SFT (train_v12_sft_stage15.py)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model_v12_live import MimirV12Live, resolve_resampler_version  # noqa: E402
import train_v12_sft_stage15 as sft  # noqa: E402

V1_CKPT = ROOT / "checkpoints" / "v12_smollm2_360m_wave2_real_cache" / "step_06500_best.pt"


def _save_tiny_llama(tmpdir: str, vocab: int = 64, hidden: int = 64, layers: int = 2) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmpdir)


class TestStage15Sft(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _save_tiny_llama(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _tiny_model(self, resampler: str = "v1") -> MimirV12Live:
        torch.manual_seed(0)
        model = MimirV12Live(
            hf_model_name=self.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler=resampler,
        )
        return model.float()

    # ------------------------------------------------------------------
    # (a) prompt-token masking (-100) vs answer-token LM loss
    # ------------------------------------------------------------------
    def test_prompt_tokens_masked_and_only_answer_ce_optimized(self):
        model = self._tiny_model("v1").eval()
        eos_id = 1
        prompt_ids = [2, 3, 4, 5]
        answer_ids = [10, 11, 12]
        tick_tokens, tick_labels = sft.build_sft_text_ticks(prompt_ids, answer_ids, eos_id, max_w_per_tick=16)
        # Single tick: len(1 + prompt+answer) slots, prompt slots + predictions all -100.
        self.assertEqual(len(tick_tokens), 1)
        flat_labels = tick_labels[0]
        self.assertEqual(len(flat_labels), 1 + len(prompt_ids) + len(answer_ids))
        # Active labels must be exactly answer tokens + final eos.
        active = [x for x in flat_labels if x != -100]
        self.assertEqual(active, answer_ids + [eos_id])
        # Slots that predict prompt tokens (BOT->p0, p0->p1, ..., p_{len-2}->p_{len-1}) masked.
        self.assertTrue(all(x == -100 for x in flat_labels[: len(prompt_ids)]))
        # First answer token predicted from last prompt token is active.
        self.assertEqual(flat_labels[len(prompt_ids)], answer_ids[0])

        total_ticks = len(tick_tokens)
        with torch.no_grad():
            out = model.forward_batch(
                None, None, [total_ticks], [tick_tokens], eos_id,
                drop_v_mask=torch.tensor([True]), drop_a_mask=torch.tensor([True]),
                max_seq_len=256, sensory_ticks=[0], tick_text_label_ids=[tick_labels],
            )
        # Manual CE on ONLY unmasked answer positions from returned h.
        labels_t = torch.tensor(flat_labels, dtype=torch.long)
        mask = labels_t != -100
        self.assertEqual(int(mask.sum().item()), len(answer_ids) + 1)
        self.assertEqual(int(out["lm_tokens"].item()), len(answer_ids) + 1)
        text_slots = 1 + len(tick_tokens[0])
        h_text = out["h"][0][-text_slots:]
        logits = model.decode_lm_logits(h_text[mask])
        manual = F.cross_entropy(logits.float(), labels_t[mask])
        self.assertAlmostEqual(float(out["l_lm"].item()), float(manual.item()), places=5)
        self.assertFalse(bool(out["has_v"].item()))
        self.assertFalse(bool(out["has_a"].item()))

        # Compare against default (unmasked) labels: default scores prompt too => different loss.
        default_tick_labels = [[list(tick_tokens[0] + [eos_id])]]  # no masking of prompt
        with torch.no_grad():
            out_unmasked = model.forward_batch(
                None, None, [total_ticks], [tick_tokens], eos_id,
                drop_v_mask=torch.tensor([True]), drop_a_mask=torch.tensor([True]),
                max_seq_len=256, sensory_ticks=[0], tick_text_label_ids=default_tick_labels,
            )
        self.assertGreater(int(out_unmasked["lm_tokens"].item()), int(out["lm_tokens"].item()))
        self.assertNotAlmostEqual(float(out["l_lm"].item()), float(out_unmasked["l_lm"].item()), places=4)

    # ------------------------------------------------------------------
    # (b) loading step_06500_best.pt (v1) AND v2 resampler ckpt
    # ------------------------------------------------------------------
    def test_load_v1_step06500_checkpoint_autodetect(self):
        if not V1_CKPT.exists():
            self.skipTest(f"missing local v1 checkpoint {V1_CKPT}")
        model, info, ckpt = sft.load_v12_model_from_checkpoint(
            str(V1_CKPT),
            llm_name=sft.DEFAULT_LLM,
            load_frozen_encoders=False,
            grad_checkpoint=False,
        )
        self.assertEqual(resolve_resampler_version(ckpt), "v1")
        self.assertEqual(model.vision_resampler_version, "v1")
        self.assertEqual(info["src_resampler_version"], "v1")
        self.assertEqual(info["target_resampler_version"], "v1")
        self.assertFalse(info["resampler_changed"])
        self.assertEqual(info["missing_required_count"], 0)
        self.assertEqual(info["skipped_shape_count"], 0)
        self.assertEqual(info["skipped_resampler_count"], 0)
        self.assertGreater(info["loaded_non_resampler"], 300)
        self.assertGreater(info["loaded"], 350)

    def test_load_v2_resampler_checkpoint_autodetect(self):
        ref = self._tiny_model("v2")
        state_v2 = {k: v.detach().clone() for k, v in ref.state_dict().items()}
        with tempfile.TemporaryDirectory() as d:
            ckpt_path = Path(d) / "step_00010_v2.pt"
            torch.save({
                "step": 10,
                "args": {"vision_resampler": "v1"},  # metadata resampler_version must win
                "resampler_version": "v2",
                "val": {},
                "state": state_v2,
            }, ckpt_path)
            model, info, ckpt = sft.load_v12_model_from_checkpoint(
                str(ckpt_path),
                llm_name=self.tmp.name,
                load_frozen_encoders=False,
                grad_checkpoint=False,
            )
        self.assertEqual(resolve_resampler_version(ckpt), "v2")
        self.assertEqual(model.vision_resampler_version, "v2")
        self.assertTrue(hasattr(model.vision_resampler, "anchor_gate"))
        self.assertEqual(info["src_resampler_version"], "v2")
        self.assertEqual(info["target_resampler_version"], "v2")
        self.assertEqual(info["missing_required_count"], 0)
        self.assertEqual(info["skipped_shape_count"], 0)
        self.assertEqual(info["skipped_resampler_count"], 0)
        self.assertEqual(info["missing_resampler_count"], 0)
        self.assertGreater(info["loaded"], 0)
        self.assertTrue(torch.equal(
            model.vision_resampler.anchor_gate.detach().cpu(),
            state_v2["vision_resampler.anchor_gate"].cpu(),
        ))

    # ------------------------------------------------------------------
    # (c) one forward+backward smoke step on synthetic A+V+QA batch (RTX 3060)
    # ------------------------------------------------------------------
    @unittest.skipUnless(torch.cuda.is_available(), "RTX 3060 / CUDA smoke test requires CUDA")
    def test_cuda_forward_backward_synthetic_av_qa_batch(self):
        device = torch.device("cuda")
        model = self._tiny_model("v2").to(device).train()
        eos_id = 1
        prompt_ids = [2, 3, 4]
        answer_ids = [10, 11, 12, 13]

        def make_example(with_media: bool, seed: int):
            desired_s = 3 if with_media else 0
            fitted = sft.fit_sft_example(
                prompt_ids, answer_ids, eos_id, max_seq_len=512,
                desired_sensory_ticks=desired_s, n_sensory=28, max_w_per_tick=16,
            )
            assert fitted is not None
            S, text_tokens, text_labels, p_used, a_used = fitted
            if with_media:
                g = torch.Generator().manual_seed(seed)
                base = torch.randn(256, 768, generator=g)
                # Smooth frames across consecutive ticks (avoid synthetic scene-cut masking).
                vp = torch.stack([base + 0.01 * torch.randn(256, 768, generator=g) for _ in range(S)], dim=0).to(torch.float16)
                af = (torch.randn(S * 24, 768, generator=g) * 0.2).to(torch.float16)
                drop_v = drop_a = False
            else:
                vp = af = None
                drop_v = drop_a = True
            tick_ids = [[] for _ in range(S)] + text_tokens
            tick_labels = [[-100] for _ in range(S)] + text_labels
            return {
                "dataset": "synthetic_av" if with_media else "synthetic_text",
                "clip_id": f"syn:{seed}",
                "frames": None, "wav": None,
                "v_patches": vp, "a_feats": af,
                "ticks_per_clip": S + len(text_tokens),
                "sensory_ticks": S,
                "tick_text_ids": tick_ids,
                "tick_text_label_ids": tick_labels,
                "drop_v": drop_v, "drop_a": drop_a,
                "text_only": not with_media,
                "n_answer_tokens": len(a_used),
                "n_prompt_tokens": len(p_used),
            }

        batch = [make_example(True, 1), make_example(False, 2)]
        col = sft.collate_sft_cache(batch)
        a_feats = col["a_feats"].to(device)
        v_list = [v.to(device) if v is not None else None for v in col["v_patches_list"]]
        dv = col["drop_v_mask"].to(device)
        da = col["drop_a_mask"].to(device)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(
                None, None, col["ticks_per_clip"], col["tick_text_ids"], eos_id,
                drop_v_mask=dv, drop_a_mask=da, max_seq_len=512,
                v_patches_list=v_list, a_feats=a_feats,
                sensory_ticks=col["sensory_ticks"],
                tick_text_label_ids=col["tick_text_label_ids"],
                v_query_div_weight=0.02,
            )
            loss, aux = sft.compute_sft_loss(out, aux_flow_weight=0.1)
            loss = loss + 0.02 * out["l_v_div"]
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(bool(out["has_v"].item()))
        self.assertTrue(bool(out["has_a"].item()))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertIsNotNone(model.vision_resampler.anchor_gate.grad)
        self.assertGreater(float(model.vision_resampler.anchor_gate.grad.abs().sum().item()), 0.0)

        # Pure text-only batch: both modalities masked cleanly, aux flow skipped.
        tcol = sft.collate_sft_cache([make_example(False, 3)])
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tout = model.forward_batch(
                None, None, tcol["ticks_per_clip"], tcol["tick_text_ids"], eos_id,
                drop_v_mask=tcol["drop_v_mask"].to(device), drop_a_mask=tcol["drop_a_mask"].to(device),
                max_seq_len=512, v_patches_list=[None], a_feats=tcol["a_feats"].to(device),
                sensory_ticks=tcol["sensory_ticks"], tick_text_label_ids=tcol["tick_text_label_ids"],
            )
            tloss, taux = sft.compute_sft_loss(tout, aux_flow_weight=0.1)
        self.assertFalse(bool(tout["has_v"].item()))
        self.assertFalse(bool(tout["has_a"].item()))
        self.assertEqual(float(taux.item()), 0.0)
        self.assertAlmostEqual(float(tloss.item()), float(tout["l_lm"].item()), places=5)
        tloss.backward()

    # ------------------------------------------------------------------
    # (d) strict label_source == 'human' filter for social-signal-bench
    # ------------------------------------------------------------------
    def test_ssb_strict_human_label_filter(self):
        rows = [
            {"id": "a", "label_source": "human"},
            {"id": "b", "label_source": "pseudo"},
            {"id": "c", "label_source": "llm"},
            {"id": "d", "label_source": "human_pseudo"},
            {"id": "e", "label_source": "Human"},
            {"id": "f", "label_source": None},
            {"id": "g"},
            {"id": "h", "label_source": "human", "label": "engagement"},
        ]
        kept = sft.filter_ssb_human(rows)
        self.assertEqual([r["id"] for r in kept], ["a", "h"])
        self.assertTrue(all(r.get("label_source") == "human" for r in kept))

    def test_fit_sft_example_fits_max_seq_len_and_adaptive_ticks(self):
        # 20 sensory ticks + QA fits inside default max_seq_len=1024.
        fitted = sft.fit_sft_example(
            list(range(2, 42)), list(range(50, 70)), 1,
            max_seq_len=1024, desired_sensory_ticks=20, n_sensory=28, max_w_per_tick=16,
        )
        self.assertIsNotNone(fitted)
        S, ticks, labels, p, a = fitted
        self.assertEqual(S, 20)
        self.assertLessEqual(sft._text_ticks_seq_len(S, ticks, 28), 1024)
        self.assertEqual(len(ticks), len(labels))
        # Text-only uses 0 sensory ticks.
        fitted_t = sft.fit_sft_example(
            list(range(2, 12)), [50, 51, 52], 1,
            max_seq_len=1024, desired_sensory_ticks=0, n_sensory=28, max_w_per_tick=16,
        )
        self.assertEqual(fitted_t[0], 0)


if __name__ == "__main__":
    unittest.main()
