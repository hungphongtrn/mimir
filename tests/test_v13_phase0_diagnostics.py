#!/usr/bin/env python3
"""Unit tests for Mimir v13 Step 0 zero-training diagnostics (mimir-11)."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_v12_phase0_diagnostics as diag  # noqa: E402
from mimir.model_v12_live import MimirV12Live, resolve_model_config  # noqa: E402


def _save_tiny_llama(tmpdir: str, layers: int = 4, vocab: int = 96):
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmpdir)


class _TinyTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        toks = []
        for w in str(text).split():
            h = abs(hash(w)) % 90 + 1
            toks.append(h)
        return toks or [1]


class TestPhase0Helpers(unittest.TestCase):
    def test_persistence_skill_formula(self):
        self.assertAlmostEqual(diag.persistence_skill(0.25, 0.50), 0.5, places=8)
        self.assertAlmostEqual(diag.persistence_skill(0.60, 0.50), -0.2, places=8)
        self.assertEqual(diag.persistence_skill(1.0, 0.0), 0.0)
        self.assertEqual(diag.persistence_skill(float("nan"), 1.0), 0.0)

    def test_effective_rank_rank_one_vs_random(self):
        x = np.random.RandomState(0).randn(64, 16).astype(np.float32)
        u = x[:, :1]
        rank1 = np.repeat(u, 16, axis=1) + 1e-6
        er1 = diag.effective_rank(rank1)
        er_rand = diag.effective_rank(x)
        self.assertLess(er1, 1.5)
        self.assertGreater(er_rand, 5.0)

    def test_cyclic_permutations_pmi_margin_mscd(self):
        perms = diag.cyclic_permutations(4)
        self.assertEqual(len(perms), 4)
        self.assertEqual(perms[0], [0, 1, 2, 3])
        self.assertEqual(perms[1], [1, 2, 3, 0])
        pmi = diag.pmi_calibrated_scores([-1.0, -2.0, -3.0, -4.0], [-0.5, -3.0, -2.0, -4.0])
        self.assertAlmostEqual(pmi[0], -0.5, places=6)
        self.assertAlmostEqual(diag.option_margin([-1.0, -2.0, -3.0, -4.0], 0), 1.0, places=6)
        lf = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
        lt = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        out = diag.mscd_contrast_logits(lf, lt, 0.5)
        expected = lf - 0.5 * lt
        self.assertTrue(torch.allclose(out, expected))

    def test_resolve_model_config_reads_v13_flags(self):
        ck = {
            "args": {
                "llm": "HuggingFaceTB/SmolLM2-360M",
                "vision_resampler": "v2",
                "audio_target_hz": 12.0,
                "vision_num_queries": 4,
                "vision_pool_mode": "pool2x2",
                "delta_flow_target": True,
                "flow_horizons": "1,2",
                "modality_decoupled_norm": True,
                "modality_lora_rank": 4,
                "cross_modal_infonce_weight": 0.5,
                "pair_swap_weight": 0.25,
            }
        }
        cfg = resolve_model_config(ck)
        self.assertEqual(cfg["llm"], "HuggingFaceTB/SmolLM2-360M")
        self.assertEqual(cfg["vision_resampler"], "v2")
        self.assertEqual(cfg["audio_target_hz"], 12.0)
        self.assertEqual(cfg["vision_num_queries"], 4)
        self.assertEqual(cfg["vision_pool_mode"], "pool2x2")
        self.assertTrue(cfg["delta_flow_target"])
        self.assertTrue(cfg["modality_decoupled_norm"])
        self.assertEqual(cfg["modality_lora_rank"], 4)
        # Legacy metadata-less checkpoint resolves to defaults
        legacy = resolve_model_config({"state": {}})
        self.assertEqual(legacy["vision_num_queries"], 16)
        self.assertEqual(legacy["audio_target_hz"], 0.0)
        self.assertFalse(legacy["delta_flow_target"])

    def test_cli_flags_present(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/eval_v12_phase0_diagnostics.py"), "--help"],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ["--ckpt", "--out-json", "--device", "--cache-dir", "--daily-omni-dir", "--max-n", "--batch-size"]:
            self.assertIn(flag, proc.stdout)


class TestPhase0EndToEndTiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _save_tiny_llama(cls.tmp.name, layers=4, vocab=96)
        torch.manual_seed(0)
        cls.model = MimirV12Live(
            hf_model_name=cls.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler="v1",
            audio_target_hz=12.0,
            vision_num_queries=4,
            vision_pool_mode="fovea",
        ).float().eval()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_persistence_audit_and_effective_rank(self):
        torch.manual_seed(3)
        clips = []
        for i in range(2):
            T = 4
            clips.append({
                "clip_id": f"clip{i}",
                "num_ticks": T,
                "tick_text": [[1, 2], [3], [4, 5], [6]],
                "v_patches": torch.randn(T, 256, 768),
                "a_feats": torch.randn(T * 24, 768),
            })
        out = diag.run_persistence_audit(
            self.model, clips, torch.device("cpu"), "fp32", batch_size=2, max_seq_len=384
        )
        self.assertEqual(out["n_clips"], 2)
        for k in ["v_h1_raw", "v_h1_delta", "v_h2_raw", "v_h2_delta",
                  "a_h1_raw", "a_h1_delta", "a_frame1_raw", "a_frame1_delta"]:
            self.assertIn(k, out["flow_audit"])
            for f in ("model_loss", "copy_loss", "persistence_skill"):
                self.assertTrue(math.isfinite(out["flow_audit"][k][f]), (k, f))
        self.assertIn("r1", out["retrieval"]["temporal"])
        self.assertIn("r5", out["retrieval"]["cross_modal"])
        self.assertIn("0", out["effective_rank"]["layers"])
        self.assertIsNotNone(out["effective_rank"]["layers"]["0"])

    def test_mcq_six_conditions_mscd_hints(self):
        tok = _TinyTokenizer()
        items = [
            {"id": "a", "question": "Which event happens?", "choices": ["alpha", "beta", "gamma", "delta"], "gold_index": 0},
            {"id": "b", "question": "What is shown?", "choices": ["red", "green", "blue", "yellow"], "gold_index": 2},
        ]

        def fake_encode(model, item, device, precision, max_seconds=30):
            T = 2
            return {
                "v_tokens": torch.randn(T, model.N_V, model.d_model),
                "a_tokens": torch.randn(T, model.N_A, model.d_model),
                "T": T,
            }, "synthetic_fallback"

        with mock.patch.object(diag, "encode_media_tokens", side_effect=fake_encode):
            res = diag.evaluate_mcq(
                self.model, tok, 0, torch.device("cpu"), "fp32", items,
                batch_size=2, run_hints=True, benchmark_name="Daily-Omni",
            )
        self.assertEqual(res["n_items"], 2)
        self.assertEqual(set(res["conditions"].keys()), set(diag.CONDITIONS))
        self.assertEqual(len(res["conditions"]), 6)
        self.assertTrue(math.isfinite(res["pmi_calibrated"]["mean_margin"]))
        self.assertEqual(set(res["mscd"].keys()) >= {"alpha_0.0", "alpha_0.5", "alpha_1.0"}, True)
        self.assertEqual(len(res["hinted_scaling"]["levels"]), 4)
        for lv in ["0.0", "0.25", "0.5", "0.75"]:
            self.assertIn("full", res["hinted_scaling"]["levels"][lv])
            self.assertIn("text_only", res["hinted_scaling"]["levels"][lv])
            cl = res["hinted_scaling"]["levels"][lv]["full"]
            self.assertTrue(math.isfinite(cl["mean_margin"]))
        self.assertIn("delta_fusion", res)
        self.assertIn("delta_shift", res)


if __name__ == "__main__":
    unittest.main(verbosity=2)
