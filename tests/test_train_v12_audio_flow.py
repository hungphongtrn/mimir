#!/usr/bin/env python3
"""Unit tests for v12 audio-flow weight scaling + shifted-horizon prosody fix (mimir-9)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_v12_pretrain_live as train  # noqa: E402
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_resampler_version,
)


class TestAudioFlowProsodyFix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        from transformers import LlamaConfig, LlamaForCausalLM

        cls.tmp = tempfile.TemporaryDirectory()
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
        )
        LlamaForCausalLM(cfg).save_pretrained(cls.tmp.name)
        cls.model = MimirV12Live(
            hf_model_name=cls.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler="v2",
        ).float()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _batch(self, T=4):
        torch.manual_seed(7)
        patches = torch.randn(T, 256, 768)
        a_feats = torch.randn(1, T * 24, 768)
        tick_text = [[[2, 3], [4, 5], [6], [7]]][:1]
        tick_text = [tick_text[0][:T]]
        return patches, a_feats, tick_text

    def _forward(self, patches, a_feats, tick_text, *, horizon=0, seed=13):
        torch.manual_seed(seed)
        return self.model.forward_batch(
            None,
            None,
            [patches.shape[0]],
            tick_text,
            1,
            drop_v_mask=torch.zeros(1, dtype=torch.bool),
            drop_a_mask=torch.zeros(1, dtype=torch.bool),
            v_patches_list=[patches],
            a_feats=a_feats,
            v_cut_cos_thresh=-1.0,
            a_flow_horizon_ticks=horizon,
        )

    def test_default_zero_is_exactly_backward_compatible(self):
        patches, a_feats, tick_text = self._batch()
        self.model.train()
        out_default = self._forward(patches, a_feats, tick_text, horizon=0, seed=17)
        out_zero = self._forward(patches, a_feats, tick_text, horizon=0, seed=17)
        for k in ("l_lm", "l_v", "l_a"):
            self.assertTrue(torch.equal(out_default[k], out_zero[k]), k)
        self.assertFalse(bool(out_zero["has_a_horizon"].item()))
        self.assertEqual(float(out_zero["l_a_horizon"].item()), 0.0)
        # Exact legacy total loss formula at weight=1.0, horizon=0.
        legacy = 1.0 * out_zero["l_lm"] + 0.5 * out_zero["l_v"] + 0.5 * out_zero["l_a"]
        a_total = out_zero["l_a"] + out_zero["l_a_horizon"]
        new_default = 1.0 * out_zero["l_lm"] + 0.5 * out_zero["l_v"] + 0.5 * 1.0 * a_total
        self.assertTrue(torch.equal(legacy, new_default))

    def test_weight_2_horizon_1_gives_nonzero_grads_to_backbone_and_audio_flow_head(self):
        patches, a_feats, tick_text = self._batch(T=4)
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        out = self._forward(patches, a_feats, tick_text, horizon=1, seed=23)
        self.assertTrue(bool(out["has_a"].item()))
        self.assertTrue(bool(out["has_a_horizon"].item()))
        self.assertGreater(float(out["l_a_horizon"].item()), 0.0)
        a_flow_weight = 2.0
        a_total = out["l_a"] + out["l_a_horizon"]
        loss = 1.0 * out["l_lm"] + 0.5 * out["l_v"] + 0.5 * a_flow_weight * a_total
        loss.backward()

        def nonzero(name):
            p = dict(self.model.named_parameters())[name]
            return p.grad is not None and bool(p.grad.abs().sum().item() > 0.0)

        self.assertTrue(nonzero("audio_flow_head.out_proj.weight"))
        self.assertTrue(nonzero("audio_flow_head.cond_to_h.weight"))
        # Backbone last layer (the "Layer 31" hidden state producer in full 360M).
        last_layer = "llm.model.layers.1.self_attn.q_proj.weight"
        self.assertTrue(nonzero(last_layer), f"missing backbone grad at {last_layer}")
        self.assertTrue(any(
            bool(p.grad is not None and p.grad.abs().sum().item() > 0.0)
            for n, p in self.model.named_parameters() if n.startswith("llm.model.layers.1.")
        ))
        # Weight 2.0 doubles the audio-flow contribution vs 1.0.
        self.model.zero_grad(set_to_none=True)
        out2 = self._forward(patches, a_feats, tick_text, horizon=1, seed=23)
        loss_w1 = 1.0 * out2["l_lm"] + 0.5 * out2["l_v"] + 0.5 * 1.0 * (out2["l_a"] + out2["l_a_horizon"])
        loss_w2 = 1.0 * out2["l_lm"] + 0.5 * out2["l_v"] + 0.5 * 2.0 * (out2["l_a"] + out2["l_a_horizon"])
        self.assertAlmostEqual(
            float((loss_w2 - loss_w1).detach().item()),
            float((0.5 * out2["l_a"] + 0.5 * out2["l_a_horizon"]).detach().item()),
            places=5,
        )

    def test_horizon_needs_enough_ticks_for_shifted_targets(self):
        # T=2: legacy has target t=0->tick1; horizon=1 target t=0->tick2 does not exist.
        patches, a_feats, tick_text = self._batch(T=2)
        self.model.train()
        out = self._forward(patches, a_feats, tick_text, horizon=1, seed=31)
        self.assertTrue(bool(out["has_a"].item()))
        self.assertFalse(bool(out["has_a_horizon"].item()))
        self.assertEqual(float(out["l_a_horizon"].item()), 0.0)

    def test_cli_flags_exposed_with_backward_compatible_defaults(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/train_v12_pretrain_live.py"), "--help"],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--a-flow-weight", proc.stdout)
        self.assertIn("--a-flow-horizon-ticks", proc.stdout)
        self.assertIn("--reset-lr-schedule", proc.stdout)
        self.assertIn("--resume-warmup-steps", proc.stdout)

    def test_v2_step15000_style_checkpoint_loads_cleanly_zero_new_params(self):
        v2_model = MimirV12Live(
            hf_model_name=self.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler="v2",
        ).float()
        state = {k: v.detach().clone() for k, v in v2_model.state_dict().items()}
        ckpt = {
            "step": 15000,
            "args": {"vision_resampler": "v2", "a_flow_weight": 2.0, "a_flow_horizon_ticks": 1},
            "resampler_version": "v2",
            "state": state,
        }
        self.assertEqual(resolve_resampler_version(ckpt), "v2")
        fresh = MimirV12Live(
            hf_model_name=self.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler="v2",
        ).float()
        info = load_checkpoint_state_safe(fresh, ckpt["state"], ckpt_resampler_version="v2")
        self.assertEqual(info["skipped_resampler_count"], 0)
        self.assertEqual(info["skipped_shape_count"], 0)
        self.assertEqual(info["missing_required_count"], 0)
        self.assertEqual(info["skipped_unexpected_count"], 0)
        self.assertEqual(info["loaded_non_resampler"], sum(1 for k in state if not k.startswith("vision_resampler.")))
        # No new parameters were introduced by the audio-flow fix (hot-resume safe).
        self.assertEqual(set(fresh.state_dict().keys()), set(state.keys()))

        # Also validate the real local v2 Stage-1.5 step_01500 checkpoint metadata if present.
        real_ckpt_path = ROOT / "checkpoints/v12_stage15_sft_step01500.pt"
        if real_ckpt_path.exists():
            real = torch.load(real_ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(resolve_resampler_version(real), "v2")
            self.assertIn("audio_flow_head.out_proj.weight", real["state"])
            self.assertIn("vision_flow_head.out_proj.weight", real["state"])


class TestLRResetSchedule(unittest.TestCase):
    def test_legacy_formula_exact(self):
        import math

        total = 17500
        for step in (0, 1, 100, 200, 201, 5000, 15500, 15600, 17500):
            expected = (
                step / 200.0
                if step <= 200
                else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 200) / max(1, total - 200)))
            )
            got = train.compute_lr_scale(step, total)
            self.assertAlmostEqual(got, expected, places=12, msg=f"step={step}")
            # Explicit reset=False must be identical to the default.
            self.assertEqual(got, train.compute_lr_scale(step, total, start_step=15500, reset_lr_schedule=False))

    def test_reset_schedule_resumes_warmup_and_decays_smoothly(self):
        start, total = 15500, 17500
        # First resumed step starts just above 0.1.
        self.assertAlmostEqual(
            train.compute_lr_scale(start + 1, total, start_step=start, reset_lr_schedule=True),
            0.1 + 0.9 / 100.0,
            places=12,
        )
        # Warmup reaches full 1.0 at step 15600 (100 resume warmup steps).
        self.assertAlmostEqual(
            train.compute_lr_scale(15600, total, start_step=start, reset_lr_schedule=True),
            1.0,
            places=12,
        )
        # Legacy schedule at 15600 would be crushed near ~0.11, confirming the reset fix.
        legacy_at_15600 = train.compute_lr_scale(15600, total)
        self.assertLess(legacy_at_15600, 0.15)

        # Smooth decay from 1.0 at 15600 to 0.1 at 17500, monotonically decreasing.
        prev = train.compute_lr_scale(15600, total, start_step=start, reset_lr_schedule=True)
        for step in range(15601, 17501):
            cur = train.compute_lr_scale(step, total, start_step=start, reset_lr_schedule=True)
            self.assertLessEqual(cur, prev + 1e-12, f"non-monotonic at {step}")
            self.assertGreaterEqual(cur, 0.099999999999, f"below floor at {step}")
            self.assertLessEqual(cur, 1.0 + 1e-12, f"above 1.0 at {step}")
            prev = cur
        self.assertAlmostEqual(
            train.compute_lr_scale(17500, total, start_step=start, reset_lr_schedule=True),
            0.1,
            places=12,
        )

    def test_reset_schedule_custom_warmup_clamped_to_quarter_span(self):
        # span = 400 -> wu = min(1000, 100) = 100
        s = train.compute_lr_scale(100, 400, start_step=0, reset_lr_schedule=True, resume_warmup_steps=1000)
        self.assertAlmostEqual(s, 1.0, places=12)
        # Small span: span = 20 -> wu = max(1, 5) = 5
        s2 = train.compute_lr_scale(5, 20, start_step=0, reset_lr_schedule=True, resume_warmup_steps=100)
        self.assertAlmostEqual(s2, 1.0, places=12)
        # At/past span clamps to floor 0.1.
        self.assertAlmostEqual(
            train.compute_lr_scale(20, 20, start_step=0, reset_lr_schedule=True),
            0.1, places=12,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
