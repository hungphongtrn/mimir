#!/usr/bin/env python3
"""CPU unit tests for training-only v12 modality dropout (--p-drop-audio / --p-drop-vision)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_v12_pretrain_live as train  # noqa: E402
from mimir.model_v12_live import MimirV12Live  # noqa: E402


class TestModalityDropoutSampling(unittest.TestCase):
    def test_default_zero_preserves_exact_legacy_behavior_and_rng(self):
        is_rt = torch.tensor([True, True, True, True, False, False], dtype=torch.bool)
        base_drop_a = torch.tensor([False, False, True, False, False, True], dtype=torch.bool)
        for seed in range(10):
            torch.manual_seed(seed)
            u = torch.rand(is_rt.shape[0])
            ref_drop_v = is_rt & (u < 0.15)
            ref_drop_a = base_drop_a | (is_rt & (u >= 0.15) & (u < 0.30))
            ref_next = torch.rand(4)

            torch.manual_seed(seed)
            drop_v, drop_a = train.sample_modality_dropout(is_rt, base_drop_a, 0.0, 0.0)
            next_draw = torch.rand(4)

            self.assertTrue(torch.equal(drop_v, ref_drop_v))
            self.assertTrue(torch.equal(drop_a, ref_drop_a))
            # p=0 must consume the exact same RNG stream (no extra draws).
            self.assertTrue(torch.equal(next_draw, ref_next))

    def test_never_drops_both_modalities_on_av_clip(self):
        is_rt = torch.tensor([True, True, False, True], dtype=torch.bool)
        base_drop_a = torch.tensor([False, False, False, True], dtype=torch.bool)
        for p_a, p_v in [(1.0, 1.0), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0), (0.3, 0.7)]:
            for seed in range(50):
                torch.manual_seed(seed)
                drop_v, drop_a = train.sample_modality_dropout(is_rt, base_drop_a, p_a, p_v)
                # Never both dropped simultaneously.
                self.assertFalse(bool((drop_v & drop_a).any()), (p_a, p_v, seed))
                # On A+V clips where both were available, at least one remains.
                full_av = is_rt & ~base_drop_a
                self.assertFalse(bool((full_av & drop_v & drop_a).any()))
                # Audio-only clip (index 2) keeps audio when vision is absent.
                self.assertFalse(bool(drop_a[2]))
                self.assertFalse(bool(drop_v[2]))
                # Vision-only clip (index 3) keeps vision even though audio is intrinsically absent.
                self.assertFalse(bool(drop_v[3]))
                self.assertTrue(bool(drop_a[3]))

    def test_p_drop_audio_one_always_drops_audio_on_av(self):
        is_rt = torch.tensor([True, True, True], dtype=torch.bool)
        base_drop_a = torch.zeros(3, dtype=torch.bool)
        for seed in range(20):
            torch.manual_seed(seed)
            drop_v, drop_a = train.sample_modality_dropout(is_rt, base_drop_a, 1.0, 0.0)
            self.assertTrue(bool(drop_a.all()))
            self.assertFalse(bool(drop_v.any()))


class TestModalityDropoutModelGradients(unittest.TestCase):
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
        ).float()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _batch(self, expect_self_drop_a=False):
        torch.manual_seed(7)
        T = 3
        patches = torch.randn(T, 256, 768)
        a_feats = torch.randn(1, T * 24, 768)
        tick_text = [[[2, 3], [4, 5], [6]]]
        is_rt = torch.tensor([True], dtype=torch.bool)
        base_drop_a = torch.tensor([False], dtype=torch.bool)
        return patches, a_feats, tick_text, is_rt, base_drop_a

    def _run_and_backward(self, drop_v, drop_a):
        patches, a_feats, tick_text, _, _ = self._batch()
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        torch.manual_seed(11)
        out = self.model.forward_batch(
            None,
            None,
            [3],
            tick_text,
            1,
            drop_v_mask=drop_v,
            drop_a_mask=drop_a,
            v_patches_list=[patches],
            a_feats=a_feats,
            v_cut_cos_thresh=-1.0,
        )
        loss = out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"]
        loss.backward()
        return out

    def _grad_nonzero(self, param):
        return param.grad is not None and bool(param.grad.abs().sum().item() > 0.0)

    def test_drop_audio_keeps_vision_lm_v_flow_grads_and_skips_a_flow(self):
        patches, a_feats, tick_text, is_rt, base_drop_a = self._batch()
        torch.manual_seed(3)
        drop_v, drop_a = train.sample_modality_dropout(is_rt, base_drop_a, 1.0, 0.0)
        self.assertTrue(bool(drop_a[0]))
        self.assertFalse(bool(drop_v[0]))

        out = self._run_and_backward(drop_v, drop_a)
        self.assertFalse(bool(out["has_a"]))
        self.assertTrue(bool(out["has_v"]))
        self.assertEqual(float(out["l_a"]), 0.0)
        self.assertGreater(float(out["l_v"]), 0.0)
        self.assertTrue(torch.isfinite(out["l_lm"]))
        self.assertGreater(float(out["l_lm"]), 0.0)

        self.assertTrue(self._grad_nonzero(self.model.llm.lm_head.weight))
        self.assertTrue(self._grad_nonzero(self.model.vision_flow_head.out_proj.weight))
        self.assertFalse(self._grad_nonzero(self.model.audio_flow_head.out_proj.weight))

    def test_drop_vision_keeps_audio_lm_a_flow_grads_and_skips_v_flow(self):
        patches, a_feats, tick_text, is_rt, base_drop_a = self._batch()
        torch.manual_seed(3)
        drop_v, drop_a = train.sample_modality_dropout(is_rt, base_drop_a, 0.0, 1.0)
        self.assertTrue(bool(drop_v[0]))
        self.assertFalse(bool(drop_a[0]))

        out = self._run_and_backward(drop_v, drop_a)
        self.assertFalse(bool(out["has_v"]))
        self.assertTrue(bool(out["has_a"]))
        self.assertEqual(float(out["l_v"]), 0.0)
        self.assertGreater(float(out["l_a"]), 0.0)
        self.assertTrue(torch.isfinite(out["l_lm"]))
        self.assertGreater(float(out["l_lm"]), 0.0)

        self.assertTrue(self._grad_nonzero(self.model.llm.lm_head.weight))
        self.assertTrue(self._grad_nonzero(self.model.audio_flow_head.out_proj.weight))
        self.assertFalse(self._grad_nonzero(self.model.vision_flow_head.out_proj.weight))

    def test_default_zero_flags_still_train_all_losses(self):
        patches, a_feats, tick_text, is_rt, base_drop_a = self._batch()
        torch.manual_seed(5)
        drop_v, drop_a = train.sample_modality_dropout(is_rt, base_drop_a, 0.0, 0.0)
        # Force no baseline drop on this single sample for a clean all-loss check.
        drop_v.zero_()
        drop_a.zero_()
        out = self._run_and_backward(drop_v, drop_a)
        self.assertTrue(bool(out["has_v"]))
        self.assertTrue(bool(out["has_a"]))
        self.assertGreater(float(out["l_lm"]), 0.0)
        self.assertGreater(float(out["l_v"]), 0.0)
        self.assertGreater(float(out["l_a"]), 0.0)
        self.assertTrue(self._grad_nonzero(self.model.vision_flow_head.out_proj.weight))
        self.assertTrue(self._grad_nonzero(self.model.audio_flow_head.out_proj.weight))


if __name__ == "__main__":
    unittest.main()
