#!/usr/bin/env python3
"""Fast CPU unit tests for v12 vision-flow scene-cut masking + Huber loss."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mimir.model_v12_live import MimirV12Live  # noqa: E402


def _zero_mean(v: torch.Tensor) -> torch.Tensor:
    return v - v.mean(dim=-1, keepdim=True)


def _make_patches(vecs: torch.Tensor) -> torch.Tensor:
    """vecs: [T, 768] -> patches [T, 256, 768] whose 4x4 flow target has mean vecs[t]."""
    T, D = vecs.shape
    return vecs.view(T, 1, D).expand(T, 256, D).contiguous().float()


class TestV12SceneCutAndHuber(unittest.TestCase):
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
        model = MimirV12Live(
            hf_model_name=cls.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
        )
        cls.model = model.float().eval()

        g = torch.Generator().manual_seed(1)
        cls.base = _zero_mean(torch.randn(768, generator=g))
        noise = _zero_mean(torch.randn(768, generator=g))
        noise = noise - (noise @ cls.base) / (cls.base @ cls.base) * cls.base
        cls.noise = noise / noise.norm() * cls.base.norm()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run(self, vecs: torch.Tensor, **kwargs):
        T = vecs.shape[0]
        patches = _make_patches(vecs)
        a_feats = torch.randn(1, T * 24, 768)
        tick_text = [[[2, 3 + (t % 3)] for t in range(T)]]
        with torch.no_grad():
            return self.model.forward_batch(
                None,
                None,
                [T],
                tick_text,
                1,
                v_patches_list=[patches],
                a_feats=a_feats,
                **kwargs,
            )

    def test_smooth_frames_not_masked(self):
        # cos(base, vec1) == 0.95
        k = (1.0 / 0.95**2 - 1.0) ** 0.5
        vecs = torch.stack([self.base, self.base + k * self.noise], dim=0)
        out = self._run(vecs, v_cut_cos_thresh=0.50, v_flow_huber_beta=1.0)
        self.assertEqual(float(out["v_cut_frac"]), 0.0)
        self.assertTrue(bool(out["has_v"]))
        self.assertGreater(float(out["l_v"]), 0.0)
        self.assertTrue(torch.isfinite(out["l_v"]))

    def test_jump_cut_frames_masked_other_losses_active(self):
        # Orthogonal / discontinuous DINOv2 frame means (cos_sim ~ 0.0).
        vecs = torch.stack([self.base, self.noise], dim=0)
        out = self._run(vecs, v_cut_cos_thresh=0.50, v_flow_huber_beta=1.0)
        self.assertEqual(float(out["v_cut_frac"]), 1.0)
        self.assertFalse(bool(out["has_v"]))
        self.assertEqual(float(out["l_v"]), 0.0)
        self.assertTrue(torch.isfinite(out["l_lm"]))
        self.assertGreater(float(out["l_lm"]), 0.0)
        self.assertTrue(torch.isfinite(out["l_a"]))
        self.assertGreater(float(out["l_a"]), 0.0)

    def test_huber_loss_finite_gradients(self):
        self.model.zero_grad(set_to_none=True)
        cond = torch.randn(4, self.model.d_model, requires_grad=True)
        target = torch.randn(4, 768)
        loss = self.model.flow_loss(
            self.model.vision_flow_head, cond, target, huber_beta=1.0
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(cond.grad)
        self.assertTrue(torch.isfinite(cond.grad).all())
        wgrad = self.model.vision_flow_head.out_proj.weight.grad
        self.assertIsNotNone(wgrad)
        self.assertTrue(torch.isfinite(wgrad).all())


if __name__ == "__main__":
    unittest.main()
