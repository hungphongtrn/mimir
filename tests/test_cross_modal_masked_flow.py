#!/usr/bin/env python3
"""Unit tests for Mimir v15 cross-modal masked predictive flow (mimir-21)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION  # noqa: E402
from mimir.model_v12_live import MimirV12Live  # noqa: E402


def _save_tiny_llama(tmpdir: str, vocab: int = 96):
    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmpdir)


class TestCrossModalMaskedFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _save_tiny_llama(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _model(self, seed: int = 0, **kwargs) -> MimirV12Live:
        torch.manual_seed(seed)
        defaults = dict(
            hf_model_name=self.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler="v1",
            audio_target_hz=12.0,
            vision_num_queries=4,
            vision_pool_mode="fovea",
            audio_num_layers=13,
            audio_ml_target_mode="all",
            audio_ml_sample_layers=3,
            audio_ml_recon_weight=0.25,
            audio_ml_residual_skip=False,
            delta_flow_target=True,
        )
        defaults.update(kwargs)
        return MimirV12Live(**defaults).float().eval()

    def _batch(self, T: int = 4, B: int = 1, seed: int = 123):
        torch.manual_seed(seed)
        v_patches = [torch.randn(T, 256, 768) for _ in range(B)]
        a_ml13 = torch.randn(B, T * 6, 13, 768, dtype=torch.float16)
        tick_text = [[[2, 3], [4, 5], [6, 7], [8, 9]][:T] for _ in range(B)]
        return v_patches, a_ml13, tick_text

    def _capture_inputs(self, model: MimirV12Live, *args, **kwargs):
        captured = {}

        def _hook(_module, args, kw):
            x = kw.get("inputs_embeds")
            if x is None and args:
                x = args[0]
            captured["x"] = x.detach().clone()

        handle = model.llm.model.register_forward_pre_hook(_hook, with_kwargs=True)
        try:
            out = model.forward_batch(*args, **kwargs)
        finally:
            handle.remove()
        return out, captured["x"]

    @staticmethod
    def _tick_layout(T: int, n_v: int, n_a: int, n_words: int = 2):
        # Each tick: V (n_v) + A (n_a) + BOT + W_t (n_words)
        step = n_v + n_a + 1 + n_words
        v_idx, a_idx, w_idx = [], [], []
        for t in range(T):
            base = t * step
            v_idx.extend(range(base, base + n_v))
            a_idx.extend(range(base + n_v, base + n_v + n_a))
            w_idx.extend(range(base + n_v + n_a + 1, base + step))
        return torch.tensor(v_idx), torch.tensor(a_idx), torch.tensor(w_idx)

    def test_xmodal_masked_flow_zero_leakage_and_grad_routing(self):
        model = self._model()
        T = 4
        vp, a_ml, text = self._batch(T=T, B=1)
        v_idx, a_idx, _ = self._tick_layout(T, model.N_V, model.N_A)
        expected_aud = (
            model.mask_tokens[CH_AUDIO].float().unsqueeze(0)
            + model.sensory_slot_emb[model.N_V : model.N_SENSORY].float()
        ).repeat(T, 1)

        # ---- V -> dA: drop audio input, keep real WavLM target ----
        drop_a = torch.tensor([True])
        avail_a = torch.tensor([True])
        avail_v = torch.tensor([True])
        out_zero, x_zero = self._capture_inputs(
            model, None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=torch.zeros_like(a_ml),
            drop_a_mask=drop_a, avail_a_mask=avail_a, avail_v_mask=avail_v,
            cross_modal_masked_flow=True, v_cut_cos_thresh=-1.0,
        )
        out_real, x_real = self._capture_inputs(
            model, None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_a_mask=drop_a, avail_a_mask=avail_a, avail_v_mask=avail_v,
            cross_modal_masked_flow=True, v_cut_cos_thresh=-1.0,
        )
        # Audio input slots are exact m_aud regardless of real audio values (zero leakage).
        torch.testing.assert_close(x_real[0, a_idx], expected_aud, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(x_real[0, a_idx], x_zero[0, a_idx], atol=1e-6, rtol=0.0)
        self.assertEqual(float(out_real["l_a"].item()), 0.0)
        self.assertFalse(bool(out_real["has_a"].item()))
        self.assertTrue(bool(out_real["has_v2a"].item()))
        self.assertFalse(bool(out_real["has_a2v"].item()))
        self.assertGreater(float(out_real["l_v2a"].item()), 0.0)
        self.assertGreater(float(out_real["l_v2a_copy"].item()), 0.0)

        model.zero_grad(set_to_none=True)
        out_real["l_v2a"].backward()
        vis_grads = [
            p.grad.abs().sum().item()
            for n, p in model.named_parameters()
            if n.startswith("vision_resampler.") and p.grad is not None
        ]
        self.assertTrue(vis_grads, "vision_resampler produced no gradients")
        self.assertGreater(sum(vis_grads), 0.0,
                           "l_v2a must route gradient from masked audio predictions into Vision")

        # ---- A -> dV: drop vision input, keep real DINOv2 target ----
        model2 = self._model(seed=1)
        torch.manual_seed(321)
        vp_zero = [torch.zeros_like(vp[0])]
        drop_v = torch.tensor([True])
        out_v_zero, xv_zero = self._capture_inputs(
            model2, None, None, [T], text, 0,
            v_patches_list=vp_zero, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_v_mask=avail_v, avail_a_mask=avail_a,
            cross_modal_masked_flow=True, v_cut_cos_thresh=-1.0,
        )
        out_v, xv = self._capture_inputs(
            model2, None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_v_mask=avail_v, avail_a_mask=avail_a,
            cross_modal_masked_flow=True, v_cut_cos_thresh=-1.0,
        )
        expected_vis = (
            model2.mask_tokens[CH_VISION].float().unsqueeze(0)
            + model2.sensory_slot_emb[: model2.N_V].float()
        ).repeat(T, 1)
        torch.testing.assert_close(xv[0, v_idx], expected_vis, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(xv[0, v_idx], xv_zero[0, v_idx], atol=1e-6, rtol=0.0)
        self.assertEqual(float(out_v["l_v"].item()), 0.0)
        self.assertFalse(bool(out_v["has_v"].item()))
        self.assertTrue(bool(out_v["has_a2v"].item()))
        self.assertFalse(bool(out_v["has_v2a"].item()))
        self.assertGreater(float(out_v["l_a2v"].item()), 0.0)
        self.assertGreater(float(out_v["l_a2v_copy"].item()), 0.0)

        model2.zero_grad(set_to_none=True)
        out_v["l_a2v"].backward()
        aud_grads = [
            p.grad.abs().sum().item()
            for n, p in model2.named_parameters()
            if n.startswith("audio_mlf.") and p.grad is not None
        ]
        self.assertTrue(aud_grads, "audio_mlf produced no gradients")
        self.assertGreater(sum(aud_grads), 0.0,
                           "l_a2v must route gradient from masked vision predictions into Audio")

        # ---- Silent clip (avail_a=False): no fake-zero supervision ----
        out_silent = model.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=torch.zeros_like(a_ml),
            drop_a_mask=drop_a, avail_a_mask=torch.tensor([False]),
            avail_v_mask=avail_v, cross_modal_masked_flow=True,
            v_cut_cos_thresh=-1.0,
        )
        self.assertFalse(bool(out_silent["has_v2a"].item()))
        self.assertEqual(float(out_silent["l_v2a"].item()), 0.0)
        self.assertEqual(float(out_silent["l_v2a_copy"].item()), 0.0)
        self.assertTrue(torch.isfinite(out_silent["h"]).all())

        # ---- Default OFF: zero regressions on old outputs ----
        out_off = model.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_a_mask=drop_a, v_cut_cos_thresh=-1.0,
        )
        self.assertFalse(bool(out_off["has_v2a"].item()))
        self.assertFalse(bool(out_off["has_a2v"].item()))
        self.assertEqual(float(out_off["l_v2a"].item()), 0.0)
        self.assertEqual(float(out_off["l_a2v"].item()), 0.0)
        self.assertEqual(float(out_off["l_a"].item()), 0.0)

    def test_drop_text_in_mask_replaces_inputs_keeps_targets(self):
        model = self._model(seed=2)
        T = 4
        vp, a_ml, text = self._batch(T=T, B=1)
        _, _, w_idx = self._tick_layout(T, model.N_V, model.N_A, n_words=2)
        expected_word = (
            model.mask_tokens[CH_TEXT].float().unsqueeze(0)
            + model.w_subpos_emb[torch.tensor([1, 2])].float().repeat(T, 1)
        )
        out, x = self._capture_inputs(
            model, None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_a_mask=torch.tensor([True]),
            avail_a_mask=torch.tensor([True]),
            avail_v_mask=torch.tensor([True]),
            drop_text_in_mask=torch.tensor([True]),
            cross_modal_masked_flow=True, v_cut_cos_thresh=-1.0,
        )
        torch.testing.assert_close(x[0, w_idx], expected_word, atol=1e-6, rtol=0.0)

        # l_lm still scores the real target word sequence (word0, word1, eot per tick).
        labels = []
        for t in range(T):
            labels.extend(list(text[0][t]) + [0])
        h = out["h"]
        # All text slots in each tick (BOT + 2 words) carry those 3 labels in order.
        step = model.N_V + model.N_A + 3
        text_pos = []
        for t in range(T):
            base = t * step + model.N_V + model.N_A
            text_pos.extend(range(base, base + 3))
        logits = model.decode_lm_logits(h[0, torch.tensor(text_pos, device=h.device)])
        expected_lm = F.cross_entropy(logits.float(), torch.tensor(labels, device=h.device))
        torch.testing.assert_close(out["l_lm"].detach(), expected_lm.detach(), atol=1e-5, rtol=1e-5)

        model.zero_grad(set_to_none=True)
        out["l_lm"].backward()
        vis_grads = [
            p.grad.abs().sum().item()
            for n, p in model.named_parameters()
            if n.startswith("vision_resampler.") and p.grad is not None
        ]
        self.assertTrue(vis_grads, "vision_resampler produced no gradients")
        self.assertGreater(sum(vis_grads), 0.0,
                           "V -> W prediction with masked text inputs must train Vision")

    def test_train_cli_exposes_v15_flags(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/train_v12_pretrain_live.py"), "--help"],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in (
            "--cross-modal-masked-flow", "--xmodal-flow-weight",
            "--drop-text-input-prob", "--audio-skip-inject-layer",
        ):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
