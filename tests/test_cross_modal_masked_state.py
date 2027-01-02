#!/usr/bin/env python3
"""Unit tests for Mimir v15b cross-modal masked STATE prediction (mimir-23)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mimir.model import CH_AUDIO, CH_VISION  # noqa: E402
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
)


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


class TestCrossModalMaskedState(unittest.TestCase):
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
            vision_state_recon=True,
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
        step = n_v + n_a + 1 + n_words
        v_idx, a_idx = [], []
        for t in range(T):
            base = t * step
            v_idx.extend(range(base, base + n_v))
            a_idx.extend(range(base + n_v, base + n_v + n_a))
        return torch.tensor(v_idx), torch.tensor(a_idx)

    def test_zero_audio_input_leakage_v2a_state(self):
        model = self._model(seed=0)
        T = 4
        vp, a_ml, text = self._batch(T=T, B=1)
        v_idx, a_idx = self._tick_layout(T, model.N_V, model.N_A)
        expected_aud = (
            model.mask_tokens[CH_AUDIO].float().unsqueeze(0)
            + model.sensory_slot_emb[model.N_V : model.N_SENSORY].float()
        ).repeat(T, 1)
        drop_a = torch.tensor([True])
        avail_a = torch.tensor([True])
        avail_v = torch.tensor([True])
        out_zero, x_zero = self._capture_inputs(
            model, None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=torch.zeros_like(a_ml),
            drop_a_mask=drop_a, avail_a_mask=avail_a, avail_v_mask=avail_v,
            cross_modal_masked_state=True, v_cut_cos_thresh=-1.0,
            return_xmodal_state_preds=True,
        )
        out_real, x_real = self._capture_inputs(
            model, None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_a_mask=drop_a, avail_a_mask=avail_a, avail_v_mask=avail_v,
            cross_modal_masked_state=True, v_cut_cos_thresh=-1.0,
            return_xmodal_state_preds=True,
        )
        # Audio input slots are exactly m_aud regardless of real target audio.
        torch.testing.assert_close(x_real[0, a_idx], expected_aud, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(x_real[0, a_idx], x_zero[0, a_idx], atol=1e-6, rtol=0.0)
        self.assertTrue(bool(out_real["has_v2a_state"].item()))
        self.assertFalse(bool(out_real["has_a2v_state"].item()))
        self.assertTrue(bool(out_real["has_v2a_nce"].item()))
        self.assertFalse(bool(out_real["has_a2v_nce"].item()))
        self.assertFalse(bool(out_real["has_a"].item()))
        self.assertEqual(float(out_real["l_a"].item()), 0.0)
        self.assertGreater(float(out_real["l_v2a_state"].item()), 0.0)
        self.assertGreater(float(out_real["l_v2a_nce"].item()), 0.0)
        # Mutating raw WavLM target features when drop_a=True must not alter h/pred at all.
        diff_h = (out_real["h"] - out_zero["h"]).abs().max().item()
        self.assertEqual(diff_h, 0.0, f"audio input leaked into hidden states: {diff_h}")
        pred_real = out_real["xmodal_state_preds"]["v2a_pred_tick"]
        pred_zero = out_zero["xmodal_state_preds"]["v2a_pred_tick"]
        self.assertEqual(tuple(pred_real.shape), (T, 768))
        self.assertEqual(tuple(out_real["xmodal_state_preds"]["v2a_tgt_tick"].shape), (T, 768))
        self.assertEqual((pred_real - pred_zero).abs().max().item(), 0.0)
        self.assertEqual(
            out_real["xmodal_state_preds"]["v2a_meta"].tolist(),
            [[0, t] for t in range(T)],
        )
        # Target itself DID change (proves real target extraction while input stays masked).
        self.assertGreater(
            (out_real["xmodal_state_preds"]["v2a_tgt_tick"]
             - out_zero["xmodal_state_preds"]["v2a_tgt_tick"]).abs().max().item(),
            0.0,
        )

    def test_zero_vision_input_leakage_a2v_state(self):
        model = self._model(seed=1)
        T = 4
        vp, a_ml, text = self._batch(T=T, B=1, seed=456)
        v_idx, _ = self._tick_layout(T, model.N_V, model.N_A)
        expected_vis = (
            model.mask_tokens[CH_VISION].float().unsqueeze(0)
            + model.sensory_slot_emb[: model.N_V].float()
        ).repeat(T, 1)
        vp_zero = [torch.zeros_like(vp[0])]
        drop_v = torch.tensor([True])
        avail_v = torch.tensor([True])
        avail_a = torch.tensor([True])
        out_zero, x_zero = self._capture_inputs(
            model, None, None, [T], text, 0,
            v_patches_list=vp_zero, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_v_mask=avail_v, avail_a_mask=avail_a,
            cross_modal_masked_state=True, v_cut_cos_thresh=-1.0,
            return_xmodal_state_preds=True,
        )
        out_real, x_real = self._capture_inputs(
            model, None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_v_mask=avail_v, avail_a_mask=avail_a,
            cross_modal_masked_state=True, v_cut_cos_thresh=-1.0,
            return_xmodal_state_preds=True,
        )
        torch.testing.assert_close(x_real[0, v_idx], expected_vis, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(x_real[0, v_idx], x_zero[0, v_idx], atol=1e-6, rtol=0.0)
        self.assertTrue(bool(out_real["has_a2v_state"].item()))
        self.assertFalse(bool(out_real["has_v2a_state"].item()))
        self.assertTrue(bool(out_real["has_a2v_nce"].item()))
        self.assertFalse(bool(out_real["has_v2a_nce"].item()))
        self.assertFalse(bool(out_real["has_v"].item()))
        self.assertEqual(float(out_real["l_v"].item()), 0.0)
        self.assertGreater(float(out_real["l_a2v_state"].item()), 0.0)
        self.assertGreater(float(out_real["l_a2v_nce"].item()), 0.0)
        # Mutating vision patches when drop_v=True must not alter h/pred at all.
        diff_h = (out_real["h"] - out_zero["h"]).abs().max().item()
        self.assertEqual(diff_h, 0.0, f"vision input leaked into hidden states: {diff_h}")
        pred_real = out_real["xmodal_state_preds"]["a2v_pred_tick"]
        pred_zero = out_zero["xmodal_state_preds"]["a2v_pred_tick"]
        self.assertEqual(tuple(pred_real.shape), (T, 768))
        self.assertEqual(tuple(out_real["xmodal_state_preds"]["a2v_tgt_tick"].shape), (T, 768))
        self.assertEqual((pred_real - pred_zero).abs().max().item(), 0.0)
        self.assertEqual(
            out_real["xmodal_state_preds"]["a2v_meta"].tolist(),
            [[0, t] for t in range(T)],
        )
        self.assertGreater(
            (out_real["xmodal_state_preds"]["a2v_tgt_tick"]
             - out_zero["xmodal_state_preds"]["a2v_tgt_tick"]).abs().max().item(),
            0.0,
        )

    @staticmethod
    def _grad_sum(model: MimirV12Live, prefixes):
        total = 0.0
        found = False
        for n, p in model.named_parameters():
            if any(n.startswith(pref) for pref in prefixes) and p.grad is not None:
                found = True
                total += float(p.grad.abs().sum().item())
        return total, found

    def test_gradient_flow_state_and_nce_losses(self):
        T = 4
        vp, a_ml, text = self._batch(T=T, B=1, seed=789)
        drop_a = torch.tensor([True])
        drop_v = torch.tensor([True])
        avail = torch.tensor([True])

        # ---- V -> A_t: state MSE+cos and NCE route grads to audio recon head,
        # vision projector, and LLM ----
        model = self._model(seed=2, modality_decoupled_norm=True)
        out = model.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_a_mask=drop_a, avail_a_mask=avail, avail_v_mask=avail,
            cross_modal_masked_state=True, v_cut_cos_thresh=-1.0,
        )
        for loss_name in ("l_v2a_state", "l_v2a_nce"):
            model.zero_grad(set_to_none=True)
            out[loss_name].backward(retain_graph=True)
            head_grad, _ = self._grad_sum(model, ["audio_ml_recon_head."])
            proj_grad, _ = self._grad_sum(model, ["vision_resampler."])
            llm_grad, _ = self._grad_sum(model, ["llm."])
            self.assertGreater(head_grad, 0.0, f"{loss_name} -> audio_ml_recon_head missing")
            self.assertGreater(proj_grad, 0.0, f"{loss_name} -> vision_resampler missing")
            self.assertGreater(llm_grad, 0.0, f"{loss_name} -> LLM missing")

        # ---- A -> V_t: state MSE+cos and NCE route grads to vision state head,
        # audio MLF projector, and LLM ----
        model2 = self._model(seed=3, modality_decoupled_norm=True)
        out2 = model2.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_a_mask=avail, avail_v_mask=avail,
            cross_modal_masked_state=True, v_cut_cos_thresh=-1.0,
        )
        for loss_name in ("l_a2v_state", "l_a2v_nce"):
            model2.zero_grad(set_to_none=True)
            out2[loss_name].backward(retain_graph=True)
            head_grad, _ = self._grad_sum(model2, ["vision_state_recon_head."])
            proj_grad, _ = self._grad_sum(model2, ["audio_mlf."])
            llm_grad, _ = self._grad_sum(model2, ["llm."])
            self.assertGreater(head_grad, 0.0, f"{loss_name} -> vision_state_recon_head missing")
            self.assertGreater(proj_grad, 0.0, f"{loss_name} -> audio_mlf missing")
            self.assertGreater(llm_grad, 0.0, f"{loss_name} -> LLM missing")

    def test_backward_compatibility_and_config_resolution(self):
        # Default OFF: zero new parameters and exact old outputs.
        m_default = self._model(seed=4, vision_state_recon=False)
        self.assertIsNone(m_default.vision_state_recon_head)
        self.assertFalse(any(k.startswith("vision_state_recon_head.") for k in m_default.state_dict()))
        T = 3
        vp, a_ml, text = self._batch(T=T, B=1, seed=11)
        with torch.no_grad():
            torch.manual_seed(777)
            out_imp = m_default.forward_batch(
                None, None, [T], text, 0, v_patches_list=vp, a_ml13=a_ml,
                v_cut_cos_thresh=-1.0,
            )
            torch.manual_seed(777)
            out_exp = m_default.forward_batch(
                None, None, [T], text, 0, v_patches_list=vp, a_ml13=a_ml,
                v_cut_cos_thresh=-1.0, cross_modal_masked_state=False,
            )
        for k in ("h", "l_lm", "l_v", "l_a", "l_a_recon", "l_v2a", "l_a2v"):
            torch.testing.assert_close(out_imp[k], out_exp[k], atol=0.0, rtol=0.0)
        for k in ("l_v2a_state", "l_a2v_state", "l_v2a_nce", "l_a2v_nce"):
            self.assertEqual(float(out_imp[k].item()), 0.0)
        for k in ("has_v2a_state", "has_a2v_state", "has_v2a_nce", "has_a2v_nce"):
            self.assertFalse(bool(out_imp[k].item()))
        self.assertNotIn("xmodal_state_preds", out_imp)

        # Loading a legacy v14/v14.5 state_dict into the default model is exact.
        state = {k: v.cpu() for k, v in m_default.state_dict().items()}
        m_reload = self._model(seed=99, vision_state_recon=False)
        info = load_checkpoint_state_safe(m_reload, state)
        self.assertEqual(info["missing_required_count"], 0, info["missing_required_keys"])
        self.assertEqual(info["skipped_shape_count"], 0)
        m_reload.eval()
        with torch.no_grad():
            out_reload = m_reload.forward_batch(
                None, None, [T], text, 0, v_patches_list=vp, a_ml13=a_ml,
                v_cut_cos_thresh=-1.0,
            )
        torch.testing.assert_close(out_reload["h"], out_imp["h"], atol=0.0, rtol=0.0)

        # Config resolution: default false, args/state detection true.
        legacy = resolve_model_config({"state": {}})
        self.assertFalse(legacy["vision_state_recon"])
        cfg = resolve_model_config({"args": {"vision_state_recon": True}})
        self.assertTrue(cfg["vision_state_recon"])
        m_with_head = self._model(seed=5, vision_state_recon=True)
        cfg_state = resolve_model_config(
            {"state": {k: v for k, v in m_with_head.state_dict().items()
                       if k.startswith("vision_state_recon_head.")}}
        )
        self.assertTrue(cfg_state["vision_state_recon"])

    def test_train_cli_exposes_v15b_flags(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/train_v12_pretrain_live.py"), "--help"],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in (
            "--vision-state-recon", "--cross-modal-masked-state",
            "--xmodal-state-weight", "--xmodal-state-nce-weight",
            "--xmodal-state-nce-temp",
        ):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
