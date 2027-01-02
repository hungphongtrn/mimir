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
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mimir.model import CH_AUDIO, CH_VISION  # noqa: E402
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    get_model_config,
    load_checkpoint_state_safe,
    resolve_model_config,
)
from mimir.wds_dataset import tokenize_tick_text  # noqa: E402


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

    def test_xmodal_v2a_separate_head_gradient_isolation(self):
        T = 4
        vp, a_ml, text = self._batch(T=T, B=1, seed=321)
        drop_a = torch.tensor([True])
        avail = torch.tensor([True])
        model = self._model(
            seed=6,
            modality_decoupled_norm=True,
            audio_ml_recon_weight=0.25,
            xmodal_v2a_separate_head=True,
        )
        self.assertIsNotNone(model.audio_ml_recon_head)
        self.assertIsNotNone(model.xmodal_v2a_state_head)
        out = model.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_a_mask=drop_a, avail_a_mask=avail, avail_v_mask=avail,
            cross_modal_masked_state=True, v_cut_cos_thresh=-1.0,
        )
        self.assertTrue(bool(out["has_v2a_state"].item()))
        self.assertTrue(bool(out["has_v2a_nce"].item()))
        audio_params = [(n, p) for n, p in model.named_parameters()
                        if n.startswith("audio_ml_recon_head.")]
        self.assertTrue(audio_params)
        for loss_name in ("l_v2a_state", "l_v2a_nce"):
            model.zero_grad(set_to_none=True)
            out[loss_name].backward(retain_graph=True)
            audio_grad = sum(
                0.0 if p.grad is None else float(p.grad.abs().sum().item())
                for _, p in audio_params
            )
            self.assertEqual(
                audio_grad, 0.0,
                f"{loss_name} leaked gradient into audio_ml_recon_head: {audio_grad}",
            )
            sep_grad, sep_found = self._grad_sum(model, ["xmodal_v2a_state_head."])
            self.assertTrue(sep_found)
            self.assertGreater(sep_grad, 0.0, f"{loss_name} -> xmodal_v2a_state_head missing")

        # Separate head also works when the shared Full-mode recon head is disabled.
        model_no_shared = self._model(
            seed=7,
            modality_decoupled_norm=True,
            audio_ml_recon_weight=0.0,
            xmodal_v2a_separate_head=True,
        )
        self.assertIsNone(model_no_shared.audio_ml_recon_head)
        self.assertIsNotNone(model_no_shared.xmodal_v2a_state_head)
        out2 = model_no_shared.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            drop_a_mask=drop_a, avail_a_mask=avail, avail_v_mask=avail,
            cross_modal_masked_state=True, v_cut_cos_thresh=-1.0,
        )
        self.assertTrue(bool(out2["has_v2a_state"].item()))
        self.assertGreater(float(out2["l_v2a_state"].item()), 0.0)

    def test_xmodal_a2v_centered_static_varying_and_zero_leakage(self):
        T = 4
        _, a_ml, text = self._batch(T=T, B=1, seed=555)
        drop_v = torch.tensor([True])
        avail = torch.tensor([True])
        model = self._model(seed=8)

        # 1) Static constant-frame clip: clip-centered target is all-zero -> cleanly
        # skipped with finite zero loss and no NaN.
        gen = torch.Generator().manual_seed(999)
        const_frame = torch.randn(1, 256, 768, generator=gen)
        vp_static = [const_frame.expand(T, -1, -1).contiguous()]
        out_static = model.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp_static, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_a_mask=avail, avail_v_mask=avail,
            cross_modal_masked_state=True, xmodal_a2v_centered=True,
            v_cut_cos_thresh=-1.0, return_xmodal_state_preds=True,
        )
        self.assertFalse(bool(out_static["has_a2v_state"].item()))
        self.assertFalse(bool(out_static["has_a2v_nce"].item()))
        self.assertTrue(torch.isfinite(out_static["l_a2v_state"]).item())
        self.assertTrue(torch.isfinite(out_static["l_a2v_nce"]).item())
        self.assertEqual(float(out_static["l_a2v_state"].item()), 0.0)
        self.assertEqual(tuple(out_static["xmodal_state_preds"]["a2v_pred_tick"].shape), (0, 768))

        # 2) Temporally varying clip: distinct unit-norm centered dynamics targets.
        vp_a = [torch.randn(T, 256, 768, generator=torch.Generator().manual_seed(101))]
        out_var = model.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp_a, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_a_mask=avail, avail_v_mask=avail,
            cross_modal_masked_state=True, xmodal_a2v_centered=True,
            v_cut_cos_thresh=-1.0, return_xmodal_state_preds=True,
        )
        self.assertTrue(bool(out_var["has_a2v_state"].item()))
        self.assertTrue(bool(out_var["has_a2v_nce"].item()))
        self.assertTrue(torch.isfinite(out_var["l_a2v_state"]).item())
        tgt = out_var["xmodal_state_preds"]["a2v_tgt_tick"].float()
        self.assertEqual(tuple(tgt.shape), (T, 768))
        self.assertEqual(tuple(out_var["xmodal_state_preds"]["a2v_pred_tick"].shape), (T, 768))
        norms = torch.linalg.vector_norm(tgt, dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-4, rtol=1e-4)
        pairwise = (tgt.unsqueeze(0) - tgt.unsqueeze(1)).abs().amax(dim=-1)
        self.assertGreater(float(pairwise.max().item()), 1e-3)
        # Exact formula check against clip-centered normalized visual dynamics.
        vt = model.patches_to_flow_target(vp_a[0])
        v_state = F.layer_norm(vt.float().mean(dim=1), (768,))
        v_dyn = v_state - v_state.mean(dim=0, keepdim=True)
        v_dyn = F.normalize(v_dyn, dim=-1, eps=1e-6)
        torch.testing.assert_close(tgt, v_dyn.float(), atol=1e-5, rtol=1e-5)

        # 3) Exact 0.0 vision-input leakage when drop_v=True under vision mutation.
        vp_b = [torch.randn(T, 256, 768, generator=torch.Generator().manual_seed(202))]
        out_a = model.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp_a, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_a_mask=avail, avail_v_mask=avail,
            cross_modal_masked_state=True, xmodal_a2v_centered=True,
            v_cut_cos_thresh=-1.0, return_xmodal_state_preds=True,
        )
        out_b = model.forward_batch(
            None, None, [T], text, 0,
            v_patches_list=vp_b, a_ml13=a_ml,
            drop_v_mask=drop_v, avail_a_mask=avail, avail_v_mask=avail,
            cross_modal_masked_state=True, xmodal_a2v_centered=True,
            v_cut_cos_thresh=-1.0, return_xmodal_state_preds=True,
        )
        diff_h = (out_a["h"] - out_b["h"]).abs().max().item()
        self.assertEqual(diff_h, 0.0, f"vision input leaked into hidden states: {diff_h}")
        diff_pred = (
            out_a["xmodal_state_preds"]["a2v_pred_tick"]
            - out_b["xmodal_state_preds"]["a2v_pred_tick"]
        ).abs().max().item()
        self.assertEqual(diff_pred, 0.0, f"vision input leaked into a2v preds: {diff_pred}")
        diff_tgt = (
            out_a["xmodal_state_preds"]["a2v_tgt_tick"]
            - out_b["xmodal_state_preds"]["a2v_tgt_tick"]
        ).abs().max().item()
        self.assertGreater(diff_tgt, 0.0)

    def test_preserve_leading_space_tokenize_tick_text(self):
        class _SpaceTok:
            def __init__(self):
                self.seen = []

            def encode(self, s, add_special_tokens=False):
                self.seen.append(s)
                prefix = 1 if s.startswith(" ") else 0
                return [prefix] + [ord(c) for c in s]

        raw = ["", "hello world", "again", "  indented"]
        tok_ref = _SpaceTok()
        expected_legacy = []
        for t in range(4):
            s = raw[t]
            expected_legacy.append(
                [] if not s.strip() else tok_ref.encode(s, add_special_tokens=False)
            )
        tok_legacy = _SpaceTok()
        legacy = tokenize_tick_text(tok_legacy, raw, num_ticks=4)
        self.assertEqual(legacy, expected_legacy)
        self.assertEqual(tok_legacy.seen, tok_ref.seen)

        tok_ls = _SpaceTok()
        out_ls = tokenize_tick_text(tok_ls, raw, num_ticks=4, preserve_leading_space=True)
        self.assertEqual(tok_ls.seen, ["hello world", " again", "  indented"])
        self.assertEqual(out_ls[0], [])
        # First emitted tick has no added leading space -> identical to legacy.
        self.assertEqual(out_ls[1], legacy[1])
        # Non-first tick gains the natural BPE leading space.
        self.assertNotEqual(out_ls[2], legacy[2])
        self.assertEqual(out_ls[2][0], 1)
        self.assertEqual(legacy[2][0], 0)
        # Existing leading whitespace is preserved, not doubled.
        self.assertEqual(out_ls[3], legacy[3])
        self.assertEqual(out_ls[3][0], 1)
        # Leading empty ticks do not mark the first word as non-first.
        tok2 = _SpaceTok()
        tokenize_tick_text(tok2, ["", "hello", "world"], 3, preserve_leading_space=True)
        self.assertEqual(tok2.seen, ["hello", " world"])

    def test_xmodal_separate_head_config_roundtrip(self):
        legacy = resolve_model_config({"state": {}})
        self.assertFalse(legacy["xmodal_v2a_separate_head"])
        cfg_args = resolve_model_config({"args": {"xmodal_v2a_separate_head": True}})
        self.assertTrue(cfg_args["xmodal_v2a_separate_head"])
        cfg_top = resolve_model_config({"config": {"xmodal_v2a_separate_head": True}})
        self.assertTrue(cfg_top["xmodal_v2a_separate_head"])
        self.assertEqual(get_model_config(cfg_args), resolve_model_config(cfg_args))
        m_sep = self._model(seed=9, xmodal_v2a_separate_head=True)
        self.assertTrue(any(k.startswith("xmodal_v2a_state_head.") for k in m_sep.state_dict()))
        cfg_state = resolve_model_config(
            {"state": {k: v for k, v in m_sep.state_dict().items()
                       if k.startswith("xmodal_v2a_state_head.")}}
        )
        self.assertTrue(cfg_state["xmodal_v2a_separate_head"])
        m_def = self._model(seed=10, vision_state_recon=False)
        self.assertFalse(any(k.startswith("xmodal_v2a_state_head.") for k in m_def.state_dict()))

    def test_live_xmodal_surprise_helper_contract(self):
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        import train_v12_pretrain_live as tl

        model = self._model(seed=12, xmodal_v2a_separate_head=True)
        T, B = 4, 2
        batch = {
            "v_patches_list": [torch.randn(T, 256, 768) for _ in range(B)],
            "a_ml13": torch.randn(B, T * model.N_A, 13, 768, dtype=torch.float16),
            "ticks_per_clip": [T, T],
            "tick_text_ids": [[[2, 3]] * T for _ in range(B)],
            "is_rt": torch.ones(B, dtype=torch.bool),
            "drop_a": torch.zeros(B, dtype=torch.bool),
            "pure_text_mask": [False] * B,
        }
        res = tl.evaluate_xmodal_surprise(
            model, [batch], 0, torch.device("cpu"), 768,
            max_clips=2, xmodal_a2v_centered=True,
        )
        for direction in ("v2a", "a2v"):
            self.assertEqual(res[direction]["n_clips"], 2)
            for key in ("sync_acc", "swap_auroc", "tick_r1"):
                val = res[direction][key]
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)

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
            "--xmodal-v2a-separate-head", "--xmodal-a2v-centered",
            "--xmodal-v2a-nce-weight", "--xmodal-a2v-nce-weight",
            "--leading-space-text",
        ):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
