#!/usr/bin/env python3
"""Unit tests for FovealAttentionResamplerV2 + clean v1->v2 warm-swap resume."""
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

from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    is_backbone_active,
    load_checkpoint_state_safe,
    query_diversity_loss,
    resolve_resampler_version,
)


def _save_tiny_llama(tmpdir: str) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmpdir)


class TestFovealAttentionResamplerV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _save_tiny_llama(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _make_model(self, resampler: str, seed: int = 0) -> MimirV12Live:
        torch.manual_seed(seed)
        model = MimirV12Live(
            hf_model_name=self.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler=resampler,
        )
        return model.float()

    @staticmethod
    def _mean_pairwise_cosine(tokens: torch.Tensor) -> float:
        """tokens: [..., Q, D] -> mean off-diagonal pairwise cosine over Q."""
        q = tokens.shape[-2]
        x = F.normalize(tokens.float().reshape(-1, q, tokens.shape[-1]), dim=-1, eps=1e-12)
        sim = torch.bmm(x, x.transpose(1, 2))
        eye = torch.eye(q, device=x.device, dtype=torch.bool).unsqueeze(0)
        off = sim.masked_select(~eye)
        return float(off.mean().item())

    def test_v2_initializes_with_low_pairwise_query_cosine(self):
        model = self._make_model("v2", seed=7).eval()
        self.assertEqual(model.vision_resampler_version, "v2")
        g = torch.Generator().manual_seed(123)
        patches = torch.randn(4, 256, 768, generator=g)
        with torch.no_grad():
            out, attn2 = model.vision_resampler(patches, return_attn=True)
        self.assertEqual(tuple(out.shape), (4, 16, 64))
        self.assertEqual(tuple(attn2.shape), (4, 16, 256))
        out_cos = self._mean_pairwise_cosine(out)
        raw_q_cos = self._mean_pairwise_cosine(model.vision_resampler.queries.expand(4, -1, -1))
        self.assertLess(out_cos, 0.35, f"v2 output query cosine too high: {out_cos}")
        self.assertLess(raw_q_cos, 0.35, f"v2 raw query cosine too high: {raw_q_cos}")

        # Anchor skip is live and connected (changing the residual gate changes output).
        before = out
        with torch.no_grad():
            model.vision_resampler.anchor_gate.mul_(0.0)
            after = model.vision_resampler(patches)
        self.assertGreater(float((before - after).abs().max().item()), 1e-5)

    def test_v1_to_v2_resume_loads_all_llm_audio_flow_weights(self):
        v1 = self._make_model("v1", seed=11).eval()
        state_v1 = {k: v.detach().clone() for k, v in v1.state_dict().items()}

        # Metadata-less legacy checkpoint must resolve to v1.
        self.assertEqual(resolve_resampler_version({"state": state_v1}), "v1")
        ckpt = {
            "step": 6500,
            "args": {"vision_resampler": "v1"},
            "resampler_version": "v1",
            "state": state_v1,
        }
        self.assertEqual(resolve_resampler_version(ckpt), "v1")

        v2 = self._make_model("v2", seed=22).eval()
        info = load_checkpoint_state_safe(v2, ckpt["state"], ckpt_resampler_version="v1")

        self.assertTrue(info["resampler_changed"])
        self.assertEqual(info["src_resampler_version"], "v1")
        self.assertEqual(info["target_resampler_version"], "v2")
        self.assertGreater(info["skipped_resampler_count"], 0)
        self.assertGreater(info["missing_resampler_count"], 0)
        self.assertEqual(info["skipped_shape_count"], 0)
        self.assertEqual(info["missing_required_count"], 0)
        self.assertEqual(info["skipped_unexpected_count"], 0)

        v2_sd = v2.state_dict()
        non_resampler_keys = [k for k in v2_sd if not k.startswith("vision_resampler.")]
        self.assertEqual(info["loaded_non_resampler"], len(non_resampler_keys))
        for k in non_resampler_keys:
            self.assertTrue(torch.equal(v2_sd[k], state_v1[k]), f"weight mismatch after v1->v2 resume: {k}")
        # Sanity: LLM + audio + both flow heads are present in the loaded set.
        for prefix in ("llm.", "audio_conv.", "audio_proj.", "vision_flow_head.", "audio_flow_head."):
            self.assertTrue(any(k.startswith(prefix) for k in non_resampler_keys), prefix)

        # v2 -> v2 resume should load resampler weights too.
        v2b = self._make_model("v2", seed=33).eval()
        state_v2 = {k: v.detach().clone() for k, v in v2.state_dict().items()}
        info_v2 = load_checkpoint_state_safe(v2b, state_v2, ckpt_resampler_version="v2")
        self.assertFalse(info_v2["resampler_changed"])
        self.assertEqual(info_v2["skipped_resampler_count"], 0)
        self.assertEqual(info_v2["missing_required_count"], 0)
        self.assertEqual(info_v2["missing_resampler_count"], 0)
        self.assertEqual(info_v2["loaded"], len(state_v2))

    def test_150_step_relative_adapter_warmup_freezes_then_unfreezes_llm(self):
        start_step = 6500
        warmup = 150
        freeze_backbone_steps = 300
        # First 150 steps after start_step: frozen; step start_step+151: unfrozen.
        statuses = [
            is_backbone_active(
                step,
                start_step=start_step,
                freeze_backbone_steps=freeze_backbone_steps,
                warmup_adapter_steps=warmup,
            )
            for step in range(start_step + 1, start_step + warmup + 3)
        ]
        self.assertEqual(len(statuses), warmup + 2)
        self.assertTrue(all(s is False for s in statuses[:warmup]))
        self.assertTrue(all(s is True for s in statuses[warmup:]))

        # Mirror the trainer loop: llm.* params toggle requires_grad from schedule.
        llm_p = [torch.nn.Parameter(torch.zeros(2))]
        new_p = [torch.nn.Parameter(torch.zeros(2))]
        seen = {}
        for step in range(start_step + 1, start_step + warmup + 2):
            active = is_backbone_active(step, start_step, freeze_backbone_steps, warmup)
            for p in llm_p:
                p.requires_grad = active
            seen[step] = (active, llm_p[0].requires_grad)
        self.assertTrue(all(not v[1] for k, v in seen.items() if k <= start_step + warmup))
        self.assertTrue(seen[start_step + warmup + 1][1])

    def test_query_diversity_loss_and_v2_forward_batch(self):
        # Identical attention rows -> cos=1 -> loss=1; orthogonal rows -> loss=0.
        same = torch.softmax(torch.zeros(2, 16, 8), dim=-1)
        self.assertAlmostEqual(float(query_diversity_loss(same).item()), 1.0, places=5)
        eye = torch.eye(16).unsqueeze(0).repeat(2, 1, 1)
        self.assertLess(float(query_diversity_loss(eye).item()), 1e-6)

        model = self._make_model("v2", seed=5).train()
        T = 2
        patches = torch.randn(1, T, 256, 768)
        a_feats = torch.randn(1, T * 24, 768)
        tick_text = [[[2, 3], [4, 5]]]
        out = model.forward_batch(
            None,
            None,
            [T],
            tick_text,
            1,
            v_patches_list=[patches[0]],
            a_feats=a_feats,
            v_query_div_weight=0.02,
        )
        self.assertIn("l_v_div", out)
        div = float(out["l_v_div"].item())
        self.assertTrue(0.0 <= div <= 1.0, div)
        self.assertGreater(div, 0.0)
        loss = out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"] + 0.02 * out["l_v_div"]
        loss.backward()
        self.assertIsNotNone(model.vision_resampler.anchor_gate.grad)
        self.assertGreater(float(model.vision_resampler.anchor_gate.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
