#!/usr/bin/env python3
"""Unit tests for Mimir v13 Step 1 on-the-fly 12Hz/4-vis + delta + cross-modal pretrain."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_v12_pretrain_live as train  # noqa: E402
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
)


class _FakeTok:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        words = str(text).split()
        out = []
        for w in words:
            out.extend([(abs(hash(w)) % 40) + 2, (abs(hash(w + "x")) % 40) + 2])
        return out or [2]


def _save_tiny_llama(tmpdir: str):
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


class TestStep1ModelExtensions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _save_tiny_llama(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _model(self, seed: int = 0, **kwargs) -> MimirV12Live:
        torch.manual_seed(seed)
        return MimirV12Live(
            hf_model_name=self.tmp.name,
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler=kwargs.pop("vision_resampler", "v1"),
            **kwargs,
        ).float()

    def _batch(self, T: int = 4, B: int = 1):
        torch.manual_seed(123)
        patches = [torch.randn(T, 256, 768) for _ in range(B)]
        a_feats = torch.randn(B, T * 24, 768)
        tick_text = [[[2, 3, 4][: max(1, (t % 3) + 1)] for t in range(T)] for _ in range(B)]
        return patches, a_feats, tick_text

    def test_audio_target_hz_pooling_exact_and_fallback(self):
        self.assertEqual(self._model(audio_target_hz=0.0).N_A, 12)
        m12 = self._model(audio_target_hz=12.0)
        m8 = self._model(audio_target_hz=8.0)
        m10 = self._model(audio_target_hz=10.0)
        self.assertEqual(m12.N_A, 6)
        self.assertEqual(m8.N_A, 4)
        self.assertEqual(m10.N_A, 5)
        self.assertEqual(m12.N_SENSORY, m12.N_V + 6)
        T = 3
        h48 = torch.randn(1, T * 24, 768)
        for model, k in [(m12, 4), (m8, 6)]:
            a_in = model.audio_tokens_from_h48(h48, T)
            self.assertEqual(tuple(a_in.shape), (1, T, model.N_A, model.d_model))
            tgt = model.audio_target_from_h48(h48, T)
            manual = F.avg_pool1d(h48.transpose(1, 2), kernel_size=k, stride=k).transpose(1, 2)
            manual = F.layer_norm(manual, (768,)).view(1, T, model.N_A, 768)
            self.assertTrue(torch.allclose(tgt, manual, atol=1e-5))
        # non-integer ratio uses area interpolate fallback and stays finite
        a10 = m10.audio_tokens_from_h48(h48, T)
        self.assertEqual(tuple(a10.shape), (1, T, 5, m10.d_model))
        self.assertTrue(torch.isfinite(m10.audio_target_from_h48(h48, T)).all())

    def test_vision_queries_4_and_pool2x2_forward(self):
        patches, a_feats, tick_text = self._batch(T=3)
        for kwargs in [
            {"vision_num_queries": 4, "vision_pool_mode": "fovea", "vision_resampler": "v1"},
            {"vision_num_queries": 4, "vision_pool_mode": "fovea", "vision_resampler": "v2"},
            {"vision_num_queries": 4, "vision_pool_mode": "pool2x2", "vision_resampler": "v1"},
        ]:
            model = self._model(**kwargs)
            self.assertEqual(model.N_V, 4)
            v_toks, _ = model.vision_tokens_from_patches(patches[0])
            self.assertEqual(tuple(v_toks.shape), (3, 4, model.d_model))
            self.assertEqual(tuple(model.patches_to_flow_target(patches[0]).shape), (3, 4, 768))
            out = model.forward_batch(
                None, None, [3], tick_text, 0,
                v_patches_list=patches, a_feats=a_feats,
                v_cut_cos_thresh=-1.0,
            )
            self.assertTrue(torch.isfinite(out["l_lm"]))
            self.assertTrue(torch.isfinite(out["l_v"]))
            self.assertTrue(torch.isfinite(out["l_a"]))
        # pool2x2 must require 4 queries
        with self.assertRaises(ValueError):
            self._model(vision_num_queries=16, vision_pool_mode="pool2x2")

    def test_delta_flow_horizons_1_2_and_copy_skill(self):
        T = 6
        patches, a_feats, tick_text = self._batch(T=T)
        model = self._model(
            audio_target_hz=12.0, vision_num_queries=4,
            delta_flow_target=True, flow_horizons="1,2",
        )
        # normalize_delta produces unit RMS per token
        d = torch.randn(5, 768)
        nd = MimirV12Live.normalize_delta(d)
        rms = nd.pow(2).mean(-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-4))
        calls = []
        orig = model.flow_loss
        def counting(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)
        model.flow_loss = counting
        out = model.forward_batch(
            None, None, [T], tick_text, 0,
            v_patches_list=patches, a_feats=a_feats, v_cut_cos_thresh=-1.0,
        )
        # horizon loop calls vision flow_head for h=1,h=2 and audio flow_head for h=1,h=2
        self.assertEqual(len(calls), 4, f"expected 4 flow_loss calls for 2 horizons x 2 modalities, got {len(calls)}")
        for k in ("l_v", "l_a", "l_v_copy", "l_a_copy"):
            self.assertTrue(torch.isfinite(out[k]), k)
            self.assertGreater(float(out[k]), 0.0, k)
        loss = 1.0 * out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"]
        loss.backward()
        self.assertIsNotNone(model.vision_flow_head.out_proj.weight.grad)
        self.assertGreater(float(model.vision_flow_head.out_proj.weight.grad.abs().sum()), 0.0)
        # Default horizons=1 legacy: exactly 2 flow_loss calls
        model2 = self._model(seed=2)
        calls2 = []
        orig2 = model2.flow_loss
        def counting2(*args, **kwargs):
            calls2.append(1)
            return orig2(*args, **kwargs)
        model2.flow_loss = counting2
        out2 = model2.forward_batch(None, None, [T], tick_text, 0, v_patches_list=patches, a_feats=a_feats, v_cut_cos_thresh=-1.0)
        self.assertEqual(len(calls2), 2)
        self.assertFalse(out2["l_a_horizon"] if not torch.is_tensor(out2["l_a_horizon"]) else bool(out2["l_a_horizon"].item()))

    def test_cross_modal_infonce_and_pair_swap_grads(self):
        T = 6
        B = 2
        patches, a_feats, tick_text = self._batch(T=T, B=B)
        model = self._model(
            audio_target_hz=12.0, vision_num_queries=4,
            delta_flow_target=True, flow_horizons="1,2",
            cross_modal_infonce_weight=0.5, pair_swap_weight=0.25,
        )
        out = model.forward_batch(
            None, None, [T] * B, tick_text, 0,
            v_patches_list=patches, a_feats=a_feats, v_cut_cos_thresh=-1.0,
            drop_v_mask=torch.zeros(B, dtype=torch.bool),
            drop_a_mask=torch.zeros(B, dtype=torch.bool),
        )
        self.assertTrue(torch.isfinite(out["l_infonce"]))
        self.assertTrue(torch.isfinite(out["l_pair_swap"]))
        self.assertGreater(float(out["l_infonce"]), 0.0)
        self.assertGreater(float(out["l_pair_swap"]), 0.0)
        loss = (1.0 * out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"]
                + 0.5 * out["l_infonce"] + 0.25 * out["l_pair_swap"])
        loss.backward()
        for name in ("v_infonce_proj.1.weight", "a_infonce_proj.1.weight", "pair_swap_head.3.weight"):
            p = dict(model.named_parameters())[name]
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, name)
        # default off adds zero extra modules (backward compatible state_dict)
        default_m = self._model(seed=9)
        self.assertFalse(any("infonce" in k or "pair_swap" in k for k in default_m.state_dict().keys()))

    def test_modality_decoupled_norm_and_lora_flag(self):
        default_m = self._model(seed=1)
        self.assertFalse(any(k.startswith("modality_") for k in default_m.state_dict()))
        T = 3
        patches, a_feats, tick_text = self._batch(T=T)
        m = self._model(seed=1, modality_decoupled_norm=True, modality_lora_rank=4, audio_target_hz=12.0, vision_num_queries=4)
        self.assertTrue(hasattr(m, "modality_norms"))
        self.assertTrue(hasattr(m, "modality_lora_down"))
        out = m.forward_batch(None, None, [T], tick_text, 0, v_patches_list=patches, a_feats=a_feats, v_cut_cos_thresh=-1.0)
        loss = out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"]
        loss.backward()
        for name in ("modality_norms.0.weight", "modality_norms.1.weight", "modality_norms.2.weight",
                     "modality_lora_up.0.weight", "modality_lora_up.1.weight", "modality_lora_up.2.weight"):
            p = dict(m.named_parameters())[name]
            self.assertIsNotNone(p.grad, name)

    def test_pure_text_zero_sensory_tokens_forward(self):
        model = self._model(seed=0)
        tick_text = [[[2, 3, 4], [5, 6]], [[7, 8]]]
        out = model.forward_batch(
            None, None, [2, 1], tick_text, 0,
            pure_text_mask=[True, True], max_seq_len=128,
        )
        # Only text slots for the longest row: (1+3)+(1+2)=7
        self.assertEqual(out["h"].shape[1], 7)
        self.assertTrue(torch.isfinite(out["l_lm"]))
        self.assertGreater(float(out["l_lm"]), 0.0)
        self.assertEqual(float(out["l_v"]), 0.0)
        self.assertEqual(float(out["l_a"]), 0.0)
        out["l_lm"].backward()
        self.assertIsNotNone(model.llm.lm_head.weight.grad)

    def test_text_mix_dataset_jsonl_parquet_dir_and_ratio(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            jsonl = p / "text.jsonl"
            jsonl.write_text(
                "\n".join(json.dumps({"messages": [{"role": "user", "content": f"Q{i} hello world"},
                                                    {"role": "assistant", "content": f"A{i} answer"}]}) for i in range(10)) + "\n",
                encoding="utf-8",
            )
            import pyarrow as pa
            import pyarrow.parquet as pq
            pq_dir = p / "smol_smoltalk"
            pq_dir.mkdir()
            table = pa.Table.from_pylist([
                {"messages": [{"role": "user", "content": f"Pq question {i}"},
                              {"role": "assistant", "content": "Pq answer text."}]} for i in range(6)
            ])
            pq.write_table(table, pq_dir / "train-00000-of-00001.parquet")
            tok = _FakeTok()
            for src in (str(jsonl), str(pq_dir), str(pq_dir / "train-00000-of-00001.parquet")):
                ds = train.TextMixDataset(src, tok, num_ticks=8, max_w_per_tick=4, length=16)
                sample = ds[0]
                self.assertTrue(sample["pure_text"])
                self.assertGreater(len(sample["tick_text"]), 0)
                self.assertTrue(all(len(c) <= 4 for c in sample["tick_text"]))
                # also verify the store itself
                import random
                txt = train.TextRecordStore(src).sample_text(random.Random(0))
                self.assertGreater(len(txt.strip()), 0)

            class _MediaDS:
                def __len__(self): return 100
                def __getitem__(self, i): return {"media": i, "pure_text": False}
            text_ds = train.TextMixDataset(str(jsonl), tok, num_ticks=4, max_w_per_tick=4, length=100)
            mixed10 = train.MixedTextDataset(_MediaDS(), text_ds, 0.10)
            texts = sum(1 for i in range(100) if mixed10[i].get("pure_text"))
            self.assertEqual(texts, 10)
            mixed1 = train.MixedTextDataset(_MediaDS(), text_ds, 1.0)
            self.assertTrue(all(mixed1[i].get("pure_text") for i in range(20)))
            mixed0 = train.MixedTextDataset(_MediaDS(), text_ds, 0.0)
            self.assertTrue(all(not mixed0[i].get("pure_text") for i in range(20)))

    def test_resume_warm_start_partial_shapes(self):
        old = self._model(seed=4)
        old_state = {k: v.detach().clone() for k, v in old.state_dict().items()}
        ckpt = {
            "step": 6500,
            "args": {"vision_resampler": "v1", "llm": self.tmp.name},
            "resampler_version": "v1",
            "state": old_state,
        }
        new = self._model(
            seed=5, audio_target_hz=12.0, vision_num_queries=4,
            delta_flow_target=True, flow_horizons="1,2",
            cross_modal_infonce_weight=0.5, pair_swap_weight=0.25,
            modality_decoupled_norm=True,
        )
        info = load_checkpoint_state_safe(new, old_state, ckpt_resampler_version="v1")
        self.assertGreater(info["skipped_shape_count"], 0)
        self.assertGreater(info["loaded_non_resampler"], 0)
        self.assertGreater(info["missing_required_count"], 0)
        # LLM backbone weights loaded exactly despite new adapters/shapes
        self.assertTrue(torch.equal(
            new.state_dict()["llm.model.layers.0.self_attn.q_proj.weight"],
            old_state["llm.model.layers.0.self_attn.q_proj.weight"],
        ))
        cfg = resolve_model_config({"args": {**ckpt["args"]}})
        self.assertEqual(cfg["vision_num_queries"], 16)

    def test_step1_cli_flags_exposed_defaults_preserved(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/train_v12_pretrain_live.py"), "--help"],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in [
            "--audio-target-hz", "--vision-num-queries", "--vision-pool-mode",
            "--delta-flow-target", "--flow-horizons", "--cross-modal-infonce-weight",
            "--pair-swap-weight", "--text-mix-ratio", "--text-jsonl", "--text-path",
            "--modality-decoupled-norm", "--modality-lora-rank",
        ]:
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
