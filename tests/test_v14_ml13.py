#!/usr/bin/env python3
"""Unit + integration tests for Mimir v14 (all-13-layer WavLM SALMONN-2 MLF + delta + recon + skip)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import produce_v14_ml13_a4000 as prod14  # noqa: E402
import train_v12_pretrain_live as train  # noqa: E402
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
)


def _save_tiny_llama(tmpdir: str, vocab: int = 96):
    from transformers import LlamaConfig, LlamaForCausalLM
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
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, 96):
        vocab[f"tok{i}"] = i
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>",
        eos_token="</s>", pad_token="<unk>",
    )
    fast.save_pretrained(tmpdir)


class TestV14Model(unittest.TestCase):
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
            audio_ml_residual_skip=True,
        )
        defaults.update(kwargs)
        return MimirV12Live(**defaults).float()

    def _batch(self, T: int = 5, B: int = 1):
        torch.manual_seed(123)
        v_patches = [torch.randn(T, 256, 768) for _ in range(B)]
        a_ml13 = torch.randn(B, T * 6, 13, 768, dtype=torch.float16)
        tick_text = [[[2, 3, 4][: max(1, (t % 3) + 1)] for t in range(T)] for _ in range(B)]
        return v_patches, a_ml13, tick_text

    def test_v14_ml13_forward_backward_modality_dropout_pure_text(self):
        model = self._model()
        self.assertEqual(model.audio_num_layers, 13)
        self.assertEqual(model.N_A, 6)
        self.assertEqual(model.N_V, 4)
        self.assertEqual(model.N_SENSORY, 10)
        sd = model.state_dict()
        for key in (
            "audio_layer_norms.0.weight", "audio_mlf.0.weight", "audio_layer_emb.weight",
            "audio_ml_recon_head.weight", "audio_skip_proj.weight", "audio_skip_gate",
        ):
            self.assertIn(key, sd, key)
        self.assertAlmostEqual(float(model.audio_skip_gate.item()), 0.1, places=6)

        T, B = 5, 2
        vp, a_ml, text = self._batch(T=T, B=B)
        out = model.forward_batch(
            None, None, [T] * B, text, 0,
            v_patches_list=vp, a_ml13=a_ml,
            v_cut_cos_thresh=-1.0,
        )
        for k in ("l_lm", "l_v", "l_a", "l_a_recon", "l_v_copy", "l_a_copy"):
            self.assertTrue(torch.isfinite(out[k]), k)
            self.assertGreaterEqual(float(out[k].item()), 0.0, k)
        loss = (out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"]
                + 0.25 * out["l_a_recon"])
        loss.backward()
        named = dict(model.named_parameters())
        for name in (
            "audio_mlf.0.weight", "audio_layer_norms.0.weight", "audio_layer_emb.weight",
            "audio_ml_recon_head.weight", "audio_skip_proj.weight", "audio_skip_gate",
        ):
            p = named[name]
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, name)

        # Exact same packed token length as a 1-layer v12/v13 model (0 extra tokens).
        m1 = self._model(seed=1, audio_num_layers=1, audio_ml_target_mode="l12",
                         audio_ml_recon_weight=0.0, audio_ml_residual_skip=False)
        torch.manual_seed(99)
        a_feats = torch.randn(B, T * 24, 768)
        out1 = m1.forward_batch(
            None, None, [T] * B, text, 0,
            v_patches_list=vp, a_feats=a_feats,
            v_cut_cos_thresh=-1.0,
        )
        self.assertEqual(out["h"].shape, out1["h"].shape)
        # 5D [B,S,N_A,L,768] and alias kwarg a_ml13_12hz also accepted.
        out_5d = model.forward_batch(
            None, None, [T] * B, text, 0,
            v_patches_list=vp,
            a_ml13_12hz=a_ml.reshape(B, T, 6, 13, 768),
            v_cut_cos_thresh=-1.0,
        )
        self.assertTrue(torch.isfinite(out_5d["l_a"]))
        self.assertEqual(out_5d["h"].shape, out["h"].shape)

        # Audio modality dropout -> recon/audio flow masked out; no NaNs.
        model.eval()
        drop_a = torch.ones(B, dtype=torch.bool)
        out_da = model.forward_batch(
            None, None, [T] * B, text, 0,
            v_patches_list=vp, a_ml13=a_ml, drop_a_mask=drop_a,
            v_cut_cos_thresh=-1.0,
        )
        self.assertFalse(bool(out_da["has_a"].item()))
        self.assertEqual(float(out_da["l_a"].item()), 0.0)
        self.assertEqual(float(out_da["l_a_recon"].item()), 0.0)
        self.assertTrue(torch.isfinite(out_da["h"]).all())

        drop_v = torch.ones(B, dtype=torch.bool)
        out_dv = model.forward_batch(
            None, None, [T] * B, text, 0,
            v_patches_list=vp, a_ml13=a_ml, drop_v_mask=drop_v,
            v_cut_cos_thresh=-1.0,
        )
        self.assertFalse(bool(out_dv["has_v"].item()))
        self.assertEqual(float(out_dv["l_v"].item()), 0.0)
        self.assertTrue(torch.isfinite(out_dv["h"]).all())

        # Pure-text batch: zero sensory slots, zero audio recon/flow, backward clean.
        model.train()
        text_pt = [[[2, 3], [4]]]
        out_pt = model.forward_batch(
            None, None, [2], text_pt, 0,
            pure_text_mask=[True], max_seq_len=128, a_ml13=a_ml[:1],
        )
        self.assertEqual(out_pt["h"].shape[1], (1 + 2) + (1 + 1))
        self.assertEqual(float(out_pt["l_a"].item()), 0.0)
        self.assertEqual(float(out_pt["l_a_recon"].item()), 0.0)
        self.assertEqual(float(out_pt["l_v"].item()), 0.0)
        self.assertTrue(torch.isfinite(out_pt["l_lm"]))
        self.assertTrue(torch.isfinite(out_pt["h"]).all())
        out_pt["l_lm"].backward()

    def test_audio_layer_sampling_trains_all_13_layers(self):
        model = self._model()
        model.train()
        seen = set()
        for _ in range(80):
            sel = model.select_audio_ml_layers(torch.device("cpu"))
            self.assertEqual(len(sel), 3)
            seen.update(sel)
        self.assertEqual(seen, set(range(13)))
        model.eval()
        self.assertEqual(model.select_audio_ml_layers(torch.device("cpu")), model.select_audio_ml_layers(torch.device("cpu")))
        self.assertEqual(len(model.select_audio_ml_layers(torch.device("cpu"))), 3)

    def test_resolve_model_config_roundtrip_and_backward_compat(self):
        model = self._model(seed=3, flow_horizons="1,2")
        state = {k: v.cpu() for k, v in model.state_dict().items()}
        args = {
            "llm": self.tmp.name,
            "vision_resampler": "v1",
            "audio_target_hz": 12.0,
            "vision_num_queries": 4,
            "vision_pool_mode": "fovea",
            "delta_flow_target": True,
            "flow_horizons": "1,2",
            "audio_num_layers": 13,
            "audio_ml_target_mode": "all",
            "audio_ml_sample_layers": 3,
            "audio_ml_recon_weight": 0.25,
            "audio_ml_residual_skip": True,
        }
        cfg = resolve_model_config({"args": args})
        self.assertEqual(cfg["audio_num_layers"], 13)
        self.assertEqual(cfg["audio_ml_target_mode"], "all")
        self.assertEqual(cfg["audio_ml_sample_layers"], 3)
        self.assertAlmostEqual(cfg["audio_ml_recon_weight"], 0.25)
        self.assertTrue(cfg["audio_ml_residual_skip"])
        self.assertEqual(cfg["audio_target_hz"], 12.0)

        m2 = MimirV12Live(
            hf_model_name=cfg["llm"], load_frozen_encoders=False, grad_checkpoint=False,
            vision_resampler=cfg["vision_resampler"], audio_target_hz=cfg["audio_target_hz"],
            vision_num_queries=cfg["vision_num_queries"], vision_pool_mode=cfg["vision_pool_mode"],
            delta_flow_target=cfg["delta_flow_target"], flow_horizons=cfg["flow_horizons"],
            audio_num_layers=cfg["audio_num_layers"], audio_ml_target_mode=cfg["audio_ml_target_mode"],
            audio_ml_sample_layers=cfg["audio_ml_sample_layers"],
            audio_ml_recon_weight=cfg["audio_ml_recon_weight"],
            audio_ml_residual_skip=cfg["audio_ml_residual_skip"],
        ).float().eval()
        info = load_checkpoint_state_safe(m2, state)
        self.assertEqual(info["missing_required_count"], 0, info["missing_required_keys"])
        self.assertEqual(info["skipped_shape_count"], 0)
        probe_ckpt = {"state": state, "args": args, "config": {}}
        self.assertEqual(resolve_model_config(probe_ckpt)["audio_num_layers"], 13)

        # Deterministic hidden-state parity after save/load round trip.
        model.eval()
        vp, a_ml, text = self._batch(T=3, B=1)
        with torch.no_grad():
            h_a = model.forward_batch(None, None, [3], text, 0, v_patches_list=vp,
                                      a_ml13=a_ml, v_cut_cos_thresh=-1.0)["h"]
            h_b = m2.forward_batch(None, None, [3], text, 0, v_patches_list=vp,
                                   a_ml13=a_ml, v_cut_cos_thresh=-1.0)["h"]
        self.assertTrue(torch.allclose(h_a, h_b, atol=1e-5))

        # Legacy metadata-less checkpoints resolve to v12/v13 defaults.
        legacy = resolve_model_config({"state": {}})
        self.assertEqual(legacy["audio_num_layers"], 1)
        self.assertEqual(legacy["audio_ml_target_mode"], "l12")
        self.assertEqual(legacy["audio_ml_sample_layers"], 3)
        self.assertEqual(legacy["audio_ml_recon_weight"], 0.0)
        self.assertFalse(legacy["audio_ml_residual_skip"])
        self.assertEqual(legacy["audio_target_hz"], 0.0)
        # 13-layer checkpoint with omitted audio_target_hz defaults to 12 Hz.
        cfg_imp = resolve_model_config({"args": {"audio_num_layers": 13}})
        self.assertEqual(cfg_imp["audio_target_hz"], 12.0)
        # Default 1-layer model has no v14 modules in state_dict.
        m1 = self._model(seed=2, audio_num_layers=1, audio_ml_target_mode="l12",
                         audio_ml_recon_weight=0.0, audio_ml_residual_skip=False)
        self.assertFalse(any(k.startswith(("audio_layer_norms.", "audio_mlf.", "audio_layer_emb.",
                                           "audio_horizon_emb.", "audio_ml_recon_head.",
                                           "audio_skip_proj.", "audio_skip_norm."))
                             for k in m1.state_dict()))

    def test_phase0_shift_time_tokens_3d_safety(self):
        import eval_v12_phase0_diagnostics as diag
        x = torch.arange(5 * 6 * 4, dtype=torch.float32).reshape(5, 6, 4)
        pad = torch.full((4,), -1.0)
        shifted = diag._shift_time_tokens(x, 2, pad)
        self.assertEqual(tuple(shifted.shape), (5, 6, 4))
        self.assertTrue(torch.equal(shifted[:2], pad.view(1, 1, 4).expand(2, 6, 4)))
        self.assertTrue(torch.equal(shifted[2:], x[:3]))
        x2 = torch.randn(4, 8)
        s2 = diag._shift_time_tokens(x2, -1, torch.zeros(8))
        self.assertEqual(tuple(s2.shape), (4, 8))
        self.assertTrue(torch.equal(s2[:3], x2[1:]))


class TestV14Producer(unittest.TestCase):
    def test_parse_args_defaults_and_fast_preset(self):
        a = prod14.parse_args([])
        self.assertEqual(a.cache_dir, "data/v14_ml13_cache")
        self.assertEqual(a.datasets, "realtalk,multidialog,seamless_interaction,finevideo")
        self.assertEqual(a.decode_workers, 2)
        self.assertEqual(a.decode_prefetch, 4)
        self.assertFalse(a.smoke_test)
        self.assertEqual(a.frame_batch, 16)
        self.assertEqual(a.audio_batch, 4)
        b = prod14.parse_args(["--fast-a4000"])
        self.assertEqual(b.frame_batch, 128)
        self.assertEqual(b.audio_batch, 32)
        self.assertEqual(b.decode_workers, 4)
        self.assertEqual(b.decode_prefetch, 8)
        c = prod14.parse_args(["--fast-a4000", "--audio-batch", "8", "--decode-workers", "1"])
        self.assertEqual(c.audio_batch, 8)
        self.assertEqual(c.decode_workers, 1)

    def test_producer_smoke_test_cli(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/produce_v14_ml13_a4000.py"), "--smoke-test"],
            capture_output=True, text=True, timeout=600,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("[v14-smoke] OK", proc.stdout)


class TestV14ProducerConsumerTrainSmoke(unittest.TestCase):
    def test_shard_to_two_step_train_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "v14_ml13_cache"
            tiny_dir = root / "tiny_llama"
            _save_tiny_llama(str(tiny_dir))
            out_dir = root / "out"

            class _FakeEncoder:
                def encode_vision(self, frames_list):
                    return [torch.randn(int(f.shape[0]), 256, 768).to(torch.float16)
                            if f is not None and int(f.shape[0]) > 0 else None for f in frames_list]

                def encode_audio_ml13(self, wavs, ticks_list):
                    return [torch.randn(int(T) * 6, 13, 768).to(torch.float16)
                            if w is not None else None for w, T in zip(wavs, ticks_list)]

            T = 4
            for ds, nclips in (("realtalk", 4), ("realtalk_val", 2)):
                writer = prod14.ShardWriter(cache, ds, clips_per_shard=16)
                stats = prod14.Stats([ds])
                buf = []
                for i in range(nclips):
                    buf.append({
                        "clip_id": f"{ds}_{i}",
                        "source": ds,
                        "video_id": f"vid_{i}",
                        "has_vision": True,
                        "has_audio": True,
                        "drop_a": False,
                        "num_ticks": T,
                        "tick_text": [[2, 3], [4], [5, 6], [7]],
                        "transcript": "smoke",
                        "frames": torch.zeros(T, 3, 224, 224),
                        "wav": np.zeros(T * 8000, dtype=np.float32),
                    })
                torch.manual_seed(hash(ds) % 1000)
                prod14.encode_and_add_v14(buf, writer, _FakeEncoder(), stats, torch.device("cpu"))
                entry = writer.flush() or (writer.shards[-1] if writer.shards else None)
                self.assertIsNotNone(entry)

            proc = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts/train_v12_pretrain_live.py"),
                    "--llm", str(tiny_dir),
                    "--cache-dir", str(cache),
                    "--mix", "realtalk:1.0",
                    "--steps", "2", "--micro-bs", "2", "--grad-accum", "1",
                    "--num-ticks", str(T), "--max-seq-len", "384",
                    "--eval-every", "2", "--log-every", "1", "--save-every", "0",
                    "--out-dir", str(out_dir),
                    "--no-wandb", "--num-workers", "0",
                    "--vision-resampler", "v1", "--vision-num-queries", "4",
                    "--audio-target-hz", "12", "--audio-num-layers", "13",
                    "--audio-ml-target-mode", "all", "--audio-ml-sample-layers", "3",
                    "--audio-ml-recon-weight", "0.25", "--audio-ml-residual-skip",
                    "--freeze-backbone-steps", "0",
                ],
                capture_output=True, text=True, timeout=900,
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("a_recon", proc.stdout)
            ck_path = out_dir / "step_00002.pt"
            self.assertTrue(ck_path.exists(), proc.stdout[-2000:])
            ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
            cfg = resolve_model_config(ck)
            self.assertEqual(cfg["audio_num_layers"], 13)
            self.assertEqual(cfg["audio_ml_target_mode"], "all")
            self.assertAlmostEqual(cfg["audio_ml_recon_weight"], 0.25)
            self.assertTrue(cfg["audio_ml_residual_skip"])
            for k in ("audio_mlf.0.weight", "audio_layer_norms.0.weight",
                      "audio_skip_proj.weight", "audio_ml_recon_head.weight"):
                self.assertIn(k, ck["state"], k)

    def test_train_cli_exposes_v14_and_schedule_flags(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/train_v12_pretrain_live.py"), "--help"],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in [
            "--audio-num-layers", "--audio-ml-target-mode", "--audio-ml-sample-layers",
            "--audio-ml-recon-weight", "--audio-ml-residual-skip",
            "--log-every", "--save-every",
        ]:
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
