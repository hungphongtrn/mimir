#!/usr/bin/env python3
"""Tests for Mimir v14 Stage 1.5 SFT 13-layer pre-cache + training upgrade."""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    resolve_model_config,
    resolve_resampler_version,
)
import precache_v12_sft as pc  # noqa: E402
import train_v12_sft_stage15 as sft  # noqa: E402


def _save_tiny_llama(tmpdir: str, vocab: int = 96, hidden: int = 64, layers: int = 2) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmpdir)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    tok_vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, vocab):
        tok_vocab[f"tok{i}"] = i
    tk = Tokenizer(WordLevel(vocab=tok_vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>",
        eos_token="</s>", pad_token="<unk>",
    )
    fast.save_pretrained(tmpdir)


class FakeDino(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 768)
        self.ln = nn.LayerNorm(768)

    def forward(self, pixel_values):
        N = pixel_values.shape[0]
        m = pixel_values.float().mean(dim=(2, 3))
        y = self.ln(self.proj(m.to(self.proj.weight.dtype)))
        pos = torch.linspace(-0.05, 0.05, 261, device=y.device, dtype=y.dtype).view(1, 261, 1)
        return SimpleNamespace(last_hidden_state=y.unsqueeze(1) + pos)


class FakeWavLM13(nn.Module):
    """Deterministic WavLM stand-in with 13-layer hidden_states output."""

    def __init__(self, n_layers: int = 13):
        super().__init__()
        self.proj = nn.Linear(1, 768)
        self.ln = nn.LayerNorm(768)
        self.n_layers = int(n_layers)

    def forward(self, input_values, output_hidden_states: bool = False, **kwargs):
        x = input_values.float().unsqueeze(1)
        t50 = max(1, int(input_values.shape[1]) // 256)
        x = F.adaptive_avg_pool1d(x, t50).transpose(1, 2)
        base = self.ln(self.proj(x.to(self.proj.weight.dtype)))
        hs = tuple(base + (float(l) * 0.01) for l in range(self.n_layers))
        if output_hidden_states:
            return SimpleNamespace(last_hidden_state=hs[-1], hidden_states=hs)
        return SimpleNamespace(last_hidden_state=hs[-1])


def _write_synthetic_mp4_wav(d: Path) -> tuple[Path, Path]:
    import av
    import numpy as np
    import soundfile as sf

    vp = d / "clip.mp4"
    container = av.open(str(vp), mode="w")
    stream = container.add_stream("mpeg4", rate=5)
    stream.width = 64
    stream.height = 64
    stream.pix_fmt = "yuv420p"
    for i in range(30):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[..., 0] = (i * 7) % 256
        img[..., 1] = (i * 3) % 256
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    ap = d / "clip.wav"
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    wav = 0.25 * np.sin(2 * np.pi * 220.0 * t)
    sf.write(str(ap), wav, sr, subtype="FLOAT")
    return vp, ap


class TestV14PrecacheMl13(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls.tmp.name)
        _save_tiny_llama(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ml13_12hz_shape_metadata_parity_resume_sharding(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as d:
            dpath = Path(d)
            vp_src, _ = _write_synthetic_mp4_wav(dpath)
            raw_root = dpath / "raw_sft" / "omnivideo"
            vids = raw_root / "videos"
            vids.mkdir(parents=True)
            shutil.copy2(vp_src, vids / "vid_a.mp4")
            shutil.copy2(vp_src, vids / "vid_b.mp4")
            rows = [
                {"video_id": "vid_a", "question_id": "q1", "question": "What happens?", "answer": "A person waves.", "duration": 0.0},
                {"video_id": "vid_b", "question_id": "q2", "question": "What color is it?", "answer": "Blue.", "duration": 0.0},
            ]
            with open(raw_root / "train_oe_70k_formatted.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            args = pc.parse_args([
                "--data-root", str(dpath / "raw_sft"),
                "--out-dir", str(dpath / "cache_v14"),
                "--datasets", "omnivideo", "--device", "cpu",
                "--num-ticks", "2", "--batch-size", "2", "--decode-workers", "0",
                "--clips-per-shard", "1", "--log-every-s", "999",
                "--audio-num-layers", "13", "--audio-target-hz", "12.0",
            ])
            self.assertEqual(args.audio_num_layers, 13)
            self.assertAlmostEqual(args.audio_target_hz, 12.0)
            enc = pc.FeatureEncoder(
                device, dino_model=FakeDino(), wavlm_model=FakeWavLM13(13),
                audio_num_layers=13, audio_target_hz=12.0,
            )

            def _fake_decode(spec, num_ticks):
                return {
                    "frames": torch.zeros(int(num_ticks), 3, 224, 224),
                    "wav": torch.zeros(int(num_ticks) * 8000, dtype=torch.float32),
                    "has_v": True, "has_a": True, "duration": 0.0,
                }

            with mock.patch.object(sft, "decode_spec_media", side_effect=_fake_decode):
                s1 = pc.precache_dataset("omnivideo", args, encoder=enc)
            self.assertEqual(s1["encoded"], 2)
            self.assertEqual(s1["shards_created"], 2)
            shards = sorted((dpath / "cache_v14" / "omnivideo").glob("shard_*.pt"))
            self.assertEqual(len(shards), 2)
            for sp in shards:
                obj = torch.load(sp, map_location="cpu", weights_only=False)
                self.assertEqual(obj["version"], 2)
                self.assertEqual(obj["audio_num_layers"], 13)
                self.assertAlmostEqual(obj["audio_target_hz"], 12.0)
                self.assertEqual(obj["audio_tokens_per_tick"], 6)
                self.assertEqual(len(obj["clips"]), 1)
                clip = obj["clips"][0]
                self.assertEqual(tuple(clip["v_patches"].shape), (2, 256, 768))
                self.assertEqual(tuple(clip["a_feats"].shape), (2 * 6, 13, 768))
                self.assertEqual(clip["a_feats"].dtype, torch.float16)
                self.assertEqual(clip["v_patches"].dtype, torch.float16)
            idx = json.loads((dpath / "cache_v14" / "omnivideo" / "index.json").read_text())
            self.assertEqual(idx["version"], 2)
            self.assertEqual(idx["audio_num_layers"], 13)
            self.assertAlmostEqual(idx["audio_target_hz"], 12.0)
            self.assertEqual(idx["audio_tokens_per_tick"], 6)
            self.assertEqual(len(idx["shards"]), 2)
            # Resume skips all already-encoded media keys.
            with mock.patch.object(sft, "decode_spec_media", side_effect=_fake_decode):
                s2 = pc.precache_dataset("omnivideo", args, encoder=enc)
            self.assertEqual(s2["encoded"], 0)
            self.assertEqual(s2["skipped_resume"], 2)
            self.assertEqual(len(list((dpath / "cache_v14" / "omnivideo").glob("shard_*.pt"))), 2)

    def test_ml13_parity_with_extract_live_audio_ml13(self):
        torch.manual_seed(7)
        T = 3
        wav = torch.randn(T * 8000, dtype=torch.float32) * 0.1
        fake_wav = FakeWavLM13(13)
        enc = pc.FeatureEncoder(
            torch.device("cpu"), dino_model=FakeDino(), wavlm_model=fake_wav,
            audio_num_layers=13, audio_target_hz=12.0,
        )
        af = enc.encode_audio([wav], [T], audio_batch=2)[0]
        self.assertEqual(tuple(af.shape), (T * 6, 13, 768))
        self.assertEqual(af.dtype, torch.float16)
        model = MimirV12Live(
            hf_model_name=self.tmp.name, load_frozen_encoders=False, grad_checkpoint=False,
            vision_resampler="v1", audio_target_hz=12.0, vision_num_queries=4,
            vision_pool_mode="fovea", audio_num_layers=13, audio_ml_target_mode="all",
            audio_ml_sample_layers=3, audio_ml_recon_weight=0.25,
            audio_ml_residual_skip=True, modality_decoupled_norm=True,
            delta_flow_target=True,
        ).float().eval()
        model.wavlm = fake_wav
        live = model.extract_live_audio_ml13(wav.unsqueeze(0), T)[0]
        self.assertEqual(tuple(live.shape), (T * 6, 13, 768))
        max_diff = float((af.float() - live.float()).abs().max().item())
        self.assertLess(max_diff, 1e-3, f"max_diff={max_diff}")

    def test_legacy_l12_24hz_cache_unchanged(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as d:
            dpath = Path(d)
            vp_src, _ = _write_synthetic_mp4_wav(dpath)
            raw_root = dpath / "raw_sft" / "omnivideo"
            vids = raw_root / "videos"
            vids.mkdir(parents=True)
            shutil.copy2(vp_src, vids / "vid_a.mp4")
            with open(raw_root / "train_oe_70k_formatted.jsonl", "w", encoding="utf-8") as f:
                f.write(json.dumps({"video_id": "vid_a", "question_id": "q1", "question": "What happens?", "answer": "A person waves."}) + "\n")
            args = pc.parse_args([
                "--data-root", str(dpath / "raw_sft"),
                "--out-dir", str(dpath / "cache_v12"),
                "--datasets", "omnivideo", "--device", "cpu",
                "--num-ticks", "2", "--batch-size", "1", "--decode-workers", "0",
                "--log-every-s", "999",
            ])
            self.assertEqual(args.audio_num_layers, 1)
            self.assertAlmostEqual(args.audio_target_hz, 24.0)
            enc = pc.FeatureEncoder(device, dino_model=FakeDino(), wavlm_model=FakeWavLM13(13))

            def _fake_decode(spec, num_ticks):
                return {
                    "frames": torch.zeros(int(num_ticks), 3, 224, 224),
                    "wav": torch.zeros(int(num_ticks) * 8000, dtype=torch.float32),
                    "has_v": True, "has_a": True, "duration": 0.0,
                }

            with mock.patch.object(sft, "decode_spec_media", side_effect=_fake_decode):
                s = pc.precache_dataset("omnivideo", args, encoder=enc)
            self.assertEqual(s["encoded"], 1)
            shard = next((dpath / "cache_v12" / "omnivideo").glob("shard_*.pt"))
            obj = torch.load(shard, map_location="cpu", weights_only=False)
            self.assertEqual(obj["version"], 1)
            self.assertNotIn("audio_num_layers", obj)
            self.assertNotIn("audio_target_hz", obj)
            self.assertNotIn("audio_tokens_per_tick", obj)
            clip = obj["clips"][0]
            self.assertEqual(tuple(clip["a_feats"].shape), (2 * 24, 768))
            self.assertEqual(clip["a_feats"].dtype, torch.float16)
            idx = json.loads((dpath / "cache_v12" / "omnivideo" / "index.json").read_text())
            self.assertEqual(idx["version"], 1)
            self.assertNotIn("audio_num_layers", idx)


class TestV14SftTrainerUpgrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls.tmp.name)
        _save_tiny_llama(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _v14_model(self, **overrides) -> MimirV12Live:
        torch.manual_seed(0)
        kw = dict(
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
            modality_decoupled_norm=True,
            delta_flow_target=True,
            flow_horizons="1,2",
        )
        kw.update(overrides)
        return MimirV12Live(**kw).float()

    def _v14_args(self):
        return {
            "llm": self.tmp.name,
            "vision_resampler": "v1",
            "audio_target_hz": 12.0,
            "vision_num_queries": 4,
            "vision_pool_mode": "fovea",
            "delta_flow_target": True,
            "flow_horizons": "1,2",
            "v_cut_cos_thresh": 0.4,
            "v_flow_huber_beta": 0.8,
            "modality_decoupled_norm": True,
            "modality_lora_rank": 0,
            "audio_num_layers": 13,
            "audio_ml_target_mode": "all",
            "audio_ml_sample_layers": 3,
            "audio_ml_recon_weight": 0.25,
            "audio_ml_residual_skip": True,
        }

    def _write_v2_cache(self, root: Path, T: int = 2):
        writer = pc.SftCacheShardWriter(
            root, "omnivideo", clips_per_shard=8,
            audio_num_layers=13, audio_target_hz=12.0,
        )
        torch.manual_seed(11)
        base = torch.randn(256, 768) * 0.05
        vp = torch.stack([base + 0.001 * torch.randn(256, 768) for _ in range(T)]).to(torch.float16)
        af = (torch.randn(T * 6, 13, 768) * 0.05).to(torch.float16)
        writer.add_clip({
            "media_key": "media_v14", "dataset": "omnivideo",
            "group": "grp_v14", "clip_id": "media_v14",
            "v_patches": vp, "a_feats": af, "has_v": True, "has_a": True,
            "qas": [{
                "clip_id": "omnivideo:v14_q1",
                "prompt": "Question: What happens in the clip?\nAnswer:",
                "answer": "A person waves.", "group": "grp_v14",
            }],
        })
        writer.close()
        return vp, af

    def test_autodetect_loads_v14_checkpoint_with_zero_missing_keys(self):
        model = self._v14_model()
        state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        args = self._v14_args()
        ckpt_path = self.tmpdir / "v14_init.pt"
        torch.save({"step": 42, "args": args, "config": args, "state": state}, ckpt_path)
        loaded, info, ckpt = sft.load_v12_model_from_checkpoint(
            str(ckpt_path), llm_name=self.tmp.name,
            load_frozen_encoders=False, grad_checkpoint=False,
            device=torch.device("cpu"),
        )
        self.assertEqual(loaded.audio_num_layers, 13)
        self.assertEqual(loaded.N_A, 6)
        self.assertEqual(loaded.N_V, 4)
        self.assertEqual(loaded.N_SENSORY, 10)
        self.assertAlmostEqual(loaded.audio_target_hz, 12.0)
        self.assertEqual(loaded.audio_ml_target_mode, "all")
        self.assertAlmostEqual(loaded.audio_ml_recon_weight, 0.25)
        self.assertTrue(loaded.audio_ml_residual_skip)
        self.assertTrue(loaded.modality_decoupled_norm)
        self.assertTrue(loaded.delta_flow_target)
        self.assertEqual(loaded.flow_horizons, "1,2")
        self.assertEqual(info["missing_required_count"], 0, info["missing_required_keys"])
        self.assertEqual(info["skipped_shape_count"], 0, info["skipped_shape_keys"])
        self.assertEqual(info["missing_resampler_count"], 0)
        self.assertEqual(info["n_sensory"], 10)
        mcfg = info["model_config"]
        self.assertEqual(mcfg["audio_num_layers"], 13)
        self.assertAlmostEqual(mcfg["v_cut_cos_thresh"], 0.4)
        self.assertAlmostEqual(mcfg["v_flow_huber_beta"], 0.8)
        self.assertTrue(torch.equal(
            loaded.audio_mlf[0].weight.cpu(),
            state["audio_mlf.0.weight"].cpu(),
        ))

        # Metadata-less checkpoint: state-dict shape fallback still detects v14 arch.
        bare_path = self.tmpdir / "v14_bare_state.pt"
        torch.save({"step": 43, "state": state}, bare_path)
        bare_cfg = resolve_model_config({"state": state})
        self.assertEqual(bare_cfg["audio_num_layers"], 13)
        self.assertEqual(bare_cfg["audio_ml_target_mode"], "all")
        self.assertEqual(bare_cfg["vision_num_queries"], 4)
        self.assertGreater(bare_cfg["audio_ml_recon_weight"], 0.0)
        self.assertTrue(bare_cfg["audio_ml_residual_skip"])
        self.assertTrue(bare_cfg["modality_decoupled_norm"])
        self.assertEqual(bare_cfg["flow_horizons"], "1,2")
        loaded_bare, info_bare, _ = sft.load_v12_model_from_checkpoint(
            str(bare_path), llm_name=self.tmp.name,
            load_frozen_encoders=False, grad_checkpoint=False,
            device=torch.device("cpu"),
        )
        self.assertEqual(info_bare["missing_required_count"], 0, info_bare["missing_required_keys"])
        self.assertEqual(info_bare["skipped_shape_count"], 0)
        self.assertEqual(loaded_bare.N_SENSORY, 10)

    def test_cache_contract_validation_and_selection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "cache"
            vp, af = self._write_v2_cache(root, T=2)
            src = sft.CachedSftSource(
                "omnivideo", root, val_frac=0.0,
                expected_audio_num_layers=13, expected_audio_tokens_per_tick=6,
            )
            self.assertEqual(len(src), 1)
            norm = src.sample(random.Random(0), "train")
            self.assertIsNotNone(norm)
            vp_s, af_s = sft._select_cached_features(
                norm["v_patches"], norm["a_feats"], 2,
                audio_num_layers=13, audio_tokens_per_tick=6,
            )
            self.assertEqual(tuple(vp_s.shape), (2, 256, 768))
            self.assertEqual(tuple(af_s.shape), (2 * 6, 13, 768))
            with self.assertRaisesRegex(ValueError, "audio_num_layers"):
                sft.CachedSftSource(
                    "omnivideo", root, val_frac=0.0,
                    expected_audio_num_layers=1, expected_audio_tokens_per_tick=24,
                )
            with self.assertRaisesRegex(ValueError, "audio_tokens_per_tick"):
                sft.CachedSftSource(
                    "omnivideo", root, val_frac=0.0,
                    expected_audio_num_layers=13, expected_audio_tokens_per_tick=24,
                )
            # Legacy v1 cache still validates/selects against a v12 contract.
            legacy_root = Path(d) / "cache_legacy"
            w = pc.SftCacheShardWriter(legacy_root, "meld", clips_per_shard=4)
            w.add_clip({
                "media_key": "m_legacy", "dataset": "meld", "group": "g_legacy",
                "clip_id": "m_legacy",
                "v_patches": torch.zeros(2, 256, 768, dtype=torch.float16),
                "a_feats": torch.zeros(2 * 24, 768, dtype=torch.float16),
                "qas": [{"clip_id": "meld:1", "prompt": "Question: Q?\nAnswer:", "answer": "A.", "group": "g_legacy"}],
            })
            w.close()
            legacy_src = sft.CachedSftSource(
                "meld", legacy_root, val_frac=0.0,
                expected_audio_num_layers=1, expected_audio_tokens_per_tick=24,
            )
            norm_l = legacy_src.sample(random.Random(0), "train")
            vp_l, af_l = sft._select_cached_features(
                norm_l["v_patches"], norm_l["a_feats"], 2,
                audio_num_layers=1, audio_tokens_per_tick=24,
            )
            self.assertEqual(tuple(af_l.shape), (2 * 24, 768))
            with self.assertRaisesRegex(ValueError, "audio_num_layers"):
                sft._select_cached_features(
                    norm_l["v_patches"], norm_l["a_feats"], 2,
                    audio_num_layers=13, audio_tokens_per_tick=6,
                )

    def test_compute_sft_loss_aux_flow_and_recon_weights(self):
        base = {
            "l_lm": torch.tensor(1.0),
            "l_v": torch.tensor(2.0),
            "l_a": torch.tensor(4.0),
            "l_a_recon": torch.tensor(8.0),
            "has_v": torch.tensor(True),
            "has_a": torch.tensor(True),
        }
        loss, aux = sft.compute_sft_loss(base, aux_flow_weight=0.1)
        self.assertAlmostEqual(float(loss.item()), 1.0 + 0.1 * 3.0, places=5)
        self.assertAlmostEqual(float(aux.item()), 3.0, places=5)
        loss2, aux2 = sft.compute_sft_loss(base, aux_flow_weight=0.1, aux_recon_weight=0.05)
        self.assertAlmostEqual(float(loss2.item()), 1.0 + 0.1 * 3.0 + 0.05 * 8.0, places=5)
        self.assertAlmostEqual(float(aux2.item()), 3.0 + 8.0, places=5)
        # Text-only: aux is exactly zero and loss == l_lm.
        text = {
            "l_lm": torch.tensor(0.7),
            "l_v": torch.tensor(0.0),
            "l_a": torch.tensor(0.0),
            "l_a_recon": torch.tensor(0.0),
            "has_v": torch.tensor(False),
            "has_a": torch.tensor(False),
        }
        tl, ta = sft.compute_sft_loss(text, aux_flow_weight=0.1, aux_recon_weight=0.05)
        self.assertAlmostEqual(float(tl.item()), 0.7, places=5)
        self.assertEqual(float(ta.item()), 0.0)

    def test_13layer_cached_and_textonly_step_and_checkpoint_reload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "cache"
            self._write_v2_cache(root, T=2)
            args = self._v14_args()
            ckpt_path = Path(d) / "init.pt"
            torch.save({"step": 10, "args": args, "config": args, "state": self._v14_model().state_dict()}, ckpt_path)
            model, info, _ = sft.load_v12_model_from_checkpoint(
                str(ckpt_path), llm_name=self.tmp.name,
                load_frozen_encoders=False, grad_checkpoint=False,
                device=torch.device("cpu"),
            )
            model.float()
            model.train()
            tok = sft.load_tokenizer(self.tmp.name)

            cache_src = sft.CachedSftSource(
                "omnivideo", root, val_frac=0.0,
                expected_audio_num_layers=13, expected_audio_tokens_per_tick=6,
            )
            text_specs = [
                sft._make_prompt_answer_spec(
                    "text_inst", f"text_inst:{i}", "What is 2+2?", "Four.",
                    f"text_inst:{i}", text_only=True,
                )
                for i in range(3)
            ]
            text_src = sft.ListSftSource("text_inst", text_specs, val_frac=0.0)
            ds = sft.SftMixedDataset(
                {"omnivideo": cache_src, "text_inst": text_src},
                {"omnivideo": 0.5, "text_inst": 0.5}, tok,
                split="train", num_ticks=2, max_seq_len=256,
                cache_mode=True, n_sensory=model.N_SENSORY,
                audio_num_layers=13, audio_tokens_per_tick=6,
            )
            sp_c = cache_src.sample(random.Random(0), "train")
            ex_c = ds._make_example("omnivideo", sp_c)
            self.assertIsNotNone(ex_c)
            self.assertEqual(ex_c["sensory_ticks"], 2)
            self.assertEqual(tuple(ex_c["v_patches"].shape), (2, 256, 768))
            self.assertEqual(tuple(ex_c["a_feats"].shape), (2 * 6, 13, 768))
            self.assertEqual(ex_c["audio_num_layers"], 13)
            self.assertEqual(ex_c["audio_tokens_per_tick"], 6)
            col = sft.collate_sft_cache([ex_c])
            self.assertEqual(col["audio_num_layers"], 13)
            self.assertIsNone(col["a_feats"])
            self.assertIsNotNone(col["a_ml13"])
            self.assertEqual(tuple(col["a_ml13"].shape), (1, 2 * 6, 13, 768))
            self.assertEqual(col["a_ml13"].dtype, torch.float16)

            model.zero_grad(set_to_none=True)
            out = model.forward_batch(
                None, None, col["ticks_per_clip"], col["tick_text_ids"], tok.eos_token_id,
                drop_v_mask=col["drop_v_mask"], drop_a_mask=col["drop_a_mask"],
                max_seq_len=256, v_patches_list=col["v_patches_list"],
                a_ml13=col["a_ml13"], sensory_ticks=col["sensory_ticks"],
                tick_text_label_ids=col["tick_text_label_ids"],
            )
            self.assertTrue(bool(out["has_v"].item()))
            self.assertTrue(bool(out["has_a"].item()))
            self.assertTrue(torch.isfinite(out["l_a_recon"]))
            loss, aux = sft.compute_sft_loss(out, aux_flow_weight=0.1, aux_recon_weight=0.05)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            named = dict(model.named_parameters())
            for name in (
                "audio_mlf.0.weight", "audio_skip_proj.weight",
                "audio_ml_recon_head.weight", "modality_norms.0.weight",
            ):
                p = named[name]
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)

            # Text-only row through the same trainer dataset/collate/model path.
            sp_t = text_src.sample(random.Random(1), "train")
            ex_t = ds._make_example("text_inst", sp_t)
            self.assertIsNotNone(ex_t)
            self.assertTrue(ex_t["text_only"])
            self.assertEqual(ex_t["sensory_ticks"], 0)
            col_t = sft.collate_sft_cache([ex_t])
            self.assertEqual(col_t["audio_num_layers"], 13)
            self.assertEqual(tuple(col_t["a_ml13"].shape[0:3]), (1, 0, 13))
            model.zero_grad(set_to_none=True)
            out_t = model.forward_batch(
                None, None, col_t["ticks_per_clip"], col_t["tick_text_ids"], tok.eos_token_id,
                drop_v_mask=col_t["drop_v_mask"], drop_a_mask=col_t["drop_a_mask"],
                max_seq_len=256, v_patches_list=col_t["v_patches_list"],
                a_ml13=col_t["a_ml13"], sensory_ticks=col_t["sensory_ticks"],
                tick_text_label_ids=col_t["tick_text_label_ids"],
            )
            self.assertFalse(bool(out_t["has_v"].item()))
            self.assertFalse(bool(out_t["has_a"].item()))
            tloss, taux = sft.compute_sft_loss(out_t, aux_flow_weight=0.1, aux_recon_weight=0.05)
            self.assertAlmostEqual(float(tloss.item()), float(out_t["l_lm"].item()), places=5)
            self.assertEqual(float(taux.item()), 0.0)
            tloss.backward()

            # Save a reloadable SFT checkpoint with full v14 metadata.
            sft_args = sft.parse_args(["--llm", self.tmp.name, "--steps", "1", "--aux-recon-weight", "0.05"])
            self.assertAlmostEqual(sft_args.aux_recon_weight, 0.05)
            ckpt_obj = sft.make_sft_checkpoint(
                model, sft_args, step=1, val={"lm_loss": 0.1, "ppl": 1.1},
                init_mcfg=info["model_config"],
            )
            saved = Path(d) / "best.pt"
            torch.save(ckpt_obj, saved)
            self.assertEqual(ckpt_obj["config"]["audio_num_layers"], 13)
            self.assertEqual(ckpt_obj["args"]["vision_num_queries"], 4)
            self.assertTrue(ckpt_obj["args"]["audio_ml_residual_skip"])
            self.assertTrue(ckpt_obj["args"]["modality_decoupled_norm"])
            self.assertEqual(ckpt_obj["audio_num_layers"], 13)
            self.assertEqual(ckpt_obj["n_sensory"], 10)
            reloaded, rinfo, _ = sft.load_v12_model_from_checkpoint(
                str(saved), llm_name=self.tmp.name,
                load_frozen_encoders=False, grad_checkpoint=False,
                device=torch.device("cpu"),
            )
            self.assertEqual(rinfo["missing_required_count"], 0, rinfo["missing_required_keys"])
            self.assertEqual(rinfo["skipped_shape_count"], 0)
            self.assertEqual(reloaded.audio_num_layers, 13)
            self.assertEqual(reloaded.N_A, 6)
            self.assertEqual(reloaded.N_V, 4)
            self.assertEqual(reloaded.N_SENSORY, 10)
            self.assertEqual(reloaded.audio_ml_target_mode, "all")
            self.assertAlmostEqual(reloaded.audio_ml_recon_weight, 0.25)
            self.assertTrue(reloaded.audio_ml_residual_skip)
            self.assertTrue(reloaded.modality_decoupled_norm)
            self.assertTrue(reloaded.delta_flow_target)
            self.assertEqual(reloaded.flow_horizons, "1,2")
            self.assertEqual(resolve_resampler_version(ckpt_obj), "v1")


if __name__ == "__main__":
    unittest.main()
