#!/usr/bin/env python3
"""Unit tests for SFT .pt feature pre-caching (scripts/precache_v12_sft.py)."""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model_v12_live import MimirV12Live  # noqa: E402
import precache_v12_sft as pc  # noqa: E402
import train_v12_sft_stage15 as sft  # noqa: E402


def _save_tiny_llama(tmpdir: str, vocab: int = 64, hidden: int = 64, layers: int = 2) -> None:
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


class FakeDino(nn.Module):
    """Tiny deterministic stand-in for DINOv2 with [N, 261, 768] last_hidden_state."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 768)
        self.ln = nn.LayerNorm(768)

    def forward(self, pixel_values):
        N = pixel_values.shape[0]
        m = pixel_values.float().mean(dim=(2, 3))  # [N, 3]
        y = self.proj(m.to(self.proj.weight.dtype))
        y = self.ln(y)
        pos = torch.linspace(-0.05, 0.05, 261, device=y.device, dtype=y.dtype).view(1, 261, 1)
        return SimpleNamespace(last_hidden_state=y.unsqueeze(1) + pos)


class FakeWavLM(nn.Module):
    """Tiny deterministic stand-in for WavLM with [B, T50, 768] last_hidden_state."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1, 768)
        self.ln = nn.LayerNorm(768)

    def forward(self, input_values):
        x = input_values.float().unsqueeze(1)  # [B, 1, L]
        t50 = max(1, int(input_values.shape[1]) // 256)
        x = F.adaptive_avg_pool1d(x, t50).transpose(1, 2)  # [B, T50, 1]
        y = self.proj(x.to(self.proj.weight.dtype))
        y = self.ln(y)
        return SimpleNamespace(last_hidden_state=y)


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
    for i in range(40):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[..., 0] = (i * 6) % 256
        img[..., 1] = (i * 3) % 256
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    ap = d / "clip.wav"
    sr = 16000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    wav = 0.25 * np.sin(2 * np.pi * 220.0 * t)
    sf.write(str(ap), wav, sr, subtype="FLOAT")
    return vp, ap


class TestSftPrecache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls.tmp.name)
        _save_tiny_llama(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ------------------------------------------------------------------
    # (a) OmniVideo QA rows sharing one mp4 deduplicate to one media entry
    # ------------------------------------------------------------------
    def test_omnivideo_dedup_qa_specs_sharing_same_mp4(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "omnivideo"
            vids = root / "videos"
            vids.mkdir(parents=True)
            (vids / "vid_a.mp4").write_bytes(b"")
            (vids / "vid_b.mp4").write_bytes(b"")
            rows = [
                {"video_id": "vid_a", "question_id": "qa1", "question": "What happens first?", "answer": "A person waves.", "duration": 10.0},
                {"video_id": "vid_a", "question_id": "qa2", "question": "What is the color?", "answer": "It is blue.", "duration": 10.0},
                {"video_id": "vid_b", "question_id": "qa3", "question": "Who is speaking?", "answer": "A woman.", "duration": 8.0},
            ]
            with open(root / "train_oe_70k_formatted.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            specs = sft.build_omnivideo_specs(root, auto_download=False)
            self.assertEqual(len(specs), 3)
            grouped = pc.group_specs_by_media(specs)
            self.assertEqual(len(grouped), 2)
            keys = [pc.media_key_for_spec(s) for s in specs[:2]]
            self.assertEqual(keys[0], keys[1])
            entry_a = grouped[keys[0]]
            self.assertEqual(len(entry_a["qas"]), 2)
            self.assertEqual({q["clip_id"] for q in entry_a["qas"]}, {"omnivideo:qa1", "omnivideo:qa2"})
            entry_b = grouped[pc.media_key_for_spec(specs[2])]
            self.assertEqual(len(entry_b["qas"]), 1)
            # Every unique media key stores features once, QAs reference it.
            self.assertEqual(sum(len(e["qas"]) for e in grouped.values()), 3)

    # ------------------------------------------------------------------
    # (b) exact cached tensor shape/dtype + live vs cached loss parity
    # ------------------------------------------------------------------
    def test_cached_feature_shape_dtype_and_loss_parity(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with tempfile.TemporaryDirectory() as d:
            dpath = Path(d)
            vp_path, ap_path = _write_synthetic_mp4_wav(dpath)
            num_ticks = 3
            spec = sft._make_prompt_answer_spec(
                "omnivideo", "omnivideo:syn1", "What happens in the clip?", "A person waves.",
                "vid_syn", video_path=str(vp_path), audio_path=str(ap_path),
                video_is_av=False, duration=0.0,
            )
            media = sft.decode_spec_media(spec, num_ticks)
            self.assertIsNotNone(media["frames"])
            self.assertIsNotNone(media["wav"])
            self.assertEqual(tuple(media["frames"].shape), (num_ticks, 3, 224, 224))
            self.assertEqual(int(media["wav"].shape[0]), num_ticks * 8000)

            torch.manual_seed(0)
            base = MimirV12Live(
                hf_model_name=self.tmp.name,
                load_frozen_encoders=False,
                grad_checkpoint=False,
                vision_resampler="v2",
            ).float()
            model_live = copy.deepcopy(base).to(device)
            model_cached = copy.deepcopy(base).to(device)
            model_live.dino = FakeDino().to(device).eval()
            model_live.wavlm = FakeWavLM().to(device).eval()
            model_live.eval()
            model_cached.eval()
            self.assertIsNone(model_cached.dino)
            self.assertIsNone(model_cached.wavlm)

            encoder = pc.FeatureEncoder(
                device, dino_model=model_live.dino, wavlm_model=model_live.wavlm,
            )
            vp_list = encoder.encode_vision([media["frames"]], frame_batch=8)
            af_list = encoder.encode_audio([media["wav"]], [num_ticks], audio_batch=2)
            vp, af = vp_list[0], af_list[0]
            self.assertEqual(tuple(vp.shape), (num_ticks, 256, 768))
            self.assertEqual(vp.dtype, torch.float16)
            self.assertEqual(tuple(af.shape), (num_ticks * 24, 768))
            self.assertEqual(af.dtype, torch.float16)

            # Write through the real shard writer, then read via CachedSftSource.
            writer = pc.SftCacheShardWriter(dpath / "cache", "omnivideo", clips_per_shard=8)
            grouped = pc.group_specs_by_media([spec])
            entry = next(iter(grouped.values()))
            writer.add_clip({
                "media_key": entry["media_key"], "dataset": "omnivideo",
                "group": entry["group"], "clip_id": entry["media_key"],
                "v_patches": vp, "a_feats": af, "has_v": True, "has_a": True,
                "qas": entry["qas"],
            })
            writer.close()
            src = sft.CachedSftSource("omnivideo", dpath / "cache", val_frac=0.0)
            self.assertEqual(len(src), 1)
            rng = random.Random(0)
            norm = src.sample(rng, "train")
            self.assertIsNotNone(norm)
            self.assertTrue(norm["prompt"].startswith("Question: What happens"))
            vp_s, af_s = sft._select_cached_features(norm["v_patches"], norm["a_feats"], num_ticks)
            self.assertEqual(tuple(vp_s.shape), (num_ticks, 256, 768))
            self.assertEqual(tuple(af_s.shape), (num_ticks * 24, 768))

            prompt_ids = [2, 3, 4, 5]
            answer_ids = [10, 11, 12]
            fitted = sft.fit_sft_example(
                prompt_ids, answer_ids, 1, max_seq_len=512,
                desired_sensory_ticks=num_ticks, n_sensory=28, max_w_per_tick=16,
            )
            self.assertIsNotNone(fitted)
            S, text_tokens, text_labels, _, _ = fitted
            self.assertEqual(S, num_ticks)
            tick_ids = [[] for _ in range(S)] + text_tokens
            tick_labels = [[-100] for _ in range(S)] + text_labels
            eot_id = 1
            amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
            with torch.no_grad():
                with amp:
                    out_live = model_live.forward_batch(
                        [media["frames"]], media["wav"].unsqueeze(0).to(device),
                        [S + len(text_tokens)], [tick_ids], eot_id,
                        drop_v_mask=torch.tensor([False], device=device),
                        drop_a_mask=torch.tensor([False], device=device),
                        max_seq_len=512, sensory_ticks=[S], tick_text_label_ids=[tick_labels],
                        v_query_div_weight=0.02,
                    )
                    out_cached = model_cached.forward_batch(
                        None, None,
                        [S + len(text_tokens)], [tick_ids], eot_id,
                        drop_v_mask=torch.tensor([False], device=device),
                        drop_a_mask=torch.tensor([False], device=device),
                        max_seq_len=512,
                        v_patches_list=[vp_s.to(device)], a_feats=af_s.unsqueeze(0).to(device),
                        sensory_ticks=[S], tick_text_label_ids=[tick_labels],
                        v_query_div_weight=0.02,
                    )
            live_lm = float(out_live["l_lm"].item())
            cached_lm = float(out_cached["l_lm"].item())
            self.assertTrue(abs(live_lm - cached_lm) < 1e-2, f"live={live_lm} cached={cached_lm}")
            self.assertEqual(int(out_live["lm_tokens"].item()), int(out_cached["lm_tokens"].item()))
            self.assertEqual(tuple(out_live["h"].shape), tuple(out_cached["h"].shape))

    def test_precache_dataset_end_to_end_dedup_shard_and_resume(self):
        import shutil

        with tempfile.TemporaryDirectory() as d:
            dpath = Path(d)
            vp, _ = _write_synthetic_mp4_wav(dpath)
            root = dpath / "raw_sft" / "omnivideo"
            vids = root / "videos"
            vids.mkdir(parents=True)
            shutil.copy2(vp, vids / "vid_syn.mp4")
            rows = [
                {"video_id": "vid_syn", "question_id": "q1", "question": "What happens?", "answer": "A person waves.", "duration": 0.0},
                {"video_id": "vid_syn", "question_id": "q2", "question": "What color is it?", "answer": "Blue.", "duration": 0.0},
            ]
            with open(root / "train_oe_70k_formatted.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            args = pc.parse_args([
                "--data-root", str(dpath / "raw_sft"),
                "--out-dir", str(dpath / "cache"),
                "--datasets", "omnivideo",
                "--device", "cpu",
                "--num-ticks", "2",
                "--batch-size", "1",
                "--decode-workers", "2",
                "--clips-per-shard", "1",
                "--log-every-s", "999",
            ])
            device = torch.device("cpu")
            enc = pc.FeatureEncoder(device, dino_model=FakeDino(), wavlm_model=FakeWavLM())
            s1 = pc.precache_dataset("omnivideo", args, encoder=enc)
            self.assertEqual(s1["encoded"], 1)
            shards = sorted((dpath / "cache" / "omnivideo").glob("shard_*.pt"))
            self.assertEqual(len(shards), 1)
            obj = torch.load(shards[0], map_location="cpu", weights_only=False)
            self.assertEqual(len(obj["clips"]), 1)
            clip = obj["clips"][0]
            self.assertEqual(len(clip["qas"]), 2)
            self.assertEqual(tuple(clip["v_patches"].shape), (2, 256, 768))
            self.assertEqual(clip["v_patches"].dtype, torch.float16)
            self.assertIsNone(clip["a_feats"])

            # Resume run skips the already-encoded unique media key.
            s2 = pc.precache_dataset("omnivideo", args, encoder=enc)
            self.assertEqual(s2["encoded"], 0)
            self.assertEqual(s2["skipped_resume"], 1)
            self.assertEqual(len(list((dpath / "cache" / "omnivideo").glob("shard_*.pt"))), 1)

    # ------------------------------------------------------------------
    # (c) resume + --shard-index partitioning
    # ------------------------------------------------------------------
    def test_resume_and_shard_index_partitioning(self):
        specs = []
        for i in range(12):
            specs.append(sft._make_prompt_answer_spec(
                "omnivideo", f"omnivideo:q{i}", f"Question number {i}?", f"Answer {i}.",
                f"vid{i}", video_path=f"/tmp/synthetic/vid{i}.mp4", audio_path=f"/tmp/synthetic/vid{i}.mp4",
            ))
        entries = list(pc.group_specs_by_media(specs).values())
        self.assertEqual(len(entries), 12)
        parts = []
        for k in range(4):
            ks = [e["media_key"] for e in pc.select_partition(entries, k, 4)]
            parts.append(set(ks))
        self.assertEqual(len(set().union(*parts)), 12)
        self.assertEqual(sum(len(p) for p in parts), 12)
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertEqual(parts[i] & parts[j], set())

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "cache"
            part_entries = list(pc.select_partition(entries, 1, 4))
            self.assertGreater(len(part_entries), 0)
            self.assertLess(len(part_entries), 12)

            def _fake_clip(e):
                return {
                    "media_key": e["media_key"], "dataset": "omnivideo",
                    "group": e["group"], "clip_id": e["media_key"],
                    "v_patches": torch.zeros(2, 2, 2, dtype=torch.float16),
                    "a_feats": torch.zeros(48, 2, 2, dtype=torch.float16),
                    "has_v": True, "has_a": True, "qas": e["qas"],
                }

            w1 = pc.SftCacheShardWriter(out, "omnivideo", clips_per_shard=2, shard_index=1, num_shards=4)
            first, rest = part_entries[:2], part_entries[2:]
            for e in first:
                w1.add_clip(_fake_clip(e))
            w1.close()
            self.assertTrue(all(w1.is_done(e["media_key"]) for e in first))

            # Resume: a new writer must skip first two and only encode the rest.
            w2 = pc.SftCacheShardWriter(out, "omnivideo", clips_per_shard=2, shard_index=1, num_shards=4)
            self.assertTrue(all(w2.is_done(e["media_key"]) for e in first))
            self.assertTrue(all(not w2.is_done(e["media_key"]) for e in rest))
            for e in rest:
                w2.add_clip(_fake_clip(e))
            w2.close()

            # Verify partition shards contain every key exactly once and only partition 1 keys.
            seen = []
            for p in sorted((out / "omnivideo").glob("shard_*.pt")):
                self.assertTrue(p.name.startswith("shard_p01_"))
                obj = torch.load(p, map_location="cpu", weights_only=False)
                seen.extend(c["media_key"] for c in obj["clips"])
            self.assertEqual(sorted(seen), sorted(e["media_key"] for e in part_entries))
            self.assertEqual(len(seen), len(set(seen)))

            # Recover resume state from shard files even if index is lost.
            for idx in (out / "omnivideo").glob("index*.json"):
                idx.unlink()
            w3 = pc.SftCacheShardWriter(out, "omnivideo", clips_per_shard=2, shard_index=1, num_shards=4)
            self.assertTrue(all(w3.is_done(e["media_key"]) for e in part_entries))

        args = pc.parse_args(["--shard-index", "2", "--num-shards", "4", "--datasets", "meld"])
        self.assertEqual((args.shard_index, args.num_shards, args.datasets), (2, 4, "meld"))
        with self.assertRaises(SystemExit):
            pc.parse_args(["--shard-index", "4", "--num-shards", "4"])

    # ------------------------------------------------------------------
    # (d) backward compatibility when --sft-cache-dir is omitted
    # ------------------------------------------------------------------
    def test_backward_compatible_default_and_legacy_alias(self):
        args = sft.parse_args([])
        self.assertIsNone(args.sft_cache_dir)
        self.assertIsNone(sft.resolve_cache_dir(args))
        self.assertFalse(bool(sft.resolve_cache_dir(args)))

        args2 = sft.parse_args(["--sft-cache-dir", "/tmp/cache_x"])
        self.assertEqual(sft.resolve_cache_dir(args2), "/tmp/cache_x")
        self.assertTrue(bool(sft.resolve_cache_dir(args2)))

        args3 = sft.parse_args(["--cache-dir", "/tmp/cache_y"])
        self.assertEqual(sft.resolve_cache_dir(args3), "/tmp/cache_y")

        # Legacy single-QA shard format still loads and formats prompt once.
        with tempfile.TemporaryDirectory() as d:
            w = pc.SftCacheShardWriter(Path(d) / "cache", "meld", clips_per_shard=4)
            w.add_clip({
                "clip_id": "meld:legacy:1", "prompt": "What emotion?",
                "answer": "Happy.", "group": "legacy_group",
                "v_patches": torch.zeros(2, 256, 768, dtype=torch.float16),
                "a_feats": torch.zeros(48, 768, dtype=torch.float16),
            })
            w.close()
            src = sft.CachedSftSource("meld", Path(d) / "cache", val_frac=0.0)
            got = src.sample(random.Random(0), "train")
            self.assertIsNotNone(got)
            self.assertEqual(got["prompt"], "Question: What emotion?\nAnswer:")
            self.assertEqual(got["answer"], "Happy.")
            vp, af = sft._select_cached_features(got["v_patches"], got["a_feats"], 2)
            self.assertEqual(tuple(vp.shape), (2, 256, 768))
            self.assertEqual(tuple(af.shape), (48, 768))

    def test_cached_val_split_zero_overlap_with_train_groups(self):
        with tempfile.TemporaryDirectory() as d:
            val_frac = 0.5
            val_group = next(f"g{i}" for i in range(1000) if sft.is_val_group(f"omnivideo:g{i}", val_frac))
            train_group = next(f"g{i}" for i in range(1000) if not sft.is_val_group(f"omnivideo:g{i}", val_frac))
            w = pc.SftCacheShardWriter(Path(d) / "cache", "omnivideo", clips_per_shard=8)
            for tag, grp in (("v", val_group), ("t", train_group)):
                w.add_clip({
                    "media_key": f"media_{tag}", "dataset": "omnivideo",
                    "group": grp, "clip_id": f"media_{tag}",
                    "v_patches": torch.zeros(2, 256, 768, dtype=torch.float16),
                    "a_feats": torch.zeros(48, 768, dtype=torch.float16),
                    "qas": [{"clip_id": f"omnivideo:{tag}", "prompt": "Question: Q?\nAnswer:", "answer": "A.", "group": grp}],
                })
            w.close()
            src = sft.CachedSftSource("omnivideo", Path(d) / "cache", val_frac=val_frac)
            self.assertEqual(src.count_val(), 1)
            self.assertEqual(src.val_clips[0]["group"], val_group)
            rng = random.Random(0)
            for _ in range(50):
                ex = src.sample(rng, "train")
                self.assertIsNotNone(ex)
                self.assertEqual(ex["group"], train_group)


if __name__ == "__main__":
    unittest.main()
