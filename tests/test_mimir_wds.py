"""Comprehensive tests for the Standardized Mimir WebDataset (mimir-18 Phase 1).

Covers:
  - MP4 256x256 @ 2fps H.264 encode/decode round-trip (exact 20 frames)
  - 16 kHz mono lossless FLAC encode/decode parity <1e-4
  - schema_version=1 raw UTF-8 tick_text + SFT multi-QA + audio-only + text-only
  - atomic WdsShardWriter resume/recovery, partition merge, manifest, sha256
  - local + direct HF HTTPS streaming with private token header, shuffle buffer,
    DDP rank / DataLoader worker sharding
  - packer CLI (smoke, multidialog zero-leakage, realtalk VAL split, SFT
    omnivideo dedup multi-QA, smol_smoltalk text-only)
  - MimirV12Live.forward_batch live frozen encoding parity for audio_num_layers=13
    (12 Hz SALMONN-2 MLF + All-13 Delta + recon + residual skip)
  - end-to-end forward+backward step through BOTH train_v12_pretrain_live.py and
    train_v12_sft_stage15.py with audio_num_layers=13 live encoders
  - private-by-default HF uploader (dry-run, refusal of public repo, resume)
"""

from __future__ import annotations

import functools
import http.server
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from mimir import wds_format as wf  # noqa: E402
from mimir import wds_dataset as wd  # noqa: E402
from mimir.model_v12_live import MimirV12Live  # noqa: E402
import pack_mimir_wds as packer  # noqa: E402
import produce_v12_cache_a4000 as prod  # noqa: E402
import precache_v12_sft as pre  # noqa: E402
import train_v12_pretrain_live as ptrain  # noqa: E402
import train_v12_sft_stage15 as sft  # noqa: E402
import upload_mimir_wds_hf as uploader  # noqa: E402


# ---------------------------------------------------------------------------
# Shared tiny fixtures
# ---------------------------------------------------------------------------
def _save_tiny_llama(tmpdir: str, vocab: int = 96, hidden: int = 64, layers: int = 2) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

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


def _write_synthetic_mp4(path: Path, frames: int = 30, size: int = 64, with_audio: bool = False) -> None:
    import av

    container = av.open(str(path), mode="w", format="mp4")
    v = container.add_stream("mpeg4", rate=5)
    v.width = size
    v.height = size
    v.pix_fmt = "yuv420p"
    for i in range(frames):
        img = np.zeros((size, size, 3), dtype=np.uint8)
        img[..., 0] = (i * 7) % 256
        img[..., 1] = (i * 3) % 256
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in v.encode(frame):
            container.mux(packet)
    for packet in v.encode():
        container.mux(packet)
    if with_audio:
        sr = 16000
        a = container.add_stream("aac", rate=sr)
        a.layout = "mono"
        t = np.arange(sr * 2, dtype=np.float32) / sr
        pcm = (0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
        aframe = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        aframe.sample_rate = sr
        for packet in a.encode(aframe):
            container.mux(packet)
        for packet in a.encode():
            container.mux(packet)
    container.close()


def _media_bytes(T: int = 4, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    frames = torch.rand(T, 3, 224, 224, generator=g)
    wav = (0.25 * np.sin(np.linspace(0, 2 * np.pi * 220 * T * 0.5, T * 8000))).astype(np.float32)
    return frames, wav, wf.encode_mp4_256_2fps(frames), wf.encode_flac_16k(wav)


def _write_wds_fixture(root: Path, *, T: int = 4, n_realtalk: int = 4, n_val: int = 1) -> None:
    frames, wav, mp4, fl = _media_bytes(T=T)
    wr = wf.WdsShardWriter(root, "realtalk", task="pretrain", split="train", clips_per_shard=2)
    for i in range(n_realtalk):
        meta = wf.build_sample_meta(
            clip_id=f"realtalk:v{i}:t00000", dataset="realtalk", split="train", task="pretrain",
            group_id=f"v{i}", source_video_id=f"v{i}", num_ticks=T,
            has_vision=True, has_audio=True,
            tick_text=["hello", "world"] + [""] * max(0, T - 2),
            transcript="hello world",
        )
        wr.add_clip(meta, mp4, fl)
    wr.close()
    wv = wf.WdsShardWriter(root, "realtalk_val", task="pretrain", split="val", clips_per_shard=10)
    for i in range(n_val):
        meta = wf.build_sample_meta(
            clip_id=f"realtalk_val:v9{i}:t00000", dataset="realtalk_val", split="val", task="pretrain",
            group_id=f"v9{i}", num_ticks=T, has_vision=True, has_audio=True,
            tick_text=["hold", "out"] + [""] * max(0, T - 2), transcript="hold out",
        )
        wv.add_clip(meta, mp4, fl)
    wv.close()
    # MultiDialog audio-only shard
    wm = wf.WdsShardWriter(root, "multidialog", task="pretrain", split="train", clips_per_shard=10)
    meta = wf.build_sample_meta(
        clip_id="multidialog:c00000:s0000", dataset="multidialog", split="train", task="pretrain",
        group_id="c00000", num_ticks=T, has_vision=False, has_audio=True,
        tick_text=["audio", "only"] + [""] * max(0, T - 2), transcript="audio only",
    )
    wm.add_clip(meta, None, fl)
    wm.close()
    # SFT multi-QA AV + audio-only + text-only
    ws = wf.WdsShardWriter(root, "omnivideo", task="sft", split="train", clips_per_shard=10)
    qas = [
        {"id": "q1", "type": "vqa", "prompt": "Question: What happens?\nAnswer:", "answer": "A person waves."},
        {"id": "q2", "type": "vqa", "prompt": "Question: What color?\nAnswer:", "answer": "Blue."},
    ]
    sm = wf.build_sample_meta(
        clip_id="omnivideo:vid1", dataset="omnivideo", split="train", task="sft",
        group_id="g_vid1", num_ticks=T, has_vision=True, has_audio=True,
        tick_text=[""] * T, qas=qas,
    )
    ws.add_clip(sm, mp4, fl)
    sm2 = wf.build_sample_meta(
        clip_id="omnivideo:vid_audio", dataset="omnivideo", split="train", task="sft",
        group_id="g_vid_audio", num_ticks=T, has_vision=False, has_audio=True,
        tick_text=[""] * T, qas=[qas[0]],
    )
    ws.add_clip(sm2, None, fl)
    ws.close()
    wt = wf.WdsShardWriter(root, "smol_smoltalk", task="sft", split="train", clips_per_shard=10)
    tm = wf.build_sample_meta(
        clip_id="text_inst:0:0", dataset="smol_smoltalk", split="train", task="text_sft",
        group_id="g_text", num_ticks=0, has_vision=False, has_audio=False,
        tick_text=[], qas=[{
            "id": "tq", "type": "instruction",
            "prompt": "Question: Hi\nAnswer:", "answer": "Hello there.",
        }],
    )
    wt.add_clip(tm, None, None)
    wt.close()
    wf.write_manifest(root)


# ---------------------------------------------------------------------------
# 1. Codec + schema tests
# ---------------------------------------------------------------------------
def test_mp4_encode_decode_256_2fps_exact_20_frames():
    import av
    import io

    g = torch.Generator().manual_seed(0)
    frames = torch.rand(20, 3, 224, 224, generator=g)
    mp4 = wf.encode_mp4_256_2fps(frames)
    dec = wf.decode_mp4_frames(mp4, target_size=224)
    assert tuple(dec.shape) == (20, 3, 224, 224)
    assert dec.dtype == torch.float32 and float(dec.min()) >= 0.0 and float(dec.max()) <= 1.0
    dec256 = wf.decode_mp4_frames(mp4, target_size=None)
    assert tuple(dec256.shape) == (20, 3, 256, 256)
    with av.open(io.BytesIO(mp4)) as c:
        assert len(c.streams.video) == 1 and len(c.streams.audio) == 0
        v = c.streams.video[0]
        assert v.codec_context.name == "h264"
        assert int(v.width) == 256 and int(v.height) == 256
        assert int(v.average_rate.numerator) == 2 and int(v.average_rate.denominator) == 1
        assert int(v.frames) == 20


def test_flac_16k_lossless_parity_exact_samples():
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    wav = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    fl = wf.encode_flac_16k(wav)
    import io
    import soundfile as sf

    info = sf.info(io.BytesIO(fl))
    assert info.samplerate == 16000 and info.channels == 1
    assert info.subtype == "PCM_16"
    dec = wf.decode_flac_16k(fl)
    assert dec.shape == wav.shape and dec.dtype == np.float32
    assert float(np.abs(dec - wav).max()) < 1e-4
    # target_samples pads / trims exactly
    dec_pad = wf.decode_flac_16k(fl, target_samples=wav.size + 5)
    assert dec_pad.shape[0] == wav.size + 5 and np.allclose(dec_pad[-5:], 0.0)
    dec_trim = wf.decode_flac_16k(fl, target_samples=1000)
    assert dec_trim.shape[0] == 1000


def test_metadata_schema_validation_and_raw_tick_text():
    meta = wf.build_sample_meta(
        clip_id="realtalk:v:t0", dataset="realtalk", split="train", task="pretrain",
        has_vision=True, has_audio=True, num_ticks=3,
        tick_text=["Wait,", "you", ""], transcript="Wait, you",
    )
    assert meta["schema_version"] == 1
    assert meta["tick_text"] == ["Wait,", "you", ""]
    assert all(isinstance(x, str) for x in meta["tick_text"])
    assert meta["fps"] == 2.0 and meta["audio_sr"] == 16000
    assert meta["sampling_mode"] == "contiguous_2hz"
    wf.validate_sample_meta(meta)
    bad = dict(meta); bad["tick_text"] = [1, 2, 3]
    with pytest.raises(ValueError):
        wf.validate_sample_meta(bad)
    bad2 = dict(meta); bad2["tick_text"] = ["only one"]
    with pytest.raises(ValueError):
        wf.validate_sample_meta(bad2)
    bad3 = dict(meta); bad3["schema_version"] = 99
    with pytest.raises(ValueError):
        wf.validate_sample_meta(bad3)
    # SFT defaults
    sm = wf.build_sample_meta(
        clip_id="omnivideo:x", dataset="omnivideo", split="train", task="sft",
        has_vision=True, has_audio=True, num_ticks=2, tick_text=["", ""],
        qas=[{"id": "q", "type": "vqa", "prompt": "p", "answer": "a"}],
    )
    assert sm["sampling_mode"] == "adaptive_full_clip"
    tm = wf.build_sample_meta(
        clip_id="text:0", dataset="smol_smoltalk", split="train", task="text_sft",
        has_vision=False, has_audio=False, num_ticks=0, tick_text=[],
        qas=[{"id": "q", "type": "instruction", "prompt": "p", "answer": "a"}],
    )
    assert tm["sampling_mode"] == "text_only" and tm["num_ticks"] == 0


def test_writer_atomic_resume_recovery_merge_manifest():
    import hashlib

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "wds"
        frames, wav, mp4, fl = _media_bytes(T=2)
        meta = lambda cid, gid: wf.build_sample_meta(
            clip_id=cid, dataset="realtalk", split="train", task="pretrain",
            group_id=gid, num_ticks=2, has_vision=True, has_audio=True,
            tick_text=["a", "b"], qas=[{"id": "q", "type": "qa", "prompt": "p", "answer": "a"}],
        )
        wr = wf.WdsShardWriter(root, "realtalk", task="pretrain", split="train", clips_per_shard=2)
        wr.add_clip(meta("c0", "g0"), mp4, fl)
        wr.add_clip(meta("c1", "g1"), mp4, fl)  # flushes shard 0
        wr.add_clip(meta("c2", "g2"), mp4, fl)
        wr.close()
        d = root / "pretrain" / "realtalk"
        idx = json.loads((d / "index.json").read_text())
        for key in ("shards", "completed_clip_ids", "completed_sources", "n_clips", "n_qas", "size_bytes", "sha256"):
            assert key in idx, key
        assert idx["n_clips"] == 3 and idx["n_qas"] == 3
        assert not list(d.glob("*.tmp"))
        for e in idx["shards"]:
            fp = d / e["file"]
            assert fp.exists()
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
            assert e["sha256"] == h
            assert e["size_bytes"] == fp.stat().st_size
        # Resume skips completed clips and never duplicates.
        wr2 = wf.WdsShardWriter(root, "realtalk", task="pretrain", split="train", clips_per_shard=2)
        assert wr2.is_done("c0") and wr2.is_done("c1") and wr2.is_done("c2")
        consumed = wr2.add_clip(meta("c0", "g0"), mp4, fl)
        assert consumed is None and len(wr2.pending) == 0
        wr2.add_clip(meta("c3", "g3"), mp4, fl)
        wr2.close()
        idx2 = json.loads((d / "index.json").read_text())
        # c0,c1 in shard0; c2 flushed at close into shard1; c3 in new shard2.
        assert idx2["n_clips"] == 4 and len(idx2["shards"]) == 3
        # Crash recovery: delete index.json, reopen -> recover metadata + sha256
        (d / "index.json").unlink()
        wr3 = wf.WdsShardWriter(root, "realtalk", task="pretrain", split="train", clips_per_shard=2)
        assert wr3.is_done("c0") and wr3.is_done("c3")
        assert len(wr3.shards) == 3
        assert (d / "index.json").exists()
        # completed_sources / rolling-source compatibility
        wr3.mark_parquet_completed("train-00000-of-01357.parquet")
        assert wr3.is_parquet_completed("train-00000-of-01357.parquet")
        assert wr3.verify_clips_committed(["c0", "c1", "c2", "c3"])
        # Partitioned writers + merge_wds_part2
        pdir = root / "pretrain" / "multidialog"
        for si, name in [(0, "p0"), (1, "p1")]:
            w = wf.WdsShardWriter(
                root, "multidialog", task="pretrain", split="train",
                clips_per_shard=1, shard_index=si, num_shards=2,
            )
            for j in range(2):
                m = wf.build_sample_meta(
                    clip_id=f"md:{name}:{j}", dataset="multidialog", split="train",
                    task="pretrain", num_ticks=2, has_vision=False, has_audio=True,
                    tick_text=["x", "y"],
                )
                w.add_clip(m, None, fl)
            w.close()
        merged = wf.merge_wds_part2(pdir)
        assert merged["n_clips"] == 4 and len(merged["shards"]) == 4
        assert len(merged["completed_clip_ids"]) == 4
        man = wf.write_manifest(root)
        assert man["totals"]["n_clips"] == 4 + 4
        keys = set(man["datasets"].keys())
        assert "pretrain/realtalk" in keys and "pretrain/multidialog" in keys


def test_modalities_and_sft_text_only_tar_contents():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "wds"
        _write_wds_fixture(root, T=2, n_realtalk=1, n_val=1)
        base = root
        # AV sample: mp4 + flac + json
        av_tar = sorted((base / "pretrain" / "realtalk").glob("*.tar"))[0]
        s = list(wf.iter_tar_samples(av_tar))[0]
        assert s["mp4"] and s["flac"] and s["meta"]["has_vision"] and s["meta"]["has_audio"]
        # Audio-only: no mp4 entry at all
        md_tar = sorted((base / "pretrain" / "multidialog").glob("*.tar"))[0]
        import tarfile

        with tarfile.open(md_tar) as tf:
            names = [m.name for m in tf.getmembers()]
        assert all(not n.endswith(".mp4") for n in names)
        assert any(n.endswith(".flac") for n in names) and any(n.endswith(".json") for n in names)
        # Text-only: only .json
        txt_tar = sorted((base / "sft" / "smol_smoltalk").glob("*.tar"))[0]
        with tarfile.open(txt_tar) as tf:
            names = [m.name for m in tf.getmembers()]
        assert names and all(n.endswith(".json") for n in names)
        ts = list(wf.iter_tar_samples(txt_tar))[0]
        assert ts["meta"]["task"] == "text_sft" and ts["meta"]["sampling_mode"] == "text_only"
        assert ts["meta"]["has_vision"] is False and ts["meta"]["has_audio"] is False
        # SFT multi-QA stored ONCE per unique clip
        om_tar = sorted((base / "sft" / "omnivideo").glob("*.tar"))[0]
        samples = list(wf.iter_tar_samples(om_tar))
        multi = [s for s in samples if s["meta"]["has_vision"] and s["meta"]["has_audio"]][0]
        assert multi["meta"]["task"] == "sft"
        assert multi["meta"]["sampling_mode"] == "adaptive_full_clip"
        assert len(multi["meta"]["qas"]) == 2
        assert all(set(q.keys()) >= {"id", "type", "prompt", "answer"} for q in multi["meta"]["qas"])
        audio_only = [s for s in samples if not s["meta"]["has_vision"]][0]
        assert audio_only["mp4"] is None and audio_only["flac"] is not None


# ---------------------------------------------------------------------------
# 2. Local + HF streaming datasets
# ---------------------------------------------------------------------------
def test_local_datasets_tokenize_on_the_fly_ddp_sharding_and_sft():
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "wds"
        tiny = Path(td) / "tiny"
        _save_tiny_llama(str(tiny))
        tok = AutoTokenizer.from_pretrained(str(tiny))
        _write_wds_fixture(root, T=2, n_realtalk=4, n_val=1)

        ds = wd.MimirWdsPretrainDataset(
            wds_dir=root, datasets=["realtalk"], tokenizer=tok, num_ticks=2,
            shuffle_buf=0, rank=0, world_size=1,
        )
        assert len(ds) == 4
        sample = ds[0]
        assert tuple(sample["frames"].shape) == (2, 3, 224, 224)
        assert tuple(sample["wav"].shape) == (2 * 8000,)
        expected = [tok.encode("hello", add_special_tokens=False),
                    tok.encode("world", add_special_tokens=False)]
        assert sample["tick_text"][:2] == expected
        assert all(isinstance(x, list) for x in sample["tick_text"])
        assert sample["is_rt"] is True

        # Audio-only sample (no video frames)
        dsm = wd.MimirWdsPretrainDataset(
            wds_dir=root, datasets=["multidialog"], tokenizer=tok, num_ticks=2,
            shuffle_buf=0,
        )
        sm = dsm[0]
        assert sm["frames"] is None and sm["wav"] is not None and sm["is_rt"] is False

        # Val dataset
        vds = wd.MimirWdsValDataset(wds_dir=root, tokenizer=tok, num_ticks=2)
        assert len(vds) == 1
        vs = vds[0]
        assert vs["clip_id"].startswith("realtalk_val:") and vs["frames"] is not None

        # DDP rank sharding via shard assignment: rank 0 gets shard 1, rank 1 gets shard 0.
        seen = {}
        for rank in (0, 1):
            rds = wd.MimirWdsPretrainDataset(
                wds_dir=root, datasets=["realtalk"], tokenizer=tok, num_ticks=2,
                shuffle_buf=0, rank=rank, world_size=2,
            )
            ids = set()
            for _ in range(2):
                try:
                    ids.add(rds[0]["clip_id"])
                except Exception:
                    break
            seen[rank] = ids
        assert seen[0].isdisjoint(seen[1])
        assert seen[0] | seen[1] == {
            "realtalk:v0:t00000", "realtalk:v1:t00000",
            "realtalk:v2:t00000", "realtalk:v3:t00000",
        }

        # Sample-level hash sharding when only 1 shard is shared by 2 workers.
        root1 = Path(td) / "wds1"
        frames, wav, mp4, fl = _media_bytes(T=2)
        w = wf.WdsShardWriter(root1, "realtalk", task="pretrain", split="train", clips_per_shard=10)
        for i in range(4):
            m = wf.build_sample_meta(
                clip_id=f"realtalk:v{i}:t00000", dataset="realtalk", split="train",
                task="pretrain", group_id=f"v{i}", num_ticks=2,
                has_vision=True, has_audio=True, tick_text=["a", "b"],
            )
            w.add_clip(m, mp4, fl)
        w.close()
        r0 = wd.MimirWdsPretrainDataset(wds_dir=root1, datasets=["realtalk"], tokenizer=tok, num_ticks=2, shuffle_buf=0, rank=0, world_size=2)
        r1 = wd.MimirWdsPretrainDataset(wds_dir=root1, datasets=["realtalk"], tokenizer=tok, num_ticks=2, shuffle_buf=0, rank=1, world_size=2)
        ids0 = {r0[i]["clip_id"] for i in range(4)}
        ids1 = {r1[i]["clip_id"] for i in range(4)}
        assert ids0.isdisjoint(ids1) and len(ids0 | ids1) == 4

        # SFT dataset: AV multi-QA, audio-only, text-only; labels mask prompt and sensory ticks.
        sds = wd.MimirWdsSftDataset(
            wds_dir=root, mix="omnivideo:1.0", split="train", val_frac=0.0,
            tokenizer=tok, num_ticks=2, max_seq_len=128, max_w_per_tick=16,
            n_sensory=10, audio_num_layers=13, audio_tokens_per_tick=6,
            shuffle_buf=4,
        )
        assert len(sds) == 2
        examples = [sds[i] for i in range(4)]
        dsets = {e["clip_id"] for e in examples}
        assert "omnivideo:vid1" in dsets and "omnivideo:vid_audio" in dsets
        ex_av = next(e for e in examples if e["clip_id"] == "omnivideo:vid1")
        assert ex_av["frames"] is not None and ex_av["wav"] is not None
        assert ex_av["sensory_ticks"] == 2
        assert ex_av["tick_text_label_ids"][:2] == [[-100], [-100]]
        assert any(any(t != -100 for t in row) for row in ex_av["tick_text_label_ids"][2:])
        ex_audio = next(e for e in examples if e["clip_id"] == "omnivideo:vid_audio")
        assert ex_audio["frames"] is None and ex_audio["wav"] is not None
        assert ex_audio["drop_v"] is True and ex_audio["drop_a"] is False
        # Text-only WDS
        tds = wd.MimirWdsSftDataset(
            wds_dir=root, mix="smol_smoltalk:1.0", split="train", val_frac=0.0,
            tokenizer=tok, num_ticks=2, max_seq_len=128, n_sensory=10,
            audio_num_layers=13, audio_tokens_per_tick=6, shuffle_buf=0,
        )
        tex = tds[0]
        assert tex["text_only"] is True and tex["sensory_ticks"] == 0
        assert tex["frames"] is None and tex["wav"] is None
        assert tex["drop_v"] is True and tex["drop_a"] is True


def test_rolling_wds_shard_discovery_picks_up_new_shard_mid_iteration():
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as td:
        tiny = Path(td) / "tiny"
        _save_tiny_llama(str(tiny))
        tok = AutoTokenizer.from_pretrained(str(tiny))
        T = 2
        frames, wav, mp4, fl = _media_bytes(T=T)

        def add_one(root: Path, tag: str, clips_per_shard: int = 1):
            w = wf.WdsShardWriter(
                root, "realtalk", task="pretrain", split="train",
                clips_per_shard=clips_per_shard,
            )
            meta = wf.build_sample_meta(
                clip_id=f"realtalk:{tag}:t00000", dataset="realtalk",
                split="train", task="pretrain", group_id=tag, num_ticks=T,
                has_vision=True, has_audio=True,
                tick_text=["hello", "world"], transcript="hello world",
            )
            entry = w.add_clip(meta, mp4, fl) or w.close()
            w.close()
            return entry

        # --- (a) pass-end refresh picks up a newly committed shard, ignores .tar.tmp
        root = Path(td) / "wds_pass_end"
        add_one(root, "a0")
        ds = wd.MimirWdsPretrainDataset(
            wds_dir=root, datasets=["realtalk"], tokenizer=tok, num_ticks=T,
            shuffle_buf=0, refresh_interval_s=60.0,
        )
        assert len(ds) == 1
        assert ds[0]["clip_id"] == "realtalk:a0:t00000"
        add_one(root, "a1")
        (root / "pretrain" / "realtalk" / "train-000009.tar.tmp").write_bytes(b"partial")
        assert ds[0]["clip_id"] == "realtalk:a1:t00000"
        assert len(ds) == 2

        # --- (b) periodic refresh discovers a new shard while old shard is mid-read
        root_p = Path(td) / "wds_periodic"
        w = wf.WdsShardWriter(
            root_p, "realtalk", task="pretrain", split="train", clips_per_shard=2,
        )
        for tag in ("p0", "p1"):
            meta = wf.build_sample_meta(
                clip_id=f"realtalk:{tag}:t00000", dataset="realtalk",
                split="train", task="pretrain", group_id=tag, num_ticks=T,
                has_vision=True, has_audio=True,
                tick_text=["hello", "world"], transcript="hello world",
            )
            w.add_clip(meta, mp4, fl)
        w.close()
        dsp = wd.MimirWdsPretrainDataset(
            wds_dir=root_p, datasets=["realtalk"], tokenizer=tok, num_ticks=T,
            shuffle_buf=0, refresh_interval_s=0.05,
        )
        assert dsp[0]["clip_id"] == "realtalk:p0:t00000"
        add_one(root_p, "p2")
        time.sleep(0.07)
        # Old shard still has its second clip; new shard is appended for after it.
        assert dsp[0]["clip_id"] == "realtalk:p1:t00000"
        assert dsp[0]["clip_id"] == "realtalk:p2:t00000"

        # --- (c) DDP shard assignment is preserved for newly discovered shards
        root_d = Path(td) / "wds_ddp"
        add_one(root_d, "d0")
        add_one(root_d, "d1")
        r0 = wd.MimirWdsPretrainDataset(
            wds_dir=root_d, datasets=["realtalk"], tokenizer=tok, num_ticks=T,
            shuffle_buf=0, rank=0, world_size=2, refresh_interval_s=60.0,
        )
        r1 = wd.MimirWdsPretrainDataset(
            wds_dir=root_d, datasets=["realtalk"], tokenizer=tok, num_ticks=T,
            shuffle_buf=0, rank=1, world_size=2, refresh_interval_s=60.0,
        )
        assert r0[0]["clip_id"] == "realtalk:d0:t00000"
        assert r1[0]["clip_id"] == "realtalk:d1:t00000"
        add_one(root_d, "d2")
        # Index 2 % 2 == 0 -> only rank 0 owns the new shard; rank 1 cycles epoch.
        assert r0[0]["clip_id"] == "realtalk:d2:t00000"
        assert r1[0]["clip_id"] == "realtalk:d1:t00000"
        assert len(r0) == 3

        # --- (d) refresh_interval_s=0 disables rolling discovery
        root_off = Path(td) / "wds_off"
        add_one(root_off, "o0")
        dso = wd.MimirWdsPretrainDataset(
            wds_dir=root_off, datasets=["realtalk"], tokenizer=tok, num_ticks=T,
            shuffle_buf=0, refresh_interval_s=0.0,
        )
        assert dso.refresh_interval_s == 0.0
        assert dso[0]["clip_id"] == "realtalk:o0:t00000"
        add_one(root_off, "o1")
        # With refresh disabled, the finished shard replays its epoch instead.
        assert dso[0]["clip_id"] == "realtalk:o0:t00000"


def test_hf_streaming_offline_auth_header_shuffle_buffer():
    from transformers import AutoTokenizer

    class Handler(http.server.SimpleHTTPRequestHandler):
        seen = []

        def do_GET(self):
            Handler.seen.append((self.path, self.headers.get("Authorization")))
            return super().do_GET()

        def log_message(self, *args):
            pass

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "wds"
        tiny = Path(td) / "tiny"
        _save_tiny_llama(str(tiny))
        tok = AutoTokenizer.from_pretrained(str(tiny))
        _write_wds_fixture(root, T=2, n_realtalk=4, n_val=1)
        Handler.seen = []
        handler = functools.partial(Handler, directory=str(root))
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            ds = wd.MimirWdsPretrainDataset(
                hf_repo="hungphongtrn/private-test-repo",
                base_url=f"http://127.0.0.1:{port}",
                hf_token="hf_secret_test_token",
                datasets=["realtalk"],
                tokenizer=tok,
                num_ticks=2,
                shuffle_buf=4,
                seed=123,
            )
            assert len(ds) == 4
            got = [ds[i]["clip_id"] for i in range(4)]
            # Train single-dataset epoch replay can refill the shuffle buffer
            # from the next epoch as soon as the first pass ends, so check all
            # clips are reachable across draws rather than requiring 4 unique
            # ids in the first 4 calls.
            all_ids = {f"realtalk:v{i}:t00000" for i in range(4)}
            assert set(got) <= all_ids
            assert set(got + [ds[i]["clip_id"] for i in range(12)]) == all_ids
            # shuffle buffer changes order relative to deterministic shard order
            assert got != [f"realtalk:v{i}:t00000" for i in range(4)]
            s = ds[0]
            assert tuple(s["frames"].shape) == (2, 3, 224, 224)
            assert s["wav"] is not None
            # Private token header on every request and direct tar streaming endpoints
            assert Handler.seen
            assert all(auth == "Bearer hf_secret_test_token" for _, auth in Handler.seen)
            paths = [p for p, _ in Handler.seen]
            assert any(p == "/manifest.json" for p in paths)
            assert any(p.endswith("/index.json") for p in paths)
            assert any(p.endswith(".tar") for p in paths)
            # HF backend index + manifest fallback also works
            be = wd.HfWdsBackend("hungphongtrn/private-test-repo", token="hf_secret_test_token", base_url=f"http://127.0.0.1:{port}")
            assert "realtalk" in be.list_datasets("pretrain")
            entries = be.get_index("pretrain", "realtalk")
            assert len(entries) == 2
        finally:
            srv.shutdown()
            srv.server_close()


# ---------------------------------------------------------------------------
# 3. Packer tests
# ---------------------------------------------------------------------------
def test_packer_smoke_test_cli():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "pack_mimir_wds.py"), "--smoke-test"],
        capture_output=True, text=True, timeout=180,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "[wds-smoke] OK" in proc.stdout


def test_packer_multidialog_cli_zero_leakage_and_raw_ticks():
    import soundfile as sf

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        raw = root / "raw_md"
        (raw / "data" / "train").mkdir(parents=True)
        (raw / "data" / "val").mkdir(parents=True)
        sr = 16000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        w = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        sf.write(str(raw / "data" / "train" / "a.wav"), w, sr, subtype="PCM_16")
        sf.write(str(raw / "data" / "train" / "b.wav"), w, sr, subtype="PCM_16")
        sf.write(str(raw / "data" / "val" / "leak.wav"), w, sr, subtype="PCM_16")
        rows = [
            {"conv_id": "conv1", "utterance_id": 0, "audpath": "train/a.wav", "value": "hello world"},
            {"conv_id": "conv1", "utterance_id": 1, "audpath": "train/b.wav", "value": "goodbye now"},
            {"conv_id": "conv2", "utterance_id": 0, "audpath": "val/leak.wav", "value": "must not leak"},
        ]
        (raw / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        out = root / "wds"
        proc = subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "pack_mimir_wds.py"),
                "--out-dir", str(out), "--datasets", "multidialog",
                "--multidialog-dir", str(raw), "--num-ticks", "2",
                "--workers", "2", "--log-every", "1",
            ],
            capture_output=True, text=True, timeout=180,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
        shards = list((out / "pretrain" / "multidialog").glob("*.tar"))
        samples = [s for p in shards for s in wf.iter_tar_samples(p)]
        assert samples
        assert all("conv2" not in s["meta"]["clip_id"] for s in samples)
        assert all("val/" not in json.dumps(s["meta"]) for s in samples)
        for s in samples:
            meta = s["meta"]
            assert meta["has_vision"] is False and meta["has_audio"] is True
            assert s["mp4"] is None and s["flac"] is not None
            assert len(meta["tick_text"]) == 2
            assert all(isinstance(x, str) for x in meta["tick_text"])
            assert meta["sampling_mode"] == "contiguous_2hz"
            assert meta["task"] == "pretrain"


def test_packer_realtalk_val_split_matches_producer_and_e2e_decode():
    heldout = set(ptrain.HELDOUT_REALTALK_VIDS)
    assert len(heldout) == 8
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        raw = root / "raw_rt"
        (raw / "videos_extracted").mkdir(parents=True)
        (raw / "audio_extracted" / "audio").mkdir(parents=True)
        (raw / "asr_extracted" / "asr").mkdir(parents=True)
        segs = [{"start": 0.0, "end": 13.0, "text": "wait are you serious"}]
        for vid in sorted(heldout) + ["train_vid_x"]:
            (raw / "videos_extracted" / f"{vid}.avi").write_bytes(b"x")
            (raw / "audio_extracted" / "audio" / f"{vid}.mp3").write_bytes(b"x")
            (raw / "asr_extracted" / "asr" / f"{vid}.json").write_text(json.dumps({"segments": segs}))

        train_idx = ptrain.build_realtalk_index(raw, heldout_only=False)
        val_idx = ptrain.build_realtalk_index(raw, heldout_only=True)
        assert {it["vid"] for it in train_idx} == {"train_vid_x"}
        assert {it["vid"] for it in val_idx} == heldout
        assert not ({it["vid"] for it in train_idx} & {it["vid"] for it in val_idx})

        train_tasks = list(prod.iter_realtalk_tasks(
            raw, None, 20, 10.0, 0, lambda c: False,
            heldout_only=False, dataset_name="realtalk", max_clips=0,
        ))
        val_tasks = list(prod.iter_realtalk_tasks(
            raw, None, 20, 10.0, 0, lambda c: False,
            heldout_only=True, dataset_name="realtalk_val", max_clips=0,
        ))
        assert len(train_tasks) == 1
        assert train_tasks[0]["vid"] == "train_vid_x"
        assert len(val_tasks) == len(heldout) * 12
        assert {t["dataset"] for t in train_tasks} == {"realtalk"}
        assert {t["dataset"] for t in val_tasks} == {"realtalk_val"}
        for vid in heldout:
            starts = sorted(t["start_s"] for t in val_tasks if t["vid"] == vid)
            assert len(starts) == 12
            max_s = max(1.0, 13.0 - (20 * 0.5 + 1.0))
            expected = [float(f * max_s) for f in np.linspace(0.05, 0.90, 12)]
            assert all(abs(a - b) < 1e-6 for a, b in zip(starts, expected))

        # Raw word-to-tick alignment preserves strings
        ticks = packer._align_realtalk_text_raw(
            [{"start": 0.0, "end": 2.0, "text": "Wait, you serious?"}], 0.0, 20
        )
        assert len(ticks) == 20 and all(isinstance(x, str) for x in ticks)
        assert "Wait," in ticks[0] and "serious?" in " ".join(ticks)

        # End-to-end packer decode with mocked media decode (fast, no AVI/MP3).
        raw2 = root / "raw_rt2"
        for sub in ("videos_extracted", "audio_extracted/audio", "asr_extracted/asr"):
            (raw2 / sub).mkdir(parents=True)
        for vid in ("valvid", "trainvid2"):
            (raw2 / "videos_extracted" / f"{vid}.avi").write_bytes(b"x")
            (raw2 / "audio_extracted" / "audio" / f"{vid}.mp3").write_bytes(b"x")
            (raw2 / "asr_extracted" / "asr" / f"{vid}.json").write_text(json.dumps({"segments": segs}))
        orig_ho = live_ho = ptrain.HELDOUT_REALTALK_VIDS
        orig_vid = packer.live.decode_video_frames_cv2
        orig_aud = packer.live.decode_audio_window_pyav
        orig_argv = sys.argv
        try:
            ptrain.HELDOUT_REALTALK_VIDS = {"valvid"}
            packer.live.decode_video_frames_cv2 = lambda path, start, T: torch.full((T, 3, 224, 224), 0.4)
            packer.live.decode_audio_window_pyav = lambda path, start, dur, sr=16000: np.zeros(int(round(dur * sr)), dtype=np.float32) + 0.1
            out = root / "wds2"
            sys.argv = [
                "pack_mimir_wds.py", "--out-dir", str(out),
                "--datasets", "realtalk,realtalk_val",
                "--realtalk-dir", str(raw2), "--num-ticks", "1",
                "--workers", "2", "--max-clips", "2",
            ]
            assert packer.main(sys.argv[1:]) == 0
            tr_samples = [s for p in sorted((out / "pretrain" / "realtalk").glob("*.tar")) for s in wf.iter_tar_samples(p)]
            va_samples = [s for p in sorted((out / "pretrain" / "realtalk_val").glob("*.tar")) for s in wf.iter_tar_samples(p)]
            assert tr_samples and all("valvid" not in s["meta"]["clip_id"] for s in tr_samples)
            assert va_samples and all(s["meta"]["dataset"] == "realtalk_val" and s["meta"]["split"] == "val" for s in va_samples)
            assert all(s["mp4"] and s["flac"] for s in tr_samples + va_samples)
        finally:
            ptrain.HELDOUT_REALTALK_VIDS = orig_ho
            packer.live.decode_video_frames_cv2 = orig_vid
            packer.live.decode_audio_window_pyav = orig_aud
            sys.argv = orig_argv


def test_packer_omnivideo_dedup_multiqa_and_smol_text_only_cli():
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_root = root / "raw_sft"
        om = data_root / "omnivideo"
        vids = om / "videos"
        vids.mkdir(parents=True)
        _write_synthetic_mp4(vids / "vid_a.mp4", frames=20, size=64, with_audio=False)
        rows = [
            {"video_id": "vid_a", "question_id": "q1", "question": "What happens?", "answer": "A red thing.", "duration": 2.0},
            {"video_id": "vid_a", "question_id": "q2", "question": "What color?", "answer": "Red.", "duration": 2.0},
        ]
        with open(om / "train_oe_70k_formatted.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        sm_dir = data_root / "smol_smoltalk"
        sm_dir.mkdir(parents=True)
        table = pa.Table.from_pylist([
            {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there."}]},
            {"messages": [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "Why sky?"},
                          {"role": "assistant", "content": "Scattering."}]},
        ])
        pq.write_table(table, str(sm_dir / "train-00000-of-00004.parquet"))

        out = root / "wds"
        proc = subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "pack_mimir_wds.py"),
                "--out-dir", str(out), "--datasets", "omnivideo,smol_smoltalk",
                "--data-root", str(data_root), "--num-ticks", "2",
                "--workers", "2", "--clips-per-shard", "10",
            ],
            capture_output=True, text=True, timeout=240,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
        om_shards = sorted((out / "sft" / "omnivideo").glob("*.tar"))
        om_samples = [s for p in om_shards for s in wf.iter_tar_samples(p)]
        assert len(om_samples) == 1  # media stored ONCE for two QAs
        meta = om_samples[0]["meta"]
        assert meta["task"] == "sft" and meta["sampling_mode"] == "adaptive_full_clip"
        assert len(meta["qas"]) == 2
        assert {q["id"] for q in meta["qas"]} == {"omnivideo:q1", "omnivideo:q2"}
        assert meta["has_vision"] is True and meta["has_text"] is True
        assert meta["tick_text"] == [""] * 2
        assert om_samples[0]["mp4"] is not None
        text_shards = sorted((out / "sft" / "smol_smoltalk").glob("*.tar"))
        text_samples = [s for p in text_shards for s in wf.iter_tar_samples(p)]
        assert len(text_samples) == 2
        for s in text_samples:
            assert s["mp4"] is None and s["flac"] is None
            assert s["meta"]["task"] == "text_sft" and s["meta"]["sampling_mode"] == "text_only"
            assert s["meta"]["has_vision"] is False and s["meta"]["has_audio"] is False
            assert len(s["meta"]["qas"]) == 1
        man = json.loads((out / "manifest.json").read_text())
        assert man["datasets"]["sft/omnivideo"]["n_clips"] == 1
        assert man["datasets"]["sft/smol_smoltalk"]["n_clips"] == 2


# ---------------------------------------------------------------------------
# 4. Model live encoding parity + end-to-end trainer steps
# ---------------------------------------------------------------------------
def test_live_feature_rounding_matches_cache_bf16_fp16_contract():
    torch.manual_seed(0)
    x = torch.randn(16, 32, dtype=torch.float32) * 4.0
    helper = MimirV12Live._match_cached_feature_precision

    # CUDA contract: fp32 -> bf16 -> fp16, exactly like FeatureEncoder._to_cache_fp16.
    expected = x.to(torch.bfloat16).to(torch.float16)
    got = helper(x, on_cuda=True)
    assert got.dtype == torch.float16
    assert torch.equal(got, expected)
    # The bf16 intermediate is required: direct fp32->fp16 differs.
    assert not torch.equal(expected, x.to(torch.float16))
    fe = pre.FeatureEncoder.__new__(pre.FeatureEncoder)
    fe.device = torch.device("cuda")
    assert torch.equal(fe._to_cache_fp16(x), expected)
    # Cast-back to model dtype (bf16) keeps the exact same numeric values.
    got_bf16 = helper(x, on_cuda=True, out_dtype=torch.bfloat16)
    assert got_bf16.dtype == torch.bfloat16
    assert torch.equal(got_bf16.float(), expected.float())
    # CPU contract: direct fp32 -> fp16 (no bf16 intermediate), identical to cache.
    got_cpu = helper(x, on_cuda=False)
    assert got_cpu.dtype == torch.float16
    assert torch.equal(got_cpu, x.to(torch.float16))
    assert not torch.equal(got_cpu, expected)
    fe_cpu = pre.FeatureEncoder.__new__(pre.FeatureEncoder)
    fe_cpu.device = torch.device("cpu")
    assert torch.equal(fe_cpu._to_cache_fp16(x), got_cpu)


def test_mimir_live_ml13_parity_and_single_layer():
    with tempfile.TemporaryDirectory() as td:
        _save_tiny_llama(td)
        # Shared fake frozen encoders for exact comparison
        dino = FakeDino()
        wavlm13 = FakeWavLM13(13)
        model = MimirV12Live(
            hf_model_name=td, load_frozen_encoders=False, grad_checkpoint=False,
            vision_resampler="v1", audio_target_hz=12.0, vision_num_queries=4,
            vision_pool_mode="fovea", audio_num_layers=13, audio_ml_target_mode="all",
            audio_ml_sample_layers=3, audio_ml_recon_weight=0.25,
            audio_ml_residual_skip=True, delta_flow_target=True,
        ).float().eval()
        model.dino = dino
        model.wavlm = wavlm13
        enc = pre.FeatureEncoder(
            torch.device("cpu"), dino_model=dino, wavlm_model=wavlm13,
            audio_num_layers=13, audio_target_hz=12.0,
        )
        T1, T2 = 3, 1
        torch.manual_seed(1)
        frames_list = [torch.rand(T1, 3, 224, 224), torch.rand(T2, 3, 224, 224)]
        wavs = torch.zeros(2, T1 * 8000)
        wavs[0, : T1 * 8000] = torch.randn(T1 * 8000) * 0.1
        wavs[1, : T2 * 8000] = torch.randn(T2 * 8000) * 0.1
        vps = enc.encode_vision(frames_list)
        afs = enc.encode_audio([wavs[0, : T1 * 8000].numpy(), wavs[1, : T2 * 8000].numpy()], [T1, T2])
        # Feature parity (fp16 cache contract)
        live_af = model.extract_live_audio_ml13(wavs[0, : T1 * 8000].unsqueeze(0), T1)[0]
        assert float((afs[0].float() - live_af.float()).abs().max()) < 1e-3
        live_vp, _ = model.extract_live_vision(frames_list[0])
        assert float((vps[0].float() - live_vp.float()).abs().max()) < 1e-3
        # Forward parity cached a_ml13 vs raw wav/frames
        aml = torch.zeros(2, T1 * 6, 13, 768, dtype=torch.float16)
        for i, af in enumerate(afs):
            aml[i, : af.shape[0]] = af
        text = [[[2, 3], [4], [5]], [[6], [7], [8]]]
        torch.manual_seed(0)
        cached = model.forward_batch(
            None, None, [T1, T2], text, 0,
            v_patches_list=vps, a_ml13=aml, v_cut_cos_thresh=-1.0,
        )
        torch.manual_seed(0)
        live = model.forward_batch(
            frames_list, wavs, [T1, T2], text, 0, v_cut_cos_thresh=-1.0,
        )
        assert tuple(cached["h"].shape) == tuple(live["h"].shape)
        assert float((cached["h"].float() - live["h"].float()).abs().max()) < 1e-3
        for k in ("l_lm", "l_v", "l_a", "l_a_recon"):
            assert torch.isfinite(live[k])
            assert float((cached[k].float() - live[k].float()).abs().max()) < 1e-3, k
        # Backward through live path reaches MLF / recon / skip parameters
        model.train()
        torch.manual_seed(0)
        out = model.forward_batch(frames_list, wavs, [T1, T2], text, 0, v_cut_cos_thresh=-1.0)
        loss = out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"] + 0.25 * out["l_a_recon"]
        loss.backward()
        named = dict(model.named_parameters())
        for name in ("audio_mlf.0.weight", "audio_ml_recon_head.weight", "audio_skip_gate"):
            p = named[name]
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert float(p.grad.abs().sum()) > 0.0, name

        # Single-layer legacy live path parity (audio_num_layers=1, local 48Hz h48)
        wavlm1 = FakeWavLM13(1)
        m1 = MimirV12Live(
            hf_model_name=td, load_frozen_encoders=False, grad_checkpoint=False,
            vision_resampler="v1", vision_num_queries=4, audio_num_layers=1,
        ).float().eval()
        m1.dino = dino
        m1.wavlm = wavlm1
        enc1 = pre.FeatureEncoder(torch.device("cpu"), dino_model=dino, wavlm_model=wavlm1)
        T = 2
        f1 = torch.rand(T, 3, 224, 224)
        w1 = torch.randn(T * 8000) * 0.1
        vp1 = enc1.encode_vision([f1])[0]
        af1 = enc1.encode_audio([w1.numpy()], [T])[0]
        t1 = [[[2], [3]]]
        torch.manual_seed(0)
        oc = m1.forward_batch(None, None, [T], t1, 0, v_patches_list=[vp1], a_feats=af1.unsqueeze(0), v_cut_cos_thresh=-1.0)
        torch.manual_seed(0)
        ol = m1.forward_batch([f1], w1.unsqueeze(0), [T], t1, 0, v_cut_cos_thresh=-1.0)
        assert float((oc["h"].float() - ol["h"].float()).abs().max()) < 2e-3


def _build_sft_wds_root(root: Path, tiny: Path, T: int = 2):
    tok = __import__("transformers").AutoTokenizer.from_pretrained(str(tiny))
    frames, wav, mp4, fl = _media_bytes(T=T, seed=2)
    train_g = val_g = None
    for i in range(200):
        g = f"g{i}"
        if wd.is_val_group(f"omnivideo:{g}", 0.5):
            if val_g is None:
                val_g = g
        else:
            if train_g is None:
                train_g = g
        if train_g and val_g:
            break
    ws = wf.WdsShardWriter(root, "omnivideo", task="sft", split="train", clips_per_shard=10)
    qas = [
        {"id": "q1", "type": "vqa", "prompt": "Question: What?\nAnswer:", "answer": "A thing."},
        {"id": "q2", "type": "vqa", "prompt": "Question: Color?\nAnswer:", "answer": "Blue."},
    ]
    for g in (train_g, val_g):
        m = wf.build_sample_meta(
            clip_id=f"omnivideo:{g}", dataset="omnivideo", split="train", task="sft",
            group_id=g, num_ticks=T, has_vision=True, has_audio=True,
            tick_text=[""] * T, qas=qas,
        )
        ws.add_clip(m, mp4, fl)
    ws.close()
    wt = wf.WdsShardWriter(root, "smol_smoltalk", task="sft", split="train", clips_per_shard=10)
    tm = wf.build_sample_meta(
        clip_id="text_inst:0:0", dataset="smol_smoltalk", split="train", task="text_sft",
        group_id=train_g, num_ticks=0, has_vision=False, has_audio=False,
        tick_text=[], qas=[{
            "id": "tq", "type": "instruction",
            "prompt": "Question: Hi\nAnswer:", "answer": "Hello there.",
        }],
    )
    wt.add_clip(tm, None, None)
    wt.close()
    wf.write_manifest(root)
    return tok


def test_end_to_end_pretrain_wds_live_ml13_step():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tiny = root / "tiny"
        _save_tiny_llama(str(tiny))
        wds_root = root / "wds"
        _write_wds_fixture(wds_root, T=2, n_realtalk=2, n_val=1)

        class FakeMimir(MimirV12Live):
            def __init__(self, *args, **kwargs):
                kwargs = dict(kwargs)
                kwargs["load_frozen_encoders"] = False
                super().__init__(*args, **kwargs)
                self.dino = FakeDino()
                self.wavlm = FakeWavLM13(13)

        out = root / "out"
        orig_model = ptrain.MimirV12Live
        orig_setup = ptrain.setup_ddp
        orig_argv = sys.argv
        try:
            ptrain.MimirV12Live = FakeMimir
            ptrain.setup_ddp = lambda: (0, 1, 0, torch.device("cpu"))
            argv = [
                "train_v12_pretrain_live.py", "--llm", str(tiny),
                "--wds-dir", str(wds_root), "--wds-shuffle-buf", "2",
                "--steps", "1", "--micro-bs", "1", "--grad-accum", "1",
                "--num-ticks", "2", "--max-seq-len", "128",
                "--eval-every", "1", "--log-every", "1", "--save-every", "0",
                "--out-dir", str(out), "--no-wandb", "--num-workers", "0",
                "--vision-resampler", "v1", "--vision-num-queries", "4",
                "--audio-target-hz", "12", "--audio-num-layers", "13",
                "--audio-ml-target-mode", "all", "--audio-ml-sample-layers", "3",
                "--audio-ml-recon-weight", "0.25", "--audio-ml-residual-skip",
                "--freeze-backbone-steps", "0",
            ]
            sys.argv = argv
            ptrain.main()
        finally:
            ptrain.MimirV12Live = orig_model
            ptrain.setup_ddp = orig_setup
            sys.argv = orig_argv
        ck = out / "step_00001.pt"
        assert ck.exists()
        ckpt = torch.load(str(ck), map_location="cpu", weights_only=False)
        assert ckpt["config"]["audio_num_layers"] == 13
        assert ckpt["config"]["audio_ml_residual_skip"] is True
        assert ckpt["val"] is not None and "full_VA" in ckpt["val"]


def test_collate_live_pure_text_mixed_v14_forward_backward():
    """collate_live must handle pure-text rows and mix them with WDS media rows cleanly."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tiny = root / "tiny"
        _save_tiny_llama(str(tiny))
        tok = __import__("transformers").AutoTokenizer.from_pretrained(str(tiny))
        wds_root = root / "wds"
        _write_wds_fixture(wds_root, T=2, n_realtalk=1, n_val=1)
        jsonl = root / "text.jsonl"
        jsonl.write_text(
            "\n".join(
                json.dumps({"messages": [
                    {"role": "user", "content": f"tok{3 + i} tok{4 + i}"},
                    {"role": "assistant", "content": f"tok{5 + i} tok{6 + i}"},
                ]}) for i in range(6)
            ) + "\n",
            encoding="utf-8",
        )
        media_ds = wd.MimirWdsPretrainDataset(
            wds_dir=wds_root, mix="realtalk:1", tokenizer=tok, num_ticks=2,
            shuffle_buf=0, refresh_interval_s=0.0,
        )
        media_sample = media_ds[0]
        text_ds = ptrain.TextMixDataset(str(jsonl), tok, num_ticks=2, max_w_per_tick=4, length=16)
        text_sample = text_ds[0]

        b = ptrain.collate_live([text_sample, media_sample])
        # Pure-text row: frames None, zero waveform, pure_text mask True, not RT, audio dropped.
        assert b["frames_list"][0] is None
        assert float(b["wavs"][0].abs().sum()) == 0.0
        assert b["pure_text_mask"] == [True, False]
        assert bool(b["is_rt"][0]) is False and bool(b["drop_a"][0]) is True
        assert b["frames_list"][1] is not None and float(b["wavs"][1].abs().sum()) > 0.0

        model = MimirV12Live(
            hf_model_name=str(tiny), load_frozen_encoders=False, grad_checkpoint=False,
            vision_resampler="v1", audio_target_hz=12.0, vision_num_queries=4,
            vision_pool_mode="fovea", audio_num_layers=13, audio_ml_target_mode="all",
            audio_ml_sample_layers=3, audio_ml_recon_weight=0.25,
            audio_ml_residual_skip=True, modality_decoupled_norm=True,
            delta_flow_target=True,
        ).float()
        model.dino = FakeDino()
        model.wavlm = FakeWavLM13(13)

        # Forward + backward through a mixed pure-text + WDS-media batch.
        model.train()
        model.zero_grad(set_to_none=True)
        out = model.forward_batch(
            b["frames_list"], b["wavs"], b["ticks_per_clip"], b["tick_text_ids"],
            tok.eos_token_id,
            drop_v_mask=torch.zeros(2, dtype=torch.bool),
            drop_a_mask=b["drop_a"],
            max_seq_len=128, v_cut_cos_thresh=-1.0,
            pure_text_mask=b["pure_text_mask"],
        )
        loss = out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"] + 0.25 * out["l_a_recon"]
        assert torch.isfinite(loss)
        loss.backward()
        named = dict(model.named_parameters())
        for name in ("llm.lm_head.weight", "modality_norms.2.weight"):
            p = named[name]
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert float(p.grad.abs().sum()) > 0.0, name
        for name in ("modality_norms.0.weight", "modality_norms.1.weight", "audio_skip_gate"):
            p = named[name]
            assert p.grad is not None and torch.isfinite(p.grad).all(), name

        # Both-modality-drop (v14 eval text-only condition) must also be finite and differentiable.
        model.zero_grad(set_to_none=True)
        dv = torch.ones(2, dtype=torch.bool)
        da = torch.ones(2, dtype=torch.bool)
        out2 = model.forward_batch(
            b["frames_list"], b["wavs"], b["ticks_per_clip"], b["tick_text_ids"],
            tok.eos_token_id, drop_v_mask=dv, drop_a_mask=da,
            max_seq_len=128, v_cut_cos_thresh=-1.0,
            pure_text_mask=[False, False],
        )
        assert torch.isfinite(out2["l_lm"])
        assert float(out2["l_v"]) == 0.0 and float(out2["l_a"]) == 0.0
        out2["l_lm"].backward()
        assert named["llm.lm_head.weight"].grad is not None
        assert torch.isfinite(named["llm.lm_head.weight"].grad).all()


def test_end_to_end_pretrain_wds_text_mix_live_ml13_step():
    """--wds-dir + --text-mix-ratio/--text-jsonl wiring trains a mixed text+WDS batch."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tiny = root / "tiny"
        _save_tiny_llama(str(tiny))
        wds_root = root / "wds"
        _write_wds_fixture(wds_root, T=2, n_realtalk=2, n_val=1)
        jsonl = root / "text.jsonl"
        jsonl.write_text(
            "\n".join(
                json.dumps({"messages": [
                    {"role": "user", "content": f"tok{3 + i} tok{4 + i}"},
                    {"role": "assistant", "content": f"tok{5 + i} tok{6 + i}"},
                ]}) for i in range(8)
            ) + "\n",
            encoding="utf-8",
        )

        class FakeMimir(MimirV12Live):
            def __init__(self, *args, **kwargs):
                kwargs = dict(kwargs)
                kwargs["load_frozen_encoders"] = False
                super().__init__(*args, **kwargs)
                self.dino = FakeDino()
                self.wavlm = FakeWavLM13(13)

        out = root / "out"
        orig_model = ptrain.MimirV12Live
        orig_setup = ptrain.setup_ddp
        orig_argv = sys.argv
        try:
            ptrain.MimirV12Live = FakeMimir
            ptrain.setup_ddp = lambda: (0, 1, 0, torch.device("cpu"))
            sys.argv = [
                "train_v12_pretrain_live.py", "--llm", str(tiny),
                "--wds-dir", str(wds_root), "--wds-mix", "realtalk:1",
                "--wds-shuffle-buf", "0", "--wds-refresh-s", "0",
                "--text-mix-ratio", "0.2", "--text-jsonl", str(jsonl),
                "--steps", "1", "--micro-bs", "2", "--grad-accum", "1",
                "--num-ticks", "2", "--max-seq-len", "128",
                "--eval-every", "1", "--log-every", "1", "--save-every", "0",
                "--out-dir", str(out), "--no-wandb", "--num-workers", "0",
                "--vision-resampler", "v1", "--vision-num-queries", "4",
                "--audio-target-hz", "12", "--audio-num-layers", "13",
                "--audio-ml-target-mode", "all", "--audio-ml-sample-layers", "3",
                "--audio-ml-recon-weight", "0.25", "--audio-ml-residual-skip",
                "--modality-decoupled-norm", "--delta-flow-target",
                "--freeze-backbone-steps", "0",
            ]
            ptrain.main()
        finally:
            ptrain.MimirV12Live = orig_model
            ptrain.setup_ddp = orig_setup
            sys.argv = orig_argv
        ck = out / "step_00001.pt"
        assert ck.exists()
        ckpt = torch.load(str(ck), map_location="cpu", weights_only=False)
        assert ckpt["config"]["audio_num_layers"] == 13
        assert ckpt["val"] is not None and "text_only" in ckpt["val"]


def test_mixed_text_dataset_with_rolling_wds_refresh():
    """MixedTextDataset composes with MimirWdsPretrainDataset rolling shard refresh."""
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tiny = root / "tiny"
        _save_tiny_llama(str(tiny))
        tok = AutoTokenizer.from_pretrained(str(tiny))
        T = 2
        frames, wav, mp4, fl = _media_bytes(T=T)

        def add_one(wds_root: Path, tag: str):
            w = wf.WdsShardWriter(wds_root, "realtalk", task="pretrain", split="train", clips_per_shard=1)
            meta = wf.build_sample_meta(
                clip_id=f"realtalk:{tag}:t00000", dataset="realtalk", split="train",
                task="pretrain", group_id=tag, num_ticks=T, has_vision=True, has_audio=True,
                tick_text=["tok3", "tok4"], transcript="tok3 tok4",
            )
            w.add_clip(meta, mp4, fl)
            w.close()

        wds_root = root / "wds"
        add_one(wds_root, "r0")
        jsonl = root / "text.jsonl"
        jsonl.write_text(
            json.dumps({"messages": [{"role": "user", "content": "tok5"}, {"role": "assistant", "content": "tok6"}]}) + "\n",
            encoding="utf-8",
        )
        media_ds = wd.MimirWdsPretrainDataset(
            wds_dir=wds_root, datasets=["realtalk"], tokenizer=tok, num_ticks=T,
            shuffle_buf=0, refresh_interval_s=60.0,
        )
        text_ds = ptrain.TextMixDataset(str(jsonl), tok, num_ticks=T, max_w_per_tick=4, length=len(media_ds))
        mixed = ptrain.MixedTextDataset(media_ds, text_ds, 0.5)
        assert len(mixed) == 1
        # idx 2 -> u=0.74 >= 0.5 -> media shard r0
        assert mixed[2]["clip_id"] == "realtalk:r0:t00000"
        add_one(wds_root, "r1")
        # idx 5 -> u=0.85 -> media; previous pass exhausted so rolling refresh picks r1.
        assert mixed[5]["clip_id"] == "realtalk:r1:t00000"
        assert len(mixed) == 2
        # idx 0 -> u=0.0 -> pure text sample with frames/wav None
        txt = mixed[0]
        assert txt["pure_text"] is True and txt.get("frames") is None and txt.get("wav") is None


def test_eval_heldout_realtalk_four_passes_identical_wds_val_clips():
    """4-pass eval_heldout_realtalk over MimirWdsValDataset sees identical 96 clips each pass."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tiny = root / "tiny"
        _save_tiny_llama(str(tiny))
        tok = __import__("transformers").AutoTokenizer.from_pretrained(str(tiny))
        wds_root = root / "wds"
        _write_wds_fixture(wds_root, T=2, n_realtalk=1, n_val=96)
        val_ds = wd.MimirWdsValDataset(
            wds_dir=wds_root, tokenizer=tok, num_ticks=2, shuffle_buf=0,
            rank=0, world_size=1, seed=42, refresh_interval_s=0.0,
        )
        assert len(val_ds) == 96

        class RecordingVal:
            def __init__(self, ds):
                self.ds = ds
                self.ids = []

            def __len__(self):
                return len(self.ds)

            def __getitem__(self, idx):
                s = self.ds[idx]
                self.ids.append(s["clip_id"])
                return s

        from torch.utils.data import DataLoader

        rec = RecordingVal(val_ds)
        loader = DataLoader(rec, batch_size=16, shuffle=False, num_workers=0, collate_fn=ptrain.collate_live)
        model = MimirV12Live(
            hf_model_name=str(tiny), load_frozen_encoders=False, grad_checkpoint=False,
            vision_resampler="v1", audio_target_hz=12.0, vision_num_queries=4,
            vision_pool_mode="fovea", audio_num_layers=13, audio_ml_target_mode="all",
            audio_ml_sample_layers=3, audio_ml_recon_weight=0.25,
            audio_ml_residual_skip=True, modality_decoupled_norm=True,
            delta_flow_target=True,
        ).float()
        model.dino = FakeDino()
        model.wavlm = FakeWavLM13(13)

        ev = ptrain.eval_heldout_realtalk(
            model, loader, tok.eos_token_id, torch.device("cpu"), max_seq_len=128,
        )
        assert len(rec.ids) == 4 * 96
        passes = [rec.ids[i * 96 : (i + 1) * 96] for i in range(4)]
        assert all(p == passes[0] for p in passes[1:])
        assert len(set(passes[0])) == 96
        for name in ("full_VA", "blind_A", "deaf_V", "text_only"):
            assert name in ev
            assert math.isfinite(ev[name]["lm_loss"]) and ev[name]["lm_loss"] > 0.0
            assert math.isfinite(ev[name]["ppl"]) and 0.0 < ev[name]["ppl"] < 1e6
        assert math.isfinite(ev["text_only"]["lm_loss"]) and ev["text_only"]["lm_loss"] < 20.0
        assert math.isfinite(ev["text_only"]["ppl"]) and ev["text_only"]["ppl"] < 1e6


def test_end_to_end_sft_wds_live_ml13_step():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tiny = root / "tiny"
        _save_tiny_llama(str(tiny))
        wds_root = root / "wds"
        _build_sft_wds_root(wds_root, tiny, T=2)
        model = MimirV12Live(
            hf_model_name=str(tiny), load_frozen_encoders=False, grad_checkpoint=False,
            vision_resampler="v1", audio_target_hz=12.0, vision_num_queries=4,
            vision_pool_mode="fovea", audio_num_layers=13, audio_ml_target_mode="all",
            audio_ml_sample_layers=3, audio_ml_recon_weight=0.25,
            audio_ml_residual_skip=True, delta_flow_target=True,
        ).float()
        model.dino = FakeDino()
        model.wavlm = FakeWavLM13(13)

        def fake_load(init_ckpt, llm_name=None, load_frozen_encoders=True,
                      grad_checkpoint=False, device=None, encoder_dtype=None):
            info = {
                "loaded": 1, "loaded_non_resampler": 1,
                "skipped_resampler_count": 0, "skipped_shape_count": 0,
                "missing_required_count": 0, "missing_required_keys": [],
                "model_config": {"v_cut_cos_thresh": 0.5}, "n_sensory": 10,
            }
            return model, info, {"step": 0}

        out = root / "out"
        orig_load = sft.load_v12_model_from_checkpoint
        orig_setup = sft.setup_ddp
        orig_argv = sys.argv
        try:
            sft.load_v12_model_from_checkpoint = fake_load
            sft.setup_ddp = lambda: (0, 1, 0, torch.device("cpu"))
            sys.argv = [
                "train_v12_sft_stage15.py", "--init-ckpt", "dummy.pt", "--llm", str(tiny),
                "--sft-wds-dir", str(wds_root),
                "--sft-wds-mix", "omnivideo:0.7,smol_smoltalk:0.3",
                "--sft-wds-shuffle-buf", "2",
                "--steps", "1", "--micro-bs", "1", "--grad-accum", "1",
                "--num-ticks", "2", "--max-seq-len", "128",
                "--eval-every", "1", "--val-frac", "0.5", "--val-max-examples", "4",
                "--aux-recon-weight", "0.1", "--out-dir", str(out),
                "--no-wandb", "--num-workers", "0", "--seed", "42",
            ]
            sft.main()
        finally:
            sft.load_v12_model_from_checkpoint = orig_load
            sft.setup_ddp = orig_setup
            sys.argv = orig_argv
        ck = out / "step_00001.pt"
        assert ck.exists()
        ckpt = torch.load(str(ck), map_location="cpu", weights_only=False)
        assert ckpt["config"]["audio_num_layers"] == 13
        assert ckpt["config"]["audio_ml_residual_skip"] is True
        assert ckpt["val"] is not None and "lm_loss" in ckpt["val"]


# ---------------------------------------------------------------------------
# 5. Uploader tests
# ---------------------------------------------------------------------------
class FakeHFApi:
    def __init__(self, private_info=True):
        self.create_calls = []
        self.uploads = []
        self.remote = {}
        self.private_info = private_info

    def create_repo(self, **kwargs):
        self.create_calls.append(kwargs)

    def repo_info(self, **kwargs):
        return SimpleNamespace(private=self.private_info)

    def list_repo_tree(self, *args, **kwargs):
        return [SimpleNamespace(path=p, size=s) for p, s in self.remote.items()]

    def upload_file(self, **kwargs):
        self.uploads.append(kwargs["path_in_repo"])


def test_upload_private_default_public_refusal_resume_and_dry_run():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "wds"
        _write_wds_fixture(root, T=2, n_realtalk=1, n_val=1)
        # Dry-run writes manifest + README and never touches network
        res = uploader.upload_wds(root, "hungphongtrn/mimir-av-webdataset", dry_run=True)
        assert res["private"] is True and res["dry_run"] is True
        assert (root / "manifest.json").exists() and (root / "README.md").exists()
        assert "manifest.json" in res["files"] and "README.md" in res["files"]
        assert "PRIVATE" in (root / "README.md").read_text()
        # Private default create_repo + resumable skip by remote size
        api = FakeHFApi(private_info=True)
        first = uploader.upload_wds(root, "hungphongtrn/mimir-av-webdataset", api=api)
        assert api.create_calls and api.create_calls[0]["private"] is True
        assert first["uploaded"] == len(first["files"])
        assert api.uploads[-1] == "manifest.json"
        # Mark some remote files present with matching sizes; they are skipped.
        target_file = next(iter(first["files"][1:]))
        api.remote[target_file] = (root / target_file).stat().st_size
        api.uploads = []
        second = uploader.upload_wds(root, "hungphongtrn/mimir-av-webdataset", api=api)
        assert second["skipped"] >= 1
        assert target_file not in api.uploads
        # Existing public repo is refused unless --allow-public explicitly passed.
        api_pub = FakeHFApi(private_info=False)
        with pytest.raises(RuntimeError):
            uploader.upload_wds(root, "hungphongtrn/public-repo", api=api_pub)
        assert api_pub.uploads == []
        api_pub2 = FakeHFApi(private_info=False)
        ok = uploader.upload_wds(root, "hungphongtrn/public-repo", allow_public=True, api=api_pub2)
        assert ok["private"] is False and api_pub2.create_calls[0]["private"] is False


def test_cli_help_exposes_new_flags():
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    for script, flags in [
        ("scripts/train_v12_pretrain_live.py", ["--wds-dir", "--wds-hf-repo", "--wds-val-dir", "--wds-shuffle-buf", "--wds-refresh-s"]),
        ("scripts/train_v12_sft_stage15.py", ["--sft-wds-dir", "--sft-wds-hf-repo"]),
        ("scripts/pack_mimir_wds.py", ["--finevideo-auto-download", "--finevideo-shard-range", "--seamless-batch-range",
                                       "--delete-raw-after-extract", "--shard-index", "--num-shards", "--smoke-test"]),
        ("scripts/upload_mimir_wds_hf.py", ["--allow-public", "--repo-id"]),
    ]:
        proc = subprocess.run([sys.executable, str(ROOT / script), "--help"],
                              capture_output=True, text=True, timeout=120, env=env)
        assert proc.returncode == 0, proc.stderr
        for f in flags:
            assert f in proc.stdout, f"{f} missing from {script}"


def _write_pretrain_clips(
    root: Path,
    dataset: str,
    start: int,
    count: int,
    *,
    clips_per_shard: int = 2,
    has_vision: bool = True,
    has_audio: bool = True,
    split: str = "train",
    T: int = 2,
):
    _, _, mp4, fl = _media_bytes(T=T)
    wr = wf.WdsShardWriter(
        root, dataset, task="pretrain", split=split, clips_per_shard=clips_per_shard
    )
    prefix = "realtalk_val" if split == "val" else dataset
    for i in range(start, start + count):
        meta = wf.build_sample_meta(
            clip_id=f"{prefix}:c{i:04d}:t00000",
            dataset=dataset,
            split=split,
            task="pretrain",
            group_id=f"g{i}",
            num_ticks=T,
            has_vision=has_vision,
            has_audio=has_audio,
            tick_text=["tok3", "tok4"][:T] + [""] * max(0, T - 2),
            transcript="tok3 tok4",
        )
        wr.add_clip(meta, mp4 if has_vision else None, fl if has_audio else None)
    wr.close()


def test_train_single_dataset_wrap_prevents_asymmetric_mix_collapse():
    """Small AV dataset keeps its ~70% share after wrapping while big audio streams."""
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "wds"
        tiny = Path(td) / "tiny"
        _save_tiny_llama(str(tiny))
        tok = AutoTokenizer.from_pretrained(str(tiny))
        _write_pretrain_clips(
            root, "small_av", 0, 4, clips_per_shard=2, has_vision=True, has_audio=True
        )
        _write_pretrain_clips(
            root, "big_audio", 0, 40, clips_per_shard=10, has_vision=False, has_audio=True
        )
        ds = wd.MimirWdsPretrainDataset(
            wds_dir=root,
            mix={"small_av": 0.70, "big_audio": 0.30},
            tokenizer=tok,
            num_ticks=2,
            split="train",
            shuffle_buf=8,
            refresh_interval_s=0.0,
        )
        draws = [ds[i]["dataset"] for i in range(200)]
        assert len(draws) == 200
        # small_av must never collapse out of the mix: >45% in every 50 window
        ratios = []
        for start in range(0, 200, 50):
            window = draws[start : start + 50]
            ratio = sum(1 for d in window if d == "small_av") / len(window)
            ratios.append(ratio)
            assert ratio > 0.45, f"small_av collapsed in window {start}:{start + 50}: {ratio}"
        # tail window 150..200 specifically
        assert ratios[-1] > 0.45
        overall = sum(1 for d in draws if d == "small_av") / len(draws)
        assert 0.55 < overall < 0.85, overall
        assert ds._ds_epochs["small_av"] >= 1
        assert ds._streams["small_av"].exhausted is False


def test_train_multiworker_disjoint_after_single_wrap_and_rolling_discovery():
    """Workers stay disjoint across per-dataset wraps and still append new shards."""
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "wds"
        tiny = Path(td) / "tiny"
        _save_tiny_llama(str(tiny))
        tok = AutoTokenizer.from_pretrained(str(tiny))
        # 4 shards of 1 clip each -> ranks 0/1 own disjoint shard sets {0,2}/{1,3}
        _write_pretrain_clips(
            root, "realtalk", 0, 4, clips_per_shard=1, has_vision=True, has_audio=True
        )
        r0 = wd.MimirWdsPretrainDataset(
            wds_dir=root,
            datasets=["realtalk"],
            tokenizer=tok,
            num_ticks=2,
            split="train",
            shuffle_buf=0,
            rank=0,
            world_size=2,
            refresh_interval_s=60.0,
        )
        r1 = wd.MimirWdsPretrainDataset(
            wds_dir=root,
            datasets=["realtalk"],
            tokenizer=tok,
            num_ticks=2,
            split="train",
            shuffle_buf=0,
            rank=1,
            world_size=2,
            refresh_interval_s=60.0,
        )
        ids0 = [r0[i]["clip_id"] for i in range(6)]
        ids1 = [r1[i]["clip_id"] for i in range(6)]
        assert set(ids0).isdisjoint(set(ids1))
        assert r0._ds_epochs["realtalk"] >= 1
        assert r1._ds_epochs["realtalk"] >= 1

        # Commit a 5th shard after wraps: pos 4 % 2 == 0 -> owned only by rank 0.
        _write_pretrain_clips(
            root, "realtalk", 4, 1, clips_per_shard=1, has_vision=True, has_audio=True
        )
        more0 = [r0[i]["clip_id"] for i in range(12)]
        more1 = [r1[i]["clip_id"] for i in range(12)]
        assert "realtalk:c0004:t00000" in more0
        assert "realtalk:c0004:t00000" not in more1
        assert set(ids0 + more0).isdisjoint(set(ids1 + more1))
        assert r0._ds_epochs["realtalk"] >= 2


def test_val_dataset_deterministic_one_pass_unchanged():
    """MimirWdsValDataset(split='val') repeats the exact deterministic pass."""
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "wds"
        tiny = Path(td) / "tiny"
        _save_tiny_llama(str(tiny))
        tok = AutoTokenizer.from_pretrained(str(tiny))
        _write_pretrain_clips(
            root,
            "realtalk_val",
            0,
            8,
            clips_per_shard=3,
            has_vision=True,
            has_audio=True,
            split="val",
        )
        vds = wd.MimirWdsValDataset(
            wds_dir=root,
            tokenizer=tok,
            num_ticks=2,
            shuffle_buf=0,
            rank=0,
            world_size=1,
            seed=42,
            refresh_interval_s=0.0,
        )
        pass1 = [vds[i]["clip_id"] for i in range(8)]
        pass2 = [vds[i]["clip_id"] for i in range(8)]
        assert pass1 == pass2
        assert len(set(pass1)) == 8
        assert all(cid.startswith("realtalk_val:") for cid in pass1)
        assert vds._ds_epochs["realtalk_val"] == 0

