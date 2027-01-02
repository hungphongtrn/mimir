#!/usr/bin/env python3
"""Comprehensive CPU tests for mimir-27 v15 Stage-2 zero-text-cheat SFT pipeline."""
from __future__ import annotations

import fractions
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir import wds_format as wf  # noqa: E402
from mimir import ssb_sft_dataset as ssb_ds  # noqa: E402
from mimir import expresso_sft_dataset as exp_ds  # noqa: E402
from mimir.wds_av_necessity import (  # noqa: E402
    MimirWdsAvNecessityDataset,
    build_necessity_sample,
    crop_length_ticks,
    crop_offsets_for_variant,
    crop_shift_ticks,
)
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
)
import train_v12_sft_stage15 as sft  # noqa: E402


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _save_tiny_llama(tmpdir: str, vocab: int = 128, hidden: int = 64, layers: int = 20) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmpdir)
    tok_vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    idx = 3
    for w in ("yes", "no", "Yes", "No", "engaged", "neutral", "disengaged"):
        tok_vocab[w] = idx
        idx += 1
    while idx < vocab:
        tok_vocab[f"tok{idx}"] = idx
        idx += 1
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
        m = pixel_values.float().mean(dim=(2, 3))
        y = self.ln(self.proj(m.to(self.proj.weight.dtype)))
        pos = torch.linspace(-0.05, 0.05, 261, device=y.device, dtype=y.dtype).view(1, 261, 1)
        return SimpleNamespace(last_hidden_state=y.unsqueeze(1) + pos)


class FakeWavLM(nn.Module):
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


def _make_tiny_model(llm_dir: str, *, seed: int = 0, **kwargs) -> MimirV12Live:
    torch.manual_seed(seed)
    defaults = dict(
        hf_model_name=llm_dir,
        load_frozen_encoders=False,
        grad_checkpoint=False,
        vision_resampler="v1",
        audio_target_hz=12.0,
        vision_num_queries=4,
        vision_pool_mode="fovea",
        audio_num_layers=13,
        audio_ml_target_mode="l12",
        audio_ml_sample_layers=3,
        audio_ml_recon_weight=0.1,
        audio_ml_residual_skip=True,
        modality_decoupled_norm=True,
    )
    defaults.update(kwargs)
    return MimirV12Live(**defaults).float()


def _synthetic_h264_aac_mp4(duration: float = 1.0, fps: int = 2, size: int = 64,
                            sample_rate: int = 16000) -> bytes:
    import av

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = size
        vstream.height = size
        vstream.pix_fmt = "yuv420p"
        astream = container.add_stream("aac", rate=sample_rate)
        astream.layout = "mono"
        n_video = max(2, int(round(duration * fps)))
        for i in range(n_video):
            arr = np.zeros((size, size, 3), dtype=np.uint8)
            arr[:, :, 0] = (40 + i * 17) % 256
            arr[:, :, 1] = 128
            arr[:, :, 2] = 200
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
            vf.pts = i
            vf.time_base = fractions.Fraction(1, fps)
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        n_audio_total = max(1024, int(round(duration * sample_rate)))
        pos = 0
        while pos < n_audio_total:
            n = min(1024, n_audio_total - pos)
            t = np.arange(pos, pos + n, dtype=np.float32) / float(sample_rate)
            samples = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            af = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="fltp", layout="mono")
            af.sample_rate = sample_rate
            af.pts = pos
            af.time_base = fractions.Fraction(1, sample_rate)
            for pkt in astream.encode(af):
                container.mux(pkt)
            pos += n
        for pkt in vstream.encode():
            container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    return buf.getvalue()


def _wav_bytes(duration: float = 1.0, sr: int = 16000) -> bytes:
    import soundfile as sf

    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    arr = (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _signal_payload(names):
    return [{"name": n, "probability": "high"} for n in names]


def _write_ssb_parquet(path: Path, rows: list, media_col: str):
    import pyarrow as pa
    import pyarrow.parquet as pq

    signal_type = pa.list_(pa.struct([("name", pa.string()), ("probability", pa.string())]))
    media_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([
        ("clip_id", pa.string()),
        ("channel_id", pa.string()),
        ("label_source", pa.string()),
        ("signals", signal_type),
        ("engagement_status", pa.string()),
        (media_col, media_type),
        ("transcript", pa.string()),
        ("youtube_id", pa.string()),
        ("youtube_url", pa.string()),
        ("channel_title", pa.string()),
        ("video_title", pa.string()),
        ("published_at", pa.string()),
    ])
    out = []
    for r in rows:
        row = {name: r.get(name) for name in schema.names}
        row.setdefault("transcript", "SECRET_TRANSCRIPT_SENTINEL")
        row.setdefault("video_title", "SECRET_TITLE_SENTINEL")
        row.setdefault("youtube_id", "SECRET_YT")
        row.setdefault("youtube_url", "https://secret.example/watch")
        row.setdefault("channel_title", "SECRET_CHANNEL")
        row.setdefault("published_at", "2026-01-01")
        media = r.get(media_col)
        if media is not None and not isinstance(media, dict):
            media = {"bytes": bytes(media), "path": "embedded"}
        row[media_col] = media
        out.append(row)
    pq.write_table(pa.Table.from_pylist(out, schema=schema), str(path))


def _make_ssb_root(root: Path, *, config: str = "video", n_train: int = 4, n_val: int = 3):
    root = Path(root)
    parquet_dir = root / "parquet" / config
    split_dir = root / "splits" / config
    parquet_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)
    media_col = ssb_ds.MEDIA_COL_BY_CONFIG[config]
    sig_names = ssb_ds.SIGNALS_BY_CONFIG[config]
    media = _synthetic_h264_aac_mp4(duration=1.0, fps=2) if config == "video" else _wav_bytes(duration=1.0)
    rows, train_ids, val_ids = [], [], []
    for i in range(n_train):
        cid = f"{config}_tr_{i:02d}"
        names = [sig_names[(i + k) % len(sig_names)] for k in range(i % 3)]
        if i % 4 == 3:
            names = []
        rows.append({
            "clip_id": cid,
            "channel_id": f"tr_ch_{i % 2}",
            "label_source": "human",
            "signals": _signal_payload(names),
            "engagement_status": ssb_ds.ENGAGEMENT_CLASSES[i % 3],
            media_col: media,
        })
        train_ids.append(cid)
    # non-human row for human_only filter test
    rows.append({
        "clip_id": f"{config}_tr_model",
        "channel_id": "tr_ch_model",
        "label_source": "model",
        "signals": _signal_payload(sig_names[:1]),
        "engagement_status": "engaged",
        media_col: media,
    })
    train_ids.append(f"{config}_tr_model")
    for i in range(n_val):
        cid = f"{config}_val_{i:02d}"
        rows.append({
            "clip_id": cid,
            "channel_id": f"val_ch_{i % 2}",
            "label_source": "human",
            "signals": _signal_payload([sig_names[i % len(sig_names)]]),
            "engagement_status": ssb_ds.ENGAGEMENT_CLASSES[(i + 1) % 3],
            media_col: media,
        })
        val_ids.append(cid)
    _write_ssb_parquet(parquet_dir / "part-00000.parquet", rows, media_col)
    (split_dir / "train.json").write_text(json.dumps(train_ids), encoding="utf-8")
    (split_dir / "val.json").write_text(json.dumps(val_ids), encoding="utf-8")
    return root


def _make_expresso_dir(root: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([
        ("id", pa.string()),
        ("speaker_id", pa.string()),
        ("style", pa.string()),
        ("audio", audio_type),
        ("text", pa.string()),
    ])
    wav = _wav_bytes(duration=1.0)
    rows = []
    for i, spk in enumerate(("ex01", "ex02", "ex03", "ex04", "ex05")):
        for j, style in enumerate(("happy", "sad")):
            rows.append({
                "id": f"{spk}_{j}",
                "speaker_id": spk,
                "style": style,
                "audio": {"bytes": wav, "path": "embedded"},
                "text": "SECRET_EXPRESSO_TRANSCRIPT",
            })
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), str(root / "train-00000.parquet"))
    return root


def _write_pretrain_av_wds(root: Path, *, clips: int = 4, T: int = 20):
    g = torch.Generator().manual_seed(7)
    frames = torch.rand(T, 3, 64, 64, generator=g)
    t = np.arange(T * 8000, dtype=np.float32) / 16000.0
    wav = (0.2 * np.sin(2 * np.pi * 180.0 * t + 17.0)).astype(np.float32)
    mp4 = wf.encode_mp4_256_2fps(frames, size=64, fps=2.0)
    flac = wf.encode_flac_16k(wav)
    wr = wf.WdsShardWriter(root, "realtalk", task="pretrain", split="train", clips_per_shard=16)
    for i in range(clips):
        meta = wf.build_sample_meta(
            clip_id=f"realtalk:c{i:04d}:t00000", dataset="realtalk", split="train", task="pretrain",
            group_id=f"g{i}", source_video_id=f"v{i}", num_ticks=T,
            has_vision=True, has_audio=True,
            tick_text=["hello"] * T, transcript="hello",
        )
        wr.add_clip(meta, mp4, flac)
    wr.close()
    wv = wf.WdsShardWriter(root, "realtalk_val", task="pretrain", split="val", clips_per_shard=16)
    for i in range(4):
        meta = wf.build_sample_meta(
            clip_id=f"realtalk_val:c{i:04d}:t00000", dataset="realtalk_val", split="val", task="pretrain",
            group_id=f"vg{i}", source_video_id=f"vv{i}", num_ticks=T,
            has_vision=True, has_audio=True,
            tick_text=["hold"] * T, transcript="hold",
        )
        wv.add_clip(meta, mp4, flac)
    wv.close()
    wf.write_manifest(root)


def _write_sft_wds(root: Path, *, T: int = 2):
    frames = torch.zeros(T, 3, 64, 64)
    frames[:, 0] = 0.4
    wav = (0.1 * np.sin(np.linspace(0, 6.0, T * 8000))).astype(np.float32)
    mp4 = wf.encode_mp4_256_2fps(frames, size=64, fps=2.0)
    flac = wf.encode_flac_16k(wav)
    groups_train, groups_val = [], []
    for i in range(2000):
        g = f"g{i}"
        if sft.is_val_group(f"omnivideo:{g}", 0.5):
            if len(groups_val) < 2:
                groups_val.append(g)
        else:
            if len(groups_train) < 6:
                groups_train.append(g)
        if len(groups_train) >= 6 and len(groups_val) >= 2:
            break
    ws = wf.WdsShardWriter(root, "omnivideo", task="sft", split="train", clips_per_shard=64)
    qas = [{"id": "q1", "type": "vqa", "prompt": "Question: What?\nAnswer:", "answer": " yes"}]
    for g in groups_train + groups_val:
        meta = wf.build_sample_meta(
            clip_id=f"omnivideo:{g}", dataset="omnivideo", split="train", task="sft",
            group_id=g, num_ticks=T, has_vision=True, has_audio=True,
            tick_text=[""] * T, qas=qas,
        )
        ws.add_clip(meta, mp4, flac)
    ws.close()
    wf.write_manifest(root)


# ---------------------------------------------------------------------------
# 1) Leak-free crop-offset av_sync
# ---------------------------------------------------------------------------
class TestCropAvSync(unittest.TestCase):
    def test_crop_geometry_and_marginal_symmetry_math(self):
        self.assertEqual(crop_length_ticks(20), 14)
        self.assertEqual(crop_shift_ticks(20), 5)
        offs = [
            crop_offsets_for_variant(positive=True, variant=0, num_ticks=20),
            crop_offsets_for_variant(positive=True, variant=1, num_ticks=20),
            crop_offsets_for_variant(positive=False, variant=0, num_ticks=20),
            crop_offsets_for_variant(positive=False, variant=1, num_ticks=20),
        ]
        self.assertEqual(offs[0], (0, 0, 14, 5))
        self.assertEqual(offs[1], (5, 5, 14, 5))
        self.assertEqual(offs[2], (0, 5, 14, 5))
        self.assertEqual(offs[3], (5, 0, 14, 5))
        # Marginals across paired variants are exactly 50/50 per label.
        for pos, pair in ((True, offs[:2]), (False, offs[2:])):
            self.assertEqual(sum(1 for o in pair if o[0] == 0), 1)
            self.assertEqual(sum(1 for o in pair if o[1] == 0), 1)

    def test_build_necessity_crop_exact_subslices_no_roll(self):
        T = 20
        g = torch.Generator().manual_seed(11)
        frames = torch.rand(T, 3, 64, 64, generator=g)
        t = np.arange(T * 8000, dtype=np.float32) / 16000.0
        wav = (0.25 * np.sin(2 * np.pi * 240.0 * t)).astype(np.float32)
        raw = {
            "mp4": wf.encode_mp4_256_2fps(frames, size=64, fps=2.0),
            "flac": wf.encode_flac_16k(wav),
            "meta": {"clip_id": "clip_a", "group_id": "ga", "num_ticks": T,
                     "has_vision": True, "has_audio": True},
        }
        from mimir.wds_av_necessity import _decode_frames, _decode_wav
        full_frames = _decode_frames(raw, T, mp4_size=64)
        full_wav = _decode_wav(raw, T)
        with tempfile.TemporaryDirectory() as td:
            _save_tiny_llama(td, layers=2)
            tok = sft.load_tokenizer(td)
            # Patch roll_wav to fail if crop accidentally calls circular roll.
            import mimir.wds_av_necessity as wav_mod
            orig_roll = wav_mod.roll_wav
            wav_mod.roll_wav = lambda *a, **k: (_ for _ in ()).throw(AssertionError("crop called roll_wav"))
            try:
                for positive in (True, False):
                    for variant in (0, 1):
                        sample = build_necessity_sample(
                            task="av_sync", positive=positive, primary=raw, partner=raw,
                            shift_s=2.5, prompt="Question: sync?\nAnswer:", answer=" yes",
                            tokenizer=tok, num_ticks=20, max_seq_len=1024,
                            n_sensory=10, audio_num_layers=13, audio_tokens_per_tick=6,
                            mp4_size=64, contiguous_text=True, av_sync_mode="crop",
                            crop_variant=variant,
                        )
                        self.assertIsNotNone(sample)
                        tv, ta, tc, d = crop_offsets_for_variant(
                            positive=positive, variant=variant, num_ticks=20,
                        )
                        self.assertEqual(sample["sensory_ticks"], 14)
                        self.assertFalse(sample["used_circular_roll"])
                        self.assertEqual(sample["av_sync_mode"], "crop")
                        self.assertEqual(sample["t_v_ticks"], tv)
                        self.assertEqual(sample["t_a_ticks"], ta)
                        self.assertEqual(sample["shift_ticks"], d)
                        self.assertEqual(sample["relative_shift_ticks"], ta - tv)
                        self.assertTrue(torch.equal(
                            sample["frames"], full_frames[tv:tv + tc],
                        ))
                        self.assertTrue(torch.equal(
                            sample["wav"], full_wav[ta * 8000:(ta + tc) * 8000],
                        ))
                        self.assertAlmostEqual(sample["shift_s"], (ta - tv) * 0.5)
            finally:
                wav_mod.roll_wav = orig_roll

    def test_dataset_train_exact_marginal_symmetry_and_eval_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "wds"
            _write_pretrain_av_wds(root, clips=4, T=20)
            tok_dir = Path(td) / "tok"
            tok_dir.mkdir()
            _save_tiny_llama(str(tok_dir), layers=2)
            tok = sft.load_tokenizer(str(tok_dir))
            ds = MimirWdsAvNecessityDataset(
                root, datasets=("realtalk",), split="train", tokenizer=tok,
                num_ticks=20, max_seq_len=1024, n_sensory=10,
                audio_num_layers=13, audio_tokens_per_tick=6,
                shuffle_buf=4, seed=42, length=80, contiguous_text=True,
                av_sync_mode="crop",
            )
            items = [ds[i] for i in range(40)]
            sync = [x for x in items if x["task"] == "av_sync"]
            yes = [x for x in sync if x["label"] == 1]
            no = [x for x in sync if x["label"] == 0]
            self.assertEqual(len(yes), 10)
            self.assertEqual(len(no), 10)
            for grp in (yes, no):
                self.assertEqual(sum(1 for x in grp if x["t_v_ticks"] == 0), len(grp) // 2)
                self.assertEqual(sum(1 for x in grp if x["t_a_ticks"] == 0), len(grp) // 2)
            for x in sync:
                self.assertEqual(x["av_sync_mode"], "crop")
                self.assertFalse(x["used_circular_roll"])
                self.assertEqual(x["crop_ticks"], 14)
                self.assertGreaterEqual(x["shift_ticks"], 4)
                self.assertLessEqual(x["shift_ticks"], 6)
                if x["label"] == 1:
                    self.assertEqual(x["relative_shift_ticks"], 0)
                else:
                    self.assertEqual(abs(x["relative_shift_ticks"]), x["shift_ticks"])
            # Val deterministic marginal symmetry (4 clips -> 4 pos + 4 neg).
            ds_val = MimirWdsAvNecessityDataset(
                root, datasets=("realtalk",), split="val", tokenizer=tok,
                num_ticks=20, max_seq_len=1024, n_sensory=10,
                audio_num_layers=13, audio_tokens_per_tick=6,
                shuffle_buf=0, contiguous_text=True, av_sync_mode="crop",
            )
            val_items = [ds_val[i] for i in range(2 * 4 * 0 + len(ds_val))]
            val_sync = [x for x in val_items if x["task"] == "av_sync"]
            self.assertEqual(len(val_sync), 8)
            for pos in (1, 0):
                grp = [x for x in val_sync if x["label"] == pos]
                self.assertEqual(len(grp), 4)
                self.assertTrue(all(isinstance(x["t_v_ticks"], int) for x in grp))
                self.assertEqual(sum(1 for x in grp if x["t_v_ticks"] == 0), 2)
                self.assertEqual(sum(1 for x in grp if x["t_a_ticks"] == 0), 2)
            # eval_av_necessity smoke records av_sync_mode in JSON.
            out_json = Path(td) / "smoke.json"
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["HF_HUB_OFFLINE"] = "1"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "eval_av_necessity.py"),
                 "--smoke-test", "--device", "cpu", "--batch-size", "4",
                 "--max-seq-len", "256", "--av-sync-mode", "crop",
                 "--out-json", str(out_json)],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=240,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["av_sync_mode"], "crop")
            self.assertEqual(data["config"]["av_sync_mode"], "crop")


# ---------------------------------------------------------------------------
# 2) Zero-transcript SSB SFT dataset
# ---------------------------------------------------------------------------
class TestSSBSftDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.llm = str(Path(cls.tmp.name) / "tiny")
        os.makedirs(cls.llm, exist_ok=True)
        _save_tiny_llama(cls.llm, layers=2)
        cls.tok = sft.load_tokenizer(cls.llm)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_strict_columns_and_no_forbidden_keys(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_ssb_root(Path(td) / "ssb", config="video", n_train=6, n_val=3)
            requested = []
            orig = ssb_ds.iter_parquet_batches

            def spy(path, columns, batch_size=64):
                requested.append(tuple(columns))
                return orig(path, columns, batch_size=batch_size)

            ssb_ds.iter_parquet_batches = spy
            try:
                ds = ssb_ds.SSBSftDataset(root, self.tok, config="video", human_only=False, length=20)
            finally:
                ssb_ds.iter_parquet_batches = orig
            self.assertTrue(requested)
            allowed = ssb_ds.SSB_ALLOWED_BASE_COLUMNS
            for cols in requested:
                self.assertTrue(set(cols) <= allowed, f"non-allowlisted requested cols {cols}")
                for bad in ("transcript", "youtube_id", "youtube_url",
                            "channel_title", "video_title", "published_at"):
                    self.assertNotIn(bad, cols)
            for rec in ds.records:
                for bad in ("transcript", "youtube_id", "youtube_url",
                            "channel_title", "video_title", "published_at"):
                    self.assertNotIn(bad, rec)
            # human_only filters out model-labeled train row.
            ds_h = ssb_ds.SSBSftDataset(root, self.tok, config="video", human_only=True, length=10)
            self.assertTrue(all(r["label_source"] == "human" for r in ds_h.records))
            self.assertEqual(len(ds_h.records), 6)

    def test_hard_anti_leakage_channel_and_clip_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_ssb_root(Path(td) / "ssb", config="audio", n_train=3, n_val=2)
            # Audio config uses WAV bytes; create overlap by editing train parquet channel_id.
            import pyarrow.parquet as pq
            import pyarrow as pa
            p = root / "parquet" / "audio" / "part-00000.parquet"
            rows = pq.read_table(str(p)).to_pylist()
            for r in rows:
                if r["clip_id"] == "audio_tr_00":
                    r["channel_id"] = "val_ch_0"
            pq.write_table(pa.Table.from_pylist(rows), str(p))
            with self.assertRaises(AssertionError):
                ssb_ds.SSBSftDataset(root, self.tok, config="audio", length=10)
        with tempfile.TemporaryDirectory() as td:
            root = _make_ssb_root(Path(td) / "ssb", config="audio", n_train=3, n_val=2)
            # Clip-id overlap: replace train_00 id with val clip id in both parquet + split.
            import pyarrow.parquet as pq
            import pyarrow as pa
            p = root / "parquet" / "audio" / "part-00000.parquet"
            rows = pq.read_table(str(p)).to_pylist()
            val_cid = next(r["clip_id"] for r in rows if r["clip_id"].startswith("audio_val_"))
            rows = [r for r in rows if r["clip_id"] != "audio_tr_00"]
            dup = dict(next(r for r in rows if r["clip_id"] == "audio_tr_01"))
            dup["clip_id"] = val_cid
            dup["channel_id"] = "tr_ch_dup"
            rows.append(dup)
            pq.write_table(pa.Table.from_pylist(rows), str(p))
            tid = json.loads((root / "splits" / "audio" / "train.json").read_text())
            tid = [val_cid if x == "audio_tr_00" else x for x in tid]
            (root / "splits" / "audio" / "train.json").write_text(json.dumps(tid))
            with self.assertRaises(AssertionError):
                ssb_ds.SSBSftDataset(root, self.tok, config="audio", length=10)

    def test_decode_and_balanced_qa_formatting(self):
        with tempfile.TemporaryDirectory() as td:
            # Video H.264+AAC MP4 decode + ratios.
            root_v = _make_ssb_root(Path(td) / "ssb_v", config="video", n_train=6, n_val=3)
            ds_v = ssb_ds.SSBSftDataset(
                root_v, self.tok, config="video", num_ticks=2, max_seq_len=512,
                n_sensory=10, audio_num_layers=13, audio_tokens_per_tick=6,
                length=20,
            )
            items = [ds_v[i] for i in range(10)]
            kinds = [x["qa_kind"] for x in items]
            self.assertEqual(sum(k.startswith("binary") for k in kinds), 6)
            self.assertEqual(sum(k == "engagement" for k in kinds), 2)
            self.assertEqual(sum(k == "multilabel" for k in kinds), 2)
            self.assertEqual(sum(k == "binary_yes" for k in kinds), 3)
            self.assertEqual(sum(k == "binary_no" for k in kinds), 3)
            for x in items:
                self.assertEqual(x["dataset"], "ssb")
                self.assertFalse(x["drop_v"])
                self.assertIsNotNone(x["frames"])
                self.assertEqual(x["wav"].ndim, 1)
                self.assertEqual(x["wav"].numel(), x["sensory_ticks"] * 8000)
                self.assertIsNotNone(x["contiguous_text_label_ids"])
                self.assertIn(x["prompt"], (
                    ssb_ds.MULTILABEL_PROMPT,
                    ssb_ds.ENGAGEMENT_PROMPT,
                ) if x["qa_kind"] in ("engagement", "multilabel") else [
                    ssb_ds.SIGNAL_PROMPT_TEMPLATE.format(signal=s)
                    for s in ssb_ds.SIGNALS_BY_CONFIG["video"]
                ])
                if x["qa_kind"].startswith("binary"):
                    self.assertIn(x["answer"], (" Yes", " No"))
                elif x["qa_kind"] == "engagement":
                    self.assertIn(x["answer"], (" engaged", " neutral", " disengaged"))
                else:
                    txt = x["answer"].strip()
                    if txt != "none":
                        parts = txt.split(", ")
                        self.assertEqual(parts, sorted(parts))
                        for p in parts:
                            self.assertIn(p, ssb_ds.SIGNALS_BY_CONFIG["video"])
            # Audio WAV decode -> vision masked.
            root_a = _make_ssb_root(Path(td) / "ssb_a", config="audio", n_train=4, n_val=2)
            ds_a = ssb_ds.SSBSftDataset(
                root_a, self.tok, config="audio", num_ticks=2, max_seq_len=512,
                n_sensory=10, audio_num_layers=13, audio_tokens_per_tick=6,
                length=10,
            )
            it_a = ds_a[0]
            self.assertIsNone(it_a["frames"])
            self.assertTrue(it_a["drop_v"])
            self.assertFalse(it_a["drop_a"])
            self.assertEqual(it_a["wav"].numel(), it_a["sensory_ticks"] * 8000)
            # Infinite-ish indexing resets by epoch and deterministic val.
            a1, a2 = ds_a[0], ds_a[len(ds_a)]
            self.assertEqual(a1["clip_id"], a2["clip_id"])
            self.assertEqual(a1["prompt"], a2["prompt"])
            self.assertEqual(a1["answer"], a2["answer"])


# ---------------------------------------------------------------------------
# 3) Expresso speaker-disjoint style dataset
# ---------------------------------------------------------------------------
class TestExpressoSftDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.llm = str(Path(cls.tmp.name) / "tiny")
        os.makedirs(cls.llm, exist_ok=True)
        _save_tiny_llama(cls.llm, layers=2)
        cls.tok = sft.load_tokenizer(cls.llm)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_speaker_disjoint_and_no_transcript_access(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_expresso_dir(Path(td) / "expresso")
            requested = []
            orig = exp_ds.iter_parquet_batches

            def spy(path, columns, batch_size=64):
                requested.append(tuple(columns))
                return orig(path, columns, batch_size=batch_size)

            exp_ds.iter_parquet_batches = spy
            try:
                tr = exp_ds.ExpressoSftDataset(root, self.tok, split="train", num_ticks=2, max_seq_len=512, length=12)
                va = exp_ds.ExpressoSftDataset(root, self.tok, split="val", num_ticks=2, max_seq_len=512, length=4)
            finally:
                exp_ds.iter_parquet_batches = orig
            self.assertTrue(requested)
            for cols in requested:
                self.assertNotIn("text", cols)
                self.assertTrue(set(cols) <= exp_ds.EXPRESSO_ALLOWED_COLUMNS)
            self.assertEqual({r["speaker_id"] for r in tr.records}, {"ex01", "ex02", "ex03"})
            self.assertEqual({r["speaker_id"] for r in va.records}, {"ex04"})
            for rec in tr.records + va.records:
                self.assertNotIn("text", rec)
            self.assertEqual(
                exp_ds.EXPRESSO_TRAIN_SPEAKERS & exp_ds.EXPRESSO_VAL_SPEAKERS,
                frozenset(),
            )
            item = tr[0]
            self.assertEqual(item["prompt"], exp_ds.EXPRESSO_STYLE_PROMPT)
            self.assertEqual(item["answer"], " " + item["style"])
            self.assertIsNone(item["frames"])
            self.assertTrue(item["drop_v"])
            self.assertEqual(item["wav"].numel(), item["sensory_ticks"] * 8000)
            self.assertIn(item["style"], exp_ds.EXPRESSO_STYLES)
            item_v = va[0]
            self.assertEqual(item_v["speaker_id"], "ex04")


# ---------------------------------------------------------------------------
# 4) Mimir v15 checkpoint compatibility + aux xmodal anchor smoke
# ---------------------------------------------------------------------------
class TestV15Stage2CompatAndAux(unittest.TestCase):
    def _make_v15_ckpt(self, tmpdir: Path, *, layers: int = 20):
        llm = str(tmpdir / "tiny_llm")
        os.makedirs(llm, exist_ok=True)
        _save_tiny_llama(llm, layers=layers)
        ref = _make_tiny_model(
            llm, seed=17,
            vision_state_recon=True,
            xmodal_v2a_separate_head=True,
            audio_skip_inject_layer=16,
            audio_num_layers=13,
            audio_ml_target_mode="all",
            audio_ml_sample_layers=3,
            audio_ml_recon_weight=0.1,
            audio_ml_residual_skip=True,
            modality_decoupled_norm=True,
            modality_kv_lora_rank=0,
        )
        state = {k: v.detach().cpu() for k, v in ref.state_dict().items() if not k.startswith(("dino.", "wavlm."))}
        ckpt = {
            "step": 5000,
            "args": {
                "llm": llm,
                "vision_resampler": "v1",
                "audio_target_hz": 12.0,
                "vision_num_queries": 4,
                "vision_pool_mode": "fovea",
                "modality_decoupled_norm": True,
                "modality_lora_rank": 0,
                "modality_kv_lora_rank": 0,
                "audio_num_layers": 13,
                "audio_ml_target_mode": "all",
                "audio_ml_sample_layers": 3,
                "audio_ml_recon_weight": 0.1,
                "audio_ml_residual_skip": True,
                "audio_skip_inject_layer": 16,
                "contiguous_text": True,
                "vision_state_recon": True,
                "xmodal_v2a_separate_head": True,
                "cross_modal_masked_state": True,
                "leading_space_text": True,
            },
            "config": {
                "llm": llm,
                "vision_resampler": "v1",
                "audio_target_hz": 12.0,
                "vision_num_queries": 4,
                "vision_pool_mode": "fovea",
                "modality_decoupled_norm": True,
                "modality_lora_rank": 0,
                "modality_kv_lora_rank": 0,
                "audio_num_layers": 13,
                "audio_ml_target_mode": "all",
                "audio_ml_sample_layers": 3,
                "audio_ml_recon_weight": 0.1,
                "audio_ml_residual_skip": True,
                "audio_skip_inject_layer": 16,
                "contiguous_text": True,
                "vision_state_recon": True,
                "xmodal_v2a_separate_head": True,
                "cross_modal_masked_state": True,
                "leading_space_text": True,
            },
            "resampler_version": "v1",
            "state": state,
        }
        path = tmpdir / "v15_step_05000.pt"
        torch.save(ckpt, str(path))
        return path, llm, ref

    def test_v15_ckpt_resolve_and_kv_lora16_load(self):
        with tempfile.TemporaryDirectory() as td:
            path, llm, ref = self._make_v15_ckpt(Path(td))
            ck = torch.load(str(path), map_location="cpu", weights_only=False)
            cfg = resolve_model_config(ck)
            self.assertTrue(cfg["vision_state_recon"])
            self.assertTrue(cfg["xmodal_v2a_separate_head"])
            self.assertEqual(cfg["audio_skip_inject_layer"], 16)
            self.assertEqual(cfg["audio_num_layers"], 13)
            self.assertTrue(cfg["leading_space_text"])
            model, info, _ = sft.load_v12_model_from_checkpoint(
                str(path), llm_name=llm, load_frozen_encoders=False,
                grad_checkpoint=False, modality_kv_lora_rank=16,
            )
            self.assertTrue(model.vision_state_recon)
            self.assertTrue(model.xmodal_v2a_separate_head)
            self.assertEqual(model.audio_skip_inject_layer, 16)
            self.assertEqual(model.audio_num_layers, 13)
            self.assertEqual(model.modality_kv_lora_rank, 16)
            self.assertEqual(info["missing_required_count"], 0)
            self.assertGreater(info["missing_kv_lora_count"], 0)
            self.assertEqual(info["skipped_shape_count"], 0)
            self.assertGreater(len([k for k in model.state_dict() if k.startswith("kv_lora_")]), 0)
            self.assertIsNotNone(model.vision_state_recon_head)
            self.assertIsNotNone(model.xmodal_v2a_state_head)

    def test_aux_xmodal_anchor_gradients_and_1step_training_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt_path, llm, _ref = self._make_v15_ckpt(tmp)
            tok = sft.load_tokenizer(llm)
            wds_root = tmp / "wds_sft"
            av_root = tmp / "wds_av"
            _write_sft_wds(wds_root, T=2)
            _write_pretrain_av_wds(av_root, clips=4, T=2)
            ssb_root = _make_ssb_root(tmp / "ssb", config="audio", n_train=4, n_val=2)
            exp_root = _make_expresso_dir(tmp / "expresso")
            # Pre-check aux anchor directly on a collated batch.
            wds_req = None
            model, info, _ = sft.load_v12_model_from_checkpoint(
                str(ckpt_path), llm_name=llm, load_frozen_encoders=False,
                grad_checkpoint=False, modality_kv_lora_rank=16,
            )
            model.dino = FakeDino()
            model.wavlm = FakeWavLM(13)
            model = model.float()
            model.train()
            ssb_video_root = _make_ssb_root(tmp / "ssb_video", config="video", n_train=4, n_val=2)
            ssb_ds_obj = ssb_ds.SSBSftDataset(
                ssb_video_root, tok, config="video", num_ticks=2, max_seq_len=256,
                n_sensory=10, audio_num_layers=13, audio_tokens_per_tick=6, length=4,
            )
            batch = sft.collate_sft_live([ssb_ds_obj[0], ssb_ds_obj[1]])
            args = SimpleNamespace(
                aux_xmodal_state_weight=0.5, aux_xmodal_nce_weight=0.2,
                max_seq_len=256,
            )
            loss_aux, stats = sft._run_xmodal_aux_anchor(
                model, batch, torch.device("cpu"), args, int(tok.eos_token_id),
                False, {"contiguous_text_after_sensory": True,
                        "contiguous_text_label_ids": batch["contiguous_text_label_ids"]},
                0.0, step=1,
            )
            self.assertIsNotNone(loss_aux, f"aux anchor returned None stats={stats}")
            self.assertTrue(torch.isfinite(loss_aux))
            self.assertGreater(stats.get("state_terms", 0) + stats.get("nce_terms", 0), 0)
            loss_aux.backward()
            for prefix in ("vision_state_recon_head.", "xmodal_v2a_state_head."):
                g = sum(float(p.grad.abs().sum().item()) for n, p in model.named_parameters()
                        if n.startswith(prefix) and p.grad is not None)
                self.assertGreater(g, 0.0, f"aux anchor missing gradient for {prefix}")

            # 1-step full training smoke with v15 ckpt + kv lora 16 + new sources + aux.
            # Monkeypatch loader to reuse the real checkpoint loader but attach fake encoders.
            orig_load = sft.load_v12_model_from_checkpoint
            orig_setup = sft.setup_ddp
            orig_argv = sys.argv

            def fake_load(init_ckpt, llm_name=None, load_frozen_encoders=True,
                          grad_checkpoint=False, device=None, encoder_dtype=None, **kwargs):
                m, inf, ck = orig_load(
                    init_ckpt, llm_name=llm_name, load_frozen_encoders=False,
                    grad_checkpoint=grad_checkpoint, device=device,
                    encoder_dtype=encoder_dtype, **kwargs,
                )
                m.dino = FakeDino()
                m.wavlm = FakeWavLM(13)
                return m, inf, ck

            out_dir = tmp / "out_sft"
            try:
                sft.load_v12_model_from_checkpoint = fake_load
                sft.setup_ddp = lambda: (0, 1, 0, torch.device("cpu"))
                sys.argv = [
                    "train_v12_sft_stage15.py",
                    "--init-ckpt", str(ckpt_path), "--llm", llm,
                    "--sft-wds-dir", str(wds_root),
                    "--sft-wds-mix", "omnivideo:1.0",
                    "--sft-wds-shuffle-buf", "2",
                    "--av-necessity-weight", "0.2",
                    "--av-necessity-wds-dir", str(av_root),
                    "--av-sync-mode", "crop",
                    "--ssb-dir", str(ssb_root),
                    "--ssb-weight", "0.25",
                    "--ssb-config", "audio",
                    "--ssb-human-only",
                    "--expresso-dir", str(exp_root),
                    "--expresso-weight", "0.15",
                    "--aux-xmodal-state-weight", "0.2",
                    "--aux-xmodal-nce-weight", "0.1",
                    "--modality-kv-lora-rank", "16",
                    "--contiguous-text",
                    "--steps", "1", "--micro-bs", "2", "--grad-accum", "1",
                    "--num-ticks", "2", "--max-seq-len", "256",
                    "--eval-every", "1", "--val-frac", "0.5", "--val-max-examples", "4",
                    "--aux-flow-weight", "0.0", "--lr", "1e-4",
                    "--out-dir", str(out_dir),
                    "--no-wandb", "--num-workers", "0", "--seed", "42",
                ]
                sft.main()
            finally:
                sft.load_v12_model_from_checkpoint = orig_load
                sft.setup_ddp = orig_setup
                sys.argv = orig_argv

            step1_path = out_dir / "step_00001.pt"
            self.assertTrue(step1_path.exists())
            self.assertTrue((out_dir / "final.pt").exists())
            ck = torch.load(str(step1_path), map_location="cpu", weights_only=False)
            cfg = resolve_model_config(ck)
            self.assertEqual(cfg["modality_kv_lora_rank"], 16)
            self.assertTrue(cfg["vision_state_recon"])
            self.assertTrue(cfg["xmodal_v2a_separate_head"])
            self.assertTrue(cfg["leading_space_text"])
            self.assertEqual(cfg["audio_skip_inject_layer"], 16)
            self.assertEqual(cfg["audio_num_layers"], 13)
            self.assertTrue(cfg["contiguous_text"])
            self.assertEqual(cfg["av_sync_mode"], "crop")
            self.assertAlmostEqual(float(cfg["ssb_weight"]), 0.25)
            self.assertAlmostEqual(float(cfg["expresso_weight"]), 0.15)
            self.assertAlmostEqual(float(cfg["aux_xmodal_state_weight"]), 0.2)
            self.assertAlmostEqual(float(cfg["aux_xmodal_nce_weight"]), 0.1)
            self.assertIn("av_sync_mode", ck["args"])
            self.assertEqual(ck["args"]["av_sync_mode"], "crop")
            self.assertEqual(ck["args"]["ssb_config"], "audio")
            self.assertTrue(ck["args"]["ssb_human_only"])
            self.assertIsNotNone(ck["val"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
