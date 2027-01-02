#!/usr/bin/env python3
"""Unit + synthetic smoke tests for scripts/eval_social_signal_bench.py (mimir-22)."""
from __future__ import annotations

import fractions
import hashlib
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
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_social_signal_bench as ssb  # noqa: E402
from mimir.model_v12_live import MimirV12Live  # noqa: E402


# ---------------------------------------------------------------------------
# Tiny model / fake encoders / synthetic parquet helpers
# ---------------------------------------------------------------------------
def _save_tiny_llama_and_tokenizer(tmpdir: str, layers: int = 2, hidden: int = 64, vocab: int = 128):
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
    for w in ("Yes", "No", "engaged", "neutral", "disengaged"):
        tok_vocab[w] = idx
        idx += 1
    while idx < vocab:
        tok_vocab[f"tok{idx}"] = idx
        idx += 1
    tk = Tokenizer(WordLevel(vocab=tok_vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<unk>",
    )
    tok.save_pretrained(tmpdir)
    return tok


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
    def __init__(self, n_layers: int = 2):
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
        # Deliberately present forbidden text metadata columns:
        ("transcript", pa.string()),
        ("youtube_id", pa.string()),
        ("youtube_url", pa.string()),
        ("channel_title", pa.string()),
        ("video_title", pa.string()),
        ("published_at", pa.string()),
        ("duration_ms", pa.int64()),
    ])
    out = []
    for r in rows:
        row = {name: r.get(name) for name in schema.names}
        row.setdefault("transcript", "SECRET_TRANSCRIPT_SENTINEL")
        row.setdefault("video_title", "SECRET_TITLE_SENTINEL")
        row.setdefault("youtube_id", "SECRET_YT_ID")
        row.setdefault("youtube_url", "https://secret.example/watch")
        row.setdefault("channel_title", "SECRET_CHANNEL")
        row.setdefault("published_at", "2026-01-01")
        row.setdefault("duration_ms", 1000)
        media = r.get(media_col)
        if media is not None and not isinstance(media, dict):
            media = {"bytes": bytes(media), "path": "embedded"}
        row[media_col] = media
        out.append(row)
    pq.write_table(pa.Table.from_pylist(out, schema=schema), str(path))


def _signal_payload(names):
    return [{"name": n, "probability": "high"} for n in names]


def _make_synthetic_dataset(root: Path, *, config: str = "video", n_train: int = 8, n_val: int = 8):
    """Create synthetic SSB layout with channel-disjoint train/val ID splits."""
    data_dir = root
    parquet_dir = data_dir / "parquet" / config
    splits_dir = data_dir / "splits" / config
    parquet_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    media_col = ssb.MEDIA_COL_BY_CONFIG[config]
    sig_names = ssb.SIGNALS_BY_CONFIG[config]
    rows = []
    train_ids, val_ids = [], []
    # Train rows: all human, varied labels.
    for i in range(n_train):
        cid = f"{config}_tr_{i:02d}"
        names = [sig_names[(i + k) % len(sig_names)] for k in range(i % 3)]
        if i % 4 == 0:
            names = []  # valid empty clip
        elif i % 3 == 0:
            names = list(sig_names[:2])
        else:
            names = names[: max(1, len(names))]
        rows.append({
            "clip_id": cid,
            "channel_id": f"tr_ch_{i % max(2, n_train // 2)}",
            "label_source": "human",
            "signals": _signal_payload(names),
            "engagement_status": ssb.ENGAGEMENT_CLASSES[i % 3],
            media_col: f"MEDIA-{config}-{cid}".encode(),
        })
        train_ids.append(cid)
    # One extra train pseudo row with null signals (must be skipped).
    null_cid = f"{config}_tr_null"
    rows.append({
        "clip_id": null_cid,
        "channel_id": "tr_ch_0",
        "label_source": "model",
        "signals": None,
        "engagement_status": "neutral",
        media_col: f"MEDIA-{config}-{null_cid}".encode(),
    })
    train_ids.append(null_cid)
    # Val rows: human expert + one model row (filtered out by default).
    for i in range(n_val):
        cid = f"{config}_val_{i:02d}"
        names = []
        if i % 2 == 0:
            names = [sig_names[i % len(sig_names)]]
        if i % 5 == 0:
            names = []
        elif i % 4 == 1:
            names = list(sig_names[: min(3, len(sig_names))])
        rows.append({
            "clip_id": cid,
            "channel_id": f"val_ch_{i % 2}",  # >=2 channels for pair swap
            "label_source": "human",
            "signals": _signal_payload(names),
            "engagement_status": ssb.ENGAGEMENT_CLASSES[(i + 1) % 3],
            media_col: f"MEDIA-{config}-{cid}".encode(),
        })
        val_ids.append(cid)
    model_cid = f"{config}_val_model_pseudo"
    rows.append({
        "clip_id": model_cid,
        "channel_id": "val_ch_0",
        "label_source": "model",
        "signals": _signal_payload(sig_names[:1]),
        "engagement_status": "engaged",
        media_col: f"MEDIA-{config}-{model_cid}".encode(),
    })
    val_ids.append(model_cid)
    # One val null-signal row (no load carried in val_ids to mirror official skip).
    val_null = f"{config}_val_null"
    rows.append({
        "clip_id": val_null,
        "channel_id": "val_ch_1",
        "label_source": "human",
        "signals": None,
        "engagement_status": "neutral",
        media_col: f"MEDIA-{config}-{val_null}".encode(),
    })
    val_ids.append(val_null)

    _write_ssb_parquet(parquet_dir / "part-00000.parquet", rows, media_col)
    (splits_dir / "train.json").write_text(json.dumps(train_ids), encoding="utf-8")
    (splits_dir / "val.json").write_text(json.dumps(val_ids), encoding="utf-8")
    return data_dir


def _fake_decode_video(mp4_bytes, *, max_seconds=30.0, fps=2.0, size=224):
    seed = int.from_bytes(hashlib.sha1(bytes(mp4_bytes)).digest()[:4], "little")
    S = 2
    if bytes(mp4_bytes).endswith(b"audio_val_00") or b"audio" in bytes(mp4_bytes):
        S = 2
    gen = torch.Generator().manual_seed(seed)
    frames = torch.rand(S, 3, size, size, generator=gen)
    n = S * 8000
    t = np.arange(n, dtype=np.float32) / 16000.0
    f0 = 180.0 + (seed % 120)
    wav = (0.25 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
    return frames, wav


def _fake_decode_audio(media_bytes, *, max_seconds=30.0, fps=2.0):
    seed = int.from_bytes(hashlib.sha1(bytes(media_bytes)).digest()[:4], "little")
    S = 2
    n = S * 8000
    t = np.arange(n, dtype=np.float32) / 16000.0
    f0 = 180.0 + (seed % 120)
    return (0.25 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)


def _make_model(tmpdir: str, *, seed: int = 0):
    torch.manual_seed(seed)
    model = MimirV12Live(
        hf_model_name=tmpdir,
        load_frozen_encoders=False,
        grad_checkpoint=False,
        vision_resampler="v1",
        audio_target_hz=12.0,
        vision_num_queries=4,
        vision_pool_mode="fovea",
        modality_decoupled_norm=True,
        modality_kv_lora_rank=4,
        audio_num_layers=2,
        audio_ml_target_mode="l12",
        audio_ml_sample_layers=2,
        audio_ml_recon_weight=0.25,
        audio_ml_residual_skip=True,
        audio_skip_inject_layer=-1,
    ).float().eval()
    model.dino = FakeDino()
    model.wavlm = FakeWavLM(n_layers=2)
    return model


# ---------------------------------------------------------------------------
# 1) Strict column allowlist / anti-leakage
# ---------------------------------------------------------------------------
class TestStrictAllowlistAndLoader(unittest.TestCase):
    def test_forbidden_columns_never_read_even_if_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ssb"
            _make_synthetic_dataset(root, config="video", n_train=4, n_val=4)
            requested = []
            orig = ssb.iter_parquet_batches

            def spy(path, columns, batch_size=64):
                requested.append((str(path), tuple(columns)))
                return orig(path, columns, batch_size=batch_size)

            ssb.iter_parquet_batches = spy
            try:
                train = ssb.load_split_records(root, "video", "train")
                val = ssb.load_split_records(root, "video", "val", val_label_source="human")
            finally:
                ssb.iter_parquet_batches = orig
            self.assertTrue(requested)
            for _path, cols in requested:
                self.assertFalse(set(cols) & ssb.LOADER_FORBIDDEN_COLUMNS)
                for bad in ("transcript", "video_title", "youtube_id", "youtube_url", "channel_title"):
                    self.assertNotIn(bad, cols)
                # Only strict allowlisted columns are ever requested.
                self.assertTrue(set(cols) <= ssb.STRICT_BASE_COLUMNS)
            for rec in train + val:
                for bad in ("transcript", "video_title", "youtube_id", "youtube_url", "channel_title"):
                    self.assertNotIn(bad, rec)
            self.assertEqual(len(train), 4)  # null-signal train row skipped
            self.assertEqual(len(val), 4)    # model pseudo + null val rows filtered/skipped
            self.assertTrue(all(r["label_source"] == "human" for r in val))

    def test_row_to_record_rejects_leaked_metadata(self):
        row = {
            "clip_id": "x", "channel_id": "c", "label_source": "human",
            "signals": [], "engagement_status": "neutral", "video": {"bytes": b"abc"},
            "transcript": "leaked words",
        }
        with self.assertRaises(AssertionError):
            ssb.row_to_record(row, "video", ssb.SIGNALS_BY_CONFIG["video"])

    def test_null_signal_row_skipped_but_empty_list_kept(self):
        names = ssb.SIGNALS_BY_CONFIG["audio"]
        base = {
            "clip_id": "a", "channel_id": "c", "label_source": "human",
            "engagement_status": "neutral", "audio": {"bytes": b"wav"},
        }
        r_null = ssb.row_to_record({**base, "clip_id": "a", "signals": None}, "audio", names)
        r_empty = ssb.row_to_record({**base, "clip_id": "b", "signals": []}, "audio", names)
        self.assertIsNone(r_null)
        self.assertIsNotNone(r_empty)
        self.assertEqual(sum(r_empty["signals"]), 0)

    def test_full_row_split_parquet_also_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ssb"
            data_dir = _make_synthetic_dataset(root, config="audio", n_train=2, n_val=2)
            # Move the base parquet into splits/audio/val.parquet as a full-row split file.
            parquet_path = data_dir / "parquet" / "audio" / "part-00000.parquet"
            import pyarrow.parquet as pq
            rows = pq.read_table(str(parquet_path)).to_pylist()
            val_rows = [r for r in rows if str(r["clip_id"]).endswith(("_val_00", "_val_01", "_val_null", "model_pseudo"))]
            _write_ssb_parquet(data_dir / "splits" / "audio" / "val.parquet", val_rows, "audio")
            # Remove val.json so the parquet split is used.
            (data_dir / "splits" / "audio" / "val.json").unlink()
            recs = ssb.load_split_records(data_dir, "audio", "val", val_label_source="human")
            self.assertEqual(len(recs), 2)
            self.assertTrue(all("transcript" not in r for r in recs))

    def test_json_split_bundle_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ssb"
            _make_synthetic_dataset(root, config="audio", n_train=3, n_val=3)
            split_dir = root / "splits" / "audio"
            train_ids = json.loads((split_dir / "train.json").read_text())
            val_ids = json.loads((split_dir / "val.json").read_text())
            (split_dir / "train.json").unlink()
            (split_dir / "val.json").unlink()
            (split_dir / "splits.json").write_text(
                json.dumps({"train": train_ids, "val": val_ids}), encoding="utf-8"
            )
            train = ssb.load_split_records(root, "audio", "train")
            val = ssb.load_split_records(root, "audio", "val", val_label_source="human")
            self.assertEqual(len(train), 3)
            self.assertEqual(len(val), 3)

    def test_feature_store_disk_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Default: never persist raw 40-60 MB/clip tensors; only compact pooled baselines.
            s1 = ssb.FeatureStore(tmp, "video", "tagA")
            vp = torch.randn(2, 256, 768).to(torch.float16)
            am = torch.randn(4, 2, 768).to(torch.float16)
            s1.put("clip-x", {"S": 2, "v_patches": vp, "a_ml13": am, "a_feats": None})
            self.assertTrue(s1.has("clip-x"))  # still in this instance's RAM
            self.assertFalse((Path(tmp) / "encoder_features").exists())
            self.assertTrue((Path(tmp) / "encoder_pooled").is_dir())
            s2 = ssb.FeatureStore(tmp, "video", "tagA")
            self.assertFalse(s2.has("clip-x"))  # raw tensors NOT cached by default
            pooled = s2.get_pooled("clip-x")
            self.assertIsNotNone(pooled)
            self.assertEqual(pooled["S"], 2)
            self.assertEqual(pooled["dino_mean"].shape, (768,))
            self.assertEqual(pooled["wavlm_mean"].shape, (768,))
            self.assertTrue(np.allclose(pooled["dino_mean"], vp.float().mean(dim=(0, 1)).numpy(), atol=2e-2))
            # Different encoder tag must not reuse stale cache entries.
            s3 = ssb.FeatureStore(tmp, "video", "tagB")
            self.assertFalse(s3.has("clip-x"))
            self.assertIsNone(s3.get_pooled("clip-x"))
            # Explicit opt-in still supports full raw feature cache roundtrip.
            sraw = ssb.FeatureStore(tmp, "video", "tagRaw", cache_raw_features=True)
            sraw.put("clip-raw", {"S": 2, "v_patches": vp, "a_ml13": None, "a_feats": None})
            sraw2 = ssb.FeatureStore(tmp, "video", "tagRaw", cache_raw_features=True)
            self.assertTrue(sraw2.has("clip-raw"))
            e = sraw2.get("clip-raw")
            self.assertEqual(e["S"], 2)
            self.assertTrue(torch.equal(e["v_patches"], vp))

    def test_cli_help_lists_required_flags(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/eval_social_signal_bench.py"), "--help"],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in [
            "--ckpt", "--data-dir", "--config", "--max-train", "--max-val",
            "--batch-size", "--device", "--seed", "--out-json", "--mode",
            "--cache-dir", "--cache-raw-features", "--chunk-size", "--include-raw-baselines",
        ]:
            self.assertIn(flag, proc.stdout)


# ---------------------------------------------------------------------------
# 2) Metrics
# ---------------------------------------------------------------------------
class TestMetrics(unittest.TestCase):
    def test_signal_and_engagement_metrics(self):
        # 2 signals, perfect predictions on signal 0, all wrong on signal 1.
        y_true = np.array([
            [1, 0],
            [0, 0],
            [1, 1],
            [0, 1],
        ])
        y_pred = np.array([
            [1, 0],
            [0, 0],
            [1, 0],
            [0, 0],
        ])
        scores = np.array([
            [0.9, 0.1],
            [0.1, 0.4],
            [0.8, 0.2],
            [0.2, 0.3],
        ])
        m = ssb.compute_signal_metrics(y_true, y_pred, scores, ["A", "B"])
        # signal A perfect => F1 1.0
        # signal B true pos 2, pred never pos => F1 0.0
        self.assertAlmostEqual(m["signal_macro_f1"], 0.5, places=6)
        self.assertIn("per_signal", m)
        self.assertAlmostEqual(m["per_signal"]["A"]["f1"], 1.0, places=6)
        self.assertAlmostEqual(m["per_signal"]["B"]["f1"], 0.0, places=6)
        # micro F1 across all 8 entries: TP=2 (A rows 0,2), FP=0, FN=2 (B rows 2,3)
        self.assertAlmostEqual(m["signal_micro_f1"], 2 * 2 / (2 * 2 + 0 + 2), places=6)
        # A: scores 0.9,0.1,0.8,0.2 perfectly rank pos => AUC 1.0
        self.assertAlmostEqual(m["per_signal"]["A"]["auroc"], 1.0, places=6)
        # Empty clip row is row 1 (all zeros). Prediction [0,0] => empty-clip acc 1/1.
        self.assertAlmostEqual(m["empty_clip_accuracy"], 1.0, places=6)
        self.assertEqual(m["n_empty_clips"], 1)

        eng_true = np.array([0, 1, 2, 0])
        eng_pred = np.array([0, 1, 2, 1])
        em = ssb.compute_engagement_metrics(eng_true, eng_pred)
        self.assertAlmostEqual(em["engagement_accuracy"], 0.75, places=6)
        self.assertGreater(em["engagement_macro_f1"], 0.0)
        self.assertLessEqual(em["engagement_macro_f1"], 1.0)

    def test_empty_clip_accuracy_counts_only_empty_reference_clips(self):
        y_true = np.array([[0, 0], [0, 0], [1, 0]])
        y_pred = np.array([[0, 0], [1, 0], [1, 0]])
        scores = np.zeros((3, 2))
        m = ssb.compute_signal_metrics(y_true, y_pred, scores, ["A", "B"])
        # 2 empty clips, only first predicted empty => 0.5
        self.assertAlmostEqual(m["empty_clip_accuracy"], 0.5, places=6)
        self.assertEqual(m["n_empty_clips"], 2)

    def test_deltas(self):
        cond = {
            "full": {"signal_macro_f1": 0.5, "signal_micro_f1": 0.6, "signal_mean_auroc": 0.7,
                     "engagement_macro_f1": 0.4, "engagement_accuracy": 0.5, "empty_clip_accuracy": 0.6},
            "blind": {"signal_macro_f1": 0.3, "signal_micro_f1": 0.4, "signal_mean_auroc": 0.55,
                      "engagement_macro_f1": 0.2, "engagement_accuracy": 0.4, "empty_clip_accuracy": 0.5},
        }
        d = ssb.compute_deltas(cond)
        self.assertIn("full_minus_blind", d)
        self.assertAlmostEqual(d["full_minus_blind"]["signal_macro_f1"], 0.2, places=6)
        self.assertAlmostEqual(d["full_minus_blind"]["signal_mean_auroc"], 0.15, places=6)


# ---------------------------------------------------------------------------
# 3) Deterministic different-channel pair swap
# ---------------------------------------------------------------------------
class TestPairSwap(unittest.TestCase):
    def test_deterministic_different_channel_no_self(self):
        channels = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"]
        p1 = ssb.build_pair_swap_indices(channels, seed=0)
        p2 = ssb.build_pair_swap_indices(channels, seed=0)
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), len(channels))
        for i, j in enumerate(p1):
            self.assertNotEqual(i, j)
            self.assertNotEqual(channels[i], channels[j],
                                f"clip {i} ({channels[i]}) paired with same channel {j}")

    def test_different_seed_can_change_pairing_and_multi_channel_counts(self):
        channels = ["x", "y", "x", "z", "y", "z"]
        p = ssb.build_pair_swap_indices(channels, seed=123)
        self.assertEqual(sorted(p), list(range(len(channels))))
        for i, j in enumerate(p):
            self.assertNotEqual(channels[i], channels[j])
        p2 = ssb.build_pair_swap_indices(channels, seed=123)
        self.assertEqual(p, p2)
        # One channel only: must still return valid indices.
        only = ssb.build_pair_swap_indices(["same", "same", "same"], seed=0)
        self.assertEqual(len(only), 3)
        self.assertTrue(all(0 <= j < 3 for j in only))

    def test_majority_channel_best_effort_indices_valid(self):
        channels = ["a", "a", "a", "b", "b"]
        p = ssb.build_pair_swap_indices(channels, seed=0)
        self.assertEqual(len(p), 5)
        self.assertTrue(all(0 <= j < 5 for j in p))
        # With a 3 vs 2 split only 2 a-clips can avoid same-channel; minimize to 1.
        same = sum(1 for i, j in enumerate(p) if channels[i] == channels[j])
        self.assertLessEqual(same, 1)


# ---------------------------------------------------------------------------
# 4) Synthetic end-to-end probe + zeroshot smoke
# ---------------------------------------------------------------------------
class TestEndToEndSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tiny = os.path.join(cls.tmp.name, "tiny")
        os.makedirs(cls.tiny, exist_ok=True)
        cls.tok = _save_tiny_llama_and_tokenizer(cls.tiny)
        cls.model = _make_model(cls.tiny, seed=0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_video_end_to_end_all_conditions_and_text_only_constant(self):
        orig_v = ssb.decode_video_embedded_mp4
        orig_a = ssb.decode_audio_embedded_wav
        ssb.decode_video_embedded_mp4 = _fake_decode_video
        ssb.decode_audio_embedded_wav = _fake_decode_audio
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "ssb"
                _make_synthetic_dataset(root, config="video", n_train=6, n_val=6)
                args = ssb.parse_args([
                    "--data-dir", str(root), "--config", "video", "--mode", "both",
                    "--max-train", "6", "--max-val", "6",
                    "--batch-size", "3", "--encode-batch-size", "3",
                    "--device", "cpu", "--seed", "7",
                    "--include-raw-baselines",
                    "--out-json", str(Path(tmp) / "out.json"),
                ])
                mcfg = {
                    "contiguous_text": True,
                    "audio_num_layers": 2,
                    "vision_resampler": "v1",
                    "vision_pool_mode": "fovea",
                }
                res = ssb.evaluate_config("video", self.model, self.tok, mcfg, args, torch.device("cpu"))
                expected_conds = set(ssb.CONDITIONS_BY_CONFIG["video"])
                self.assertEqual(set(res["probe"]["conditions"].keys()), expected_conds)
                self.assertEqual(set(res["zeroshot"]["conditions"].keys()), expected_conds)
                self.assertIsNotNone(res["probe"]["primary"])
                for k in (
                    "signal_macro_f1", "signal_micro_f1", "signal_mean_auroc",
                    "engagement_macro_f1", "engagement_accuracy", "empty_clip_accuracy",
                    "per_signal",
                ):
                    self.assertIn(k, res["probe"]["primary"])
                    self.assertIn(k, res["zeroshot"]["conditions"]["full"]["raw"])
                self.assertIn("full_minus_blind", res["deltas"]["probe"])
                self.assertIn("full_minus_deaf", res["deltas"]["probe"])
                self.assertIn("full_minus_pair_swapped", res["deltas"]["probe"])
                self.assertIn("full_minus_blind", res["deltas"]["zeroshot_raw"])
                self.assertIn("full_minus_deaf", res["deltas"]["zeroshot_raw"])
                self.assertIn("full_minus_pair_swapped", res["deltas"]["zeroshot_calibrated"])
                self.assertEqual(res["splits"]["n_val"], 6)
                self.assertIn("raw_dino_only", res["raw_baselines"])
                self.assertIn("raw_wavlm_last", res["raw_baselines"])
                self.assertIn("raw_wavlm_mean", res["raw_baselines"])

                # Direct feature/scoring constant check for text_only vs distinct clips.
                val_records = ssb.load_split_records(root, "video", "val", val_label_source="human")
                store = ssb.FeatureStore(None, "video", ssb._model_feature_tag(mcfg, self.model))
                val_records, _ = ssb.encode_records_to_store(
                    val_records, "video", self.model, store, torch.device("cpu"), args
                )
                self.assertGreaterEqual(len(val_records), 4)
                partner = ssb.build_pair_swap_indices([r["channel_id"] for r in val_records], seed=7)
                blend = bool(mcfg["contiguous_text"])
                eot = int(self.tok.eos_token_id)
                pool_full = ssb.extract_pooled_features(
                    self.model, val_records, "video", "full", partner, store, torch.device("cpu"),
                    contiguous=blend, eot_id=eot, max_seq_len=512, batch_size=3, pools=["all_sensory"],
                )["all_sensory"]
                pool_text = ssb.extract_pooled_features(
                    self.model, val_records, "video", "text_only", partner, store, torch.device("cpu"),
                    contiguous=blend, eot_id=eot, max_seq_len=512, batch_size=3, pools=["all_sensory"],
                )["all_sensory"]
                # Full features vary across distinct clips; text-only collapses to one constant vector.
                self.assertGreater(float(np.std(pool_full, axis=0).mean()), 1e-6)
                self.assertLess(float(np.max(np.abs(pool_text - pool_text[0:1]))), 1e-6)

                # Zeroshot text-only scores across distinct clips are identical (constant predictions).
                cond_inputs_text = [
                    ssb.select_condition_input("video", "text_only", store, val_records, i, partner, self.model)
                    for i in range(2)
                ]
                rows = [
                    {
                        "record_idx": i,
                        "prompt_ids": ssb._encode_ids(self.tok, "Does the speaker show Confidence? Answer Yes or No.\nAnswer:"),
                        "candidate_ids": [ssb._encode_ids(self.tok, " Yes"), ssb._encode_ids(self.tok, " No")],
                    }
                    for i in range(2)
                ]
                scored = ssb.score_prompt_rows(
                    self.model, self.tok, rows, cond_inputs_text,
                    contiguous=blend, eot_id=eot, max_seq_len=512,
                    device=torch.device("cpu"), batch_size=2,
                )
                self.assertTrue(np.allclose(scored[0], scored[1], atol=1e-5))

                # Full-condition features differ by clip (so above isn't a no-op).
                cond_inputs_full = [
                    ssb.select_condition_input("video", "full", store, val_records, i, partner, self.model)
                    for i in range(2)
                ]
                scored_full = ssb.score_prompt_rows(
                    self.model, self.tok, rows, cond_inputs_full,
                    contiguous=blend, eot_id=eot, max_seq_len=512,
                    device=torch.device("cpu"), batch_size=2,
                )
                self.assertFalse(np.allclose(scored_full[0], scored_full[1], rtol=0.0, atol=1e-7))
        finally:
            ssb.decode_video_embedded_mp4 = orig_v
            ssb.decode_audio_embedded_wav = orig_a

    def test_streaming_memory_bounded_no_raw_disk_and_matches_reference(self):
        orig_v = ssb.decode_video_embedded_mp4
        orig_a = ssb.decode_audio_embedded_wav
        ssb.decode_video_embedded_mp4 = _fake_decode_video
        ssb.decode_audio_embedded_wav = _fake_decode_audio
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "ssb"
                _make_synthetic_dataset(root, config="video", n_train=8, n_val=8)
                cache_dir = Path(tmp) / "cache"
                args = ssb.parse_args([
                    "--data-dir", str(root), "--config", "video", "--mode", "both",
                    "--max-train", "8", "--max-val", "8",
                    "--batch-size", "3", "--encode-batch-size", "3",
                    "--chunk-size", "4",
                    "--cache-dir", str(cache_dir),
                    "--device", "cpu", "--seed", "11",
                    "--include-raw-baselines",
                    "--out-json", str(Path(tmp) / "out.json"),
                ])
                mcfg = {
                    "contiguous_text": True,
                    "audio_num_layers": 2,
                    "vision_resampler": "v1",
                    "vision_pool_mode": "fovea",
                }

                instances = []
                OrigStore = ssb.FeatureStore

                class SpyStore(OrigStore):
                    def __init__(self, *a, **kw):
                        super().__init__(*a, **kw)
                        self.peak_mem = 0
                        self.clear_calls = 0
                        instances.append(self)

                    def put(self, *a, **kw):
                        super().put(*a, **kw)
                        self.peak_mem = max(self.peak_mem, len(self.memory))

                    def clear_memory(self):
                        super().clear_memory()
                        self.clear_calls += 1
                        self.peak_mem = max(self.peak_mem, len(self.memory))

                ssb.FeatureStore = SpyStore
                try:
                    res = ssb.evaluate_config(
                        "video", self.model, self.tok, mcfg, args, torch.device("cpu")
                    )
                finally:
                    ssb.FeatureStore = OrigStore

                # Raw tensors never persist across mini-batches/chunks.
                self.assertTrue(instances)
                for st in instances:
                    self.assertLessEqual(st.peak_mem, 2 * 3 + 1)
                    self.assertGreater(st.clear_calls, 1)
                    self.assertEqual(len(st.memory), 0)

                # Default --cache-dir writes compact pooled cache only (<100 KB here),
                # never the giant raw encoder_features tree.
                self.assertFalse((cache_dir / "encoder_features").exists())
                pooled_dir = cache_dir / "encoder_pooled"
                self.assertTrue(pooled_dir.is_dir())
                total_size = sum(p.stat().st_size for p in pooled_dir.rglob("*"))
                self.assertLess(total_size, 2_000_000)

                # Reference non-streaming pipeline (old all-in-memory helpers) must
                # produce identical probe/zeroshot/raw-baseline outputs.
                ref_args = ssb.parse_args([
                    "--data-dir", str(root), "--config", "video", "--mode", "both",
                    "--max-train", "8", "--max-val", "8",
                    "--batch-size", "3", "--encode-batch-size", "3",
                    "--device", "cpu", "--seed", "11",
                    "--include-raw-baselines",
                    "--out-json", str(Path(tmp) / "ref.json"),
                ])
                val_recs = ssb.load_split_records(root, "video", "val", val_label_source="human")
                train_recs = ssb.load_split_records(root, "video", "train")
                ref_store = OrigStore(None, "video", ssb._model_feature_tag(mcfg, self.model))
                val_recs, _ = ssb.encode_records_to_store(
                    val_recs, "video", self.model, ref_store, torch.device("cpu"), ref_args
                )
                train_recs, _ = ssb.encode_records_to_store(
                    train_recs, "video", self.model, ref_store, torch.device("cpu"), ref_args
                )
                partner_val = ssb.build_pair_swap_indices([r["channel_id"] for r in val_recs], seed=11)
                partner_train = ssb.build_pair_swap_indices([r["channel_id"] for r in train_recs], seed=11)
                ytr_sig = np.asarray([r["signals"] for r in train_recs], dtype=int)
                yva_sig = np.asarray([r["signals"] for r in val_recs], dtype=int)
                ytr_eng = np.asarray([r["engagement"] for r in train_recs], dtype=int)
                yva_eng = np.asarray([r["engagement"] for r in val_recs], dtype=int)
                blend = bool(mcfg["contiguous_text"])
                eot = int(self.tok.eos_token_id)
                for cond in ssb.CONDITIONS_BY_CONFIG["video"]:
                    ref_ptr = ssb.extract_pooled_features(
                        self.model, train_recs, "video", cond, partner_train, ref_store,
                        torch.device("cpu"), contiguous=blend, eot_id=eot,
                        max_seq_len=2048, batch_size=3,
                        pools=ssb._parse_pools(ssb.PROBE_POOLS_DEFAULT),
                    )
                    ref_pva = ssb.extract_pooled_features(
                        self.model, val_recs, "video", cond, partner_val, ref_store,
                        torch.device("cpu"), contiguous=blend, eot_id=eot,
                        max_seq_len=2048, batch_size=3,
                        pools=ssb._parse_pools(ssb.PROBE_POOLS_DEFAULT),
                    )
                    ref_probe = ssb.evaluate_probe_condition(
                        ref_ptr, ref_pva, ytr_sig, yva_sig, ytr_eng, yva_eng,
                        ssb.SIGNALS_BY_CONFIG["video"], ssb._parse_pools(ssb.PROBE_POOLS_DEFAULT),
                        C=1.0, max_iter=500, primary_pool="all_sensory",
                    )
                    self.assertEqual(res["probe"]["conditions"][cond], ref_probe)
                    ref_zs = ssb.run_zeroshot_condition(
                        self.model, self.tok, val_recs, ref_store, "video", cond,
                        partner_val, contiguous=blend, eot_id=eot, max_seq_len=2048,
                        device=torch.device("cpu"), batch_size=3,
                    )
                    self.assertEqual(res["zeroshot"]["conditions"][cond], ref_zs)
                ref_raw = ssb.evaluate_raw_baselines(
                    ref_store, train_recs, val_recs, "video",
                    ytr_sig, yva_sig, ytr_eng, yva_eng,
                    ssb.SIGNALS_BY_CONFIG["video"], C=1.0, max_iter=500,
                )
                self.assertEqual(res["raw_baselines"], ref_raw)
        finally:
            ssb.decode_video_embedded_mp4 = orig_v
            ssb.decode_audio_embedded_wav = orig_a

    def test_audio_end_to_end(self):
        orig_a = ssb.decode_audio_embedded_wav
        ssb.decode_audio_embedded_wav = _fake_decode_audio
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "ssb"
                _make_synthetic_dataset(root, config="audio", n_train=6, n_val=4)
                args = ssb.parse_args([
                    "--data-dir", str(root), "--config", "audio", "--mode", "both",
                    "--max-train", "6", "--max-val", "4",
                    "--batch-size", "2", "--encode-batch-size", "2",
                    "--device", "cpu", "--seed", "3",
                    "--out-json", str(Path(tmp) / "audio.json"),
                ])
                mcfg = {"contiguous_text": True, "audio_num_layers": 2}
                res = ssb.evaluate_config("audio", self.model, self.tok, mcfg, args, torch.device("cpu"))
                self.assertEqual(set(res["probe"]["conditions"].keys()), {"full", "text_only"})
                self.assertEqual(set(res["zeroshot"]["conditions"].keys()), {"full", "text_only"})
                self.assertIn("full_minus_text_only", res["deltas"]["probe"])
                self.assertIsNotNone(res["probe"]["primary"])
        finally:
            ssb.decode_audio_embedded_wav = orig_a


# ---------------------------------------------------------------------------
# 5) Real MP4 decode + non-contiguous sequence regression tests
# ---------------------------------------------------------------------------
def _make_synthetic_h264_aac_mp4(duration: float = 1.0, fps: int = 10, size: int = 64,
                                 sample_rate: int = 16000) -> bytes:
    """Mux a real H.264 video + AAC audio MP4 fully in memory via PyAV."""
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


class TestRealMP4DecodeAndNonContiguousLabels(unittest.TestCase):
    def test_synthetic_h264_aac_mp4_decodes_video_and_audio(self):
        mp4 = _make_synthetic_h264_aac_mp4(duration=1.0, fps=10)
        self.assertGreater(len(mp4), 0)
        frames, wav = ssb.decode_video_embedded_mp4(mp4, max_seconds=30.0, fps=2.0, size=224)
        # Both streams must survive: separate PyAV containers for audio and video.
        self.assertEqual(frames.ndim, 4)
        self.assertGreaterEqual(int(frames.shape[0]), 1)
        self.assertEqual(tuple(frames.shape[1:]), (3, 224, 224))
        self.assertTrue(torch.isfinite(frames).all())
        self.assertGreater(float(frames.std()), 1e-4)
        self.assertGreaterEqual(float(frames.min()), 0.0)
        self.assertLessEqual(float(frames.max()), 1.0)
        self.assertEqual(wav.ndim, 1)
        self.assertEqual(int(wav.size), int(frames.shape[0]) * 8000)
        self.assertTrue(np.isfinite(wav).all())
        self.assertGreater(float(np.abs(wav).max()), 1e-3)

    def test_non_contiguous_prepare_sequence_item_sensory_labels_length_one(self):
        model = SimpleNamespace(N_SENSORY=5, max_w_per_tick=4)
        S = 3
        cond_input = {"S": S, "v_patches": None, "a_ml13": None, "a_feats": None}
        for target in (None, [10, 11, 12]):
            item = ssb.prepare_sequence_item(
                model, False, S, cond_input, prompt_ids=[7, 8, 9], target_ids=target
            )
            tli = item["tick_text_label_ids"]
            self.assertEqual(len(tli), item["ticks_per_clip"])
            for t in range(S):
                self.assertEqual(tli[t], [-100])
                self.assertEqual(len(tli[t]), 1)
            for chunk, labels in zip(item["tick_text_ids"][S:], tli[S:]):
                self.assertEqual(len(labels), 1 + len(chunk))


if __name__ == "__main__":
    unittest.main()
