#!/usr/bin/env python3
"""CPU unit tests for rolling facebook/seamless-interaction producer (mimir-9)."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import produce_v12_cache_a4000 as prod  # noqa: E402
import train_v12_pretrain_live as train  # noqa: E402


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return [10 + (sum(ord(c) for c in text) % 40)]


def make_seamless_tar(path: Path, stem: str = "V00_S0001_I00000001_P0001",
                      dur_s: float = 25.0) -> None:
    meta = {
        "id": stem,
        "metadata:transcript": [
            {
                "start": 1.0,
                "end": 2.0,
                "transcript": "hello there",
                "words": [
                    {"word": "hello", "start": 1.0, "end": 1.5, "score": 0.9},
                    {"word": "there", "start": 1.6, "end": 2.0, "score": 0.9},
                ],
            },
            {
                "start": 12.0,
                "end": 13.0,
                "transcript": "second turn",
                "words": [
                    {"word": "second", "start": 12.0, "end": 12.5, "score": 0.9},
                    {"word": "turn", "start": 12.6, "end": 13.0, "score": 0.9},
                ],
            },
        ],
        "metadata:vad": [
            {"start": 0.5, "end": 2.5},
            {"start": 11.5, "end": 14.0},
        ],
    }
    json_bytes = json.dumps(meta).encode()
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42" + b"0" * 64
    wav_bytes = b"RIFF" + b"0" * 32
    npz_bytes = b"npz" + b"0" * 16
    with tarfile.open(path, "w") as tf:
        for name, data in [
            (f"{stem}.json", json_bytes),
            (f"{stem}.mp4", mp4_bytes),
            (f"{stem}.npz", npz_bytes),
            (f"{stem}.wav", wav_bytes),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def fake_clip(task: dict, tok=None) -> dict:
    T = int(task.get("num_ticks", 20))
    tick_text = prod._align_seamless_text(task.get("words") or [], float(task["start_s"]), T, tok or FakeTok())
    return {
        "clip_id": task["clip_id"],
        "source": "seamless_interaction",
        "video_id": None,
        "has_vision": True,
        "has_audio": True,
        "drop_a": False,
        "num_ticks": T,
        "tick_text": tick_text,
        "transcript": task.get("transcript", ""),
        "v_patches": torch.zeros(T, 256, 768, dtype=torch.float16),
        "a_feats": torch.zeros(T * 24, 768, dtype=torch.float16),
    }


def run_rolling(source: prod.SeamlessRollingSource, writer: prod.ShardWriter, tok=None):
    events = []
    for item in source.iter_tasks():
        if item.get("_event") == "seamless_tar_done":
            writer.flush()
            ok = source.finalize_tar(item)
            events.append((item, ok))
        else:
            writer.add_clip(fake_clip(item, tok))
    return events


class TestSeamlessArgsAndParsing(unittest.TestCase):
    def _parse(self, argv):
        old_argv = sys.argv
        try:
            sys.argv = ["produce_v12_cache_a4000.py"] + list(argv)
            return prod.parse_args()
        finally:
            sys.argv = old_argv

    def test_defaults_and_new_flags(self):
        a = self._parse([])
        self.assertEqual(a.datasets, "finevideo,realtalk,multidialog,stress17k")
        self.assertEqual(a.seamless_dir, "data/raw_seamless_interaction")
        self.assertEqual(a.seamless_split, "naturalistic")
        self.assertEqual(a.seamless_batch_range, "0:10")
        self.assertEqual(a.seamless_max_shards_per_batch, 40)
        self.assertEqual(a.seamless_prefetch_window, 2)
        self.assertEqual(a.seamless_stride_s, 10.0)
        self.assertEqual(a.seamless_windows_per_interaction, 0)
        b = self._parse([
            "--datasets", "seamless_interaction",
            "--seamless-split", "improvised",
            "--seamless-batch-range", "2:4",
            "--seamless-max-shards-per-batch", "3",
            "--seamless-prefetch-window", "1",
            "--delete-raw-after-extract",
        ])
        self.assertEqual(b.datasets, "seamless_interaction")
        self.assertEqual(b.seamless_split, "improvised")
        self.assertEqual(b.seamless_batch_range, "2:4")
        self.assertEqual(b.seamless_max_shards_per_batch, 3)
        self.assertEqual(b.seamless_prefetch_window, 1)
        self.assertTrue(b.delete_raw_after_extract)

    def test_batch_range_and_url(self):
        self.assertEqual(prod._parse_seamless_batch_range("0:3"), [0, 1, 2])
        with self.assertRaises(ValueError):
            prod._parse_seamless_batch_range("5")
        with self.assertRaises(ValueError):
            prod._parse_seamless_batch_range("3:2")
        self.assertEqual(
            prod.seamless_tar_url("naturalistic", 0, 7),
            "https://huggingface.co/datasets/facebook/seamless-interaction/resolve/main/naturalistic/train/0000/0007.tar",
        )

    def test_metadata_words_vad_alignment_and_window_filtering(self):
        meta = {
            "metadata:transcript": [
                {
                    "start": 1.0, "end": 2.0, "transcript": "hello there",
                    "words": [
                        {"word": "hello", "start": 1.0, "end": 1.5},
                        {"word": "there", "start": 1.6, "end": 2.0},
                    ],
                }
            ],
            "metadata:vad": [{"start": 0.5, "end": 2.5}],
        }
        words, vad = prod._seamless_metadata_words_and_vad(meta)
        self.assertEqual([w["word"] for w in words], ["hello", "there"])
        self.assertEqual(len(vad), 1)
        tick_text = prod._align_seamless_text(words, 0.0, 20, FakeTok())
        self.assertTrue(tick_text[2])  # 1.0-1.5s -> tick 2 (word mid 1.25 -> tick 2)
        self.assertTrue(tick_text[3])  # 1.6-2.0s -> tick 3
        self.assertEqual(sum(bool(t) for t in tick_text), 2)

        # Silent 20s gap must not produce windows without speech overlap.
        meta2 = {
            "metadata:transcript": [{"start": 1.0, "end": 1.5, "words": [{"word": "hi", "start": 1.0, "end": 1.5}]}],
            "metadata:vad": [{"start": 0.8, "end": 1.8}],
        }
        w2, v2 = prod._seamless_metadata_words_and_vad(meta2)
        starts = prod._seamless_window_starts(w2, v2, 40.0, 10.0, 10.0)
        self.assertEqual(starts, [0.0])
        starts_cap = prod._seamless_window_starts(
            words + [{"word": "late", "start": 30.0, "end": 30.5}],
            vad, 40.0, 10.0, 5.0, windows_per_interaction=2,
        )
        self.assertEqual(len(starts_cap), 2)


class TestSeamlessRollingPipeline(unittest.TestCase):
    def test_rolling_delete_order_completed_tars_and_restart_skip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_seamless"
            cache_dir = root / "cache"
            raw_dir.mkdir(parents=True)
            key0 = prod._seamless_tar_key("naturalistic", 0, 0)
            p0 = raw_dir / key0
            make_seamless_tar(p0)
            writer = prod.ShardWriter(cache_dir, "seamless_interaction", clips_per_shard=16)
            source = prod.SeamlessRollingSource(
                raw_dir, FakeTok(), num_ticks=20, stride_s=10.0,
                windows_per_interaction=0, writer=writer,
                split="naturalistic", batch_range="0:1", max_shards_per_batch=1,
                prefetch_window=1, delete_raw=True,
            )
            events = []
            gen = source.iter_tasks()
            while True:
                try:
                    item = next(gen)
                except StopIteration:
                    break
                if item.get("_event") == "seamless_tar_done":
                    self.assertTrue(p0.exists(), "raw tar deleted before shard flush")
                    entry = writer.flush()
                    self.assertIsNotNone(entry)
                    idx = json.loads(writer.index_path.read_text())
                    self.assertTrue(any(e["file"] == entry["file"] for e in idx["shards"]))
                    self.assertTrue(p0.exists(), "raw tar deleted before finalize verification")
                    self.assertNotIn(key0, idx.get("completed_parquets", []))
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        ok = source.finalize_tar(item)
                    self.assertTrue(ok)
                    self.assertIn("[produce] CLEANUP deleted raw tar", buf.getvalue())
                    self.assertFalse(p0.exists())
                    idx2 = json.loads(writer.index_path.read_text())
                    self.assertIn(key0, idx2["completed_parquets"])
                    events.append(ok)
                else:
                    self.assertTrue(p0.exists(), "raw tar deleted while clips still decoding")
                    self.assertEqual(item["kind"], "seamless")
                    self.assertEqual(item["source"], "seamless_interaction")
                    writer.add_clip(fake_clip(item))
            self.assertEqual(events, [True])

            # Restart: completed tar skipped with zero downloads.
            writer2 = prod.ShardWriter(cache_dir, "seamless_interaction", clips_per_shard=16)
            self.assertIn(key0, writer2.completed_parquets)
            download_calls = []

            def fail_download(raw_dir_arg, split, batch, archive):
                download_calls.append((batch, archive))
                raise AssertionError("should not re-download completed tar")

            source2 = prod.SeamlessRollingSource(
                raw_dir, FakeTok(), num_ticks=20, stride_s=10.0,
                windows_per_interaction=0, writer=writer2,
                split="naturalistic", batch_range="0:1", max_shards_per_batch=1,
                prefetch_window=1, delete_raw=True, download_fn=fail_download,
            )
            self.assertEqual(list(source2.iter_tasks()), [])
            self.assertEqual(download_calls, [])

    def test_prefetch_window_bounds_raw_tars_and_deletes_after_commit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_seamless"
            cache_dir = root / "cache"
            raw_dir.mkdir(parents=True)
            writer = prod.ShardWriter(cache_dir, "seamless_interaction", clips_per_shard=16)
            downloaded = []
            max_raw_seen = 0

            def fake_download(raw_dir_arg: Path, split: str, batch: int, archive: int) -> Path:
                nonlocal max_raw_seen
                key = prod._seamless_tar_key(split, batch, archive)
                p = Path(raw_dir_arg) / key
                make_seamless_tar(p, stem=f"V00_S0001_I0000000{archive}_P0001")
                downloaded.append((batch, archive))
                max_raw_seen = max(max_raw_seen, len(prod._list_raw_seamless_tars(Path(raw_dir_arg))))
                return p

            source = prod.SeamlessRollingSource(
                raw_dir, FakeTok(), num_ticks=20, stride_s=10.0,
                windows_per_interaction=1, writer=writer,
                split="naturalistic", batch_range="0:1", max_shards_per_batch=4,
                prefetch_window=2, delete_raw=True, download_fn=fake_download,
            )
            events = run_rolling(source, writer)
            self.assertEqual(len(events), 4)
            self.assertTrue(all(ok for _ev, ok in events))
            self.assertEqual(downloaded, [(0, 0), (0, 1), (0, 2), (0, 3)])
            self.assertLessEqual(max_raw_seen, 2)
            self.assertEqual(prod._list_raw_seamless_tars(raw_dir), [])
            idx = json.loads(writer.index_path.read_text())
            self.assertEqual(len(idx.get("completed_parquets", [])), 4)

    def test_not_found_stops_remaining_archives_in_batch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_seamless"
            cache_dir = root / "cache"
            raw_dir.mkdir(parents=True)
            writer = prod.ShardWriter(cache_dir, "seamless_interaction", clips_per_shard=16)
            calls = []

            def fake_download(raw_dir_arg: Path, split: str, batch: int, archive: int) -> Path:
                calls.append((batch, archive))
                if archive == 1:
                    raise prod.SeamlessNotFound("404")
                key = prod._seamless_tar_key(split, batch, archive)
                p = Path(raw_dir_arg) / key
                make_seamless_tar(p, stem=f"V00_S0001_I00000{archive:03d}_P0001")
                return p

            source = prod.SeamlessRollingSource(
                raw_dir, FakeTok(), num_ticks=20, stride_s=10.0,
                windows_per_interaction=1, writer=writer,
                split="naturalistic", batch_range="0:2", max_shards_per_batch=3,
                prefetch_window=1, delete_raw=True, download_fn=fake_download,
            )
            events = run_rolling(source, writer)
            # Batch 0: archive 0 ok, archive 1 404 -> stop batch 0; batch 1 proceeds.
            self.assertEqual([a for b, a in calls if b == 0], [0, 1])
            self.assertEqual([a for b, a in calls if b == 1], [0, 1])
            self.assertEqual(len(events), 2)
            self.assertTrue(all(ok for _ev, ok in events))

    def test_produced_shard_loads_through_cache_mix_loader(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "cache"
            writer = prod.ShardWriter(cache_dir, "seamless_interaction", clips_per_shard=16)
            task = {
                "clip_id": "seamless_interaction:naturalistic_train_0000_0000:stem:t00000",
                "start_s": 0.0, "words": [
                    {"word": "hello", "start": 1.0, "end": 1.5},
                    {"word": "world", "start": 2.0, "end": 2.6},
                ],
                "transcript": "hello world", "num_ticks": 20,
            }
            writer.add_clip(fake_clip(task, FakeTok()))
            writer.flush()
            idx = json.loads((cache_dir / "seamless_interaction" / "index.json").read_text())
            self.assertEqual(idx["dataset"], "seamless_interaction")
            self.assertEqual(idx["shards"][0]["n_clips"], 1)

            mix = train.parse_mix("seamless_interaction:1.0")
            self.assertIn("seamless_interaction", train.KNOWN_CACHE_DATASETS)
            with self.assertRaises(ValueError):
                train.parse_mix("not_a_dataset:1.0")
            ds = train.DynamicShardDataset(
                cache_dir, mix, num_ticks=20, refresh_interval_s=0.0, length=8,
            )
            sample = ds[0]
            self.assertEqual(sample["num_ticks"], 20)
            self.assertTrue(sample["is_rt"])
            self.assertFalse(sample["drop_a"])
            self.assertEqual(tuple(sample["v_patches"].shape), (20, 256, 768))
            self.assertEqual(tuple(sample["a_feats"].shape), (20 * 24, 768))
            self.assertIn("seamless_interaction", sample["clip_id"])

            batch = train.collate_cache([sample])
            self.assertEqual(batch["ticks_per_clip"], [20])
            self.assertEqual(tuple(batch["a_feats"].shape), (1, 20 * 24, 768))
            self.assertEqual(batch["a_feats"].dtype, torch.float16)
            self.assertEqual(tuple(batch["v_patches_list"][0].shape), (20, 256, 768))
            self.assertTrue(bool(batch["is_rt"][0]))
            self.assertEqual(len(batch["tick_text_ids"][0]), 20)
            self.assertTrue(any(batch["tick_text_ids"][0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
