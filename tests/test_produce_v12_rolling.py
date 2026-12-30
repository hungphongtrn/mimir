#!/usr/bin/env python3
"""Fast CPU unit tests for rolling FineVideo support in produce_v12_cache_a4000.py."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import produce_v12_cache_a4000 as prod  # noqa: E402


def make_finevideo_parquet(path: Path, rows: int = 2, duration: float = 10.0) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    mp4_col = [bytes([i + 1, i + 2, i + 3, i + 4]) for i in range(rows)]
    json_col = [json.dumps({"duration_seconds": duration, "text_to_speech": "hello"}) for _ in range(rows)]
    pq.write_table(pa.table({"mp4": mp4_col, "json": json_col}), str(path))


def fake_clip(task: dict) -> dict:
    return {
        "clip_id": task["clip_id"],
        "source": "finevideo",
        "video_id": None,
        "has_vision": True,
        "has_audio": True,
        "drop_a": False,
        "num_ticks": int(task.get("num_ticks", 20)),
        "tick_text": [[] for _ in range(int(task.get("num_ticks", 20)))],
        "transcript": "",
        "v_patches": prod.torch.zeros(1, dtype=prod.torch.float16),
        "a_feats": prod.torch.zeros(1, dtype=prod.torch.float16),
    }


def run_rolling(source: prod.FineVideoRollingSource, writer: prod.ShardWriter):
    events = []
    for item in source.iter_tasks():
        if item.get("_event") == "finevideo_parquet_done":
            writer.flush()
            ok = source.finalize_parquet(item)
            events.append((item, ok))
        else:
            writer.add_clip(fake_clip(item))
    return events


class TestFineVideoRolling(unittest.TestCase):
    def test_rolling_delete_order_completed_parquets_and_restart_skip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_finevideo"
            cache_dir = root / "cache"
            raw_dir.mkdir(parents=True)
            p100 = raw_dir / "train-00100-of-01357.parquet"
            make_finevideo_parquet(p100, rows=2)

            writer = prod.ShardWriter(cache_dir, "finevideo", clips_per_shard=16)
            source = prod.FineVideoRollingSource(
                raw_dir, tok=None, num_ticks=20, windows_per_video=1,
                writer=writer, auto_download=False, shard_range="100:101",
                prefetch_window=2, delete_raw=True,
            )
            # Before flush/finalize the raw parquet must stay on disk even once
            # clips are buffered in memory/pending.
            events = []
            gen = source.iter_tasks()
            while True:
                try:
                    item = next(gen)
                except StopIteration:
                    break
                if item.get("_event") == "finevideo_parquet_done":
                    self.assertTrue(p100.exists(), "raw parquet deleted before shard flush")
                    entry = writer.flush()
                    self.assertIsNotNone(entry)
                    # Flush committed index.json atomically + published non-empty .pt shard.
                    idx = json.loads(writer.index_path.read_text())
                    self.assertTrue(any(e["file"] == entry["file"] for e in idx["shards"]))
                    shard_path = writer.dir / entry["file"]
                    self.assertTrue(shard_path.exists() and shard_path.stat().st_size > 0)
                    self.assertTrue(p100.exists(), "raw parquet deleted before finalize verification")
                    self.assertNotIn(p100.name, idx.get("completed_parquets", []))
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        ok = source.finalize_parquet(item)
                    self.assertTrue(ok)
                    self.assertIn("[produce] CLEANUP deleted raw parquet", buf.getvalue())
                    self.assertIn("(freed ", buf.getvalue())
                    self.assertFalse(p100.exists())
                    idx2 = json.loads(writer.index_path.read_text())
                    self.assertIn(p100.name, idx2["completed_parquets"])
                    events.append(ok)
                else:
                    self.assertTrue(p100.exists(), "raw parquet deleted while clips still decoding")
                    writer.add_clip(fake_clip(item))
            self.assertEqual(events, [True])

            # Restart: completed_parquets loaded from index.json skips re-download & extraction.
            writer2 = prod.ShardWriter(cache_dir, "finevideo", clips_per_shard=16)
            self.assertIn(p100.name, writer2.completed_parquets)
            download_calls = []

            def fail_download(raw_dir_arg, idx):
                download_calls.append(idx)
                raise AssertionError("should not re-download completed parquet")

            source2 = prod.FineVideoRollingSource(
                raw_dir, tok=None, num_ticks=20, windows_per_video=1,
                writer=writer2, auto_download=True, shard_range="100:101",
                prefetch_window=2, delete_raw=True, download_fn=fail_download,
            )
            self.assertEqual(list(source2.iter_tasks()), [])
            self.assertEqual(download_calls, [])

    def test_no_delete_when_shard_missing_or_clips_not_committed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_finevideo"
            cache_dir = root / "cache"
            raw_dir.mkdir(parents=True)
            p100 = raw_dir / "train-00100-of-01357.parquet"
            make_finevideo_parquet(p100, rows=1)

            writer = prod.ShardWriter(cache_dir, "finevideo", clips_per_shard=16)
            source = prod.FineVideoRollingSource(
                raw_dir, tok=None, num_ticks=20, windows_per_video=1,
                writer=writer, auto_download=False, shard_range="100:101",
                prefetch_window=1, delete_raw=True,
            )
            gen = source.iter_tasks()
            task = next(gen)
            writer.add_clip(fake_clip(task))
            event = next(gen)
            self.assertEqual(event.get("_event"), "finevideo_parquet_done")
            entry = writer.flush()
            self.assertIsNotNone(entry)
            # Simulate missing/corrupt published shard: finalize must refuse delete & mark.
            (writer.dir / entry["file"]).unlink()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ok = source.finalize_parquet(event)
            self.assertFalse(ok)
            self.assertTrue(p100.exists(), "raw parquet deleted without verified non-empty shard")
            idx = json.loads(writer.index_path.read_text())
            self.assertNotIn(p100.name, idx.get("completed_parquets", []))
            self.assertIn("not fully committed", buf.getvalue())

    def test_auto_download_prefetch_window_bounds_raw_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_finevideo"
            cache_dir = root / "cache"
            raw_dir.mkdir(parents=True)
            writer = prod.ShardWriter(cache_dir, "finevideo", clips_per_shard=16)
            downloaded = []
            max_raw_seen = 0

            def fake_download(raw_dir_arg: Path, idx: int) -> Path:
                nonlocal max_raw_seen
                p = Path(raw_dir_arg) / prod._finevideo_parquet_filename(idx)
                make_finevideo_parquet(p, rows=1)
                downloaded.append(idx)
                n_raw = len(prod._list_raw_finevideo_parquets(Path(raw_dir_arg)))
                max_raw_seen = max(max_raw_seen, n_raw)
                return p

            source = prod.FineVideoRollingSource(
                raw_dir, tok=None, num_ticks=20, windows_per_video=1,
                writer=writer, auto_download=True, shard_range="100:105",
                prefetch_window=2, delete_raw=True, download_fn=fake_download,
            )
            events = run_rolling(source, writer)
            self.assertEqual(len(events), 5)
            self.assertTrue(all(ok for _ev, ok in events))
            self.assertEqual(downloaded, [100, 101, 102, 103, 104])
            self.assertLessEqual(max_raw_seen, 2)
            self.assertEqual(prod._list_raw_finevideo_parquets(raw_dir), [])
            idx = json.loads(writer.index_path.read_text())
            self.assertEqual(len(idx.get("completed_parquets", [])), 5)

    def test_wave1_flags_backwards_compatible_and_default_iter(self):
        old_argv = sys.argv
        try:
            sys.argv = ["produce_v12_cache_a4000.py"]
            a = prod.parse_args()
            self.assertFalse(a.finevideo_auto_download)
            self.assertFalse(a.delete_raw_after_extract)
            self.assertEqual(a.finevideo_prefetch_window, 10)
            self.assertEqual(a.finevideo_shard_range, "")
            self.assertEqual(a.datasets, "finevideo,realtalk,multidialog,stress17k")
            self.assertEqual(a.clips_per_shard_va, 128)
            self.assertEqual(a.finevideo_windows_per_video, 4)

            sys.argv = [
                "produce_v12_cache_a4000.py", "--cache-dir", "x",
                "--datasets", "finevideo", "--num-ticks", "20",
                "--finevideo-windows-per-video", "2", "--no-val",
                "--max-clips-per-dataset", "8",
            ]
            b = prod.parse_args()
            self.assertFalse(b.finevideo_auto_download)
            self.assertFalse(b.delete_raw_after_extract)
            self.assertEqual(b.datasets, "finevideo")
            self.assertEqual(b.finevideo_windows_per_video, 2)
            self.assertEqual(b.max_clips_per_dataset, 8)
        finally:
            sys.argv = old_argv

        self.assertEqual(prod._parse_finevideo_shard_range("100:400")[:2], [100, 101])
        self.assertEqual(len(prod._parse_finevideo_shard_range("100:400")), 300)
        self.assertEqual(len(prod._parse_finevideo_shard_range("")), 1357)

        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td) / "raw"
            raw_dir.mkdir()
            make_finevideo_parquet(raw_dir / "train-00003-of-01357.parquet", rows=2)
            writer = prod.ShardWriter(Path(td) / "cache", "finevideo", clips_per_shard=16)
            tasks = list(prod.iter_finevideo_tasks(
                raw_dir, tok=None, num_ticks=20, windows_per_video=2,
                completed_fn=writer.is_done, max_clips=0,
            ))
            self.assertEqual(len(tasks), 4)
            self.assertTrue(all(t["kind"] == "finevideo" for t in tasks))


if __name__ == "__main__":
    unittest.main(verbosity=2)
