#!/usr/bin/env python3
"""Fast CPU unit tests for --fast-a4000 and threaded decode prefetch."""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import types
import unittest
from unittest import mock

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import produce_v12_cache_a4000 as prod  # noqa: E402


class FakeWriter:
    def __init__(self, dataset: str = "fake"):
        self.dataset = dataset
        self.pending = []
        self.shards = []
        self.skipped = set()
        self.skipped_dirty = False
        self.encoded = []
        self._done = set()
        self.flush_calls = 0

    def is_done(self, clip_id):
        return clip_id in self._done

    def mark_skipped(self, clip_id, reason=""):
        self.skipped.add(clip_id)
        self._done.add(clip_id)
        self.skipped_dirty = True

    def add_clip(self, rec):
        self.pending.append(rec)
        self.encoded.append(rec["clip_id"])
        self._done.add(rec["clip_id"])
        return None

    def flush(self):
        self.flush_calls += 1
        self.pending.clear()
        return None

    def persist_index(self):
        self.skipped_dirty = False


class FakeStats:
    def __init__(self, dataset: str = "fake"):
        self.skipped = {dataset: 0}
        self.clips_encoded = {dataset: 0}
        self.shards = {dataset: 0}
        self.bytes = {dataset: 0}
        self.last_log = 0.0

    def format_rate(self):
        return "fake-rate"


class FakeEncoder:
    def encode_vision(self, frame_tensors):
        return [None] * len(frame_tensors)

    def encode_audio(self, wavs, ticks_list):
        return [None] * len(ticks_list)


def fake_decoded(task: dict) -> dict:
    return {
        "clip_id": task["clip_id"],
        "source": "fake",
        "video_id": None,
        "frames": None,
        "wav": None,
        "has_vision": False,
        "has_audio": False,
        "drop_a": True,
        "num_ticks": int(task.get("num_ticks", 20)),
        "tick_text": [],
        "transcript": "",
    }


class TestFastA4000Args(unittest.TestCase):
    def _parse(self, argv):
        old_argv = sys.argv
        try:
            sys.argv = ["produce_v12_cache_a4000.py"] + list(argv)
            return prod.parse_args()
        finally:
            sys.argv = old_argv

    def test_defaults_unchanged_without_fast_flag(self):
        a = self._parse([])
        self.assertFalse(a.fast_a4000)
        self.assertEqual(a.frame_batch, 16)
        self.assertEqual(a.encode_batch_va, 4)
        self.assertEqual(a.encode_batch_audio, 16)
        self.assertEqual(a.audio_batch, 4)
        self.assertEqual(a.decode_workers, 0)
        self.assertEqual(a.decode_prefetch, 0)

    def test_fast_preset_values(self):
        a = self._parse(["--fast-a4000"])
        self.assertTrue(a.fast_a4000)
        self.assertEqual(a.frame_batch, 128)
        self.assertEqual(a.encode_batch_va, 16)
        self.assertEqual(a.encode_batch_audio, 32)
        self.assertEqual(a.audio_batch, 32)
        self.assertEqual(a.decode_workers, 4)
        self.assertEqual(a.decode_prefetch, 8)

    def test_explicit_overrides_win_over_fast_preset(self):
        a = self._parse(["--fast-a4000", "--frame-batch", "64"])
        self.assertEqual(a.frame_batch, 64)
        self.assertEqual(a.encode_batch_va, 16)
        b = self._parse([
            "--fast-a4000", "--encode-batch-va", "2", "--encode-batch-audio", "8",
            "--audio-batch", "5", "--decode-workers", "2", "--decode-prefetch", "3",
        ])
        self.assertEqual(b.encode_batch_va, 2)
        self.assertEqual(b.encode_batch_audio, 8)
        self.assertEqual(b.audio_batch, 5)
        self.assertEqual(b.decode_workers, 2)
        self.assertEqual(b.decode_prefetch, 3)


class TestOrderedDecodePrefetcher(unittest.TestCase):
    def test_preserves_order_and_reports_exceptions(self):
        n = 6
        tasks = [{"clip_id": f"c{i}", "kind": "fake", "i": i} for i in range(n)]
        gate = threading.Event()
        started = []
        started_lock = threading.Lock()

        def decode(task):
            i = task["i"]
            with started_lock:
                started.append(i)
            if i == 0:
                # Force later decodes to finish before the first one.
                self.assertTrue(gate.wait(timeout=5.0), "worker gate timed out")
            if i == 3:
                gate.set()
            if i == 2:
                raise ValueError("boom")
            return {"clip_id": task["clip_id"], "i": i}

        prefetch = prod.OrderedDecodePrefetcher(
            (t for t in tasks), decode, max_workers=4, max_prefetch=4,
        )
        try:
            out = []
            while True:
                try:
                    kind, task, payload = prefetch.next_item()
                except StopIteration:
                    break
                if kind == "error":
                    out.append((kind, task["clip_id"], str(payload)))
                else:
                    out.append((kind, task["clip_id"], payload["i"]))
            self.assertEqual(
                [(k, cid) for k, cid, _ in out],
                [("error", "c2") if i == 2 else ("clip", f"c{i}") for i in range(n)],
            )
            self.assertEqual(out[2][2], "boom")
            self.assertEqual([v for _, _, v in out if isinstance(v, int)], [0, 1, 3, 4, 5])
        finally:
            prefetch.close(cancel=True)

    def test_does_not_prefetch_past_parquet_done_event(self):
        timeline = []
        decode_calls = []

        def fake_gen():
            for cid in ("c0", "c1"):
                timeline.append(("yield", cid))
                yield {"clip_id": cid, "kind": "fake"}
            timeline.append(("yield", "event"))
            yield {"_event": "finevideo_parquet_done", "name": "train-00000-of-01357.parquet"}
            for cid in ("c2", "c3"):
                timeline.append(("yield", cid))
                yield {"clip_id": cid, "kind": "fake"}

        def decode(task):
            decode_calls.append(task["clip_id"])
            return fake_decoded(task)

        prefetch = prod.OrderedDecodePrefetcher(
            fake_gen(), decode, max_workers=2, max_prefetch=8,
        )
        try:
            k0, t0, d0 = prefetch.next_item()
            k1, t1, d1 = prefetch.next_item()
            self.assertEqual((k0, t0["clip_id"]), ("clip", "c0"))
            self.assertEqual((k1, t1["clip_id"]), ("clip", "c1"))
            self.assertEqual(d0["clip_id"], "c0")
            self.assertEqual(d1["clip_id"], "c1")

            ke, te, pe = prefetch.next_item()
            self.assertEqual(ke, "event")
            self.assertEqual(te["_event"], "finevideo_parquet_done")
            self.assertIsNone(pe)
            # The consumer has not yet processed the event: nothing after it
            # may have been fetched or decoded.
            self.assertEqual(sorted(decode_calls), ["c0", "c1"])
            self.assertNotIn(("yield", "c2"), timeline)
            self.assertNotIn(("yield", "c3"), timeline)

            # Next call happens after event consumption and may advance.
            k2, t2, _ = prefetch.next_item()
            k3, t3, _ = prefetch.next_item()
            self.assertEqual((k2, t2["clip_id"]), ("clip", "c2"))
            self.assertEqual((k3, t3["clip_id"]), ("clip", "c3"))
            with self.assertRaises(StopIteration):
                prefetch.next_item()
        finally:
            prefetch.close(cancel=True)

    def test_sequential_fallback_without_prefetch(self):
        tasks = [{"clip_id": f"s{i}", "kind": "fake", "i": i} for i in range(3)]
        decoded = []

        def decode(task):
            decoded.append(task["clip_id"])
            if task["i"] == 1:
                raise RuntimeError("bad")
            return fake_decoded(task)

        prefetch = prod.OrderedDecodePrefetcher(
            (t for t in tasks), decode, max_workers=1, max_prefetch=0,
        )
        try:
            kinds = [prefetch.next_item()[0] for _ in range(3)]
            self.assertEqual(kinds, ["clip", "error", "clip"])
            self.assertEqual(decoded, ["s0", "s1", "s2"])
        finally:
            prefetch.close()


class TestRunTurnPrefetch(unittest.TestCase):
    def _run(self, st, writer, stats, args, decode_fn, budget=100):
        encoder = FakeEncoder()
        device = prod.torch.device("cpu")
        buf = io.StringIO()
        with mock.patch.object(prod, "_decode_task", side_effect=decode_fn):
            with contextlib.redirect_stdout(buf):
                prod._run_turn(st, budget, None, encoder, stats, device, args, {})
        return buf.getvalue()

    def test_exceptions_marked_skipped_and_stats_preserved(self):
        tasks = [{"clip_id": f"c{i}", "kind": "fake"} for i in range(4)]

        def decode(task, tok, num_ticks, ctx):
            if task["clip_id"] == "c1":
                raise ValueError("boom")
            return fake_decoded(task)

        writer = FakeWriter()
        stats = FakeStats()
        args = types.SimpleNamespace(
            num_ticks=20, max_clips_per_dataset=0, decode_workers=3, decode_prefetch=6,
        )
        st = {
            "name": "fake", "writer": writer, "gen": (t for t in tasks),
            "exhausted": False, "attempted": 0, "encode_batch": 2, "chunk": 10,
        }
        out = self._run(st, writer, stats, args, decode)
        self.assertIn("[produce] WARNING: decode failed for c1: boom", out)
        self.assertEqual(writer.encoded, ["c0", "c2", "c3"])
        self.assertEqual(writer.skipped, {"c1"})
        self.assertEqual(stats.skipped["fake"], 1)
        self.assertTrue(st["exhausted"])
        self.assertNotIn("prefetcher", st)

    def test_event_processed_before_tasks_after_event_decode(self):
        decoded_ids = []
        finalized = []

        def fake_gen():
            for cid in ("c0", "c1"):
                yield {"clip_id": cid, "kind": "fake"}
            yield {"_event": "finevideo_parquet_done", "name": "p100"}
            for cid in ("c2", "c3"):
                yield {"clip_id": cid, "kind": "fake"}

        def decode(task, tok, num_ticks, ctx):
            decoded_ids.append(task["clip_id"])
            return fake_decoded(task)

        writer = FakeWriter()
        stats = FakeStats()

        def finalize(event):
            finalized.append({
                "event": event,
                "decoded": list(decoded_ids),
                "encoded": list(writer.encoded),
            })
            return True

        args = types.SimpleNamespace(
            num_ticks=20, max_clips_per_dataset=0, decode_workers=2, decode_prefetch=8,
        )
        st = {
            "name": "fake", "writer": writer, "gen": fake_gen(),
            "exhausted": False, "attempted": 0, "encode_batch": 16, "chunk": 10,
            "finalize_parquet": finalize,
        }
        self._run(st, writer, stats, args, decode)
        self.assertEqual(len(finalized), 1)
        snap = finalized[0]
        self.assertTrue(snap["event"].get("_finalized_ok"))
        self.assertEqual(snap["encoded"], ["c0", "c1"])
        self.assertEqual(set(snap["decoded"]), {"c0", "c1"})
        self.assertNotIn("c2", snap["decoded"])
        self.assertEqual(writer.encoded, ["c0", "c1", "c2", "c3"])
        self.assertTrue(st["exhausted"])
        self.assertNotIn("prefetcher", st)

    def test_max_clips_cap_still_bounds_decode_calls(self):
        tasks = [{"clip_id": f"m{i}", "kind": "fake"} for i in range(10)]
        decode_calls = []

        def decode(task, tok, num_ticks, ctx):
            decode_calls.append(task["clip_id"])
            return fake_decoded(task)

        writer = FakeWriter()
        stats = FakeStats()
        args = types.SimpleNamespace(
            num_ticks=20, max_clips_per_dataset=3, decode_workers=4, decode_prefetch=8,
        )
        st = {
            "name": "fake", "writer": writer, "gen": (t for t in tasks),
            "exhausted": False, "attempted": 0, "encode_batch": 2, "chunk": 10,
        }
        self._run(st, writer, stats, args, decode)
        self.assertEqual(writer.encoded, ["m0", "m1", "m2"])
        self.assertLessEqual(len(decode_calls), 3)
        self.assertTrue(st["exhausted"])
        self.assertNotIn("prefetcher", st)


if __name__ == "__main__":
    unittest.main(verbosity=2)
