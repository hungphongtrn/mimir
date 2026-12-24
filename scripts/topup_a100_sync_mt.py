"""Sync [4V, 4A, 1W] top-up into data/features_a100_mt/ (resumable, 0% val overlap, disk-capped).

Steps:
  1. Add 60 held-out LibriSpeech 'validation' utterances into val_mt.pt (if missing),
     preserving the existing 50 Shofo + 25 FineVideo + 120 FineWeb-Edu val clips untouched.
  2. Extract Shofo train rows[600:4200] + rows[5400:5500] (strictly excluding BOTH
     v6_mt val rows[4200:5400] AND rows[5500:] already in shofo_mt_shard_00..01.pt!)
     -> shofo_mt_shard_02..XX.pt
  3. Extract FineVideo train (skipping first 600 streamed rows used for val)
     -> finevideo_mt_shard_00..XX.pt (until target hours or --max-dir-gb cap).
  4. Recompute stats_mt.pt + manifest.json across ALL shards and strictly assert
     train_ids & val_ids == set().
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import queue
import random
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import get_token, hf_hub_download, hf_hub_url
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_a100_multitoken import (
    compute_and_save_stats,
    dir_size_gb,
    load_manifest,
    make_mt_record,
    save_manifest,
)
from extract_features_v3 import decode_mp4_va, encode_bpe_list, fetch_bytes, parse_ts, parse_vtt_to_ticks
from extract_v6_multitoken import encode_audio_1_and_4, encode_vision_1_and_4
from mimir.encoders import encode_text_ticks, load_unimodal_encoders


def topup_librispeech_val(bundle, out_dir: Path, manifest: dict) -> Set[str]:
    val_path = out_dir / "val_mt.pt"
    val_recs: List[dict] = torch.load(val_path, map_location="cpu", weights_only=False)
    has_ls = sum(1 for r in val_recs if r.get("source") == "librispeech")
    if has_ls >= 60:
        print(f"[SKIP] val_mt.pt already has {has_ls} LibriSpeech val clips")
    else:
        print(f"\n=== Adding 60 LibriSpeech 'validation' clips to val_mt.pt (currently {has_ls}) ===")
        ds_ls = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
        ds_ls = ds_ls.cast_column("audio", Audio(decode=False))
        added = 0
        for row in ds_ls:
            if has_ls + added >= 60:
                break
            raw = row["audio"]["bytes"]
            wav, sr = sf.read(io.BytesIO(raw))
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            wav = wav.astype(np.float32)
            T = int((len(wav) / sr) // 0.5)
            if T < 6 or T > 48:
                continue
            words = (row.get("text") or "").strip().lower().split()
            if len(words) < 4:
                continue
            tick_texts = [""] * T
            for wi, w in enumerate(words):
                ti = min(T - 1, int(wi / max(1, len(words)) * T))
                tick_texts[ti] = (tick_texts[ti] + " " + w).strip()
            _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            val_recs.append(make_mt_record("librispeech", f"ls_val_{has_ls+added:03d}", True, T, None, a_sub4, w_feat, ht, tick_texts, bpe))
            added += 1
        torch.save(val_recs, val_path)
        for s in manifest["shards"]:
            if s["name"] == "val_mt.pt":
                s["n_clips"] = len(val_recs)
                s["hours"] = round(sum(r["num_ticks"] for r in val_recs) * 0.5 / 3600, 2)
        save_manifest(out_dir, manifest)
        print(f"  Added {added} LibriSpeech val clips -> val_mt.pt now {len(val_recs)} clips ({val_path.stat().st_size/1e6:.1f} MB)")

    return {r["clip_id"] for r in val_recs}


def topup_shofo_train(bundle, out_dir: Path, manifest: dict, headers: dict, val_ids: Set[str], max_dir_gb: float, clips_per_shard: int = 1000):
    done_topup = [s for s in manifest["shards"] if s["source"] == "shofo" and s.get("pool_tag") == "topup_600_5500"]
    consumed_so_far = sum(s.get("cursor_consumed", 0) for s in done_topup)

    repo = "Shofo/shofo-talking-head-en"
    meta_p = hf_hub_download(repo, "metadata.parquet", repo_type="dataset")
    tbl = pq.read_table(meta_p, columns=["file_name", "duration_ms", "has_audio", "language", "has_music", "transcript"])
    rows = []
    for i in range(tbl.num_rows):
        if tbl["has_audio"][i].as_py() and tbl["language"][i].as_py() == "en" and not tbl["has_music"][i].as_py():
            tr = tbl["transcript"][i].as_py() or ""
            dms = tbl["duration_ms"][i].as_py() or 0
            if "-->" in tr and 8000 <= dms <= 65000:
                rows.append((tbl["file_name"][i].as_py(), tr, dms))
    random.Random(42).shuffle(rows)

    # STRICT DISJOINTNESS:
    #   - rows[4200:5400] contains 100% of v6_mt val (now in val_mt.pt)
    #   - rows[5500:] already extracted into shofo_mt_shard_00..01.pt
    pool_rows = rows[600:4200] + rows[5400:5500]
    next_shard_idx = len([s for s in manifest["shards"] if s["source"] == "shofo"])
    cursor = consumed_so_far
    print(f"\n=== Shofo Top-Up (pool={len(pool_rows)}, start={cursor}, next_shard={next_shard_idx:02d}, excluding val rows[4200:5400] & rows[5500:]) ===")

    while cursor < len(pool_rows):
        cur_gb = dir_size_gb(out_dir)
        if cur_gb >= max_dir_gb:
            print(f"[STOP] Directory reached safety cap {cur_gb:.2f} GB >= {max_dir_gb:.2f} GB")
            return
        recs = []
        t0 = time.time()
        c0 = cursor
        target_n = min(clips_per_shard, len(pool_rows) - cursor)
        pbar = tqdm(total=target_n, desc=f"Shofo-MT-s{next_shard_idx:02d}")

        # 6-worker background download + PyAV decode prefetch pipeline -> bounded Queue(maxsize=16)
        dec_q: queue.Queue = queue.Queue(maxsize=16)
        row_q: queue.Queue = queue.Queue(maxsize=48)
        stop_ev = threading.Event()
        n_workers = 6
        consumed_lock = threading.Lock()
        consumed_counter = [0]

        def _producer():
            nonlocal cursor
            while not stop_ev.is_set() and cursor < len(pool_rows):
                r = pool_rows[cursor]
                cursor += 1
                with consumed_lock:
                    consumed_counter[0] += 1
                while not stop_ev.is_set():
                    try:
                        row_q.put(r, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            for _ in range(n_workers):
                while True:
                    try:
                        row_q.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            return

        def _worker():
            while not stop_ev.is_set():
                try:
                    item = row_q.get(timeout=0.3)
                except queue.Empty:
                    continue
                if item is None:
                    break
                fn, vtt, _ = item
                b = fetch_bytes(hf_hub_url(repo, fn, repo_type="dataset"), headers, 25)
                if not b:
                    continue
                dec = decode_mp4_va(b, max_ticks=48, need_audio=True, min_ticks=12)
                if dec is None:
                    continue
                frames, wav, T = dec
                tick_texts = parse_vtt_to_ticks(vtt, T, tick_sec=0.5)
                if sum(1 for s in tick_texts if s.strip()) < 4:
                    continue
                while not stop_ev.is_set():
                    try:
                        dec_q.put((frames, wav, tick_texts, T), timeout=0.2)
                        break
                    except queue.Full:
                        continue

        prod_t = threading.Thread(target=_producer, daemon=True)
        work_ts = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
        prod_t.start()
        for wt in work_ts:
            wt.start()

        while len(recs) < target_n:
            try:
                item = dec_q.get(timeout=1.0)
            except queue.Empty:
                if not any(wt.is_alive() for wt in work_ts) and dec_q.empty():
                    break
                continue
            frames, wav, tick_texts, T = item
            cid = f"sh_tu_{next_shard_idx:02d}_{len(recs):04d}"
            assert cid not in val_ids
            _, v_2x2 = encode_vision_1_and_4(bundle, frames)
            _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            recs.append(make_mt_record("shofo", cid, False, T, v_2x2, a_sub4, w_feat, ht, tick_texts, bpe))
            pbar.update(1)

        stop_ev.set()
        for wt in work_ts:
            wt.join(timeout=1.0)
        pbar.close()
        if not recs:
            break
        elapsed = time.time() - t0
        sh_name = f"shofo_mt_shard_{next_shard_idx:02d}.pt"
        sh_hrs = round(sum(r["num_ticks"] for r in recs) * 0.5 / 3600, 2)
        torch.save(recs, out_dir / sh_name)
        manifest["shards"].append({
            "name": sh_name, "source": "shofo", "pool_tag": "topup_600_5500",
            "n_clips": len(recs), "hours": sh_hrs, "cursor_consumed": cursor - c0,
        })
        manifest["total_hours_est"]["shofo"] = round(sum(s["hours"] for s in manifest["shards"] if s["source"] == "shofo"), 2)
        save_manifest(out_dir, manifest)
        print(f"  Saved {sh_name}: {len(recs)} clips ({len(recs)/max(elapsed,1):.2f} clips/s), {sh_hrs:.2f}h, {(out_dir/sh_name).stat().st_size/1e6:.1f} MB, {elapsed:.0f}s (dir={dir_size_gb(out_dir):.2f} GB)")
        next_shard_idx += 1


def topup_finevideo_train(bundle, out_dir: Path, manifest: dict, val_ids: Set[str], target_hours: float, max_dir_gb: float, clips_per_shard: int = 800):
    done_fv = [s for s in manifest["shards"] if s["source"] == "finevideo"]
    done_hours = sum(s["hours"] for s in done_fv)
    if done_hours >= target_hours:
        print(f"[SKIP] FineVideo already at {done_hours:.1f}h >= {target_hours:.1f}h")
        return

    skip_n = 600 + sum(s.get("cursor_consumed", 0) for s in done_fv)
    shard_idx = len(done_fv)
    ds_fv = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True)
    it = iter(ds_fv)
    print(f"\n=== FineVideo MT Train Shards (done={done_hours:.1f}h / {target_hours:.1f}h, skipping first {skip_n} rows) ===")
    for _ in range(skip_n):
        next(it, None)

    while done_hours < target_hours:
        if dir_size_gb(out_dir) >= max_dir_gb:
            print(f"[STOP] Directory reached safety cap {dir_size_gb(out_dir):.2f} GB >= {max_dir_gb:.2f} GB")
            return
        recs, consumed = [], 0
        t0 = time.time()
        pbar = tqdm(total=clips_per_shard, desc=f"FineVid-MT-s{shard_idx:02d}")

        # 1 stream producer + 6 parallel PyAV decode workers -> bounded Queue(maxsize=16)
        raw_q: queue.Queue = queue.Queue(maxsize=16)
        dec_q: queue.Queue = queue.Queue(maxsize=16)
        stop_ev = threading.Event()
        n_workers = 6
        c_lock = threading.Lock()

        def _fv_prod():
            nonlocal consumed
            for row in it:
                if stop_ev.is_set():
                    break
                with c_lock:
                    consumed += 1
                b = row.get("mp4")
                meta = row.get("json") or {}
                if not b or not meta:
                    continue
                while not stop_ev.is_set():
                    try:
                        raw_q.put((b, meta), timeout=0.2)
                        break
                    except queue.Full:
                        continue
            for _ in range(n_workers):
                while not stop_ev.is_set():
                    try:
                        raw_q.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue

        def _fv_work():
            while not stop_ev.is_set():
                try:
                    item = raw_q.get(timeout=0.3)
                except queue.Empty:
                    continue
                if item is None:
                    break
                b, meta = item
                dec = decode_mp4_va(b, max_ticks=48, need_audio=True, min_ticks=12)
                if dec is None:
                    continue
                frames, wav, T = dec
                utt_list = []
                for seg in (meta.get("timecoded_text_to_speech") or meta.get("transcript") or []):
                    if isinstance(seg, dict):
                        utt_list.append((parse_ts(seg.get("start", 0)), parse_ts(seg.get("end", 0)), str(seg.get("text", ""))))
                tick_texts = [""] * T
                for st, en, txt in utt_list:
                    ti = max(0, min(T - 1, int(st // 0.5)))
                    tick_texts[ti] = (tick_texts[ti] + " " + txt.strip()).strip()
                while not stop_ev.is_set():
                    try:
                        dec_q.put((frames, wav, tick_texts, T), timeout=0.2)
                        break
                    except queue.Full:
                        continue

        prod_t = threading.Thread(target=_fv_prod, daemon=True)
        work_ts = [threading.Thread(target=_fv_work, daemon=True) for _ in range(n_workers)]
        prod_t.start()
        for wt in work_ts:
            wt.start()

        while len(recs) < clips_per_shard:
            try:
                item = dec_q.get(timeout=1.0)
            except queue.Empty:
                if not prod_t.is_alive() and not any(wt.is_alive() for wt in work_ts) and dec_q.empty():
                    break
                continue
            frames, wav, tick_texts, T = item
            _, v_2x2 = encode_vision_1_and_4(bundle, frames)
            _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            cid = f"fv_tr_{shard_idx:02d}_{len(recs):04d}"
            assert cid not in val_ids
            recs.append(make_mt_record("finevideo", cid, False, T, v_2x2, a_sub4, w_feat, ht, tick_texts, bpe))
            pbar.update(1)

        stop_ev.set()
        for wt in work_ts:
            wt.join(timeout=1.0)
        pbar.close()
        if not recs:
            break
        elapsed = time.time() - t0
        sh_name = f"finevideo_mt_shard_{shard_idx:02d}.pt"
        sh_hrs = round(sum(r["num_ticks"] for r in recs) * 0.5 / 3600, 2)
        torch.save(recs, out_dir / sh_name)
        manifest["shards"].append({
            "name": sh_name, "source": "finevideo", "n_clips": len(recs),
            "hours": sh_hrs, "cursor_consumed": consumed,
        })
        done_hours += sh_hrs
        manifest["total_hours_est"]["finevideo"] = round(done_hours, 2)
        save_manifest(out_dir, manifest)
        print(f"  Saved {sh_name}: {len(recs)} clips ({len(recs)/max(elapsed,1):.2f} clips/s), {sh_hrs:.2f}h, {(out_dir/sh_name).stat().st_size/1e6:.1f} MB, {elapsed:.0f}s (dir={dir_size_gb(out_dir):.2f} GB)")
        shard_idx += 1


def verify_disjoint_and_recompute_stats(out_dir: Path, manifest: dict):
    val_recs = torch.load(out_dir / "val_mt.pt", map_location="cpu", weights_only=False)
    val_ids = {r["clip_id"] for r in val_recs}
    train_ids: Set[str] = set()
    for sh in manifest["shards"]:
        if sh["name"] == "val_mt.pt":
            continue
        p = out_dir / sh["name"]
        if p.exists():
            recs = torch.load(p, map_location="cpu", weights_only=False)
            for r in recs:
                train_ids.add(r["clip_id"])
    overlap = val_ids & train_ids
    assert len(overlap) == 0, f"FATAL: train/val overlap detected: {len(overlap)} clips!"
    print(f"\n[OK] Verified 0% overlap: |val|={len(val_ids)}, |train|={len(train_ids)}, |val ∩ train|=0")
    manifest["stats_computed"] = False
    compute_and_save_stats(out_dir, manifest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="data/features_a100_mt")
    ap.add_argument("--finevideo-hours", type=float, default=30.0)
    ap.add_argument("--max-dir-gb", type=float, default=14.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    manifest = load_manifest(out_dir)
    tok = get_token()
    headers = {"User-Agent": "mimir-a100-topup/0.1", "Authorization": f"Bearer {tok}"} if tok else {"User-Agent": "mimir-a100-topup/0.1"}

    bundle = load_unimodal_encoders(device="cuda")
    val_ids = topup_librispeech_val(bundle, out_dir, manifest)
    topup_shofo_train(bundle, out_dir, manifest, headers, val_ids, args.max_dir_gb)
    topup_finevideo_train(bundle, out_dir, manifest, val_ids, args.finevideo_hours, args.max_dir_gb)
    verify_disjoint_and_recompute_stats(out_dir, manifest)
    print(f"\nTOP-UP DONE! Total dir size: {dir_size_gb(out_dir):.2f} GB | Hours: {manifest['total_hours_est']}")


if __name__ == "__main__":
    main()
