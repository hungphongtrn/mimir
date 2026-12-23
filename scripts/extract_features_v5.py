"""Mimir v5 high-speed disjoint data scale-up extractor (target ~124h total, ~4 GB disk).

STRICT VAL HYGIENE:
  - Reuses EXACT held-out val splits from data/features_v3/ (zero re-extraction).
  - Shofo new train clips strictly exclude the first 600 rows of Random(42).shuffle(rows)
    (which contains 100% of v3 Shofo train+val clips).
  - FineVideo new train clips skip the first 600 streamed rows (covers all 180 v3 clips).
  - LibriSpeech new train clips come strictly from `train.360` (disjoint from v3 `train.100`).
  - FineWeb-Edu is a brand-new real-world text source (6,000 train + 120 held-out val).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
import time
from pathlib import Path
from typing import List

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import get_token, hf_hub_download, hf_hub_url
from tqdm import tqdm

from extract_features_v3 import (
    decode_mp4_va,
    encode_bpe_list,
    fetch_bytes,
    make_record,
    parse_ts,
    parse_vtt_to_ticks,
)
from mimir.encoders import (
    encode_audio_ticks,
    encode_text_ticks,
    encode_vision_frames,
    load_unimodal_encoders,
)


def extract_fineweb_edu(bundle, out_path: Path, target_tr: int = 6000, target_va: int = 120, seed: int = 99):
    print(f"\n=== Extracting FineWeb-Edu (W-only, {target_tr} tr + {target_va} val) ===")
    t0 = time.time()
    rng = random.Random(seed)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    recs = []
    target_tot = target_tr + target_va
    pbar = tqdm(total=target_tot, desc="FineWeb-Edu")
    for row in ds:
        if len(recs) >= target_tot:
            break
        txt = (row.get("text") or "").strip()
        words = txt.split()
        if len(words) < 32:
            continue
        tick_texts = []
        pos = 0
        while pos < len(words) and len(tick_texts) < 64:
            k = rng.randint(2, 4)
            tick_texts.append(" ".join(words[pos : pos + k]))
            pos += k
        T = len(tick_texts)
        w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
        bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
        is_val = len(recs) < target_va
        recs.append(make_record("fineweb_edu", f"fw_{len(recs):05d}", is_val, T, None, None, w_feat, ht, tick_texts, bpe))
        pbar.update(1)
    pbar.close()
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} FineWeb-Edu docs in {time.time()-t0:.1f}s -> {out_path}")


def extract_librispeech_360(bundle, out_path: Path, target: int = 8000):
    print(f"\n=== Extracting LibriSpeech train.360 (A+W, disjoint from v3 train.100, target={target}) ===")
    t0 = time.time()
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.360", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    recs = []
    pbar = tqdm(total=target, desc="LibriSpeech-360")
    for row in ds:
        if len(recs) >= target:
            break
        try:
            raw = row["audio"]["bytes"]
            wav, sr = sf.read(io.BytesIO(raw))
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            wav = wav.astype(np.float32)
            T = int((len(wav) / sr) // 0.5)
            if T < 6 or T > 44:
                continue
            words = (row.get("text") or "").strip().lower().split()
            if len(words) < 4:
                continue
            tick_words: List[List[str]] = [[] for _ in range(T)]
            for wi, w in enumerate(words):
                t = min(max(int((wi + 0.5) / len(words) * T), 0), T - 1)
                tick_words[t].append(w)
            tick_texts = [" ".join(ws) for ws in tick_words]
            a_feat = encode_audio_ticks(bundle, wav, T, tick_sec=0.5, sr=sr)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            recs.append(make_record("librispeech", f"ls360_{len(recs):05d}", False, T, None, a_feat, w_feat, ht, tick_texts, bpe))
            pbar.update(1)
        except Exception:
            continue
    pbar.close()
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} LibriSpeech-360 utterances in {time.time()-t0:.1f}s -> {out_path}")


def extract_shofo_new(bundle, headers: dict, out_path: Path, target: int = 2400, skip_first: int = 600):
    print(f"\n=== Extracting NEW Shofo clips ([V, A, W], skip first {skip_first} of seed=42, target={target}) ===")
    t0 = time.time()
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
    # EXACT same seed=42 shuffle used in extract_features_v3.py!
    random.Random(42).shuffle(rows)
    # Mathematically disjoint from ALL v3 Shofo train+val clips (which came from rows[:448])!
    disjoint_rows = rows[skip_first:]
    print(f"  Total eligible={len(rows)}, strictly disjoint pool={len(disjoint_rows)}")

    recs = []
    pbar = tqdm(total=target, desc="Shofo-v5")
    with concurrent.futures.ThreadPoolExecutor(max_workers=18) as pool:
        it = iter(disjoint_rows)
        futs = {}
        for _ in range(36):
            r = next(it, None)
            if r:
                futs[pool.submit(fetch_bytes, hf_hub_url(repo, r[0], repo_type="dataset"), headers, 25)] = r
        while futs and len(recs) < target:
            done, _ = concurrent.futures.wait(futs.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                fn, vtt, _dms = futs.pop(fut)
                if len(recs) < target:
                    nr = next(it, None)
                    if nr:
                        futs[pool.submit(fetch_bytes, hf_hub_url(repo, nr[0], repo_type="dataset"), headers, 25)] = nr
                if len(recs) >= target:
                    continue
                b = fut.result()
                if not b:
                    continue
                dec = decode_mp4_va(b, max_ticks=64, need_audio=True, min_ticks=12)
                if dec is None:
                    continue
                frames, wav, T = dec
                tick_texts = parse_vtt_to_ticks(vtt, T, tick_sec=0.5)
                if sum(1 for s in tick_texts if s.strip()) < 4:
                    continue
                v_feat = encode_vision_frames(bundle, frames, batch_size=64)
                a_feat = encode_audio_ticks(bundle, wav, T)
                w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
                bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
                recs.append(make_record("shofo", f"sh5_{len(recs):05d}", False, T, v_feat, a_feat, w_feat, ht, tick_texts, bpe))
                pbar.update(1)
    pbar.close()
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} NEW Shofo clips in {time.time()-t0:.1f}s -> {out_path}")


def extract_finevideo_new(bundle, out_path: Path, target: int = 1200, skip_first: int = 600):
    print(f"\n=== Extracting NEW FineVideo clips ([V, A, W], skip={skip_first}, target={target}) ===")
    t0 = time.time()
    ds = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True).skip(skip_first)
    recs = []
    pbar = tqdm(total=target, desc="FineVideo-v5")
    for row in ds:
        if len(recs) >= target:
            break
        mp4_b = row.get("mp4")
        j = row.get("json") or {}
        if not mp4_b or len(mp4_b) > 25 * 1024 * 1024:
            continue
        segs = j.get("timecoded_text_to_speech") or []
        if not segs:
            continue
        dec = decode_mp4_va(mp4_b, max_ticks=60, need_audio=True, min_ticks=12)
        if dec is None:
            continue
        frames, wav, T = dec
        tick_words: List[List[str]] = [[] for _ in range(T)]
        for seg in segs:
            try:
                st = parse_ts(seg["start"])
                en = parse_ts(seg["end"])
                words = (seg.get("text") or "").strip().split()
                if not words or st >= T * 0.5:
                    continue
                dur = max(en - st, 0.2)
                for wi, w in enumerate(words):
                    mid = st + (wi + 0.5) / len(words) * dur
                    t = int(mid // 0.5)
                    if 0 <= t < T:
                        tick_words[t].append(w)
            except Exception:
                continue
        tick_texts = [" ".join(ws) for ws in tick_words]
        if sum(1 for s in tick_texts if s.strip()) < 4:
            continue
        v_feat = encode_vision_frames(bundle, frames, batch_size=64)
        a_feat = encode_audio_ticks(bundle, wav, T)
        w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
        bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
        recs.append(make_record("finevideo", f"fv5_{len(recs):05d}", False, T, v_feat, a_feat, w_feat, ht, tick_texts, bpe))
        pbar.update(1)
    pbar.close()
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} NEW FineVideo clips in {time.time()-t0:.1f}s -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=["fineweb_edu", "librispeech_360", "shofo_new", "finevideo_new"])
    parser.add_argument("--out_dir", type=str, default="data/features_v5")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = get_token()
    headers = {"User-Agent": "mimir-v5/0.1"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    bundle = load_unimodal_encoders(device="cuda")
    if "fineweb_edu" in args.sources:
        extract_fineweb_edu(bundle, out_dir / "fineweb_edu.pt", target_tr=6000, target_va=120)
    if "librispeech_360" in args.sources:
        extract_librispeech_360(bundle, out_dir / "librispeech_360.pt", target=8000)
    if "shofo_new" in args.sources:
        extract_shofo_new(bundle, headers, out_dir / "shofo_new.pt", target=2400, skip_first=600)
    if "finevideo_new" in args.sources:
        extract_finevideo_new(bundle, out_dir / "finevideo_new.pt", target=1200, skip_first=600)
    print("\nALL REQUESTED v5 NEW SHARDS EXTRACTED!")


if __name__ == "__main__":
    main()
