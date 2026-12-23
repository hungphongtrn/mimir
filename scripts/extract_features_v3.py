"""Mimir v3 vector-only feature extractor (zero unvalidated Whisper, zero raw files kept).

Extracts compact fp16 tick-level vectors (Δt = 0.5s, 2 Hz) from 6 verified sources:
  - [V, A, W] anchor:  shofo (SyncNet WEBVTT), finevideo (timecoded_text_to_speech)
  - [V, W] cooking:    qualcomm (39 long ego videos, manual timestamps; has_a=False!)
  - [V, A] physics:    epic-kitchens-100-clips (real kitchen mp4 with audio; has_w=False)
  - [A, W] speech:     librispeech_asr train.100 (clean FLAC + exact transcript; has_v=False)
  - [W]-only language: TinyStories (chunked 2-4 words/tick; has_v=False, has_a=False)

Purely unimodal frozen encoders:
  - Vision: facebook/dinov2-with-registers-base (CLS, 768-d)
  - Audio:  microsoft/wavlm-base-plus (0.5s mean-pooled, 768-d)
  - Text:   roberta-base (per-tick, 768-d, zero future leakage) + BPE token IDs
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, get_token, hf_hub_download, hf_hub_url
from PIL import Image
from tqdm import tqdm

from mimir.encoders import (
    AUDIO_SAMPLE_RATE,
    LATENT_DIM,
    encode_audio_ticks,
    encode_text_ticks,
    encode_vision_frames,
    load_unimodal_encoders,
)


def parse_ts(s: str) -> float:
    """Parse HH:MM:SS.mmm or MM:SS.mmm to float seconds."""
    s = s.strip().replace(",", ".")
    parts = s.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def parse_vtt_to_ticks(vtt: str, num_ticks: int, tick_sec: float = 0.5) -> List[str]:
    """Parse WEBVTT timestamped cues into per-tick word strings."""
    tick_words: List[List[str]] = [[] for _ in range(num_ticks)]
    blocks = re.split(r"\n\s*\n", vtt.strip())
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        ts_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if ts_idx is None:
            continue
        ts_line = lines[ts_idx]
        try:
            a_s, b_s = ts_line.split("-->")
            start = parse_ts(a_s.split()[0])
            end = parse_ts(b_s.split()[0])
        except Exception:
            continue
        txt = " ".join(lines[ts_idx + 1 :])
        txt = re.sub(r"<[^>]+>", "", txt).strip()
        words = txt.split()
        if not words:
            continue
        dur = max(end - start, 0.1)
        for wi, w in enumerate(words):
            mid = start + (wi + 0.5) / len(words) * dur
            t = int(mid // tick_sec)
            if 0 <= t < num_ticks:
                tick_words[t].append(w)
    return [" ".join(ws) for ws in tick_words]


def encode_bpe_list(tokenizer, tick_texts: List[str], max_bpe: int = 10) -> List[List[int]]:
    out: List[List[int]] = []
    for txt in tick_texts:
        s = txt.strip()
        if not s:
            out.append([])
        else:
            ids = tokenizer.encode(s, add_special_tokens=False)[:max_bpe]
            out.append(ids)
    return out


def fetch_bytes(url: str, headers: dict, timeout: int = 35) -> Optional[bytes]:
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


def decode_mp4_va(
    mp4_bytes: bytes,
    tick_sec: float = 0.5,
    max_ticks: int = 64,
    need_audio: bool = True,
    min_ticks: int = 3,
    start_sec: float = 0.0,
) -> Optional[Tuple[List[Image.Image], Optional[np.ndarray], int]]:
    try:
        c = av.open(io.BytesIO(mp4_bytes))
    except Exception:
        return None
    try:
        if not c.streams.video:
            return None
        has_a = len(c.streams.audio) > 0
        if need_audio and not has_a:
            return None
        dur = c.duration / av.time_base if c.duration else 0.0
        if dur <= start_sec + min_ticks * tick_sec:
            return None
        seg_dur = min(max_ticks * tick_sec, dur - start_sec)
        num_ticks = int(seg_dur // tick_sec)
        if num_ticks < min_ticks:
            return None
        seg_dur = num_ticks * tick_sec
        end_sec = start_sec + seg_dur

        target_times = [start_sec + (t + 0.5) * tick_sec for t in range(num_ticks)]
        frames: List[Optional[Image.Image]] = [None] * num_ticks
        resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_SAMPLE_RATE) if (need_audio and has_a) else None
        audio_chunks: List[np.ndarray] = []

        if start_sec > 0.5:
            try:
                c.seek(int(start_sec * av.time_base), any_frame=False, backward=True)
            except Exception:
                pass

        streams = [c.streams.video[0]] + ([c.streams.audio[0]] if (need_audio and has_a) else [])
        next_t = 0
        last_img: Optional[Image.Image] = None
        for pkt in c.demux(*streams):
            if pkt.stream.type == "video" and next_t < num_ticks:
                for fr in pkt.decode():
                    if fr.time is None:
                        continue
                    ft = float(fr.time)
                    if ft < start_sec - 0.2:
                        continue
                    img = fr.to_image().convert("RGB")
                    img.thumbnail((336, 336), Image.Resampling.BILINEAR)
                    last_img = img
                    while next_t < num_ticks and ft >= target_times[next_t] - 0.05:
                        frames[next_t] = img
                        next_t += 1
                    if next_t >= num_ticks and (not need_audio or ft > end_sec + 0.3):
                        break
            elif pkt.stream.type == "audio" and resampler is not None:
                for fr in pkt.decode():
                    if fr.time is None:
                        continue
                    ft = float(fr.time)
                    if ft + 0.5 < start_sec:
                        continue
                    if ft > end_sec + 0.3:
                        break
                    for r in resampler.resample(fr):
                        arr = r.to_ndarray()
                        audio_chunks.append((arr[0] if arr.ndim == 2 else arr).astype(np.float32))

        if last_img is None:
            return None
        cur = next((f for f in frames if f is not None), last_img)
        for i in range(num_ticks):
            if frames[i] is None:
                frames[i] = cur
            else:
                cur = frames[i]

        wav = None
        if need_audio:
            if not audio_chunks:
                return None
            wav = np.concatenate(audio_chunks, axis=0)
            target_len = int(round(seg_dur * AUDIO_SAMPLE_RATE))
            if len(wav) < int(0.75 * target_len):
                return None
            wav = np.pad(wav, (0, max(0, target_len - len(wav))))[:target_len]
        return frames, wav, num_ticks  # type: ignore[return-value]
    except Exception:
        return None
    finally:
        c.close()


def make_record(
    source: str,
    clip_id: str,
    is_val: bool,
    num_ticks: int,
    v_feat: Optional[torch.Tensor],
    a_feat: Optional[torch.Tensor],
    w_feat: Optional[torch.Tensor],
    has_text_tick: Optional[torch.Tensor],
    tick_texts: List[str],
    bpe_ids: List[List[int]],
) -> dict:
    has_v = v_feat is not None
    has_a = a_feat is not None
    has_w = w_feat is not None
    return {
        "source": source,
        "clip_id": clip_id,
        "is_val": is_val,
        "num_ticks": num_ticks,
        "has_v": has_v,
        "has_a": has_a,
        "has_w": has_w,
        "vision": v_feat.half() if v_feat is not None else torch.zeros(num_ticks, LATENT_DIM, dtype=torch.float16),
        "audio": a_feat.half() if a_feat is not None else torch.zeros(num_ticks, LATENT_DIM, dtype=torch.float16),
        "text": w_feat.half() if w_feat is not None else torch.zeros(num_ticks, LATENT_DIM, dtype=torch.float16),
        "has_text": has_text_tick.bool() if has_text_tick is not None else torch.zeros(num_ticks, dtype=torch.bool),
        "tick_texts": tick_texts,
        "bpe_ids": bpe_ids,
    }


def extract_tinystories(bundle, out_path: Path, target: int = 2400, seed: int = 42):
    print(f"\n=== Extracting TinyStories (W-only, target={target}) ===")
    t0 = time.time()
    rng = random.Random(seed)
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    recs = []
    for i, row in enumerate(tqdm(ds, total=target, desc="TinyStories")):
        if len(recs) >= target:
            break
        txt = (row.get("text") or "").strip()
        words = txt.split()
        if len(words) < 16:
            continue
        # Chunk at randomized 2-4 words per 0.5s tick (natural speaking rate!)
        tick_texts = []
        pos = 0
        while pos < len(words) and len(tick_texts) < 48:
            k = rng.randint(2, 4)
            tick_texts.append(" ".join(words[pos : pos + k]))
            pos += k
        T = len(tick_texts)
        w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
        bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
        is_val = (len(recs) % 20 == 0)  # 5% val
        recs.append(make_record("tinystories", f"ts_{len(recs):04d}", is_val, T, None, None, w_feat, ht, tick_texts, bpe))
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} TinyStories in {time.time()-t0:.1f}s -> {out_path}")


def extract_librispeech(bundle, out_path: Path, target: int = 1200, seed: int = 42):
    print(f"\n=== Extracting LibriSpeech train.100 (A+W, target={target}) ===")
    t0 = time.time()
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    recs = []
    for row in tqdm(ds, total=target, desc="LibriSpeech"):
        if len(recs) >= target:
            break
        try:
            raw = row["audio"]["bytes"]
            wav, sr = sf.read(io.BytesIO(raw))
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            wav = wav.astype(np.float32)
            dur = len(wav) / sr
            T = int(dur // 0.5)
            if T < 6 or T > 40:
                continue
            words = (row.get("text") or "").strip().lower().split()
            if len(words) < 4:
                continue
            # Linearly align exact transcript words across utterance duration
            tick_words: List[List[str]] = [[] for _ in range(T)]
            for wi, w in enumerate(words):
                t = int((wi + 0.5) / len(words) * T)
                tick_words[min(max(t, 0), T - 1)].append(w)
            tick_texts = [" ".join(ws) for ws in tick_words]
            a_feat = encode_audio_ticks(bundle, wav, T, tick_sec=0.5, sr=sr)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            is_val = (len(recs) % 20 == 0)
            recs.append(make_record("librispeech", f"ls_{len(recs):04d}", is_val, T, None, a_feat, w_feat, ht, tick_texts, bpe))
        except Exception:
            continue
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} LibriSpeech in {time.time()-t0:.1f}s -> {out_path}")


def extract_epic(bundle, headers: dict, out_path: Path, target: int = 1000, seed: int = 42):
    print(f"\n=== Extracting EPIC-KITCHENS-100 clips (V+A, target={target}) ===")
    t0 = time.time()
    api = HfApi()
    repo = "lightly-ai/epic-kitchens-100-clips"
    folders = [it.path for it in api.list_repo_tree(repo, path_in_repo="clips", repo_type="dataset") if it.path.count("/") == 1]
    random.Random(seed).shuffle(folders)
    paths = []
    for f in folders:
        items = list(api.list_repo_tree(repo, path_in_repo=f, repo_type="dataset"))
        mp4s = [it.path for it in items if it.path.endswith(".mp4")]
        paths.extend(mp4s)
        if len(paths) >= int(target * 1.5):
            break
    random.Random(seed + 1).shuffle(paths)
    paths = paths[: int(target * 1.5)]

    recs = []
    pbar = tqdm(total=target, desc="EPIC-KITCHENS")
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as pool:
        it = iter(paths)
        futs = {}
        for _ in range(28):
            p = next(it, None)
            if p:
                futs[pool.submit(fetch_bytes, hf_hub_url(repo, p, repo_type="dataset"), headers, 20)] = p
        while futs and len(recs) < target:
            done, _ = concurrent.futures.wait(futs.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                futs.pop(fut)
                if len(recs) < target:
                    np_ = next(it, None)
                    if np_:
                        futs[pool.submit(fetch_bytes, hf_hub_url(repo, np_, repo_type="dataset"), headers, 20)] = np_
                if len(recs) >= target:
                    continue
                b = fut.result()
                if not b:
                    continue
                dec = decode_mp4_va(b, max_ticks=32, need_audio=True, min_ticks=4)
                if dec is None:
                    continue
                frames, wav, T = dec
                v_feat = encode_vision_frames(bundle, frames, batch_size=32)
                a_feat = encode_audio_ticks(bundle, wav, T)
                is_val = (len(recs) % 20 == 0)
                recs.append(make_record("epic", f"ep_{len(recs):04d}", is_val, T, v_feat, a_feat, None, None, [""] * T, [[] for _ in range(T)]))
                pbar.update(1)
    pbar.close()
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} EPIC-KITCHENS clips in {time.time()-t0:.1f}s -> {out_path}")


def extract_shofo(bundle, headers: dict, out_path: Path, target: int = 320, seed: int = 42):
    print(f"\n=== Extracting Shofo talking-head-en ([V, A, W], target={target}) ===")
    t0 = time.time()
    repo = "Shofo/shofo-talking-head-en"
    meta_p = hf_hub_download(repo, "metadata.parquet", repo_type="dataset")
    tbl = pq.read_table(meta_p, columns=["file_name", "duration_ms", "has_audio", "language", "has_music", "transcript"])
    rows = []
    for i in range(tbl.num_rows):
        if tbl["has_audio"][i].as_py() and tbl["language"][i].as_py() == "en" and not tbl["has_music"][i].as_py():
            tr = tbl["transcript"][i].as_py() or ""
            dur_ms = tbl["duration_ms"][i].as_py() or 0
            if "-->" in tr and 8000 <= dur_ms <= 65000:
                rows.append((tbl["file_name"][i].as_py(), tr, dur_ms))
    random.Random(seed).shuffle(rows)
    rows = rows[: int(target * 1.4)]
    print(f"  Eligible Shofo EN non-music clips: {len(rows)}")

    recs = []
    pbar = tqdm(total=target, desc="Shofo")
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        it = iter(rows)
        futs = {}
        for _ in range(24):
            r = next(it, None)
            if r:
                futs[pool.submit(fetch_bytes, hf_hub_url(repo, r[0], repo_type="dataset"), headers, 30)] = r
        while futs and len(recs) < target:
            done, _ = concurrent.futures.wait(futs.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                fn, vtt, _dms = futs.pop(fut)
                if len(recs) < target:
                    nr = next(it, None)
                    if nr:
                        futs[pool.submit(fetch_bytes, hf_hub_url(repo, nr[0], repo_type="dataset"), headers, 30)] = nr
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
                v_feat = encode_vision_frames(bundle, frames, batch_size=32)
                a_feat = encode_audio_ticks(bundle, wav, T)
                w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
                bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
                # Hold out 50 clips for hard within-clip val!
                is_val = len(recs) < 50
                recs.append(make_record("shofo", f"sh_{len(recs):04d}", is_val, T, v_feat, a_feat, w_feat, ht, tick_texts, bpe))
                pbar.update(1)
    pbar.close()
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} Shofo clips in {time.time()-t0:.1f}s -> {out_path}")


def extract_finevideo(bundle, out_path: Path, target: int = 180):
    print(f"\n=== Extracting FineVideo ([V, A, W], target={target}) ===")
    t0 = time.time()
    ds = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True)
    recs = []
    pbar = tqdm(total=target, desc="FineVideo")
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
        # Align built-in timecoded_text_to_speech segments into 0.5s ticks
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
        v_feat = encode_vision_frames(bundle, frames, batch_size=32)
        a_feat = encode_audio_ticks(bundle, wav, T)
        w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
        bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
        is_val = len(recs) < 25
        recs.append(make_record("finevideo", f"fv_{len(recs):04d}", is_val, T, v_feat, a_feat, w_feat, ht, tick_texts, bpe))
        pbar.update(1)
    pbar.close()
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} FineVideo clips in {time.time()-t0:.1f}s -> {out_path}")


def extract_qualcomm(bundle, headers: dict, out_path: Path):
    print("\n=== Extracting Qualcomm Ego Cooking ([V, W], has_a=False, 39 long videos) ===")
    t0 = time.time()
    repo = "qualcomm/qualcomm-interactive-cooking-dataset-ego-mistake-corrections"
    ann_p = hf_hub_download(repo, "annotations/annotations.json", repo_type="dataset")
    anns = json.load(open(ann_p))
    recs = []
    # Split videos deterministically: 8 val videos, 31 train videos
    for vi, ann in enumerate(tqdm(anns, desc="Qualcomm")):
        vid = ann["video_id"]
        is_val = vi < 8
        texts = ann.get("texts") or []
        tss = ann.get("text_timestamps") or []
        url = hf_hub_url(repo, f"videos/{vid}.MP4", repo_type="dataset")
        b = fetch_bytes(url, headers, timeout=90)
        if not b:
            continue
        # Decode video frames across up to 4 non-overlapping 32s (64-tick) windows per video
        try:
            c = av.open(io.BytesIO(b))
            dur = c.duration / av.time_base if c.duration else 0.0
            c.close()
        except Exception:
            continue
        win_sec = 32.0
        n_wins = min(4, max(1, int(dur // win_sec)))
        starts = np.linspace(0.0, max(0.0, dur - win_sec), num=n_wins).tolist()
        for wi, st in enumerate(starts):
            dec = decode_mp4_va(b, max_ticks=64, need_audio=False, min_ticks=20, start_sec=st)
            if dec is None:
                continue
            frames, _, T = dec
            end_t = st + T * 0.5
            tick_words: List[List[str]] = [[] for _ in range(T)]
            for ui, (utxt, uts) in enumerate(zip(texts, tss)):
                if uts < st - 2.0 or uts >= end_t:
                    continue
                words = str(utxt).strip().split()
                if not words:
                    continue
                next_ts = tss[ui + 1] if ui + 1 < len(tss) else uts + len(words) * 0.35
                udur = min(max(next_ts - uts, 0.5), max(len(words) * 0.4, 1.0))
                for k_i, w in enumerate(words):
                    mid = uts + (k_i + 0.5) / len(words) * udur - st
                    t = int(mid // 0.5)
                    if 0 <= t < T:
                        tick_words[t].append(w)
            tick_texts = [" ".join(ws) for ws in tick_words]
            v_feat = encode_vision_frames(bundle, frames, batch_size=32)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            recs.append(make_record("qualcomm", f"qc_{vid}_w{wi}", is_val, T, v_feat, None, w_feat, ht, tick_texts, bpe))
    torch.save(recs, out_path)
    print(f"Saved {len(recs)} Qualcomm windows in {time.time()-t0:.1f}s -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=["tinystories", "librispeech", "epic", "shofo", "qualcomm", "finevideo"])
    parser.add_argument("--out_dir", type=str, default="data/features_v3")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = get_token()
    headers = {"User-Agent": "mimir-v3/0.1"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    bundle = load_unimodal_encoders(device="cuda")
    if "tinystories" in args.sources:
        extract_tinystories(bundle, out_dir / "tinystories.pt", target=2400)
    if "librispeech" in args.sources:
        extract_librispeech(bundle, out_dir / "librispeech.pt", target=1200)
    if "epic" in args.sources:
        extract_epic(bundle, headers, out_dir / "epic.pt", target=1000)
    if "shofo" in args.sources:
        extract_shofo(bundle, headers, out_dir / "shofo.pt", target=320)
    if "qualcomm" in args.sources:
        extract_qualcomm(bundle, headers, out_dir / "qualcomm.pt")
    if "finevideo" in args.sources:
        extract_finevideo(bundle, out_dir / "finevideo.pt", target=180)
    print("\nALL REQUESTED v3 SOURCES EXTRACTED!")


if __name__ == "__main__":
    main()
