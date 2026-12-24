"""Extract speaker-disjoint CREMA-D [V, A, W] 2 Hz features directly from CREMA-D.zip.

Exact 12 sentences spoken across 6 emotions (ANG, DIS, FEA, HAP, NEU, SAD) by 91 actors!
Saves compact data/features_v7_prosody/cremad.pt + keeps 5 held-out val clips in results/v7/demo_raw/
and deletes data/raw_tmp_cremad/ immediately afterward to keep disk clean.
"""

from __future__ import annotations

import io
import json
import random
import shutil
import time
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import av
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from mimir.encoders import (
    AUDIO_SAMPLE_RATE,
    encode_audio_ticks,
    encode_text_ticks,
    encode_vision_frames,
    load_unimodal_encoders,
)


SENTENCE_MAP = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}

EMO_MAP = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}
EMO_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]


def decode_video_bytes(data: bytes, tick_sec: float = 0.5) -> Optional[Tuple[List[Image.Image], np.ndarray, int]]:
    try:
        c = av.open(io.BytesIO(data))
    except Exception:
        return None
    try:
        if not c.streams.video or not c.streams.audio:
            return None
        dur = c.duration / av.time_base if c.duration else 0.0
        if dur < 1.0:
            return None
        num_ticks = max(2, min(12, int(round(dur / tick_sec))))
        seg_dur = num_ticks * tick_sec
        target_times = [(t + 0.5) * tick_sec for t in range(num_ticks)]
        frames: List[Optional[Image.Image]] = [None] * num_ticks
        resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_SAMPLE_RATE)
        audio_chunks = []
        next_t = 0
        last_im = None
        for pkt in c.demux(video=0, audio=0):
            if pkt.stream.type == "video" and next_t < num_ticks:
                for fr in pkt.decode():
                    if fr.time is None:
                        continue
                    im = fr.to_image().convert("RGB")
                    im.thumbnail((336, 336), Image.Resampling.BILINEAR)
                    last_im = im
                    while next_t < num_ticks and float(fr.time) >= target_times[next_t] - 0.05:
                        frames[next_t] = im
                        next_t += 1
            elif pkt.stream.type == "audio":
                for fr in pkt.decode():
                    for r in resampler.resample(fr):
                        arr = r.to_ndarray()
                        audio_chunks.append((arr[0] if arr.ndim == 2 else arr).astype(np.float32))
        if last_im is None or not audio_chunks:
            return None
        cur = next((f for f in frames if f is not None), last_im)
        for i in range(num_ticks):
            if frames[i] is None:
                frames[i] = cur
            else:
                cur = frames[i]
        wav = np.concatenate(audio_chunks, axis=0)
        target_len = int(round(seg_dur * AUDIO_SAMPLE_RATE))
        wav = np.pad(wav, (0, max(0, target_len - len(wav))))[:target_len]
        return frames, wav, num_ticks  # type: ignore[return-value]
    except Exception:
        return None
    finally:
        c.close()


def main():
    zip_path = Path("data/raw_tmp_cremad/CREMA-D.zip")
    out_dir = Path("data/features_v7_prosody")
    demo_raw = Path("results/v7/demo_raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_raw.mkdir(parents=True, exist_ok=True)

    bundle = load_unimodal_encoders(device="cuda")
    rng = random.Random(42)

    with zipfile.ZipFile(zip_path) as zf:
        all_vids = [n for n in zf.namelist() if n.endswith((".flv", ".mp4", ".avi", ".mkv"))]
        parsed = []
        for n in all_vids:
            stem = Path(n).stem  # e.g., 1001_DFA_ANG_XX
            parts = stem.split("_")
            if len(parts) >= 3 and parts[1] in SENTENCE_MAP and parts[2] in EMO_MAP:
                parsed.append((n, parts[0], parts[1], parts[2]))

        # Strictly speaker-disjoint split: ~80% train actors / ~20% val actors
        actors = sorted({p[1] for p in parsed})
        rng.shuffle(actors)
        n_val_actors = max(12, int(round(len(actors) * 0.20)))
        val_actors = set(actors[:n_val_actors])
        print(f"Total CREMA-D valid videos: {len(parsed)} | actors={len(actors)} (val_actors={len(val_actors)})")

        # Sample balanced subset: up to 1,200 train + 300 val (balanced across 6 emotions!)
        tr_pool = [p for p in parsed if p[1] not in val_actors]
        va_pool = [p for p in parsed if p[1] in val_actors]
        rng.shuffle(tr_pool)
        rng.shuffle(va_pool)

        def _bal_sample(pool, per_emo):
            cnt = {e: 0 for e in EMO_MAP}
            out = []
            for p in pool:
                if cnt[p[3]] < per_emo:
                    out.append(p)
                    cnt[p[3]] += 1
            return out

        selected = _bal_sample(tr_pool, 200) + _bal_sample(va_pool, 50)
        rng.shuffle(selected)
        print(f"Selected balanced subset: {len(selected)} clips (target 1200 tr + 300 va)")

        recs = []
        saved_demos = {}
        t0 = time.time()
        for n, actor, sent_k, emo_k in tqdm(selected, desc="CREMA-D"):
            with zf.open(n) as f:
                raw = f.read()
            dec = decode_video_bytes(raw)
            if dec is None:
                continue
            frames, wav, T = dec
            sent_txt = SENTENCE_MAP[sent_k]
            words = sent_txt.split()
            tick_words: List[List[str]] = [[] for _ in range(T)]
            for wi, w in enumerate(words):
                t = min(max(int((wi + 0.5) / len(words) * T), 0), T - 1)
                tick_words[t].append(w)
            tick_texts = [" ".join(ws) for ws in tick_words]

            v_feat = encode_vision_frames(bundle, frames, batch_size=32).half()
            a_feat = encode_audio_ticks(bundle, wav, T).half()
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=32)
            w_feat = w_feat.half()
            is_val = actor in val_actors
            cid = Path(n).stem

            recs.append({
                "clip_id": cid,
                "actor": actor,
                "sentence_key": sent_k,
                "sentence": sent_txt,
                "emo_key": emo_k,
                "label": EMO_MAP[emo_k],
                "is_val": is_val,
                "num_ticks": T,
                "vision": v_feat,
                "audio": a_feat,
                "text": w_feat,
                "has_text": ht,
                "tick_texts": tick_texts,
            })

            # Save 1 held-out val clip per emotion (5-6 clips total) for 1x demo rendering
            if is_val and emo_k in ("ANG", "HAP", "SAD", "FEA", "NEU") and emo_k not in saved_demos and T >= 5:
                ext = Path(n).suffix
                dp = demo_raw / f"cremad_{cid}{ext}"
                dp.write_bytes(raw)
                saved_demos[emo_k] = str(dp)

    tr = [r for r in recs if not r["is_val"]]
    va = [r for r in recs if r["is_val"]]
    torch.save({"train": tr, "val": va, "emo_names": EMO_NAMES, "saved_demos": saved_demos}, out_dir / "cremad.pt")
    summary = {
        "n_train": len(tr),
        "n_val": len(va),
        "n_val_actors": len(val_actors),
        "saved_demos": saved_demos,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved CREMA-D features ->", out_dir / "cremad.pt", summary)

    # Clean up 2.1 GB raw zip immediately!
    shutil.rmtree("data/raw_tmp_cremad", ignore_errors=True)
    print("Deleted data/raw_tmp_cremad/ to keep disk clean.")


if __name__ == "__main__":
    main()
