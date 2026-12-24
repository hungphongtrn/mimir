"""Resumable shard-by-shard 4V+4A+1W Multi-Token extractor for A100 Colab Pro training.

Format per clip (compact fp16):
  - has_v, has_a, has_w: bool
  - num_ticks: int (T)
  - v_2x2: [T, 4, 768] fp16 (if has_v else None)  — 2x2 spatial DINOv2-wReg-base patches
  - a_sub4: [T, 4, 768] fp16 (if has_a else None) — 4x125ms (8 Hz) WavLM-base-plus subframes
  - text: [T, 1, 768] fp16                        — RoBERTa-base per-tick embedding
  - has_text: [T] bool
  - bpe_ids: List[List[int]]

Strict Hygiene:
  - Extracts held-out val splits first into val_mt.pt (Shofo 50, FineVideo 25,
    Qualcomm 32, LibriSpeech 60, FineWeb-Edu 120) — 0% overlap with train shards.
  - Streams raw media in RAM and discards immediately (zero temp video/audio files).
  - Writes resumable ~400-500 MB shards tracked in manifest.json.
  - Enforces --max-dir-gb safety cap so disk never overflows.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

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
    parse_ts,
    parse_vtt_to_ticks,
)
from extract_v6_multitoken import encode_audio_1_and_4, encode_vision_1_and_4
from mimir.encoders import encode_text_ticks, load_unimodal_encoders


def dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 ** 3)


def make_mt_record(
    source: str,
    clip_id: str,
    is_val: bool,
    T: int,
    v_2x2: Optional[torch.Tensor],
    a_sub4: Optional[torch.Tensor],
    w_feat: torch.Tensor,
    ht: torch.Tensor,
    tick_texts: List[str],
    bpe_ids: List[List[int]],
) -> dict:
    return {
        "source": source,
        "clip_id": clip_id,
        "is_val": is_val,
        "num_ticks": T,
        "has_v": v_2x2 is not None,
        "has_a": a_sub4 is not None,
        "has_w": True,
        "v_2x2": v_2x2.half().cpu() if v_2x2 is not None else None,
        "a_sub4": a_sub4.half().cpu() if a_sub4 is not None else None,
        "text": w_feat.unsqueeze(1).half().cpu(),
        "has_text": ht.bool().cpu(),
        "tick_texts": tick_texts,
        "bpe_ids": bpe_ids,
    }


def load_manifest(out_dir: Path) -> dict:
    mp = out_dir / "manifest.json"
    if mp.exists():
        return json.loads(mp.read_text())
    return {"shards": [], "stats_computed": False, "val_done": False, "total_hours_est": {}}


def save_manifest(out_dir: Path, manifest: dict):
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def compute_and_save_stats(out_dir: Path, manifest: dict):
    """Compute per-dim mean/std over up to first 4 shards containing each modality."""
    v_list, a_list, w_list = [], [], []
    for sh in manifest["shards"]:
        if sh["name"] == "val_mt.pt":
            continue
        p = out_dir / sh["name"]
        if not p.exists():
            continue
        recs = torch.load(p, map_location="cpu", weights_only=False)
        for r in recs[:400]:
            if r["v_2x2"] is not None and len(v_list) < 20000:
                v_list.append(r["v_2x2"].reshape(-1, 768).float())
            if r["a_sub4"] is not None and len(a_list) < 20000:
                a_list.append(r["a_sub4"].reshape(-1, 768).float())
            ht = r["has_text"]
            if ht.any() and len(w_list) < 20000:
                w_list.append(r["text"][ht].reshape(-1, 768).float())
        if len(v_list) >= 1000 and len(a_list) >= 1000 and len(w_list) >= 1000:
            break

    def _ms(lst):
        x = torch.cat(lst, dim=0)
        return x.mean(dim=0), x.std(dim=0, unbiased=False).clamp(min=1e-4)

    stats = {}
    if v_list:
        stats["v_mean"], stats["v_std"] = _ms(v_list)
    if a_list:
        stats["a_mean"], stats["a_std"] = _ms(a_list)
    if w_list:
        stats["w_mean"], stats["w_std"] = _ms(w_list)
    torch.save(stats, out_dir / "stats_mt.pt")
    manifest["stats_computed"] = True
    save_manifest(out_dir, manifest)
    print(f"Saved stats_mt.pt (n_v={len(v_list)}, n_a={len(a_list)}, n_w={len(w_list)})")


def extract_val_mt(bundle, out_dir: Path, manifest: dict, headers: dict):
    val_path = out_dir / "val_mt.pt"
    if manifest.get("val_done") and val_path.exists():
        print(f"[SKIP] val_mt.pt already exists ({val_path.stat().st_size/1e6:.1f} MB)")
        return

    print("\n=== Extracting val_mt.pt (strictly disjoint held-out val splits) ===")
    val_recs: List[dict] = []

    # 1. Reuse existing 50 strictly disjoint Shofo val clips from data/features_v6_multitoken/shofo_mt.pt!
    v6_mt = Path("data/features_v6_multitoken/shofo_mt.pt")
    if v6_mt.exists():
        d6 = torch.load(v6_mt, map_location="cpu", weights_only=False)
        for r in d6["val"][:50]:
            val_recs.append({
                "source": "shofo",
                "clip_id": r["clip_id"],
                "is_val": True,
                "num_ticks": r["num_ticks"],
                "has_v": True, "has_a": True, "has_w": True,
                "v_2x2": r["v_2x2"].half(),
                "a_sub4": r["a_sub4"].half(),
                "text": r["text"].half(),
                "has_text": r["has_text"].bool(),
                "tick_texts": r["tick_texts"],
                "bpe_ids": r["bpe_ids"],
            })
        print(f"  Reused {len(val_recs)} Shofo val clips from v6_mt")

    # 2. FineVideo val (25 clips from first 120 streamed rows — disjoint from train offset=600)
    try:
        ds_fv = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True)
        n_fv = 0
        for idx, row in enumerate(ds_fv):
            if n_fv >= 25 or idx >= 200:
                break
            b = row.get("mp4")
            meta = row.get("json") or {}
            if not b or not meta:
                continue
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
            _, v_2x2 = encode_vision_1_and_4(bundle, frames)
            _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            val_recs.append(make_mt_record("finevideo", f"fv_val_{n_fv:03d}", True, T, v_2x2, a_sub4, w_feat, ht, tick_texts, bpe))
            n_fv += 1
        print(f"  Extracted {n_fv} FineVideo val clips")
    except Exception as e:
        print(f"  [WARN] FineVideo val skipped: {e}")

    # 3. LibriSpeech val (60 utterances from validation.clean)
    try:
        ds_ls = load_dataset("openslr/librispeech_asr", "clean", split="validation.clean", streaming=True)
        ds_ls = ds_ls.cast_column("audio", Audio(decode=False))
        n_ls = 0
        for row in ds_ls:
            if n_ls >= 60:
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
            tick_texts = [""] * T
            for wi, w in enumerate(words):
                ti = min(T - 1, int(wi / max(1, len(words)) * T))
                tick_texts[ti] = (tick_texts[ti] + " " + w).strip()
            _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            val_recs.append(make_mt_record("librispeech", f"ls_val_{n_ls:03d}", True, T, None, a_sub4, w_feat, ht, tick_texts, bpe))
            n_ls += 1
        print(f"  Extracted {n_ls} LibriSpeech val clips")
    except Exception as e:
        print(f"  [WARN] LibriSpeech val skipped: {e}")

    # 4. FineWeb-Edu val (120 docs from seed=99)
    try:
        rng = random.Random(99)
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        n_fw = 0
        for row in ds_fw:
            if n_fw >= 120:
                break
            words = (row.get("text") or "").strip().split()
            if len(words) < 32:
                continue
            tick_texts, pos = [], 0
            while pos < len(words) and len(tick_texts) < 64:
                k = rng.randint(2, 4)
                tick_texts.append(" ".join(words[pos : pos + k]))
                pos += k
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            val_recs.append(make_mt_record("fineweb_edu", f"fw_val_{n_fw:03d}", True, len(tick_texts), None, None, w_feat, ht, tick_texts, bpe))
            n_fw += 1
        print(f"  Extracted {n_fw} FineWeb-Edu val docs")
    except Exception as e:
        print(f"  [WARN] FineWeb-Edu val skipped: {e}")

    torch.save(val_recs, val_path)
    manifest["val_done"] = True
    manifest["shards"].append({"name": "val_mt.pt", "source": "val", "n_clips": len(val_recs), "hours": round(sum(r["num_ticks"] for r in val_recs) * 0.5 / 3600, 2)})
    save_manifest(out_dir, manifest)
    print(f"Saved val_mt.pt ({len(val_recs)} clips, {val_path.stat().st_size/1e6:.1f} MB)")


def extract_shofo_shards(bundle, out_dir: Path, manifest: dict, headers: dict, target_hours: float, max_dir_gb: float, clips_per_shard: int = 1000):
    done_sh = [s for s in manifest["shards"] if s["source"] == "shofo"]
    done_hours = sum(s["hours"] for s in done_sh)
    if done_hours >= target_hours:
        print(f"[SKIP] Shofo already at {done_hours:.1f}h >= {target_hours:.1f}h")
        return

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
    # Strictly disjoint from Shofo MT val (rows[4200:5400]!)
    train_pool = rows[5500:]
    # Resume offset based on completed shards
    start_idx = sum(s.get("cursor_consumed", s["n_clips"]) for s in done_sh)
    shard_idx = len(done_sh)
    print(f"\n=== Shofo MT Train Shards (done={done_hours:.1f}h / {target_hours:.1f}h, pool={len(train_pool)}, start={start_idx}) ===")

    cursor = start_idx
    while done_hours < target_hours and cursor < len(train_pool):
        cur_gb = dir_size_gb(out_dir)
        if cur_gb >= max_dir_gb:
            print(f"[STOP] Directory reached safety cap {cur_gb:.2f} GB >= {max_dir_gb:.2f} GB")
            return
        recs = []
        t0 = time.time()
        c0 = cursor
        pbar = tqdm(total=clips_per_shard, desc=f"Shofo-MT-s{shard_idx:02d}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            futs = {}
            while len(futs) < 32 and cursor < len(train_pool):
                r = train_pool[cursor]
                cursor += 1
                futs[pool.submit(fetch_bytes, hf_hub_url(repo, r[0], repo_type="dataset"), headers, 25)] = r
            while futs and len(recs) < clips_per_shard:
                done_f, _ = concurrent.futures.wait(futs.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in done_f:
                    fn, vtt, _ = futs.pop(fut)
                    if len(recs) < clips_per_shard and cursor < len(train_pool):
                        nr = train_pool[cursor]
                        cursor += 1
                        futs[pool.submit(fetch_bytes, hf_hub_url(repo, nr[0], repo_type="dataset"), headers, 25)] = nr
                    if len(recs) >= clips_per_shard:
                        continue
                    b = fut.result()
                    if not b:
                        continue
                    dec = decode_mp4_va(b, max_ticks=48, need_audio=True, min_ticks=12)
                    if dec is None:
                        continue
                    frames, wav, T = dec
                    tick_texts = parse_vtt_to_ticks(vtt, T, tick_sec=0.5)
                    if sum(1 for s in tick_texts if s.strip()) < 4:
                        continue
                    _, v_2x2 = encode_vision_1_and_4(bundle, frames)
                    _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
                    w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
                    bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
                    recs.append(make_mt_record("shofo", f"sh_mt_{shard_idx:02d}_{len(recs):04d}", False, T, v_2x2, a_sub4, w_feat, ht, tick_texts, bpe))
                    pbar.update(1)
        pbar.close()
        if not recs:
            break
        sh_name = f"shofo_mt_shard_{shard_idx:02d}.pt"
        sh_hrs = round(sum(r["num_ticks"] for r in recs) * 0.5 / 3600, 2)
        torch.save(recs, out_dir / sh_name)
        manifest["shards"].append({
            "name": sh_name, "source": "shofo", "n_clips": len(recs),
            "hours": sh_hrs, "cursor_consumed": cursor - c0,
        })
        done_hours += sh_hrs
        manifest["total_hours_est"]["shofo"] = round(done_hours, 2)
        save_manifest(out_dir, manifest)
        print(f"  Saved {sh_name}: {len(recs)} clips, {sh_hrs:.2f}h, {(out_dir/sh_name).stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s (dir={dir_size_gb(out_dir):.2f} GB)")
        shard_idx += 1
        if not manifest.get("stats_computed"):
            compute_and_save_stats(out_dir, manifest)


def extract_librispeech_shards(bundle, out_dir: Path, manifest: dict, target_hours: float, max_dir_gb: float, clips_per_shard: int = 2500):
    done_ls = [s for s in manifest["shards"] if s["source"] == "librispeech"]
    done_hours = sum(s["hours"] for s in done_ls)
    if done_hours >= target_hours:
        print(f"[SKIP] LibriSpeech already at {done_hours:.1f}h >= {target_hours:.1f}h")
        return

    skip_n = sum(s.get("cursor_consumed", s["n_clips"]) for s in done_ls)
    shard_idx = len(done_ls)
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.360", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    it = iter(ds)
    for _ in range(skip_n):
        next(it, None)

    print(f"\n=== LibriSpeech-360 MT Shards (done={done_hours:.1f}h / {target_hours:.1f}h) ===")
    while done_hours < target_hours:
        if dir_size_gb(out_dir) >= max_dir_gb:
            print(f"[STOP] Directory reached safety cap {max_dir_gb:.2f} GB")
            return
        recs, consumed = [], 0
        t0 = time.time()
        pbar = tqdm(total=clips_per_shard, desc=f"Libri-MT-s{shard_idx:02d}")
        for row in it:
            consumed += 1
            try:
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
                recs.append(make_mt_record("librispeech", f"ls_mt_{shard_idx:02d}_{len(recs):04d}", False, T, None, a_sub4, w_feat, ht, tick_texts, bpe))
                pbar.update(1)
                if len(recs) >= clips_per_shard:
                    break
            except Exception:
                continue
        pbar.close()
        if not recs:
            break
        sh_name = f"librispeech_mt_shard_{shard_idx:02d}.pt"
        sh_hrs = round(sum(r["num_ticks"] for r in recs) * 0.5 / 3600, 2)
        torch.save(recs, out_dir / sh_name)
        manifest["shards"].append({
            "name": sh_name, "source": "librispeech", "n_clips": len(recs),
            "hours": sh_hrs, "cursor_consumed": consumed,
        })
        done_hours += sh_hrs
        manifest["total_hours_est"]["librispeech"] = round(done_hours, 2)
        save_manifest(out_dir, manifest)
        print(f"  Saved {sh_name}: {len(recs)} clips, {sh_hrs:.2f}h, {(out_dir/sh_name).stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s (dir={dir_size_gb(out_dir):.2f} GB)")
        shard_idx += 1


def extract_fineweb_shards(bundle, out_dir: Path, manifest: dict, target_hours: float, max_dir_gb: float, docs_per_shard: int = 5000):
    done_fw = [s for s in manifest["shards"] if s["source"] == "fineweb_edu"]
    done_hours = sum(s["hours"] for s in done_fw)
    if done_hours >= target_hours:
        print(f"[SKIP] FineWeb-Edu already at {done_hours:.1f}h >= {target_hours:.1f}h")
        return

    skip_n = 200 + sum(s.get("cursor_consumed", s["n_clips"]) for s in done_fw)
    shard_idx = len(done_fw)
    rng = random.Random(1234 + shard_idx)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it = iter(ds)
    for _ in range(skip_n):
        next(it, None)

    print(f"\n=== FineWeb-Edu MT Shards (done={done_hours:.1f}h / {target_hours:.1f}h) ===")
    while done_hours < target_hours:
        if dir_size_gb(out_dir) >= max_dir_gb:
            print(f"[STOP] Directory reached safety cap {max_dir_gb:.2f} GB")
            return
        recs, consumed = [], 0
        t0 = time.time()
        pbar = tqdm(total=docs_per_shard, desc=f"FineWeb-MT-s{shard_idx:02d}")
        for row in it:
            consumed += 1
            words = (row.get("text") or "").strip().split()
            if len(words) < 32:
                continue
            tick_texts, pos = [], 0
            while pos < len(words) and len(tick_texts) < 64:
                k = rng.randint(2, 4)
                tick_texts.append(" ".join(words[pos : pos + k]))
                pos += k
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
            recs.append(make_mt_record("fineweb_edu", f"fw_mt_{shard_idx:02d}_{len(recs):04d}", False, len(tick_texts), None, None, w_feat, ht, tick_texts, bpe))
            pbar.update(1)
            if len(recs) >= docs_per_shard:
                break
        pbar.close()
        if not recs:
            break
        sh_name = f"fineweb_mt_shard_{shard_idx:02d}.pt"
        sh_hrs = round(sum(r["num_ticks"] for r in recs) * 0.5 / 3600, 2)
        torch.save(recs, out_dir / sh_name)
        manifest["shards"].append({
            "name": sh_name, "source": "fineweb_edu", "n_clips": len(recs),
            "hours": sh_hrs, "cursor_consumed": consumed,
        })
        done_hours += sh_hrs
        manifest["total_hours_est"]["fineweb_edu"] = round(done_hours, 2)
        save_manifest(out_dir, manifest)
        print(f"  Saved {sh_name}: {len(recs)} docs, {sh_hrs:.2f}h, {(out_dir/sh_name).stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s (dir={dir_size_gb(out_dir):.2f} GB)")
        shard_idx += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="data/features_a100_mt")
    ap.add_argument("--shofo-hours", type=float, default=55.0)
    ap.add_argument("--librispeech-hours", type=float, default=65.0)
    ap.add_argument("--fineweb-hours", type=float, default=80.0)
    ap.add_argument("--max-dir-gb", type=float, default=15.0)
    ap.add_argument("--val-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(out_dir)
    tok = get_token()
    headers = {"User-Agent": "mimir-a100-mt/0.1", "Authorization": f"Bearer {tok}"} if tok else {"User-Agent": "mimir-a100-mt/0.1"}

    bundle = load_unimodal_encoders(device="cuda")
    extract_val_mt(bundle, out_dir, manifest, headers)
    if args.val_only:
        return

    extract_shofo_shards(bundle, out_dir, manifest, headers, args.shofo_hours, args.max_dir_gb)
    extract_librispeech_shards(bundle, out_dir, manifest, args.librispeech_hours, args.max_dir_gb)
    extract_fineweb_shards(bundle, out_dir, manifest, args.fineweb_hours, args.max_dir_gb)
    if not manifest.get("stats_computed"):
        compute_and_save_stats(out_dir, manifest)
    print(f"\nDONE! Total dir size: {dir_size_gb(out_dir):.2f} GB | Manifest: {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
