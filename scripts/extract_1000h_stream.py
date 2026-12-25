"""RAM-capped (<2.5 GB/worker), resumable, multi-GPU streaming 1,000h extractor
for Mimir 4V+4A+1W (pushes micro-shards directly to Hugging Face with HF_HUB_DISABLE_XET=1).

Exact schema match with hungphongtrn/mimir-multitoken-2hz:
  {
    'source': str, 'clip_id': str, 'is_val': bool, 'num_ticks': int,
    'has_v': bool, 'has_a': bool, 'has_w': bool,
    'v_2x2': Tensor[T, 4, 768] fp16 | None,
    'a_sub4': Tensor[T, 4, 768] fp16 | None,
    'text': Tensor[T, 1, 768] fp16,
    'has_text': Tensor[T] bool,
    'tick_texts': list[str],
    'bpe_ids': list[list[int]],
  }

Modes:
  --source finevideo : [4V, 4A, 1W] 2:1 Conversational/Social vs Physical/Action mix
  --source speech    : [4A, 1W] ylacombe/expresso (expressive!) -> MLCommons/peoples_speech (clean)
  --source text      : [1W] FineWeb-Edu packed at reading pace (4-5 words/0.5s tick, max 14 BPE)
"""

from __future__ import annotations

import argparse
import gc
import io
import os
import queue
import random
import resource
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_features_v3 import decode_mp4_va, parse_ts
from extract_v6_multitoken import encode_audio_1_and_4, encode_vision_1_and_4
from mimir.encoders import AUDIO_SAMPLE_RATE, encode_text_ticks, load_unimodal_encoders

SOCIAL_KW = {
    "interview", "podcast", "vlog", "talk", "conversation", "dialogue", "people",
    "comedy", "drama", "review", "commentary", "reaction", "story", "news",
    "discussion", "panel", "q&a", "chat", "lifestyle", "entertainment", "speech",
    "lecture", "education", "documentary", "meeting", "debate",
}
PHYS_KW = {
    "howto", "how-to", "how to", "cooking", "recipe", "kitchen", "sports", "workout",
    "fitness", "travel", "diy", "craft", "repair", "build", "tutorial", "woodwork",
    "garden", "baking", "exercise", "hiking", "outdoor", "driving", "mechanic", "science",
}


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def classify_finevideo(meta: dict) -> str:
    """Return 'social' or 'physical' based on FineVideo metadata fields."""
    blob = " ".join(
        str(meta.get(k, "")) for k in ("category", "categories", "tags", "title", "description", "content_metadata")
    ).lower()
    sc = sum(1 for kw in SOCIAL_KW if kw in blob)
    pc = sum(1 for kw in PHYS_KW if kw in blob)
    return "physical" if pc > sc else "social"


def encode_bpe_list(tokenizer, tick_texts: List[str], max_len: int = 12) -> List[List[int]]:
    out = []
    for s in tick_texts:
        s = (s or "").strip()
        if not s:
            out.append([])
            continue
        ids = tokenizer.encode(s, add_special_tokens=False)[: max_len - 1]
        ids.append(tokenizer.eos_token_id or 2)
        out.append(ids)
    return out


def make_mt_record(
    source: str,
    clip_id: str,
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
        "is_val": False,
        "num_ticks": int(T),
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


def load_val_ids(repo: str) -> Set[str]:
    local_val = Path("data/features_a100_mt/val_mt.pt")
    if not local_val.exists():
        try:
            local_val = Path(hf_hub_download(repo_id=repo, filename="val_mt.pt", repo_type="dataset"))
        except Exception as e:
            print(f"[WARN] Could not load val_mt.pt ({e}); proceeding with empty val_ids")
            return set()
    recs = torch.load(local_val, map_location="cpu", weights_only=False)
    ids = {r["clip_id"] for r in recs}
    print(f"Loaded {len(ids)} val IDs to exclude from {local_val}")
    return ids


def flush_shard(
    recs: List[dict],
    shard_name: str,
    tmp_dir: Path,
    api: HfApi,
    repo: str,
    no_upload: bool,
) -> float:
    hrs = sum(r["num_ticks"] for r in recs) * 0.5 / 3600.0
    p = tmp_dir / shard_name
    torch.save(recs, p)
    sz_mb = p.stat().st_size / (1024 * 1024)
    if no_upload:
        print(f"  [NO-UPLOAD] Saved {shard_name}: {len(recs)} clips, {hrs:.2f}h, {sz_mb:.1f} MB | peak_rss={peak_rss_gb():.2f} GB", flush=True)
    else:
        for attempt in range(1, 4):
            try:
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=shard_name,
                    repo_id=repo,
                    repo_type="dataset",
                    commit_message=f"Add {shard_name} ({len(recs)} clips, {hrs:.2f}h)",
                )
                print(f"  [UPLOADED] {shard_name}: {len(recs)} clips, {hrs:.2f}h, {sz_mb:.1f} MB | peak_rss={peak_rss_gb():.2f} GB", flush=True)
                break
            except Exception as e:
                print(f"  [WARN] Upload {shard_name} attempt {attempt} failed: {e}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(5)
        p.unlink(missing_ok=True)
    recs.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hrs


def run_finevideo(args, bundle, api: HfApi, existing: Set[str], val_ids: Set[str], tmp_dir: Path):
    """Stream FineVideo with balanced 2:1 Conversational/Social vs Physical/Action mix."""
    prefix = f"finevideo_v2_mt_w{args.worker_id}_shard_"
    done_idxs = [int(f.split("_shard_")[1].split(".")[0]) for f in existing if f.startswith(prefix)]
    shard_idx = (max(done_idxs) + 1) if done_idxs else 0
    clips_per_shard = 450  # ~3.0h, ~380 MB
    hours_done = 0.0
    clips_done = 0
    social_cnt = 0
    phys_cnt = 0

    ds = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True)
    raw_q: queue.Queue = queue.Queue(maxsize=max(2, args.prefetch))
    dec_q: queue.Queue = queue.Queue(maxsize=max(2, args.prefetch))
    stop_ev = threading.Event()
    n_dec = 2 if args.max_clips_smoke > 0 else 3

    def _producer():
        nonlocal social_cnt, phys_cnt
        for idx, row in enumerate(ds):
            if stop_ev.is_set():
                break
            if args.max_clips_smoke == 0 and idx < 600:  # skip val region
                continue
            if idx % args.num_workers != args.worker_id:
                continue
            b = row.get("mp4")
            meta = row.get("json") or {}
            if not b or not meta:
                continue
            cid = f"fv2_w{args.worker_id}_{idx:07d}"
            if cid in val_ids:
                continue
            kind = classify_finevideo(meta)
            # Enforce ~2:1 social:physical balance
            if kind == "physical" and (phys_cnt + 1) > max(2, social_cnt * 0.55):
                continue
            if kind == "social":
                social_cnt += 1
            else:
                phys_cnt += 1
            while not stop_ev.is_set():
                try:
                    raw_q.put((cid, b, meta, kind), timeout=0.2)
                    break
                except queue.Full:
                    continue
        for _ in range(n_dec):
            while not stop_ev.is_set():
                try:
                    raw_q.put(None, timeout=0.2)
                    break
                except queue.Full:
                    continue

    def _worker():
        while not stop_ev.is_set():
            try:
                item = raw_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if item is None:
                break
            cid, b, meta, kind = item
            dec = decode_mp4_va(b, max_ticks=48, need_audio=True, min_ticks=12)
            del b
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
                    dec_q.put((cid, frames, wav, tick_texts, T, kind), timeout=0.2)
                    break
                except queue.Full:
                    continue

    pt = threading.Thread(target=_producer, daemon=True)
    wts = [threading.Thread(target=_worker, daemon=True) for _ in range(n_dec)]
    pt.start()
    for wt in wts:
        wt.start()

    recs: List[dict] = []
    t0 = time.time()
    print(f"=== [finevideo] worker={args.worker_id}/{args.num_workers} target={args.target_hours}h next_shard={shard_idx:03d} ===")
    try:
        while hours_done < args.target_hours:
            if args.max_clips_smoke > 0 and clips_done >= args.max_clips_smoke:
                break
            try:
                item = dec_q.get(timeout=1.0)
            except queue.Empty:
                if not pt.is_alive() and not any(w.is_alive() for w in wts) and dec_q.empty():
                    break
                continue
            cid, frames, wav, tick_texts, T, kind = item
            _, v_2x2 = encode_vision_1_and_4(bundle, frames, batch_size=args.dino_bs)
            _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts, max_len=12)
            recs.append(make_mt_record("finevideo", cid, T, v_2x2, a_sub4, w_feat, ht, tick_texts, bpe))
            clips_done += 1
            if clips_done % 25 == 0 or args.max_clips_smoke > 0:
                print(f"  [fv] clips={clips_done} social={social_cnt} phys={phys_cnt} hrs={hours_done:.2f} rss={peak_rss_gb():.2f}GB dt={time.time()-t0:.0f}s", flush=True)
            if len(recs) >= clips_per_shard:
                sh_name = f"{prefix}{shard_idx:03d}.pt"
                hours_done += flush_shard(recs, sh_name, tmp_dir, api, args.repo, args.no_upload)
                shard_idx += 1
    finally:
        stop_ev.set()
        for wt in wts:
            wt.join(timeout=1.0)

    if recs:
        sh_name = f"{prefix}{shard_idx:03d}.pt"
        hours_done += flush_shard(recs, sh_name, tmp_dir, api, args.repo, args.no_upload)
    print(f"DONE [finevideo]: {clips_done} clips, {hours_done:.2f}h, peak_rss={peak_rss_gb():.2f} GB")


def _resample_mono(wav: np.ndarray, sr: int, target_sr: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32)
    if sr != target_sr and len(wav) > 0:
        n_out = int(round(len(wav) * target_sr / sr))
        wav = np.interp(np.linspace(0, len(wav) - 1, n_out), np.arange(len(wav)), wav).astype(np.float32)
    return wav


def run_speech(args, bundle, api: HfApi, existing: Set[str], val_ids: Set[str], tmp_dir: Path):
    """Stream expressive English speech: ylacombe/expresso -> MLCommons/peoples_speech (clean)."""
    prefix = f"speech_expr_mt_w{args.worker_id}_shard_"
    done_idxs = [int(f.split("_shard_")[1].split(".")[0]) for f in existing if f.startswith(prefix)]
    shard_idx = (max(done_idxs) + 1) if done_idxs else 0
    recs: List[dict] = []
    shard_hrs = 0.0
    hours_done = 0.0
    clips_done = 0
    t0 = time.time()

    sources = [
        ("expresso", "ylacombe/expresso", None, "train"),
        ("peoples_speech", "MLCommons/peoples_speech", "clean", "train"),
    ]
    print(f"=== [speech] worker={args.worker_id}/{args.num_workers} target={args.target_hours}h next_shard={shard_idx:03d} ===")
    for src_tag, ds_id, cfg, sp in sources:
        if hours_done >= args.target_hours or (args.max_clips_smoke > 0 and clips_done >= args.max_clips_smoke):
            break
        print(f"  Streaming {ds_id} ({cfg or 'default'} / {sp})...")
        ds = load_dataset(ds_id, cfg, split=sp, streaming=True) if cfg else load_dataset(ds_id, split=sp, streaming=True)
        if "audio" in ds.features:
            ds = ds.cast_column("audio", Audio(decode=False))
        for idx, row in enumerate(ds):
            if hours_done >= args.target_hours or (args.max_clips_smoke > 0 and clips_done >= args.max_clips_smoke):
                break
            if idx % args.num_workers != args.worker_id:
                continue
            try:
                raw = row["audio"]["bytes"]
                wav, sr = sf.read(io.BytesIO(raw))
                wav = _resample_mono(wav, sr)
                T = int((len(wav) / AUDIO_SAMPLE_RATE) // 0.5)
                if T < 6 or T > 48:
                    continue
                txt = (row.get("text") or "").strip().lower()
                words = txt.split()
                if len(words) < 3:
                    continue
                cid = f"sp_{src_tag}_w{args.worker_id}_{idx:07d}"
                if cid in val_ids:
                    continue
                tick_texts = [""] * T
                for wi, w in enumerate(words):
                    ti = min(T - 1, int(wi / max(1, len(words)) * T))
                    tick_texts[ti] = (tick_texts[ti] + " " + w).strip()
                _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
                w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
                bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts, max_len=12)
                recs.append(make_mt_record(src_tag, cid, T, None, a_sub4, w_feat, ht, tick_texts, bpe))
                shard_hrs += T * 0.5 / 3600.0
                clips_done += 1
                if clips_done % 100 == 0 or args.max_clips_smoke > 0:
                    print(f"  [sp:{src_tag}] clips={clips_done} hrs={hours_done+shard_hrs:.2f} rss={peak_rss_gb():.2f}GB dt={time.time()-t0:.0f}s", flush=True)
                if shard_hrs >= 5.0:
                    sh_name = f"{prefix}{shard_idx:03d}.pt"
                    hours_done += flush_shard(recs, sh_name, tmp_dir, api, args.repo, args.no_upload)
                    shard_hrs = 0.0
                    shard_idx += 1
            except Exception:
                continue

    if recs:
        sh_name = f"{prefix}{shard_idx:03d}.pt"
        hours_done += flush_shard(recs, sh_name, tmp_dir, api, args.repo, args.no_upload)
    print(f"DONE [speech]: {clips_done} clips, {hours_done:.2f}h, peak_rss={peak_rss_gb():.2f} GB")


def run_text(args, bundle, api: HfApi, existing: Set[str], val_ids: Set[str], tmp_dir: Path):
    """Stream FineWeb-Edu packed at reading / inner-thought pace (4-5 words/0.5s tick, max 14 BPE)."""
    prefix = f"fineweb_v2_mt_w{args.worker_id}_shard_"
    done_idxs = [int(f.split("_shard_")[1].split(".")[0]) for f in existing if f.startswith(prefix)]
    shard_idx = (max(done_idxs) + 1) if done_idxs else 0
    recs: List[dict] = []
    shard_hrs = 0.0
    hours_done = 0.0
    docs_done = 0
    rng = random.Random(2026 + args.worker_id)
    t0 = time.time()

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    print(f"=== [text] worker={args.worker_id}/{args.num_workers} target={args.target_hours}h next_shard={shard_idx:03d} (4-5 words/tick, max 14 BPE) ===")
    for idx, row in enumerate(ds):
        if hours_done >= args.target_hours or (args.max_clips_smoke > 0 and docs_done >= args.max_clips_smoke):
            break
        if idx < 11000:  # skip val + v5 fineweb_mt_shard_00..01
            continue
        if idx % args.num_workers != args.worker_id:
            continue
        words = (row.get("text") or "").strip().split()
        if len(words) < 40:
            continue
        tick_texts, pos = [], 0
        while pos < len(words) and len(tick_texts) < 64:
            k = rng.randint(4, 5)
            tick_texts.append(" ".join(words[pos : pos + k]))
            pos += k
        T = len(tick_texts)
        cid = f"fw2_w{args.worker_id}_{idx:07d}"
        if cid in val_ids:
            continue
        w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
        bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts, max_len=14)
        recs.append(make_mt_record("fineweb_edu", cid, T, None, None, w_feat, ht, tick_texts, bpe))
        shard_hrs += T * 0.5 / 3600.0
        docs_done += 1
        if docs_done % 250 == 0 or args.max_clips_smoke > 0:
            print(f"  [tx] docs={docs_done} hrs={hours_done+shard_hrs:.2f} rss={peak_rss_gb():.2f}GB dt={time.time()-t0:.0f}s", flush=True)
        if shard_hrs >= 25.0:
            sh_name = f"{prefix}{shard_idx:03d}.pt"
            hours_done += flush_shard(recs, sh_name, tmp_dir, api, args.repo, args.no_upload)
            shard_hrs = 0.0
            shard_idx += 1

    if recs:
        sh_name = f"{prefix}{shard_idx:03d}.pt"
        hours_done += flush_shard(recs, sh_name, tmp_dir, api, args.repo, args.no_upload)
    print(f"DONE [text]: {docs_done} docs, {hours_done:.2f}h, peak_rss={peak_rss_gb():.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["finevideo", "speech", "text"], required=True)
    ap.add_argument("--target-hours", type=float, default=100.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--repo", type=str, default="hungphongtrn/mimir-multitoken-2hz")
    ap.add_argument("--dino-bs", type=int, default=256)
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--max-clips-smoke", type=int, default=0)
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    torch.cuda.set_device(args.gpu) if torch.cuda.is_available() else None
    tmp_dir = Path(f"data/tmp_1000h_w{args.worker_id}_{args.source}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    existing: Set[str] = set()
    if not args.no_upload:
        existing = set(api.list_repo_files(args.repo, repo_type="dataset"))
        print(f"Found {len(existing)} existing files in {args.repo}")

    val_ids = load_val_ids(args.repo)
    bundle = load_unimodal_encoders(device=device)

    if args.source == "finevideo":
        run_finevideo(args, bundle, api, existing, val_ids, tmp_dir)
    elif args.source == "speech":
        run_speech(args, bundle, api, existing, val_ids, tmp_dir)
    else:
        run_text(args, bundle, api, existing, val_ids, tmp_dir)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
