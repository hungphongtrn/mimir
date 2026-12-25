"""Turbo multi-GPU streaming 1,000h extractor for Mimir 4V+4A+1W (Vast.ai <1h target).

Key upgrades:
  1. FineVideo 2 non-overlapping 24s segments/video (_s0, _s1) -> reaches 500h with 0 extra downloads.
  2. Fast PyAV numpy RGB decode (target 2 Hz timestamps only) + parallel decode pool.
  3. GPU-side DINOv2 resize + ImageNet normalize in bf16/fp16 (batched across clips).
  4. Batched WavLM-base-plus in bf16 (auto fp16 fallback) -> exact [T, 4, 768] fp16.
  5. Direct parallel HF parquet shard prefetcher for FineVideo (skips val shards 0..5, deletes after use).
  6. Async background batched upload_folder (6 shards = 1 commit) with jitter/backoff on 429/412.

Exact 13-key schema match with hungphongtrn/mimir-multitoken-2hz:
  source, clip_id, is_val, num_ticks, has_v, has_a, has_w,
  v_2x2 [T,4,768] fp16|None, a_sub4 [T,4,768] fp16|None,
  text [T,1,768] fp16, has_text [T] bool, tick_texts, bpe_ids
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import io
import json
import os
import queue
import random
import resource
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import av
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_features_v3 import parse_ts
from mimir.encoders import AUDIO_SAMPLE_RATE, encode_text_ticks, load_unimodal_encoders

EXP_KEYS = [
    "source", "clip_id", "is_val", "num_ticks",
    "has_v", "has_a", "has_w",
    "v_2x2", "a_sub4", "text", "has_text",
    "tick_texts", "bpe_ids",
]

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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def get_amp_dtype(device: str) -> torch.dtype:
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def classify_finevideo(meta: dict) -> str:
    blob = " ".join(
        str(meta.get(k, "")) for k in ("category", "categories", "tags", "title", "description", "content_metadata")
    ).lower()
    sc = sum(1 for kw in SOCIAL_KW if kw in blob)
    pc = sum(1 for kw in PHYS_KW if kw in blob)
    return "physical" if pc > sc else "social"


def encode_bpe_list(tokenizer, tick_texts: List[str], max_len: int = 12) -> List[List[int]]:
    out = []
    eos = tokenizer.eos_token_id or 2
    for s in tick_texts:
        s = (s or "").strip()
        if not s:
            out.append([])
            continue
        ids = tokenizer.encode(s, add_special_tokens=False)[: max_len - 1]
        ids.append(eos)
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


def decode_finevideo_2seg(
    mp4_bytes: bytes,
    meta: dict,
    max_ticks: int = 48,
    min_ticks: int = 12,
    tick_sec: float = 0.5,
) -> List[Tuple[str, List[np.ndarray], np.ndarray, List[str], int]]:
    """Decode up to 2 non-overlapping 24s segments (_s0, _s1) in ONE PyAV open.
    Returns list of (seg_tag, frames_rgb_uint8, wav_f32_16k, tick_texts, T).
    """
    try:
        c = av.open(io.BytesIO(mp4_bytes))
    except Exception:
        return []
    try:
        if not c.streams.video or not c.streams.audio:
            return []
        dur = float(c.duration / av.time_base) if c.duration else 0.0
        max_sec = max_ticks * tick_sec  # 24.0s
        if dur < min_ticks * tick_sec:
            return []
        n_segs = 2 if dur >= 2.0 * max_sec else 1
        total_cap_sec = n_segs * max_sec
        total_ticks = min(int(total_cap_sec // tick_sec), int(dur // tick_sec))
        if total_ticks < min_ticks:
            return []

        target_ts = [(t + 0.5) * tick_sec for t in range(total_ticks)]
        frames: List[Optional[np.ndarray]] = [None] * total_ticks
        resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_SAMPLE_RATE)
        audio_chunks: List[np.ndarray] = []

        nxt = 0
        last_arr: Optional[np.ndarray] = None
        v_stream = c.streams.video[0]
        a_stream = c.streams.audio[0]
        v_stream.thread_type = "AUTO"

        for pkt in c.demux(v_stream, a_stream):
            if pkt.stream.type == "video" and nxt < total_ticks:
                for fr in pkt.decode():
                    if fr.time is None:
                        continue
                    ft = float(fr.time)
                    if ft > total_cap_sec + 0.5:
                        break
                    if ft >= target_ts[nxt] - 0.05:
                        arr = fr.to_ndarray(format="rgb24")
                        last_arr = arr
                        while nxt < total_ticks and ft >= target_ts[nxt] - 0.05:
                            frames[nxt] = arr
                            nxt += 1
            elif pkt.stream.type == "audio":
                for fr in pkt.decode():
                    if fr.time is not None and float(fr.time) > total_cap_sec + 0.5:
                        break
                    for r in resampler.resample(fr):
                        a = r.to_ndarray()
                        audio_chunks.append((a[0] if a.ndim == 2 else a).astype(np.float32))
            if nxt >= total_ticks and audio_chunks and len(audio_chunks) * 1024 >= int(total_cap_sec * AUDIO_SAMPLE_RATE):
                break

        if last_arr is None or not audio_chunks:
            return []
        cur = next((f for f in frames if f is not None), last_arr)
        for i in range(total_ticks):
            if frames[i] is None:
                frames[i] = cur
            else:
                cur = frames[i]

        wav_all = np.concatenate(audio_chunks, axis=0)
        utt_list = []
        for seg in (meta.get("timecoded_text_to_speech") or meta.get("transcript") or []):
            if isinstance(seg, dict):
                utt_list.append((parse_ts(seg.get("start", 0)), str(seg.get("text", ""))))

        out = []
        for si in range(n_segs):
            t0 = si * max_ticks
            t1 = min(total_ticks, (si + 1) * max_ticks)
            T = t1 - t0
            if T < min_ticks:
                continue
            seg_sec = T * tick_sec
            a0 = int(round(t0 * tick_sec * AUDIO_SAMPLE_RATE))
            a_len = int(round(seg_sec * AUDIO_SAMPLE_RATE))
            w_seg = wav_all[a0 : a0 + a_len]
            if len(w_seg) < a_len:
                w_seg = np.pad(w_seg, (0, a_len - len(w_seg)))
            seg_txt = [""] * T
            for st, txt in utt_list:
                ti = int(st // tick_sec) - t0
                if 0 <= ti < T:
                    seg_txt[ti] = (seg_txt[ti] + " " + txt.strip()).strip()
            out.append((f"s{si}", frames[t0:t1], w_seg, seg_txt, T))  # type: ignore[arg-type]
        return out
    except Exception:
        return []
    finally:
        c.close()


@torch.inference_mode()
def encode_vision_gpu_batch(
    bundle,
    clips_frames: List[List[np.ndarray]],
    batch_size: int = 192,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> List[torch.Tensor]:
    """GPU-side resize + ImageNet normalize + batched DINOv2-base 2x2 patch pooling.
    Returns list of [T_i, 4, 768] fp16 CPU tensors.
    """
    device = bundle.device
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    flat_resized: List[torch.Tensor] = []
    lengths: List[int] = []
    for frames in clips_frames:
        lengths.append(len(frames))
        # Group frames of same HxW inside a clip for one vectorized GPU resize
        arr = np.stack(frames, axis=0)  # [T, H, W, 3] uint8
        t_gpu = torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        if t_gpu.shape[2] != 224 or t_gpu.shape[3] != 224:
            t_gpu = F.interpolate(t_gpu, size=(224, 224), mode="bilinear", align_corners=False)
        t_gpu = (t_gpu - mean) / std
        flat_resized.append(t_gpu)

    all_pv = torch.cat(flat_resized, dim=0)  # [sum_T, 3, 224, 224]
    del flat_resized
    g2_chunks = []
    for i in range(0, all_pv.shape[0], batch_size):
        pv = all_pv[i : i + batch_size]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=str(device).startswith("cuda")):
            out = bundle.vision_model(pixel_values=pv).last_hidden_state
        patches = out[:, 5:, :].float()  # drop CLS + 4 registers -> [B, 256, 768]
        B, N, D = patches.shape
        side = int(round(N ** 0.5))
        grid = patches.view(B, side, side, D).permute(0, 3, 1, 2)
        g2 = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)  # [B, 4, 768]
        g2_chunks.append(g2.half().cpu())
    del all_pv
    all_g2 = torch.cat(g2_chunks, dim=0)
    res, pos = [], 0
    for L in lengths:
        res.append(all_g2[pos : pos + L])
        pos += L
    return res


@torch.inference_mode()
def encode_audio_gpu_batch(
    bundle,
    wavs: List[np.ndarray],
    ticks_list: List[int],
    amp_dtype: torch.dtype = torch.bfloat16,
) -> List[torch.Tensor]:
    """Batched WavLM-base-plus in bf16/fp16 -> list of [T_i, 4, 768] fp16 CPU tensors."""
    device = bundle.device
    normed = []
    raw_lens = []
    for w, T in zip(wavs, ticks_list):
        target_len = int(round(T * 0.5 * AUDIO_SAMPLE_RATE))
        ww = np.asarray(w, dtype=np.float32)
        ww = np.pad(ww, (0, max(0, target_len - len(ww))))[:target_len]
        # Match WavLMFeatureExtractor zero-mean unit-var per utterance
        m = float(ww.mean())
        s = float(ww.std())
        ww = (ww - m) / max(s, 1e-5)
        normed.append(ww)
        raw_lens.append(target_len)

    max_len = max(raw_lens)
    B = len(normed)
    x = torch.zeros(B, max_len, dtype=torch.float32, device=device)
    attn_mask = torch.zeros(B, max_len, dtype=torch.long, device=device)
    for bi, (ww, rl) in enumerate(zip(normed, raw_lens)):
        x[bi, :rl] = torch.from_numpy(ww)
        attn_mask[bi, :rl] = 1

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=str(device).startswith("cuda")):
        hidden = bundle.audio_model(input_values=x, attention_mask=attn_mask).last_hidden_state
    hidden_cpu = hidden.float().cpu()
    F_max = hidden_cpu.shape[1]

    out = []
    for bi, (rl, T) in enumerate(zip(raw_lens, ticks_list)):
        F_tot = max(1, min(F_max, int(round(F_max * (rl / max_len)))))
        h = hidden_cpu[bi, :F_tot]
        sub_tot = T * 4
        subs = []
        for s_idx in range(sub_tot):
            st = max(0, min(int(round(s_idx / sub_tot * F_tot)), F_tot - 1))
            en = max(st + 1, min(int(round((s_idx + 1) / sub_tot * F_tot)), F_tot))
            subs.append(h[st:en].mean(dim=0))
        out.append(torch.stack(subs, dim=0).view(T, 4, 768).half())
    return out


class AsyncBatchUploader:
    """Background uploader that batches N shards into 1 HF commit with jitter/backoff on 429/412."""

    def __init__(self, repo: str, staging_dir: Path, upload_batch: int = 6, no_upload: bool = False):
        self.repo = repo
        self.staging_dir = staging_dir
        self.upload_batch = upload_batch
        self.no_upload = no_upload
        self.api = HfApi()
        self._pending: List[Path] = []
        self._exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._futs: List[concurrent.futures.Future] = []
        self.staging_dir.mkdir(parents=True, exist_ok=True)

    def _upload_batch_job(self, paths: List[Path], batch_dir: Path):
        for attempt in range(1, 7):
            try:
                self.api.upload_folder(
                    folder_path=str(batch_dir),
                    repo_id=self.repo,
                    repo_type="dataset",
                    commit_message=f"Add batch of {len(paths)} shards ({paths[0].name}..{paths[-1].name})",
                )
                print(f"  [UPLOADED BATCH] {len(paths)} shards: {paths[0].name}..{paths[-1].name}", flush=True)
                shutil.rmtree(batch_dir, ignore_errors=True)
                return
            except Exception as e:
                msg = str(e)
                wait_s = min(90.0, (2 ** attempt) + random.uniform(1.0, 5.0))
                print(f"  [UPLOAD RETRY {attempt}/6] ({wait_s:.1f}s): {msg[:120]}", flush=True)
                time.sleep(wait_s)
        raise RuntimeError(f"Failed uploading batch {batch_dir} after 6 attempts")

    def submit(self, shard_path: Path):
        if self.no_upload:
            print(f"  [NO-UPLOAD] Saved {shard_path.name} ({shard_path.stat().st_size/1e6:.1f} MB) | peak_rss={peak_rss_gb():.2f} GB", flush=True)
            return
        self._pending.append(shard_path)
        if len(self._pending) >= self.upload_batch:
            self._dispatch()

    def _dispatch(self):
        if not self._pending:
            return
        batch_dir = self.staging_dir / f"batch_{int(time.time()*1000)}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        moved = []
        for p in self._pending:
            dst = batch_dir / p.name
            shutil.move(str(p), str(dst))
            moved.append(dst)
        self._pending.clear()
        self._futs.append(self._exec.submit(self._upload_batch_job, moved, batch_dir))

    def flush(self):
        if not self.no_upload:
            self._dispatch()
            for fut in self._futs:
                fut.result()
            self._futs.clear()
        self._exec.shutdown(wait=True)


def load_val_ids(repo: str) -> Set[str]:
    local_val = Path("data/features_a100_mt/val_mt.pt")
    if not local_val.exists():
        try:
            local_val = Path(hf_hub_download(repo_id=repo, filename="val_mt.pt", repo_type="dataset"))
        except Exception as e:
            print(f"[WARN] Could not load val_mt.pt ({e}); proceeding with empty val_ids")
            return set()
    recs = torch.load(local_val, map_location="cpu", weights_only=False)
    ids = set()
    for r in recs:
        cid = str(r["clip_id"])
        ids.add(cid)
        ids.add(cid.split("_s")[0])
    print(f"Loaded {len(ids)} val IDs (incl. base IDs) to exclude from {local_val}")
    return ids


def _resample_mono(wav: np.ndarray, sr: int, target_sr: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32)
    if sr != target_sr and len(wav) > 0:
        n_out = int(round(len(wav) * target_sr / sr))
        wav = np.interp(np.linspace(0, len(wav) - 1, n_out), np.arange(len(wav)), wav).astype(np.float32)
    return wav


def run_finevideo(args, bundle, uploader: AsyncBatchUploader, existing: Set[str], val_ids: Set[str], tmp_dir: Path, amp_dtype: torch.dtype):
    """Direct parallel parquet shard prefetcher -> 2x24s segments/video -> batched GPU DINOv2 + WavLM."""
    prefix = f"finevideo_w{args.worker_id}_s"
    done_idxs = [int(f.split("_s")[1].split(".")[0]) for f in existing if f.startswith(prefix)]
    shard_idx = (max(done_idxs) + 1) if done_idxs else 0

    api = HfApi()
    all_pq = sorted([f for f in api.list_repo_files("HuggingFaceFV/finevideo", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")])
    # Skip first 6 parquet files as val margin; partition cleanly across workers
    worker_pq = all_pq[6:][args.worker_id :: args.num_workers]
    pq_dir = Path(f"/tmp/mimir_pq_w{args.worker_id}")
    pq_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== [finevideo] worker={args.worker_id}/{args.num_workers} parquets={len(worker_pq)} target={args.target_hours}h next={prefix}{shard_idx:04d}.pt ===")

    pq_q: queue.Queue = queue.Queue(maxsize=2)
    stop_ev = threading.Event()

    def _pq_prefetcher():
        for pq_name in worker_pq:
            if stop_ev.is_set():
                break
            try:
                lp = Path(hf_hub_download(
                    repo_id="HuggingFaceFV/finevideo",
                    filename=pq_name,
                    repo_type="dataset",
                    local_dir=str(pq_dir),
                ))
            except Exception as e:
                print(f"  [PQ WARN] {pq_name}: {e}", flush=True)
                continue
            while not stop_ev.is_set():
                try:
                    pq_q.put((pq_name, lp), timeout=0.5)
                    break
                except queue.Full:
                    continue
        pq_q.put(None)

    # In smoke mode, grab just parquet 0 directly without prefetcher overhead
    if args.max_clips_smoke > 0:
        lp0 = Path(hf_hub_download("HuggingFaceFV/finevideo", all_pq[0], repo_type="dataset", local_dir=str(pq_dir)))
        pq_q.put((all_pq[0], lp0))
        pq_q.put(None)
        pf_thread = None
    else:
        pf_thread = threading.Thread(target=_pq_prefetcher, daemon=True)
        pf_thread.start()

    recs: List[dict] = []
    clips_done = 0
    hours_done = 0.0
    social_cnt = phys_cnt = 0
    t0 = time.time()
    clips_per_shard = 450
    encode_bs = max(1, args.wavlm_bs)

    def _flush_pending_batch(buf_items):
        nonlocal clips_done, shard_idx, hours_done
        if not buf_items:
            return
        cids = [x[0] for x in buf_items]
        frames_l = [x[1] for x in buf_items]
        wavs_l = [x[2] for x in buf_items]
        txts_l = [x[3] for x in buf_items]
        ts_l = [x[4] for x in buf_items]

        v_feats = encode_vision_gpu_batch(bundle, frames_l, batch_size=args.dino_bs, amp_dtype=amp_dtype)
        a_feats = encode_audio_gpu_batch(bundle, wavs_l, ts_l, amp_dtype=amp_dtype)
        for cid, vf, af, tt, T in zip(cids, v_feats, a_feats, txts_l, ts_l):
            wf, ht = encode_text_ticks(bundle, tt, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tt, max_len=12)
            recs.append(make_mt_record("finevideo", cid, T, vf, af, wf, ht, tt, bpe))
            clips_done += 1
        buf_items.clear()

        if len(recs) >= clips_per_shard:
            hrs = sum(r["num_ticks"] for r in recs) * 0.5 / 3600.0
            sh_path = tmp_dir / f"{prefix}{shard_idx:04d}.pt"
            torch.save(recs, sh_path)
            uploader.submit(sh_path)
            hours_done += hrs
            shard_idx += 1
            recs.clear()
            gc.collect()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.decode_workers) as dec_pool:
            while hours_done < args.target_hours:
                if args.max_clips_smoke > 0 and clips_done >= args.max_clips_smoke:
                    break
                pq_item = pq_q.get()
                if pq_item is None:
                    break
                pq_name, lp = pq_item
                try:
                    pf = pq.ParquetFile(lp)
                    row_jobs = []
                    for rg_i in range(pf.num_row_groups):
                        if hours_done >= args.target_hours or (args.max_clips_smoke > 0 and len(row_jobs) >= max(8, args.max_clips_smoke * 2)):
                            break
                        tbl = pf.read_row_group(rg_i, columns=["mp4", "json"])
                        mp4_col = tbl["mp4"].to_pylist()
                        json_col = tbl["json"].to_pylist()
                        for ri, (mb, md) in enumerate(zip(mp4_col, json_col)):
                            if not mb or not md:
                                continue
                            base_id = f"fv_{pq_name.split('-')[1]}_{rg_i:02d}_{ri:03d}"
                            if base_id in val_ids:
                                continue
                            if isinstance(md, str):
                                try:
                                    md = json.loads(md)
                                except Exception:
                                    continue
                            kind = classify_finevideo(md)
                            if args.max_clips_smoke == 0 and kind == "physical" and (phys_cnt + 1) > max(2, social_cnt * 0.55):
                                continue
                            if kind == "social":
                                social_cnt += 1
                            else:
                                phys_cnt += 1
                            row_jobs.append((base_id, mb, md))
                        del tbl

                    buf_items = []
                    futs = [dec_pool.submit(decode_finevideo_2seg, mb, md) for _, mb, md in row_jobs]
                    for (base_id, _, _), fut in zip(row_jobs, futs):
                        segs = fut.result()
                        for seg_tag, frs, wv, tt, T in segs:
                            cid = f"{base_id}_{seg_tag}"
                            if cid in val_ids:
                                continue
                            buf_items.append((cid, frs, wv, tt, T))
                            if len(buf_items) >= encode_bs:
                                _flush_pending_batch(buf_items)
                                dt = max(time.time() - t0, 0.1)
                                print(
                                    f"  [fv w{args.worker_id}] clips={clips_done} ({clips_done/dt:.2f} clips/s, {clips_done*24/3600/dt*3600:.1f} h/hr) "
                                    f"hrs={hours_done:.2f} soc={social_cnt} phy={phys_cnt} rss={peak_rss_gb():.2f}GB",
                                    flush=True,
                                )
                            if args.max_clips_smoke > 0 and clips_done >= args.max_clips_smoke:
                                break
                        if args.max_clips_smoke > 0 and clips_done >= args.max_clips_smoke:
                            break
                    _flush_pending_batch(buf_items)
                    del row_jobs, futs
                finally:
                    lp.unlink(missing_ok=True)
                    gc.collect()
    finally:
        stop_ev.set()
        if pf_thread is not None:
            pf_thread.join(timeout=2.0)

    if recs:
        hrs = sum(r["num_ticks"] for r in recs) * 0.5 / 3600.0
        sh_path = tmp_dir / f"{prefix}{shard_idx:04d}.pt"
        torch.save(recs, sh_path)
        uploader.submit(sh_path)
        hours_done += hrs
        recs.clear()

    uploader.flush()
    shutil.rmtree(pq_dir, ignore_errors=True)
    dt = max(time.time() - t0, 0.1)
    print(f"DONE [finevideo w{args.worker_id}]: {clips_done} clips, {hours_done:.2f}h, {clips_done/dt:.2f} clips/s, peak_rss={peak_rss_gb():.2f} GB")


def run_speech(args, bundle, uploader: AsyncBatchUploader, existing: Set[str], val_ids: Set[str], tmp_dir: Path, amp_dtype: torch.dtype):
    prefix = f"speech_w{args.worker_id}_s"
    done_idxs = [int(f.split("_s")[1].split(".")[0]) for f in existing if f.startswith(prefix)]
    shard_idx = (max(done_idxs) + 1) if done_idxs else 0

    recs: List[dict] = []
    shard_hrs = hours_done = 0.0
    clips_done = 0
    t0 = time.time()
    buf_items = []
    wavlm_bs = max(1, args.wavlm_bs)

    def _flush_audio_batch():
        nonlocal clips_done, shard_hrs, hours_done, shard_idx
        if not buf_items:
            return
        a_feats = encode_audio_gpu_batch(bundle, [x[1] for x in buf_items], [x[3] for x in buf_items], amp_dtype=amp_dtype)
        for (src_tag, _, cid, T, tt), af in zip(buf_items, a_feats):
            wf, ht = encode_text_ticks(bundle, tt, batch_size=64)
            bpe = encode_bpe_list(bundle.text_tokenizer, tt, max_len=12)
            recs.append(make_mt_record(src_tag, cid, T, None, af, wf, ht, tt, bpe))
            shard_hrs += T * 0.5 / 3600.0
            clips_done += 1
        buf_items.clear()
        if shard_hrs >= 5.0:
            sh_path = tmp_dir / f"{prefix}{shard_idx:04d}.pt"
            torch.save(recs, sh_path)
            uploader.submit(sh_path)
            hours_done += shard_hrs
            shard_hrs = 0.0
            shard_idx += 1
            recs.clear()
            gc.collect()

    sources = [
        ("expresso", "ylacombe/expresso", None, "train"),
        ("peoples_speech", "MLCommons/peoples_speech", "clean", "train"),
    ]
    print(f"=== [speech] worker={args.worker_id}/{args.num_workers} target={args.target_hours}h next={prefix}{shard_idx:04d}.pt ===")
    for src_tag, ds_id, cfg, sp in sources:
        if hours_done >= args.target_hours or (args.max_clips_smoke > 0 and clips_done >= args.max_clips_smoke):
            break
        ds = load_dataset(ds_id, cfg, split=sp, streaming=True) if cfg else load_dataset(ds_id, split=sp, streaming=True)
        if "audio" in ds.features:
            ds = ds.cast_column("audio", Audio(decode=False))
        for idx, row in enumerate(ds):
            if hours_done >= args.target_hours or (args.max_clips_smoke > 0 and clips_done >= args.max_clips_smoke):
                break
            if idx % args.num_workers != args.worker_id:
                continue
            try:
                wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
                wav = _resample_mono(wav, sr)
                T = int((len(wav) / AUDIO_SAMPLE_RATE) // 0.5)
                if T < 6 or T > 48:
                    continue
                words = (row.get("text") or "").strip().lower().split()
                if len(words) < 3:
                    continue
                cid = f"sp_{src_tag}_w{args.worker_id}_{idx:07d}"
                if cid in val_ids:
                    continue
                tt = [""] * T
                for wi, w in enumerate(words):
                    ti = min(T - 1, int(wi / max(1, len(words)) * T))
                    tt[ti] = (tt[ti] + " " + w).strip()
                buf_items.append((src_tag, wav, cid, T, tt))
                if len(buf_items) >= wavlm_bs or (args.max_clips_smoke > 0 and len(buf_items) >= args.max_clips_smoke):
                    _flush_audio_batch()
                    if clips_done % 100 == 0 or args.max_clips_smoke > 0:
                        dt = max(time.time() - t0, 0.1)
                        print(f"  [sp:{src_tag}] clips={clips_done} ({clips_done/dt:.1f} clips/s) hrs={hours_done+shard_hrs:.2f} rss={peak_rss_gb():.2f}GB", flush=True)
            except Exception:
                continue
    _flush_audio_batch()
    if recs:
        sh_path = tmp_dir / f"{prefix}{shard_idx:04d}.pt"
        torch.save(recs, sh_path)
        uploader.submit(sh_path)
        hours_done += shard_hrs
        recs.clear()
    uploader.flush()
    print(f"DONE [speech w{args.worker_id}]: {clips_done} clips, {hours_done:.2f}h, peak_rss={peak_rss_gb():.2f} GB")


def run_text(args, bundle, uploader: AsyncBatchUploader, existing: Set[str], val_ids: Set[str], tmp_dir: Path):
    prefix = f"text_w{args.worker_id}_s"
    done_idxs = [int(f.split("_s")[1].split(".")[0]) for f in existing if f.startswith(prefix)]
    shard_idx = (max(done_idxs) + 1) if done_idxs else 0

    recs: List[dict] = []
    shard_hrs = hours_done = 0.0
    docs_done = 0
    rng = random.Random(2026 + args.worker_id)
    t0 = time.time()

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    print(f"=== [text] worker={args.worker_id}/{args.num_workers} target={args.target_hours}h next={prefix}{shard_idx:04d}.pt ===")
    for idx, row in enumerate(ds):
        if hours_done >= args.target_hours or (args.max_clips_smoke > 0 and docs_done >= args.max_clips_smoke):
            break
        if args.max_clips_smoke == 0 and idx < 11000:
            continue
        if idx % args.num_workers != args.worker_id:
            continue
        words = (row.get("text") or "").strip().split()
        if len(words) < 40:
            continue
        tt, pos = [], 0
        while pos < len(words) and len(tt) < 64:
            k = rng.randint(4, 5)
            tt.append(" ".join(words[pos : pos + k]))
            pos += k
        T = len(tt)
        cid = f"fw2_w{args.worker_id}_{idx:07d}"
        if cid in val_ids:
            continue
        wf, ht = encode_text_ticks(bundle, tt, batch_size=64)
        bpe = encode_bpe_list(bundle.text_tokenizer, tt, max_len=14)
        recs.append(make_mt_record("fineweb_edu", cid, T, None, None, wf, ht, tt, bpe))
        shard_hrs += T * 0.5 / 3600.0
        docs_done += 1
        if docs_done % 500 == 0 or args.max_clips_smoke > 0:
            dt = max(time.time() - t0, 0.1)
            print(f"  [tx] docs={docs_done} ({docs_done/dt:.1f} docs/s) hrs={hours_done+shard_hrs:.2f} rss={peak_rss_gb():.2f}GB", flush=True)
        if shard_hrs >= 25.0:
            sh_path = tmp_dir / f"{prefix}{shard_idx:04d}.pt"
            torch.save(recs, sh_path)
            uploader.submit(sh_path)
            hours_done += shard_hrs
            shard_hrs = 0.0
            shard_idx += 1
            recs.clear()
            gc.collect()

    if recs:
        sh_path = tmp_dir / f"{prefix}{shard_idx:04d}.pt"
        torch.save(recs, sh_path)
        uploader.submit(sh_path)
        hours_done += shard_hrs
        recs.clear()
    uploader.flush()
    print(f"DONE [text w{args.worker_id}]: {docs_done} docs, {hours_done:.2f}h, peak_rss={peak_rss_gb():.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["finevideo", "speech", "text"], required=True)
    ap.add_argument("--target-hours", type=float, default=100.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--repo", type=str, default="hungphongtrn/mimir-multitoken-2hz")
    ap.add_argument("--dino-bs", type=int, default=192)
    ap.add_argument("--wavlm-bs", type=int, default=8)
    ap.add_argument("--decode-workers", type=int, default=8)
    ap.add_argument("--upload-batch", type=int, default=6)
    ap.add_argument("--max-clips-smoke", type=int, default=0)
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    amp_dtype = get_amp_dtype(device)

    tmp_dir = Path(f"data/tmp_turbo_w{args.worker_id}_{args.source}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(f"data/staging_w{args.worker_id}_{args.source}")
    uploader = AsyncBatchUploader(args.repo, staging_dir, upload_batch=args.upload_batch, no_upload=args.no_upload)

    existing: Set[str] = set()
    if not args.no_upload:
        existing = set(uploader.api.list_repo_files(args.repo, repo_type="dataset"))
        print(f"Found {len(existing)} existing files in {args.repo}")

    val_ids = load_val_ids(args.repo)
    bundle = load_unimodal_encoders(device=device)
    print(f"Using device={device}, amp_dtype={amp_dtype}, dino_bs={args.dino_bs}, wavlm_bs={args.wavlm_bs}, decode_workers={args.decode_workers}")

    if args.source == "finevideo":
        run_finevideo(args, bundle, uploader, existing, val_ids, tmp_dir, amp_dtype)
    elif args.source == "speech":
        run_speech(args, bundle, uploader, existing, val_ids, tmp_dir, amp_dtype)
    else:
        run_text(args, bundle, uploader, existing, val_ids, tmp_dir)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
