#!/usr/bin/env python3
"""Multi-Layer WavLM-Only Pilot extractor + raw probe for Mimir (mimir-14).

Encoders (both frozen, pure unimodal):
  - Audio: microsoft/wavlm-base-plus with output_hidden_states=True.
    Extracts ONLY Transformer layers [2, 4, 6, 8, 10, 12] (1-indexed; indices into
    hidden_states[0..12]), mean-pooled into 4 x 125ms subframes per 0.5s tick:
      a_ml6: [T, 4, 6, 768] fp16
    a_ml6[:, :, -1, :] is identically WavLM Layer 12 (a_sub4).
  - Vision: facebook/dinov2-with-registers-base single-layer L12 ONLY:
    2x2 spatially pooled patch grid (CLS + 4 registers dropped):
      v_2x2: [T, 4, 768] fp16

Outputs under --out-dir (default data/multilayer_wavlm_pilot):
  - cremad_ml6.pt          exact 1,200 train / 300 val speaker-disjoint CREMA-D split
  - voxparadox_ml6.pt      exact 300 clips (30/task x 10 tasks)
  - train_shards/pilot_ml6_sNNN.pt   ~100 clips per shard (streamed FineVideo)
  - val_ml6.pt             --max-val-clips 100 disjoint video IDs
  - stats_ml6.pt           v / a_ml6 [6,768] / a (L12 shortcut) mean+std
  - raw_l12_vs_ml6_probe.json      from --eval-raw-probe
  - README.md              dataset card (created before --push-hf-repo)

All raw downloads (CREMA-D zip, VoxParadox audio, FineVideo streaming cache,
Shofo metadata/video) are placed in temporary directories and deleted right
after extraction. No large raw dataset is kept on the local 3060 disk.

Usage:
  python scripts/extract_multilayer_wavlm_pilot.py --smoke-test
  CUDA_VISIBLE_DEVICES=3 python scripts/extract_multilayer_wavlm_pilot.py \
      --device cuda:0 --out-dir data/multilayer_wavlm_pilot \
      --max-train-clips 3000 --max-val-clips 100 --max-ticks 32 \
      --eval-raw-probe --push-hf-repo hungphongtrn/mimir-multilayer-wavlm-pilot
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in os.sys.path:
    os.sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in os.sys.path:
    os.sys.path.insert(0, str(ROOT / "scripts"))

WAVLM_MODEL_ID = "microsoft/wavlm-base-plus"
DINOV2_MODEL_ID = "facebook/dinov2-with-registers-base"
CREMAD_REPO = "NoahMartinezXiang/2014_CREMA-D"
VOX_REPO = "IHP-Lab/VoxParadox"
FINEVIDEO_REPO = "HuggingFaceFV/finevideo"
SHOFO_REPO = "Shofo/shofo-talking-head-en"
AUDIO_SAMPLE_RATE = 16000
LATENT_DIM = 768
WAVLM_LAYER_INDICES = (2, 4, 6, 8, 10, 12)  # 1-indexed Transformer layers, hidden_states[idx]
NUM_ML6_LAYERS = len(WAVLM_LAYER_INDICES)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rm_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def atomic_torch_save(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_save(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Frozen encoder helpers (imported lazily so --smoke-test is instant/offline)
# ---------------------------------------------------------------------------

def load_pilot_encoders(device: torch.device) -> dict:
    from transformers import AutoImageProcessor, AutoModel, Wav2Vec2FeatureExtractor

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    vision_processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL_ID)
    vision_model = AutoModel.from_pretrained(DINOV2_MODEL_ID, torch_dtype=dtype).to(device).eval()
    audio_processor = Wav2Vec2FeatureExtractor.from_pretrained(WAVLM_MODEL_ID)
    audio_model = AutoModel.from_pretrained(WAVLM_MODEL_ID, torch_dtype=dtype).to(device).eval()
    for p in vision_model.parameters():
        p.requires_grad_(False)
    for p in audio_model.parameters():
        p.requires_grad_(False)
    return {
        "vision_processor": vision_processor,
        "vision_model": vision_model,
        "audio_processor": audio_processor,
        "audio_model": audio_model,
        "device": device,
    }


@torch.inference_mode()
def encode_vision_2x2(
    enc: dict,
    frames,
    batch_size: int = 48,
) -> torch.Tensor:
    """Frozen DINOv2 L12 only -> 2x2 spatially pooled patches [T, 4, 768] fp16 (CPU)."""
    dev = enc["device"]
    processor, model = enc["vision_processor"], enc["vision_model"]
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    g2s = []
    for i in range(0, len(frames), batch_size):
        inp = processor(images=frames[i : i + batch_size], return_tensors="pt")
        pv = inp["pixel_values"].to(dev, dtype=dtype)
        out = model(pixel_values=pv).last_hidden_state.float()  # [B, 1+4+256, 768]
        patches = out[:, 5:, :]  # drop CLS + 4 registers -> [B, 256, 768]
        B, N, D = patches.shape
        side = int(round(N ** 0.5))
        grid = patches.view(B, side, side, D).permute(0, 3, 1, 2)  # [B,768,16,16]
        g2 = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)  # [B,4,768]
        g2s.append(g2.cpu().half())
    return torch.cat(g2s, dim=0) if g2s else torch.zeros(0, 4, LATENT_DIM, dtype=torch.float16)


def audio_hidden_to_subframes(
    hidden_by_layer: Sequence[torch.Tensor],
    num_ticks: int,
) -> torch.Tensor:
    """Mean-pool each layer's ~50Hz frames into T*4 x 125ms subframes.

    Returns float32 tensor [T, 4, L, 768] on CPU. Matches extract_v6 formula
    exactly (same st/en subframe boundaries as encode_audio_1_and_4).
    """
    sub_tot = num_ticks * 4
    per_layer = []
    for layer_h in hidden_by_layer:
        h = layer_h.float().cpu()
        F_tot = int(h.shape[0])
        if F_tot <= 0:
            raise ValueError("Empty WavLM hidden state")
        subs = []
        for s in range(sub_tot):
            st = max(0, min(int(round(s / sub_tot * F_tot)), F_tot - 1))
            en = max(st + 1, min(int(round((s + 1) / sub_tot * F_tot)), F_tot))
            subs.append(h[st:en].mean(dim=0))
        per_layer.append(torch.stack(subs, dim=0).view(num_ticks, 4, LATENT_DIM))
    return torch.stack(per_layer, dim=2)  # [T, 4, L, 768]


@torch.inference_mode()
def encode_audio_ml6(
    enc: dict,
    wav: np.ndarray,
    num_ticks: int,
    layer_indices: Sequence[int] = WAVLM_LAYER_INDICES,
) -> torch.Tensor:
    """Frozen WavLM multi-layer -> [T, 4, 6, 768] fp16 (CPU)."""
    dev = enc["device"]
    processor, model = enc["audio_processor"], enc["audio_model"]
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    target_len = int(round(num_ticks * 0.5 * AUDIO_SAMPLE_RATE))
    w = np.asarray(wav, dtype=np.float32)
    if w.ndim > 1:
        w = w.mean(axis=-1)
    w = np.pad(w, (0, max(0, target_len - len(w))))[:target_len]
    inp = processor(w, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", padding=False)
    outputs = model(
        input_values=inp["input_values"].to(dev, dtype=dtype),
        output_hidden_states=True,
    )
    hs = outputs.hidden_states
    if hs is None:
        raise RuntimeError("WavLM did not return hidden_states; check transformers version")
    max_idx = max(layer_indices)
    if len(hs) <= max_idx:
        raise RuntimeError(f"WavLM returned {len(hs)} hidden states, need index {max_idx}")
    selected = [hs[idx][0] for idx in layer_indices]
    return audio_hidden_to_subframes(selected, num_ticks).half()


# ---------------------------------------------------------------------------
# Dataset stats accumulator
# ---------------------------------------------------------------------------

class ML6StatsAccumulator:
    """Streaming mean/std over v_2x2 and a_ml6 [T,4,6,768] without holding clips."""

    def __init__(self, num_layers: int = NUM_ML6_LAYERS):
        self.L = int(num_layers)
        self.n_v = 0
        self.v_sum = torch.zeros(LATENT_DIM, dtype=torch.float64)
        self.v_sq = torch.zeros(LATENT_DIM, dtype=torch.float64)
        self.n_a = 0
        self.a_sum = torch.zeros(self.L, LATENT_DIM, dtype=torch.float64)
        self.a_sq = torch.zeros(self.L, LATENT_DIM, dtype=torch.float64)

    def update(self, r: dict) -> None:
        v = r["v_2x2"].float().reshape(-1, LATENT_DIM).double()
        self.n_v += int(v.shape[0])
        self.v_sum += v.sum(dim=0)
        self.v_sq += (v * v).sum(dim=0)
        a = r["a_ml6"].float()  # [T,4,L,768]
        L = min(int(a.shape[2]), self.L)
        a = a[:, :, :L, :].reshape(-1, L, LATENT_DIM).double()
        self.n_a += int(a.shape[0])
        self.a_sum[:L] += a.sum(dim=0)
        self.a_sq[:L] += (a * a).sum(dim=0)

    def finalize(self) -> dict:
        nv = max(self.n_v, 1)
        vm = self.v_sum / nv
        vv = (self.v_sq / nv - vm * vm).clamp(min=1e-8)
        vs = vv.sqrt().clamp(min=1e-4)
        na = max(self.n_a, 1)
        am = self.a_sum / na
        av = (self.a_sq / na - am * am).clamp(min=1e-8)
        as_ = av.sqrt().clamp(min=1e-4)
        return {
            "v_mean": vm.float(),
            "v_std": vs.float(),
            "a_ml6_mean": am.float(),
            "a_ml6_std": as_.float(),
            "a_mean": am[-1].float(),
            "a_std": as_[-1].float(),
            "num_layers": self.L,
            "wavlm_layer_indices": list(WAVLM_LAYER_INDICES),
            "n_v_tokens": int(self.n_v),
            "n_a_tokens": int(self.n_a),
        }


def compute_stats_from_records(records: Sequence[dict]) -> dict:
    acc = ML6StatsAccumulator()
    for r in records:
        acc.update(r)
    return acc.finalize()


def compute_stats_from_shards(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    shards = sorted((out_dir / "train_shards").glob("pilot_ml6_s*.pt"))
    if not shards:
        raise FileNotFoundError(f"No train shards under {out_dir / 'train_shards'}")
    acc = ML6StatsAccumulator()
    for p in shards:
        recs = torch.load(p, map_location="cpu", weights_only=False)
        for r in recs:
            acc.update(r)
        del recs
    stats = acc.finalize()
    atomic_torch_save(stats, out_dir / "stats_ml6.pt")
    log(
        f"[stats] saved stats_ml6.pt from {len(shards)} shards: "
        f"v_mean={tuple(stats['v_mean'].shape)} a_ml6_mean={tuple(stats['a_ml6_mean'].shape)} "
        f"a_mean={tuple(stats['a_mean'].shape)}"
    )
    return stats


# ---------------------------------------------------------------------------
# Source extractors (streaming download -> extract -> delete raw temp)
# ---------------------------------------------------------------------------

def _select_cremad_exact(zf: zipfile.ZipFile, sentence_map: dict, emo_map: dict):
    """Replicate scripts/extract_v7_cremad.py deterministic 1200/300 split exactly."""
    all_vids = [n for n in zf.namelist() if n.endswith((".flv", ".mp4", ".avi", ".mkv"))]
    parsed = []
    for n in all_vids:
        stem = Path(n).stem
        parts = stem.split("_")
        if len(parts) >= 3 and parts[1] in sentence_map and parts[2] in emo_map:
            parsed.append((n, parts[0], parts[1], parts[2]))

    rng = random.Random(42)
    actors = sorted({p[1] for p in parsed})
    rng.shuffle(actors)
    n_val_actors = max(12, int(round(len(actors) * 0.20)))
    val_actors = set(actors[:n_val_actors])
    tr_pool = [p for p in parsed if p[1] not in val_actors]
    va_pool = [p for p in parsed if p[1] in val_actors]
    rng.shuffle(tr_pool)
    rng.shuffle(va_pool)

    def _bal_sample(pool, per_emo):
        cnt = {e: 0 for e in emo_map}
        out = []
        for p in pool:
            if cnt[p[3]] < per_emo:
                out.append(p)
                cnt[p[3]] += 1
        return out

    selected = _bal_sample(tr_pool, 200) + _bal_sample(va_pool, 50)
    rng.shuffle(selected)
    return selected, val_actors


def extract_cremad_ml6(
    out_dir: Path,
    enc: dict,
    force: bool = False,
    max_ticks: int = 32,
) -> dict:
    out_path = Path(out_dir) / "cremad_ml6.pt"
    if out_path.exists() and not force:
        data = torch.load(out_path, map_location="cpu", weights_only=False)
        if len(data.get("train", [])) >= 1200 and len(data.get("val", [])) >= 300:
            log(f"[cremad] skip existing {out_path} ({len(data['train'])}/{len(data['val'])})")
            return data
    from huggingface_hub import hf_hub_download
    from extract_v7_cremad import EMO_MAP, EMO_NAMES, SENTENCE_MAP, decode_video_bytes

    tmp_root = Path(out_dir) / "_tmp_cremad"
    rm_tree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        t0 = time.time()
        log(f"[cremad] downloading {CREMAD_REPO}/CREMA-D.zip into temporary {tmp_root}")
        zip_path = Path(hf_hub_download(
            repo_id=CREMAD_REPO, filename="CREMA-D.zip", repo_type="dataset",
            cache_dir=str(tmp_root / "hf_cache"),
        ))
        log(f"[cremad] downloaded in {time.time()-t0:.1f}s; extracting exact 1200/300 split")
        tr_recs, va_recs = [], []
        with zipfile.ZipFile(zip_path) as zf:
            selected, val_actors = _select_cremad_exact(zf, SENTENCE_MAP, EMO_MAP)
            log(f"[cremad] selected {len(selected)} clips, val_actors={len(val_actors)}")
            for i, (zn, actor, sent_k, emo_k) in enumerate(selected):
                with zf.open(zn) as f:
                    raw = f.read()
                dec = decode_video_bytes(raw)
                if dec is None:
                    continue
                frames, wav, T = dec
                if max_ticks and T > max_ticks:
                    T = int(max_ticks)
                    frames = frames[:T]
                    wav = wav[: int(round(T * 0.5 * AUDIO_SAMPLE_RATE))]
                cid = Path(zn).stem
                v_2x2 = encode_vision_2x2(enc, frames)
                a_ml6 = encode_audio_ml6(enc, wav, T)
                rec = {
                    "clip_id": cid,
                    "actor": actor,
                    "sentence": SENTENCE_MAP[sent_k],
                    "label": int(EMO_MAP[emo_k]),
                    "is_val": actor in val_actors,
                    "num_ticks": int(T),
                    "v_2x2": v_2x2.cpu().half(),
                    "a_ml6": a_ml6.cpu().half(),
                }
                (va_recs if rec["is_val"] else tr_recs).append(rec)
                if (i + 1) % 100 == 0:
                    log(f"[cremad] {i+1}/{len(selected)} clips (tr={len(tr_recs)} va={len(va_recs)})")
        payload = {"train": tr_recs, "val": va_recs, "emo_names": list(EMO_NAMES)}
        atomic_torch_save(payload, out_path)
        log(
            f"[cremad] saved {out_path} train={len(tr_recs)} val={len(va_recs)} "
            f"({out_path.stat().st_size/1e6:.1f} MB)"
        )
        return payload
    finally:
        rm_tree(tmp_root)
        log(f"[cremad] deleted raw temp dir {tmp_root}")
        if enc["device"].type == "cuda":
            torch.cuda.empty_cache()


def _load_wav_16k(path: str) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != AUDIO_SAMPLE_RATE:
        g = np.gcd(int(sr), AUDIO_SAMPLE_RATE)
        wav = resample_poly(wav, AUDIO_SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return wav.astype(np.float32)


def extract_voxparadox_ml6(
    out_dir: Path,
    enc: dict,
    force: bool = False,
    per_task: int = 30,
    max_ticks: int = 40,
) -> List[dict]:
    out_path = Path(out_dir) / "voxparadox_ml6.pt"
    if out_path.exists() and not force:
        data = torch.load(out_path, map_location="cpu", weights_only=False)
        if len(data) >= per_task * 10:
            log(f"[voxparadox] skip existing {out_path} ({len(data)} clips)")
            return data
    from huggingface_hub import hf_hub_download

    tmp_root = Path(out_dir) / "_tmp_vox"
    rm_tree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        t0 = time.time()
        meta_path = Path(hf_hub_download(
            repo_id=VOX_REPO, filename="metadata.jsonl", repo_type="dataset",
            cache_dir=str(tmp_root / "meta_cache"),
        ))
        with open(meta_path) as f:
            all_rows = [json.loads(line) for line in f if line.strip()]
        by_task = defaultdict(list)
        for r in all_rows:
            by_task[r["task_name"]].append(r)
        selected = []
        for task in sorted(by_task.keys()):
            selected.extend(by_task[task][:per_task])
        log(f"[voxparadox] {len(all_rows)} metadata rows -> selected {len(selected)} clips across {len(by_task)} tasks")

        recs = []
        for idx, r in enumerate(selected, 1):
            # Per-clip temporary cache is deleted immediately after reading -> no audio cache build-up.
            clip_cache = tmp_root / "clip_cache"
            rm_tree(clip_cache)
            wav_path = Path(hf_hub_download(
                repo_id=VOX_REPO, filename=r["file_name"], repo_type="dataset",
                cache_dir=str(clip_cache),
            ))
            try:
                wav = _load_wav_16k(str(wav_path))
            finally:
                rm_tree(clip_cache)
            dur = len(wav) / float(AUDIO_SAMPLE_RATE)
            num_ticks = max(1, min(int(max_ticks), int(math.ceil(dur / 0.5))))
            a_ml6 = encode_audio_ml6(enc, wav, num_ticks)
            choices = []
            for k in ["choice_a", "choice_b", "choice_c", "choice_d"]:
                v = r.get(k)
                if v is not None and str(v).strip().lower() != "null" and str(v).strip() != "":
                    choices.append(str(v).strip())
            recs.append({
                "id": r["id"],
                "task_name": r["task_name"],
                "question": r["question"],
                "choices": choices,
                "answer_gt": str(r["answer_gt"]).strip(),
                "adversarial_labels": [str(x).strip() for x in (r.get("adversarial_labels") or [])],
                "a_ml6": a_ml6.cpu().half(),
                "num_ticks": int(num_ticks),
            })
            if idx % 25 == 0 or idx == len(selected):
                log(f"[voxparadox] {idx}/{len(selected)} clips elapsed={time.time()-t0:.1f}s")
        atomic_torch_save(recs, out_path)
        log(f"[voxparadox] saved {out_path} ({len(recs)} clips, {out_path.stat().st_size/1e6:.1f} MB)")
        return recs
    finally:
        rm_tree(tmp_root)
        log(f"[voxparadox] deleted raw temp dir {tmp_root}")
        if enc["device"].type == "cuda":
            torch.cuda.empty_cache()


def _video_from_row(row: dict) -> Tuple[Optional[bytes], dict]:
    b = row.get("mp4") or row.get("video") or row.get("bytes")
    meta = row.get("json") or row.get("meta") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    if b is not None and not isinstance(b, (bytes, bytearray)):
        try:
            b = bytes(b)
        except Exception:
            b = None
    return (bytes(b) if b is not None else None), (meta if isinstance(meta, dict) else {})


def _row_video_id(row: dict, meta: dict, idx: int, mp4: Optional[bytes]) -> str:
    vid = meta.get("video_id") or meta.get("id") or meta.get("@id") or row.get("video_id") or row.get("id")
    if vid:
        return str(vid)
    if mp4:
        return "hash_" + hashlib.sha1(mp4[:8192] + str(len(mp4)).encode()).hexdigest()[:16]
    return f"row_{idx}"


def _extract_one_av_clip(
    enc: dict,
    mp4: bytes,
    max_ticks: int,
    min_ticks: int = 6,
):
    from extract_features_v3 import decode_mp4_va

    dec = decode_mp4_va(mp4, tick_sec=0.5, max_ticks=max_ticks, need_audio=True, min_ticks=min_ticks)
    if dec is None:
        return None
    frames, wav, T = dec
    if wav is None:
        return None
    v_2x2 = encode_vision_2x2(enc, frames)
    a_ml6 = encode_audio_ml6(enc, wav, T)
    return T, v_2x2, a_ml6


def extract_finevideo_ml6(
    out_dir: Path,
    enc: dict,
    max_train_clips: int = 3000,
    max_val_clips: int = 100,
    max_ticks: int = 32,
    clips_per_shard: int = 100,
    force: bool = False,
) -> dict:
    """Stream FineVideo rows one at a time -> encode -> save compact shards.

    Raw parquet/row cache lives in a temporary cache dir that is deleted on exit.
    Resume uses manifest_ml6.json cursor + existing shard counts.
    """
    out_dir = Path(out_dir)
    shards_dir = out_dir / "train_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    val_path = out_dir / "val_ml6.pt"
    manifest_path = out_dir / "manifest_ml6.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if force:
        for p in shards_dir.glob("pilot_ml6_s[0-9][0-9][0-9].pt"):
            p.unlink()
        if val_path.exists():
            val_path.unlink()
        manifest = {}

    tmp_cache = out_dir / "_tmp_finevideo_cache"
    rm_tree(tmp_cache)
    tmp_cache.mkdir(parents=True, exist_ok=True)
    # Ensure datasets streaming cache stays under temp dir when available.
    old_env = {k: os.environ.get(k) for k in ("HF_DATASETS_CACHE", "HF_HUB_CACHE")}
    os.environ["HF_DATASETS_CACHE"] = str(tmp_cache / "datasets")
    os.environ["HF_HUB_CACHE"] = str(tmp_cache / "hub")
    try:
        from datasets import load_dataset

        def _stream():
            return load_dataset(FINEVIDEO_REPO, split="train", streaming=True, cache_dir=str(tmp_cache / "datasets"))

        # ---- 1) Val split (first valid videos; their video_ids excluded from train)
        if val_path.exists() and not force:
            val_recs = torch.load(val_path, map_location="cpu", weights_only=False)
            val_ids = {str(r.get("video_id")) for r in val_recs if r.get("video_id")}
            manifest.setdefault("val_video_ids", sorted(val_ids))
            manifest.setdefault("val_rows_cursor", manifest.get("val_rows_cursor", 0))
            log(f"[finevideo] skip existing val {val_path} ({len(val_recs)} clips)")
        elif max_val_clips <= 0:
            val_recs = []
            val_ids = set()
        else:
            log(f"[finevideo] streaming val ({max_val_clips} clips)")
            val_recs, val_ids, seen = [], set(), set()
            rows_seen = 0
            stream = _stream()
            for idx, row in enumerate(stream):
                rows_seen = idx + 1
                mp4, meta = _video_from_row(row)
                if not mp4:
                    continue
                vid = _row_video_id(row, meta, idx, mp4)
                if vid in seen:
                    continue
                try:
                    out = _extract_one_av_clip(enc, mp4, max_ticks=max_ticks, min_ticks=6)
                except Exception as e:
                    log(f"[finevideo][val] row {idx} decode/encode failed: {e}")
                    out = None
                if out is None:
                    continue
                T, v_2x2, a_ml6 = out
                seen.add(vid)
                val_ids.add(vid)
                val_recs.append({
                    "source": "finevideo",
                    "clip_id": f"fv_val_{len(val_recs):04d}",
                    "video_id": vid,
                    "is_val": True,
                    "num_ticks": int(T),
                    "has_v": True,
                    "has_a": True,
                    "v_2x2": v_2x2.cpu().half(),
                    "a_ml6": a_ml6.cpu().half(),
                })
                if len(val_recs) % 10 == 0 or len(val_recs) == max_val_clips:
                    log(f"[finevideo] val {len(val_recs)}/{max_val_clips} (rows={rows_seen})")
                if len(val_recs) >= max_val_clips:
                    break
                del row, mp4
            atomic_torch_save(val_recs, val_path)
            manifest["val_video_ids"] = sorted(val_ids)
            manifest["val_rows_cursor"] = rows_seen
            manifest.setdefault("train_rows_cursor", rows_seen)
            atomic_json_save(manifest, manifest_path)
            log(f"[finevideo] saved {val_path} ({len(val_recs)} clips)")

        # ---- 2) Train shards (strictly disjoint video_ids from val, resumable)
        existing_shards = sorted(shards_dir.glob("pilot_ml6_s[0-9][0-9][0-9].pt"))
        existing_by_shard = {}
        total_existing = 0
        for p in existing_shards:
            recs = torch.load(p, map_location="cpu", weights_only=False)
            existing_by_shard[p.name] = len(recs)
            total_existing += len(recs)
            del recs
        shard_idx = len(existing_shards)
        total_clips = total_existing

        if max_train_clips <= 0 or total_clips >= max_train_clips:
            log(f"[finevideo] train already complete: {total_clips}/{max_train_clips} clips")
            return {"n_train": total_clips, "n_val": len(val_recs), "shards": len(existing_shards)}

        skip_rows = int(manifest.get("train_rows_cursor", manifest.get("val_rows_cursor", 0)) or 0)
        seen_vids = set(manifest.get("val_video_ids", sorted(val_ids))) if manifest else set(val_ids)
        seen_vids |= set(manifest.get("train_video_ids", []))
        log(
            f"[finevideo] streaming train: existing={total_clips}/{max_train_clips} "
            f"shard_idx={shard_idx} skip_rows={skip_rows}"
        )
        buffer: List[dict] = []
        rows_seen = 0
        stream = _stream()
        t0 = time.time()
        interrupted = False
        try:
            for idx, row in enumerate(stream):
                rows_seen = idx + 1
                if idx < skip_rows:
                    continue
                if total_clips >= max_train_clips:
                    break
                mp4, meta = _video_from_row(row)
                if not mp4:
                    continue
                vid = _row_video_id(row, meta, idx, mp4)
                if vid in seen_vids:
                    continue
                try:
                    out = _extract_one_av_clip(enc, mp4, max_ticks=max_ticks, min_ticks=6)
                except Exception as e:
                    log(f"[finevideo][train] row {idx} decode/encode failed: {e}")
                    out = None
                if out is None:
                    continue
                T, v_2x2, a_ml6 = out
                seen_vids.add(vid)
                buffer.append({
                    "source": "finevideo",
                    "clip_id": f"fv_train_{total_clips:05d}",
                    "video_id": vid,
                    "is_val": False,
                    "num_ticks": int(T),
                    "has_v": True,
                    "has_a": True,
                    "v_2x2": v_2x2.cpu().half(),
                    "a_ml6": a_ml6.cpu().half(),
                })
                total_clips += 1

                if len(buffer) >= clips_per_shard or total_clips >= max_train_clips:
                    shard_path = shards_dir / f"pilot_ml6_s{shard_idx:03d}.pt"
                    atomic_torch_save(buffer, shard_path)
                    log(
                        f"[finevideo] saved {shard_path} ({len(buffer)} clips, "
                        f"{shard_path.stat().st_size/1e6:.1f} MB) total={total_clips}/{max_train_clips} "
                        f"elapsed={time.time()-t0:.1f}s"
                    )
                    manifest.setdefault("shards", []).append({
                        "name": shard_path.name, "n_clips": len(buffer),
                    })
                    manifest["train_rows_cursor"] = rows_seen
                    manifest["train_video_ids"] = sorted(seen_vids)
                    atomic_json_save(manifest, manifest_path)
                    buffer = []
                    shard_idx += 1
                    if enc["device"].type == "cuda":
                        torch.cuda.empty_cache()
                    gc.collect()
                del row, mp4
        except KeyboardInterrupt:
            interrupted = True
            log("[finevideo] interrupted; saved shards are resumable via manifest cursor")
        if buffer and not interrupted:
            shard_path = shards_dir / f"pilot_ml6_s{shard_idx:03d}.pt"
            atomic_torch_save(buffer, shard_path)
            log(f"[finevideo] saved final {shard_path} ({len(buffer)} clips) total={total_clips}/{max_train_clips}")
            manifest.setdefault("shards", []).append({"name": shard_path.name, "n_clips": len(buffer)})
            manifest["train_rows_cursor"] = rows_seen
            manifest["train_video_ids"] = sorted(seen_vids)
            atomic_json_save(manifest, manifest_path)
        manifest["n_train_clips"] = total_clips
        manifest["n_val_clips"] = len(val_recs)
        atomic_json_save(manifest, manifest_path)
        return {"n_train": total_clips, "n_val": len(val_recs), "shards": len(list(shards_dir.glob("pilot_ml6_s[0-9][0-9][0-9].pt")))}
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        rm_tree(tmp_cache)
        log(f"[finevideo] deleted streaming temp cache {tmp_cache}")
        if enc["device"].type == "cuda":
            torch.cuda.empty_cache()


def _fetch_url_bytes(url: str, headers: dict, timeout: int = 40) -> Optional[bytes]:
    import urllib.request
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        return None


def extract_shofo_ml6(
    out_dir: Path,
    enc: dict,
    max_clips: int = 300,
    max_ticks: int = 32,
    clips_per_shard: int = 100,
) -> int:
    """Optional Shofo talking-head paired clips -> pilot_ml6_shofo_sNNN.pt."""
    out_dir = Path(out_dir)
    shards_dir = out_dir / "train_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(shards_dir.glob("pilot_ml6_shofo_s*.pt"))
    done = 0
    for p in existing:
        done += len(torch.load(p, map_location="cpu", weights_only=False))
    if done >= max_clips:
        log(f"[shofo] skip existing shards ({done}/{max_clips})")
        return done
    from huggingface_hub import get_token, hf_hub_download, hf_hub_url
    import pyarrow.parquet as pq
    from extract_features_v3 import parse_vtt_to_ticks

    tmp_root = out_dir / "_tmp_shofo"
    rm_tree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        meta_p = hf_hub_download(
            repo_id=SHOFO_REPO, filename="metadata.parquet", repo_type="dataset",
            cache_dir=str(tmp_root / "meta_cache"),
        )
        tbl = pq.read_table(meta_p, columns=["file_name", "duration_ms", "has_audio", "language", "has_music", "transcript"])
        rows = []
        for i in range(tbl.num_rows):
            if tbl["has_audio"][i].as_py() and tbl["language"][i].as_py() == "en" and not tbl["has_music"][i].as_py():
                tr = tbl["transcript"][i].as_py() or ""
                dms = tbl["duration_ms"][i].as_py() or 0
                if "-->" in tr and 8000 <= dms <= 65000:
                    rows.append((tbl["file_name"][i].as_py(), tr, dms))
        random.Random(42).shuffle(rows)
        tok = get_token()
        headers = {"User-Agent": "mimir-ml6/0.1"}
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        cursor = done
        shard_idx = len(existing)
        total = done
        buffer = []
        for r_fn, vtt, _dms in rows[cursor:]:
            if total >= max_clips:
                break
            b = _fetch_url_bytes(hf_hub_url(SHOFO_REPO, r_fn, repo_type="dataset"), headers, 40)
            if not b:
                continue
            try:
                out = _extract_one_av_clip(enc, b, max_ticks=max_ticks, min_ticks=6)
            except Exception:
                out = None
            if out is None:
                continue
            T, v_2x2, a_ml6 = out
            tick_texts = parse_vtt_to_ticks(vtt, T, tick_sec=0.5)
            buffer.append({
                "source": "shofo",
                "clip_id": f"sh_train_{total:05d}",
                "video_id": r_fn,
                "is_val": False,
                "num_ticks": int(T),
                "has_v": True,
                "has_a": True,
                "v_2x2": v_2x2.cpu().half(),
                "a_ml6": a_ml6.cpu().half(),
                "tick_texts": tick_texts,
            })
            total += 1
            if len(buffer) >= clips_per_shard or total >= max_clips:
                shard_path = shards_dir / f"pilot_ml6_shofo_s{shard_idx:03d}.pt"
                atomic_torch_save(buffer, shard_path)
                log(f"[shofo] saved {shard_path} ({len(buffer)} clips) total={total}/{max_clips}")
                buffer = []
                shard_idx += 1
        if buffer:
            shard_path = shards_dir / f"pilot_ml6_shofo_s{shard_idx:03d}.pt"
            atomic_torch_save(buffer, shard_path)
            log(f"[shofo] saved final {shard_path} ({len(buffer)} clips) total={total}/{max_clips}")
        return total
    finally:
        rm_tree(tmp_root)
        log(f"[shofo] deleted raw temp dir {tmp_root}")
        if enc["device"].type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Raw probe: Raw L12 vs SALMONN-2 MLF concat vs Scalar-Weighted-Sum
# ---------------------------------------------------------------------------

def macro_f1(pred: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = float(((pred == c) & (y == c)).sum())
        fp = float(((pred == c) & (y != c)).sum())
        fn = float(((pred != c) & (y == c)).sum())
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1e-6))
    return float(np.mean(f1s)) if f1s else 0.0


def raw_v_pooled(records: Sequence[dict], stats: dict) -> torch.Tensor:
    vm, vs = stats["v_mean"].float(), stats["v_std"].float().clamp(min=1e-5)
    out = []
    for r in records:
        v = (r["v_2x2"].float() - vm) / vs
        out.append(v.mean(dim=(0, 1)))
    return torch.stack(out, dim=0).float()


def raw_audio_feature_bank(records: Sequence[dict], stats: dict) -> Dict[str, torch.Tensor]:
    """Per-sample pooled audio raw features:
      raw_l12: stats-normalized WavLM L12 mean-pool [N,768]
      raw_ml6: per-layer LayerNorm (SALMONN-2) then concat [N,6*768]
      raw_ml6_layers: per-layer LN pooled layers [N,6,768] (for scalar weighted sum)
    """
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    l12s, ml6s, layers = [], [], []
    for r in records:
        a = r["a_ml6"].float()  # [T,4,L,768]
        if a.ndim != 4:
            raise ValueError(f"raw probe expects a_ml6 [T,4,L,768], got {tuple(a.shape)}")
        L = int(a.shape[2])
        a12 = (a[:, :, -1, :] - am) / as_
        l12s.append(a12.mean(dim=(0, 1)))
        ln_layers = []
        for li in range(L):
            # Per-token LayerNorm over the 768 feature dim (no affine, frozen raw probe)
            ln_layers.append(F.layer_norm(a[:, :, li, :], (LATENT_DIM,)))
        ln = torch.stack(ln_layers, dim=2)  # [T,4,L,768]
        pooled_layers = ln.mean(dim=(0, 1))  # [L,768]
        layers.append(pooled_layers)
        ml6s.append(pooled_layers.reshape(-1))
    return {
        "raw_l12": torch.stack(l12s, 0).float(),
        "raw_ml6": torch.stack(ml6s, 0).float(),
        "raw_ml6_layers": torch.stack(layers, 0).float(),
    }


def _standardize_fit(Xtr: torch.Tensor, Xva: torch.Tensor):
    mu = Xtr.mean(dim=0, keepdim=True)
    sd = Xtr.std(dim=0, keepdim=True).clamp(min=1e-4)
    return (Xtr - mu) / sd, (Xva - mu) / sd, mu, sd


def _make_head(in_dim: int, n_classes: int, head_type: str) -> nn.Module:
    if head_type == "linear":
        return nn.Linear(in_dim, n_classes)
    return nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, n_classes),
    )


def fit_fixed_probe_predict(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    n_classes: int,
    head_type: str = "mlp",
    device: torch.device = torch.device("cpu"),
    epochs: int = 250,
    lr: float = 3e-3,
) -> Tuple[np.ndarray, dict]:
    Xtr, Xva, _, _ = _standardize_fit(X_tr.float(), X_va.float())
    Xtr, Xva = Xtr.to(device), Xva.to(device)
    ytr = y_tr.long().to(device)
    torch.manual_seed(42)
    head = _make_head(int(Xtr.shape[1]), n_classes, head_type).to(device)
    wd = 1.0 if head_type == "linear" else 0.1
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    for ep in range(epochs):
        head.train()
        opt.zero_grad()
        loss = F.cross_entropy(head(Xtr), ytr)
        loss.backward()
        opt.step()
    # Deterministic final trained head (no val-set checkpoint picking -> no val leakage).
    head.eval()
    with torch.inference_mode():
        preds = head(Xva).argmax(dim=-1).detach().cpu().numpy()
    return preds, {"head_type": head_type, "epochs": int(epochs)}


class ScalarWeightedProbe(nn.Module):
    """Learnable scalar weights over L audio layers (softmax) + linear/MLP head."""

    def __init__(self, num_layers: int, n_classes: int, head_type: str = "mlp", has_v: bool = False):
        super().__init__()
        self.num_layers = int(num_layers)
        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers))
        self.has_v = bool(has_v)
        in_dim = LATENT_DIM * (2 if self.has_v else 1)
        self.head = _make_head(in_dim, n_classes, head_type)

    def forward(self, x_layers: torch.Tensor, x_v: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = torch.softmax(self.layer_logits, dim=0).view(1, self.num_layers, 1)
        z = (x_layers * w).sum(dim=1)  # [N,768]
        if self.has_v:
            z = torch.cat([x_v, z], dim=-1)
        return self.head(z)


def fit_scalar_probe_predict(
    Xa_tr: torch.Tensor,
    y_tr: torch.Tensor,
    Xa_va: torch.Tensor,
    n_classes: int,
    Xv_tr: Optional[torch.Tensor] = None,
    Xv_va: Optional[torch.Tensor] = None,
    head_type: str = "mlp",
    device: torch.device = torch.device("cpu"),
    epochs: int = 250,
    lr: float = 3e-3,
) -> Tuple[np.ndarray, dict]:
    # Standardize each layer feature from train stats
    mu = Xa_tr.float().mean(dim=0, keepdim=True)
    sd = Xa_tr.float().std(dim=0, keepdim=True).clamp(min=1e-4)
    Atr = ((Xa_tr.float() - mu) / sd).to(device)
    Ava = ((Xa_va.float() - mu) / sd).to(device)
    Vtr = Vva = None
    if Xv_tr is not None:
        vmu = Xv_tr.float().mean(dim=0, keepdim=True)
        vsd = Xv_tr.float().std(dim=0, keepdim=True).clamp(min=1e-4)
        Vtr = ((Xv_tr.float() - vmu) / vsd).to(device)
        Vva = ((Xv_va.float() - vmu) / vsd).to(device)
    ytr = y_tr.long().to(device)
    torch.manual_seed(42)
    model = ScalarWeightedProbe(int(Atr.shape[1]), n_classes, head_type, has_v=Vtr is not None).to(device)
    wd = 0.1 if head_type == "mlp" else 1.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(Atr, Vtr)
        loss = F.cross_entropy(logits, ytr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        preds = model(Ava, Vva).argmax(dim=-1).detach().cpu().numpy()
        weights = torch.softmax(model.layer_logits, dim=0).detach().cpu().tolist()
    return preds, {"head_type": head_type, "epochs": int(epochs), "layer_weights": weights}


def _eval_crema_probe(
    crema: dict,
    stats: dict,
    device: torch.device,
    epochs: int = 250,
) -> dict:
    tr, va = crema["train"], crema["va"] if "va" in crema else crema["val"]
    n_classes = int(len(crema.get("emo_names", sorted({int(r["label"]) for r in tr}))))
    y_tr = torch.tensor([int(r["label"]) for r in tr], dtype=torch.long)
    y_va = torch.tensor([int(r["label"]) for r in va], dtype=torch.long)
    v_tr, v_va = raw_v_pooled(tr, stats), raw_v_pooled(va, stats)
    b_tr, b_va = raw_audio_feature_bank(tr, stats), raw_audio_feature_bank(va, stats)
    variants = ["raw_l12", "raw_ml6", "raw_scalar_weighted_sum"]
    results = {v: {} for v in variants}
    for variant in variants:
        for cond in ("full", "audio_only"):
            results[variant][cond] = {}
            for probe in ("linear", "mlp"):
                if variant == "raw_scalar_weighted_sum":
                    pred, extra = fit_scalar_probe_predict(
                        b_tr["raw_ml6_layers"], y_tr, b_va["raw_ml6_layers"], n_classes,
                        Xv_tr=v_tr if cond == "full" else None,
                        Xv_va=v_va if cond == "full" else None,
                        head_type=probe, device=device, epochs=epochs,
                    )
                else:
                    Xtr = b_tr[variant] if cond == "audio_only" else torch.cat([v_tr, b_tr[variant]], dim=-1)
                    Xva = b_va[variant] if cond == "audio_only" else torch.cat([v_va, b_va[variant]], dim=-1)
                    pred, extra = fit_fixed_probe_predict(
                        Xtr, y_tr, Xva, n_classes, head_type=probe, device=device, epochs=epochs,
                    )
                yn = y_va.numpy()
                acc = float((pred == yn).mean()) if len(yn) else 0.0
                results[variant][cond][probe] = {
                    "acc": round(acc, 4),
                    "macro_f1": round(macro_f1(pred, yn, n_classes), 4),
                    **extra,
                }
    return {
        "n_train": len(tr),
        "n_val": len(va),
        "n_classes": n_classes,
        "results": results,
    }


def _eval_vox_probe(
    vox: Sequence[dict],
    stats: dict,
    device: torch.device,
    epochs: int = 80,
) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    bank = raw_audio_feature_bank(vox, stats)
    by_task = defaultdict(list)
    for i, r in enumerate(vox):
        by_task[r["task_name"]].append(i)
    variants = ["raw_l12", "raw_ml6", "raw_scalar_weighted_sum"]
    results = {v: {} for v in variants}
    for variant in variants:
        for probe in ("linear", "mlp"):
            per_task = {}
            all_hits, all_n = 0, 0
            for task, idxs in sorted(by_task.items()):
                labels = sorted({str(vox[i]["answer_gt"]).strip() for i in idxs})
                if len(labels) < 2:
                    continue
                l2i = {l: j for j, l in enumerate(labels)}
                y = np.array([l2i[str(vox[i]["answer_gt"]).strip()] for i in idxs])
                counts = np.bincount(y)
                n_splits = min(5, int(counts[counts > 0].min()))
                if n_splits < 2:
                    continue
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                if variant == "raw_scalar_weighted_sum":
                    X = bank["raw_ml6_layers"][idxs]
                else:
                    X = bank[variant][idxs]
                preds = np.zeros_like(y)
                for tr_i, va_i in skf.split(np.zeros(len(y)), y):
                    if variant == "raw_scalar_weighted_sum":
                        ytr = torch.tensor(y[tr_i], dtype=torch.long)
                        yva = torch.tensor(y[va_i], dtype=torch.long)
                        pfold, _ = fit_scalar_probe_predict(
                            X[tr_i], ytr, X[va_i], len(labels),
                            head_type=probe, device=device, epochs=epochs,
                        )
                        preds[va_i] = pfold
                    elif probe == "linear":
                        sc = StandardScaler()
                        Xtr = sc.fit_transform(X[tr_i].numpy())
                        Xva = sc.transform(X[va_i].numpy())
                        try:
                            clf = LogisticRegression(max_iter=500, alpha=2.0)
                        except TypeError:
                            clf = LogisticRegression(max_iter=500, C=0.5)
                        clf.fit(Xtr, y[tr_i])
                        preds[va_i] = clf.predict(Xva)
                    else:
                        ytr = torch.tensor(y[tr_i], dtype=torch.long)
                        pfold, _ = fit_fixed_probe_predict(
                            X[tr_i], ytr, X[va_i], len(labels),
                            head_type="mlp", device=device, epochs=epochs,
                        )
                        preds[va_i] = pfold
                hits = int((preds == y).sum())
                per_task[task] = {"n": int(len(y)), "gt_acc": round(float(hits / max(len(y), 1)), 4)}
                all_hits += hits
                all_n += len(y)
            task_accs = [v["gt_acc"] for k, v in per_task.items() if not k.startswith("_")]
            results[variant][probe] = {
                "n_tasks": len(task_accs),
                "macro_gt_acc": round(float(np.mean(task_accs)), 4) if task_accs else 0.0,
                "overall_gt_acc": round(float(all_hits / max(all_n, 1)), 4),
                "per_task": per_task,
            }
    return results


def run_raw_probe(
    crema_path: Path,
    vox_path: Path,
    stats_path: Optional[Path],
    out_json: Path,
    device: torch.device,
    smoke: bool = False,
) -> dict:
    crema = torch.load(crema_path, map_location="cpu", weights_only=False)
    vox = torch.load(vox_path, map_location="cpu", weights_only=False)
    if stats_path is not None and Path(stats_path).exists():
        stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    else:
        stats = compute_stats_from_records(crema["train"])
        log("[probe] stats_ml6.pt missing -> computed temp stats from crema train")
    crema_epochs = 20 if smoke else 250
    vox_epochs = 12 if smoke else 80
    log(f"[probe] CREMA n={len(crema['train'])}/{len(crema['val'])} variants=raw_l12/raw_ml6/raw_scalar_weighted_sum")
    crema_res = _eval_crema_probe(crema, stats, device, epochs=crema_epochs)
    log(f"[probe] VoxParadox n={len(vox)} tasks={len({r['task_name'] for r in vox})}")
    vox_res = _eval_vox_probe(vox, stats, device, epochs=vox_epochs)
    payload = {
        "title": "Raw WavLM L12 vs SALMONN-2 MLF concat vs Scalar-Weighted-Sum",
        "smoke": bool(smoke),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "raw_l12": "stats-normalized WavLM Layer 12 pooled mean over T*4 slots [768]",
            "raw_ml6": "per-token LayerNorm(768) per layer -> concat 6 layers [4608] -> pooled mean",
            "raw_scalar_weighted_sum": "softmax-learned scalar weights over 6 LN layer pools [768], learned jointly with probe",
            "cremad": "speaker-disjoint 1200/300; Full A+V and Audio-Only; linear & MLP probes",
            "voxparadox": "300 items, 10 tasks, StratifiedKFold per task; linear & MLP probes; macro gt_acc",
        },
        "stats_shapes": {
            "v_mean": list(stats["v_mean"].shape),
            "a_ml6_mean": list(stats["a_ml6_mean"].shape),
            "a_mean": list(stats["a_mean"].shape),
        },
        "cremad": crema_res,
        "voxparadox": vox_res,
    }
    atomic_json_save(payload, out_json)
    log(f"[probe] saved {out_json}")
    return payload


# ---------------------------------------------------------------------------
# HF dataset card + upload
# ---------------------------------------------------------------------------

def write_dataset_card(out_dir: Path, repo_id: str = "mimir-multilayer-wavlm-pilot") -> Path:
    card = f"""---
license: other
tags:
  - multimodal
  - audio-visual
  - wavlm
  - dinov2
---

# Mimir Multi-Layer WavLM-Only Pilot

Compact pilot features for the 37M pure-AV delta-flow bakeoff (mimir-14).

## Encoders (frozen)
- **WavLM** `microsoft/wavlm-base-plus` (`output_hidden_states=True`), Transformer layers **[2, 4, 6, 8, 10, 12]** (1-indexed), mean-pooled into 4 x 125 ms (8 Hz) subframes per 0.5 s tick:
  `a_ml6: [T, 4, 6, 768] fp16`. `a_ml6[:, :, -1, :]` is identically WavLM Layer 12 (`a_sub4`).
- **DINOv2** `facebook/dinov2-with-registers-base` **single-layer L12 only**, 2x2 spatially pooled patches (CLS + 4 registers dropped):
  `v_2x2: [T, 4, 768] fp16`.

## Files
- `cremad_ml6.pt`: 1,200 train / 300 val speaker-disjoint CREMA-D clips (6 emotions).
- `voxparadox_ml6.pt`: 300 VoxParadox clips (30/task x 10 tasks) with metadata.
- `train_shards/pilot_ml6_sNNN.pt`: ~100 paired FineVideo video+audio clips per shard, max 32 ticks (16 s), min 6 ticks.
- `val_ml6.pt`: 100 paired FineVideo clips, strictly disjoint video IDs from train.
- `stats_ml6.pt`: `v_mean/v_std [768]`, `a_ml6_mean/a_ml6_std [6,768]`, `a_mean/a_std [768]` (shortcut to layer -1 = Layer 12).
- `raw_l12_vs_ml6_probe.json`: Raw WavLM L12 vs SALMONN-2 per-layer LN+concat vs Scalar-Weighted-Sum probe results.

Repo: `{repo_id}`.
"""
    p = Path(out_dir) / "README.md"
    p.write_text(card)
    return p


def push_hf_repo(out_dir: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    out_dir = Path(out_dir)
    write_dataset_card(out_dir, repo_id=repo_id)
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(out_dir),
        commit_message="Upload Mimir multi-layer WavLM-only pilot dataset",
        ignore_patterns=["_tmp*", "*.tmp*", "**/__pycache__/*", ".DS_Store"],
    )
    log(f"[hf] pushed {out_dir} -> https://huggingface.co/datasets/{repo_id}")


# ---------------------------------------------------------------------------
# Smoke test (offline, synthetic, seconds)
# ---------------------------------------------------------------------------

def _synthetic_records(n: int, labels: Sequence[int], T: int = 4, seed: int = 0, video_prefix: str = "syn"):
    g = torch.Generator().manual_seed(seed)
    recs = []
    L = NUM_ML6_LAYERS
    for i in range(n):
        y = int(labels[i % len(labels)])
        v = torch.randn(T, 4, LATENT_DIM, generator=g)
        a = torch.randn(T, 4, L, LATENT_DIM, generator=g)
        # inject class-dependent structure so probes have signal
        v += 0.25 * y
        a[:, :, 1, :] += 0.20 * y
        a[:, :, -1, :] += 0.20 * y
        recs.append({
            "clip_id": f"{video_prefix}_{i:04d}",
            "source": video_prefix,
            "video_id": f"{video_prefix}_vid_{i}",
            "actor": f"actor_{i % 6}",
            "sentence": f"sent_{i % 3}",
            "label": y,
            "is_val": False,
            "num_ticks": T,
            "has_v": True,
            "has_a": True,
            "v_2x2": v.half(),
            "a_ml6": a.half(),
        })
    return recs


def run_smoke_test(out_dir: Path) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    L = NUM_ML6_LAYERS
    T = 4
    # 1) Shape + subframe helper check on synthetic hidden states
    fake_hidden = [torch.randn(17, LATENT_DIM) for _ in range(L)]
    subs = audio_hidden_to_subframes(fake_hidden, num_ticks=T)
    assert subs.shape == (T, 4, L, LATENT_DIM), subs.shape
    # Layer -1 slice is exactly the L12 subframe output
    assert torch.allclose(subs[:, :, -1, :], audio_hidden_to_subframes([fake_hidden[-1]], T)[:, :, 0, :])

    # 2) Synthetic CREMA/Vox/shards + stats
    labels = [i % 6 for i in range(24)]
    crema_tr = _synthetic_records(24, labels, T=T, seed=1, video_prefix="crema")
    crema_va = _synthetic_records(12, labels, T=T, seed=2, video_prefix="crema_val")
    for i, r in enumerate(crema_va):
        r["is_val"] = True
        r["actor"] = f"val_actor_{i % 3}"
    crema = {"train": crema_tr, "val": crema_va, "emo_names": ["A", "B", "C", "D", "E", "F"]}
    atomic_torch_save(crema, out_dir / "cremad_ml6.pt")

    vox = []
    for task_i in range(10):
        for j in range(6):
            r = _synthetic_records(1, [j % 2], T=T, seed=100 + task_i * 10 + j, video_prefix=f"vox_{task_i}")[0]
            vox.append({
                "id": f"task{task_i}__{j}", "task_name": f"task_{task_i:02d}",
                "question": "q", "choices": ["a", "b"],
                "answer_gt": ["a", "b"][j % 2], "adversarial_labels": [],
                "a_ml6": r["a_ml6"], "num_ticks": T,
            })
    atomic_torch_save(vox, out_dir / "voxparadox_ml6.pt")

    val_recs = _synthetic_records(4, labels, T=T, seed=3, video_prefix="fv_val")
    for r in val_recs:
        r["is_val"] = True
    atomic_torch_save(val_recs, out_dir / "val_ml6.pt")
    shard_recs = _synthetic_records(4, labels, T=T, seed=4, video_prefix="fv")
    (out_dir / "train_shards").mkdir(parents=True, exist_ok=True)
    atomic_torch_save(shard_recs, out_dir / "train_shards" / "pilot_ml6_s000.pt")

    stats = compute_stats_from_records(shard_recs)
    assert stats["v_mean"].shape == (LATENT_DIM,)
    assert stats["a_ml6_mean"].shape == (L, LATENT_DIM)
    assert stats["a_mean"].shape == (LATENT_DIM,)
    assert torch.allclose(stats["a_mean"], stats["a_ml6_mean"][-1])
    assert torch.allclose(stats["a_std"], stats["a_ml6_std"][-1])
    atomic_torch_save(stats, out_dir / "stats_ml6.pt")

    # 3) Raw probe mathematics on synthetic tensors
    probe = run_raw_probe(
        out_dir / "cremad_ml6.pt", out_dir / "voxparadox_ml6.pt",
        out_dir / "stats_ml6.pt", out_dir / "raw_l12_vs_ml6_probe.json",
        device=torch.device("cpu"), smoke=True,
    )
    # sanity checks
    assert probe["cremad"]["results"]["raw_ml6"]["full"]["linear"]["acc"] >= 0.0
    assert probe["voxparadox"]["raw_l12"]["linear"]["n_tasks"] == 10
    for variant in ("raw_l12", "raw_ml6", "raw_scalar_weighted_sum"):
        for probe_name in ("linear", "mlp"):
            v = probe["voxparadox"][variant][probe_name]
            assert 0.0 <= v["macro_gt_acc"] <= 1.0
    log(
        f"[smoke] OK in {time.time()-t0:.1f}s: shapes v_2x2=[T,4,768], "
        f"a_ml6=[T,4,{L},768], stats={tuple(stats['a_ml6_mean'].shape)}, "
        f"probe resolved raw_l12/raw_ml6/raw_scalar_weighted_sum"
    )
    return probe


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multi-layer WavLM-only pilot extractor + raw probe")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-train-clips", type=int, default=3000)
    ap.add_argument("--max-val-clips", type=int, default=100)
    ap.add_argument("--max-ticks", type=int, default=32)
    ap.add_argument("--clips-per-shard", type=int, default=100)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval-sets", action="store_true")
    ap.add_argument("--include-shofo", action="store_true")
    ap.add_argument("--eval-raw-probe", action="store_true")
    ap.add_argument("--push-hf-repo", default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.smoke_test:
        out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="ml6_smoke_"))
        run_smoke_test(out_dir)
        return

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "data" / "multilayer_wavlm_pilot")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    log(f"[main] device={device} out_dir={out_dir}")

    enc = None
    if not args.skip_eval_sets:
        enc = load_pilot_encoders(device)
        extract_cremad_ml6(out_dir, enc, force=args.force, max_ticks=args.max_ticks)
        extract_voxparadox_ml6(out_dir, enc, force=args.force)
    if not args.skip_train:
        if enc is None:
            enc = load_pilot_encoders(device)
        extract_finevideo_ml6(
            out_dir, enc,
            max_train_clips=args.max_train_clips,
            max_val_clips=args.max_val_clips,
            max_ticks=args.max_ticks,
            clips_per_shard=args.clips_per_shard,
            force=args.force,
        )
        if args.include_shofo:
            extract_shofo_ml6(out_dir, enc, max_clips=args.max_train_clips, max_ticks=args.max_ticks, clips_per_shard=args.clips_per_shard)
        if any((out_dir / "train_shards").glob("pilot_ml6_s*.pt")):
            compute_stats_from_shards(out_dir)

    if args.eval_raw_probe:
        crema_p = out_dir / "cremad_ml6.pt"
        vox_p = out_dir / "voxparadox_ml6.pt"
        # If only --skip-eval-sets was passed but files exist in out_dir, use them; else error clearly.
        if not crema_p.exists() or not vox_p.exists():
            raise FileNotFoundError(
                f"--eval-raw-probe needs {crema_p} and {vox_p}; run without --skip-eval-sets first"
            )
        stats_p = out_dir / "stats_ml6.pt"
        if not stats_p.exists():
            shards = sorted((out_dir / "train_shards").glob("pilot_ml6_s*.pt"))
            if shards:
                compute_stats_from_shards(out_dir)
        run_raw_probe(crema_p, vox_p, stats_p, out_dir / "raw_l12_vs_ml6_probe.json", device, smoke=False)

    if args.push_hf_repo:
        push_hf_repo(out_dir, args.push_hf_repo)


if __name__ == "__main__":
    main()
