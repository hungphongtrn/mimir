#!/usr/bin/env python3
"""Mimir v15 local RTX 3060 prototype: Cross-Modal Masked Predictive Flow A/B.

Implements mimir-21:
  - Pulls a small (<1.5 GB) real-world A+V subset of the private HF WDS repo
    hungphongtrn/mimir-av-webdataset into data/wds_3060_pilot/ (realtalk_val,
    realtalk, seamless_interaction, finevideo).
  - Pre-extracts frozen DINOv2 patches + 13-layer WavLM frames once (held in RAM)
    so both arms train on the exact same clips/features with zero encoder cost.
  - Trains two iso-compute arms (1,000 steps, global BS 16, SmolLM2-135M,
    Foveal v2 4-vis/12 Hz, 13L WavLM MLF, modality-decoupled norm, delta flow,
    audio_ml_recon=0.25, audio_skip_inject_layer=15, freeze backbone 150 steps):
      Arm 0 control_unimodal: cross_modal_masked_flow=False, drop_text_input_prob=0
      Arm 1 xmodal_masked_flow: cross_modal_masked_flow=True, xmodal_flow_weight=0.5,
            drop_text_input_prob=0.5 (applied on A/V-dropped clips)
  - Evaluates both arms on all 96 held-out realtalk_val clips:
      PPL Full / Blind / Deaf / Deaf+NoTextIn
      V->dA and A->dV cross-modal flow losses + copy baselines
      Zero-shot Cross-Modal Surprise (Match vs Swap & Sync vs ±2.5s Shift)
        pairwise accuracy + AUROC for both directions, fixed flow noise seed
      V<->A retrieval R@1/R@5 (clip-level and within-clip tick-level cosine)
      a_recon non-regression
  - Writes docs/results/mimir21_3060_xmodal_masked_flow_ab.json with W&B logging.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from transformers import AutoTokenizer  # noqa: E402
from mimir.model_v12_live import MimirV12Live  # noqa: E402
from mimir import wds_format as wf  # noqa: E402
from mimir.wds_dataset import (  # noqa: E402
    _scan_tar_meta_local,
    build_pretrain_sample,
    resolve_hf_token,
)

HF_REPO = "hungphongtrn/mimir-av-webdataset"
VAL_DATASET = "realtalk_val"
TRAIN_DATASETS = ("realtalk", "seamless_interaction", "finevideo")
SHIFT_SECONDS = 2.5


def log(msg: str) -> None:
    print(f"[mimir21] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Small private HF WDS subset (<1.5 GB)
# ---------------------------------------------------------------------------
def subset_selection(rows: List[Tuple[str, int]]) -> List[str]:
    """Deterministic <1.5 GB subset selection matching mimir-21 brief.

    rows: list of (repo_path, size_bytes) for pretrain/*.tar files.
    """
    sel: List[str] = []
    val = sorted([p for p, _ in rows if p.startswith("pretrain/realtalk_val/") and p.endswith(".tar")])
    if not val:
        raise RuntimeError("realtalk_val tar not found in HF repo listing")
    sel.append(val[0])
    rt = sorted(
        [(p, s) for p, s in rows if p.startswith("pretrain/realtalk/")],
        key=lambda x: (abs(x[1] - 295_000_000), x[0]),
    )
    sel.extend(p for p, _ in rt[:2])
    sm = sorted(
        [
            (p, s)
            for p, s in rows
            if p.startswith("pretrain/seamless_interaction/") and "-p" not in Path(p).name
        ],
        key=lambda x: (abs(x[1] - 30_000_000), x[0]),
    )
    sel.extend(p for p, _ in sm[:10])
    fv = sorted(
        [(p, s) for p, s in rows if p.startswith("pretrain/finevideo/")],
        key=lambda x: (x[1], x[0]),
    )
    sel.extend(p for p, _ in fv[:10])
    return sel


def build_local_indexes(root: Path) -> None:
    pretrain = root / "pretrain"
    if not pretrain.is_dir():
        raise FileNotFoundError(f"Missing {pretrain}")
    for ds_dir in sorted(pretrain.iterdir()):
        if not ds_dir.is_dir() or not list(ds_dir.glob("*.tar")):
            continue
        idx_path = ds_dir / "index.json"
        entries = []
        for p in sorted(ds_dir.glob("*.tar")):
            entries.append(_scan_tar_meta_local(p))
        entries.sort(key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))))
        idx_path.write_text(json.dumps({"shards": entries}), encoding="utf-8")


def ensure_subset(root: Path, token_file: Optional[str] = None) -> List[dict]:
    pretrain = root / "pretrain"
    have = [p for p in pretrain.rglob("*.tar")] if pretrain.is_dir() else []
    if not have:
        log(f"Downloading <1.5 GB HF WDS subset from {HF_REPO} -> {root}")
        from huggingface_hub import HfApi, hf_hub_download

        token = resolve_hf_token()
        if token_file:
            cand = Path(token_file).expanduser().read_text().strip()
            if cand:
                token = cand
        if not token:
            raise RuntimeError(
                "Private HF repo requires a valid token: pass --hf-token-file or set HF_TOKEN"
            )
        api = HfApi(token=token)
        rows: List[Tuple[str, int]] = []
        for f in api.list_repo_tree(HF_REPO, repo_type="dataset", recursive=True):
            if not hasattr(f, "size"):
                continue
            p = str(f.path)
            if p.endswith(".tar"):
                rows.append((p, int(f.size)))
        sel = subset_selection(rows)
        size_map = dict(rows)
        total = sum(size_map[p] for p in sel)
        if total > 1_500_000_000:
            raise RuntimeError(f"Selected subset {total/1e9:.3f} GB exceeds 1.5 GB budget")
        for p in sel:
            dest = root / p
            if dest.exists() and dest.stat().st_size == size_map[p]:
                continue
            log(f"  downloading {p} ({size_map[p]/1e6:.1f} MB)")
            hf_hub_download(
                repo_id=HF_REPO, filename=p, repo_type="dataset",
                local_dir=str(root), token=token,
            )
    build_local_indexes(root)
    files = sorted(pretrain.rglob("*.tar"))
    total_bytes = sum(p.stat().st_size for p in files)
    if total_bytes > 1_800_000_000:
        raise RuntimeError(
            f"Local data/wds_3060_pilot is {total_bytes/1e9:.2f} GB (>1.8 GB cap); clean it up"
        )
    per_ds: Dict[str, dict] = {}
    for ds_dir in sorted(pretrain.iterdir()):
        if ds_dir.is_dir() and (ds_dir / "index.json").exists():
            idx = json.loads((ds_dir / "index.json").read_text())
            per_ds[ds_dir.name] = {
                "shards": len(idx.get("shards", [])),
                "clips_in_metadata": int(sum(e.get("n_clips", 0) for e in idx.get("shards", []))),
                "files": [e.get("file") for e in idx.get("shards", [])],
            }
    return {
        "root": str(root),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_bytes / 1e9, 3),
        "per_dataset": per_ds,
    }


# ---------------------------------------------------------------------------
# 2. Pre-extraction with frozen DINOv2 + 13L WavLM (matches live parity)
# ---------------------------------------------------------------------------
def _build_extractor(args, device: torch.device) -> MimirV12Live:
    return MimirV12Live(
        hf_model_name=args.llm,
        grad_checkpoint=False,
        load_frozen_encoders=True,
        vision_resampler="v2",
        audio_target_hz=12.0,
        vision_num_queries=4,
        vision_pool_mode="fovea",
        audio_num_layers=13,
        audio_ml_target_mode="all",
        audio_ml_sample_layers=3,
        audio_ml_recon_weight=0.25,
        audio_ml_residual_skip=True,
        audio_skip_inject_layer=15,
        encoder_dtype=torch.bfloat16,
    ).to(device).eval()


def _iter_ds_clips(root: Path, ds: str, tokenizer):
    """Yield decoded real A+V 20-tick pretrain samples from one local dataset."""
    ds_dir = root / "pretrain" / ds
    if not ds_dir.is_dir():
        return
    for tar in sorted(ds_dir.glob("*.tar")):
        with open(tar, "rb") as f:
            for raw in wf.iter_tar_samples_fileobj(f, mode="r|"):
                meta = raw.get("meta")
                if not isinstance(meta, dict):
                    continue
                if not (bool(meta.get("has_vision", False)) and bool(meta.get("has_audio", False))):
                    continue
                if str(meta.get("dataset", ds)) != ds:
                    continue
                sample = build_pretrain_sample(raw, tokenizer, mp4_size=224)
                if sample is None:
                    continue
                if sample["frames"] is None or sample["wav"] is None:
                    continue
                yield sample


def pre_extract_clips(args, device: torch.device, tokenizer) -> Tuple[List[dict], List[dict], dict]:
    root = Path(args.data_dir)
    extractor = _build_extractor(args, device)

    # ---- Train clips: fixed count per dataset, deterministic seed ----
    train_per_ds = max(1, int(args.train_clips) // len(TRAIN_DATASETS))
    train_clips: List[dict] = []
    seen_ids = set()
    t0 = time.time()
    for ds in TRAIN_DATASETS:
        got = 0
        for sample in _iter_ds_clips(root, ds, tokenizer):
            if got >= train_per_ds:
                break
            cid = f"{ds}:{sample['clip_id']}"
            if cid in seen_ids:
                continue
            T = int(sample["num_ticks"])
            if T != 20 or sample["frames"].shape[0] != T:
                continue
            frames = sample["frames"].float().to(device, non_blocking=True)
            wav = sample["wav"].float().to(device, non_blocking=True)
            with torch.no_grad():
                v_patches, _ = extractor.extract_live_vision(frames)
                a_ml13 = extractor.extract_live_audio_ml13(wav.unsqueeze(0), T)[0]
            train_clips.append({
                "clip_id": cid,
                "dataset": ds,
                "T": T,
                "tick_text_ids": sample["tick_text"],
                "v_patches": v_patches.to(torch.float16).cpu().contiguous(),
                "a_ml13": a_ml13.to(torch.float16).cpu().contiguous(),
            })
            seen_ids.add(cid)
            got += 1
            if got % 25 == 0:
                log(f"  extract train {ds}: {got}/{train_per_ds} (elapsed {time.time()-t0:.0f}s)")
        log(f"  extracted train {ds}: {got}/{train_per_ds}")

    # ---- Held-out realtalk_val: ALL 96 clips + shifted-audio features ----
    val_clips: List[dict] = []
    for sample in _iter_ds_clips(root, VAL_DATASET, tokenizer):
        if args.limit_val_clips > 0 and len(val_clips) >= args.limit_val_clips:
            break
        cid = f"{VAL_DATASET}:{sample['clip_id']}"
        if cid in seen_ids:
            raise RuntimeError(f"Leakage: val clip {cid} also appears in train selection")
        T = int(sample["num_ticks"])
        frames = sample["frames"].float().to(device, non_blocking=True)
        wav = sample["wav"].float().to(device, non_blocking=True)
        idx = len(val_clips)
        shift_s = SHIFT_SECONDS if (idx % 2 == 0) else -SHIFT_SECONDS
        shift_n = int(round(shift_s * 16000.0))
        wav_shift = torch.roll(wav, shifts=shift_n, dims=0)
        with torch.no_grad():
            v_patches, _ = extractor.extract_live_vision(frames)
            a_ml13 = extractor.extract_live_audio_ml13(wav.unsqueeze(0), T)[0]
            a_ml13_shift = extractor.extract_live_audio_ml13(wav_shift.unsqueeze(0), T)[0]
        val_clips.append({
            "clip_id": cid,
            "T": T,
            "tick_text_ids": sample["tick_text"],
            "v_patches": v_patches.to(torch.float16).cpu().contiguous(),
            "a_ml13": a_ml13.to(torch.float16).cpu().contiguous(),
            "a_ml13_shift": a_ml13_shift.to(torch.float16).cpu().contiguous(),
            "shift_s": shift_s,
        })
        if (len(val_clips)) % 24 == 0:
            log(f"  extract val {len(val_clips)} clips (elapsed {time.time()-t0:.0f}s)")

    log(f"Extraction complete: train={len(train_clips)} val={len(val_clips)} in {time.time()-t0:.1f}s")
    if args.limit_val_clips <= 0 and len(val_clips) != 96:
        raise RuntimeError(f"Expected all 96 realtalk_val clips, got {len(val_clips)}")
    # Deterministic shuffle of train clips with fixed seed (same both arms).
    rng = random.Random(args.seed + 17)
    rng.shuffle(train_clips)
    for c in train_clips:
        if c["clip_id"] in {v["clip_id"] for v in val_clips}:
            raise RuntimeError(f"Val leakage detected: {c['clip_id']}")
    meta = {
        "train_clips": len(train_clips),
        "val_clips": len(val_clips),
        "train_per_dataset": {
            ds: sum(1 for c in train_clips if c["dataset"] == ds) for ds in TRAIN_DATASETS
        },
    }
    del extractor
    gc.collect()
    torch.cuda.empty_cache()
    return train_clips, val_clips, meta


# ---------------------------------------------------------------------------
# 3. Model / batching / training helpers
# ---------------------------------------------------------------------------
def build_model(args: MimirV12Live, device: torch.device) -> MimirV12Live:
    model = MimirV12Live(
        hf_model_name=args.llm,
        grad_checkpoint=bool(args.grad_checkpoint),
        load_frozen_encoders=False,
        vision_resampler="v2",
        audio_target_hz=12.0,
        vision_num_queries=4,
        vision_pool_mode="fovea",
        modality_decoupled_norm=True,
        delta_flow_target=True,
        flow_horizons="1",
        audio_num_layers=13,
        audio_ml_target_mode="all",
        audio_ml_sample_layers=3,
        audio_ml_recon_weight=0.25,
        audio_ml_residual_skip=True,
        audio_skip_inject_layer=15,
        encoder_dtype=torch.bfloat16,
    ).to(device)
    return model


def _collate_batch(clips: Sequence[dict], indices: Sequence[int], device: torch.device):
    sel = [clips[i] for i in indices]
    v_patches_list = [c["v_patches"].to(device, non_blocking=True) for c in sel]
    T_max = max(int(c["T"]) for c in sel)
    D = 768
    a_ml13 = torch.zeros((len(sel), T_max * 6, 13, D), dtype=torch.float16, device=device)
    for k, c in enumerate(sel):
        a = c["a_ml13"].to(device, non_blocking=True)
        a_ml13[k, : a.shape[0]] = a
    ticks = [int(c["T"]) for c in sel]
    tick_text = [c["tick_text_ids"] for c in sel]
    return v_patches_list, a_ml13, ticks, tick_text


def _single_forward(
    model: MimirV12Live,
    device: torch.device,
    v_patches: torch.Tensor,
    a_ml13: torch.Tensor,
    tick_text_ids,
    T: int,
    eot_id: int,
    *,
    drop_v: bool = False,
    drop_a: bool = False,
    drop_text_in: bool = False,
    cross_modal: bool = True,
    seed: Optional[int] = None,
    max_seq_len: int = 768,
    avail_v: bool = True,
    avail_a: bool = True,
):
    if seed is not None:
        torch.manual_seed(int(seed))
    B = 1
    dv = torch.full((B,), 1 if drop_v else 0, dtype=torch.bool, device=device)
    da = torch.full((B,), 1 if drop_a else 0, dtype=torch.bool, device=device)
    dt = torch.full((B,), 1 if drop_text_in else 0, dtype=torch.bool, device=device) if drop_text_in else None
    av = torch.full((B,), 1 if avail_v else 0, dtype=torch.bool, device=device)
    aa = torch.full((B,), 1 if avail_a else 0, dtype=torch.bool, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.forward_batch(
            None, None, [T], [tick_text_ids], eot_id,
            drop_v_mask=dv, drop_a_mask=da, max_seq_len=max_seq_len,
            v_patches_list=[v_patches.to(device, non_blocking=True)],
            a_ml13=a_ml13.to(device, non_blocking=True).unsqueeze(0),
            v_cut_cos_thresh=0.50,
            v_flow_huber_beta=1.0,
            v_query_div_weight=0.0,
            cross_modal_masked_flow=bool(cross_modal),
            avail_v_mask=av,
            avail_a_mask=aa,
            drop_text_in_mask=dt,
        )
    return out


def _make_dropout_masks(B: int, device: torch.device, gen: torch.Generator,
                        p_drop_a: float, p_drop_v: float,
                        text_gen: Optional[torch.Generator], drop_text_prob: float):
    """Independent audio/vision dropout with symmetric conflict tie-break (all A+V rows)."""
    both_avail = torch.ones(B, dtype=torch.bool, device=device)
    ra = (torch.rand(B, device=device, generator=gen) < p_drop_a) & both_avail
    rv = (torch.rand(B, device=device, generator=gen) < p_drop_v) & both_avail
    conflict = ra & rv
    tie = torch.rand(B, device=device, generator=gen) < 0.5
    drop_a = (ra & ~rv) | (conflict & tie)
    drop_v = (rv & ~ra) | (conflict & ~tie)
    drop_text = None
    if drop_text_prob > 0.0 and text_gen is not None:
        dropped_av = drop_a | drop_v
        drop_text = dropped_av & (torch.rand(B, device=device, generator=text_gen) < drop_text_prob)
    return drop_v, drop_a, drop_text


def lr_scale(step: int, total_steps: int, warmup: int = 100) -> float:
    if step <= warmup:
        return max(0.01, step / float(max(1, warmup)))
    progress = min(1.0, (step - warmup) / float(max(1, total_steps - warmup)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_arm(
    arm_name: str,
    arm_cfg: dict,
    train_clips: List[dict],
    val_clips: List[dict],
    args,
    device: torch.device,
    tokenizer,
) -> Tuple[dict, dict]:
    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    model = build_model(args, device)
    eot_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)

    llm_p = [p for n, p in model.named_parameters() if n.startswith("llm.")]
    new_p = [p for n, p in model.named_parameters() if not n.startswith("llm.")]
    for p in llm_p:
        p.requires_grad = False
    opt = torch.optim.AdamW(
        [{"params": llm_p, "lr": 0.0}, {"params": new_p, "lr": args.lr}],
        weight_decay=0.01, betas=(0.9, 0.95),
    )

    # Precompute identical shuffle/batch plan for both arms.
    n_train = len(train_clips)
    plan_rng = random.Random(args.seed + 4242)
    batch_plan: List[List[List[int]]] = []
    perm: List[int] = list(range(n_train))
    plan_rng.shuffle(perm)
    cursor = 0
    for _step in range(args.steps):
        step_batches = []
        for _g in range(args.grad_accum):
            idxs = []
            for _ in range(args.micro_bs):
                if cursor >= len(perm):
                    plan_rng.shuffle(perm)
                    cursor = 0
                idxs.append(perm[cursor])
                cursor += 1
            step_batches.append(idxs)
        batch_plan.append(step_batches)

    gen_drop = torch.Generator(device=device)
    gen_drop.manual_seed(args.seed + 9001)
    gen_text = torch.Generator(device=device)
    gen_text.manual_seed(args.seed + 9002)

    wb = None
    if args.wandb_mode != "disabled":
        try:
            import wandb
            wb = wandb.init(
                project="mimir",
                name=f"mimir21-3060-{arm_name}",
                mode=args.wandb_mode,
                config={**vars(args), **arm_cfg},
                tags=["mimir-21", "v15-xmodal-flow", "3060-ab", arm_name],
                reinit=True,
            )
        except Exception as e:
            log(f"WARNING: wandb init failed ({e}); continuing without W&B")
            wb = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    # Keep frozen-less decoder in train; encoders are None.
    metrics_hist = {
        "lm": [], "v": [], "a": [], "a_recon": [], "v2a": [], "a2v": [], "loss": [],
    }
    t_train = time.time()
    for step in range(1, args.steps + 1):
        backbone_active = step > args.freeze_backbone_steps
        for p in llm_p:
            p.requires_grad = backbone_active
        scale = lr_scale(step, args.steps, warmup=args.lr_warmup)
        opt.param_groups[0]["lr"] = (args.lr * 0.3 * scale) if backbone_active else 0.0
        opt.param_groups[1]["lr"] = args.lr * scale
        opt.zero_grad(set_to_none=True)

        acc = {"lm": 0.0, "v": 0.0, "a": 0.0, "ar": 0.0, "v2a": 0.0, "a2v": 0.0, "loss": 0.0}
        counts = {"lm": 0, "v": 0, "a": 0, "ar": 0, "v2a": 0, "a2v": 0}
        for g in range(args.grad_accum):
            idxs = batch_plan[step - 1][g]
            B = len(idxs)
            torch.manual_seed(args.seed + step * 10007 + g * 101)
            vp_list, a_ml13, ticks, tick_text = _collate_batch(train_clips, idxs, device)
            is_rt = torch.ones(B, dtype=torch.bool, device=device)
            drop_v, drop_a, drop_text = _make_dropout_masks(
                B, device, gen_drop, args.p_drop_audio, args.p_drop_vision,
                gen_text if arm_cfg["drop_text_input_prob"] > 0.0 else None,
                arm_cfg["drop_text_input_prob"],
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model.forward_batch(
                    None, None, ticks, tick_text, eot_id,
                    drop_v_mask=drop_v, drop_a_mask=drop_a,
                    max_seq_len=args.max_seq_len,
                    v_patches_list=vp_list, a_ml13=a_ml13,
                    v_cut_cos_thresh=args.v_cut_cos_thresh,
                    v_flow_huber_beta=1.0,
                    v_query_div_weight=0.02,
                    pure_text_mask=None,
                    cross_modal_masked_flow=arm_cfg["cross_modal_masked_flow"],
                    avail_v_mask=is_rt,
                    avail_a_mask=torch.ones(B, dtype=torch.bool, device=device),
                    drop_text_in_mask=drop_text,
                )
                loss = (
                    1.0 * out["l_lm"]
                    + 0.5 * out["l_v"]
                    + 0.5 * out["l_a"]
                    + 0.25 * out["l_a_recon"]
                    + 0.02 * out["l_v_div"]
                )
                if arm_cfg["cross_modal_masked_flow"]:
                    xm_terms = []
                    if bool(out["has_v2a"].item()):
                        xm_terms.append(out["l_v2a"])
                    if bool(out["has_a2v"].item()):
                        xm_terms.append(out["l_a2v"])
                    if xm_terms:
                        loss = loss + arm_cfg["xmodal_flow_weight"] * (sum(xm_terms) / len(xm_terms))
                (loss / args.grad_accum).backward()

            acc["lm"] += float(out["l_lm"].item()); counts["lm"] += 1
            if bool(out["has_v"].item()):
                acc["v"] += float(out["l_v"].item()); counts["v"] += 1
            if bool(out["has_a"].item()):
                acc["a"] += float(out["l_a"].item()); counts["a"] += 1
            if bool(out["has_a"].item()) and bool(torch.isfinite(out["l_a_recon"])):
                acc["ar"] += float(out["l_a_recon"].item()); counts["ar"] += 1
            if arm_cfg["cross_modal_masked_flow"]:
                if bool(out["has_v2a"].item()):
                    acc["v2a"] += float(out["l_v2a"].item()); counts["v2a"] += 1
                if bool(out["has_a2v"].item()):
                    acc["a2v"] += float(out["l_a2v"].item()); counts["a2v"] += 1
            acc["loss"] += float(loss.item())
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()

        for k in ("lm", "v", "a", "ar", "v2a", "a2v"):
            if counts[k] > 0:
                metrics_hist[{"ar": "a_recon", "v2a": "v2a", "a2v": "a2v"}.get(k, k)].append(acc[k] / counts[k])
        metrics_hist["loss"].append(acc["loss"] / max(1, args.grad_accum))

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            wt = time.time() - t_train
            peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
            log_m = {
                "lm": acc["lm"] / max(1, counts["lm"]),
                "v": acc["v"] / max(1, counts["v"]) if counts["v"] else 0.0,
                "a": acc["a"] / max(1, counts["a"]) if counts["a"] else 0.0,
                "a_recon": acc["ar"] / max(1, counts["ar"]) if counts["ar"] else 0.0,
                "v2a": acc["v2a"] / max(1, counts["v2a"]) if counts["v2a"] else 0.0,
                "a2v": acc["a2v"] / max(1, counts["a2v"]) if counts["a2v"] else 0.0,
            }
            log(
                f"[{arm_name}] step={step}/{args.steps} loss={metrics_hist['loss'][-1]:.4f} "
                f"lm={log_m['lm']:.4f} v={log_m['v']:.4f} a={log_m['a']:.4f} "
                f"a_recon={log_m['a_recon']:.4f} v2a={log_m['v2a']:.4f} a2v={log_m['a2v']:.4f} "
                f"lr={args.lr*scale:.2e} peak={peak:.2f}GiB {wt/max(1,step):.2f}s/st"
            )
            if wb is not None:
                wb.log({
                    "train/loss": metrics_hist["loss"][-1],
                    "train/lm_loss": log_m["lm"],
                    "train/v_flow": log_m["v"],
                    "train/a_flow": log_m["a"],
                    "train/a_recon": log_m["a_recon"],
                    "train/v2a_flow": log_m["v2a"],
                    "train/a2v_flow": log_m["a2v"],
                    "train/lr": args.lr * scale,
                    "train/step_time_s": wt / max(1, step),
                    "train/peak_vram_gib": peak,
                    "train/backbone_active": float(backbone_active),
                }, step=step)

    train_time_s = time.time() - t_train
    peak_vram = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0

    eval_res = evaluate_arm(model, val_clips, args, device, eot_id)
    if wb is not None:
        flat = {
            "eval/full_ppl": eval_res["ppl"]["full"],
            "eval/blind_ppl": eval_res["ppl"]["blind"],
            "eval/deaf_ppl": eval_res["ppl"]["deaf"],
            "eval/deaf_no_text_in_ppl": eval_res["ppl"]["deaf_no_text_in"],
            "eval/v2a_flow": eval_res["cross_modal_flow"]["v2a"],
            "eval/a2v_flow": eval_res["cross_modal_flow"]["a2v"],
            "eval/a_recon": eval_res["cross_modal_flow"]["a_recon"],
            "eval/surprise_v2a_match_swap_acc": eval_res["surprise"]["v2a"]["match_vs_swap"]["pairwise_acc"],
            "eval/surprise_v2a_match_swap_auroc": eval_res["surprise"]["v2a"]["match_vs_swap"]["auroc"],
            "eval/surprise_v2a_sync_shift_acc": eval_res["surprise"]["v2a"]["sync_vs_shift_2p5s"]["pairwise_acc"],
            "eval/surprise_v2a_sync_shift_auroc": eval_res["surprise"]["v2a"]["sync_vs_shift_2p5s"]["auroc"],
            "eval/surprise_a2v_match_swap_acc": eval_res["surprise"]["a2v"]["match_vs_swap"]["pairwise_acc"],
            "eval/surprise_a2v_match_swap_auroc": eval_res["surprise"]["a2v"]["match_vs_swap"]["auroc"],
            "eval/surprise_a2v_sync_shift_acc": eval_res["surprise"]["a2v"]["sync_vs_shift_2p5s"]["pairwise_acc"],
            "eval/surprise_a2v_sync_shift_auroc": eval_res["surprise"]["a2v"]["sync_vs_shift_2p5s"]["auroc"],
            "eval/retrieval_clip_v2a_r1": eval_res["retrieval"]["clip_level"]["v2a"]["r1"],
            "eval/retrieval_clip_v2a_r5": eval_res["retrieval"]["clip_level"]["v2a"]["r5"],
            "eval/retrieval_clip_a2v_r1": eval_res["retrieval"]["clip_level"]["a2v"]["r1"],
            "eval/retrieval_clip_a2v_r5": eval_res["retrieval"]["clip_level"]["a2v"]["r5"],
            "eval/retrieval_tick_v2a_r1": eval_res["retrieval"]["tick_level"]["v2a"]["r1"],
            "eval/retrieval_tick_v2a_r5": eval_res["retrieval"]["tick_level"]["v2a"]["r5"],
            "eval/retrieval_tick_a2v_r1": eval_res["retrieval"]["tick_level"]["a2v"]["r1"],
            "eval/retrieval_tick_a2v_r5": eval_res["retrieval"]["tick_level"]["a2v"]["r5"],
        }
        wb.log(flat, step=args.steps)
        wb.finish()

    results = {
        "arm": arm_name,
        "config": arm_cfg,
        "train": {
            "steps": args.steps,
            "micro_bs": args.micro_bs,
            "grad_accum": args.grad_accum,
            "global_bs": args.micro_bs * args.grad_accum,
            "lr": args.lr,
            "lr_warmup_steps": args.lr_warmup,
            "freeze_backbone_steps": args.freeze_backbone_steps,
            "max_seq_len": args.max_seq_len,
            "grad_checkpoint": bool(args.grad_checkpoint),
            "wall_time_s": round(train_time_s, 2),
            "s_per_step": round(train_time_s / max(1, args.steps), 3),
            "peak_vram_gib": round(peak_vram, 3),
            "final_loss": round(float(metrics_hist["loss"][-1]), 5),
            "final_lm": round(float(metrics_hist["lm"][-1]), 5),
            "final_v_flow": round(float(metrics_hist["v"][-1]), 5) if metrics_hist["v"] else 0.0,
            "final_a_flow": round(float(metrics_hist["a"][-1]), 5) if metrics_hist["a"] else 0.0,
            "final_a_recon": round(float(metrics_hist["a_recon"][-1]), 5) if metrics_hist["a_recon"] else 0.0,
            "final_v2a_flow": round(float(metrics_hist["v2a"][-1]), 5) if metrics_hist["v2a"] else 0.0,
            "final_a2v_flow": round(float(metrics_hist["a2v"][-1]), 5) if metrics_hist["a2v"] else 0.0,
            "loss_curve": [round(float(x), 5) for x in metrics_hist["loss"][::max(1, args.steps // 50)]],
        },
        "eval": eval_res,
    }
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return results, eval_res


# ---------------------------------------------------------------------------
# 4. Evaluation on all 96 held-out realtalk_val clips
# ---------------------------------------------------------------------------
def _auroc_pairwise(pos_err: np.ndarray, neg_err: np.ndarray) -> Tuple[float, float]:
    """Return (pairwise accuracy, AUROC) where lower error means more 'matched'."""
    pos = np.asarray(pos_err, dtype=np.float64)
    neg = np.asarray(neg_err, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.0, 0.0
    pair_acc = float(np.mean(pos < neg))
    scores = np.concatenate([-pos, -neg])
    labels = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
    # Average-rank Mann-Whitney AUROC (handles ties).
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    auc = (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return pair_acc, float(auc)


def _used_ticks_layout(T: int, tick_text_ids, model: MimirV12Live, max_seq_len: int):
    used = 0
    s = 0
    n_sens = model.N_SENSORY
    for t in range(T):
        w_t = tick_text_ids[t][: model.max_w_per_tick] if t < len(tick_text_ids) else []
        need = n_sens + 1 + len(w_t)
        if s + need > max_seq_len and used > 0:
            break
        s += need
        used += 1
    # positions per tick
    pos = 0
    layouts = []
    for t in range(used):
        w_t = tick_text_ids[t][: model.max_w_per_tick] if t < len(tick_text_ids) else []
        v_slice = (pos, pos + model.N_V)
        a_slice = (pos + model.N_V, pos + model.N_V + model.N_A)
        pos += n_sens + 1 + len(w_t)
        layouts.append((v_slice, a_slice))
    return layouts


def _retrieval_r_at_k(query: np.ndarray, keys: np.ndarray, pos_idx: int) -> Tuple[int, int]:
    qn = query / max(float(np.linalg.norm(query)), 1e-8)
    kn = keys / np.maximum(np.linalg.norm(keys, axis=-1, keepdims=True), 1e-8)
    sim = kn @ qn
    rank = int((sim > sim[pos_idx] + 1e-12).sum()) + 1
    return int(rank <= 1), int(rank <= min(5, len(sim)))


def evaluate_arm(
    model: MimirV12Live,
    val_clips: List[dict],
    args,
    device: torch.device,
    eot_id: int,
) -> dict:
    model.eval()
    n_val = len(val_clips)
    max_seq_len = args.max_seq_len
    conditions = {
        "full": dict(drop_v=False, drop_a=False, drop_text_in=False),
        "blind": dict(drop_v=True, drop_a=False, drop_text_in=False),
        "deaf": dict(drop_v=False, drop_a=True, drop_text_in=False),
        "deaf_no_text_in": dict(drop_v=False, drop_a=True, drop_text_in=True),
    }
    ppl_res: Dict[str, dict] = {}
    full_recon_vals: List[float] = []
    with torch.no_grad():
        for cond_name, cond in conditions.items():
            lm_losses = []
            recon_vals = []
            for clip in val_clips:
                out = _single_forward(
                    model, device, clip["v_patches"], clip["a_ml13"],
                    clip["tick_text_ids"], clip["T"], eot_id,
                    drop_v=cond["drop_v"], drop_a=cond["drop_a"],
                    drop_text_in=cond["drop_text_in"], cross_modal=False,
                    max_seq_len=max_seq_len,
                )
                lm_losses.append(float(out["l_lm"].item()))
                if cond_name == "full":
                    recon_vals.append(float(out["l_a_recon"].item()))
            avg_lm = float(np.mean(lm_losses)) if lm_losses else 0.0
            ppl_res[cond_name] = {
                "ppl": round(float(math.exp(min(20.0, avg_lm))), 4),
                "lm_loss": round(avg_lm, 5),
                "n_clips": len(lm_losses),
            }
            if cond_name == "full":
                full_recon_vals = recon_vals

    # ---- Cross-modal flow losses (deterministic fixed flow-noise seed per clip) ----
    flow_v2a, flow_a2v = [], []
    flow_v2a_copy, flow_a2v_copy = [], []
    with torch.no_grad():
        for i, clip in enumerate(val_clips):
            seed = args.flow_seed + i
            out_v2a = _single_forward(
                model, device, clip["v_patches"], clip["a_ml13"],
                clip["tick_text_ids"], clip["T"], eot_id,
                drop_v=False, drop_a=True, cross_modal=True, seed=seed,
                max_seq_len=max_seq_len,
            )
            flow_v2a.append(float(out_v2a["l_v2a"].item()))
            flow_v2a_copy.append(float(out_v2a["l_v2a_copy"].item()))
            out_a2v = _single_forward(
                model, device, clip["v_patches"], clip["a_ml13"],
                clip["tick_text_ids"], clip["T"], eot_id,
                drop_v=True, drop_a=False, cross_modal=True, seed=seed,
                max_seq_len=max_seq_len,
            )
            flow_a2v.append(float(out_a2v["l_a2v"].item()))
            flow_a2v_copy.append(float(out_a2v["l_a2v_copy"].item()))
    mean_v2a = float(np.mean(flow_v2a)) if flow_v2a else 0.0
    mean_a2v = float(np.mean(flow_a2v)) if flow_a2v else 0.0
    mean_v2a_c = float(np.mean(flow_v2a_copy)) if flow_v2a_copy else 0.0
    mean_a2v_c = float(np.mean(flow_a2v_copy)) if flow_a2v_copy else 0.0
    cm_flow = {
        "v2a": round(mean_v2a, 5),
        "a2v": round(mean_a2v, 5),
        "v2a_copy": round(mean_v2a_c, 5),
        "a2v_copy": round(mean_a2v_c, 5),
        "v2a_skill": round(1.0 - mean_v2a / max(mean_v2a_c, 1e-8), 4),
        "a2v_skill": round(1.0 - mean_a2v / max(mean_a2v_c, 1e-8), 4),
        "a_recon": round(float(np.mean(full_recon_vals)) if full_recon_vals else 0.0, 5),
    }

    # ---- Zero-shot Cross-Modal Surprise (Match vs Swap & Sync vs ±2.5s Shift) ----
    sus = {
        "v2a": {"matched": [], "swapped": [], "shifted": []},
        "a2v": {"matched": [], "swapped": [], "shifted": []},
    }
    with torch.no_grad():
        for i, clip in enumerate(val_clips):
            j = (i + 17) % n_val
            partner = val_clips[j]
            seed = args.surprise_seed + i
            # V->dA: V_i condition; target audio = A_i / A_partner / A_shift_i
            for tag, a_feat in (
                ("matched", clip["a_ml13"]),
                ("swapped", partner["a_ml13"]),
                ("shifted", clip["a_ml13_shift"]),
            ):
                out = _single_forward(
                    model, device, clip["v_patches"], a_feat,
                    clip["tick_text_ids"], clip["T"], eot_id,
                    drop_v=False, drop_a=True, cross_modal=True, seed=seed,
                    max_seq_len=max_seq_len,
                )
                sus["v2a"][tag].append(float(out["l_v2a"].item()))
            # A->dV: V_i target; audio condition = A_i / A_partner / A_shift_i
            for tag, a_feat in (
                ("matched", clip["a_ml13"]),
                ("swapped", partner["a_ml13"]),
                ("shifted", clip["a_ml13_shift"]),
            ):
                out = _single_forward(
                    model, device, clip["v_patches"], a_feat,
                    clip["tick_text_ids"], clip["T"], eot_id,
                    drop_v=True, drop_a=False, cross_modal=True, seed=seed,
                    max_seq_len=max_seq_len,
                )
                sus["a2v"][tag].append(float(out["l_a2v"].item()))
    surprise_out: Dict[str, dict] = {}
    for direction in ("v2a", "a2v"):
        d = {k: np.array(v, dtype=np.float64) for k, v in sus[direction].items()}
        ms_acc, ms_auc = _auroc_pairwise(d["matched"], d["swapped"])
        sh_acc, sh_auc = _auroc_pairwise(d["matched"], d["shifted"])
        surprise_out[direction] = {
            "match_vs_swap": {
                "pairwise_acc": round(ms_acc, 4),
                "auroc": round(ms_auc, 4),
                "mean_err_matched": round(float(d["matched"].mean()), 5),
                "mean_err_swapped": round(float(d["swapped"].mean()), 5),
            },
            "sync_vs_shift_2p5s": {
                "pairwise_acc": round(sh_acc, 4),
                "auroc": round(sh_auc, 4),
                "mean_err_matched": round(float(d["matched"].mean()), 5),
                "mean_err_shifted": round(float(d["shifted"].mean()), 5),
            },
            "n_clips": n_val,
        }

    # ---- Cross-Modal Retrieval R@1/R@5 (clip-level & tick-level cosine) ----
    v_clip_list, a_clip_list = [], []
    tick_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    with torch.no_grad():
        for clip in val_clips:
            out = _single_forward(
                model, device, clip["v_patches"], clip["a_ml13"],
                clip["tick_text_ids"], clip["T"], eot_id,
                drop_v=False, drop_a=False, cross_modal=False,
                max_seq_len=max_seq_len,
            )
            h = out["h"][0].float().cpu().numpy()
            layouts = _used_ticks_layout(clip["T"], clip["tick_text_ids"], model, max_seq_len)
            v_ticks, a_ticks = [], []
            for (vs, ve), (as_, ae) in layouts:
                v_ticks.append(h[vs:ve].mean(axis=0))
                a_ticks.append(h[as_:ae].mean(axis=0))
            if not v_ticks:
                continue
            v_arr = np.stack(v_ticks, axis=0)
            a_arr = np.stack(a_ticks, axis=0)
            v_clip_list.append(v_arr.mean(axis=0))
            a_clip_list.append(a_arr.mean(axis=0))
            tick_pairs.append((v_arr, a_arr))

    def _retrieval_block(v_mat: np.ndarray, a_mat: np.ndarray) -> dict:
        n = v_mat.shape[0]
        v2a_r1 = v2a_r5 = a2v_r1 = a2v_r5 = 0
        for i in range(n):
            r1, r5 = _retrieval_r_at_k(v_mat[i], a_mat, i)
            v2a_r1 += r1; v2a_r5 += r5
            r1, r5 = _retrieval_r_at_k(a_mat[i], v_mat, i)
            a2v_r1 += r1; a2v_r5 += r5
        return {
            "v2a": {"r1": round(v2a_r1 / max(1, n), 4), "r5": round(v2a_r5 / max(1, n), 4), "n": n},
            "a2v": {"r1": round(a2v_r1 / max(1, n), 4), "r5": round(a2v_r5 / max(1, n), 4), "n": n},
        }

    clip_ret = _retrieval_block(
        np.stack(v_clip_list, axis=0), np.stack(a_clip_list, axis=0)
    ) if v_clip_list else {}

    # Tick-level: within-clip temporal cross-modal retrieval (V_t <-> A_t)
    tick_v2a_r1 = tick_v2a_r5 = tick_a2v_r1 = tick_a2v_r5 = n_ticks = 0
    for v_arr, a_arr in tick_pairs:
        for t in range(v_arr.shape[0]):
            r1, r5 = _retrieval_r_at_k(v_arr[t], a_arr, t)
            tick_v2a_r1 += r1; tick_v2a_r5 += r5
            r1, r5 = _retrieval_r_at_k(a_arr[t], v_arr, t)
            tick_a2v_r1 += r1; tick_a2v_r5 += r5
            n_ticks += 1
    tick_ret = {
        "v2a": {
            "r1": round(tick_v2a_r1 / max(1, n_ticks), 4),
            "r5": round(tick_v2a_r5 / max(1, n_ticks), 4),
            "n": n_ticks,
        },
        "a2v": {
            "r1": round(tick_a2v_r1 / max(1, n_ticks), 4),
            "r5": round(tick_a2v_r5 / max(1, n_ticks), 4),
            "n": n_ticks,
        },
    }

    return {
        "ppl": ppl_res,
        "cross_modal_flow": cm_flow,
        "surprise": surprise_out,
        "retrieval": {"clip_level": clip_ret, "tick_level": tick_ret},
    }


# ---------------------------------------------------------------------------
# 5. Side-by-side report / CLI
# ---------------------------------------------------------------------------
def _delta_dict(a: dict, b: dict) -> dict:
    def _walk(x, y):
        out = {}
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k in x and k in y:
                    out[k] = _walk(x[k], y[k])
                else:
                    out[k] = y.get(k, x.get(k))
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            out = round(float(y) - float(x), 5)
        else:
            out = {"a": x, "b": y}
        return out
    return _walk(a, b)


def print_side_by_side(results: dict) -> None:
    ctrl = results["arms"]["control_unimodal"]["eval"]
    xmod = results["arms"]["xmodal_masked_flow"]["eval"]
    rows = [
        ("PPL Full", ctrl["ppl"]["full"]["ppl"], xmod["ppl"]["full"]["ppl"]),
        ("PPL Blind", ctrl["ppl"]["blind"]["ppl"], xmod["ppl"]["blind"]["ppl"]),
        ("PPL Deaf", ctrl["ppl"]["deaf"]["ppl"], xmod["ppl"]["deaf"]["ppl"]),
        ("PPL Deaf+NoTextIn", ctrl["ppl"]["deaf_no_text_in"]["ppl"], xmod["ppl"]["deaf_no_text_in"]["ppl"]),
        ("V->dA flow", ctrl["cross_modal_flow"]["v2a"], xmod["cross_modal_flow"]["v2a"]),
        ("A->dV flow", ctrl["cross_modal_flow"]["a2v"], xmod["cross_modal_flow"]["a2v"]),
        ("a_recon", ctrl["cross_modal_flow"]["a_recon"], xmod["cross_modal_flow"]["a_recon"]),
        ("Surprise V2A Match/Swap acc", ctrl["surprise"]["v2a"]["match_vs_swap"]["pairwise_acc"], xmod["surprise"]["v2a"]["match_vs_swap"]["pairwise_acc"]),
        ("Surprise V2A Match/Swap AUROC", ctrl["surprise"]["v2a"]["match_vs_swap"]["auroc"], xmod["surprise"]["v2a"]["match_vs_swap"]["auroc"]),
        ("Surprise V2A Sync/Shift acc", ctrl["surprise"]["v2a"]["sync_vs_shift_2p5s"]["pairwise_acc"], xmod["surprise"]["v2a"]["sync_vs_shift_2p5s"]["pairwise_acc"]),
        ("Surprise V2A Sync/Shift AUROC", ctrl["surprise"]["v2a"]["sync_vs_shift_2p5s"]["auroc"], xmod["surprise"]["v2a"]["sync_vs_shift_2p5s"]["auroc"]),
        ("Surprise A2V Match/Swap acc", ctrl["surprise"]["a2v"]["match_vs_swap"]["pairwise_acc"], xmod["surprise"]["a2v"]["match_vs_swap"]["pairwise_acc"]),
        ("Surprise A2V Match/Swap AUROC", ctrl["surprise"]["a2v"]["match_vs_swap"]["auroc"], xmod["surprise"]["a2v"]["match_vs_swap"]["auroc"]),
        ("Surprise A2V Sync/Shift acc", ctrl["surprise"]["a2v"]["sync_vs_shift_2p5s"]["pairwise_acc"], xmod["surprise"]["a2v"]["sync_vs_shift_2p5s"]["pairwise_acc"]),
        ("Surprise A2V Sync/Shift AUROC", ctrl["surprise"]["a2v"]["sync_vs_shift_2p5s"]["auroc"], xmod["surprise"]["a2v"]["sync_vs_shift_2p5s"]["auroc"]),
        ("Retrieval clip V2A R@1", ctrl["retrieval"]["clip_level"]["v2a"]["r1"], xmod["retrieval"]["clip_level"]["v2a"]["r1"]),
        ("Retrieval clip V2A R@5", ctrl["retrieval"]["clip_level"]["v2a"]["r5"], xmod["retrieval"]["clip_level"]["v2a"]["r5"]),
        ("Retrieval clip A2V R@1", ctrl["retrieval"]["clip_level"]["a2v"]["r1"], xmod["retrieval"]["clip_level"]["a2v"]["r1"]),
        ("Retrieval clip A2V R@5", ctrl["retrieval"]["clip_level"]["a2v"]["r5"], xmod["retrieval"]["clip_level"]["a2v"]["r5"]),
        ("Retrieval tick V2A R@1", ctrl["retrieval"]["tick_level"]["v2a"]["r1"], xmod["retrieval"]["tick_level"]["v2a"]["r1"]),
        ("Retrieval tick V2A R@5", ctrl["retrieval"]["tick_level"]["v2a"]["r5"], xmod["retrieval"]["tick_level"]["v2a"]["r5"]),
        ("Retrieval tick A2V R@1", ctrl["retrieval"]["tick_level"]["a2v"]["r1"], xmod["retrieval"]["tick_level"]["a2v"]["r1"]),
        ("Retrieval tick A2V R@5", ctrl["retrieval"]["tick_level"]["a2v"]["r5"], xmod["retrieval"]["tick_level"]["a2v"]["r5"]),
    ]
    log("=== Side-by-side (Arm 0 control vs Arm 1 xmodal) ===")
    for name, c, x in rows:
        log(f"  {name:34s} {c:>10.4f}   {x:>10.4f}   delta={x-c:+.4f}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Mimir v15 3060 Cross-Modal Masked Flow A/B")
    ap.add_argument("--data-dir", default="data/wds_3060_pilot")
    ap.add_argument("--out-json", default="docs/results/mimir21_3060_xmodal_masked_flow_ab.json")
    ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--hf-token-file", default=None, help="Optional path to HF token file for private subset download")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-warmup", type=int, default=100)
    ap.add_argument("--freeze-backbone-steps", type=int, default=150)
    ap.add_argument("--grad-checkpoint", action="store_true", default=False)
    ap.add_argument("--p-drop-audio", type=float, default=0.25)
    ap.add_argument("--p-drop-vision", type=float, default=0.25)
    ap.add_argument("--xmodal-flow-weight", type=float, default=0.5)
    ap.add_argument("--drop-text-input-prob", type=float, default=0.5)
    ap.add_argument("--train-clips", type=int, default=510)
    ap.add_argument("--limit-val-clips", type=int, default=0, help="0 = all 96 held-out realtalk_val clips")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flow-seed", type=int, default=7001)
    ap.add_argument("--surprise-seed", type=int, default=9001)
    ap.add_argument("--v-cut-cos-thresh", type=float, default=0.50)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-download", action="store_true", default=False)
    ap.add_argument("--smoke-test", action="store_true", default=False,
                    help="Tiny debug run: 12 train clips, 8 val clips, 2 steps, no wandb")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    if args.smoke_test:
        args.steps = min(args.steps, 2)
        args.train_clips = min(args.train_clips, 12)
        args.limit_val_clips = min(args.limit_val_clips if args.limit_val_clips > 0 else 8, 8)
        args.log_every = 1
        args.wandb_mode = "disabled"
    device = torch.device(args.device)
    t_all = time.time()
    log(f"device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) | torch={torch.__version__}")
    root = Path(args.data_dir)
    dataset_meta = ensure_subset(root, token_file=args.hf_token_file) if not args.skip_download else {
        "root": str(root),
        "total_bytes": int(sum(p.stat().st_size for p in (root / "pretrain").rglob("*.tar"))),
        "note": "skip_download",
    }
    dataset_meta["total_gb"] = round(dataset_meta.get("total_bytes", 0) / 1e9, 3)
    log(f"Dataset ready: {dataset_meta['total_bytes']/1e9:.3f} GB in {root}")

    tokenizer = AutoTokenizer.from_pretrained(args.llm, local_files_only=True)
    train_clips, val_clips, split_meta = pre_extract_clips(args, device, tokenizer)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    preextract_peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
    log(f"Pre-extraction done: {split_meta} (peak {preextract_peak:.2f} GiB)")

    arm_cfgs = {
        "control_unimodal": {
            "cross_modal_masked_flow": False,
            "xmodal_flow_weight": args.xmodal_flow_weight,
            "drop_text_input_prob": 0.0,
        },
        "xmodal_masked_flow": {
            "cross_modal_masked_flow": True,
            "xmodal_flow_weight": args.xmodal_flow_weight,
            "drop_text_input_prob": args.drop_text_input_prob,
        },
    }
    arms_results = {}
    for arm_name, cfg in arm_cfgs.items():
        log(f"=== Training arm: {arm_name} (steps={args.steps}) ===")
        res, _ = train_arm(arm_name, cfg, train_clips, val_clips, args, device, tokenizer)
        arms_results[arm_name] = res
        # Free val/train caches only at very end; keep RAM stable across arms.
        gc.collect()
        torch.cuda.empty_cache()

    # Cleanup any temporary /tmp scratch directory if requested/default.
    tmp_scratch = Path("/tmp/opencode/mimir21_scratch")
    if tmp_scratch.exists():
        shutil.rmtree(tmp_scratch, ignore_errors=True)

    results = {
        "issue": "mimir-21",
        "experiment": "Mimir v15 Cross-Modal Masked Predictive Flow A/B (local RTX 3060)",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_time_s": round(time.time() - t_all, 1),
        "device": {
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else args.device,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "config": {
            "llm": args.llm,
            "vision_encoder": "facebook/dinov2-with-registers-base (frozen)",
            "audio_encoder": "microsoft/wavlm-base-plus 13-layer MLF (frozen)",
            "audio_target_hz": 12.0,
            "vision_tokens_per_tick": 4,
            "vision_resampler": "fovea_v2",
            "modality_decoupled_norm": True,
            "delta_flow_target": True,
            "audio_ml_target_mode": "all",
            "audio_ml_sample_layers": 3,
            "audio_ml_recon_weight": 0.25,
            "audio_ml_residual_skip": True,
            "audio_skip_inject_layer": 15,
            "steps": args.steps,
            "micro_bs": args.micro_bs,
            "grad_accum": args.grad_accum,
            "global_bs": args.micro_bs * args.grad_accum,
            "max_seq_len": args.max_seq_len,
            "lr": args.lr,
            "freeze_backbone_steps": args.freeze_backbone_steps,
            "grad_checkpoint": bool(args.grad_checkpoint),
            "p_drop_audio": args.p_drop_audio,
            "p_drop_vision": args.p_drop_vision,
            "xmodal_flow_weight": args.xmodal_flow_weight,
            "drop_text_input_prob": args.drop_text_input_prob,
            "v_cut_cos_thresh": args.v_cut_cos_thresh,
            "flow_noise_seed_base": args.flow_seed,
            "surprise_noise_seed_base": args.surprise_seed,
            "shift_seconds": SHIFT_SECONDS,
            "shift_sign_rule": "alternating +2.5s (even clip idx) / -2.5s (odd clip idx)",
            "feature_cache": "RAM pre-extracted frozen DINOv2 patches + 13L WavLM frames (both arms identical)",
        },
        "dataset": {
            "subset": dataset_meta,
            "train_clips": split_meta["train_clips"],
            "train_per_dataset": split_meta["train_per_dataset"],
            "val_clips": split_meta["val_clips"],
            "val_dataset": VAL_DATASET,
            "zero_leakage": True,
        },
        "arms": arms_results,
        "delta_arm1_minus_arm0": {
            "ppl_full": round(arms_results["xmodal_masked_flow"]["eval"]["ppl"]["full"]["ppl"] - arms_results["control_unimodal"]["eval"]["ppl"]["full"]["ppl"], 4),
            "ppl_blind": round(arms_results["xmodal_masked_flow"]["eval"]["ppl"]["blind"]["ppl"] - arms_results["control_unimodal"]["eval"]["ppl"]["blind"]["ppl"], 4),
            "ppl_deaf": round(arms_results["xmodal_masked_flow"]["eval"]["ppl"]["deaf"]["ppl"] - arms_results["control_unimodal"]["eval"]["ppl"]["deaf"]["ppl"], 4),
            "ppl_deaf_no_text_in": round(arms_results["xmodal_masked_flow"]["eval"]["ppl"]["deaf_no_text_in"]["ppl"] - arms_results["control_unimodal"]["eval"]["ppl"]["deaf_no_text_in"]["ppl"], 4),
            "v2a_flow": round(arms_results["xmodal_masked_flow"]["eval"]["cross_modal_flow"]["v2a"] - arms_results["control_unimodal"]["eval"]["cross_modal_flow"]["v2a"], 5),
            "a2v_flow": round(arms_results["xmodal_masked_flow"]["eval"]["cross_modal_flow"]["a2v"] - arms_results["control_unimodal"]["eval"]["cross_modal_flow"]["a2v"], 5),
            "a_recon": round(arms_results["xmodal_masked_flow"]["eval"]["cross_modal_flow"]["a_recon"] - arms_results["control_unimodal"]["eval"]["cross_modal_flow"]["a_recon"], 5),
            "surprise_v2a_match_swap_acc": round(arms_results["xmodal_masked_flow"]["eval"]["surprise"]["v2a"]["match_vs_swap"]["pairwise_acc"] - arms_results["control_unimodal"]["eval"]["surprise"]["v2a"]["match_vs_swap"]["pairwise_acc"], 4),
            "surprise_v2a_match_swap_auroc": round(arms_results["xmodal_masked_flow"]["eval"]["surprise"]["v2a"]["match_vs_swap"]["auroc"] - arms_results["control_unimodal"]["eval"]["surprise"]["v2a"]["match_vs_swap"]["auroc"], 4),
            "surprise_a2v_match_swap_acc": round(arms_results["xmodal_masked_flow"]["eval"]["surprise"]["a2v"]["match_vs_swap"]["pairwise_acc"] - arms_results["control_unimodal"]["eval"]["surprise"]["a2v"]["match_vs_swap"]["pairwise_acc"], 4),
            "surprise_a2v_match_swap_auroc": round(arms_results["xmodal_masked_flow"]["eval"]["surprise"]["a2v"]["match_vs_swap"]["auroc"] - arms_results["control_unimodal"]["eval"]["surprise"]["a2v"]["match_vs_swap"]["auroc"], 4),
            "surprise_v2a_sync_shift_acc": round(arms_results["xmodal_masked_flow"]["eval"]["surprise"]["v2a"]["sync_vs_shift_2p5s"]["pairwise_acc"] - arms_results["control_unimodal"]["eval"]["surprise"]["v2a"]["sync_vs_shift_2p5s"]["pairwise_acc"], 4),
            "surprise_v2a_sync_shift_auroc": round(arms_results["xmodal_masked_flow"]["eval"]["surprise"]["v2a"]["sync_vs_shift_2p5s"]["auroc"] - arms_results["control_unimodal"]["eval"]["surprise"]["v2a"]["sync_vs_shift_2p5s"]["auroc"], 4),
            "surprise_a2v_sync_shift_acc": round(arms_results["xmodal_masked_flow"]["eval"]["surprise"]["a2v"]["sync_vs_shift_2p5s"]["pairwise_acc"] - arms_results["control_unimodal"]["eval"]["surprise"]["a2v"]["sync_vs_shift_2p5s"]["pairwise_acc"], 4),
            "surprise_a2v_sync_shift_auroc": round(arms_results["xmodal_masked_flow"]["eval"]["surprise"]["a2v"]["sync_vs_shift_2p5s"]["auroc"] - arms_results["control_unimodal"]["eval"]["surprise"]["a2v"]["sync_vs_shift_2p5s"]["auroc"], 4),
        },
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"Saved {out_path} ({out_path.stat().st_size} bytes) in {results['wall_time_s']}s total")
    print_side_by_side(results)


if __name__ == "__main__":
    main()
