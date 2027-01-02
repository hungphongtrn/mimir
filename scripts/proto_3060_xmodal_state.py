#!/usr/bin/env python3
"""Mimir v15 Prototype B: local RTX 3060 Cross-Modal Masked STATE Prediction + Tick InfoNCE A/B.

Implements mimir-23 (100% Pure-SSL, zero text/CLIP/Whisper labels):
  - Reuses existing data/wds_3060_pilot/ (1.329 GB, zero new downloads).
  - Pre-extracts 1,500 real A+V train clips (500 realtalk + 500 seamless_interaction
    + 500 finevideo, 0 overlap with val) + ALL 96 held-out realtalk_val clips
    (with alternating +-2.5s shifted audio) into RAM once.
  - Trains three iso-compute arms (800 steps, micro_bs=8 x grad_accum=2 => global_bs=16,
    SmolLM2-135M, Foveal v2 4-vis / 12 Hz, 13L WavLM MLF, modality_decoupled_norm=True,
    delta_flow_target=True, audio_ml_recon_weight=0.25, audio_ml_residual_skip=True,
    audio_skip_inject_layer=15, lr=3e-4, freeze_backbone_steps=120, identical clip
    order + seeds):
      Arm 0 control_unimodal: cross_modal_masked_state=False, nce=0.0, drop_text=0.0
      Arm 1 xmodal_state_mse: cross_modal_masked_state=True, state_weight=0.5,
            nce_weight=0.0, drop_text_input_prob=0.5
      Arm 2 xmodal_state_nce: cross_modal_masked_state=True, state_weight=0.5,
            nce_weight=0.25, drop_text_input_prob=0.5
  - Evaluates ALL 96 held-out realtalk_val clips:
      PPL Full / Blind / Deaf / Deaf+NoTextIn
      Non-regression: Full a_recon, v_flow, a_flow
      Zero-shot Cross-Modal STATE Surprise (NO audio input V->A_t; NO vision input
        A->V_t): MSE-error AND Cosine-similarity Pairwise Acc + AUROC for
        Match vs Swap (i vs (i+17)%96) and Sync vs +-2.5s Shift, both directions.
      TRUE separate-pass unimodal retrieval: clip-level R@1/R@5 (n=96) and
        within-clip temporal localization R@1/R@5 (96 clips x 20 ticks) for both
        V->A_t and A->V_t.
  - Logs all 3 arms to W&B (project=mimir) and writes full JSON to
    docs/results/mimir23_3060_xmodal_state_ab.json.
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
    print(f"[mimir23] {msg}", flush=True)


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
def build_model(
    args,
    device: torch.device,
    vision_state_recon: bool = False,
    xmodal_v2a_separate_head: bool = False,
) -> MimirV12Live:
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
        vision_state_recon=bool(vision_state_recon),
        xmodal_v2a_separate_head=bool(xmodal_v2a_separate_head),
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
    cross_modal: bool = False,
    cross_modal_state: bool = False,
    nce_weight: float = 0.0,
    nce_temp: float = 0.07,
    xmodal_a2v_centered: bool = False,
    return_xmodal_state_preds: bool = False,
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
            cross_modal_masked_state=bool(cross_modal_state),
            cross_modal_state_nce_weight=float(nce_weight),
            cross_modal_state_nce_temp=float(nce_temp),
            xmodal_a2v_centered=bool(xmodal_a2v_centered),
            return_xmodal_state_preds=bool(return_xmodal_state_preds),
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
    model = build_model(
        args, device,
        vision_state_recon=bool(arm_cfg.get("vision_state_recon", False)),
        xmodal_v2a_separate_head=bool(arm_cfg.get("xmodal_v2a_separate_head", False)),
    )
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
            issue_tag = "mimir-24" if arm_name == "v15_fixed" else "mimir-23"
            wb_tag = "mimir24" if arm_name == "v15_fixed" else "mimir23"
            wb = wandb.init(
                project="mimir",
                name=f"{wb_tag}-3060-{arm_name}",
                mode=args.wandb_mode,
                config={**vars(args), **arm_cfg},
                tags=[issue_tag, "v15b-xmodal-state", "3060-ab", arm_name],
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
        "lm": [], "v": [], "a": [], "a_recon": [], "v2a": [], "a2v": [],
        "v2a_state": [], "a2v_state": [], "v2a_nce": [], "a2v_nce": [], "loss": [],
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

        acc = {"lm": 0.0, "v": 0.0, "a": 0.0, "ar": 0.0, "v2a": 0.0, "a2v": 0.0,
               "v2a_state": 0.0, "a2v_state": 0.0, "v2a_nce": 0.0, "a2v_nce": 0.0, "loss": 0.0}
        counts = {"lm": 0, "v": 0, "a": 0, "ar": 0, "v2a": 0, "a2v": 0,
                  "v2a_state": 0, "a2v_state": 0, "v2a_nce": 0, "a2v_nce": 0}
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
                    cross_modal_masked_flow=False,
                    cross_modal_masked_state=arm_cfg["cross_modal_masked_state"],
                    cross_modal_state_nce_weight=arm_cfg["xmodal_state_nce_weight"],
                    cross_modal_state_nce_temp=arm_cfg["xmodal_state_nce_temp"],
                    xmodal_a2v_centered=bool(arm_cfg.get("xmodal_a2v_centered", False)),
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
                if arm_cfg["cross_modal_masked_state"]:
                    xms_terms = []
                    if bool(out["has_v2a_state"].item()):
                        xms_terms.append(out["l_v2a_state"])
                    if bool(out["has_a2v_state"].item()):
                        xms_terms.append(out["l_a2v_state"])
                    if xms_terms:
                        loss = loss + arm_cfg["xmodal_state_weight"] * (sum(xms_terms) / len(xms_terms))
                    if arm_cfg["xmodal_state_nce_weight"] > 0.0:
                        xmn_terms = []
                        if bool(out["has_v2a_nce"].item()):
                            xmn_terms.append(out["l_v2a_nce"])
                        if bool(out["has_a2v_nce"].item()):
                            xmn_terms.append(out["l_a2v_nce"])
                        if xmn_terms:
                            loss = loss + arm_cfg["xmodal_state_nce_weight"] * (sum(xmn_terms) / len(xmn_terms))
                (loss / args.grad_accum).backward()

            acc["lm"] += float(out["l_lm"].item()); counts["lm"] += 1
            if bool(out["has_v"].item()):
                acc["v"] += float(out["l_v"].item()); counts["v"] += 1
            if bool(out["has_a"].item()):
                acc["a"] += float(out["l_a"].item()); counts["a"] += 1
            if bool(out["has_a"].item()) and bool(torch.isfinite(out["l_a_recon"])):
                acc["ar"] += float(out["l_a_recon"].item()); counts["ar"] += 1
            if arm_cfg["cross_modal_masked_state"]:
                if bool(out["has_v2a_state"].item()):
                    acc["v2a_state"] += float(out["l_v2a_state"].item()); counts["v2a_state"] += 1
                if bool(out["has_a2v_state"].item()):
                    acc["a2v_state"] += float(out["l_a2v_state"].item()); counts["a2v_state"] += 1
                if bool(out["has_v2a_nce"].item()):
                    acc["v2a_nce"] += float(out["l_v2a_nce"].item()); counts["v2a_nce"] += 1
                if bool(out["has_a2v_nce"].item()):
                    acc["a2v_nce"] += float(out["l_a2v_nce"].item()); counts["a2v_nce"] += 1
            acc["loss"] += float(loss.item())
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()

        for k in ("lm", "v", "a", "ar", "v2a_state", "a2v_state", "v2a_nce", "a2v_nce"):
            if counts[k] > 0:
                metrics_hist[{"ar": "a_recon"}.get(k, k)].append(acc[k] / counts[k])
        metrics_hist["loss"].append(acc["loss"] / max(1, args.grad_accum))

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            wt = time.time() - t_train
            peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
            log_m = {
                "lm": acc["lm"] / max(1, counts["lm"]),
                "v": acc["v"] / max(1, counts["v"]) if counts["v"] else 0.0,
                "a": acc["a"] / max(1, counts["a"]) if counts["a"] else 0.0,
                "a_recon": acc["ar"] / max(1, counts["ar"]) if counts["ar"] else 0.0,
                "v2a_state": acc["v2a_state"] / max(1, counts["v2a_state"]) if counts["v2a_state"] else 0.0,
                "a2v_state": acc["a2v_state"] / max(1, counts["a2v_state"]) if counts["a2v_state"] else 0.0,
                "v2a_nce": acc["v2a_nce"] / max(1, counts["v2a_nce"]) if counts["v2a_nce"] else 0.0,
                "a2v_nce": acc["a2v_nce"] / max(1, counts["a2v_nce"]) if counts["a2v_nce"] else 0.0,
            }
            log(
                f"[{arm_name}] step={step}/{args.steps} loss={metrics_hist['loss'][-1]:.4f} "
                f"lm={log_m['lm']:.4f} v={log_m['v']:.4f} a={log_m['a']:.4f} "
                f"a_recon={log_m['a_recon']:.4f} v2a_st={log_m['v2a_state']:.4f} "
                f"a2v_st={log_m['a2v_state']:.4f} v2a_nce={log_m['v2a_nce']:.4f} "
                f"a2v_nce={log_m['a2v_nce']:.4f} lr={args.lr*scale:.2e} "
                f"peak={peak:.2f}GiB {wt/max(1,step):.2f}s/st"
            )
            if wb is not None:
                wb.log({
                    "train/loss": metrics_hist["loss"][-1],
                    "train/lm_loss": log_m["lm"],
                    "train/v_flow": log_m["v"],
                    "train/a_flow": log_m["a"],
                    "train/a_recon": log_m["a_recon"],
                    "train/v2a_state": log_m["v2a_state"],
                    "train/a2v_state": log_m["a2v_state"],
                    "train/v2a_nce": log_m["v2a_nce"],
                    "train/a2v_nce": log_m["a2v_nce"],
                    "train/lr": args.lr * scale,
                    "train/step_time_s": wt / max(1, step),
                    "train/peak_vram_gib": peak,
                    "train/backbone_active": float(backbone_active),
                }, step=step)

    train_time_s = time.time() - t_train
    peak_vram = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0

    eval_res = evaluate_arm(
        model, val_clips, args, device, eot_id,
        xmodal_a2v_centered=bool(arm_cfg.get("xmodal_a2v_centered", False)),
    )
    if wb is not None:
        ppl = eval_res["ppl"]
        nr = eval_res["non_regression"]
        flat = {
            "eval/full_ppl": ppl["full"]["ppl"],
            "eval/blind_ppl": ppl["blind"]["ppl"],
            "eval/deaf_ppl": ppl["deaf"]["ppl"],
            "eval/deaf_no_text_in_ppl": ppl["deaf_no_text_in"]["ppl"],
            "eval/a_recon": nr["a_recon"],
            "eval/v_flow": nr["v_flow"],
            "eval/a_flow": nr["a_flow"],
        }
        for direction in ("v2a", "a2v"):
            for comp_name, comp_short in (
                ("match_vs_swap", "match_swap"),
                ("sync_vs_shift_2p5s", "sync_shift"),
            ):
                for metric in ("mse", "cosine"):
                    block = eval_res["surprise"][direction][comp_name][metric]
                    flat[f"eval/surprise_{direction}_{comp_short}_{metric}_acc"] = block["pairwise_acc"]
                    flat[f"eval/surprise_{direction}_{comp_short}_{metric}_auroc"] = block["auroc"]
            for ret_key, name in (("clip_level", "clip"), ("within_clip_tick", "tick")):
                r = eval_res["retrieval"][direction][ret_key]
                flat[f"eval/retrieval_{name}_{direction}_r1"] = r["r1"]
                flat[f"eval/retrieval_{name}_{direction}_r5"] = r["r5"]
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
            "final_v2a_state": round(float(metrics_hist["v2a_state"][-1]), 5) if metrics_hist["v2a_state"] else 0.0,
            "final_a2v_state": round(float(metrics_hist["a2v_state"][-1]), 5) if metrics_hist["a2v_state"] else 0.0,
            "final_v2a_nce": round(float(metrics_hist["v2a_nce"][-1]), 5) if metrics_hist["v2a_nce"] else 0.0,
            "final_a2v_nce": round(float(metrics_hist["a2v_nce"][-1]), 5) if metrics_hist["a2v_nce"] else 0.0,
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
    xmodal_a2v_centered: bool = False,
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
    full_v_flow_vals: List[float] = []
    full_a_flow_vals: List[float] = []
    with torch.no_grad():
        for cond_name, cond in conditions.items():
            lm_losses = []
            for i, clip in enumerate(val_clips):
                if cond_name == "full":
                    torch.manual_seed(args.flow_seed + i)
                out = _single_forward(
                    model, device, clip["v_patches"], clip["a_ml13"],
                    clip["tick_text_ids"], clip["T"], eot_id,
                    drop_v=cond["drop_v"], drop_a=cond["drop_a"],
                    drop_text_in=cond["drop_text_in"], cross_modal=False,
                    cross_modal_state=False, max_seq_len=max_seq_len,
                    xmodal_a2v_centered=xmodal_a2v_centered,
                )
                lm_losses.append(float(out["l_lm"].item()))
                if cond_name == "full":
                    full_recon_vals.append(float(out["l_a_recon"].item()))
                    full_v_flow_vals.append(float(out["l_v"].item()))
                    full_a_flow_vals.append(float(out["l_a"].item()))
            avg_lm = float(np.mean(lm_losses)) if lm_losses else 0.0
            ppl_res[cond_name] = {
                "ppl": round(float(math.exp(min(20.0, avg_lm))), 4),
                "lm_loss": round(avg_lm, 5),
                "n_clips": len(lm_losses),
            }

    def _norm_rows(x: np.ndarray) -> np.ndarray:
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

    def _retrieval_summary(pred_list, tgt_list) -> dict:
        n = len(pred_list)
        pred_clip = _norm_rows(np.stack([p.mean(axis=0) for p in pred_list], axis=0))
        tgt_clip = _norm_rows(np.stack([t.mean(axis=0) for t in tgt_list], axis=0))
        clip_r1 = clip_r5 = 0
        for i in range(n):
            sims = tgt_clip @ pred_clip[i]
            rank = int((sims > sims[i] + 1e-12).sum()) + 1
            clip_r1 += int(rank <= 1)
            clip_r5 += int(rank <= min(5, n))
        tick_r1 = tick_r5 = n_ticks = 0
        chance_r1_sum = 0.0
        chance_r5_sum = 0.0
        for pred_t, tgt_t in zip(pred_list, tgt_list):
            pn = _norm_rows(pred_t)
            tn = _norm_rows(tgt_t)
            sims = pn @ tn.T
            T_here = pn.shape[0]
            for t in range(T_here):
                row = sims[t]
                rank = int((row > row[t] + 1e-12).sum()) + 1
                tick_r1 += int(rank <= 1)
                tick_r5 += int(rank <= min(5, T_here))
                n_ticks += 1
                chance_r1_sum += 1.0 / max(1, T_here)
                chance_r5_sum += min(5, T_here) / max(1, T_here)
        return {
            "clip_level": {
                "r1": round(clip_r1 / max(1, n), 4),
                "r5": round(clip_r5 / max(1, n), 4),
                "n": n,
                "chance_r1": round(1.0 / max(1, n), 4),
            },
            "within_clip_tick": {
                "r1": round(tick_r1 / max(1, n_ticks), 4),
                "r5": round(tick_r5 / max(1, n_ticks), 4),
                "n": n_ticks,
                "chance_r1": round(chance_r1_sum / max(1, n_ticks), 4),
                "chance_r5": round(chance_r5_sum / max(1, n_ticks), 4),
            },
        }

    # Evaluate both TRUE pure unimodal (text input masked too) and the legacy
    # text-present protocol so we can separate cross-modal signal from text shortcuts.
    variants: Dict[str, dict] = {}
    for variant_name, drop_text_in in (("text_masked", True), ("with_text", False)):
        sur_raw = {
            "v2a": {k: {"mse": [], "cos": []} for k in ("matched", "swapped", "shifted")},
            "a2v": {k: {"mse": [], "cos": []} for k in ("matched", "swapped", "shifted")},
        }
        pred_A_ticks: List[np.ndarray] = []
        tgt_A_ticks: List[np.ndarray] = []
        pred_V_ticks: List[np.ndarray] = []
        tgt_V_ticks: List[np.ndarray] = []
        with torch.no_grad():
            for i, clip in enumerate(val_clips):
                j = (i + 17) % n_val
                partner = val_clips[j]
                shift_ticks = 5 if (i % 2 == 0) else -5
                v_shift = torch.roll(clip["v_patches"], shifts=shift_ticks, dims=0)
                # V -> A_t: NO audio input (drop_a=True), only target audio changes.
                for tag, a_feat in (
                    ("matched", clip["a_ml13"]),
                    ("swapped", partner["a_ml13"]),
                    ("shifted", clip["a_ml13_shift"]),
                ):
                    out = _single_forward(
                        model, device, clip["v_patches"], a_feat,
                        clip["tick_text_ids"], clip["T"], eot_id,
                        drop_v=False, drop_a=True, drop_text_in=drop_text_in,
                        cross_modal=False, cross_modal_state=True, nce_weight=0.0,
                        nce_temp=args.xmodal_state_nce_temp,
                        xmodal_a2v_centered=xmodal_a2v_centered,
                        return_xmodal_state_preds=True,
                        seed=args.surprise_seed + i, max_seq_len=max_seq_len,
                    )
                    preds = out["xmodal_state_preds"]
                    pred = preds["v2a_pred_tick"].float()
                    tgt = preds["v2a_tgt_tick"].float()
                    if pred.numel() == 0 or tgt.numel() == 0:
                        mse, cos = 0.0, 0.0
                    else:
                        mse = float(F.mse_loss(pred, tgt).item())
                        cos = float(F.cosine_similarity(pred, tgt, dim=-1).mean().item())
                    sur_raw["v2a"][tag]["mse"].append(mse)
                    sur_raw["v2a"][tag]["cos"].append(cos)
                    if tag == "matched":
                        pred_A_ticks.append(pred.detach().cpu().numpy())
                        tgt_A_ticks.append(tgt.detach().cpu().numpy())
                # A -> V_t: NO vision input (drop_v=True), only target vision changes.
                for tag, v_feat in (
                    ("matched", clip["v_patches"]),
                    ("swapped", partner["v_patches"]),
                    ("shifted", v_shift),
                ):
                    out = _single_forward(
                        model, device, v_feat, clip["a_ml13"],
                        clip["tick_text_ids"], clip["T"], eot_id,
                        drop_v=True, drop_a=False, drop_text_in=drop_text_in,
                        cross_modal=False, cross_modal_state=True, nce_weight=0.0,
                        nce_temp=args.xmodal_state_nce_temp,
                        xmodal_a2v_centered=xmodal_a2v_centered,
                        return_xmodal_state_preds=True,
                        seed=args.surprise_seed + i, max_seq_len=max_seq_len,
                    )
                    preds = out["xmodal_state_preds"]
                    pred = preds["a2v_pred_tick"].float()
                    tgt = preds["a2v_tgt_tick"].float()
                    if pred.numel() == 0 or tgt.numel() == 0:
                        mse, cos = 0.0, 0.0
                    else:
                        mse = float(F.mse_loss(pred, tgt).item())
                        cos = float(F.cosine_similarity(pred, tgt, dim=-1).mean().item())
                    sur_raw["a2v"][tag]["mse"].append(mse)
                    sur_raw["a2v"][tag]["cos"].append(cos)
                    if tag == "matched":
                        pred_V_ticks.append(pred.detach().cpu().numpy())
                        tgt_V_ticks.append(tgt.detach().cpu().numpy())

        surprise_out: Dict[str, dict] = {}
        for direction in ("v2a", "a2v"):
            d = sur_raw[direction]
            m_mse = np.array(d["matched"]["mse"], dtype=np.float64)
            m_cos = np.array(d["matched"]["cos"], dtype=np.float64)
            m_cos_err = 1.0 - m_cos
            out_d: Dict[str, dict] = {}
            for comp_name, ckey, clabel in (
                ("match_vs_swap", "swapped", "swapped"),
                ("sync_vs_shift_2p5s", "shifted", "shifted"),
            ):
                c_mse = np.array(d[ckey]["mse"], dtype=np.float64)
                c_cos = np.array(d[ckey]["cos"], dtype=np.float64)
                c_cos_err = 1.0 - c_cos
                acc_m, auc_m = _auroc_pairwise(m_mse, c_mse)
                acc_c, auc_c = _auroc_pairwise(m_cos_err, c_cos_err)
                out_d[comp_name] = {
                    "mse": {
                        "pairwise_acc": round(acc_m, 4),
                        "auroc": round(auc_m, 4),
                        "mean_err_matched": round(float(m_mse.mean()), 5),
                        f"mean_err_{clabel}": round(float(c_mse.mean()), 5),
                        "mean_mse_matched": round(float(m_mse.mean()), 5),
                        f"mean_mse_{clabel}": round(float(c_mse.mean()), 5),
                    },
                    "cosine": {
                        "pairwise_acc": round(acc_c, 4),
                        "auroc": round(auc_c, 4),
                        "mean_cos_matched": round(float(m_cos.mean()), 5),
                        f"mean_cos_{clabel}": round(float(c_cos.mean()), 5),
                        "mean_cos_err_matched": round(float(m_cos_err.mean()), 5),
                        f"mean_cos_err_{clabel}": round(float(c_cos_err.mean()), 5),
                    },
                }
            out_d["n_clips"] = n_val
            surprise_out[direction] = out_d

        ret_out = {}
        if pred_A_ticks:
            ret_out["v2a"] = _retrieval_summary(pred_A_ticks, tgt_A_ticks)
        if pred_V_ticks:
            ret_out["a2v"] = _retrieval_summary(pred_V_ticks, tgt_V_ticks)
        variants[variant_name] = {
            "surprise": surprise_out,
            "retrieval": ret_out,
            "cross_modal_state": {
                "v2a_mse": round(float(np.mean(sur_raw["v2a"]["matched"]["mse"])), 5),
                "v2a_cos": round(float(np.mean(sur_raw["v2a"]["matched"]["cos"])), 5),
                "a2v_mse": round(float(np.mean(sur_raw["a2v"]["matched"]["mse"])), 5),
                "a2v_cos": round(float(np.mean(sur_raw["a2v"]["matched"]["cos"])), 5),
            },
        }

    return {
        "xmodal_a2v_centered": bool(xmodal_a2v_centered),
        "a2v_target_space": "centered_clip_dynamics" if xmodal_a2v_centered else "raw_layer_norm_state",
        "ppl": ppl_res,
        "non_regression": {
            "a_recon": round(float(np.mean(full_recon_vals)) if full_recon_vals else 0.0, 5),
            "v_flow": round(float(np.mean(full_v_flow_vals)) if full_v_flow_vals else 0.0, 5),
            "a_flow": round(float(np.mean(full_a_flow_vals)) if full_a_flow_vals else 0.0, 5),
        },
        # Primary metrics are TRUE pure-unimodal (target modality AND text inputs masked).
        "cross_modal_state": variants["text_masked"]["cross_modal_state"],
        "surprise": variants["text_masked"]["surprise"],
        "retrieval": variants["text_masked"]["retrieval"],
        # Legacy text-present protocol (kept for direct comparison with mimir-21).
        "cross_modal_state_with_text_input": variants["with_text"]["cross_modal_state"],
        "surprise_with_text_input": variants["with_text"]["surprise"],
        "retrieval_with_text_input": variants["with_text"]["retrieval"],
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
    arm_names = list(results["arms"].keys())
    evals = [results["arms"][n]["eval"] for n in arm_names]

    def _get(e, path):
        cur = e
        for key in path:
            if isinstance(cur, dict):
                cur = cur.get(key, 0.0)
            else:
                return 0.0
        return cur

    rows = [
        ("PPL Full", ("ppl", "full", "ppl")),
        ("PPL Blind", ("ppl", "blind", "ppl")),
        ("PPL Deaf", ("ppl", "deaf", "ppl")),
        ("PPL Deaf+NoTextIn", ("ppl", "deaf_no_text_in", "ppl")),
        ("a_recon (Full)", ("non_regression", "a_recon")),
        ("v_flow (Full)", ("non_regression", "v_flow")),
        ("a_flow (Full)", ("non_regression", "a_flow")),
    ]
    for direction in ("v2a", "a2v"):
        for comp in ("match_vs_swap", "sync_vs_shift_2p5s"):
            for metric in ("mse", "cosine"):
                base = ("surprise", direction, comp, metric)
                rows.append((f"Surprise {direction.upper()} {comp} {metric} acc", base + ("pairwise_acc",)))
                rows.append((f"Surprise {direction.upper()} {comp} {metric} AUROC", base + ("auroc",)))
    for direction in ("v2a", "a2v"):
        for ret_key, label in (("clip_level", "clip"), ("within_clip_tick", "tick")):
            rows.append((f"Retrieval {label} {direction.upper()} R@1", ("retrieval", direction, ret_key, "r1")))
            rows.append((f"Retrieval {label} {direction.upper()} R@5", ("retrieval", direction, ret_key, "r5")))

    header = f"  {'Metric':42s}" + "".join(f"{n:>22s}" for n in arm_names)
    log("=== Side-by-side 3-arm results ===")
    log(header)
    for label, path in rows:
        vals = [_get(e, path) for e in evals]
        log(f"  {label:42s}" + "".join(f"{v:>22.4f}" for v in vals))


def _delta_summary(a: dict, b: dict) -> dict:
    out = {}
    ea, eb = a["eval"], b["eval"]
    for cond in ("full", "blind", "deaf", "deaf_no_text_in"):
        out[f"ppl_{cond}"] = round(eb["ppl"][cond]["ppl"] - ea["ppl"][cond]["ppl"], 4)
    for k in ("a_recon", "v_flow", "a_flow"):
        out[k] = round(eb["non_regression"][k] - ea["non_regression"][k], 5)
    for direction in ("v2a", "a2v"):
        for comp in ("match_vs_swap", "sync_vs_shift_2p5s"):
            for metric in ("mse", "cosine"):
                for stat in ("pairwise_acc", "auroc"):
                    out[f"surprise_{direction}_{comp}_{metric}_{stat}"] = round(
                        eb["surprise"][direction][comp][metric][stat]
                        - ea["surprise"][direction][comp][metric][stat], 4
                    )
        for ret_key, label in (("clip_level", "clip"), ("within_clip_tick", "tick")):
            for stat in ("r1", "r5"):
                out[f"retrieval_{label}_{direction}_{stat}"] = round(
                    eb["retrieval"][direction][ret_key][stat]
                    - ea["retrieval"][direction][ret_key][stat], 4
                )
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Mimir v15b 3060 Cross-Modal Masked STATE + Tick InfoNCE A/B")
    ap.add_argument("--data-dir", default="data/wds_3060_pilot")
    ap.add_argument("--out-json", default=None, help="Output JSON path (default: mimir23 A/B or mimir24 v15_fixed confirmation path)")
    ap.add_argument("--arms", default="all", choices=["all", "v15_fixed"], help="Which arm set to run: all (mimir-23 3-arm A/B) or v15_fixed (only fixed v15 arm 3)")
    ap.add_argument("--single-arm-v15-fixed", action="store_true", default=False, help="Alias for --arms v15_fixed")
    ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--hf-token-file", default=None, help="Optional path to HF token file for private subset download")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-warmup", type=int, default=100)
    ap.add_argument("--freeze-backbone-steps", type=int, default=120)
    ap.add_argument("--grad-checkpoint", action="store_true", default=False)
    ap.add_argument("--p-drop-audio", type=float, default=0.25)
    ap.add_argument("--p-drop-vision", type=float, default=0.25)
    ap.add_argument("--xmodal-state-weight", type=float, default=0.5)
    ap.add_argument("--xmodal-state-nce-weight", type=float, default=0.25)
    ap.add_argument("--xmodal-state-nce-temp", type=float, default=0.07)
    ap.add_argument("--drop-text-input-prob", type=float, default=0.5)
    ap.add_argument("--train-clips", type=int, default=1500)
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

    if args.single_arm_v15_fixed:
        args.arms = "v15_fixed"
    all_arm_cfgs = {
        "control_unimodal": {
            "vision_state_recon": True,  # present but unused for Arm 0
            "cross_modal_masked_state": False,
            "xmodal_state_weight": args.xmodal_state_weight,
            "xmodal_state_nce_weight": 0.0,
            "xmodal_state_nce_temp": args.xmodal_state_nce_temp,
            "drop_text_input_prob": 0.0,
            "xmodal_v2a_separate_head": False,
            "xmodal_a2v_centered": False,
        },
        "xmodal_state_mse": {
            "vision_state_recon": True,
            "cross_modal_masked_state": True,
            "xmodal_state_weight": args.xmodal_state_weight,
            "xmodal_state_nce_weight": 0.0,
            "xmodal_state_nce_temp": args.xmodal_state_nce_temp,
            "drop_text_input_prob": args.drop_text_input_prob,
            "xmodal_v2a_separate_head": False,
            "xmodal_a2v_centered": False,
        },
        "xmodal_state_nce": {
            "vision_state_recon": True,
            "cross_modal_masked_state": True,
            "xmodal_state_weight": args.xmodal_state_weight,
            "xmodal_state_nce_weight": args.xmodal_state_nce_weight,
            "xmodal_state_nce_temp": args.xmodal_state_nce_temp,
            "drop_text_input_prob": args.drop_text_input_prob,
            "xmodal_v2a_separate_head": False,
            "xmodal_a2v_centered": False,
        },
        "v15_fixed": {
            "vision_state_recon": True,
            "cross_modal_masked_state": True,
            "xmodal_state_weight": 0.5,
            "xmodal_state_nce_weight": 0.5,
            "xmodal_state_nce_temp": args.xmodal_state_nce_temp,
            "drop_text_input_prob": args.drop_text_input_prob,
            "xmodal_v2a_separate_head": True,
            "xmodal_a2v_centered": True,
        },
    }
    if args.arms == "v15_fixed":
        arm_cfgs = {"v15_fixed": all_arm_cfgs["v15_fixed"]}
    else:
        arm_cfgs = {k: all_arm_cfgs[k] for k in ("control_unimodal", "xmodal_state_mse", "xmodal_state_nce")}
    arms_results = {}
    for arm_name, cfg in arm_cfgs.items():
        log(f"=== Training arm: {arm_name} (steps={args.steps}, micro_bs={args.micro_bs}, grad_accum={args.grad_accum}) ===")
        res, _ = train_arm(arm_name, cfg, train_clips, val_clips, args, device, tokenizer)
        arms_results[arm_name] = res
        gc.collect()
        torch.cuda.empty_cache()

    # Cleanup /tmp scratch.
    for scratch in (
        Path("/tmp/opencode/mimir23_scratch"),
        Path("/tmp/opencode/mimir21_scratch"),
    ):
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)

    is_v15_fixed = args.arms == "v15_fixed"
    if args.out_json:
        out_json_path = Path(args.out_json)
    elif is_v15_fixed:
        out_json_path = Path("docs/results/mimir24_3060_v15_fixed_confirm.json")
    else:
        out_json_path = Path("docs/results/mimir23_3060_xmodal_state_ab.json")
    results = {
        "issue": "mimir-24" if is_v15_fixed else "mimir-23",
        "experiment": (
            "Mimir v15 Fixed Confirmation: Decoupled V->A_t Head + Centered A->V_t InfoNCE (local RTX 3060)"
            if is_v15_fixed
            else "Mimir v15 Prototype B: Cross-Modal Masked STATE Prediction + Tick InfoNCE A/B (local RTX 3060)"
        ),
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
            "vision_state_recon": True,
            "cross_modal_masked_state_arms": list(arm_cfgs.keys()),
            "xmodal_state_weight": args.xmodal_state_weight,
            "xmodal_state_nce_weight": args.xmodal_state_nce_weight,
            "xmodal_state_nce_temp": args.xmodal_state_nce_temp,
            "drop_text_input_prob": args.drop_text_input_prob,
            "state_wavlm_layers": "sampled K=audio_ml_sample_layers (3) during train; all 13 deterministic at eval",
            "steps": args.steps,
            "micro_bs": args.micro_bs,
            "grad_accum": args.grad_accum,
            "global_bs": args.micro_bs * args.grad_accum,
            "max_seq_len": args.max_seq_len,
            "lr": args.lr,
            "lr_warmup_steps": args.lr_warmup,
            "freeze_backbone_steps": args.freeze_backbone_steps,
            "grad_checkpoint": bool(args.grad_checkpoint),
            "p_drop_audio": args.p_drop_audio,
            "p_drop_vision": args.p_drop_vision,
            "v_cut_cos_thresh": args.v_cut_cos_thresh,
            "flow_noise_seed_base": args.flow_seed,
            "surprise_noise_seed_base": args.surprise_seed,
            "shift_seconds": SHIFT_SECONDS,
            "shift_sign_rule": "alternating +2.5s (even clip idx) / -2.5s (odd clip idx) applied to both audio waveform and vision tick features",
            "feature_cache": "RAM pre-extracted frozen DINOv2 patches + 13L WavLM frames (identical across all arms)",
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
    }
    if is_v15_fixed:
        results["config"]["v15_fixed_arm_config"] = arm_cfgs["v15_fixed"]
        ref_path = ROOT / "docs/results/mimir23_3060_xmodal_state_ab.json"
        if ref_path.exists():
            try:
                ref = json.loads(ref_path.read_text(encoding="utf-8"))
                a0 = ref["arms"]["control_unimodal"]
                a2 = ref["arms"]["xmodal_state_nce"]
                a3 = arms_results["v15_fixed"]
                ar0 = a0["eval"]["non_regression"]["a_recon"]
                ar2 = a2["eval"]["non_regression"]["a_recon"]
                ar3 = a3["eval"]["non_regression"]["a_recon"]
                a2v2_sync = a2["eval"]["surprise"]["a2v"]["sync_vs_shift_2p5s"]["cosine"]["pairwise_acc"]
                a2v3_sync = a3["eval"]["surprise"]["a2v"]["sync_vs_shift_2p5s"]["cosine"]["pairwise_acc"]
                a2v2_r1 = a2["eval"]["retrieval"]["a2v"]["within_clip_tick"]["r1"]
                a2v3_r1 = a3["eval"]["retrieval"]["a2v"]["within_clip_tick"]["r1"]
                v2a2_sync = a2["eval"]["surprise"]["v2a"]["sync_vs_shift_2p5s"]["cosine"]["pairwise_acc"]
                v2a3_sync = a3["eval"]["surprise"]["v2a"]["sync_vs_shift_2p5s"]["cosine"]["pairwise_acc"]
                v2a2_r1 = a2["eval"]["retrieval"]["v2a"]["within_clip_tick"]["r1"]
                v2a3_r1 = a3["eval"]["retrieval"]["v2a"]["within_clip_tick"]["r1"]
                results["mimir23_reference"] = {
                    "path": str(ref_path),
                    "arm0_control": {
                        "a_recon": ar0,
                        "ppl_full": a0["eval"]["ppl"]["full"]["ppl"],
                        "ppl_deaf_no_text_in": a0["eval"]["ppl"]["deaf_no_text_in"]["ppl"],
                        "v2a_sync_acc": a0["eval"]["surprise"]["v2a"]["sync_vs_shift_2p5s"]["cosine"]["pairwise_acc"],
                        "v2a_tick_r1": a0["eval"]["retrieval"]["v2a"]["within_clip_tick"]["r1"],
                        "a2v_sync_acc": a0["eval"]["surprise"]["a2v"]["sync_vs_shift_2p5s"]["cosine"]["pairwise_acc"],
                        "a2v_tick_r1": a0["eval"]["retrieval"]["a2v"]["within_clip_tick"]["r1"],
                    },
                    "arm2_shared_head": {
                        "a_recon": ar2,
                        "ppl_full": a2["eval"]["ppl"]["full"]["ppl"],
                        "ppl_deaf_no_text_in": a2["eval"]["ppl"]["deaf_no_text_in"]["ppl"],
                        "v2a_sync_acc": v2a2_sync,
                        "v2a_tick_r1": v2a2_r1,
                        "a2v_sync_acc": a2v2_sync,
                        "a2v_tick_r1": a2v2_r1,
                    },
                }
                results["pass_gates_vs_mimir23"] = {
                    "gate1_full_a_recon_recovery": {
                        "description": "Full-mode a_recon recovers toward Arm 0 0.64 (vs Arm 2 0.842); pass if <= 0.70 and within 0.05 of Arm 0",
                        "arm0_control": ar0,
                        "arm2_shared_head": ar2,
                        "arm3_v15_fixed": ar3,
                        "threshold_le_0p70": bool(ar3 <= 0.70),
                        "within_0p05_of_arm0": bool(abs(ar3 - ar0) <= 0.05),
                        "passed": bool(ar3 <= 0.70 and abs(ar3 - ar0) <= 0.05),
                    },
                    "gate2_pure_v2a_sync_and_tick_r1": {
                        "description": "Pure V->A_t cosine Sync vs +-2.5s Shift >= 0.72 AND within-clip Tick R@1 >= 0.12",
                        "arm2_shared_head": {"sync_acc": v2a2_sync, "tick_r1": v2a2_r1},
                        "arm3_v15_fixed": {"sync_acc": v2a3_sync, "tick_r1": v2a3_r1},
                        "sync_threshold": 0.72,
                        "tick_r1_threshold": 0.12,
                        "sync_passed": bool(v2a3_sync >= 0.72),
                        "tick_r1_passed": bool(v2a3_r1 >= 0.12),
                        "passed": bool(v2a3_sync >= 0.72 and v2a3_r1 >= 0.12),
                    },
                    "centered_a2v_signal_report": {
                        "description": "Honest report of whether centered A->V_t dynamics unlock >0.50 Sync vs Shift and >0.05 Tick R@1",
                        "arm2_shared_head": {"sync_acc": a2v2_sync, "tick_r1": a2v2_r1},
                        "arm3_v15_fixed_centered": {"sync_acc": a2v3_sync, "tick_r1": a2v3_r1},
                        "sync_acc_gt_0p50": bool(a2v3_sync > 0.50),
                        "tick_r1_gt_0p05": bool(a2v3_r1 > 0.05),
                    },
                }
                results["delta_v15_fixed_minus_mimir23_arm0"] = _delta_summary(a0, a3)
                results["delta_v15_fixed_minus_mimir23_arm2"] = _delta_summary(a2, a3)
            except Exception as e:
                log(f"WARNING: could not compute mimir-23 reference gates: {e}")
    else:
        results["delta_arm1_minus_arm0"] = _delta_summary(
            arms_results["control_unimodal"], arms_results["xmodal_state_mse"]
        )
        results["delta_arm2_minus_arm1"] = _delta_summary(
            arms_results["xmodal_state_mse"], arms_results["xmodal_state_nce"]
        )
        results["delta_arm2_minus_arm0"] = _delta_summary(
            arms_results["control_unimodal"], arms_results["xmodal_state_nce"]
        )
    out_path = out_json_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"Saved {out_path} ({out_path.stat().st_size} bytes) in {results['wall_time_s']}s total")
    print_side_by_side(results)


if __name__ == "__main__":
    main()
