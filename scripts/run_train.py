"""Turnkey launcher for Mimir 4V+4A+1W pure-Flow training on ANY GPU (3060 / 3090 / A100 / H100).

Usage:
    git clone <repo> && cd mimir
    hf auth login
    python scripts/run_train.py --preset 60m --steps 30000

What it does:
  1. Starts downloading --dataset-repo into --data-dir in a background thread
     via huggingface_hub.snapshot_download(..., max_workers=8).
  2. Simultaneously auto-tunes (micro_bs, grad_checkpoint, grad_accum) on the
     local GPU using synthetic 4V+4A+1W T=64 bf16 forward+backward+AdamW steps:
       - Prefers grad_checkpoint=False for maximum speed; only falls back to
         grad_checkpoint=True if micro_bs=4 OOMs.
       - Enforces peak_vram <= 0.85 * total_vram.
       - Picks highest measured ticks/sec throughput.
       - Computes grad_accum = max(1, round(target_eff_bs / best_micro_bs)).
  3. Cleans up probe VRAM, waits for download to complete, and launches
     scripts/train_a100_multitoken.py with the optimal flags.
"""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimir.model_v6 import MimirV6MultiToken, MultiTokenConfig
from train_a100_multitoken import PRESETS, compute_batch_loss

CANDIDATE_MICRO_BS = [4, 6, 8, 12, 16, 24, 32, 48, 64]


def _probe_config(preset: str, micro_bs: int, grad_checkpoint: bool, flow_num_samples: int, max_ticks: int, device: torch.device) -> Tuple[bool, float, float]:
    """Return (ok, ticks_per_sec, peak_vram_gb)."""
    model = None
    opt = None
    try:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        cfg = MultiTokenConfig(**PRESETS[preset], grad_checkpoint=grad_checkpoint)
        model = MimirV6MultiToken(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

        v = torch.randn(micro_bs, max_ticks, 4, 768)
        a = torch.randn(micro_bs, max_ticks, 4, 768)
        w = torch.randn(micro_bs, max_ticks, 1, 768)
        ht = torch.ones(micro_bs, max_ticks, dtype=torch.bool)
        pres = torch.ones(micro_bs, max_ticks, 3, dtype=torch.bool)
        val = torch.ones(micro_bs, max_ticks, dtype=torch.bool)
        bpe = [[[10, 20, 30] for _ in range(max_ticks)] for _ in range(micro_bs)]
        batch = (v, a, w, ht, pres, val, bpe)

        # Warmup step (allocates optimizer states + cudnn/SDPA buffers)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, _ = compute_batch_loss(model, batch, flow_num_samples, device)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            if peak_gb > 0.85 * total_gb:
                return False, 0.0, peak_gb
        else:
            peak_gb = 0.0

        # Timed step (2 iterations)
        t0 = time.perf_counter()
        n_iters = 2
        for _ in range(n_iters):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, _ = compute_batch_loss(model, batch, flow_num_samples, device)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        tps = (n_iters * micro_bs * max_ticks) / max(elapsed, 1e-6)
        return True, tps, peak_gb
    except torch.cuda.OutOfMemoryError:
        return False, 0.0, float("inf")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return False, 0.0, float("inf")
        raise
    finally:
        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def auto_tune_gpu(preset: str, target_eff_bs: int, flow_num_samples: int, max_ticks: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("[TUNE] No CUDA GPU detected; defaulting to micro_bs=2, grad_accum=1, grad_checkpoint=False")
        return 2, max(1, round(target_eff_bs / 2)), False

    props = torch.cuda.get_device_properties(device)
    total_gb = props.total_memory / (1024 ** 3)
    print(f"\n[TUNE] GPU: {props.name} ({total_gb:.1f} GB VRAM, cap={0.85*total_gb:.1f} GB) | preset={preset} | T={max_ticks}")

    best = None  # (tps, micro_bs, peak_gb, grad_ckpt)
    for grad_ckpt in (False, True):
        if grad_ckpt and best is not None:
            break  # Only fall back to grad_checkpoint=True if micro_bs=4 OOMs without it
        print(f"[TUNE] Sweeping micro_bs with grad_checkpoint={grad_ckpt}...")
        for mbs in CANDIDATE_MICRO_BS:
            ok, tps, peak_gb = _probe_config(preset, mbs, grad_ckpt, flow_num_samples, max_ticks, device)
            if ok:
                print(f"  micro_bs={mbs:2d} | OK   | peak={peak_gb:5.2f} GB ({peak_gb/total_gb*100:4.1f}%) | {tps:7.1f} ticks/s")
                if best is None or tps > best[0]:
                    best = (tps, mbs, peak_gb, grad_ckpt)
            else:
                tag = "OOM" if peak_gb == float("inf") else f"OVER_CAP ({peak_gb:.2f} GB)"
                print(f"  micro_bs={mbs:2d} | {tag}")
                break  # Larger micro_bs will also OOM / exceed cap

    if best is None:
        print("[TUNE WARN] Even micro_bs=4 with grad_checkpoint=True failed; falling back to micro_bs=2, grad_checkpoint=True")
        return 2, max(1, round(target_eff_bs / 2)), True

    tps, best_mbs, peak_gb, best_gc = best
    grad_accum = 1 if best_mbs >= target_eff_bs else max(1, round(target_eff_bs / best_mbs))
    eff_bs = best_mbs * grad_accum
    print(
        f"[TUNE] BEST: micro_bs={best_mbs}, grad_accum={grad_accum} (eff_bs={eff_bs}), "
        f"grad_checkpoint={best_gc}, peak={peak_gb:.2f} GB, throughput={tps:.1f} ticks/s"
    )
    return best_mbs, grad_accum, best_gc


def main():
    ap = argparse.ArgumentParser(description="Turnkey parallel download + GPU auto-tune + Mimir trainer")
    ap.add_argument("--dataset-repo", type=str, default="hungphongtrn/mimir-multitoken-2hz")
    ap.add_argument("--data-dir", type=str, default="data/features_a100_mt")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="60m")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--target-eff-bs", type=int, default=32)
    ap.add_argument("--flow-num-samples", type=int, default=4)
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--push-every", type=int, default=2000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--tune-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or f"checkpoints/mt_{args.preset}"
    dl_error: list[Optional[Exception]] = [None]
    dl_thread: Optional[threading.Thread] = None

    def _download():
        try:
            from huggingface_hub import snapshot_download
            print(f"[DL] Downloading {args.dataset_repo} -> {args.data_dir} (max_workers=8)...")
            t0 = time.time()
            snapshot_download(
                repo_id=args.dataset_repo,
                repo_type="dataset",
                local_dir=args.data_dir,
                max_workers=8,
            )
            print(f"[DL] Download complete in {time.time()-t0:.1f}s -> {args.data_dir}")
        except Exception as e:
            dl_error[0] = e
            print(f"[DL ERROR] {e}")

    # 1. Start HF download in background thread (in parallel with GPU auto-tuning!)
    if not args.skip_download and not args.tune_only and not args.dry_run:
        dl_thread = threading.Thread(target=_download, daemon=True)
        dl_thread.start()

    # 2. Auto-tune GPU throughput & VRAM
    if args.dry_run:
        best_mbs, grad_accum, best_gc = 8, max(1, round(args.target_eff_bs / 8)), False
        print(f"[DRY-RUN] Skipping GPU probe; example flags: micro_bs={best_mbs}, grad_accum={grad_accum}, grad_checkpoint={best_gc}")
    else:
        best_mbs, grad_accum, best_gc = auto_tune_gpu(args.preset, args.target_eff_bs, args.flow_num_samples)

    if args.tune_only:
        return

    # 3. Wait for download thread to finish
    if dl_thread is not None:
        dl_thread.join()
        if dl_error[0] is not None:
            print(f"[FATAL] Download failed: {dl_error[0]}")
            sys.exit(1)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "train_a100_multitoken.py"),
        "--preset", args.preset,
        "--data-dir", args.data_dir,
        "--out-dir", out_dir,
        "--steps", str(args.steps),
        "--micro-bs", str(best_mbs),
        "--grad-accum", str(grad_accum),
        "--flow-num-samples", str(args.flow_num_samples),
        "--push-every", str(args.push_every),
    ]
    if best_gc:
        cmd.append("--grad-checkpoint")
    if args.compile:
        cmd.append("--compile")
    if args.hf_repo:
        cmd.extend(["--hf-repo", args.hf_repo])

    print("\n[LAUNCH]", " ".join(cmd))
    if args.dry_run:
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
