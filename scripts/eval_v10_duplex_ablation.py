"""Standalone 5-way Modality Ablation & Real-Time 2 Hz Latency Benchmark for MimirV10Duplex.

Tests whether Vision (face/gaze) + Audio (prosody/pitch) + Text (syntax) genuinely beat
audio-only or text-only turn-taking on held-out Seamless-interaction & Easy-Turn clips:
  1. Full V+A+W
  2. A+W (camera off / no Vision)
  3. V+W (mic muted / no Audio)
  4. W-only (text-only baseline)
  5. A-only (VAD / prosody-only baseline)
Plus measures single-tick 2 Hz full-duplex forward latency (ms) on GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimir.model_v10_duplex import MimirV10Duplex, collate_duplex
from train_v10_duplex_sft import evaluate_duplex, load_shard_records, make_synthetic_duplex_clips


def benchmark_tick_latency(model: MimirV10Duplex, clip: dict, stats: dict, device: torch.device, iters: int = 40) -> float:
    b = collate_duplex([clip], stats, max_w_per_tick=model.cfg.max_w_per_tick)
    fv = b["feat_vecs"].to(device)
    mt = b["mod_type"].to(device)
    sl = b["slot_ids"].to(device)
    ib = b["is_bot"].to(device)
    im = b["is_masked"].to(device)
    tk = b["tick_ids"].to(device)
    vt = b["valid_tok"].to(device)
    for _ in range(5):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = model.forward_packed(fv, mt, sl, ib, im, tk, vt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = model.forward_packed(fv, mt, sl, ib, im, tk, vt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / iters, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--stats-path", type=str, default="data/features_a100_mt/stats_mt.pt")
    ap.add_argument("--val-shard", type=str, default="", help="Held-out Seamless or Easy-Turn .pt shard")
    ap.add_argument("--max-clips", type=int, default=256)
    ap.add_argument("--out", type=str, default="docs/results/eval_v10_duplex_ablation.json")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = torch.load(args.stats_path, map_location="cpu", weights_only=False)
    model, meta = MimirV10Duplex.from_pretrained(args.ckpt, device=device)
    model.eval()
    rv, rstd = meta["residual_v"], meta["residual_v_std"]

    if args.smoke_test or not args.val_shard:
        clips = make_synthetic_duplex_clips(16, include_vision=True)
    else:
        clips = load_shard_records(Path(args.val_shard))[: args.max_clips]

    ablations = {}
    for name, kv, ka, kw in [
        ("Full_V_A_W", True, True, True),
        ("A_W_no_Vision", False, True, True),
        ("V_W_no_Audio", True, False, True),
        ("W_only_no_VA", False, False, True),
        ("A_only_no_VW", False, True, False),
    ]:
        ablations[name] = evaluate_duplex(
            model, clips, stats, device,
            residual_v=rv, residual_v_std=rstd,
            keep_v=kv, keep_a=ka, keep_w_ctx=kw,
        )
        print(f"  {name:16s} | F1={ablations[name]['macro_f1']:.4f} | Acc={ablations[name]['acc']:.4f} | FIR={ablations[name]['false_interrupt_rate']:.4f} | asst_ppl={ablations[name]['asst_ppl']}")

    lat_ms = benchmark_tick_latency(model, clips[0], stats, device)
    out = {
        "ckpt": args.ckpt,
        "n_clips": len(clips),
        "full_clip_forward_ms": lat_ms,
        "ablations": ablations,
    }
    print(f"  Latency: {lat_ms} ms/clip")
    if not args.smoke_test:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2))
        print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
