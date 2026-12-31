#!/usr/bin/env python3
"""Phase 3 apples-to-apples frozen evaluation of 5 models on the multi-layer WavLM pilot.

Models (all evaluated on the exact same cremad_ml6.pt / voxparadox_ml6.pt / val_ml6.pt):
  1. raw_l12_baseline            - Raw frozen WavLM L12 pooled features (no Mimir backbone)
  2. raw_ml6_salmonn2_baseline   - Raw frozen SALMONN-2 MLF: per-token LN(768) per layer -> concat [4608]
  3. l12_delta_flow              - 37M delta_flow, --audio-num-layers 1 --ml6-target-mode l12
  4. ml6_delta_flow_l12tgt       - 42.8M delta_flow, --audio-num-layers 6 --ml6-target-mode l12
  5. ml6_delta_flow_l4l12tgt     - 42.8M delta_flow, --audio-num-layers 6 --ml6-target-mode l4_l12

Frozen eval metrics (identical protocol to scripts/eval_av_nextvec_3060.py):
  - CREMA-D: linear & MLP Full / V-only / A-only + Fusion Gain + Causal Audio-Swap
  - VoxParadox: 10-task 5-fold stratified linear probe (gt_acc + ALA)
  - val_ml6.pt: Persistence Skill V/A h1/h2, AV-Sync probe/cosine, Effective Rank

Usage:
  .venv/bin/python scripts/eval_multilayer_wavlm_3060_ab.py \
      --data-dir data/multilayer_wavlm_pilot \
      --ckpt-dir runs/multilayer_wavlm_3060 \
      --out-json docs/results/multilayer_wavlm_3060_ab.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_av_nextvec_3060 as ev  # noqa: E402
from mimir.model_av_encoder import load_av_checkpoint  # noqa: E402

RUN_NAMES = (
    "l12_delta_flow",
    "ml6_delta_flow_l12tgt",
    "ml6_delta_flow_l4l12tgt",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def summarize(results: dict) -> dict:
    summary = {}
    for name, r in results.items():
        cr = r["cremad"]
        vox = r["voxparadox"]
        val = r["val_mt"]
        ps = val.get("persistence_skill", {})
        er = val.get("effective_rank", {})
        er_key = "layer_8" if "layer_8" in er else next(iter(er), None)
        summary[name] = {
            "cremad_linear_full_acc": cr["linear"]["full"]["acc"],
            "cremad_linear_v_only_acc": cr["linear"]["v_only"]["acc"],
            "cremad_linear_a_only_acc": cr["linear"]["a_only"]["acc"],
            "cremad_linear_fusion_gain_acc": cr["linear"]["fusion_gain_acc"],
            "cremad_mlp_full_acc": cr["mlp"]["full"]["acc"],
            "cremad_mlp_v_only_acc": cr["mlp"]["v_only"]["acc"],
            "cremad_mlp_a_only_acc": cr["mlp"]["a_only"]["acc"],
            "cremad_mlp_fusion_gain_acc": cr["mlp"]["fusion_gain_acc"],
            "cremad_causal_swap_clean_acc": cr["causal_audio_swap"]["clean_acc"],
            "cremad_causal_swap_any_pred_change": cr["causal_audio_swap"]["any_pred_change"],
            "cremad_causal_swap_audio_flip_to_target": cr["causal_audio_swap"]["audio_flip_to_target"],
            "cremad_causal_swap_retain_orig_label": cr["causal_audio_swap"]["retain_orig_label"],
            "vox_linear_macro_gt_acc": vox["_macro"]["gt_acc"],
            "vox_linear_macro_ala": vox["_macro"]["ala"],
            "vox_linear_overall_gt_acc": vox["_overall"]["gt_acc"],
            "vox_linear_overall_ala": vox["_overall"]["ala"],
            "val_persistence_skill_v_h1": ps.get("v_h1", {}).get("persistence_skill"),
            "val_persistence_skill_v_h2": ps.get("v_h2", {}).get("persistence_skill"),
            "val_persistence_skill_a_h1": ps.get("a_h1", {}).get("persistence_skill"),
            "val_persistence_skill_a_h2": ps.get("a_h2", {}).get("persistence_skill"),
            "val_av_sync_probe_acc": val["av_sync"]["probe_acc"],
            "val_av_sync_cosine_auc": val["av_sync"]["cosine_auc"],
            "val_av_sync_cosine_margin": val["av_sync"]["cosine_margin"],
            "val_effective_rank_key": er_key,
            "val_effective_rank": er.get(er_key) if er_key else None,
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "multilayer_wavlm_pilot"))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "runs" / "multilayer_wavlm_3060"))
    ap.add_argument("--out-json", default=str(ROOT / "docs" / "results" / "multilayer_wavlm_3060_ab.json"))
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--steps", type=int, default=None, help="Training steps per run (recorded in meta)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    paths = ev.resolve_eval_paths(data_dir)
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"missing {k} path: {p}")
    stats = torch.load(paths["stats"], map_location="cpu", weights_only=False)
    log(f"stats={paths['stats']} crema={paths['crema']} vox={paths['vox']} val={paths['val']}")

    specs = [
        {
            "name": "raw_l12_baseline",
            "is_baseline": True,
            "baseline_mode": "raw_l12",
            "audio_num_layers": 1,
            "model": None,
        },
        {
            "name": "raw_ml6_salmonn2_baseline",
            "is_baseline": True,
            "baseline_mode": "raw_ml6",
            "audio_num_layers": 6,
            "model": None,
        },
    ]
    step_counts = {}
    for run in RUN_NAMES:
        ckpt_path = ckpt_dir / run / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_path}")
        model, payload = load_av_checkpoint(str(ckpt_path), map_location="cpu")
        model.to(device).eval()
        sum_path = ckpt_dir / run / "train_summary.json"
        train_summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
        if train_summary.get("steps"):
            step_counts[run] = int(train_summary["steps"])
        log(
            f"loaded {run}: step={payload.get('step')} val_loss={payload.get('val_loss')} "
            f"params={model.parameter_count()} audio_layers={model.audio_num_layers} "
            f"target_mode={model.audio_target_mode}"
        )
        specs.append({
            "name": run,
            "is_baseline": False,
            "baseline_mode": None,
            "audio_num_layers": int(model.cfg.audio_num_layers),
            "model": model,
            "payload": payload,
            "train_summary": train_summary,
            "objective": model.objective,
            "audio_target_mode": model.audio_target_mode,
        })

    # Load datasets once per audio layer setting (1 for L12 views, 6 for ML6 views)
    data_cache = {}

    def get_data(L: int):
        if L in data_cache:
            return data_cache[L]
        t0 = time.time()
        clips_tr, clips_va, labels_tr, labels_va, crema_meta = ev.load_cremad_clips(
            stats, L, paths["crema"]
        )
        vox_clips, vox_recs = ev.load_voxparadox_clips(stats, L, paths["vox"])
        val_clips = ev.load_val_paired_clips(stats, L, paths["val"])
        log(
            f"loaded eval sets L={L}: CREMA {len(clips_tr)}/{len(clips_va)}, "
            f"Vox {len(vox_clips)}, val {len(val_clips)} ({time.time()-t0:.1f}s)"
        )
        data_cache[L] = (clips_tr, clips_va, labels_tr, labels_va, crema_meta, vox_clips, vox_recs, val_clips)
        return data_cache[L]

    results = {}
    for spec in specs:
        name = spec["name"]
        L = int(spec["audio_num_layers"])
        is_baseline = bool(spec["is_baseline"])
        baseline_mode = spec["baseline_mode"] or "raw_l12"
        model = spec["model"]
        clips_tr, clips_va, labels_tr, labels_va, crema_meta, vox_clips, vox_recs, val_clips = get_data(L)

        info = {
            "is_baseline": is_baseline,
            "baseline_mode": baseline_mode if is_baseline else None,
            "audio_num_layers": L,
            "audio_target_mode": spec.get("audio_target_mode") if not is_baseline else None,
            "objective": spec.get("objective") if not is_baseline else None,
        }
        if is_baseline:
            info["param_count"] = None
            info["note"] = (
                "Raw frozen DINOv2 + WavLM pooled features (no Mimir backbone)"
                if baseline_mode == "raw_l12"
                else "Raw frozen SALMONN-2 MLF: per-token LayerNorm(768) per layer -> concat 6 layers [4608] -> pooled mean"
            )
        else:
            payload = spec["payload"]
            info.update({
                "step": payload.get("step"),
                "val_loss": payload.get("val_loss"),
                "param_count": payload.get("param_count"),
                "train_summary": spec["train_summary"],
                "delta_rms": payload.get("config", {}).get("delta_rms", {}),
            })

        log(f"=== evaluating {name} (L={L}, baseline={is_baseline}/{baseline_mode}) ===")
        t0 = time.time()
        cremad_res = ev.eval_cremad(
            model, is_baseline, clips_tr, clips_va, labels_tr, labels_va, device, crema_meta,
            baseline_mode=baseline_mode, stats=stats,
        )
        log(
            f"  CREMA-D ({time.time()-t0:.1f}s): linear full={cremad_res['linear']['full']['acc']:.4f} "
            f"v={cremad_res['linear']['v_only']['acc']:.4f} a={cremad_res['linear']['a_only']['acc']:.4f} "
            f"gain={cremad_res['linear']['fusion_gain_acc']:+.4f}; "
            f"MLP full={cremad_res['mlp']['full']['acc']:.4f} v={cremad_res['mlp']['v_only']['acc']:.4f} "
            f"a={cremad_res['mlp']['a_only']['acc']:.4f} gain={cremad_res['mlp']['fusion_gain_acc']:+.4f}; "
            f"swap flip={cremad_res['causal_audio_swap']['audio_flip_to_target']:.4f}"
        )
        t1 = time.time()
        vox_res = ev.eval_voxparadox(
            model, is_baseline, vox_clips, vox_recs, device, args.batch_size,
            baseline_mode=baseline_mode, stats=stats,
        )
        log(
            f"  VoxParadox ({time.time()-t1:.1f}s): macro gt={vox_res['_macro']['gt_acc']:.4f} "
            f"ala={vox_res['_macro']['ala']:.4f} overall gt={vox_res['_overall']['gt_acc']:.4f} "
            f"ala={vox_res['_overall']['ala']:.4f}"
        )
        t2 = time.time()
        val_res = ev.eval_val_diagnostics(
            model, is_baseline, None if is_baseline else spec.get("objective"),
            val_clips, device, stats, baseline_mode=baseline_mode,
        )
        ps = val_res["persistence_skill"]
        log(
            f"  val_ml6 ({time.time()-t2:.1f}s): persistence v_h1={ps.get('v_h1', {}).get('persistence_skill')} "
            f"a_h1={ps.get('a_h1', {}).get('persistence_skill')} "
            f"av_sync probe={val_res['av_sync']['probe_acc']:.4f} cos_auc={val_res['av_sync']['cosine_auc']:.4f}"
        )
        results[name] = {
            "info": info,
            "cremad": cremad_res,
            "voxparadox": vox_res,
            "val_mt": val_res,
        }
        log(f"  {name} total eval time {time.time()-t0:.1f}s")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.steps is not None:
        steps_val = int(args.steps)
    elif len(set(step_counts.values())) == 1 and step_counts:
        steps_val = next(iter(step_counts.values()))
    else:
        steps_val = step_counts

    out = {
        "meta": {
            "issue": "mimir/mimir-14",
            "title": "Multi-Layer WavLM-Only Pilot — Local RTX 3060 37M/42.8M Delta-Flow A/B",
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": str(device),
            "steps": steps_val,
            "seed": 42,
            "baselines": ["raw_l12_baseline", "raw_ml6_salmonn2_baseline"],
            "runs": list(RUN_NAMES),
            "data_dir": str(data_dir),
            "paths": {k: str(v) for k, v in paths.items()},
            "cremad_split": {
                "n_train": crema_meta["n_train"],
                "n_val": crema_meta["n_val"],
                "n_classes": crema_meta["n_classes"],
            },
            "voxparadox": {
                "n_items": len(vox_recs),
                "n_tasks": len({r["task_name"] for r in vox_recs}),
            },
            "val_mt": {"n_paired_clips": len(data_cache[1][7])},
            "protocol": {
                "raw_l12_baseline": "stats-normalized WavLM L12 (layer -1) mean-pooled over T*4 slots [768]",
                "raw_ml6_salmonn2_baseline": "per-token LayerNorm(768) per layer on raw a_ml6 -> concat 6 layers [4608] -> mean-pool over T*4 slots; cosine/retrieval use mean of per-layer LN ticks [768]",
                "frozen_eval": "Exact same eval_av_nextvec_3060.py protocol across all 5 models; model weights frozen; CREMA-D linear+MLP probes + Causal Audio-Swap; VoxParadox 5-fold per-task logistic probe (gt_acc + ALA); val_ml6 Persistence Skill, AV-Sync, Effective Rank",
            },
        },
        "summary": summarize(results),
        "models": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    log(f"saved results -> {out_p}")


if __name__ == "__main__":
    main()
