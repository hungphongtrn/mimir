#!/usr/bin/env python3
"""Frozen apples-to-apples evaluation for mimir-15 (all-6-layer WavLM preservation).

Evaluates the two new local RTX 3060 runs (ml6_all6_delta_recon and
ml6_all6_delta_recon_skip) on the exact same cremad_ml6.pt / voxparadox_ml6.pt /
val_ml6.pt protocol as mimir-14 Phase 3, copies the frozen saved numbers for
Raw L12, Raw ML6 (SALMONN-2) and prior ml6_delta_flow_l4l12tgt from
docs/results/multilayer_wavlm_3060_ab.json, and adds a clearly labeled diagnostic
reference concat(Raw ML6 4608-d + Run 2 audio 512-d) on CREMA-D and VoxParadox.

Usage:
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_multilayer_wavlm_3060_preserve.py \
      --data-dir data/multilayer_wavlm_pilot \
      --ckpt-dir runs/multilayer_wavlm_3060_v2 \
      --prior-json docs/results/multilayer_wavlm_3060_ab.json \
      --out-json docs/results/multilayer_wavlm_3060_preserve.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_av_nextvec_3060 as ev  # noqa: E402
from mimir.model_av_encoder import load_av_checkpoint  # noqa: E402

NEW_RUNS = ("ml6_all6_delta_recon", "ml6_all6_delta_recon_skip")
PRIOR_COPY = (
    "raw_l12_baseline",
    "raw_ml6_salmonn2_baseline",
    "l12_delta_flow",
    "ml6_delta_flow_l12tgt",
    "ml6_delta_flow_l4l12tgt",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def summarize_entry(r: dict) -> dict:
    cr = r.get("cremad")
    vox = r.get("voxparadox")
    val = r.get("val_mt", {})
    out = {}
    if cr is not None:
        out.update({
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
        })
    if vox is not None:
        out.update({
            "vox_linear_macro_gt_acc": vox["_macro"]["gt_acc"],
            "vox_linear_macro_ala": vox["_macro"]["ala"],
            "vox_linear_overall_gt_acc": vox["_overall"]["gt_acc"],
            "vox_linear_overall_ala": vox["_overall"]["ala"],
        })
    if val:
        ps = val.get("persistence_skill", {})
        er = val.get("effective_rank", {})
        er_key = "layer_8" if "layer_8" in er else next(iter(er), None)
        out.update({
            "val_persistence_skill_v_h1": ps.get("v_h1", {}).get("persistence_skill"),
            "val_persistence_skill_v_h2": ps.get("v_h2", {}).get("persistence_skill"),
            "val_persistence_skill_a_h1": ps.get("a_h1", {}).get("persistence_skill"),
            "val_persistence_skill_a_h2": ps.get("a_h2", {}).get("persistence_skill"),
            "val_av_sync_probe_acc": val["av_sync"]["probe_acc"],
            "val_av_sync_cosine_auc": val["av_sync"]["cosine_auc"],
            "val_av_sync_cosine_margin": val["av_sync"]["cosine_margin"],
            "val_effective_rank_key": er_key,
            "val_effective_rank": er.get(er_key) if er_key else None,
        })
    return out


def eval_cremad_from_features(F_tr, F_va, get_swapped_full, labels_tr, labels_va, meta, device, n_classes):
    y_tr = torch.tensor(labels_tr, dtype=torch.long)
    y_va = torch.tensor(labels_va, dtype=torch.long)
    res = {"linear": {}, "mlp": {}}
    mlp_full = None
    for probe in ("linear", "mlp"):
        cond_metrics = {}
        for cond in ("full", "v_only", "a_only"):
            head, mu, sd, metrics = ev.fit_probe_head(
                F_tr[cond], y_tr, F_va[cond], y_va, n_classes, probe, device
            )
            cond_metrics[cond] = metrics
            if probe == "mlp" and cond == "full":
                mlp_full = (head, mu, sd)
        full_acc = cond_metrics["full"]["acc"]
        best_single = max(cond_metrics["v_only"]["acc"], cond_metrics["a_only"]["acc"])
        cond_metrics["fusion_gain_acc"] = round(float(full_acc - best_single), 4)
        cond_metrics["fusion_gain_macro_f1"] = round(
            float(cond_metrics["full"]["macro_f1"] - max(
                cond_metrics["v_only"]["macro_f1"], cond_metrics["a_only"]["macro_f1"]
            )), 4
        )
        res[probe] = cond_metrics

    X_va_full = F_va["full"]
    X_sw = get_swapped_full()
    head, mu, sd = mlp_full
    with torch.no_grad():
        pc = head(((X_va_full - mu) / sd).to(device)).argmax(-1).cpu().numpy()
        ps = head(((X_sw - mu) / sd).to(device)).argmax(-1).cpu().numpy()
    yo = np.array(labels_va)
    ya = np.array([labels_va[j] for j in meta["swap_j"]])
    res["causal_audio_swap"] = {
        "clean_acc": round(float((pc == yo).mean()), 4),
        "any_pred_change": round(float((ps != pc).mean()), 4),
        "audio_flip_to_target": round(float((ps == ya).mean()), 4),
        "retain_orig_label": round(float((ps == yo).mean()), 4),
        "n_val": len(labels_va),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "multilayer_wavlm_pilot"))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "runs" / "multilayer_wavlm_3060_v2"))
    ap.add_argument("--prior-json", default=str(ROOT / "docs" / "results" / "multilayer_wavlm_3060_ab.json"))
    ap.add_argument("--out-json", default=str(ROOT / "docs" / "results" / "multilayer_wavlm_3060_preserve.json"))
    ap.add_argument("--batch-size", type=int, default=24)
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
    prior = json.loads(Path(args.prior_json).read_text())
    log(f"stats={paths['stats']} crema={paths['crema']} vox={paths['vox']} val={paths['val']}")

    # Load the 6-layer eval datasets once.
    t0 = time.time()
    clips_tr, clips_va, labels_tr, labels_va, crema_meta = ev.load_cremad_clips(stats, 6, paths["crema"])
    vox_clips, vox_recs = ev.load_voxparadox_clips(stats, 6, paths["vox"])
    val_clips = ev.load_val_paired_clips(stats, 6, paths["val"])
    log(
        f"loaded eval sets L=6: CREMA {len(clips_tr)}/{len(clips_va)}, "
        f"Vox {len(vox_clips)}, val {len(val_clips)} ({time.time()-t0:.1f}s)"
    )

    results = {}
    # Frozen saved prior models (including Raw L12, Raw ML6, ml6_l4l12tgt).
    for name in PRIOR_COPY:
        if name not in prior.get("models", {}):
            raise KeyError(f"prior json missing model {name}")
        entry = json.loads(json.dumps(prior["models"][name]))
        entry.setdefault("info", {})["source"] = f"copied_from_prior:{Path(args.prior_json).name}"
        results[name] = entry

    # Evaluate the two new checkpoints.
    run_specs = []
    for run in NEW_RUNS:
        ckpt = ckpt_dir / run / "best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt}")
        model, payload = load_av_checkpoint(str(ckpt), map_location="cpu")
        model.to(device).eval()
        sum_path = ckpt_dir / run / "train_summary.json"
        train_summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
        log(
            f"loaded {run}: step={payload.get('step')} val_loss={payload.get('val_loss')} "
            f"params={model.parameter_count()} target_mode={model.audio_target_mode} "
            f"recon_w={model.ml6_recon_weight} skip={model.ml6_residual_skip}"
        )
        run_specs.append((run, model, payload, train_summary))

    for name, model, payload, train_summary in run_specs:
        info = {
            "is_baseline": False,
            "baseline_mode": None,
            "audio_num_layers": int(model.cfg.audio_num_layers),
            "audio_target_mode": model.audio_target_mode,
            "objective": model.objective,
            "ml6_recon_weight": model.ml6_recon_weight,
            "ml6_residual_skip": model.ml6_residual_skip,
            "step": payload.get("step"),
            "val_loss": payload.get("val_loss"),
            "param_count": payload.get("param_count"),
            "train_summary": train_summary,
            "delta_rms": payload.get("config", {}).get("delta_rms", {}),
        }
        log(f"=== evaluating {name} ===")
        ts = time.time()
        cremad_res = ev.eval_cremad(
            model, False, clips_tr, clips_va, labels_tr, labels_va, device, crema_meta,
            baseline_mode="raw_l12", stats=stats,
        )
        log(
            f"  CREMA-D ({time.time()-ts:.1f}s): linear full={cremad_res['linear']['full']['acc']:.4f} "
            f"v={cremad_res['linear']['v_only']['acc']:.4f} a={cremad_res['linear']['a_only']['acc']:.4f} "
            f"gain={cremad_res['linear']['fusion_gain_acc']:+.4f}; "
            f"MLP full={cremad_res['mlp']['full']['acc']:.4f} "
            f"swap flip={cremad_res['causal_audio_swap']['audio_flip_to_target']:.4f}"
        )
        t1 = time.time()
        vox_res = ev.eval_voxparadox(
            model, False, vox_clips, vox_recs, device, args.batch_size,
            baseline_mode="raw_l12", stats=stats,
        )
        log(
            f"  VoxParadox ({time.time()-t1:.1f}s): macro gt={vox_res['_macro']['gt_acc']:.4f} "
            f"ala={vox_res['_macro']['ala']:.4f}"
        )
        t2 = time.time()
        val_res = ev.eval_val_diagnostics(
            model, False, model.objective, val_clips, device, stats, baseline_mode="raw_l12",
        )
        ps = val_res["persistence_skill"]
        log(
            f"  val_ml6 ({time.time()-t2:.1f}s): persistence v_h1={ps.get('v_h1', {}).get('persistence_skill')} "
            f"a_h1={ps.get('a_h1', {}).get('persistence_skill')} "
            f"av_sync probe={val_res['av_sync']['probe_acc']:.4f}"
        )
        results[name] = {
            "info": info,
            "cremad": cremad_res,
            "voxparadox": vox_res,
            "val_mt": val_res,
        }
        log(f"  {name} total eval time {time.time()-ts:.1f}s")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------------------------------------------------------
    # Diagnostic reference ONLY: concat Raw ML6 (4608-d) + Run 2 (512-d)
    # ---------------------------------------------------------------
    run2_model = next(m for n, m, _, _ in run_specs if n == "ml6_all6_delta_recon_skip")
    log("=== building diagnostic concat(Raw ML6 + Run 2) features ===")
    if True:  # encode_clips is @torch.no_grad; keep grad enabled for probe head fitting
        # CREMA-D features
        raw_v_tr = ev.baseline_raw_features(clips_tr, "v_only", baseline_mode="raw_l12", stats=stats)
        raw_v_va = ev.baseline_raw_features(clips_va, "v_only", baseline_mode="raw_l12", stats=stats)
        raw_ml6_tr = ev.baseline_raw_features(clips_tr, "a_only", baseline_mode="raw_ml6", stats=stats)
        raw_ml6_va = ev.baseline_raw_features(clips_va, "a_only", baseline_mode="raw_ml6", stats=stats)
        run2_a_tr = ev.model_pooled_features(run2_model, clips_tr, device, "a_only", batch_size=args.batch_size)
        run2_a_va = ev.model_pooled_features(run2_model, clips_va, device, "a_only", batch_size=args.batch_size)

        F_tr = {
            "v_only": raw_v_tr,
            "a_only": torch.cat([raw_ml6_tr, run2_a_tr], dim=-1),
        }
        F_va = {
            "v_only": raw_v_va,
            "a_only": torch.cat([raw_ml6_va, run2_a_va], dim=-1),
        }
        F_tr["full"] = torch.cat([F_tr["v_only"], F_tr["a_only"]], dim=-1)
        F_va["full"] = torch.cat([F_va["v_only"], F_va["a_only"]], dim=-1)

        # Swapped audio (same CREMA-D sentence, different emotion) for causal swap
        swapped_clips = []
        for i, c in enumerate(clips_va):
            j = crema_meta["swap_j"][i]
            aj = clips_va[j]["a"]
            T = c["T"]
            if aj.shape[0] > T:
                aj = aj[:T]
            elif aj.shape[0] < T:
                aj = torch.cat([aj, aj[-1:].expand((T - aj.shape[0],) + tuple(aj.shape[1:]))], dim=0)
            swapped_clips.append({"v": c["v"], "a": aj, "T": T})
        sw_raw_v = ev.baseline_raw_features(swapped_clips, "v_only", baseline_mode="raw_l12", stats=stats)
        sw_raw_ml6 = ev.baseline_raw_features(swapped_clips, "a_only", baseline_mode="raw_ml6", stats=stats)
        sw_run2_a = ev.model_pooled_features(run2_model, swapped_clips, device, "a_only", batch_size=args.batch_size)

        def get_swapped_full():
            return torch.cat([sw_raw_v, sw_raw_ml6, sw_run2_a], dim=-1)

        diag_crema = eval_cremad_from_features(
            F_tr, F_va, get_swapped_full, labels_tr, labels_va, crema_meta, device, int(crema_meta["n_classes"]),
        )
        log(
            f"  diag CREMA-D: linear full={diag_crema['linear']['full']['acc']:.4f} "
            f"a_only={diag_crema['linear']['a_only']['acc']:.4f}; "
            f"MLP full={diag_crema['mlp']['full']['acc']:.4f}; "
            f"swap flip={diag_crema['causal_audio_swap']['audio_flip_to_target']:.4f}"
        )

        # VoxParadox features (audio-only)
        vox_raw_ml6 = ev.baseline_raw_features(vox_clips, "a_only", baseline_mode="raw_ml6", stats=stats)
        vox_run2_a = ev.model_pooled_features(run2_model, vox_clips, device, "a_only", batch_size=args.batch_size)
        vox_diag_feats = torch.cat([vox_raw_ml6, vox_run2_a], dim=-1).numpy()
        diag_vox = ev.run_vox_linear_probe(vox_diag_feats, vox_recs)
        diag_vox["feature_dim"] = int(vox_diag_feats.shape[1])
        log(
            f"  diag VoxParadox: macro gt={diag_vox['_macro']['gt_acc']:.4f} "
            f"ala={diag_vox['_macro']['ala']:.4f}"
        )

    results["diag_raw_ml6_plus_run2"] = {
        "info": {
            "is_baseline": False,
            "diagnostic_reference_only": True,
            "baseline_mode": None,
            "audio_num_layers": 6,
            "audio_target_mode": "concat_diagnostic",
            "objective": "concat(raw_ml6_LN_4608, run2_a_only_512)",
            "feature_dim_full": 768 + 4608 + 512,
            "feature_dim_a_only": 4608 + 512,
            "note": (
                "DIAGNOSTIC REFERENCE ONLY (not a trained model): concatenates SALMONN-2 "
                "Raw ML6 audio features [4608] with Run 2 (ml6_all6_delta_recon_skip) "
                "pooled audio features [512]; full also includes raw DINOv2 vision [768]. "
                "Measures whether the trained Transformer adds complementary signal to Raw ML6."
            ),
        },
        "cremad": diag_crema,
        "voxparadox": diag_vox,
    }

    summary = {name: summarize_entry(r) for name, r in results.items()}
    baseline = summary.get("raw_ml6_salmonn2_baseline", {})
    deltas_vs_raw_ml6 = {}
    for name in list(NEW_RUNS) + ["diag_raw_ml6_plus_run2"]:
        s = summary.get(name, {})
        d = {}
        for k in (
            "cremad_linear_full_acc", "cremad_mlp_full_acc", "cremad_linear_a_only_acc",
            "cremad_causal_swap_audio_flip_to_target", "vox_linear_macro_gt_acc",
        ):
            if k in s and k in baseline and s[k] is not None and baseline[k] is not None:
                d[k] = round(float(s[k] - baseline[k]), 4)
        deltas_vs_raw_ml6[name] = d

    out = {
        "meta": {
            "issue": "mimir/mimir-15",
            "title": "Local RTX 3060 Multi-Layer WavLM Preservation Test (All-6-Layer Delta + Recon + Skip Wire vs Raw ML6 76.3%)",
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": str(device),
            "steps": 2000,
            "seed": 42,
            "new_runs": list(NEW_RUNS),
            "prior_json": str(args.prior_json),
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
            "val_mt": {"n_paired_clips": len(val_clips)},
            "protocol": {
                "apples_to_apples": "Exact same data/multilayer_wavlm_pilot, cremad_ml6.pt, voxparadox_ml6.pt, val_ml6.pt and eval_av_nextvec_3060.py frozen protocol as mimir-14 Phase 3.",
                "prior_models": "Raw L12, Raw ML6 (SALMONN-2), l12_delta_flow, ml6_delta_flow_l12tgt, ml6_delta_flow_l4l12tgt copied verbatim from docs/results/multilayer_wavlm_3060_ab.json.",
                "run1_ml6_all6_delta_recon": "delta_flow, audio_num_layers=6, ml6_target_mode=all6 (layer-conditioned 768-d Flow head, 2 sampled layers/train batch, all 6 at val), ml6_recon_weight=0.25, NO residual skip, num_samples=2, 2000 steps seed=42.",
                "run2_ml6_all6_delta_recon_skip": "Same as Run 1 plus learned 512-d residual skip wire from SALMONN-2 ML6 per-layer-LN concat [4608] around the 8 Transformer blocks (output strictly 512-d, masked to 0 on audio drop).",
                "diag_raw_ml6_plus_run2": "DIAGNOSTIC REFERENCE ONLY: concat(Raw ML6 [4608], Run 2 audio [512]); CREMA full also prepends raw vision [768]; evaluated with identical CREMA-D and VoxParadox probes.",
            },
        },
        "summary": summary,
        "deltas_vs_raw_ml6": deltas_vs_raw_ml6,
        "models": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    log(f"saved results -> {out_p}")


if __name__ == "__main__":
    main()
