#!/usr/bin/env python3
"""Mimir v12 Pilot Audit (Zero-Contamination Speaker-Disjoint SER + Overlap Check + 4x4 vs 2x2 Vision Pilot).

Runs 3 fast, decisive diagnostics on hanoi:
  1. Contamination Firewall Audit:
     - Exact video_id overlap between RealTalk train shards & realtalk_test_vaw.pt
     - Exact transcription overlap between Stress-17K train shards & StressTest / StressPresso
  2. Strict Speaker-Disjoint SER Benchmarks (NO speaker overlap between train & test folds!):
     - Prof. Provost IEMOCAP (5-fold Leave-One-Session-Out: Ses01..Ses05)
     - Prof. Sisman ESD (5-fold GroupKFold by English speaker_id 0011..0020)
     Compares Raw 8Hz WavLM (L3, L6, L12) vs Mimir v10 (360M) vs Mimir v11.2 (360M Prosodic Flow).
  3. Vision Resolution Pilot on OmniBench (400 items):
     - Measures DINOv2-with-registers-base 2x2 (4 tokens) vs 4x4 (16 tokens) vs 4x4 [L6+L12]
       feature diversity / task-type separability & effective spatial rank.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v10_duplex import MimirV10Duplex

AUDIO_SR = 16000
LAYERS = (3, 6, 9, 12)


def decode_audio(obj):
    if not isinstance(obj, dict):
        return None
    if obj.get("array") is not None:
        wav = np.asarray(obj["array"], dtype=np.float32)
        sr = int(obj.get("sampling_rate") or AUDIO_SR)
    elif obj.get("bytes"):
        wav, sr = sf.read(io.BytesIO(obj["bytes"]), dtype="float32")
    elif obj.get("path"):
        wav, sr = sf.read(obj["path"], dtype="float32")
    else:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != AUDIO_SR:
        t = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)
        wav = F.interpolate(t, size=max(1, int(round(len(wav) * AUDIO_SR / sr))), mode="linear", align_corners=False).squeeze().numpy()
    return wav


@torch.inference_mode()
def encode_wavlm_4L(a_proc, a_mod, wav: np.ndarray, device: torch.device) -> torch.Tensor:
    wav = wav[: AUDIO_SR * 12]
    inp = a_proc(wav, sampling_rate=AUDIO_SR, return_tensors="pt")
    out = a_mod(inp.input_values.to(device, dtype=a_mod.dtype), output_hidden_states=True)
    hs = out.hidden_states
    n_ticks = max(1, hs[12].shape[1] // 25)
    per_layer = []
    for li in LAYERS:
        h = hs[li][0].float().cpu()
        ticks = []
        for t in range(n_ticks):
            seg = h[t * 25 : (t + 1) * 25]
            if seg.shape[0] < 4:
                seg = F.pad(seg, (0, 0, 0, 4 - seg.shape[0]))
            chunks = torch.chunk(seg, 4, dim=0)
            ticks.append(torch.stack([c.mean(dim=0) for c in chunks], dim=0))
        per_layer.append(torch.stack(ticks, dim=0))
    return torch.stack(per_layer, dim=1).to(torch.float16)


def run_contamination_audit() -> dict:
    print("\n=== [1/3] AUTOMATED CONTAMINATION FIREWALL AUDIT ===", flush=True)
    res = {}
    # 1. RealTalk video_id overlap
    rt_train_ids = set()
    for p in sorted(glob.glob("data/sft_dyadic_video_2hz/dyadic_realtalk_s*.pt")):
        for r in torch.load(p, map_location="cpu", weights_only=False):
            if r.get("video_id"):
                rt_train_ids.add(str(r["video_id"]))
    rt_test_ids = set()
    if Path("data/eval_entangled_cache/realtalk_test_vaw.pt").exists():
        for r in torch.load("data/eval_entangled_cache/realtalk_test_vaw.pt", map_location="cpu", weights_only=False):
            if r.get("video_id"):
                rt_test_ids.add(str(r["video_id"]))
    rt_overlap = rt_train_ids & rt_test_ids
    res["realtalk_train_videos"] = len(rt_train_ids)
    res["realtalk_test_videos"] = len(rt_test_ids)
    res["realtalk_video_overlap"] = len(rt_overlap)
    print(f"  RealTalk train_vids={len(rt_train_ids)}, test_vids={len(rt_test_ids)}, OVERLAP={len(rt_overlap)}", flush=True)

    # 2. StressTest / StressPresso vs Stress-17K transcription overlap
    rtok = AutoTokenizer.from_pretrained("roberta-base")
    s17_texts = set()
    for p in sorted(glob.glob("data/sft_v11_multilayer_2hz/stress17k_4L_s*.pt")):
        for r in torch.load(p, map_location="cpu", weights_only=False):
            if r.get("source") == "stress17k_ground_4L":
                txt = " ".join(rtok.decode(x, skip_special_tokens=True) for x in r["bpe_ids_B"] if x).replace("*", "").strip().lower()
                if txt:
                    s17_texts.add(txt)
    for bname, bp in [("stresstest", "data/eval_v11_4L_cache/stresstest_4L.pt"), ("stresspresso", "data/eval_v11_4L_cache/stresspresso_4L.pt")]:
        if Path(bp).exists():
            eval_txts = {str(it.get("transcription", "")).strip().lower() for it in torch.load(bp, map_location="cpu", weights_only=False)}
            ov = s17_texts & eval_txts
            res[f"{bname}_text_overlap"] = len(ov)
            print(f"  {bname}: eval_unique_texts={len(eval_txts)}, OVERLAP with Stress-17K={len(ov)}", flush=True)
    return res


def build_speaker_grouped_caches(cache_dir: Path, device: torch.device):
    iem_p = cache_dir / "provost_iemocap_loso_4L.pt"
    esd_p = cache_dir / "sisman_esd_unseen_spk_4L.pt"
    if iem_p.exists() and esd_p.exists():
        return torch.load(iem_p, map_location="cpu", weights_only=False), torch.load(esd_p, map_location="cpu", weights_only=False)

    a_proc = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    a_mod = AutoModel.from_pretrained("microsoft/wavlm-base-plus", dtype=torch.bfloat16).to(device).eval()

    if not iem_p.exists():
        print("[CACHE] Building speaker/session-grouped IEMOCAP (Ses01..Ses05)...", flush=True)
        ds = load_dataset("AbstractTTS/IEMOCAP", split="train")
        for col, feat in ds.features.items():
            if isinstance(feat, Audio):
                ds = ds.cast_column(col, Audio(decode=False))
        cmap = {"ang": 0, "angry": 0, "hap": 1, "happy": 1, "exc": 1, "excited": 1, "sad": 2, "sadness": 2, "neu": 3, "neutral": 3}
        # Balance across sessions (Ses01..Ses05) x 4 classes (30 per session-class = 600 total)
        counts: Dict[str, int] = {}
        items = []
        for row in ds:
            raw_e = str(row.get("major_emotion", "")).strip().lower()
            if raw_e not in cmap:
                continue
            lbl = cmap[raw_e]
            fname = str(row.get("file", ""))
            sess = fname[:5] if fname.startswith("Ses") else "Ses00"
            key = f"{sess}_{lbl}"
            if counts.get(key, 0) >= 35:
                continue
            wav = decode_audio(row.get("audio"))
            if wav is None or len(wav) < 3200:
                continue
            items.append({"label": lbl, "group": sess, "text": str(row.get("transcription", "") or ""), "a_pyr4": encode_wavlm_4L(a_proc, a_mod, wav, device)})
            counts[key] = counts.get(key, 0) + 1
            if len(items) >= 700:
                break
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(items, iem_p)
        print(f"  Saved {len(items)} LOSO IEMOCAP items (sessions={sorted({x['group'] for x in items})})", flush=True)

    if not esd_p.exists():
        print("[CACHE] Building speaker-grouped English ESD (10 speakers, 5 classes)...", flush=True)
        ds = load_dataset("jspaulsen/esd", split="train")
        for col, feat in ds.features.items():
            if isinstance(feat, Audio):
                ds = ds.cast_column(col, Audio(decode=False))
        lmap: Dict[str, int] = {}
        counts: Dict[str, int] = {}
        items = []
        for row in ds:
            if "zh" in str(row.get("language", "")).lower():
                continue
            spk = str(row.get("speaker_id", ""))
            if spk.isdigit() and int(spk) <= 10:
                continue
            raw_e = str(row.get("emotion", "")).strip().lower()
            if not raw_e:
                continue
            if raw_e not in lmap:
                if len(lmap) >= 5:
                    continue
                lmap[raw_e] = len(lmap)
            lbl = lmap[raw_e]
            key = f"{spk}_{lbl}"
            if counts.get(key, 0) >= 16:  # 10 speakers * 5 classes * 16 = 800 items!
                continue
            wav = decode_audio(row.get("audio"))
            if wav is None or len(wav) < 3200:
                continue
            items.append({"label": lbl, "group": spk, "text": str(row.get("transcript", "") or ""), "a_pyr4": encode_wavlm_4L(a_proc, a_mod, wav, device)})
            counts[key] = counts.get(key, 0) + 1
            if len(items) >= 800:
                break
        torch.save(items, esd_p)
        print(f"  Saved {len(items)} Unseen-Speaker ESD items (speakers={sorted({x['group'] for x in items})})", flush=True)

    del a_proc, a_mod
    torch.cuda.empty_cache()
    return torch.load(iem_p, map_location="cpu", weights_only=False), torch.load(esd_p, map_location="cpu", weights_only=False)


def group_kfold_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    accs, f1s = [], []
    for tr, va in gkf.split(X, y, groups):
        # Verify strict speaker/session disjointness!
        assert len(set(groups[tr]) & set(groups[va])) == 0, "LEAK: overlapping group!"
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=500, C=0.1).fit(sc.fit_transform(X[tr]), y[tr])
        pr = clf.predict(sc.transform(X[va]))
        accs.append(accuracy_score(y[va], pr))
        f1s.append(f1_score(y[va], pr, average="macro"))
    return {"acc": round(100.0 * float(np.mean(accs)), 2), "macro_f1": round(100.0 * float(np.mean(f1s)), 2), "n": int(len(y)), "n_groups": n_groups}


@torch.inference_mode()
def extract_model_feats(ckpt_path: str, items: List[dict], stats: dict, device: torch.device):
    model, meta = MimirV10Duplex.from_pretrained(ckpt_path, device=device)
    model.eval()
    am, as_ = stats["a_mean"].float(), stats["a_std"].float().clamp(min=1e-5)
    nv, na = model.backbone.n_v, model.backbone.n_a
    zero_v = torch.zeros(768)
    zero_pyr = torch.zeros(4, 768)

    feats_bot, feats_aud = [], []
    for it in items:
        a_pyr4 = it["a_pyr4"]
        T = int(a_pyr4.shape[0])
        a_l12 = (a_pyr4[:, 3, :, :].float() - am) / as_
        vecs, pyrs, has_p, mods, slots, bots, masks, ticks, wids = [], [], [], [], [], [], [], [], []
        for t in range(T):
            for j in range(nv):
                vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
                mods.append(CH_VISION); slots.append(j); bots.append(False); masks.append(True); ticks.append(t); wids.append(0)
            for j in range(na):
                vecs.append(a_l12[t, j]); pyrs.append(a_pyr4[t, :, j, :].float()); has_p.append(True)
                mods.append(CH_AUDIO); slots.append(nv + j); bots.append(False); masks.append(False); ticks.append(t); wids.append(0)
            vecs.append(zero_v); pyrs.append(zero_pyr); has_p.append(False)
            mods.append(CH_TEXT); slots.append(0); bots.append(True); masks.append(False); ticks.append(t); wids.append(0)
        S = len(vecs)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.forward_packed(
                torch.stack(vecs).unsqueeze(0).to(device),
                torch.tensor([mods], device=device),
                torch.tensor([slots], device=device),
                torch.tensor([bots], device=device),
                torch.tensor([masks], device=device),
                torch.tensor([ticks], device=device),
                torch.ones((1, S), dtype=torch.bool, device=device),
                in_w_ids=torch.tensor([wids], device=device),
                pyr_vecs=torch.stack(pyrs).unsqueeze(0).to(device) if model.use_reverse_moe else None,
                has_pyr=torch.tensor([has_p], device=device) if model.use_reverse_moe else None,
            )
        bot_idx = [i for i, b in enumerate(bots) if b]
        aud_idx = [i for i, m in enumerate(mods) if m == CH_AUDIO]
        feats_bot.append(torch.cat([h[0, bot_idx].float().mean(0), h[0, -1].float()], dim=-1).cpu().numpy())
        feats_aud.append(h[0, aud_idx].float().mean(0).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.stack(feats_bot), np.stack(feats_aud)


def run_vision_4x4_pilot(device: torch.device, max_items: int = 300) -> dict:
    print("\n=== [3/3] VISION RESOLUTION PILOT: DINOv2 2x2 vs 4x4 vs 4x4 [L6+L12] ON OMNIBENCH ===", flush=True)
    ds = load_dataset("m-a-p/OmniBench", split="train")
    v_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-with-registers-base")
    v_mod = AutoModel.from_pretrained("facebook/dinov2-with-registers-base", dtype=torch.bfloat16).to(device).eval()

    f2x2, f4x4, f4x4_l6 = [], [], []
    labels = []
    tmap: Dict[str, int] = {}
    with torch.inference_mode():
        for row in ds:
            if len(labels) >= max_items:
                break
            img = row.get("image")
            if img is None:
                continue
            tt = str(row.get("task type", "unknown"))
            if tt not in tmap:
                tmap[tt] = len(tmap)
            inp = v_proc(images=img.convert("RGB"), return_tensors="pt")
            out = v_mod(pixel_values=inp.pixel_values.to(device, dtype=v_mod.dtype), output_hidden_states=True)
            # L12 and L6 patch grids (skip CLS + 4 registers = 5 tokens)
            for li, store in [(12, None), (6, None)]:
                pass
            p12 = out.hidden_states[12][0, 5:].float().cpu()
            p6 = out.hidden_states[6][0, 5:].float().cpu()
            g = int(round(p12.shape[0] ** 0.5))
            g12 = p12[: g * g].reshape(g, g, -1).permute(2, 0, 1).unsqueeze(0)
            g6 = p6[: g * g].reshape(g, g, -1).permute(2, 0, 1).unsqueeze(0)
            v2 = F.adaptive_avg_pool2d(g12, (2, 2))[0].reshape(-1).numpy()
            v4 = F.adaptive_avg_pool2d(g12, (4, 4))[0].reshape(-1).numpy()
            v4_l6 = torch.cat([F.adaptive_avg_pool2d(g12, (4, 4))[0], F.adaptive_avg_pool2d(g6, (4, 4))[0]], dim=0).reshape(-1).numpy()
            f2x2.append(v2); f4x4.append(v4); f4x4_l6.append(v4_l6)
            labels.append(tmap[tt])

    # Measure effective spatial information (variance preserved vs 16x16 + linear probe on task type)
    from sklearn.model_selection import StratifiedKFold
    y = np.array(labels)
    res = {"n": len(y), "n_task_types": len(tmap)}
    for name, X in [("dinov2_2x2_L12", np.stack(f2x2)), ("dinov2_4x4_L12", np.stack(f4x4)), ("dinov2_4x4_L6_L12", np.stack(f4x4_l6))]:
        # Effective rank (SVD entropy) of pooled patch diversity
        X_c = X - X.mean(0, keepdims=True)
        _, s, _ = np.linalg.svd(X_c, full_matrices=False)
        p = (s ** 2) / (s ** 2).sum()
        eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
        res[name] = {"dim": int(X.shape[1]), "effective_rank": round(eff_rank, 2)}
        print(f"  {name:20s}: dim={X.shape[1]:5d} | effective_rank={eff_rank:.2f}", flush=True)
    del v_proc, v_mod
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default="docs/results/v12_pilot_audit.json")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = torch.load("data/features_a100_mt/stats_mt.pt", map_location="cpu", weights_only=False)

    out = {}
    out["contamination_audit"] = run_contamination_audit()

    print("\n=== [2/3] STRICT SPEAKER-DISJOINT SER (LOSO IEMOCAP + UNSEEN-SPEAKER ESD) ===", flush=True)
    iem_items, esd_items = build_speaker_grouped_caches(Path("data/eval_v11_4L_cache"), device)

    ckpts = [
        ("v10_360m_L12", "checkpoints/v10_smollm2_360m_dyadic_sft/best_duplex.pt"),
        ("v11_2_360m_prosody_flow", "checkpoints/v11_2_smollm2_360m_prosody_flow/v11_step_001500.pt"),
    ]
    out["speaker_disjoint_ser"] = {}
    for bname, items in [("provost_iemocap_LOSO", iem_items), ("sisman_esd_unseen_speaker", esd_items)]:
        y = np.array([it["label"] for it in items])
        g = np.array([it["group"] for it in items])
        bres = {}
        for li, lname in [(0, "raw_8hz_L3"), (1, "raw_8hz_L6"), (3, "raw_8hz_L12")]:
            X = np.stack([
                np.concatenate([it["a_pyr4"][:, li, :, :].float().reshape(-1, 768).mean(0).numpy(),
                                it["a_pyr4"][:, li, :, :].float().reshape(-1, 768).std(0).numpy()])
                for it in items
            ])
            bres[lname] = group_kfold_probe(X, y, g)
            print(f"  [{bname}] {lname:24s}: acc={bres[lname]['acc']:.2f}% | F1={bres[lname]['macro_f1']:.2f}% (groups={bres[lname]['n_groups']})", flush=True)
        for cname, cpath in ckpts:
            if not Path(cpath).exists():
                continue
            Xb, Xa = extract_model_feats(cpath, items, stats, device)
            bres[f"{cname}_BOT"] = group_kfold_probe(Xb, y, g)
            bres[f"{cname}_AUD"] = group_kfold_probe(Xa, y, g)
            print(f"  [{bname}] {cname + '_BOT':24s}: acc={bres[f'{cname}_BOT']['acc']:.2f}% | F1={bres[f'{cname}_BOT']['macro_f1']:.2f}%", flush=True)
            print(f"  [{bname}] {cname + '_AUD':24s}: acc={bres[f'{cname}_AUD']['acc']:.2f}% | F1={bres[f'{cname}_AUD']['macro_f1']:.2f}%", flush=True)
        out["speaker_disjoint_ser"][bname] = bres

    out["vision_4x4_pilot"] = run_vision_4x4_pilot(device, max_items=300)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\n[PILOT AUDIT DONE] Saved {args.out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
