"""Extract native 4V+4A+1W CREMA-D features (exact v7 1,200 tr / 300 va split)
and evaluate apples-to-apples vs. static baselines, mt_60m_50k, and mt_60m_100k.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_v6_multitoken import encode_audio_1_and_4, encode_vision_1_and_4
from extract_v7_cremad import decode_video_bytes
from mimir.encoders import encode_text_ticks, load_unimodal_encoders
from mimir.model_v6 import MimirV6MultiToken, MultiTokenConfig
from train_and_eval_v7 import fit_probe_head


def extract_cremad_native_mt(out_path: Path) -> dict:
    if out_path.exists():
        print(f"[SKIP] Loading cached {out_path}")
        return torch.load(out_path, map_location="cpu", weights_only=False)

    v7 = torch.load("data/features_v7_prosody/cremad.pt", map_location="cpu", weights_only=False)
    id_to_meta = {}
    for split_name in ("train", "val"):
        for r in v7[split_name]:
            id_to_meta[r["clip_id"]] = (split_name, r)

    tmp_dir = Path("data/raw_tmp_cremad")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading NoahMartinezXiang/2014_CREMA-D CREMA-D.zip (for {len(id_to_meta)} exact v7 clips)...")
    t0 = time.time()
    zip_path = Path(hf_hub_download(
        repo_id="NoahMartinezXiang/2014_CREMA-D",
        filename="CREMA-D.zip",
        repo_type="dataset",
        local_dir=str(tmp_dir),
    ))
    print(f"Downloaded zip in {time.time()-t0:.1f}s -> {zip_path}")

    bundle = load_unimodal_encoders(device="cuda")
    tr_recs, va_recs = [], []
    with zipfile.ZipFile(zip_path) as zf:
        vid_map = {Path(n).stem: n for n in zf.namelist() if n.endswith((".flv", ".mp4", ".avi", ".mkv"))}
        for cid, (split_name, meta) in tqdm(id_to_meta.items(), desc="CREMA-D-MT"):
            zn = vid_map.get(cid)
            if zn is None:
                continue
            with zf.open(zn) as f:
                raw = f.read()
            dec = decode_video_bytes(raw)
            if dec is None:
                continue
            frames, wav, T = dec
            words = meta["sentence"].split()
            tick_texts = [""] * T
            for wi, w in enumerate(words):
                ti = min(T - 1, int(wi / max(1, len(words)) * T))
                tick_texts[ti] = (tick_texts[ti] + " " + w).strip()
            _, v_2x2 = encode_vision_1_and_4(bundle, frames)
            _, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
            w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=32)
            rec = {
                "clip_id": cid,
                "actor": meta["actor"],
                "sentence": meta["sentence"],
                "label": meta["label"],
                "is_val": split_name == "val",
                "num_ticks": T,
                "v_2x2": v_2x2.half().cpu(),
                "a_sub4": a_sub4.half().cpu(),
                "text": w_feat.unsqueeze(1).half().cpu(),
                "has_text": ht.bool().cpu(),
            }
            (va_recs if split_name == "val" else tr_recs).append(rec)

    del bundle
    torch.cuda.empty_cache()

    # Delete raw zip immediately to keep disk clean
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Deleted {tmp_dir}. Extracted train={len(tr_recs)}, val={len(va_recs)}")

    payload = {"train": tr_recs, "val": va_recs, "emo_names": v7["emo_names"]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")
    return payload


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = extract_cremad_native_mt(Path("data/cremad_mt_4v4a1w.pt"))
    tr, va = data["train"], data["val"]
    stats = torch.load("data/features_a100_mt/stats_mt.pt", map_location="cpu", weights_only=False)
    vm, vs = stats["v_mean"], stats["v_std"]
    am, as_ = stats["a_mean"], stats["a_std"]
    wm, ws = stats["w_mean"], stats["w_std"]

    def _norm(r):
        vn = (r["v_2x2"].float() - vm) / vs
        an = (r["a_sub4"].float() - am) / as_
        ht = r["has_text"].bool()
        wn = (r["text"].float() - wm) / ws
        wn = torch.where(ht.view(-1, 1, 1), wn, torch.zeros_like(wn))
        return vn, an, wn, ht

    # Raw static baselines on exact native 4V+4A+1W features
    Xv_tr, Xa_tr, Xw_tr, Xc_tr, y_tr = [], [], [], [], []
    Xv_va, Xa_va, Xw_va, Xc_va, y_va = [], [], [], [], []
    for split_recs, lv, la, lw, lc, ly in [(tr, Xv_tr, Xa_tr, Xw_tr, Xc_tr, y_tr), (va, Xv_va, Xa_va, Xw_va, Xc_va, y_va)]:
        for r in split_recs:
            vn, an, wn, ht = _norm(r)
            vp = vn.mean(dim=(0, 1))
            ap = an.mean(dim=(0, 1))
            wp = wn[ht].mean(dim=(0, 1)) if ht.any() else torch.zeros(768)
            lv.append(vp); la.append(ap); lw.append(wp); lc.append(torch.cat([vp, ap, wp], -1)); ly.append(r["label"])

    y_tr_t, y_va_t = torch.tensor(y_tr), torch.tensor(y_va)
    baselines = {}
    for name, Xtr, Xva in [
        ("Text_Only_1W", torch.stack(Xw_tr), torch.stack(Xw_va)),
        ("Vision_Only_4V", torch.stack(Xv_tr), torch.stack(Xv_va)),
        ("Audio_Only_4A", torch.stack(Xa_tr), torch.stack(Xa_va)),
        ("Static_Concat_4V4A1W", torch.stack(Xc_tr), torch.stack(Xc_va)),
    ]:
        _, _, _, lm = fit_probe_head(Xtr, y_tr_t, Xva, y_va_t, 6, "linear", device)
        _, _, _, mm = fit_probe_head(Xtr, y_tr_t, Xva, y_va_t, 6, "mlp", device)
        baselines[name] = {"linear": lm, "mlp": mm}
        print(f"  [BASE] {name:22s}: lin={lm['acc']*100:5.1f}% | mlp={mm['acc']*100:5.1f}%")

    # Prepare deterministic same-sentence cross-emotion swap pairs
    by_sent: Dict[str, List[int]] = {}
    for i, r in enumerate(va):
        by_sent.setdefault(r["sentence"], []).append(i)
    rng = np.random.default_rng(42)
    swap_j = [int(rng.choice([k for k in by_sent[r["sentence"]] if va[k]["label"] != r["label"]])) for r in va]

    mimir_res = {}
    for name, ckpt_p in [
        ("mt_60m_50k_best", "checkpoints/mt_60m_50k/best.pt"),
        ("mt_60m_100k_best", "checkpoints/mt_60m_100k/best.pt"),
    ]:
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model = MimirV6MultiToken(MultiTokenConfig(**ck["cfg"])).to(device).eval()
        model.load_state_dict(ck["model"])

        @torch.no_grad()
        def _enc(r, a_override=None):
            vn, an, wn, ht = _norm(r)
            if a_override is not None:
                an = (a_override.float() - am) / as_
            cm = torch.zeros(1, vn.shape[0], 3, dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                hv, ha, hw = model.encode_sequence(vn[None].to(device), an[None].to(device), wn[None].to(device), ht[None].to(device), cm)
            return torch.cat([hv, ha, hw], dim=2).float().mean(dim=(1, 2))[0].cpu()

        Xm_tr = torch.stack([_enc(r) for r in tr])
        Xm_va = torch.stack([_enc(r) for r in va])
        _, _, _, lm = fit_probe_head(Xm_tr, y_tr_t, Xm_va, y_va_t, 6, "linear", device)
        mlp_head, mu, sd, mm = fit_probe_head(Xm_tr, y_tr_t, Xm_va, y_va_t, 6, "mlp", device)

        Xm_sw = []
        for i, r in enumerate(va):
            aj = va[swap_j[i]]["a_sub4"]
            T = r["v_2x2"].shape[0]
            if aj.shape[0] > T:
                aj = aj[:T]
            elif aj.shape[0] < T:
                aj = torch.cat([aj, aj[-1:].expand(T - aj.shape[0], -1, -1)], dim=0)
            Xm_sw.append(_enc(r, a_override=aj))
        Xm_sw = torch.stack(Xm_sw)
        with torch.no_grad():
            pc = mlp_head(((Xm_va - mu) / sd).to(device)).argmax(-1).cpu().numpy()
            ps = mlp_head(((Xm_sw - mu) / sd).to(device)).argmax(-1).cpu().numpy()
        yo = np.array([r["label"] for r in va])
        ya = np.array([va[j]["label"] for j in swap_j])
        mimir_res[name] = {
            "linear": lm,
            "mlp": mm,
            "causal_audio_swap": {
                "clean_acc": round(float((pc == yo).mean()), 4),
                "audio_flip_to_target": round(float((ps == ya).mean()), 4),
                "retain_orig_label": round(float((ps == yo).mean()), 4),
                "any_pred_change": round(float((ps != pc).mean()), 4),
            },
        }
        print(f"  [MIMIR] {name:20s}: lin={lm['acc']*100:5.1f}% | mlp={mm['acc']*100:5.1f}% | flip={mimir_res[name]['causal_audio_swap']['audio_flip_to_target']*100:5.1f}% | change={mimir_res[name]['causal_audio_swap']['any_pred_change']*100:5.1f}%")
        del model
        torch.cuda.empty_cache()

    out = {
        "n_train": len(tr),
        "n_val": len(va),
        "feature_mode": "native_4V4A1W",
        "baselines": baselines,
        "mimir": mimir_res,
    }
    out_p = Path("docs/results/v8/cremad_native_mt.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
