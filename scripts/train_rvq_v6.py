"""Train 4-level RVQ (4 codebooks x 1024 codes x 768-d) per modality on standardized v5 train vectors."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mimir.data_v5 import load_v5_all
from mimir.rvq import ResidualVQ


def main():
    device = torch.device("cuda")
    out_ckpt = Path("checkpoints/v6_rvq_codebooks.pt")
    out_json = Path("results/v6/rvq_stats.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    train_recs, val_recs, stats, _ = load_v5_all("data/features_v3", "data/features_v5")
    rvq_sd = {}
    report = {}

    for name, has_key, mean_k, std_k, tr_stride in [
        ("V", "has_v", "vision_mean", "vision_std", 1),
        ("A", "has_a", "audio_mean", "audio_std", 2),
        ("W", "has_w", "text_mean", "text_std", 3),
    ]:
        t0 = time.time()
        mu, sd = stats[mean_k], stats[std_k]
        if name == "W":
            tr_list = [r["text"][r["has_text"]].float() for r in train_recs if r[has_key] and r["has_text"].any()][::tr_stride]
            va_list = [r["text"][r["has_text"]].float() for r in val_recs if r[has_key] and r["has_text"].any()]
        else:
            key = "vision" if name == "V" else "audio"
            tr_list = [r[key].float() for r in train_recs if r[has_key]][::tr_stride]
            va_list = [r[key].float() for r in val_recs if r[has_key]]

        x_tr = (torch.cat(tr_list, dim=0) - mu) / sd
        x_va = (torch.cat(va_list, dim=0) - mu) / sd
        # Cap huge train tensors to 250k vectors for fast GPU fit
        if x_tr.shape[0] > 250000:
            idx = torch.randperm(x_tr.shape[0])[:250000]
            x_tr = x_tr[idx]
        x_tr = x_tr.to(device)
        x_va = x_va.to(device)

        rvq = ResidualVQ(n_levels=4, n_codes=1024, dim=768, decay=0.99).to(device)
        rvq.fit(x_tr, batch_size=4096, epochs=8, seed=42)

        with torch.no_grad():
            codes_va, q_va = rvq.encode(x_va)
            mse = float(F.mse_loss(q_va, x_va).item())
            cos = float(F.cosine_similarity(q_va, x_va, dim=-1).mean().item())
            active_codes = [int(torch.unique(codes_va[:, l]).numel()) for l in range(4)]

        rvq_sd[name] = rvq.cpu().state_dict()
        report[name] = {
            "n_train_vecs": int(x_tr.shape[0]),
            "n_val_vecs": int(x_va.shape[0]),
            "val_mse": round(mse, 4),
            "val_cos": round(cos, 4),
            "active_codes_per_level": active_codes,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"RVQ [{name}]: n_tr={x_tr.shape[0]} val_mse={mse:.4f} val_cos={cos:.4f} active={active_codes} ({time.time()-t0:.1f}s)")
        del x_tr, x_va, rvq
        torch.cuda.empty_cache()

    torch.save({"stats": stats, "rvq": rvq_sd}, out_ckpt)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved RVQ codebooks -> {out_ckpt}")


if __name__ == "__main__":
    main()
