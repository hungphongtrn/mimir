"""Block C multi-token pilot dataset extractor (data/features_v6_multitoken/).

Extracts 600 unique Shofo train clips + 50 strictly disjoint Shofo val clips
from Shofo rows[3500:4600] (zero overlap with v3/v5 train or val!).
For each 0.5s tick, saves BOTH:
  - 1-token:   v_cls [T, 1, 768], a_pool [T, 1, 768]
  - Multi-tok: v_2x2 [T, 4, 768] (2x2 spatial DINOv2 patches), a_sub4 [T, 4, 768] (4x125ms WavLM = 8 Hz)
  - Shared:    w [T, 1, 768], has_text [T], bpe_ids
"""

from __future__ import annotations

import concurrent.futures
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import get_token, hf_hub_download, hf_hub_url
from PIL import Image
from tqdm import tqdm

from extract_features_v3 import (
    decode_mp4_va,
    encode_bpe_list,
    fetch_bytes,
    parse_vtt_to_ticks,
)
from mimir.encoders import (
    AUDIO_SAMPLE_RATE,
    encode_text_ticks,
    load_unimodal_encoders,
)


@torch.inference_mode()
def encode_vision_1_and_4(bundle, frames: List[Image.Image], batch_size: int = 48) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (v_cls [T, 1, 768] fp16, v_2x2 [T, 4, 768] fp16)."""
    clss, g2s = [], []
    for i in range(0, len(frames), batch_size):
        inp = bundle.vision_processor(images=frames[i : i + batch_size], return_tensors="pt")
        pv = inp["pixel_values"].to(bundle.device, dtype=torch.float16)
        out = bundle.vision_model(pixel_values=pv).last_hidden_state.float()  # [B, 1+4+256, 768]
        cls = out[:, 0:1, :]  # [B, 1, 768]
        patches = out[:, 5:, :]  # drop CLS + 4 registers -> [B, 256, 768]
        B, N, D = patches.shape
        side = int(round(N ** 0.5))
        grid = patches.view(B, side, side, D).permute(0, 3, 1, 2)  # [B, 768, 16, 16]
        g2 = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)  # [B, 4, 768]
        clss.append(cls.cpu().half())
        g2s.append(g2.cpu().half())
    return torch.cat(clss, dim=0), torch.cat(g2s, dim=0)


@torch.inference_mode()
def encode_audio_1_and_4(bundle, wav: np.ndarray, num_ticks: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (a_pool [T, 1, 768] fp16, a_sub4 [T, 4, 768] fp16 at 125ms = 8 Hz)."""
    target_len = int(round(num_ticks * 0.5 * AUDIO_SAMPLE_RATE))
    w = np.asarray(wav, dtype=np.float32)
    w = np.pad(w, (0, max(0, target_len - len(w))))[:target_len]
    inp = bundle.audio_processor(w, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", padding=False)
    hidden = bundle.audio_model(input_values=inp["input_values"].to(bundle.device, dtype=torch.float16)).last_hidden_state[0].float().cpu()
    F_tot = hidden.shape[0]
    sub_tot = num_ticks * 4
    subs = []
    for s in range(sub_tot):
        st = max(0, min(int(round(s / sub_tot * F_tot)), F_tot - 1))
        en = max(st + 1, min(int(round((s + 1) / sub_tot * F_tot)), F_tot))
        subs.append(hidden[st:en].mean(dim=0))
    a_sub4 = torch.stack(subs, dim=0).view(num_ticks, 4, 768)
    a_pool = a_sub4.mean(dim=1, keepdim=True)
    return a_pool.half(), a_sub4.half()


def main():
    out_dir = Path("data/features_v6_multitoken")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = get_token()
    headers = {"User-Agent": "mimir-v6/0.1", "Authorization": f"Bearer {tok}"} if tok else {"User-Agent": "mimir-v6/0.1"}

    repo = "Shofo/shofo-talking-head-en"
    meta_p = hf_hub_download(repo, "metadata.parquet", repo_type="dataset")
    tbl = pq.read_table(meta_p, columns=["file_name", "duration_ms", "has_audio", "language", "has_music", "transcript"])
    rows = []
    for i in range(tbl.num_rows):
        if tbl["has_audio"][i].as_py() and tbl["language"][i].as_py() == "en" and not tbl["has_music"][i].as_py():
            tr = tbl["transcript"][i].as_py() or ""
            dms = tbl["duration_ms"][i].as_py() or 0
            if "-->" in tr and 8000 <= dms <= 65000:
                rows.append((tbl["file_name"][i].as_py(), tr, dms))
    random.Random(42).shuffle(rows)
    # Strictly disjoint from v3 ([:448]) AND v5 shofo_new ([600:~3400])!
    pool_rows = rows[4200:5400]
    print(f"Multi-token Shofo pool (strictly disjoint): {len(pool_rows)} clips")

    bundle = load_unimodal_encoders(device="cuda")
    target_tr, target_va = 600, 50
    target_tot = target_tr + target_va
    recs = []
    t0 = time.time()
    pbar = tqdm(total=target_tot, desc="Shofo-MT")

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        it = iter(pool_rows)
        futs = {}
        for _ in range(32):
            r = next(it, None)
            if r:
                futs[pool.submit(fetch_bytes, hf_hub_url(repo, r[0], repo_type="dataset"), headers, 25)] = r
        while futs and len(recs) < target_tot:
            done, _ = concurrent.futures.wait(futs.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                fn, vtt, _dms = futs.pop(fut)
                if len(recs) < target_tot:
                    nr = next(it, None)
                    if nr:
                        futs[pool.submit(fetch_bytes, hf_hub_url(repo, nr[0], repo_type="dataset"), headers, 25)] = nr
                if len(recs) >= target_tot:
                    continue
                b = fut.result()
                if not b:
                    continue
                dec = decode_mp4_va(b, max_ticks=48, need_audio=True, min_ticks=12)
                if dec is None:
                    continue
                frames, wav, T = dec
                tick_texts = parse_vtt_to_ticks(vtt, T, tick_sec=0.5)
                if sum(1 for s in tick_texts if s.strip()) < 4:
                    continue
                v_cls, v_2x2 = encode_vision_1_and_4(bundle, frames)
                a_pool, a_sub4 = encode_audio_1_and_4(bundle, wav, T)
                w_feat, ht = encode_text_ticks(bundle, tick_texts, batch_size=64)
                bpe = encode_bpe_list(bundle.text_tokenizer, tick_texts)
                is_val = len(recs) < target_va
                recs.append({
                    "clip_id": f"mt_{len(recs):04d}",
                    "is_val": is_val,
                    "num_ticks": T,
                    "v_cls": v_cls, "v_2x2": v_2x2,
                    "a_pool": a_pool, "a_sub4": a_sub4,
                    "text": w_feat.unsqueeze(1).half(),
                    "has_text": ht,
                    "tick_texts": tick_texts,
                    "bpe_ids": bpe,
                })
                pbar.update(1)
    pbar.close()

    tr = [r for r in recs if not r["is_val"]]
    va = [r for r in recs if r["is_val"]]

    def _ms(lst):
        x = torch.cat(lst, dim=0).float()
        return x.mean(dim=0), x.std(dim=0, unbiased=False).clamp(min=1e-4)

    stats = {
        "v_cls": _ms([r["v_cls"].reshape(-1, 768) for r in tr]),
        "v_2x2": _ms([r["v_2x2"].reshape(-1, 768) for r in tr]),
        "a_pool": _ms([r["a_pool"].reshape(-1, 768) for r in tr]),
        "a_sub4": _ms([r["a_sub4"].reshape(-1, 768) for r in tr]),
        "text": _ms([r["text"][r["has_text"]].reshape(-1, 768) for r in tr if r["has_text"].any()]),
    }
    torch.save({"train": tr, "val": va, "stats": stats}, out_dir / "shofo_mt.pt")
    summary = {"n_train": len(tr), "n_val": len(va), "total_ticks": sum(r["num_ticks"] for r in recs), "elapsed_sec": round(time.time() - t0, 1)}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved multi-token pilot ->", out_dir / "shofo_mt.pt", summary)


if __name__ == "__main__":
    main()
