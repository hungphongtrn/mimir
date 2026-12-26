#!/usr/bin/env python3
"""Convert Mimir .pt feature shards into zero-copy flat np.memmap binaries.

Why:
  - Eliminates torch.load() shard-pool RAM limits and 1,000-step memorization sawtooth.
  - Allows true uniform global random sampling across all ~184,000 clips (1,226h)
    with ~0 MB Python heap RAM and zero OOM on 16-32 GB RAM machines.

Layout written to <out-dir> (default: <data-dir>/memmap):
  - v_2x2.bin     : float16 [N_v_ticks, 4, 768]
  - a_sub4.bin    : float16 [N_a_ticks, 4, 768]
  - has_text.bin  : uint8   [N_all_ticks]
  - bpe_ids.bin   : int32   [N_bpe_tokens] (concatenated per-tick BPE IDs)
  - bpe_off.bin   : int64   [N_all_ticks + 1] (CSR offsets into bpe_ids.bin per tick)
  - meta.pt       : dict with per-clip offsets (int64 arrays) & modality index lists
                    ('sync', 'aw', 'w') + total tick counts.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def classify_shard_path(p: Path) -> str:
    n = p.name.lower()
    if n.startswith(("shofo", "finevideo")):
        return "sync"
    if n.startswith(("librispeech", "speech")):
        return "aw"
    return "w"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True, help="Directory with *.pt shards")
    ap.add_argument("--out-dir", type=str, default="", help="Output memmap dir (default: <data-dir>/memmap)")
    ap.add_argument("--max-shards", type=int, default=0, help="Optional limit for quick testing (0=all)")
    ap.add_argument("--delete-pt", action="store_true", help="Delete each .pt shard after appending to save disk")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (data_dir / "memmap")
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = [p for p in sorted(data_dir.glob("*.pt")) if p.name not in ("val_mt.pt", "stats_mt.pt")]
    if args.max_shards > 0:
        shards = shards[: args.max_shards]
    assert shards, f"No .pt shards found in {data_dir}"
    print(f"Converting {len(shards)} shards from {data_dir} -> {out_dir} (delete_pt={args.delete_pt})", flush=True)

    f_v = open(out_dir / "v_2x2.bin", "wb")
    f_a = open(out_dir / "a_sub4.bin", "wb")
    f_ht = open(out_dir / "has_text.bin", "wb")
    f_bpe = open(out_dir / "bpe_ids.bin", "wb")
    f_boff = open(out_dir / "bpe_off.bin", "wb")

    # Write initial 0 offset for CSR bpe_off
    np.array([0], dtype=np.int64).tofile(f_boff)

    v_tick_cursor = 0
    a_tick_cursor = 0
    all_tick_cursor = 0
    bpe_cursor = 0

    clip_num_ticks: List[int] = []
    clip_v_off: List[int] = []      # -1 if no vision
    clip_a_off: List[int] = []      # -1 if no audio
    clip_t_off: List[int] = []      # offset into has_text / bpe_off
    mod_indices: Dict[str, List[int]] = {"sync": [], "aw": [], "w": []}

    t0 = time.time()
    for si, p in enumerate(shards, 1):
        mod = classify_shard_path(p)
        recs = torch.load(p, map_location="cpu", weights_only=False)

        v_chunks = []
        a_chunks = []
        ht_chunks = []
        bpe_chunks = []
        boff_chunks = []

        for r in recs:
            T = int(r["num_ticks"])
            if T <= 0:
                continue
            cid = len(clip_num_ticks)
            mod_indices[mod].append(cid)
            clip_num_ticks.append(T)
            clip_t_off.append(all_tick_cursor)

            v_arr = r.get("v_2x2")
            if v_arr is not None:
                clip_v_off.append(v_tick_cursor)
                v_np = v_arr[:T].to(torch.float16).contiguous().numpy()
                v_chunks.append(v_np)
                v_tick_cursor += T
            else:
                clip_v_off.append(-1)

            a_arr = r.get("a_sub4")
            if a_arr is not None:
                clip_a_off.append(a_tick_cursor)
                a_np = a_arr[:T].to(torch.float16).contiguous().numpy()
                a_chunks.append(a_np)
                a_tick_cursor += T
            else:
                clip_a_off.append(-1)

            ht_np = r["has_text"][:T].to(torch.uint8).contiguous().numpy()
            ht_chunks.append(ht_np)
            all_tick_cursor += T

            bpe = r.get("bpe_ids", [])
            for t in range(T):
                toks = bpe[t] if (t < len(bpe) and ht_np[t]) else []
                if toks:
                    arr = np.asarray(toks, dtype=np.int32)
                    bpe_chunks.append(arr)
                    bpe_cursor += len(arr)
                boff_chunks.append(bpe_cursor)

        if v_chunks:
            np.concatenate(v_chunks, axis=0).tofile(f_v)
        if a_chunks:
            np.concatenate(a_chunks, axis=0).tofile(f_a)
        if ht_chunks:
            np.concatenate(ht_chunks, axis=0).tofile(f_ht)
        if bpe_chunks:
            np.concatenate(bpe_chunks, axis=0).tofile(f_bpe)
        if boff_chunks:
            np.asarray(boff_chunks, dtype=np.int64).tofile(f_boff)

        del recs, v_chunks, a_chunks, ht_chunks, bpe_chunks, boff_chunks
        if args.delete_pt:
            p.unlink()
        if si % 20 == 0 or si == len(shards):
            gc.collect()
            elapsed = time.time() - t0
            print(
                f"  [{si:3d}/{len(shards)}] clips={len(clip_num_ticks):7d} "
                f"(sync={len(mod_indices['sync'])}, aw={len(mod_indices['aw'])}, w={len(mod_indices['w'])}) | "
                f"v_ticks={v_tick_cursor} a_ticks={a_tick_cursor} bpe={bpe_cursor} | {elapsed:.1f}s",
                flush=True,
            )

    f_v.close()
    f_a.close()
    f_ht.close()
    f_bpe.close()
    f_boff.close()

    meta = {
        "n_clips": len(clip_num_ticks),
        "n_v_ticks": v_tick_cursor,
        "n_a_ticks": a_tick_cursor,
        "n_all_ticks": all_tick_cursor,
        "n_bpe_tokens": bpe_cursor,
        "clip_num_ticks": np.asarray(clip_num_ticks, dtype=np.int32),
        "clip_v_off": np.asarray(clip_v_off, dtype=np.int64),
        "clip_a_off": np.asarray(clip_a_off, dtype=np.int64),
        "clip_t_off": np.asarray(clip_t_off, dtype=np.int64),
        "mod_indices": {k: np.asarray(v, dtype=np.int64) for k, v in mod_indices.items()},
    }
    torch.save(meta, out_dir / "meta.pt")
    tot_gb = sum(f.stat().st_size for f in out_dir.glob("*")) / (1024 ** 3)
    print(f"DONE! Wrote {meta['n_clips']} clips ({tot_gb:.2f} GB) to {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
