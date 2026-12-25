"""DDP-ready training script for Mimir 4V+4A+1W Multi-Token (single GPU or torchrun multi-GPU).

Architecture (100% pure Bitter-Lesson objective — NO auxiliary Det MSE loss):
  - Pure Shared Dense Block-Causal Transformer (no MoT FFN split)
  - 4V (2x2 spatial DINOv2) + 4A (125ms / 8 Hz WavLM) + 1W (RoBERTa) = 9 tokens / 0.5s tick
  - Per-head QK-Norm + 1D Temporal RoPE + Learned Within-Tick Slot Embeddings
  - Diffusion-Forcing input noise augmentation (p=0.5 clean, p=0.5 sigma~U(0.02, 0.15))
  - MAR-style 3-layer AdaLN Flow-Matching heads on V, A, W
  - Causal Subword BPE LM Head CE on W (with frozen roberta-base word embeddings!)

Multi-GPU & Vast.ai Features:
  - torchrun --nproc_per_node=N DDP support (WORLD_SIZE=1 stays 100% single-GPU compatible)
  - Scans ALL *.pt shards in --data-dir (works even without manifest.json updates!)
  - Disjoint shard partitioning across ranks (shards[rank::world_size]) -> ~15 GB/rank for 5x4090!
  - --max-ram-gb (default 4.0 for 30 GB boxes; pass 250 on 503 GB Vast.ai boxes to preload all!)
  - --recompute-stats (rank 0 refreshes stats_mt.pt in ~10s, synced via dist.barrier())
  - --max-wall-minutes (broadcast stop flag from rank 0 -> final val + AV-Sync + final_ckpt.pt + exit 0)
  - Rank 0 only: logging, val eval, checkpoint saving, optional HF Hub push
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v6 import MimirV6MultiToken, MultiTokenConfig

PRESETS = {
    "58m": dict(n_v=4, n_a=4, n_w=1, latent_dim=768, d_model=512, n_layers=10, n_heads=8, ffn_hidden=1408, flow_hidden_dim=512, flow_layers=3, dropout=0.1, max_ticks=64),
    "60m": dict(n_v=4, n_a=4, n_w=1, latent_dim=768, d_model=512, n_layers=10, n_heads=8, ffn_hidden=1408, flow_hidden_dim=512, flow_layers=3, dropout=0.1, max_ticks=64),
    "120m": dict(n_v=4, n_a=4, n_w=1, latent_dim=768, d_model=768, n_layers=12, n_heads=12, ffn_hidden=2048, flow_hidden_dim=640, flow_layers=3, dropout=0.1, max_ticks=64),
    "150m": dict(n_v=4, n_a=4, n_w=1, latent_dim=768, d_model=896, n_layers=14, n_heads=14, ffn_hidden=2432, flow_hidden_dim=768, flow_layers=3, dropout=0.1, max_ticks=64),
    "250m": dict(n_v=4, n_a=4, n_w=1, latent_dim=768, d_model=1024, n_layers=16, n_heads=16, ffn_hidden=2816, flow_hidden_dim=896, flow_layers=3, dropout=0.1, max_ticks=64),
}


def unwrap(model):
    m = model.module if isinstance(model, DDP) else model
    return m._orig_mod if hasattr(m, "_orig_mod") else m


def flow_loss_tokens(head, h: torch.Tensor, target: torch.Tensor, num_samples: int = 4) -> torch.Tensor:
    N, H_dim = h.shape
    D_tgt = target.shape[-1]
    if N == 0:
        return h.sum() * 0.0
    hr = h.unsqueeze(1).expand(N, num_samples, H_dim).reshape(N * num_samples, H_dim)
    tr = target.unsqueeze(1).expand(N, num_samples, D_tgt).reshape(N * num_samples, D_tgt)
    eps = torch.randn_like(tr)
    tau = torch.rand(N * num_samples, device=tr.device, dtype=tr.dtype)
    tau_col = tau.unsqueeze(-1)
    x_tau = tau_col * tr + (1.0 - tau_col) * eps
    v_target = tr - eps
    v_pred = head(x_tau, tau, hr)
    return F.mse_loss(v_pred, v_target)


def classify_shard_path(p: Path) -> str:
    n = p.name.lower()
    if n.startswith(("shofo", "finevideo")):
        return "sync"
    if n.startswith(("librispeech", "speech")):
        return "aw"
    return "w"


def discover_shards(data_dir: Path, rank: int, world_size: int):
    """Scan ALL *.pt files in data_dir (ignores val_mt.pt & stats_mt.pt) and partition disjointly."""
    all_paths: Dict[str, List[Path]] = {"sync": [], "aw": [], "w": []}
    for p in sorted(data_dir.glob("*.pt")):
        if p.name in ("val_mt.pt", "stats_mt.pt"):
            continue
        all_paths[classify_shard_path(p)].append(p)

    # Disjoint partition across ranks; fall back to full list if fewer shards than world_size
    my_paths: Dict[str, List[Path]] = {}
    for k in ("sync", "aw", "w"):
        if len(all_paths[k]) >= world_size:
            my_paths[k] = all_paths[k][rank::world_size]
        else:
            my_paths[k] = list(all_paths[k])

    val_p = data_dir / "val_mt.pt"
    val_recs = torch.load(val_p, map_location="cpu", weights_only=False) if val_p.exists() else []
    if rank == 0:
        print(
            f"Discovered shards (total): sync={len(all_paths['sync'])}, aw={len(all_paths['aw'])}, w={len(all_paths['w'])}, val={len(val_recs)} | "
            f"rank0 share: sync={len(my_paths['sync'])}, aw={len(my_paths['aw'])}, w={len(my_paths['w'])}",
            flush=True,
        )
    return all_paths, my_paths, val_recs


def recompute_stats_fast(all_paths: Dict[str, List[Path]], out_path: Path, max_clips_per_mod: int = 2000):
    """Compute fresh per-dim mean/std over sampled clips across all shards (~10s on fast storage)."""
    t0 = time.time()
    rng = random.Random(42)

    def _collect(paths: List[Path], field: str, filter_ht: bool = False):
        xs = []
        cands = list(paths)
        rng.shuffle(cands)
        seen = 0
        for p in cands:
            recs = torch.load(p, map_location="cpu", weights_only=False)
            rng.shuffle(recs)
            for r in recs:
                arr = r.get(field)
                if arr is None:
                    continue
                if filter_ht:
                    ht = r["has_text"].bool()
                    if not ht.any():
                        continue
                    xs.append(arr[ht].reshape(-1, 768).float())
                else:
                    xs.append(arr.reshape(-1, 768).float())
                seen += 1
                if seen >= max_clips_per_mod:
                    return xs
        return xs

    v_xs = _collect(all_paths["sync"], "v_2x2")
    a_xs = _collect(all_paths["sync"] + all_paths["aw"], "a_sub4")
    w_xs = _collect(all_paths["sync"] + all_paths["aw"] + all_paths["w"], "text", filter_ht=True)

    def _ms(xs):
        cat = torch.cat(xs, dim=0)
        return cat.mean(dim=0), cat.std(dim=0, unbiased=False).clamp(min=1e-4)

    stats = {}
    if v_xs:
        stats["v_mean"], stats["v_std"] = _ms(v_xs)
    if a_xs:
        stats["a_mean"], stats["a_std"] = _ms(a_xs)
    if w_xs:
        stats["w_mean"], stats["w_std"] = _ms(w_xs)
    torch.save(stats, out_path)
    print(f"[STATS] Recomputed {out_path} in {time.time()-t0:.1f}s (n_v={len(v_xs)}, n_a={len(a_xs)}, n_w={len(w_xs)})", flush=True)


def load_ram_pool(my_paths: Dict[str, List[Path]], max_ram_gb: float, rank: int):
    """If total shard size <= max_ram_gb, preload ALL of this rank's shards (no rotation!).
    Otherwise load a bounded rotating subset capped near max_ram_gb.
    """
    gc.collect()
    tot_gb = sum(p.stat().st_size for lst in my_paths.values() for p in lst) / (1024 ** 3)
    preload_all = tot_gb <= max_ram_gb
    by_mod: Dict[str, List[dict]] = {"sync": [], "aw": [], "w": []}
    budget_bytes = int(max_ram_gb * (1024 ** 3))

    if preload_all:
        for k in ("sync", "aw", "w"):
            for p in my_paths[k]:
                recs = torch.load(p, map_location="cpu", weights_only=False)
                by_mod[k].extend(recs)
                del recs
    else:
        caps = {"sync": max(1, int(budget_bytes * 0.50)), "aw": max(1, int(budget_bytes * 0.30)), "w": max(1, int(budget_bytes * 0.20))}
        for k in ("sync", "aw", "w"):
            cands = list(my_paths[k])
            random.shuffle(cands)
            used = 0
            for p in cands:
                sz = p.stat().st_size
                if used > 0 and used + sz > caps[k]:
                    break
                recs = torch.load(p, map_location="cpu", weights_only=False)
                by_mod[k].extend(recs)
                del recs
                used += sz
    gc.collect()
    if rank == 0:
        tag = "PRELOADED_ALL" if preload_all else f"ROTATING(<={max_ram_gb:.1f}GB)"
        print(f"  [POOL {tag}] rank0: sync={len(by_mod['sync'])}, aw={len(by_mod['aw'])}, w={len(by_mod['w'])} (disk_share={tot_gb:.2f} GB)", flush=True)
    return by_mod, preload_all


def collate_mt(recs: List[dict], stats: dict, max_ticks: int = 48):
    B = len(recs)
    T = max(min(r["num_ticks"], max_ticks) for r in recs)
    v = torch.zeros(B, T, 4, 768)
    a = torch.zeros(B, T, 4, 768)
    w = torch.zeros(B, T, 1, 768)
    ht = torch.zeros(B, T, dtype=torch.bool)
    present = torch.zeros(B, T, 3, dtype=torch.bool)
    valid = torch.zeros(B, T, dtype=torch.bool)
    bpe_seqs = [[[] for _ in range(T)] for _ in range(B)]

    vm, vs = stats["v_mean"], stats["v_std"]
    am, as_ = stats["a_mean"], stats["a_std"]
    wm, ws = stats["w_mean"], stats["w_std"]

    for bi, r in enumerate(recs):
        t = min(r["num_ticks"], max_ticks)
        valid[bi, :t] = True
        if r["v_2x2"] is not None:
            v[bi, :t] = (r["v_2x2"][:t].float() - vm) / vs
            present[bi, :t, CH_VISION] = True
        if r["a_sub4"] is not None:
            a[bi, :t] = (r["a_sub4"][:t].float() - am) / as_
            present[bi, :t, CH_AUDIO] = True
        h_t = r["has_text"][:t].bool()
        ht[bi, :t] = h_t
        w_raw = (r["text"][:t].float() - wm) / ws
        w[bi, :t] = torch.where(h_t.view(t, 1, 1), w_raw, torch.zeros_like(w_raw))
        present[bi, :t, CH_TEXT] = True
        for ti in range(t):
            if ti < len(r["bpe_ids"]):
                bpe_seqs[bi][ti] = r["bpe_ids"][ti][:14]
    return v, a, w, ht, present, valid, bpe_seqs


def compute_batch_loss(model, batch, flow_num_samples: int, device: torch.device):
    raw_m = unwrap(model)
    v, a, w, ht, present, valid, bpe_seqs = batch
    v, a, w = v.to(device, non_blocking=True), a.to(device, non_blocking=True), w.to(device, non_blocking=True)
    ht, present, valid = ht.to(device, non_blocking=True), present.to(device, non_blocking=True), valid.to(device, non_blocking=True)
    B, T = valid.shape

    v_in, a_in, w_in = v, a, w
    if random.random() < 0.5:
        sig = random.uniform(0.02, 0.15)
        v_in = v + torch.randn_like(v) * sig
        a_in = a + torch.randn_like(a) * sig
        w_in = w + torch.randn_like(w) * sig

    cm = ~present
    drop_r = (torch.rand(B, T, 3, device=device) < 0.25) & present
    cm = cm | drop_r

    if isinstance(model, DDP):
        hv, ha, hw = model.module.encode_sequence(v_in, a_in, w_in, ht, cm)
    else:
        hv, ha, hw = model.encode_sequence(v_in, a_in, w_in, ht, cm)

    m_v = present[:, 1:, CH_VISION] & valid[:, 1:] & valid[:, :-1]
    m_a = present[:, 1:, CH_AUDIO] & valid[:, 1:] & valid[:, :-1]
    m_w = present[:, 1:, CH_TEXT] & ht[:, 1:] & valid[:, 1:] & valid[:, :-1]

    lv = flow_loss_tokens(raw_m.next_heads[CH_VISION], hv[:, :-1][m_v].reshape(-1, hv.shape[-1]), v[:, 1:][m_v].reshape(-1, 768), flow_num_samples)
    la = flow_loss_tokens(raw_m.next_heads[CH_AUDIO], ha[:, :-1][m_a].reshape(-1, ha.shape[-1]), a[:, 1:][m_a].reshape(-1, 768), flow_num_samples)
    lw = flow_loss_tokens(raw_m.next_heads[CH_TEXT], hw[:, :-1][m_w].reshape(-1, hw.shape[-1]), w[:, 1:][m_w].reshape(-1, 768), flow_num_samples)
    loss = lv + la + lw

    lm_conds, lm_tgts = [], []
    for bi in range(B):
        for ti in range(T - 1):
            if m_w[bi, ti] and bpe_seqs[bi][ti + 1]:
                lm_conds.append(hw[bi, ti, 0])
                lm_tgts.append(bpe_seqs[bi][ti + 1])
    if lm_conds:
        cond_t = torch.stack(lm_conds[:128], dim=0)
        max_l = max(len(s) for s in lm_tgts[:128])
        tgt_pad = torch.full((len(cond_t), max_l), 1, dtype=torch.long, device=device)
        for i, s in enumerate(lm_tgts[:128]):
            tgt_pad[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        tgt_pad = tgt_pad[:, : raw_m.subword_lm.pos_emb.shape[0] - 1]
        logits, _ = raw_m.subword_lm(cond_t, tgt_pad)
        lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_pad.reshape(-1), ignore_index=1)
        loss = loss + 0.5 * lm_loss
    else:
        lm_loss = loss.detach() * 0.0

    return loss, {"flow_v": lv.item(), "flow_a": la.item(), "flow_w": lw.item(), "lm": lm_loss.item()}


@torch.no_grad()
def evaluate_val(model, val_recs: List[dict], stats: dict, device: torch.device, batch_size: int = 16, flow_num_samples: int = 2) -> dict:
    raw_m = unwrap(model)
    was_training = raw_m.training
    raw_m.eval()
    rng_state = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed(0)

    sum_v = sum_a = sum_w = sum_lm = 0.0
    n_v = n_a = n_w = n_lm = 0
    for i in range(0, len(val_recs), batch_size):
        chunk = val_recs[i : i + batch_size]
        v, a, w, ht, present, valid, bpe_seqs = collate_mt(chunk, stats)
        v, a, w = v.to(device), a.to(device), w.to(device)
        ht, present, valid = ht.to(device), present.to(device), valid.to(device)
        B, T = valid.shape
        cm = ~present
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            hv, ha, hw = raw_m.encode_sequence(v, a, w, ht, cm)
            m_v = present[:, 1:, CH_VISION] & valid[:, 1:] & valid[:, :-1]
            m_a = present[:, 1:, CH_AUDIO] & valid[:, 1:] & valid[:, :-1]
            m_w = present[:, 1:, CH_TEXT] & ht[:, 1:] & valid[:, 1:] & valid[:, :-1]
            if m_v.any():
                lv = flow_loss_tokens(raw_m.next_heads[CH_VISION], hv[:, :-1][m_v].reshape(-1, hv.shape[-1]), v[:, 1:][m_v].reshape(-1, 768), flow_num_samples)
                sum_v += float(lv.item()) * int(m_v.sum().item())
                n_v += int(m_v.sum().item())
            if m_a.any():
                la = flow_loss_tokens(raw_m.next_heads[CH_AUDIO], ha[:, :-1][m_a].reshape(-1, ha.shape[-1]), a[:, 1:][m_a].reshape(-1, 768), flow_num_samples)
                sum_a += float(la.item()) * int(m_a.sum().item())
                n_a += int(m_a.sum().item())
            if m_w.any():
                lw = flow_loss_tokens(raw_m.next_heads[CH_TEXT], hw[:, :-1][m_w].reshape(-1, hw.shape[-1]), w[:, 1:][m_w].reshape(-1, 768), flow_num_samples)
                sum_w += float(lw.item()) * int(m_w.sum().item())
                n_w += int(m_w.sum().item())
            lm_conds, lm_tgts = [], []
            for bi in range(B):
                for ti in range(T - 1):
                    if m_w[bi, ti] and bpe_seqs[bi][ti + 1]:
                        lm_conds.append(hw[bi, ti, 0])
                        lm_tgts.append(bpe_seqs[bi][ti + 1])
            if lm_conds:
                cond_t = torch.stack(lm_conds[:128], dim=0)
                max_l = max(len(s) for s in lm_tgts[:128])
                tgt_pad = torch.full((len(cond_t), max_l), 1, dtype=torch.long, device=device)
                for j, s in enumerate(lm_tgts[:128]):
                    tgt_pad[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                tgt_pad = tgt_pad[:, : raw_m.subword_lm.pos_emb.shape[0] - 1]
                logits, _ = raw_m.subword_lm(cond_t, tgt_pad)
                n_toks = int((tgt_pad != 1).sum().item())
                lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_pad.reshape(-1), ignore_index=1)
                sum_lm += float(lm_loss.item()) * max(1, n_toks)
                n_lm += max(1, n_toks)

    torch.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    if was_training:
        raw_m.train()

    fv = sum_v / max(1, n_v)
    fa = sum_a / max(1, n_a)
    fw = sum_w / max(1, n_w)
    lm = sum_lm / max(1, n_lm)
    return {
        "val_flow_v": round(fv, 4),
        "val_flow_a": round(fa, 4),
        "val_flow_w": round(fw, 4),
        "val_flow_mean": round((fv + fa + fw) / 3.0, 4),
        "val_lm": round(lm, 4),
        "val_ppl": round(math.exp(min(lm, 20.0)), 2),
    }


@torch.no_grad()
def evaluate_av_sync(model, val_recs: List[dict], stats: dict, device: torch.device) -> dict:
    raw_m = unwrap(model)
    was_training = raw_m.training
    raw_m.eval()
    sync_recs = [r for r in val_recs if r.get("has_v") and r.get("has_a") and r["num_ticks"] >= 12]
    res = {}
    all_ok = all_tot = 0
    torch.manual_seed(123)
    for delta in (-4, -2, 2, 4):
        ok = tot = 0
        for r in sync_recs:
            v, a, w, ht, pres, _, _ = collate_mt([r], stats, max_ticks=48)
            v, a, w, ht, pres = v.to(device), a.to(device), w.to(device), ht.to(device), pres.to(device)
            a_shift = torch.roll(a, shifts=delta, dims=1)
            cm = ~pres
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                hv_t, ha_t, _ = raw_m.encode_sequence(v, a, w, ht, cm)
                hv_s, ha_s, _ = raw_m.encode_sequence(v, a_shift, w, ht, cm)
                lt = (
                    flow_loss_tokens(raw_m.next_heads[CH_VISION], hv_t[:, :-1].reshape(-1, hv_t.shape[-1]), v[:, 1:].reshape(-1, 768), 2)
                    + flow_loss_tokens(raw_m.next_heads[CH_AUDIO], ha_t[:, :-1].reshape(-1, ha_t.shape[-1]), a[:, 1:].reshape(-1, 768), 2)
                )
                ls = (
                    flow_loss_tokens(raw_m.next_heads[CH_VISION], hv_s[:, :-1].reshape(-1, hv_s.shape[-1]), v[:, 1:].reshape(-1, 768), 2)
                    + flow_loss_tokens(raw_m.next_heads[CH_AUDIO], ha_s[:, :-1].reshape(-1, ha_s.shape[-1]), a_shift[:, 1:].reshape(-1, 768), 2)
                )
            if float(lt.item()) < float(ls.item()):
                ok += 1
            tot += 1
        res[f"delta_{delta:+d}"] = round(ok / max(1, tot), 4)
        all_ok += ok
        all_tot += tot
    res["overall"] = round(all_ok / max(1, all_tot), 4)
    res["n_clips"] = len(sync_recs)
    if was_training:
        raw_m.train()
    return res


def push_to_hf(ckpt_path: Path, hf_repo: str, step: int):
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(hf_repo, exist_ok=True, private=True)
        api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo=f"step_{step:06d}.pt", repo_id=hf_repo)
        print(f"  [HF] Pushed {ckpt_path} -> {hf_repo}/step_{step:06d}.pt", flush=True)
    except Exception as e:
        print(f"  [HF WARN] Push failed: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="60m")
    ap.add_argument("--data-dir", type=str, default="data/features_a100_mt")
    ap.add_argument("--out-dir", type=str, default="checkpoints/a100_mt")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--init-from", type=str, default="")
    ap.add_argument("--flow-num-samples", type=int, default=4)
    ap.add_argument("--max-ram-gb", type=float, default=4.0)
    ap.add_argument("--recompute-stats", action="store_true")
    ap.add_argument("--max-wall-minutes", type=float, default=0.0)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--push-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--wandb-project", type=str, default="")
    ap.add_argument("--wandb-name", type=str, default="")
    ap.add_argument("--wandb-entity", type=str, default="")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(42 + rank * 100003)
    torch.manual_seed(42 + rank * 100003)

    cfg = MultiTokenConfig(**PRESETS[args.preset], grad_checkpoint=args.grad_checkpoint)
    model = MimirV6MultiToken(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"Mimir Multi-Token [{args.preset}]: {n_params/1e6:.2f}M params | world_size={world_size} | device={device} (pure Flow + BPE CE)", flush=True)

    # Load frozen RoBERTa-base word embeddings on ALL ranks BEFORE DDP wrap!
    from transformers import AutoModel
    _rob = AutoModel.from_pretrained("roberta-base")
    model.subword_lm.load_roberta_embeddings(_rob.embeddings.word_embeddings.weight.to(device))
    del _rob
    tok_norm = float(model.subword_lm.tok_emb.abs().sum().item())
    assert tok_norm > 0.0, "subword_lm.tok_emb is all zeros!"
    if rank == 0:
        print(f"Loaded roberta-base word embeddings into subword_lm.tok_emb (L1 sum={tok_norm:.1f})", flush=True)

    if args.smoke_test:
        B, T = 2, 16
        v = torch.randn(B, T, 4, 768)
        a = torch.randn(B, T, 4, 768)
        w = torch.randn(B, T, 1, 768)
        ht = torch.ones(B, T, dtype=torch.bool)
        pres = torch.ones(B, T, 3, dtype=torch.bool)
        val = torch.ones(B, T, dtype=torch.bool)
        bpe = [[[10, 20, 30] for _ in range(T)] for _ in range(B)]
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for s in range(2):
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, info = compute_batch_loss(model, (v, a, w, ht, pres, val, bpe), 2, device)
            loss.backward()
            opt.step()
            print(f"  [smoke step {s+1}] loss={loss.item():.4f} {info}")
        print("Smoke test PASSED!")
        if is_ddp:
            dist.destroy_process_group()
        return

    out_dir = Path(args.out_dir)
    data_dir = Path(args.data_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    all_paths, my_paths, val_recs = discover_shards(data_dir, rank, world_size)
    stats_p = data_dir / "stats_mt.pt"
    if args.recompute_stats or not stats_p.exists():
        if rank == 0:
            recompute_stats_fast(all_paths, stats_p)
        if is_ddp:
            dist.barrier()
    stats = torch.load(stats_p, map_location="cpu", weights_only=False)

    by_mod, preload_all = load_ram_pool(my_paths, args.max_ram_gb, rank)
    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    if is_ddp:
        # find_unused_parameters=True is required because recon_heads are unused
        # and modality-only micro-batches may occasionally skip a head on one rank.
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    start_step = 0
    latest_p = out_dir / "latest.pt"
    if latest_p.exists():
        ck = torch.load(latest_p, map_location=device, weights_only=False)
        unwrap(model).load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        if rank == 0:
            print(f"Resumed from {latest_p} at step {start_step}", flush=True)
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        unwrap(model).load_state_dict(ck["model"])
        if rank == 0:
            print(f"Initialized weights from {args.init_from}", flush=True)

    tok_norm_post = float(unwrap(model).subword_lm.tok_emb.abs().sum().item())
    assert tok_norm_post > 0.0, "subword_lm.tok_emb is all zeros after checkpoint load!"

    def _lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def _sample_batch(bs: int):
        out = []
        for _ in range(bs):
            u = random.random()
            if u < 0.50 and by_mod["sync"]:
                out.append(random.choice(by_mod["sync"]))
            elif u < 0.75 and by_mod["aw"]:
                out.append(random.choice(by_mod["aw"]))
            elif by_mod["w"]:
                out.append(random.choice(by_mod["w"]))
            else:
                out.append(random.choice(by_mod["sync"] or by_mod["aw"] or by_mod["w"]))
        return collate_mt(out, stats)

    log_path = out_dir / "train_log.jsonl"
    best_val = float("inf")
    if rank == 0 and (out_dir / "best.pt").exists():
        bck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
        best_val = float(bck.get("val", {}).get("val_flow_mean", float("inf")))
        del bck

    wandb_run = None
    if rank == 0 and args.wandb_project:
        try:
            import wandb
            wb_cfg = {**vars(args), "n_params": n_params, "world_size": world_size, "global_bs": args.micro_bs * args.grad_accum * world_size}
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name or Path(args.out_dir).name,
                entity=args.wandb_entity or None,
                config=wb_cfg,
                resume="allow",
            )
            print(f"[WANDB] Logging enabled -> project={args.wandb_project}, run={wandb_run.name}", flush=True)
        except ImportError:
            print("[WANDB WARN] wandb is not installed; continuing without W&B logging.", flush=True)
        except Exception as e:
            print(f"[WANDB WARN] wandb.init failed ({e}); continuing without W&B logging.", flush=True)

    t0 = time.time()
    last_step = start_step
    last_log_t = t0
    last_log_step = start_step
    global_bs = args.micro_bs * args.grad_accum * world_size
    for step in range(start_step, args.steps):
        lr = _lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for _ in range(args.grad_accum):
            batch = _sample_batch(args.micro_bs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, info = compute_batch_loss(model, batch, args.flow_num_samples, device)
                (loss / args.grad_accum).backward()
            tot_loss += loss.item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_step = step + 1

        if rank == 0 and ((step + 1) % 50 == 0 or step == start_step):
            now = time.time()
            elapsed = now - t0
            step_time_s = (now - last_log_t) / max(1, (step + 1) - last_log_step)
            last_log_t = now
            last_log_step = step + 1
            print(
                f"step {step+1:5d}/{args.steps} | lr={lr:.2e} | loss={tot_loss:.4f} | "
                f"v={info['flow_v']:.3f} a={info['flow_a']:.3f} w={info['flow_w']:.3f} lm={info['lm']:.3f} | "
                f"global_bs={global_bs} | {elapsed:.0f}s",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": tot_loss,
                        "train/flow_v": info["flow_v"],
                        "train/flow_a": info["flow_a"],
                        "train/flow_w": info["flow_w"],
                        "train/lm": info["lm"],
                        "train/lr": lr,
                        "train/step_time_s": step_time_s,
                        "train/clips_seen": (step + 1) * global_bs,
                    },
                    step=step + 1,
                )

        if (not preload_all) and (step + 1) % 1000 == 0 and (step + 1) < args.steps:
            del by_mod
            by_mod, _ = load_ram_pool(my_paths, args.max_ram_gb, rank)

        if rank == 0 and ((step + 1) % args.eval_every == 0 or (step + 1) == args.steps) and val_recs:
            gc.collect()
            ev = evaluate_val(model, val_recs, stats, device, batch_size=16)
            rec = {"step": step + 1, "lr": round(lr, 8), "train_loss": round(tot_loss, 4), "elapsed_s": round(time.time() - t0, 1), **ev}
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(
                f"  [EVAL step {step+1:5d}] flow_mean={ev['val_flow_mean']:.4f} "
                f"(v={ev['val_flow_v']:.4f} a={ev['val_flow_a']:.4f} w={ev['val_flow_w']:.4f}) "
                f"| lm={ev['val_lm']:.4f} | ppl={ev['val_ppl']:.2f}",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "val/flow_v": ev["val_flow_v"],
                        "val/flow_a": ev["val_flow_a"],
                        "val/flow_w": ev["val_flow_w"],
                        "val/flow_mean": ev["val_flow_mean"],
                        "val/lm": ev["val_lm"],
                        "val/ppl": ev["val_ppl"],
                    },
                    step=step + 1,
                )
            if ev["val_flow_mean"] < best_val:
                best_val = ev["val_flow_mean"]
                best_p = out_dir / "best.pt"
                torch.save({"step": step + 1, "cfg": PRESETS[args.preset], "val": ev, "model": unwrap(model).state_dict()}, best_p)
                print(f"  [BEST] Saved {best_p} @ step {step+1} (val_flow_mean={best_val:.4f})", flush=True)

        if rank == 0 and ((step + 1) % args.save_every == 0 or (step + 1) == args.steps):
            gc.collect()
            torch.save({"step": step + 1, "cfg": PRESETS[args.preset], "model": unwrap(model).state_dict(), "opt": opt.state_dict()}, latest_p)
            print(f"  Saved {latest_p} @ step {step+1}", flush=True)

        if rank == 0 and args.hf_repo and (step + 1) % args.push_every == 0:
            push_to_hf(latest_p, args.hf_repo, step + 1)

        # Time-budgeted clean exit (broadcast from rank 0 so no DDP deadlock)
        if args.max_wall_minutes > 0:
            stop_flag = torch.tensor([1 if (time.time() - t0) >= args.max_wall_minutes * 60.0 else 0], dtype=torch.int32, device=device)
            if is_ddp:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                if rank == 0:
                    print(f"[WALL-BUDGET] Reached {args.max_wall_minutes:.1f} min @ step {last_step}; running final eval & saving.", flush=True)
                break

    if rank == 0:
        final_ev = evaluate_val(model, val_recs, stats, device, batch_size=16) if val_recs else {}
        av_sync = evaluate_av_sync(model, val_recs, stats, device) if val_recs else {}
        final_p = out_dir / "final_ckpt.pt"
        torch.save({"step": last_step, "cfg": PRESETS[args.preset], "val": final_ev, "av_sync": av_sync, "model": unwrap(model).state_dict()}, final_p)
        summary = {
            "preset": args.preset,
            "n_params": n_params,
            "world_size": world_size,
            "global_bs": args.micro_bs * args.grad_accum * world_size,
            "final_step": last_step,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "val_metrics": final_ev,
            "av_sync": av_sync,
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[FINAL] Saved {final_p} & train_summary.json:\n{json.dumps(summary, indent=2)}", flush=True)
        if wandb_run is not None:
            wb_final = {}
            for k, v in final_ev.items():
                wb_final[f"val/{k.replace('val_', '')}"] = v
            if av_sync:
                wb_final["val/av_sync_overall"] = av_sync["overall"]
                for k, v in av_sync.items():
                    if k.startswith("delta_"):
                        wb_final[f"val/av_sync_{k}"] = v
            wandb_run.log(wb_final, step=last_step)
            wandb_run.finish()

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
