"""Self-contained A100 Colab Pro training script for Mimir 4V+4A+1W Multi-Token (150M / 250M).

Architecture (100% pure Bitter-Lesson objective — NO auxiliary Det MSE loss):
  - Pure Shared Dense Block-Causal Transformer (no MoT FFN split)
  - 4V (2x2 spatial DINOv2) + 4A (125ms / 8 Hz WavLM) + 1W (RoBERTa) = 9 tokens / 0.5s tick
  - Per-head QK-Norm + 1D Temporal RoPE + Learned Within-Tick Slot Embeddings
  - Diffusion-Forcing input noise augmentation (p=0.5 clean, p=0.5 sigma~U(0.02, 0.15))
  - MAR-style 3-layer AdaLN Flow-Matching heads on V, A, W
  - Causal Subword BPE LM Head CE on W

Features:
  - bf16 mixed precision + optional torch.compile + optional gradient checkpointing
  - Auto-resume from latest.pt
  - Optional Hugging Face Hub checkpoint push every --push-every steps
  - Interleaved anti-gravity-well quotas (50% sync / 25% A+W / 25% W-only, or auto-adapted)
  - --smoke-test flag to verify forward/backward/param count on synthetic tensors in 5 seconds!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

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


def flow_loss_tokens(head, h: torch.Tensor, target: torch.Tensor, num_samples: int = 4) -> torch.Tensor:
    """MAR-style rectified flow-matching velocity MSE over flattened valid tokens [N, 768]."""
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


def load_shard_manifest(data_dir: Path):
    manifest = json.loads((data_dir / "manifest.json").read_text())
    stats = torch.load(data_dir / "stats_mt.pt", map_location="cpu", weights_only=False)
    shard_paths: Dict[str, List[Path]] = {"sync": [], "aw": [], "w": []}
    for sh in manifest["shards"]:
        if sh["name"] == "val_mt.pt":
            continue
        p = data_dir / sh["name"]
        if not p.exists():
            continue
        src = sh.get("source", "")
        if src in ("shofo", "finevideo"):
            shard_paths["sync"].append(p)
        elif src == "librispeech":
            shard_paths["aw"].append(p)
        else:
            shard_paths["w"].append(p)
    val_recs = torch.load(data_dir / "val_mt.pt", map_location="cpu", weights_only=False)
    print(f"Found shards: sync={len(shard_paths['sync'])}, aw={len(shard_paths['aw'])}, w={len(shard_paths['w'])}, val={len(val_recs)}")
    return shard_paths, val_recs, stats


def sample_shard_pool(shard_paths: Dict[str, List[Path]], max_sync: int = 4, max_aw: int = 3, max_w: int = 1):
    """Load a bounded subset of fp16 shards into RAM (~3.5-4.0 GB max) to prevent System RAM OOM."""
    gc.collect()
    by_mod: Dict[str, List[dict]] = {"sync": [], "aw": [], "w": []}
    for key, cap in (("sync", max_sync), ("aw", max_aw), ("w", max_w)):
        cands = list(shard_paths[key])
        random.shuffle(cands)
        for p in cands[:cap]:
            recs = torch.load(p, map_location="cpu", weights_only=False)
            by_mod[key].extend(recs)
            del recs
    gc.collect()
    print(f"  [POOL] Active RAM pool: sync={len(by_mod['sync'])}, aw={len(by_mod['aw'])}, w={len(by_mod['w'])}", flush=True)
    return by_mod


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
                bpe_seqs[bi][ti] = r["bpe_ids"][ti][:10]
    return v, a, w, ht, present, valid, bpe_seqs


def compute_batch_loss(model: MimirV6MultiToken, batch, flow_num_samples: int, device: torch.device):
    v, a, w, ht, present, valid, bpe_seqs = batch
    v, a, w = v.to(device), a.to(device), w.to(device)
    ht, present, valid = ht.to(device), present.to(device), valid.to(device)
    B, T = valid.shape

    # Diffusion-Forcing noise augmentation (observed inputs only)
    v_in, a_in, w_in = v, a, w
    if random.random() < 0.5:
        sig = random.uniform(0.02, 0.15)
        v_in = v + torch.randn_like(v) * sig
        a_in = a + torch.randn_like(a) * sig
        w_in = w + torch.randn_like(w) * sig

    # Absent channels always masked; stochastic channel dropout on present channels
    cm = ~present
    drop_r = (torch.rand(B, T, 3, device=device) < 0.25) & present
    cm = cm | drop_r

    hv, ha, hw = model.encode_sequence(v_in, a_in, w_in, ht, cm)

    # Next-tick prediction targets (t -> t+1)
    m_v = present[:, 1:, CH_VISION] & valid[:, 1:] & valid[:, :-1]
    m_a = present[:, 1:, CH_AUDIO] & valid[:, 1:] & valid[:, :-1]
    m_w = present[:, 1:, CH_TEXT] & ht[:, 1:] & valid[:, 1:] & valid[:, :-1]

    lv = flow_loss_tokens(model.next_heads[CH_VISION], hv[:, :-1][m_v].reshape(-1, hv.shape[-1]), v[:, 1:][m_v].reshape(-1, 768), flow_num_samples)
    la = flow_loss_tokens(model.next_heads[CH_AUDIO], ha[:, :-1][m_a].reshape(-1, ha.shape[-1]), a[:, 1:][m_a].reshape(-1, 768), flow_num_samples)
    lw = flow_loss_tokens(model.next_heads[CH_TEXT], hw[:, :-1][m_w].reshape(-1, hw.shape[-1]), w[:, 1:][m_w].reshape(-1, 768), flow_num_samples)
    loss = lv + la + lw

    # Causal Subword BPE LM Head CE on tick t+1
    lm_conds, lm_tgts = [], []
    for bi in range(B):
        for ti in range(T - 1):
            if m_w[bi, ti] and bpe_seqs[bi][ti + 1]:
                lm_conds.append(hw[bi, ti, 0])
                lm_tgts.append(bpe_seqs[bi][ti + 1])
    if lm_conds:
        cond_t = torch.stack(lm_conds[:128], dim=0)
        max_l = max(len(s) for s in lm_tgts[:128])
        tgt_pad = torch.full((len(cond_t), max_l), 1, dtype=torch.long, device=device)  # RoBERTa pad_id=1
        for i, s in enumerate(lm_tgts[:128]):
            tgt_pad[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        logits, _ = model.subword_lm(cond_t, tgt_pad)
        lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_pad.reshape(-1), ignore_index=1)
        loss = loss + 0.5 * lm_loss
    else:
        lm_loss = loss.detach() * 0.0

    return loss, {"flow_v": lv.item(), "flow_a": la.item(), "flow_w": lw.item(), "lm": lm_loss.item()}


@torch.no_grad()
def evaluate_val(model: MimirV6MultiToken, val_recs: List[dict], stats: dict, device: torch.device, batch_size: int = 16, flow_num_samples: int = 2) -> dict:
    """Lightweight deterministic held-out validation eval (no DF noise, no stochastic dropout)."""
    was_training = model.training
    model.eval()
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
            hv, ha, hw = model.encode_sequence(v, a, w, ht, cm)
            m_v = present[:, 1:, CH_VISION] & valid[:, 1:] & valid[:, :-1]
            m_a = present[:, 1:, CH_AUDIO] & valid[:, 1:] & valid[:, :-1]
            m_w = present[:, 1:, CH_TEXT] & ht[:, 1:] & valid[:, 1:] & valid[:, :-1]
            if m_v.any():
                lv = flow_loss_tokens(model.next_heads[CH_VISION], hv[:, :-1][m_v].reshape(-1, hv.shape[-1]), v[:, 1:][m_v].reshape(-1, 768), flow_num_samples)
                sum_v += float(lv.item()) * int(m_v.sum().item())
                n_v += int(m_v.sum().item())
            if m_a.any():
                la = flow_loss_tokens(model.next_heads[CH_AUDIO], ha[:, :-1][m_a].reshape(-1, ha.shape[-1]), a[:, 1:][m_a].reshape(-1, 768), flow_num_samples)
                sum_a += float(la.item()) * int(m_a.sum().item())
                n_a += int(m_a.sum().item())
            if m_w.any():
                lw = flow_loss_tokens(model.next_heads[CH_TEXT], hw[:, :-1][m_w].reshape(-1, hw.shape[-1]), w[:, 1:][m_w].reshape(-1, 768), flow_num_samples)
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
                logits, _ = model.subword_lm(cond_t, tgt_pad)
                n_toks = int((tgt_pad != 1).sum().item())
                lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_pad.reshape(-1), ignore_index=1)
                sum_lm += float(lm_loss.item()) * max(1, n_toks)
                n_lm += max(1, n_toks)

    torch.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    if was_training:
        model.train()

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


def push_to_hf(ckpt_path: Path, hf_repo: str, step: int):
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(hf_repo, exist_ok=True, private=True)
        api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo=f"step_{step:06d}.pt", repo_id=hf_repo)
        print(f"  [HF] Pushed {ckpt_path} -> {hf_repo}/step_{step:06d}.pt")
    except Exception as e:
        print(f"  [HF WARN] Push failed: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="150m")
    ap.add_argument("--data-dir", type=str, default="data/features_a100_mt")
    ap.add_argument("--out-dir", type=str, default="checkpoints/a100_mt")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--init-from", type=str, default="", help="Optional checkpoint weights for fresh stage-2 LR schedule")
    ap.add_argument("--flow-num-samples", type=int, default=4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--push-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = MultiTokenConfig(**PRESETS[args.preset], grad_checkpoint=args.grad_checkpoint)
    model = MimirV6MultiToken(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Mimir A100 Multi-Token [{args.preset}]: {n_params/1e6:.2f}M params on {device} (pure Flow + BPE CE)")

    # Load frozen RoBERTa-base word embeddings into subword_lm.tok_emb (otherwise buffer is all zeros!)
    from transformers import AutoModel
    _rob = AutoModel.from_pretrained("roberta-base")
    model.subword_lm.load_roberta_embeddings(_rob.embeddings.word_embeddings.weight.to(device))
    del _rob
    tok_norm = float(model.subword_lm.tok_emb.abs().sum().item())
    assert tok_norm > 0.0, "subword_lm.tok_emb is all zeros!"
    print(f"Loaded roberta-base word embeddings into subword_lm.tok_emb (L1 sum={tok_norm:.1f})")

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
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_paths, val_recs, stats = load_shard_manifest(Path(args.data_dir))
    by_mod = sample_shard_pool(shard_paths, max_sync=4, max_aw=3, max_w=1)
    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    start_step = 0
    latest_p = out_dir / "latest.pt"
    if latest_p.exists():
        ck = torch.load(latest_p, map_location=device, weights_only=False)
        (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        print(f"Resumed from {latest_p} at step {start_step}")
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(ck["model"])
        print(f"Initialized weights from {args.init_from} (fresh optimizer & cosine LR schedule: {args.lr:.2e} -> {args.lr*args.min_lr_ratio:.2e})")

    tok_norm_post = float((model._orig_mod if hasattr(model, "_orig_mod") else model).subword_lm.tok_emb.abs().sum().item())
    assert tok_norm_post > 0.0, "subword_lm.tok_emb is all zeros after checkpoint load! Re-run with fresh RoBERTa embeddings."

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
                out.append(random.choice(by_mod["sync"]))
        return collate_mt(out, stats)

    log_path = out_dir / "train_log.jsonl"
    best_val = float("inf")
    if (out_dir / "best.pt").exists():
        bck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
        best_val = float(bck.get("val", {}).get("val_flow_mean", float("inf")))
        del bck
        print(f"  [BEST] Existing best_val={best_val:.4f}")
    t0 = time.time()
    for step in range(start_step, args.steps):
        lr = _lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad()
        tot_loss = 0.0
        for _ in range(args.grad_accum):
            batch = _sample_batch(args.micro_bs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, info = compute_batch_loss(model, batch, args.flow_num_samples, device)
                (loss / args.grad_accum).backward()
            tot_loss += loss.item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % 50 == 0 or step == start_step:
            elapsed = time.time() - t0
            print(f"step {step+1:5d}/{args.steps} | lr={lr:.2e} | loss={tot_loss:.4f} | v={info['flow_v']:.3f} a={info['flow_a']:.3f} w={info['flow_w']:.3f} lm={info['lm']:.3f} | {elapsed:.0f}s", flush=True)

        if (step + 1) % 1000 == 0 and (step + 1) < args.steps:
            del by_mod
            by_mod = sample_shard_pool(shard_paths, max_sync=4, max_aw=3, max_w=1)

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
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
            if ev["val_flow_mean"] < best_val:
                best_val = ev["val_flow_mean"]
                raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
                best_p = out_dir / "best.pt"
                torch.save({"step": step + 1, "cfg": PRESETS[args.preset], "val": ev, "model": raw_m.state_dict()}, best_p)
                print(f"  [BEST] Saved {best_p} @ step {step+1} (val_flow_mean={best_val:.4f})", flush=True)

        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            gc.collect()
            raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
            torch.save({"step": step + 1, "cfg": PRESETS[args.preset], "model": raw_m.state_dict(), "opt": opt.state_dict()}, latest_p)
            print(f"  Saved {latest_p} @ step {step+1}", flush=True)
            gc.collect()

        if args.hf_repo and (step + 1) % args.push_every == 0:
            push_to_hf(latest_p, args.hf_repo, step + 1)


if __name__ == "__main__":
    main()
