"""Block C: Head-to-head Multi-Token (4V+4A+1W = 9 tok/tick) vs 1-Token (1V+1A+1W = 3 tok/tick).

Trains two matched ~58.5M Pure Shared Dense + QK-Norm + DF + MAR Flow models (4,000 steps each, bf16)
on the exact same 600 Shofo train clips and evaluates head-to-head on the exact same 50 val clips.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

from mimir.data_v2 import BPE_EOS, BPE_PAD
from mimir.data_v3 import MAX_BPE_LEN_V3
from mimir.eval_metrics import compute_retrieval_at_k
from mimir.losses import flow_matching_loss, latent_cosine_smoothl1
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v6 import MimirV6MultiToken, MultiTokenConfig


class ShofoMTDataset(Dataset):
    def __init__(self, recs: List[dict], stats: dict, mode: str = "multitok", max_ticks: int = 48):
        self.recs = recs
        self.stats = stats
        self.mode = mode  # "1tok" or "multitok"
        self.max_ticks = max_ticks

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx):
        r = self.recs[idx]
        T = min(r["num_ticks"], self.max_ticks)
        if self.mode == "1tok":
            vm, vs = self.stats["v_cls"]
            am, as_ = self.stats["a_pool"]
            v = (r["v_cls"][:T].float() - vm) / vs
            a = (r["a_pool"][:T].float() - am) / as_
        else:
            vm, vs = self.stats["v_2x2"]
            am, as_ = self.stats["a_sub4"]
            v = (r["v_2x2"][:T].float() - vm) / vs
            a = (r["a_sub4"][:T].float() - am) / as_
        wm, ws = self.stats["text"]
        ht = r["has_text"][:T].bool()
        wn = (r["text"][:T].float() - wm) / ws
        w = torch.where(ht.unsqueeze(-1).unsqueeze(-1), wn, torch.zeros_like(wn))

        bpe_tgt = torch.full((T, MAX_BPE_LEN_V3), BPE_PAD, dtype=torch.long)
        for t in range(T):
            ids = r["bpe_ids"][t][: MAX_BPE_LEN_V3 - 1]
            if ids:
                bpe_tgt[t, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                bpe_tgt[t, len(ids)] = BPE_EOS
        return {"v": v, "a": a, "w": w, "ht": ht, "bpe": bpe_tgt, "T": T}


def collate_mt(batch):
    B = len(batch)
    mT = max(x["T"] for x in batch)
    nv, na = batch[0]["v"].shape[1], batch[0]["a"].shape[1]
    v = torch.zeros(B, mT, nv, 768)
    a = torch.zeros(B, mT, na, 768)
    w = torch.zeros(B, mT, 1, 768)
    ht = torch.zeros(B, mT, dtype=torch.bool)
    vt = torch.zeros(B, mT, dtype=torch.bool)
    bpe = torch.full((B, mT, MAX_BPE_LEN_V3), BPE_PAD, dtype=torch.long)
    for i, x in enumerate(batch):
        T = x["T"]
        v[i, :T], a[i, :T], w[i, :T] = x["v"], x["a"], x["w"]
        ht[i, :T], vt[i, :T], bpe[i, :T] = x["ht"], True, x["bpe"]
    return {"v": v, "a": a, "w": w, "ht": ht, "vt": vt, "bpe": bpe}


def train_one(mode: str, data: dict, device: torch.device, steps: int = 3000) -> MimirV6MultiToken:
    torch.manual_seed(42)
    random.seed(42)
    is_mt = mode == "multitok"
    cfg = MultiTokenConfig(
        n_v=4 if is_mt else 1,
        n_a=4 if is_mt else 1,
        n_w=1,
        d_model=512,
        n_layers=10,
        n_heads=8,
        ffn_hidden=1408,
        flow_hidden_dim=512,
        max_ticks=48,
        grad_checkpoint=is_mt,
    )
    model = MimirV6MultiToken(cfg).to(device)
    rob = AutoModel.from_pretrained("roberta-base")
    model.subword_lm.load_roberta_embeddings(rob.embeddings.word_embeddings.weight.to(device))
    del rob

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    micro_bs = 4 if is_mt else 12
    grad_accum = 4 if is_mt else 2
    eff_bs = micro_bs * grad_accum
    # Keep matched total tokens-seen / optimizer steps: use eff_bs=16 for both!
    micro_bs = 4 if is_mt else 16
    grad_accum = 4 if is_mt else 1
    eff_bs = 16
    print(f"\n[Block C: v6_{mode}] n_v={cfg.n_v} n_a={cfg.n_a} params={n_params/1e6:.2f}M steps={steps} eff_bs={eff_bs}")

    ds = ShofoMTDataset(data["train"], data["stats"], mode=mode, max_ticks=48)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / 150 if s < 150 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - 150) / max(steps - 150, 1))))

    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            idxs = [random.randrange(len(ds)) for _ in range(micro_bs)]
            b = collate_mt([ds[i] for i in idxs])
            v, a, w = b["v"].to(device), b["a"].to(device), b["w"].to(device)
            ht, vt, bpe = b["ht"].to(device), b["vt"].to(device), b["bpe"].to(device)
            B, T = ht.shape

            # Channel dropout (never drop all 3)
            cm = torch.zeros(B, T, 3, dtype=torch.bool, device=device)
            for bi in range(B):
                if random.random() < 0.15:
                    k = random.randint(0, 5)
                    subs = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)]
                    for c_i, flag in enumerate(subs[k]):
                        if flag:
                            cm[bi, :, c_i] = True
                else:
                    for ti in range(T):
                        if random.random() < 0.35:
                            k = random.randint(0, 5)
                            subs = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)]
                            for c_i, flag in enumerate(subs[k]):
                                if flag:
                                    cm[bi, ti, c_i] = True

            # Diffusion-Forcing noise
            un = torch.rand(B, device=device) < 0.5
            sig = torch.where(un, torch.empty(B, device=device).uniform_(0.02, 0.15), torch.zeros(B, device=device))
            vi = v + torch.randn_like(v) * sig.view(B, 1, 1, 1)
            ai = a + torch.randn_like(a) * sig.view(B, 1, 1, 1)
            wi = w + torch.randn_like(w) * sig.view(B, 1, 1, 1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hv, ha, hw = model.encode_sequence(vi, ai, wi, ht, channel_mask=cm)
                nv = vt[:, :-1] & vt[:, 1:]
                nv_v = nv.unsqueeze(-1).expand(-1, -1, cfg.n_v)
                nv_a = nv.unsqueeze(-1).expand(-1, -1, cfg.n_a)
                nv_w = (nv & ht[:, 1:]).unsqueeze(-1)
                lv = flow_matching_loss(model.next_heads[CH_VISION], hv[:, :-1], v[:, 1:], nv_v, num_samples=2)
                la = flow_matching_loss(model.next_heads[CH_AUDIO], ha[:, :-1], a[:, 1:], nv_a, num_samples=2)
                lw = flow_matching_loss(model.next_heads[CH_TEXT], hw[:, :-1], w[:, 1:], nv_w, num_samples=2)
                nl = (lv + la + lw) / 3.0

                # Subword LM CE
                w_act = nv & ht[:, 1:]
                lm_l = nl * 0.0
                if nv.any():
                    sil_ce = F.cross_entropy(model.subword_lm.sil_head(hw[:, :-1, 0][nv]), (~ht[:, 1:][nv]).long())
                    if w_act.any():
                        tlg, _ = model.subword_lm(hw[:, :-1, 0][w_act], bpe[:, 1:][w_act])
                        tce = F.cross_entropy(tlg.reshape(-1, 50265), bpe[:, 1:][w_act].reshape(-1), ignore_index=BPE_PAD)
                        lm_l = 0.25 * sil_ce + 0.75 * tce
                    else:
                        lm_l = 0.25 * sil_ce
                total = nl + 0.30 * lm_l
                (total / grad_accum).backward()
            loss_acc += float(total.detach().item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            print(f"  step {step:4d}/{steps} | loss={loss_acc:.3f} | t={time.time()-t0:.0f}s")

    torch.save({"cfg": cfg.__dict__, "model_state": model.state_dict()}, f"checkpoints/v6_{mode}.pt")
    return model


@torch.inference_mode()
def eval_one(model: MimirV6MultiToken, data: dict, mode: str, device: torch.device) -> dict:
    model.eval()
    ds = ShofoMTDataset(data["val"], data["stats"], mode=mode, max_ticks=48)
    ld = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_mt)

    def _samp(ch, hc):
        gen = torch.Generator(device=hc.device).manual_seed(42)
        noise = torch.randn(hc.shape[0], 768, device=hc.device, dtype=hc.dtype, generator=gen)
        return model.next_heads[ch].sample(hc, num_steps=12, noise=noise)

    # 1. Cross-modal A->V and V->A (mean-pooled across spatial/subframe slots per tick for fair comparison!)
    xmod = {}
    for pname, src_ch, tgt_ch in [("A->V", CH_AUDIO, CH_VISION), ("V->A", CH_VISION, CH_AUDIO)]:
        ps, ts = [], []
        for b in ld:
            v, a, w = b["v"].to(device), b["a"].to(device), b["w"].to(device)
            ht, vt = b["ht"].to(device), b["vt"].to(device)
            cm = torch.ones(v.shape[0], v.shape[1], 3, dtype=torch.bool, device=device)
            cm[:, :, src_ch] = False
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hv, ha, hw = model.encode_sequence(v, a, w, ht, channel_mask=cm)
            h_tgt = [hv, ha, hw][tgt_ch][:, :-1]  # [B, T-1, K_c, D]
            x_tgt = [v, a, w][tgt_ch][:, 1:]
            nv = vt[:, :-1] & vt[:, 1:]
            if not nv.any():
                continue
            hc_sel = h_tgt[nv].float()  # [N, K_c, D]
            N, Kc, D = hc_sel.shape
            pred = _samp(tgt_ch, hc_sel.reshape(-1, D)).view(N, Kc, 768).mean(dim=1).cpu()
            true = x_tgt[nv].float().mean(dim=1).cpu()
            ps.append(pred)
            ts.append(true)
        xmod[pname] = round(compute_retrieval_at_k(torch.cat(ps), torch.cat(ts), pool_size=128)["R@5"], 4)

    # 2. AV-Sync accuracy (±1s, ±2s)
    deltas = (-4, -2, 2, 4)
    wins, tots = {str(d): 0 for d in deltas}, {str(d): 0 for d in deltas}
    def _clip_loss(v, a, w, ht, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cm = torch.zeros(1, v.shape[1], 3, dtype=torch.bool, device=device)
        cm[:, :, CH_TEXT] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hv, ha, _ = model.encode_sequence(v, a, w, ht, channel_mask=cm)
        ls = 0.0
        for ch, h_c, tgt in [(CH_VISION, hv[:, :-1], v[:, 1:]), (CH_AUDIO, ha[:, :-1], a[:, 1:])]:
            c = h_c.float().reshape(-1, h_c.shape[-1])
            x1 = tgt.float().reshape(-1, 768)
            x0 = torch.randn_like(x1)
            tau = torch.full((x1.shape[0],), 0.5, device=device)
            ls += float(F.mse_loss(model.next_heads[ch](0.5 * x0 + 0.5 * x1, tau, c), x1 - x0).item())
        return ls * 0.5
    for i in range(len(ds)):
        it = ds[i]
        if it["T"] < 14:
            continue
        v, a, w, ht = it["v"].unsqueeze(0).to(device), it["a"].unsqueeze(0).to(device), it["w"].unsqueeze(0).to(device), it["ht"].unsqueeze(0).to(device)
        lt = _clip_loss(v, a, w, ht, 2000 + i)
        for d in deltas:
            ls = _clip_loss(v, torch.roll(a, shifts=d, dims=1), w, ht, 2000 + i)
            if lt < ls:
                wins[str(d)] += 1
            tots[str(d)] += 1
    av_sync = {"overall": round(sum(wins.values()) / max(sum(tots.values()), 1), 4), "by_delta": {k: round(wins[k] / max(tots[k], 1), 4) for k in wins}}

    # 3. ΔPPL (W-only vs Full)
    dppl = {}
    for lbl, wonly in [("w_only", True), ("full", False)]:
        ns, tc = 0.0, 0
        for b in ld:
            v, a, w = b["v"].to(device), b["a"].to(device), b["w"].to(device)
            ht, vt, bpe = b["ht"].to(device), b["vt"].to(device), b["bpe"].to(device)
            cm = torch.zeros(v.shape[0], v.shape[1], 3, dtype=torch.bool, device=device)
            if wonly:
                cm[:, :, CH_VISION] = True
                cm[:, :, CH_AUDIO] = True
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, hw = model.encode_sequence(v, a, w, ht, channel_mask=cm)
            nv = vt[:, :-1] & vt[:, 1:] & ht[:, 1:]
            if not nv.any():
                continue
            lg, _ = model.subword_lm(hw[:, :-1, 0][nv].float(), bpe[:, 1:][nv])
            bt = bpe[:, 1:][nv]
            ns += float(F.cross_entropy(lg.reshape(-1, 50265), bt.reshape(-1), ignore_index=BPE_PAD, reduction="sum").item())
            tc += int((bt != BPE_PAD).sum().item())
        dppl[lbl] = round(math.exp(min(ns / max(tc, 1), 15.0)), 2)
    dppl["delta_pct"] = round(100.0 * (dppl["full"] - dppl["w_only"]) / max(dppl["w_only"], 1e-6), 2)

    # 4. Within-clip multi-horizon V R@5 (k=1, 3, 6) vs Copy-Prev (tick-mean)
    wc_v, cp_v = {1: [], 3: [], 6: []}, {1: [], 3: [], 6: []}
    for i in range(len(ds)):
        it = ds[i]
        T = it["T"]
        if T <= 12:
            continue
        v0, a0, w0, ht0 = it["v"].unsqueeze(0).to(device), it["a"].unsqueeze(0).to(device), it["w"].unsqueeze(0).to(device), it["ht"].unsqueeze(0).to(device)
        bv = F.normalize(v0[0].float().mean(dim=1).cpu(), dim=-1)
        for s in range(2, T - 6, 6):
            cv, ca, cw, cht = v0[:, : s + 1], a0[:, : s + 1], w0[:, : s + 1], ht0[:, : s + 1]
            for st in range(1, 7):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hv, ha, hw = model.encode_sequence(cv, ca, cw, cht)
                pv = _samp(CH_VISION, hv[0, -1].float()).unsqueeze(0).unsqueeze(0)
                pa = _samp(CH_AUDIO, ha[0, -1].float()).unsqueeze(0).unsqueeze(0)
                pw = _samp(CH_TEXT, hw[0, -1].float()).unsqueeze(0).unsqueeze(0)
                if st in (1, 3, 6):
                    tgt = s + st
                    pm = F.normalize(pv[0, 0].float().mean(dim=0, keepdim=True).cpu(), dim=-1) @ bv.T
                    wc_v[st].append(int((pm[0] > pm[0, tgt]).sum().item()) < 5)
                    cm_s = bv[s : s + 1] @ bv.T
                    cp_v[st].append(int((cm_s[0] > cm_s[0, tgt]).sum().item()) < 5)
                cv = torch.cat([cv, pv.to(cv.dtype)], dim=1)
                ca = torch.cat([ca, pa.to(ca.dtype)], dim=1)
                cw = torch.cat([cw, pw.to(cw.dtype)], dim=1)
                cht = torch.cat([cht, torch.ones(1, 1, dtype=torch.bool, device=device)], dim=1)

    return {
        "mode": mode,
        "cross_modal_shofo": xmod,
        "av_sync": av_sync,
        "delta_ppl": dppl,
        "within_clip_V": {str(k): round(float(np.mean(wc_v[k])), 4) for k in (1, 3, 6)},
        "copy_prev_V": {str(k): round(float(np.mean(cp_v[k])), 4) for k in (1, 3, 6)},
    }


def main():
    device = torch.device("cuda")
    data = torch.load("data/features_v6_multitoken/shofo_mt.pt", weights_only=False)
    out = {}
    for mode in ("1tok", "multitok"):
        m = train_one(mode, data, device, steps=3000)
        r = eval_one(m, data, mode, device)
        out[f"v6_{mode}"] = r
        print(f"EVAL v6_{mode}: XMod={r['cross_modal_shofo']} | AV-Sync={r['av_sync']['overall']} | ΔPPL={r['delta_ppl']} | WC-V={r['within_clip_V']} (cp={r['copy_prev_V']})")
        del m
        torch.cuda.empty_cache()

    out_p = Path("results/v6/blockC_multitoken.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
