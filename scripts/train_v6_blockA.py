"""Train Block A iso-compute paradigm ablations (v6_det_mse and v6_rvq_ce).

Exact same 58.5M Pure Shared Dense + QK-Norm backbone, 8,000 steps, eff_bs=24, bf16,
on the exact same 132.4h data/features_v5/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel

from mimir.data_v2 import BPE_PAD
from mimir.data_v3 import MimirV3Dataset, collate_v3
from mimir.data_v5 import V5BalancedBatchSampler, load_v5_all
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION
from mimir.model_v4 import MimirV4Config
from mimir.model_v6 import MimirV6DetMSE, MimirV6RVQ
from mimir.rvq import ResidualVQ
from train_v3 import apply_diffusion_forcing_noise, sample_present_channel_mask
from train_v4 import MODEL_SPECS, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paradigm", choices=["det_mse", "rvq_ce"], required=True)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--micro_bs", type=int, default=12)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log_every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path("results/v6")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_recs, _val_recs, stats, _ = load_v5_all("data/features_v3", "data/features_v5")
    train_ds = MimirV3Dataset(train_recs, stats, max_ticks=64)
    sampler = V5BalancedBatchSampler(
        train_recs, batch_size=args.micro_bs, steps_per_epoch=args.steps * args.grad_accum, seed=args.seed
    )
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_v3, num_workers=0)

    cfg = MimirV4Config(**MODEL_SPECS["medium"])
    if args.paradigm == "det_mse":
        model = MimirV6DetMSE(cfg).to(device)
        rvqs = None
    else:
        model = MimirV6RVQ(cfg, n_levels=4, n_codes=1024).to(device)
        rvq_ckpt = torch.load("checkpoints/v6_rvq_codebooks.pt", map_location=device, weights_only=False)
        rvqs = []
        for nm in ("V", "A", "W"):
            q = ResidualVQ(n_levels=4, n_codes=1024, dim=768).to(device).eval()
            q.load_state_dict(rvq_ckpt["rvq"][nm])
            rvqs.append(q)

    rob = AutoModel.from_pretrained("roberta-base")
    model.subword_lm.load_roberta_embeddings(rob.embeddings.word_embeddings.weight.to(device))
    del rob

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.run_name}] paradigm={args.paradigm} params={n_params/1e6:.2f}M steps={args.steps} eff_bs={args.micro_bs*args.grad_accum}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = 200
    def lr_fn(s):
        if s < warmup:
            return float(s + 1) / warmup
        prog = (s - warmup) / max(args.steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    logs = []
    sums = {"loss": 0.0, "v": 0.0, "a": 0.0, "w": 0.0, "lm": 0.0}
    n_acc = 0
    t0 = time.time()
    it = iter(loader)
    model.train()

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            batch = next(it)
            vision = batch["vision"].to(device)
            audio = batch["audio"].to(device)
            text = batch["text"].to(device)
            has_text = batch["has_text"].to(device)
            valid_tick = batch["valid_tick"].to(device)
            mp = batch["mod_present"].to(device)
            bpe = batch["bpe_tgt"].to(device)
            B, T, _ = vision.shape

            cmask = sample_present_channel_mask(mp, T, 0.35, 0.15)
            nv = valid_tick[:, :-1] & valid_tick[:, 1:]
            vv = nv & mp[:, CH_VISION].unsqueeze(1)
            va = nv & mp[:, CH_AUDIO].unsqueeze(1)
            vw = nv & mp[:, CH_TEXT].unsqueeze(1) & has_text[:, 1:]
            vw_all = nv & mp[:, CH_TEXT].unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if args.paradigm == "det_mse":
                    use_n = torch.rand(B, device=device) < 0.5
                    sig = torch.where(use_n, torch.empty(B, device=device).uniform_(0.02, 0.15), torch.zeros(B, device=device))
                    v_in = apply_diffusion_forcing_noise(vision, sig)
                    a_in = apply_diffusion_forcing_noise(audio, sig)
                    w_in = apply_diffusion_forcing_noise(text, sig)
                    h, _ = model.encode_sequence(v_in, a_in, w_in, has_text, channel_mask=cmask)
                    hp = h[:, :-1]
                    lv = F.mse_loss(model.next_heads[CH_VISION](hp[:, :, CH_VISION])[vv], vision[:, 1:][vv]) if vv.any() else h.sum() * 0.0
                    la = F.mse_loss(model.next_heads[CH_AUDIO](hp[:, :, CH_AUDIO])[va], audio[:, 1:][va]) if va.any() else h.sum() * 0.0
                    lw = F.mse_loss(model.next_heads[CH_TEXT](hp[:, :, CH_TEXT])[vw], text[:, 1:][vw]) if vw.any() else h.sum() * 0.0
                    # Reconstruction MSE on stochastically masked present channels
                    stoch = cmask & mp.unsqueeze(1).expand(B, T, 3)
                    r_ls = []
                    for ch, xt, me in [(CH_VISION, vision, valid_tick), (CH_AUDIO, audio, valid_tick), (CH_TEXT, text, valid_tick & has_text)]:
                        mc = me & stoch[:, :, ch]
                        if mc.any():
                            r_ls.append(F.mse_loss(model.recon_heads[ch](h[:, :, ch])[mc], xt[mc]))
                    recon = sum(r_ls) / len(r_ls) if r_ls else h.sum() * 0.0
                else:
                    # Discrete RVQ-CE: quantize targets & inputs
                    with torch.no_grad():
                        cv, qv = rvqs[0].encode(vision.reshape(-1, 768))
                        ca, qa = rvqs[1].encode(audio.reshape(-1, 768))
                        cw, qw = rvqs[2].encode(text.reshape(-1, 768))
                        cv, qv = cv.view(B, T, 4), qv.view(B, T, 768)
                        ca, qa = ca.view(B, T, 4), qa.view(B, T, 768)
                        cw, qw = cw.view(B, T, 4), qw.view(B, T, 768)
                    h, _ = model.encode_sequence(qv, qa, qw, has_text, channel_mask=cmask)
                    hp = h[:, :-1]
                    def _rvq_ce(head, hc, codes, mask):
                        if not mask.any():
                            return hc.sum() * 0.0
                        lg = head(hc[mask])  # [N, 4, 1024]
                        tg = codes[mask]     # [N, 4]
                        return F.cross_entropy(lg.reshape(-1, 1024), tg.reshape(-1))
                    lv = _rvq_ce(model.next_heads[CH_VISION], hp[:, :, CH_VISION], cv[:, 1:], vv)
                    la = _rvq_ce(model.next_heads[CH_AUDIO], hp[:, :, CH_AUDIO], ca[:, 1:], va)
                    lw = _rvq_ce(model.next_heads[CH_TEXT], hp[:, :, CH_TEXT], cw[:, 1:], vw)
                    stoch = cmask & mp.unsqueeze(1).expand(B, T, 3)
                    r_ls = []
                    for ch, codes, me in [(CH_VISION, cv, valid_tick), (CH_AUDIO, ca, valid_tick), (CH_TEXT, cw, valid_tick & has_text)]:
                        mc = me & stoch[:, :, ch]
                        if mc.any():
                            r_ls.append(_rvq_ce(model.recon_heads[ch], h[:, :, ch], codes, mc))
                    recon = sum(r_ls) / len(r_ls) if r_ls else h.sum() * 0.0

                active_ls = [x for x, m in [(lv, vv), (la, va), (lw, vw)] if m.any()]
                next_l = sum(active_ls) / max(len(active_ls), 1)
                lm_l = next_l * 0.0
                if vw_all.any():
                    hw_all = hp[:, :, CH_TEXT][vw_all]
                    sil_ce = F.cross_entropy(model.subword_lm.sil_head(hw_all), (~has_text[:, 1:][vw_all]).long())
                    if vw.any():
                        tlg, _ = model.subword_lm(hp[:, :, CH_TEXT][vw], bpe[:, 1:][vw])
                        tce = F.cross_entropy(tlg.reshape(-1, 50265), bpe[:, 1:][vw].reshape(-1), ignore_index=BPE_PAD)
                        lm_l = 0.25 * sil_ce + 0.75 * tce
                    else:
                        lm_l = 0.25 * sil_ce
                total = next_l + 0.5 * recon + 0.30 * lm_l
                (total / args.grad_accum).backward()

            sums["loss"] += float(total.detach().item()) / args.grad_accum
            sums["v"] += float(lv.detach().item()) / args.grad_accum
            sums["a"] += float(la.detach().item()) / args.grad_accum
            sums["w"] += float(lw.detach().item()) / args.grad_accum
            sums["lm"] += float(lm_l.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        n_acc += 1

        if step % args.log_every == 0 or step == args.steps:
            avg = {k: round(v / max(n_acc, 1), 4) for k, v in sums.items()}
            avg["step"] = step
            avg["elapsed"] = round(time.time() - t0, 1)
            logs.append(avg)
            print(f"  step {step:4d}/{args.steps} | loss={avg['loss']:.3f} (V={avg['v']:.3f} A={avg['a']:.3f} W={avg['w']:.3f} LM={avg['lm']:.3f}) | t={avg['elapsed']:.0f}s")
            sums = {k: 0.0 for k in sums}
            n_acc = 0

    ckpt_p = ckpt_dir / f"{args.run_name}.pt"
    torch.save({"cfg": cfg.__dict__, "paradigm": args.paradigm, "model_state": model.state_dict(), "args": vars(args)}, ckpt_p)
    with open(out_dir / f"{args.run_name}_logs.json", "w") as f:
        json.dump({"run_name": args.run_name, "paradigm": args.paradigm, "n_params": n_params, "logs": logs}, f, indent=2)
    print(f"[{args.run_name}] DONE in {time.time()-t0:.1f}s -> {ckpt_p}")


if __name__ == "__main__":
    main()
