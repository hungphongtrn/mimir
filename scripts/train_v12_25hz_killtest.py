#!/usr/bin/env python3
"""Mimir v12 Fair Live-Encoder Kill-Test: 8 Hz Dumb Mean-Pool vs 25 Hz Learned Conv1D (WavLM L12).

100% Fair, Zero Pretraining Bias, Zero .pt Extraction:
  - Both arms start from vanilla HuggingFaceTB/SmolLM2-360M (NO 8 Hz pretraining head start).
  - Runs frozen microsoft/wavlm-base-plus (L12, 50 Hz, bf16, torch.no_grad()) LIVE on raw waveforms.
  - Arm `8hz`:  Dumb avg_pool1d (50 Hz -> 8 Hz, kernel=6, stride=6) + Linear(768 -> D)
  - Arm `25hz`: Learned Conv1D (50 Hz -> 25 Hz, kernel=3, stride=2, pad=1) + SiLU + Linear(768 -> D)
  - Train on slprl/Stress-17K-raw [train_full] (verified 0 exact sentence overlap with StressTest/StressPresso).
  - Evaluates OFFICIAL FREE-FORM GREEDY GENERATION F1 (Full Audio vs Deaf No-Audio) on
    StressTest (218) & StressPresso (202) directly against Gemini 2.5 Pro (48.5 / 40.7) & GPT-4o-audio (56.6 / 54.5).
  - Logs everything natively to W&B (project="mimir").
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from datasets import Audio, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, WavLMModel


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def decode_audio_16k(aud) -> np.ndarray:
    """Decode HF Audio dict (either {'bytes': ...} or {'array': ..., 'sampling_rate': ...}) -> 16kHz float32."""
    if isinstance(aud, dict) and aud.get("array") is not None:
        arr = np.asarray(aud["array"], dtype=np.float32)
        sr = int(aud.get("sampling_rate", 16000))
    else:
        raw = aud["bytes"] if isinstance(aud, dict) else aud
        arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        new_len = max(1, int(round(len(arr) * 16000.0 / sr)))
        arr = F.interpolate(t, size=new_len, mode="linear", align_corners=False).squeeze().numpy()
    return arr[: 16000 * 12]  # cap at 12s


def normalize_star_to_bold(intonation: str) -> Tuple[str, str]:
    """Convert '*word*' or '**word**' -> (plain_text, bold_text)."""
    s = intonation.strip()
    # Normalize single *word* to **word** (avoid touching already-**word**)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"**\1**", s)
    plain = s.replace("**", "").strip()
    return plain, s


def extract_bold_words(s: str) -> List[str]:
    out = []
    for m in re.findall(r"\*\*([^*]+)\*\*", s):
        for w in m.strip().split():
            cw = re.sub(r"[^a-z0-9'-]+", "", w.lower())
            if cw:
                out.append(cw)
    return out


class LiveWavLMSmolLM(nn.Module):
    def __init__(self, llm_name: str, mode: str, device: torch.device):
        super().__init__()
        self.mode = mode
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device=device, dtype=torch.bfloat16)
        self.wavlm.eval()
        for p in self.wavlm.parameters():
            p.requires_grad = False

        self.llm = AutoModelForCausalLM.from_pretrained(llm_name, torch_dtype=torch.bfloat16).to(device)
        d_model = self.llm.config.hidden_size

        if mode == "8hz":
            # Exact v10 dumb mean-pool: 50 Hz -> ~8.3 Hz (kernel=6, stride=6)
            self.audio_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_model))
        elif mode == "25hz":
            # Learned strided Conv1D: 50 Hz -> 25 Hz (preserves syllables + pitch spikes!)
            self.conv = nn.Conv1d(768, 768, kernel_size=3, stride=2, padding=1)
            self.audio_proj = nn.Sequential(nn.LayerNorm(768), nn.SiLU(), nn.Linear(768, d_model))
        else:
            raise ValueError(mode)

        self.aud_bos = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.aud_eos = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def encode_audio(self, wavs: List[np.ndarray], device: torch.device, deaf: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(wavs)
        lens = [max(400, len(w)) for w in wavs]
        max_l = max(lens)
        x = torch.zeros(B, max_l, dtype=torch.float32)
        attn = torch.zeros(B, max_l, dtype=torch.long)
        for i, w in enumerate(wavs):
            if not deaf:
                x[i, : len(w)] = torch.from_numpy(w)
            attn[i, : len(w)] = 1

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h50 = self.wavlm(x.to(device), attention_mask=attn.to(device)).last_hidden_state  # [B, T50, 768]
        if deaf:
            h50 = torch.zeros_like(h50)

        t50_lens = [max(1, min(h50.shape[1], int(l // 320))) for l in lens]
        if self.mode == "8hz":
            # Pad to multiple of 6 and average-pool
            pad = (6 - (h50.shape[1] % 6)) % 6
            if pad:
                h50 = F.pad(h50, (0, 0, 0, pad))
            h_down = F.avg_pool1d(h50.transpose(1, 2), kernel_size=6, stride=6).transpose(1, 2)
            a_emb = self.audio_proj(h_down)
            a_lens = [max(1, min(a_emb.shape[1], (t + 5) // 6)) for t in t50_lens]
        else:
            h_conv = self.conv(h50.transpose(1, 2).float()).transpose(1, 2).to(h50.dtype)
            a_emb = self.audio_proj(h_conv)
            a_lens = [max(1, min(a_emb.shape[1], (t + 1) // 2)) for t in t50_lens]

        return a_emb, torch.tensor(a_lens, device=device, dtype=torch.long)

    def forward_loss(self, wavs: List[np.ndarray], prompt_ids_list: List[List[int]], target_ids_list: List[List[int]], eos_id: int, device: torch.device) -> torch.Tensor:
        a_emb, a_lens = self.encode_audio(wavs, device, deaf=False)
        emb_layer = self.llm.get_input_embeddings()
        B, _, D = a_emb.shape
        dtype = a_emb.dtype

        seqs, lbls = [], []
        for i in range(B):
            ai = a_emb[i, : int(a_lens[i].item())]  # [La, D]
            p_ids = torch.tensor(prompt_ids_list[i], device=device, dtype=torch.long)
            t_ids = torch.tensor(target_ids_list[i] + [eos_id], device=device, dtype=torch.long)
            p_emb = emb_layer(p_ids).to(dtype)
            t_emb = emb_layer(t_ids).to(dtype)
            seq = torch.cat([self.aud_bos[0].to(dtype), ai, self.aud_eos[0].to(dtype), p_emb, t_emb], dim=0)
            n_prefix = 1 + ai.shape[0] + 1 + p_emb.shape[0]
            lbl = torch.cat([torch.full((n_prefix,), -100, device=device, dtype=torch.long), t_ids], dim=0)
            seqs.append(seq); lbls.append(lbl)

        max_s = max(s.shape[0] for s in seqs)
        inp = torch.zeros(B, max_s, D, device=device, dtype=dtype)
        mask = torch.zeros(B, max_s, device=device, dtype=torch.long)
        labels = torch.full((B, max_s), -100, device=device, dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, lbls)):
            L = s.shape[0]
            inp[i, :L] = s; mask[i, :L] = 1; labels[i, :L] = l

        out = self.llm(inputs_embeds=inp, attention_mask=mask, labels=labels, use_cache=False)
        return out.loss

    @torch.inference_mode()
    def greedy_generate_batch(self, wavs: List[np.ndarray], prompt_ids_list: List[List[int]], tok, device: torch.device, deaf: bool = False, max_new: int = 40) -> List[str]:
        a_emb, a_lens = self.encode_audio(wavs, device, deaf=deaf)
        emb_layer = self.llm.get_input_embeddings()
        B, _, D = a_emb.shape
        dtype = a_emb.dtype

        # Left-pad prefixes for batched KV-cached generation!
        prefixes = []
        for i in range(B):
            ai = a_emb[i, : int(a_lens[i].item())]
            p_emb = emb_layer(torch.tensor(prompt_ids_list[i], device=device, dtype=torch.long)).to(dtype)
            prefixes.append(torch.cat([self.aud_bos[0].to(dtype), ai, self.aud_eos[0].to(dtype), p_emb], dim=0))
        max_s = max(p.shape[0] for p in prefixes)
        inp = torch.zeros(B, max_s, D, device=device, dtype=dtype)
        mask = torch.zeros(B, max_s, device=device, dtype=torch.long)
        for i, p in enumerate(prefixes):
            L = p.shape[0]
            inp[i, max_s - L :] = p
            mask[i, max_s - L :] = 1

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = self.llm.generate(
                inputs_embeds=inp,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        return [tok.decode(g, skip_special_tokens=True).strip() for g in gen_ids]


def load_eval_set(hf_name: str):
    ds = load_dataset(hf_name, split="test")
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
    items = []
    for row in ds:
        plain, bold = normalize_star_to_bold(row["intonation"])
        gt_words = extract_bold_words(bold)
        if not gt_words:
            continue
        items.append({
            "wav": decode_audio_16k(row["audio"]),
            "plain": plain,
            "bold": bold,
            "gt_words": set(gt_words),
            "key": plain.lower(),
        })
    return items


@torch.inference_mode()
def eval_greedy_ssd(model: LiveWavLMSmolLM, tok, items: List[dict], device: torch.device, deaf: bool = False, bs: int = 32) -> dict:
    model.eval()
    tp = fp = fn = exact = 0
    by_sent = {}
    samples = []
    for i in range(0, len(items), bs):
        chunk = items[i : i + bs]
        wavs = [it["wav"] for it in chunk]
        p_ids = [tok.encode(f"Highlight the stressed word using **bold**: {it['plain']}\nAnswer:", add_special_tokens=False) for it in chunk]
        preds = model.greedy_generate_batch(wavs, p_ids, tok, device, deaf=deaf)
        for it, gen in zip(chunk, preds):
            pr = set(extract_bold_words(gen))
            gt = it["gt_words"]
            tp += len(gt & pr); fp += len(pr - gt); fn += len(gt - pr)
            ok = (pr == gt)
            exact += int(ok)
            by_sent.setdefault(it["key"], []).append(ok)
            if len(samples) < 3 and not deaf:
                samples.append((it["bold"], gen))
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    pairs = [v for v in by_sent.values() if len(v) >= 2]
    pair_acc = sum(1 for v in pairs if all(v)) / max(1, len(pairs))
    return {
        "n": len(items), "f1": round(100.0 * f1, 2), "precision": round(100.0 * prec, 2),
        "recall": round(100.0 * rec, 2), "exact": round(100.0 * exact / max(1, len(items)), 2),
        "pair_acc": round(100.0 * pair_acc, 2), "samples": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["8hz", "25hz"], required=True)
    ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--init-v12-ckpt", default="")
    ap.add_argument("--wandb-name", default="")
    args = ap.parse_args()

    rank, world_size, _, device = setup_ddp()
    is_main = rank == 0
    torch.manual_seed(42 + rank); random.seed(42 + rank)

    wb = None
    if is_main:
        import wandb
        wb = wandb.init(project="mimir", name=args.wandb_name or f"v12-live-wavlm-{args.mode}", config=vars(args), tags=["v12-killtest", args.mode, "live-wavlm"])

    tok = AutoTokenizer.from_pretrained(args.llm)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    st_eval = load_eval_set("slprl/StressTest")
    sp_eval = load_eval_set("slprl/StressPresso")
    eval_keys = {it["key"] for it in st_eval} | {it["key"] for it in sp_eval}

    # Load Stress-17K-raw [train_full] with strict 0-overlap filter
    ds_tr = load_dataset("slprl/Stress-17K-raw", split="train_full")
    for col, feat in ds_tr.features.items():
        if isinstance(feat, Audio):
            ds_tr = ds_tr.cast_column(col, Audio(decode=False))

    # Build clean train index (strict zero sentence overlap with eval!)
    train_indices = []
    for idx in range(len(ds_tr)):
        plain, bold = normalize_star_to_bold(ds_tr[idx]["intonation"])
        if plain.lower() in eval_keys or "**" not in bold:
            continue
        train_indices.append((idx, plain, bold))
    if is_main:
        print(f"[LIVE WAVLM {args.mode}] train={len(train_indices)} (0 overlap) | StressTest={len(st_eval)} | StressPresso={len(sp_eval)} | world={world_size}", flush=True)

    model = LiveWavLMSmolLM(args.llm, args.mode, device).to(device)
    if args.init_v12_ckpt:
        ck = torch.load(args.init_v12_ckpt, map_location="cpu", weights_only=False)
        st = ck.get("state", ck)
        remapped = {}
        for k, v in st.items():
            if k.startswith("llm.") or k.startswith("audio_proj."):
                remapped[k] = v
            elif k.startswith("audio_conv.") and args.mode == "25hz":
                remapped[k.replace("audio_conv.", "conv.", 1)] = v
        miss, unexp = model.load_state_dict(remapped, strict=False)
        if is_main:
            print(f"[INIT V12 CKPT] Loaded {len(remapped)} tensors from {args.init_v12_ckpt} (step={ck.get('step','?')}) | missing_nonfrozen={[m for m in miss if not m.startswith('wavlm.')]}", flush=True)
    if world_size > 1:
        for p in model.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)

    new_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("llm.")]
    llm_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("llm.")]
    opt = torch.optim.AdamW([{"params": llm_p, "lr": args.lr}, {"params": new_p, "lr": args.lr * 10.0}], weight_decay=0.01, betas=(0.9, 0.95))

    rng = random.Random(42 + rank)
    t0 = time.time()
    history = []

    for step in range(1, args.steps + 1):
        model.train(); model.wavlm.eval()
        scale = (step / 40.0) if step <= 40 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 40) / max(1, args.steps - 40))))
        opt.param_groups[0]["lr"] = args.lr * scale
        opt.param_groups[1]["lr"] = args.lr * 10.0 * scale

        opt.zero_grad(set_to_none=True)
        l_acc = 0.0
        for _ in range(args.grad_accum):
            picks = [train_indices[rng.randrange(len(train_indices))] for _ in range(args.micro_bs)]
            wavs = [decode_audio_16k(ds_tr[idx]["audio"]) for idx, _, _ in picks]
            p_ids = [tok.encode(f"Highlight the stressed word using **bold**: {plain}\nAnswer:", add_special_tokens=False) for _, plain, _ in picks]
            t_ids = [tok.encode(f" {bold}", add_special_tokens=False) for _, _, bold in picks]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss(wavs, p_ids, t_ids, tok.eos_token_id, device)
                (loss / args.grad_accum).backward()
            l_acc += float(loss.item()) / args.grad_accum

        if world_size > 1:
            for p in model.parameters():
                if not p.requires_grad: continue
                if p.grad is None: p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if is_main and (step % 25 == 0 or step == 1):
            print(f"[{args.mode}] step={step:3d}/{args.steps} | ce={l_acc:.4f} | {time.time()-t0:.1f}s", flush=True)
            if wb is not None:
                wb.log({"train/ce_loss": l_acc}, step=step)

        if step % args.eval_every == 0 or step == args.steps:
            if is_main:
                st_f = eval_greedy_ssd(model, tok, st_eval, device, deaf=False)
                st_d = eval_greedy_ssd(model, tok, st_eval, device, deaf=True)
                sp_f = eval_greedy_ssd(model, tok, sp_eval, device, deaf=False)
                sp_d = eval_greedy_ssd(model, tok, sp_eval, device, deaf=True)
                print(f"\n[{args.mode} EVAL step={step}] StressTest:   GREEDY F1={st_f['f1']:.2f}% (pair={st_f['pair_acc']:.2f}%) | DEAF={st_d['f1']:.2f}% | Gain={st_f['f1']-st_d['f1']:+.2f}%", flush=True)
                print(f"[{args.mode} EVAL step={step}] StressPresso: GREEDY F1={sp_f['f1']:.2f}% (pair={sp_f['pair_acc']:.2f}%) | DEAF={sp_d['f1']:.2f}% | Gain={sp_f['f1']-sp_d['f1']:+.2f}%", flush=True)
                for gt_s, gen_s in st_f["samples"]:
                    print(f"   ST GT: {gt_s} | GEN: {gen_s}", flush=True)
                if wb is not None:
                    wb.log({
                        "eval/stresstest_greedy_f1": st_f["f1"], "eval/stresstest_deaf_f1": st_d["f1"], "eval/stresstest_pair_acc": st_f["pair_acc"],
                        "eval/stresspresso_greedy_f1": sp_f["f1"], "eval/stresspresso_deaf_f1": sp_d["f1"], "eval/stresspresso_pair_acc": sp_f["pair_acc"],
                    }, step=step)
                history.append({"step": step, "StressTest": {"full": st_f, "deaf": st_d}, "StressPresso": {"full": sp_f, "deaf": sp_d}})
            if world_size > 1:
                dist.barrier()

    if is_main:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"mode": args.mode, "history": history, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
        print(f"[SAVED] {args.out_json}", flush=True)
        if wb is not None:
            wb.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
