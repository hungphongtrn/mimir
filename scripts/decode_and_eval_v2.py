"""Mimir v2 comprehensive evaluation + real decoded images (.png), audio (.wav), and open-vocab text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import av
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from mimir.data_v2 import MimirV2Dataset, collate_v2, load_v2_dataset
from mimir.decoders import load_knnvc, load_rae, rae_decode_latents
from mimir.eval_metrics import compute_retrieval_at_k, make_eval_mask
from mimir.model import CH_AUDIO, CH_NAMES, CH_TEXT, CH_VISION
from mimir.model_v2 import Grid4To16Upsampler, MimirV2Config, MimirV2Model


def load_gt_media(mp4_path: Path, num_ticks: int, tick_sec: float = 0.5, sr: int = 16000):
    c = av.open(str(mp4_path))
    target_times = [(t + 0.5) * tick_sec for t in range(num_ticks)]
    frames = [None] * num_ticks
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
    audio_chunks = []
    next_t = 0
    last_im = None
    for pkt in c.demux(video=0, audio=0):
        if pkt.stream.type == "video" and next_t < num_ticks:
            for fr in pkt.decode():
                if fr.time is None:
                    continue
                im = fr.to_image().convert("RGB")
                w, h = im.size
                s = min(w, h)
                im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((256, 256), Image.Resampling.BICUBIC)
                last_im = im
                while next_t < num_ticks and float(fr.time) >= target_times[next_t] - 0.05:
                    frames[next_t] = im
                    next_t += 1
        elif pkt.stream.type == "audio":
            for fr in pkt.decode():
                if fr.time is not None and float(fr.time) > num_ticks * tick_sec + 0.2:
                    break
                for r in resampler.resample(fr):
                    arr = r.to_ndarray()
                    audio_chunks.append((arr[0] if arr.ndim == 2 else arr).astype(np.float32))
    c.close()
    cur = next((f for f in frames if f is not None), last_im)
    for i in range(num_ticks):
        if frames[i] is None:
            frames[i] = cur
        else:
            cur = frames[i]
    wav = np.concatenate(audio_chunks, axis=0)[: int(round(num_ticks * tick_sec * sr))]
    return frames, wav


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_strip_image(rows: List[tuple[str, List[Image.Image]]], out_path: Path):
    """Compose labeled horizontal strip image: rows = [(label, [pil_imgs...]), ...]."""
    label_w = 190
    cell = 224
    pad = 6
    n_cols = len(rows[0][1])
    n_rows = len(rows)
    W = label_w + n_cols * (cell + pad) + pad
    H = 26 + n_rows * (cell + pad) + pad
    canvas = Image.new("RGB", (W, H), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for r_i, (lbl, imgs) in enumerate(rows):
        y = 26 + r_i * (cell + pad) + pad
        draw.text((10, y + cell // 2 - 8), lbl, fill=(235, 235, 240))
        for c_i, im in enumerate(imgs):
            x = label_w + c_i * (cell + pad) + pad
            if r_i == 0:
                draw.text((x + 6, 6), f"t+{c_i+1} ({(c_i+1)*0.5:.1f}s)", fill=(200, 200, 210))
            canvas.paste(im.resize((cell, cell), Image.Resampling.BILINEAR), (x, y))
    canvas.save(out_path)


@torch.inference_mode()
def evaluate_copy_prev_v2(loader: DataLoader, pool_size: int = 128, motion_q: float = 0.75) -> dict:
    preds = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    targets = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    v_deltas = []
    for batch in loader:
        nv = batch["valid_tick"][:, :-1] & batch["valid_tick"][:, 1:]
        wv = nv & batch["has_text"][:, :-1] & batch["has_text"][:, 1:]
        v_deltas.append((batch["vision"][:, 1:] - batch["vision"][:, :-1]).norm(dim=-1)[nv])
        for ch, k, mv in [(CH_VISION, "vision", nv), (CH_AUDIO, "audio", nv), (CH_TEXT, "text", wv)]:
            if mv.any():
                preds[ch].append(batch[k][:, :-1][mv].float())
                targets[ch].append(batch[k][:, 1:][mv].float())
    res = {"mode": "copy_prev_baseline"}
    for ch, name in enumerate(CH_NAMES):
        res[name] = compute_retrieval_at_k(torch.cat(preds[ch]), torch.cat(targets[ch]), pool_size=pool_size)
    vd = torch.cat(v_deltas)
    hm = vd >= torch.quantile(vd, motion_q)
    res["V_high_motion"] = compute_retrieval_at_k(
        torch.cat(preds[CH_VISION])[hm], torch.cat(targets[CH_VISION])[hm], pool_size=pool_size
    ) | {"motion_thresh": round(float(torch.quantile(vd, motion_q)), 3), "n_hm": int(hm.sum())}
    return res


@torch.inference_mode()
def eval_model_full(
    model: MimirV2Model,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    pool_size: int = 128,
    flow_steps: int = 16,
    flow_samples: int = 1,
    motion_q: float = 0.75,
) -> dict:
    model.eval()
    preds = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    targets = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    divs = {CH_VISION: [], CH_AUDIO: [], CH_TEXT: []}
    v_deltas = []

    for batch in loader:
        v = batch["vision"].to(device)
        a = batch["audio"].to(device)
        w = batch["text"].to(device)
        ht = batch["has_text"].to(device)
        vt = batch["valid_tick"].to(device)
        B, T, _ = v.shape
        cmask = make_eval_mask(B, T, mode, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
        h_pred = h[:, :-1]
        nv = vt[:, :-1] & vt[:, 1:]
        wv = nv & ht[:, 1:]
        v_deltas.append((v[:, 1:] - v[:, :-1]).float().norm(dim=-1)[nv].cpu())

        for ch, tgt_t, mv in [(CH_VISION, v[:, 1:], nv), (CH_AUDIO, a[:, 1:], nv), (CH_TEXT, w[:, 1:], wv)]:
            if not mv.any():
                continue
            hc = h_pred[:, :, ch][mv].float()
            tc = tgt_t[mv].float()
            if model.cfg.head_type == "det":
                pc = model.next_heads[ch](hc)
            else:
                gen = torch.Generator(device=device).manual_seed(42)
                samps = []
                for _ in range(flow_samples):
                    noise = torch.randn(hc.shape[0], tc.shape[-1], device=device, dtype=hc.dtype, generator=gen)
                    samps.append(model.next_heads[ch].sample(hc, num_steps=flow_steps, noise=noise))
                if flow_samples == 1:
                    pc = samps[0]
                else:
                    st = torch.stack(samps, dim=0)
                    pc = st.mean(dim=0)
                    sn = F.normalize(st.float(), dim=-1)
                    cs = []
                    for i in range(flow_samples):
                        for j in range(i + 1, flow_samples):
                            cs.append(float((sn[i] * sn[j]).sum(dim=-1).mean().item()))
                    divs[ch].append(1.0 - float(np.mean(cs)))
            preds[ch].append(pc.cpu())
            targets[ch].append(tc.cpu())

    res = {"mode": mode}
    for ch, name in enumerate(CH_NAMES):
        p = torch.cat(preds[ch])
        t = torch.cat(targets[ch])
        r = compute_retrieval_at_k(p, t, pool_size=pool_size)
        r["norm_ratio"] = float(p.norm(dim=-1).mean() / max(t.norm(dim=-1).mean().item(), 1e-6))
        r["var_ratio"] = float(p.std(dim=0).mean() / max(t.std(dim=0).mean().item(), 1e-6))
        if divs[ch]:
            r["sample_diversity"] = float(np.mean(divs[ch]))
        res[name] = r

    vd = torch.cat(v_deltas)
    hm = vd >= torch.quantile(vd, motion_q)
    res["V_high_motion"] = compute_retrieval_at_k(
        torch.cat(preds[CH_VISION])[hm], torch.cat(targets[CH_VISION])[hm], pool_size=pool_size
    ) | {"motion_thresh": round(float(torch.quantile(vd, motion_q)), 3), "n_hm": int(hm.sum())}
    return res


@torch.inference_mode()
def generate_decoded_samples(
    model: MimirV2Model,
    upsampler: Grid4To16Upsampler,
    val_clips: List[dict],
    g16_val: Dict[str, torch.Tensor],
    stats: dict,
    val_mp4_dir: Path,
    out_dir: Path,
    device: torch.device,
    num_clips: int = 5,
):
    """Decode real images (.png strips), audio (.wav), and open-vocab text for held-out val clips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("roberta-base")
    val_ds = MimirV2Dataset(val_clips, stats, max_ticks=24)

    # Prefer clips that have saved .mp4 files
    mp4_ids = {p.stem for p in val_mp4_dir.glob("*.mp4")}
    chosen = [i for i, c in enumerate(val_clips) if c["clip_id"] in mp4_ids and c["clip_id"] in g16_val]
    chosen = chosen[:num_clips]
    print(f"\nDecoding {len(chosen)} held-out validation clips with frozen RAE + kNN-VC HiFi-GAN...")

    # Pre-run Mimir predictions for all chosen clips before loading heavy decoders
    clip_preds = {}
    vg4_m = stats["vision_grid4_mean"].to(device)
    vg4_s = stats["vision_grid4_std"].to(device)
    af_m = stats["audio_frames_mean"].to(device)
    af_s = stats["audio_frames_std"].to(device)

    for idx in chosen:
        item = val_ds[idx]
        cid = item["clip_id"]
        T = item["length"]
        v = item["vision"].unsqueeze(0).to(device)
        a = item["audio"].unsqueeze(0).to(device)
        w = item["text"].unsqueeze(0).to(device)
        ht = item["has_text"].unsqueeze(0).to(device)

        rec = {"clip_id": cid, "T": T, "tick_texts": item["tick_texts"]}
        for mode in ["full", "audio_only", "vision_only"]:
            cmask = make_eval_mask(1, T, mode, device)
            h, _ = model.encode_sequence(v, a, w, ht, channel_mask=cmask)
            hp = h[0, :-1]  # [T-1, 3, d_model]
            vg4_p = model.vision_grid4_head(hp[:, CH_VISION]) * vg4_s + vg4_m  # [T-1, 16, 768]
            z4 = vg4_p.transpose(1, 2).reshape(T - 1, 768, 4, 4)
            z16_p = upsampler(z4).cpu()  # [T-1, 768, 16, 16]

            af_p = model.audio_frames_head(hp[:, CH_AUDIO]) * af_s + af_m  # [T-1, 25, 1024]
            af_p = af_p.reshape(-1, 1024).cpu()  # [(T-1)*25, 1024]

            # Open-vocab subword decoding
            gen_ids, sil_p = model.subword_lm.generate(hp[:, CH_TEXT], max_new_tokens=6)
            dec_texts = []
            for t_i in range(T - 1):
                if float(sil_p[t_i]) > 0.65 or not gen_ids[t_i]:
                    dec_texts.append("<SILENCE>")
                else:
                    dec_texts.append(tok.decode(gen_ids[t_i], skip_special_tokens=True).strip() or "<SILENCE>")

            rec[mode] = {"z16": z16_p, "af": af_p, "texts": dec_texts}
        clip_preds[cid] = rec

    # Free Mimir briefly so decoders have full VRAM headroom
    del model, upsampler
    torch.cuda.empty_cache()

    # 1. Decode image strips with frozen AutoencoderRAE
    print("  Loading frozen AutoencoderRAE for image strip decoding...")
    rae = load_rae(device=device, dtype=torch.bfloat16)
    summary_text = {}
    for idx in chosen:
        cid = val_clips[idx]["clip_id"]
        rec = clip_preds[cid]
        T = rec["T"]
        cdir = out_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        gt_frames, gt_wav = load_gt_media(val_mp4_dir / f"{cid}.mp4", T)
        sf.write(cdir / "gt.wav", gt_wav, 16000)

        # Pick 5 evenly spaced target ticks (t+1 in [1..T-1])
        t_idxs = np.linspace(1, T - 2, num=5, dtype=int).tolist()
        gt_row = [gt_frames[ti] for ti in t_idxs]
        gt_z16 = g16_val[cid][t_idxs].float()
        full_z16 = rec["full"]["z16"][[ti - 1 for ti in t_idxs]].float()
        ao_z16 = rec["audio_only"]["z16"][[ti - 1 for ti in t_idxs]].float()

        rae_gt_imgs = [tensor_to_pil(x) for x in rae_decode_latents(rae, gt_z16, batch_size=5)]
        full_imgs = [tensor_to_pil(x) for x in rae_decode_latents(rae, full_z16, batch_size=5)]
        ao_imgs = [tensor_to_pil(x) for x in rae_decode_latents(rae, ao_z16, batch_size=5)]

        make_strip_image(
            [
                ("GT Frame", gt_row),
                ("RAE(GT DINOv2)", rae_gt_imgs),
                ("RAE(Full Pred)", full_imgs),
                ("RAE(Audio-Only)", ao_imgs),
            ],
            cdir / "strip.png",
        )

        # Save decoded text transcripts
        txt_rows = []
        for t in range(min(T - 1, 16)):
            txt_rows.append(
                {
                    "time_sec": round((t + 1) * 0.5, 1),
                    "gt": rec["tick_texts"][t + 1].strip() or "<SILENCE>",
                    "full_pred": rec["full"]["texts"][t],
                    "audio_only_pred": rec["audio_only"]["texts"][t],
                }
            )
        with open(cdir / "decoded_text.json", "w") as f:
            json.dump(txt_rows, f, indent=2)
        summary_text[cid] = txt_rows[:8]

    del rae
    torch.cuda.empty_cache()

    # 2. Decode playable audio .wavs with frozen kNN-VC HiFi-GAN
    print("  Loading frozen kNN-VC HiFi-GAN for audio .wav decoding...")
    knn_vc = load_knnvc(device=device)
    for idx in chosen:
        cid = val_clips[idx]["clip_id"]
        rec = clip_preds[cid]
        cdir = out_dir / cid
        gt_af = val_clips[idx]["audio_frames"][1:].float().reshape(-1, 1024).to(device)
        full_af = rec["full"]["af"].to(device)
        vo_af = rec["vision_only"]["af"].to(device)

        for name, feats in [
            ("hifigan_gt.wav", gt_af),
            ("full_pred.wav", full_af),
            ("vision_only_pred.wav", vo_af),
        ]:
            wav_out = knn_vc.vocode(feats.unsqueeze(0)).squeeze().float().cpu().numpy()
            # Gentle peak normalization for safe playback
            pk = float(np.max(np.abs(wav_out)))
            if pk > 1.0:
                wav_out = wav_out / pk * 0.95
            sf.write(cdir / name, wav_out, 16000)

    del knn_vc
    torch.cuda.empty_cache()
    with open(out_dir / "summary_text.json", "w") as f:
        json.dump(summary_text, f, indent=2)
    print(f"Saved real decoded samples for {len(chosen)} clips -> {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", type=str, default="data/features_v2")
    parser.add_argument("--val_mp4_dir", type=str, default="data/val_clips_v2")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--out_dir", type=str, default="results/v2")
    parser.add_argument("--decode_dir", type=str, default="results/decoded_samples")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--decode_run", type=str, default="v2_det_dropout")
    parser.add_argument("--pool_size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, val_clips, stats = load_v2_dataset(args.features_dir)
    g16_val = torch.load(Path(args.features_dir) / "rae_grid16_val.pt", weights_only=False)
    val_ds = MimirV2Dataset(val_clips, stats, max_ticks=24)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_v2, num_workers=0)

    report = {
        "pool_size": args.pool_size,
        "random_chance": {"R@1": 1 / args.pool_size, "R@5": 5 / args.pool_size, "R@10": 10 / args.pool_size},
        "copy_prev_baseline": evaluate_copy_prev_v2(val_loader, args.pool_size),
        "runs": {},
    }
    cb = report["copy_prev_baseline"]
    print("=== Copy-Previous Baseline (v2) ===")
    print(f"  All-Ticks V R@1/5/10={cb['V']['R@1']:.3f}/{cb['V']['R@5']:.3f}/{cb['V']['R@10']:.3f} | HM-V={cb['V_high_motion']['R@5']:.3f} (n={cb['V_high_motion']['n_hm']}) | A={cb['A']['R@5']:.3f} | W={cb['W']['R@5']:.3f}")

    for rn in args.runs:
        cp = ckpt_dir / f"{rn}_best.pt"
        if not cp.exists():
            continue
        ck = torch.load(cp, map_location=device, weights_only=False)
        model = MimirV2Model(MimirV2Config(**ck["cfg"])).to(device).eval()
        model.load_state_dict(ck["model_state"])
        print(f"\n=== Evaluating {rn} (head={model.cfg.head_type}, best_ep={ck['epoch']}) ===")
        re_entry = {"head_type": model.cfg.head_type, "best_epoch": ck["epoch"], "modes": {}}
        for mode in ["full", "audio_only", "vision_only", "text_only"]:
            r = eval_model_full(model, val_loader, device, mode, args.pool_size)
            re_entry["modes"][mode] = r
            print(
                f"  [{mode:11s}] V={r['V']['R@5']:.3f} (HM-V={r['V_high_motion']['R@5']:.3f}) | "
                f"A={r['A']['R@5']:.3f} | W={r['W']['R@5']:.3f} | norm={r['V']['norm_ratio']:.2f}/{r['A']['norm_ratio']:.2f}/{r['W']['norm_ratio']:.2f}"
            )
        if model.cfg.head_type == "flow":
            rk = eval_model_full(model, val_loader, device, "full", args.pool_size, flow_samples=8)
            re_entry["flow_k8_full"] = rk
            print(
                f"  [flow K=8   ] V={rk['V']['R@5']:.3f} (HM-V={rk['V_high_motion']['R@5']:.3f}, div={rk['V'].get('sample_diversity',0):.3f}) | "
                f"A={rk['A']['R@5']:.3f} (div={rk['A'].get('sample_diversity',0):.3f}) | W={rk['W']['R@5']:.3f} (div={rk['W'].get('sample_diversity',0):.3f})"
            )
        report["runs"][rn] = re_entry

    with open(out_dir / "eval_report_v2.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_dir / 'eval_report_v2.json'}")

    # Run real frozen decoder generation on `decode_run`
    dcp = ckpt_dir / f"{args.decode_run}_best.pt"
    ucp = ckpt_dir / "v2_upsampler_4to16.pt"
    if dcp.exists() and ucp.exists():
        ck = torch.load(dcp, map_location=device, weights_only=False)
        model = MimirV2Model(MimirV2Config(**ck["cfg"])).to(device).eval()
        model.load_state_dict(ck["model_state"])
        ups = Grid4To16Upsampler(channels=768, hidden=512).to(device).eval()
        ups.load_state_dict(torch.load(ucp, map_location=device, weights_only=False))
        generate_decoded_samples(
            model, ups, val_clips, g16_val, stats, Path(args.val_mp4_dir), Path(args.decode_dir), device, num_clips=5
        )


if __name__ == "__main__":
    main()
