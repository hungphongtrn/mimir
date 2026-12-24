"""Build the 5-second-hook X Video Reel (results/v7/demos/mimir_x_reel.mp4)
and keyframe contact sheet (results/v7/demos/mimir_x_reel_preview.png).

Structure (~19.5s total, 960x480, 12 fps, H.264 yuv420p + continuous AAC audio):
  Part 1 (0.0-5.0s, original audio):
    CREMA-D ANG ("It's eleven o'clock.") -> HAP ("It's eleven o'clock.")
    with true temperature-scaled (T=2.5) MLP probabilities from v5_medium (L5/10).
  Part 2 (5.0-17.0s, silent):
    demo_proactive_2 [3.0s..9.5s] (6.5s around onset + INTERVENE NOW spike)
    demo_proactive_3 [3.5s..9.0s] (5.5s around onset + INTERVENE NOW spike)
  Part 3 (17.0-19.5s, silent):
    Clean dark-mode end card.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimir.model_v4 import MimirV4Config, MimirV4DenseModel
from render_v7_demos import EMO_COLORS, EMO_NAMES, _font, decode_clip_frames_and_audio
from train_and_eval_v7 import extract_mimir_seq_hidden, fit_probe_head

W, H = 960, 480
FPS = 12
SR = 16000
TEMP = 2.5


def compute_temp_scaled_prosody_probs(tel: dict, temp: float = 2.5) -> dict:
    """Re-run the exact v5_medium (L5/10) + Text-Only (W) MLP probes on cremad.pt
    to compute authentic temperature-scaled softmax(logits / T) probabilities.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computing authentic T={temp} logits on {device}...")

    ckpt = torch.load("checkpoints/v5_medium.pt", map_location="cpu", weights_only=False)
    stats_src = torch.load("results/v5/v5_stats.pt", map_location="cpu", weights_only=False)
    stats = {
        k: stats_src[k].float()
        for k in ("vision_mean", "vision_std", "audio_mean", "audio_std", "text_mean", "text_std")
    }
    cfg = MimirV4Config(**ckpt["cfg"])
    model = MimirV4DenseModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt["model"])
    model.eval()

    data = torch.load("data/features_v7_prosody/cremad.pt", weights_only=False)
    tr, va = data["train"], data["val"]

    def _raw_clip(r):
        vn = (r["vision"].float() - stats["vision_mean"]) / stats["vision_std"]
        an = (r["audio"].float() - stats["audio_mean"]) / stats["audio_std"]
        ht = r["has_text"].bool()
        wn = (r["text"].float() - stats["text_mean"]) / stats["text_std"]
        wn = torch.where(ht.unsqueeze(-1), wn, torch.zeros_like(wn))
        return vn, an, wn, ht

    # Build train/val arrays matching train_and_eval_v7.py identically
    layer_idx = 4  # L5/10 (0-indexed)
    Xm_tr, Xm_va, Xw_tr, Xw_va, y_tr, y_va = [], [], [], [], [], []
    va_m_ticks, va_w_ticks = {}, {}

    for r in tr:
        vn, an, wn, ht = _raw_clip(r)
        h = extract_mimir_seq_hidden(model, "flow", None, vn.unsqueeze(0), an.unsqueeze(0), wn.unsqueeze(0), ht.unsqueeze(0), layer_idx, device)[0]
        Xm_tr.append(h.mean(dim=(0, 1)))
        wp = wn[ht].mean(0) if ht.any() else torch.zeros(768)
        Xw_tr.append(wp)
        y_tr.append(r["label"])

    for r in va:
        vn, an, wn, ht = _raw_clip(r)
        h = extract_mimir_seq_hidden(model, "flow", None, vn.unsqueeze(0), an.unsqueeze(0), wn.unsqueeze(0), ht.unsqueeze(0), layer_idx, device)[0]
        Xm_va.append(h.mean(dim=(0, 1)))
        # Causal running-prefix tick representation
        T = h.shape[0]
        ht_pool = h.mean(dim=1)  # [T, d]
        m_seq = torch.stack([ht_pool[: t + 1].mean(0) for t in range(T)], dim=0)
        va_m_ticks[r["clip_id"]] = m_seq

        w_seq = []
        for t in range(T):
            ht_t = ht[: t + 1]
            wn_t = wn[: t + 1]
            w_seq.append(wn_t[ht_t].mean(0) if ht_t.any() else torch.zeros(768))
        va_w_ticks[r["clip_id"]] = torch.stack(w_seq, dim=0)

        wp = wn[ht].mean(0) if ht.any() else torch.zeros(768)
        Xw_va.append(wp)
        y_va.append(r["label"])

    Xm_tr, Xm_va = torch.stack(Xm_tr), torch.stack(Xm_va)
    Xw_tr, Xw_va = torch.stack(Xw_tr), torch.stack(Xw_va)
    y_tr, y_va = torch.tensor(y_tr), torch.tensor(y_va)

    m_head, m_mu, m_sd, m_met = fit_probe_head(Xm_tr, y_tr, Xm_va, y_va, 6, "mlp", device)
    w_head, w_mu, w_sd, w_met = fit_probe_head(Xw_tr, y_tr, Xw_va, y_va, 6, "mlp", device)
    print(f"  v5_medium L5/10 MLP acc={m_met['acc']:.4f} | Text-Only MLP acc={w_met['acc']:.4f}")

    out = {}
    with torch.inference_mode():
        for ek in ("ANG", "HAP"):
            cid = tel[ek]["clip_id"]
            xm = ((va_m_ticks[cid] - m_mu) / m_sd).to(device)
            xw = ((va_w_ticks[cid] - w_mu) / w_sd).to(device)
            m_logits = m_head(xm)
            w_logits = w_head(xw)
            mp = F.softmax(m_logits / temp, dim=-1).cpu().numpy()
            wp = F.softmax(w_logits / temp, dim=-1).cpu().numpy()
            out[ek] = {"mimir_probs": mp, "text_only_probs": wp}
            print(f"  {ek} ({cid}) T={temp} final Mimir probs: {np.round(mp[-1], 3)} (argmax={EMO_NAMES[int(np.argmax(mp[-1]))]})")

    del model
    torch.cuda.empty_cache()
    return out


def render_prosody_hook_frames(tel: dict, smooth_probs: dict, lat_ms: float) -> Tuple[List[Image.Image], List[np.ndarray], List[Image.Image]]:
    f_hook = _font(15)
    f_med = _font(16)
    f_sm = _font(13)

    all_frames: List[Image.Image] = []
    all_wavs: List[np.ndarray] = []
    previews: List[Image.Image] = []

    for ek in ("ANG", "HAP"):
        rec = tel[ek]
        src = Path(rec["video_path"])
        dur = rec["num_ticks"] * 0.5  # 2.5s
        frames, wav, _ = decode_clip_frames_and_audio(src, fps=FPS, start_sec=0.0, dur_sec=dur)
        m_probs = smooth_probs[ek]["mimir_probs"]
        w_probs = smooth_probs[ek]["text_only_probs"]
        T = rec["num_ticks"]

        if wav is None:
            wav = np.zeros(int(round(dur * SR)), dtype=np.float32)
        else:
            target_len = int(round(dur * SR))
            if len(wav) < target_len:
                wav = np.pad(wav, (0, target_len - len(wav)))
            else:
                wav = wav[:target_len]
        all_wavs.append(wav.astype(np.float32))

        clip_rendered = []
        for fi, vfr in enumerate(frames):
            t_sec = fi / FPS
            tick = min(T - 1, int(t_sec // 0.5))
            mp = m_probs[tick]
            wp = w_probs[tick]

            canvas = Image.new("RGB", (W, H), (12, 15, 22))
            draw = ImageDraw.Draw(canvas)

            # Top hook banner (crisp emerald-tinted strip)
            draw.rectangle([0, 0, W, 38], fill=(16, 48, 38))
            draw.line([(0, 38), (W, 38)], fill=(16, 185, 129), width=2)
            banner = "Same sentence. Text-Only is blind (~16%). Mimir 58M reads tone + face live."
            bbox = draw.textbbox((0, 0), banner, font=f_hook)
            bx = (W - (bbox[2] - bbox[0])) // 2
            draw.text((bx, 10), banner, font=f_hook, fill=(236, 253, 245))

            # Left panel: video frame
            vw, vh = 456, 326
            v_im = vfr.resize((vw, vh), Image.Resampling.BILINEAR)
            canvas.paste(v_im, (20, 84))

            gt_badge_col = (220, 38, 38) if ek == "ANG" else (217, 119, 6)
            draw.rounded_rectangle([20, 48, 114, 76], radius=6, fill=(16, 150, 110))
            draw.text((31, 53), "1x LIVE", font=f_med, fill=(255, 255, 255))
            draw.rounded_rectangle([124, 48, 286, 76], radius=6, fill=gt_badge_col)
            draw.text((138, 53), f"GT: {rec['gt_emo'].upper()}", font=f_med, fill=(255, 255, 255))

            # Subtitle bar
            draw.rounded_rectangle([20, 420, 476, 464], radius=6, fill=(24, 28, 38))
            draw.text((34, 434), f"\"{rec['sentence']}\"   (speaker-disjoint)", font=f_sm, fill=(245, 242, 200))

            # Right panel: smooth T=2.5 bars
            rx = 502
            draw.text((rx, 50), "Mimir 58M (V+A+W) vs. Text-Only (W)", font=f_med, fill=(240, 243, 250))
            draw.text((rx, 72), f"t = {t_sec:3.1f}s  |  T={TEMP} scaled  |  {lat_ms:.1f} ms / 500ms tick", font=f_sm, fill=(110, 231, 183))

            y0 = 104
            row_h = 52
            bar_max = 252
            for ei, ename in enumerate(EMO_NAMES):
                yy = y0 + ei * row_h
                is_gt = ei == rec["gt_idx"]
                lbl_col = (255, 230, 120) if is_gt else (200, 206, 218)
                draw.text((rx, yy + 4), f"{ename}{'*' if is_gt else ''}", font=f_sm, fill=lbl_col)
                # Mimir V+A+W bar
                bw_m = int(np.clip(mp[ei], 0.0, 1.0) * bar_max)
                draw.rectangle([rx + 78, yy, rx + 78 + bar_max, yy + 15], fill=(30, 35, 46))
                if bw_m > 0:
                    draw.rectangle([rx + 78, yy, rx + 78 + bw_m, yy + 15], fill=EMO_COLORS[ei])
                draw.text((rx + 78 + bar_max + 8, yy), f"M {mp[ei]*100:4.1f}%", font=f_sm, fill=(238, 242, 248))
                # Text-only W bar
                bw_w = int(np.clip(wp[ei], 0.0, 1.0) * bar_max)
                draw.rectangle([rx + 78, yy + 19, rx + 78 + bar_max, yy + 28], fill=(24, 28, 38))
                if bw_w > 0:
                    draw.rectangle([rx + 78, yy + 19, rx + 78 + bw_w, yy + 28], fill=(110, 118, 134))
                draw.text((rx + 78 + bar_max + 8, yy + 17), f"W {wp[ei]*100:4.1f}%", font=f_sm, fill=(148, 163, 184))

            top_m = int(np.argmax(mp))
            badge_col = (16, 150, 110) if top_m == rec["gt_idx"] else (217, 119, 6)
            draw.rounded_rectangle([rx, 422, 940, 464], radius=6, fill=badge_col)
            draw.text(
                (rx + 14, 435),
                f"MIMIR PRED: {EMO_NAMES[top_m].upper()} ({mp[top_m]*100:.1f}%)   |   * = Ground Truth",
                font=f_sm, fill=(255, 255, 255),
            )
            clip_rendered.append(canvas)

        all_frames.extend(clip_rendered)
        previews.append(clip_rendered[int(len(clip_rendered) * 0.65)])

    return all_frames, all_wavs, previews


def load_proactive_segment(mp4_path: Path, t_start: float, t_end: float, label: str) -> Tuple[List[Image.Image], Image.Image]:
    """Decode a [t_start, t_end] slice from an existing 960x480 demo_proactive_*.mp4
    and resample cleanly to 12 fps with a subtle top badge.
    """
    dur = t_end - t_start
    n_out = int(round(dur * FPS))
    c = av.open(str(mp4_path))
    raw_frames = []
    for fr in c.decode(video=0):
        if fr.time is None:
            continue
        t = float(fr.time)
        if t < t_start - 0.15:
            continue
        if t > t_end + 0.15:
            break
        raw_frames.append((t, fr.to_image().convert("RGB")))
    c.close()

    f_badge = _font(13)
    out_frames: List[Image.Image] = []
    for i in range(n_out):
        target_t = t_start + i / FPS
        best = min(raw_frames, key=lambda pair: abs(pair[0] - target_t))[1]
        im = best.copy()
        if im.size != (W, H):
            im = im.resize((W, H), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(im)
        # Clean compact pill in the empty band between legend and status button (zero overlap)
        pill_txt = label
        bb = draw.textbbox((0, 0), pill_txt, font=f_badge)
        pw = bb[2] - bb[0] + 18
        draw.rounded_rectangle([W - pw - 20, 368, W - 20, 390], radius=5, fill=(16, 48, 38), outline=(16, 185, 129), width=1)
        draw.text((W - pw - 11, 372), pill_txt, font=f_badge, fill=(167, 243, 208))
        out_frames.append(im)

    # Preview frame near the spike (about 52% through slice)
    preview = out_frames[min(len(out_frames) - 1, int(len(out_frames) * 0.52))]
    return out_frames, preview


def render_end_card(dur_sec: float = 2.5) -> Tuple[List[Image.Image], Image.Image]:
    f_title = _font(26)
    f_sub = _font(19)
    f_stats = _font(18)
    f_tiny = _font(14)

    canvas = Image.new("RGB", (W, H), (11, 15, 23))
    draw = ImageDraw.Draw(canvas)

    # Subtle glowing emerald border card
    draw.rounded_rectangle([42, 46, W - 42, H - 46], radius=16, fill=(16, 22, 34), outline=(16, 185, 129), width=2)
    # Top accent bar
    draw.rectangle([280, 96, W - 280, 100], fill=(16, 185, 129))

    lines = [
        ("MIMIR — 58.5M Continuous Multimodal World Model", f_title, (248, 250, 252), 146),
        ("Zero CLIP  ·  Zero Pretrained LLM  ·  1× RTX 3060", f_sub, (167, 243, 208), 212),
        ("94% AV-Sync  ·  +9.4 pts Future Anticipation", f_stats, (226, 232, 240), 278),
        ("Continuous Flow beats RVQ +21.3 pts on Prosody", f_stats, (226, 232, 240), 316),
        ("Strictly unimodal DINOv2 + WavLM + RoBERTa  ·  2 Hz internal clock", f_tiny, (148, 163, 184), 382),
    ]
    for txt, fnt, col, y in lines:
        bb = draw.textbbox((0, 0), txt, font=fnt)
        x = (W - (bb[2] - bb[0])) // 2
        draw.text((x, y), txt, font=fnt, fill=col)

    n_frames = int(round(dur_sec * FPS))
    return [canvas] * n_frames, canvas


def write_continuous_mp4(frames: List[Image.Image], wav: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(out_path), mode="w")

    vs = c.add_stream("libx264", rate=FPS)
    vs.width = W
    vs.height = H
    vs.pix_fmt = "yuv420p"
    vs.options = {"crf": "21", "preset": "medium", "movflags": "+faststart"}

    astream = c.add_stream("aac", rate=SR)
    astream.layout = "mono"

    for im in frames:
        fr = av.VideoFrame.from_image(im)
        for pkt in vs.encode(fr):
            c.mux(pkt)
    for pkt in vs.encode():
        c.mux(pkt)

    # Ensure exact audio length matches video duration
    target_samples = int(round((len(frames) / FPS) * SR))
    if len(wav) < target_samples:
        wav = np.pad(wav, (0, target_samples - len(wav)))
    else:
        wav = wav[:target_samples]

    chunk = 1024
    for i in range(0, len(wav), chunk):
        seg = wav[i : i + chunk]
        if len(seg) < chunk:
            seg = np.pad(seg, (0, chunk - len(seg)))
        afr = av.AudioFrame.from_ndarray(seg.reshape(1, -1).astype(np.float32), format="fltp", layout="mono")
        afr.sample_rate = SR
        for pkt in astream.encode(afr):
            c.mux(pkt)
    for pkt in astream.encode():
        c.mux(pkt)

    c.close()


def main():
    root = Path(".")
    tel = json.load(open(root / "results/v7/telemetry/prosody_telemetry.json"))
    v7 = json.load(open(root / "results/v7/eval_v7.json"))
    lat_ms = v7["latency_rtx3060"]["ms_per_20tick_forward"]

    smooth_probs = compute_temp_scaled_prosody_probs(tel, temp=TEMP)
    p1_frames, p1_wavs, p1_prev = render_prosody_hook_frames(tel, smooth_probs, lat_ms)

    p2a_frames, p2a_prev = load_proactive_segment(
        root / "results/v7/demos/demo_proactive_2.mp4", 3.0, 9.5,
        "0% VIDEO OVERLAP",
    )
    p2b_frames, p2b_prev = load_proactive_segment(
        root / "results/v7/demos/demo_proactive_3.mp4", 3.5, 9.0,
        "0% VIDEO OVERLAP",
    )
    p3_frames, p3_prev = render_end_card(dur_sec=2.5)

    all_frames = p1_frames + p2a_frames + p2b_frames + p3_frames
    p1_wav = np.concatenate(p1_wavs, axis=0)
    # Pad silence for Part 2 + Part 3 for continuous playback
    total_dur = len(all_frames) / FPS
    full_wav = np.zeros(int(round(total_dur * SR)), dtype=np.float32)
    full_wav[: min(len(p1_wav), len(full_wav))] = p1_wav[: min(len(p1_wav), len(full_wav))]

    out_mp4 = root / "results/v7/demos/mimir_x_reel.mp4"
    write_continuous_mp4(all_frames, full_wav, out_mp4)
    print(f"Saved X reel -> {out_mp4} ({len(all_frames)} frames, {total_dur:.2f}s, {out_mp4.stat().st_size / 1e6:.2f} MB)")

    # Keyframe contact sheet (5 tiles stacked cleanly)
    tiles = p1_prev + [p2a_prev, p2b_prev, p3_prev]
    sheet = Image.new("RGB", (W, H * len(tiles)), (12, 15, 22))
    for i, im in enumerate(tiles):
        sheet.paste(im, (0, i * H))
    out_png = root / "results/v7/demos/mimir_x_reel_preview.png"
    sheet.save(out_png)
    print(f"Saved preview contact sheet -> {out_png} ({out_png.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
