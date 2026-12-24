"""Render crisp, dark-mode, 1x real-time split-screen .mp4 demos (with original audio via PyAV)
plus summary contact sheets (prosody_preview.png, proactive_preview.png) and benchmark chart.
"""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import get_token, hf_hub_url
from PIL import Image, ImageDraw, ImageFont


EMO_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
EMO_COLORS = [(239, 83, 80), (156, 204, 101), (171, 71, 188), (255, 202, 40), (144, 164, 174), (66, 165, 245)]


def _font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def decode_clip_frames_and_audio(src_path: Path, fps: int = 12, start_sec: float = 0.0, dur_sec: float = 3.0):
    c = av.open(str(src_path))
    has_a = len(c.streams.audio) > 0
    if start_sec > 0.5:
        try:
            c.seek(int(start_sec * av.time_base), any_frame=False, backward=True)
        except Exception:
            pass
    n_frames = int(round(dur_sec * fps))
    target_ts = [start_sec + i / fps for i in range(n_frames)]
    frames = [None] * n_frames
    audio_samples = []
    sr = 16000
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sr) if has_a else None
    streams = [c.streams.video[0]] + ([c.streams.audio[0]] if has_a else [])
    nxt = 0
    last_im = None
    for pkt in c.demux(*streams):
        if pkt.stream.type == "video" and nxt < n_frames:
            for fr in pkt.decode():
                if fr.time is None:
                    continue
                ft = float(fr.time)
                if ft < start_sec - 0.1:
                    continue
                im = fr.to_image().convert("RGB")
                last_im = im
                while nxt < n_frames and ft >= target_ts[nxt] - 0.04:
                    frames[nxt] = im
                    nxt += 1
        elif pkt.stream.type == "audio" and resampler is not None:
            for fr in pkt.decode():
                if fr.time is None:
                    continue
                ft = float(fr.time)
                if ft + 0.5 < start_sec:
                    continue
                if ft > start_sec + dur_sec + 0.1:
                    break
                for r in resampler.resample(fr):
                    arr = r.to_ndarray()
                    audio_samples.append((arr[0] if arr.ndim == 2 else arr).astype(np.float32))
    c.close()
    cur = next((f for f in frames if f is not None), last_im)
    for i in range(n_frames):
        if frames[i] is None:
            frames[i] = cur
        else:
            cur = frames[i]
    wav = np.concatenate(audio_samples, axis=0)[: int(round(dur_sec * sr))] if audio_samples else None
    return frames, wav, sr


def write_mp4_with_audio(pil_frames: List[Image.Image], wav: Optional[np.ndarray], sr: int, fps: int, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = pil_frames[0].size
    c = av.open(str(out_path), mode="w")
    vs = c.add_stream("libx264", rate=fps)
    vs.width = W
    vs.height = H
    vs.pix_fmt = "yuv420p"
    vs.options = {"crf": "23", "preset": "fast"}

    astream = None
    if wav is not None and len(wav) > 0:
        astream = c.add_stream("aac", rate=sr)
        astream.layout = "mono"

    for im in pil_frames:
        fr = av.VideoFrame.from_image(im)
        for pkt in vs.encode(fr):
            c.mux(pkt)
    for pkt in vs.encode():
        c.mux(pkt)

    if astream is not None and wav is not None:
        chunk = 1024
        for i in range(0, len(wav), chunk):
            seg = wav[i : i + chunk]
            if len(seg) < chunk:
                seg = np.pad(seg, (0, chunk - len(seg)))
            afr = av.AudioFrame.from_ndarray(seg.reshape(1, -1).astype(np.float32), format="fltp", layout="mono")
            afr.sample_rate = sr
            for pkt in astream.encode(afr):
                c.mux(pkt)
        for pkt in astream.encode():
            c.mux(pkt)
    c.close()


def render_prosody_demos(lat_ms: float, demo_dir: Path, out_root: Path):
    tel = json.load(open(out_root / "telemetry/prosody_telemetry.json"))
    f_title = _font(22)
    f_med = _font(17)
    f_sm = _font(14)
    f_big = _font(20)

    chosen_emos = [k for k in ("ANG", "HAP", "SAD", "FEA", "NEU") if k in tel][:3]
    preview_tiles = []

    for di, ek in enumerate(chosen_emos, start=1):
        rec = tel[ek]
        src = Path(rec["video_path"])
        dur = rec["num_ticks"] * 0.5
        fps = 12
        frames, wav, sr = decode_clip_frames_and_audio(src, fps=fps, start_sec=0.0, dur_sec=dur)
        m_probs = np.array(rec["mimir_probs"])
        w_probs = np.array(rec["text_only_probs"])
        T = rec["num_ticks"]

        rendered = []
        for fi, vfr in enumerate(frames):
            t_sec = fi / fps
            tick = min(T - 1, int(t_sec // 0.5))
            mp = m_probs[tick]
            wp = w_probs[tick]

            W, H = 960, 480
            canvas = Image.new("RGB", (W, H), (14, 16, 22))
            draw = ImageDraw.Draw(canvas)

            # Left panel: video frame
            vw, vh = 460, 345
            v_im = vfr.resize((vw, vh), Image.Resampling.BILINEAR)
            canvas.paste(v_im, (20, 62))
            draw.rounded_rectangle([20, 16, 130, 48], radius=6, fill=(27, 158, 119))
            draw.text((34, 22), "1x LIVE", font=f_med, fill=(255, 255, 255))
            draw.text((146, 22), f"CREMA-D | GT: {rec['gt_emo'].upper()}", font=f_med, fill=(235, 238, 245))
            # Live subtitle bar
            draw.rounded_rectangle([20, 418, 480, 464], radius=6, fill=(26, 30, 40))
            draw.text((32, 431), f"\"{rec['sentence']}\"", font=f_sm, fill=(240, 240, 210))

            # Right panel: live emotion probability bars (Mimir V+A+W vs Text-Only W)
            rx = 505
            draw.text((rx, 18), f"Mimir 58M (V+A+W) vs. Text-Only (W)", font=f_med, fill=(240, 243, 250))
            draw.text((rx, 44), f"t = {t_sec:4.1f}s | Latency: {lat_ms:.1f} ms / 500ms tick", font=f_sm, fill=(140, 220, 185))

            y0 = 86
            row_h = 56
            bar_max = 260
            for ei, ename in enumerate(EMO_NAMES):
                yy = y0 + ei * row_h
                is_gt = ei == rec["gt_idx"]
                lbl_col = (255, 230, 120) if is_gt else (200, 206, 218)
                draw.text((rx, yy + 4), f"{ename}{'*' if is_gt else ''}", font=f_sm, fill=lbl_col)
                # Mimir V+A+W bar (top)
                bw_m = int(mp[ei] * bar_max)
                draw.rectangle([rx + 85, yy, rx + 85 + bar_max, yy + 16], fill=(32, 37, 48))
                draw.rectangle([rx + 85, yy, rx + 85 + bw_m, yy + 16], fill=EMO_COLORS[ei])
                draw.text((rx + 85 + bar_max + 8, yy), f"M {mp[ei]*100:4.1f}%", font=f_sm, fill=(235, 238, 245))
                # Text-only W bar (bottom thin)
                bw_w = int(wp[ei] * bar_max)
                draw.rectangle([rx + 85, yy + 20, rx + 85 + bar_max, yy + 30], fill=(26, 29, 38))
                draw.rectangle([rx + 85, yy + 20, rx + 85 + bw_w, yy + 30], fill=(110, 118, 134))
                draw.text((rx + 85 + bar_max + 8, yy + 18), f"W {wp[ei]*100:4.1f}%", font=f_sm, fill=(150, 158, 172))

            top_m = int(np.argmax(mp))
            badge_col = (27, 158, 119) if top_m == rec["gt_idx"] else (217, 95, 2)
            draw.rounded_rectangle([rx, 424, 940, 464], radius=6, fill=badge_col)
            draw.text((rx + 14, 434), f"PRED: {EMO_NAMES[top_m].upper()} ({mp[top_m]*100:.1f}%)   |   * = Ground Truth", font=f_sm, fill=(255, 255, 255))
            rendered.append(canvas)

        out_mp4 = demo_dir / f"demo_prosody_{di}.mp4"
        write_mp4_with_audio(rendered, wav, sr, fps, out_mp4)
        print(f"  Rendered {out_mp4} ({len(rendered)} frames, {dur:.1f}s)")
        # Pick 75%-mark frame for contact sheet
        preview_tiles.append(rendered[int(len(rendered) * 0.72)])

    # Contact sheet
    if preview_tiles:
        sh = Image.new("RGB", (960, 480 * len(preview_tiles)), (14, 16, 22))
        for i, im in enumerate(preview_tiles):
            sh.paste(im, (0, i * 480))
        sh.save(out_root / "prosody_preview.png")
        print(f"  Saved contact sheet -> {out_root / 'prosody_preview.png'}")


def render_proactive_demos(lat_ms: float, demo_dir: Path, out_root: Path):
    tel = json.load(open(out_root / "telemetry/proactive_telemetry.json"))
    raw_dir = out_root / "demo_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tok = get_token()
    headers = {"User-Agent": "mimir-v7/0.1"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    f_med = _font(17)
    f_sm = _font(14)
    f_big = _font(21)
    preview_tiles = []

    for di, rec in enumerate(tel[:3], start=1):
        vid = rec["video_id"]
        wi = int(rec["clip_id"].split("_w")[1])
        # Fetch full Qualcomm video temporarily, decode window, then DELETE immediately
        repo = "qualcomm/qualcomm-interactive-cooking-dataset-ego-mistake-corrections"
        url = hf_hub_url(repo, f"videos/{vid}.MP4", repo_type="dataset")
        tmp_mp4 = raw_dir / f"tmp_{vid}.MP4"
        if not tmp_mp4.exists():
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as r:
                tmp_mp4.write_bytes(r.read())

        c = av.open(str(tmp_mp4))
        total_dur = c.duration / av.time_base if c.duration else 60.0
        c.close()
        win_sec = 32.0
        n_wins = min(4, max(1, int(total_dur // win_sec)))
        starts = np.linspace(0.0, max(0.0, total_dur - win_sec), num=n_wins).tolist()
        st_sec = starts[min(wi, len(starts) - 1)]

        # Slice a crisp 14s window centered around the first clear feedback onset!
        onset_t = rec["onsets"][0] if rec["onsets"] else rec["num_ticks"] // 2
        clip_t0 = max(0, onset_t - 12)  # 6s before onset
        clip_t1 = min(rec["num_ticks"], clip_t0 + 28)  # 14s total
        fps = 8
        frames, _, _ = decode_clip_frames_and_audio(tmp_mp4, fps=fps, start_sec=st_sec + clip_t0 * 0.5, dur_sec=(clip_t1 - clip_t0) * 0.5)
        tmp_mp4.unlink(missing_ok=True)  # Delete large 90MB raw video immediately!

        pm = np.array(rec["mimir_probs"])
        pr = np.array(rec["raw_probs"])
        fb = np.array(rec["gt_feedback"])
        rendered = []
        best_frame = None

        for fi, vfr in enumerate(frames):
            t_local = fi / fps
            tick = min(clip_t1 - 1, clip_t0 + int(t_local // 0.5))
            prob_m = float(pm[tick])
            prob_r = float(pr[tick])
            intervene = prob_m >= 0.5

            W, H = 960, 480
            canvas = Image.new("RGB", (W, H), (14, 16, 22))
            draw = ImageDraw.Draw(canvas)

            # Left: cooking video frame
            vw, vh = 460, 345
            canvas.paste(vfr.resize((vw, vh), Image.Resampling.BILINEAR), (20, 62))
            draw.rounded_rectangle([20, 16, 130, 48], radius=6, fill=(27, 158, 119))
            draw.text((34, 22), "1x LIVE", font=f_med, fill=(255, 255, 255))
            draw.text((144, 22), f"Qualcomm Ego | {rec['clip_id']}", font=f_med, fill=(235, 238, 245))
            sub = rec["tick_texts"][tick] if tick < len(rec["tick_texts"]) and rec["tick_texts"][tick].strip() else "(watching silently...)"
            draw.rounded_rectangle([20, 418, 480, 464], radius=6, fill=(26, 30, 40))
            draw.text((30, 431), sub[:54], font=f_sm, fill=(230, 235, 245))

            # Right: scrolling probability curve (Mimir vs Raw Static) + GT Feedback markers
            rx, ry, rw, rh = 510, 96, 420, 230
            draw.text((rx, 18), "Proactive Intervention (t -> +1.0..+2.0s)", font=f_med, fill=(240, 243, 250))
            draw.text((rx, 44), f"Mimir {rec['mimir_model']} vs Raw Static | {lat_ms:.1f} ms/tick", font=f_sm, fill=(140, 220, 185))
            draw.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=6, fill=(24, 28, 38), outline=(55, 62, 78))
            # Threshold line y=0.5
            y50 = ry + rh // 2
            draw.line([(rx, y50), (rx + rw, y50)], fill=(120, 125, 140), width=1)
            draw.text((rx + 6, y50 - 17), "p=0.50 trigger", font=f_sm, fill=(150, 155, 170))

            n_span = max(clip_t1 - clip_t0 - 1, 1)
            # Highlight GT feedback windows in soft red
            for tt in range(clip_t0, clip_t1):
                if fb[tt] == 1:
                    xx = rx + int((tt - clip_t0) / n_span * rw)
                    draw.rectangle([xx, ry + 2, xx + max(6, rw // n_span), ry + rh - 2], fill=(68, 28, 34))
            # Plot curves up to current tick
            pts_m, pts_r = [], []
            for tt in range(clip_t0, tick + 1):
                xx = rx + int((tt - clip_t0) / n_span * rw)
                ym = ry + rh - int(pm[tt] * (rh - 16)) - 8
                yr = ry + rh - int(pr[tt] * (rh - 16)) - 8
                pts_m.append((xx, ym))
                pts_r.append((xx, yr))
            if len(pts_r) >= 2:
                draw.line(pts_r, fill=(160, 168, 182), width=2)
            if len(pts_m) >= 2:
                draw.line(pts_m, fill=(45, 212, 165), width=4)
            draw.ellipse([pts_m[-1][0] - 5, pts_m[-1][1] - 5, pts_m[-1][0] + 5, pts_m[-1][1] + 5], fill=(255, 255, 255))

            # Legend
            draw.text((rx, ry + rh + 10), "— Mimir 58M   — Raw Static   ■ GT Feedback", font=f_sm, fill=(210, 215, 228))

            # Live Status Badge
            if intervene:
                bcol = (230, 81, 0)
                btxt = f"⚡ INTERVENE NOW!  (p={prob_m:.2f})"
            else:
                bcol = (38, 46, 62)
                btxt = f"WAIT / OBSERVING   (p={prob_m:.2f})"
            draw.rounded_rectangle([rx, 408, rx + rw, 464], radius=8, fill=bcol)
            draw.text((rx + 28, 424), btxt, font=f_big, fill=(255, 255, 255))

            rendered.append(canvas)
            if tick == onset_t and best_frame is None:
                best_frame = canvas

        out_mp4 = demo_dir / f"demo_proactive_{di}.mp4"
        write_mp4_with_audio(rendered, None, 16000, fps, out_mp4)
        print(f"  Rendered {out_mp4} ({len(rendered)} frames)")
        preview_tiles.append(best_frame if best_frame is not None else rendered[len(rendered) // 2])

    if preview_tiles:
        sh = Image.new("RGB", (960, 480 * len(preview_tiles)), (14, 16, 22))
        for i, im in enumerate(preview_tiles):
            sh.paste(im, (0, i * 480))
        sh.save(out_root / "proactive_preview.png")
        print(f"  Saved contact sheet -> {out_root / 'proactive_preview.png'}")


def plot_v7_benchmark(ev: dict, out_root: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Left: CREMA-D 6-class Prosodic Emotion (MLP)
    cp = ev["cremad_prosody"]
    names = ["Text-Only\n(W)", "Vision-Only\n(V)", "Audio-Only\n(A)", "Static\n[V,A,W]", "Mimir 58M\nFlow", "Mimir 58M\nDet MSE", "Mimir 58M\nRVQ-CE"]
    vals = [
        cp["baselines"]["Text_Only_W"]["mlp"]["acc"] * 100,
        cp["baselines"]["Vision_Only_V"]["mlp"]["acc"] * 100,
        cp["baselines"]["Audio_Only_A"]["mlp"]["acc"] * 100,
        cp["baselines"]["Static_Concat_VAW"]["mlp"]["acc"] * 100,
        cp["mimir"]["v5_medium"]["mlp"]["acc"] * 100,
        cp["mimir"]["v6_det_mse"]["mlp"]["acc"] * 100,
        cp["mimir"]["v6_rvq_ce"]["mlp"]["acc"] * 100,
    ]
    cols = ["#bdbdbd", "#6baed6", "#fd8d3c", "#525252", "#1b9e77", "#d95f02", "#7570b3"]
    x = np.arange(len(names))
    axes[0].bar(x, vals, 0.62, color=cols)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=8.5)
    axes[0].axhline(100.0 / 6.0, color="#444", ls="--", lw=1.1, label="Chance (16.7%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=8, fontweight="bold")
    axes[0].set_ylabel("Speaker-Disjoint Accuracy (%)")
    axes[0].set_title("CREMA-D Prosodic Emotion (6-Class)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8)

    # Right: Qualcomm Proactive Intervention AUROC
    qp = ev["qualcomm_proactive"]
    p_names = ["Raw Static\n[DINOv2, RoBERTa]", "Mimir 58M\nFlow", "Mimir 58M\nDet MSE", "Mimir 58M\nRVQ-CE"]
    p_auroc = [
        qp["raw_static"]["auroc"] * 100,
        qp["mimir"]["v5_medium"]["auroc"] * 100,
        qp["mimir"]["v6_det_mse"]["auroc"] * 100,
        qp["mimir"]["v6_rvq_ce"]["auroc"] * 100,
    ]
    xp = np.arange(len(p_names))
    axes[1].bar(xp, p_auroc, 0.56, color=["#666666", "#1b9e77", "#d95f02", "#7570b3"])
    for i, v in enumerate(p_auroc):
        axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    axes[1].axhline(50.0, color="#444", ls="--", lw=1.1, label="Chance (50%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_xticks(xp); axes[1].set_xticklabels(p_names, fontsize=8.5, fontweight="bold")
    axes[1].set_ylabel("AUROC (%)")
    axes[1].set_title("Qualcomm Proactive Intervention (+1.0..+2.0s)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=8)

    fig.suptitle(f"Mimir v7: Prosodic Emotion & Proactive Intervention (RTX 3060: {ev['latency_rtx3060']['ms_per_20tick_forward']} ms / 0.5s tick)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_root / "prosody_proactive_bench_v7.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_root / 'prosody_proactive_bench_v7.png'}")


def main():
    out_root = Path("results/v7")
    demo_dir = out_root / "demos"
    ev = json.load(open(out_root / "eval_v7.json"))
    lat_ms = ev["latency_rtx3060"]["ms_per_20tick_forward"]
    plot_v7_benchmark(ev, out_root)
    render_prosody_demos(lat_ms, demo_dir, out_root)
    render_proactive_demos(lat_ms, demo_dir, out_root)
    print("ALL v7 demos & previews rendered!")


if __name__ == "__main__":
    main()
