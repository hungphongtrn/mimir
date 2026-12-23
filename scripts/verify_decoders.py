"""Step 1 of Mimir v2: Verify frozen off-the-shelf RAE (image) and kNN-VC HiFi-GAN (audio) decoders
on a single validation clip (data/val_clips/clip_0001.mp4).

Prints exact latent shapes, statistics, VRAM usage, and saves round-trip reconstructions
to results/decoder_check/.
"""

from __future__ import annotations

import time
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import torch
from diffusers import AutoencoderRAE
from PIL import Image


def load_sample_frame_and_audio(mp4_path: str, sr: int = 16000, max_sec: float = 4.0):
    c = av.open(mp4_path)
    img = None
    for frame in c.decode(video=0):
        if frame.time is not None and frame.time >= 1.5:
            img = frame.to_image().convert("RGB")
            break
    if img is None:
        c.seek(0)
        img = next(c.decode(video=0)).to_image().convert("RGB")

    resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
    chunks = []
    for frame in c.decode(audio=0):
        if frame.time is not None and frame.time > max_sec:
            break
        for r in resampler.resample(frame):
            arr = r.to_ndarray()
            if arr.ndim == 2:
                arr = arr[0]
            chunks.append(arr.astype(np.float32))
    c.close()
    wav = np.concatenate(chunks, axis=0)[: int(sr * max_sec)]
    return img, wav


def load_rae_safe(device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> AutoencoderRAE:
    """Load AutoencoderRAE cleanly across transformers 5.x DINOv2 key renaming."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    repo = "nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08"
    cfg_path = hf_hub_download(repo, "config.json")
    sd_path = hf_hub_download(repo, "diffusion_pytorch_model.safetensors")

    import json
    with open(cfg_path) as f:
        cfg = json.load(f)
    rae = AutoencoderRAE.from_config(cfg)
    raw_sd = load_file(sd_path)
    mapped_sd = {}
    for k, v in raw_sd.items():
        nk = k
        if nk.startswith("encoder.encoder.layer."):
            nk = nk.replace(".attention.attention.query.", ".attention.q_proj.")
            nk = nk.replace(".attention.attention.key.", ".attention.k_proj.")
            nk = nk.replace(".attention.attention.value.", ".attention.v_proj.")
            nk = nk.replace(".attention.output.dense.", ".attention.o_proj.")
        mapped_sd[nk] = v
    missing, unexpected = rae.load_state_dict(mapped_sd, strict=False)
    print(f"  RAE load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("   missing sample:", missing[:5])
    if unexpected:
        print("   unexpected sample:", unexpected[:5])
    return rae.to(device=device, dtype=dtype).eval()


def test_rae(img: Image.Image, out_dir: Path):
    print("\n=== Testing AutoencoderRAE (nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08) ===")
    t0 = time.time()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    rae = load_rae_safe(device="cuda", dtype=torch.bfloat16)
    print(f"Loaded RAE in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Center crop and resize to 256x256
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img_sq = img.crop((left, top, left + side, top + side)).resize((256, 256), Image.Resampling.BICUBIC)
    img_sq.save(out_dir / "gt_frame.png")

    arr = np.asarray(img_sq, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to("cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        # Check encode normalization expectation: diffusers VAEs usually expect [-1,1] or [0,1]
        enc_out = rae.encode(x)
        z = enc_out.latents if hasattr(enc_out, "latents") else enc_out[0]
        print(f"  encode([0,1]) -> z shape={tuple(z.shape)} dtype={z.dtype} mean={z.float().mean():.4f} std={z.float().std():.4f} min={z.float().min():.3f} max={z.float().max():.3f}")
        dec = rae.decode(z).sample
        dec_img = dec[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        Image.fromarray((dec_img * 255).astype(np.uint8)).save(out_dir / "rae_recon_01.png")

        # Also check [-1,1] input range
        x_m11 = x * 2.0 - 1.0
        enc2 = rae.encode(x_m11)
        z2 = enc2.latents if hasattr(enc2, "latents") else enc2[0]
        dec2 = rae.decode(z2).sample
        print(f"  decode range [0,1] in -> [{dec.float().min():.3f}, {dec.float().max():.3f}]")
        print(f"  decode range [-1,1] in -> [{dec2.float().min():.3f}, {dec2.float().max():.3f}]")
        dec2_img = ((dec2[0].float().clamp(-1, 1) + 1.0) / 2.0).permute(1, 2, 0).cpu().numpy()
        Image.fromarray((dec2_img * 255).astype(np.uint8)).save(out_dir / "rae_recon_m11.png")

    print(f"  Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    del rae
    torch.cuda.empty_cache()


def test_knnvc(wav: np.ndarray, out_dir: Path, sr: int = 16000):
    print("\n=== Testing kNN-VC HiFi-GAN (bshall/knn-vc) ===")
    t0 = time.time()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    sf.write(out_dir / "gt_audio.wav", wav, sr)
    knn_vc = torch.hub.load(
        "bshall/knn-vc", "knn_vc", prematched=True, pretrained=True, device="cuda"
    )
    print(f"Loaded kNN-VC in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    wav_t = torch.from_numpy(wav).to("cuda")
    with torch.inference_mode():
        # Extract WavLM-large layer-6 features (50 Hz, 1024-d)
        feats = knn_vc.get_features(wav_t, output_layer=6)
        print(f"  WavLM-large layer-6 feats: shape={tuple(feats.shape)} dtype={feats.dtype} mean={feats.float().mean():.4f} std={feats.float().std():.4f}")
        # Vocode directly through HiFi-GAN (no matching, pure reconstruction!)
        out_wav = knn_vc.vocode(feats.unsqueeze(0)).squeeze()
        print(f"  Vocoded wav: shape={tuple(out_wav.shape)} dur={out_wav.shape[0]/sr:.2f}s peak={out_wav.abs().max():.3f}")
        sf.write(out_dir / "hifigan_recon.wav", out_wav.float().cpu().numpy(), sr)

    print(f"  Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    del knn_vc
    torch.cuda.empty_cache()


def main():
    out_dir = Path("results/decoder_check")
    out_dir.mkdir(parents=True, exist_ok=True)
    img, wav = load_sample_frame_and_audio("data/val_clips/clip_0001.mp4")
    test_rae(img, out_dir)
    test_knnvc(wav, out_dir)
    print("\nDecoder verification complete! Files saved in", out_dir)


if __name__ == "__main__":
    main()
