"""Frozen off-the-shelf decoders for Mimir v2.

1. Vision: nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08 (diffusers.AutoencoderRAE)
   - Input pixels: [0, 1] RGB, 256x256
   - Latent shape: [B, 768, 16, 16]
   - Output pixels: [0, 1] RGB, 256x256
   - Note: includes 4-line key remap for transformers 5.x DINOv2 attention naming.

2. Audio: bshall/knn-vc HiFi-GAN vocoder + WavLM-large layer-6
   - Audio sample rate: 16 kHz mono
   - Latent shape: [B, T_frames, 1024] at 50 Hz (25 frames per 0.5s tick)
"""

from __future__ import annotations

import json
from typing import Tuple

import torch
from diffusers import AutoencoderRAE
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


RAE_REPO_ID = "nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08"


def load_rae(
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> AutoencoderRAE:
    """Load frozen AutoencoderRAE cleanly under transformers 5.x."""
    cfg_path = hf_hub_download(RAE_REPO_ID, "config.json")
    sd_path = hf_hub_download(RAE_REPO_ID, "diffusion_pytorch_model.safetensors")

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
    rae.load_state_dict(mapped_sd, strict=False)
    rae = rae.to(device=device, dtype=dtype).eval()
    for p in rae.parameters():
        p.requires_grad_(False)
    return rae


def load_knnvc(device: str | torch.device = "cuda"):
    """Load frozen bshall/knn-vc (WavLM-Large layer-6 + prematched HiFi-GAN)."""
    knn_vc = torch.hub.load(
        "bshall/knn-vc",
        "knn_vc",
        prematched=True,
        pretrained=True,
        device=str(device),
        trust_repo=True,
    )
    return knn_vc


@torch.inference_mode()
def rae_decode_latents(
    rae: AutoencoderRAE, latents: torch.Tensor, batch_size: int = 8
) -> torch.Tensor:
    """Decode [N, 768, 16, 16] latents -> [N, 3, 256, 256] float32 in [0, 1]."""
    dev = next(rae.parameters()).device
    dt = next(rae.parameters()).dtype
    outs = []
    for i in range(0, latents.shape[0], batch_size):
        z = latents[i : i + batch_size].to(device=dev, dtype=dt)
        img = rae.decode(z).sample.float().clamp(0.0, 1.0).cpu()
        outs.append(img)
    return torch.cat(outs, dim=0)
