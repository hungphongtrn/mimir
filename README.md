# MIMIR: Unified Continuous Multimodal World Modeling on a 2 Hz Internal Clock

![Mimir Hero Overview](docs/results/mimir_hero_figure.png)

Mimir is a **58.5M pure shared dense Transformer** that predicts the next synchronized slice of vision, audio, and language on a **uniform 2 Hz (Δt = 0.5 s) internal clock** using **strictly unimodal frozen encoders** (`DINOv2-wReg-base` + `WavLM-base-plus` + `RoBERTa-base`)—**zero CLIP/SigLIP/CLAP** and **zero pretrained LLM**. Rather than quantizing perception into discrete tokens, Mimir models all three modalities jointly with **per-channel MAR-style continuous Flow-Matching heads** (+ a lightweight causal subword BPE head on text), preserving manifold norm (`≈ 1.0`) and fine-grained prosody. All v1–v7 experiments and real-time demos were trained and evaluated on a **single NVIDIA RTX 3060 (12 GB VRAM)**.

---

## Key Verified Results

| Area | Metric / Comparison | Result |
|---|---|---|
| **Data Scaling (`v4 → v5`, 58.5M)** | Real-video held-out LM PPL (`Shofo`, `6h → 25h → 132h`) | `17,359 → 1,578 → 33` (**526×↓**) |
| **Compute Scaling (`v5`, 132h, 58.5M)** | Val Flow velocity MSE (`τ=0.5`, `1k → 8k` steps) | `1.094 → 0.989 → 0.930 → 0.905` (`α = −0.091, R² = 0.94`) |
| **Reference Floors (`Shofo` val)** | Blind (`v=0`) / Copy-Previous Flow MSE | `1.947` / `1.244` (Mimir `8k` = **`0.905`**) |
| **Paradigm Ablation (`v6`, 8k steps)** | Same-clip AV-Sync accuracy (`±1–2s`) | `97.3%` (Det MSE) · `88.3%` (RVQ-CE) |
| **Multi-Token Pilot (`v6`, 600 clips)** | AV-Sync accuracy: `1V+1A+1W` vs. `4V+4A+1W` | `87.0% → 94.0%` (**+7.0 pts**) |
| **Future Action Anticipation (`v6`)** | `Qualcomm` 3-class (`t → label_{t+Δ}`, 0% video overlap) | `+9.1 pts` (`+1s`, Det), `+7.6 pts` (`+2s`, RVQ), `+9.4 pts` (`+3s`, RVQ) vs. Raw Static |
| **Prosodic Emotion (`v7`, `CREMA-D`)** | Speaker-disjoint 6-class MLP accuracy (frozen backbone, chance `16.7%`) | **`65.0%`** (Flow) vs. `62.3%` (Static `[V,A,W]`) · `43.7%` (RVQ-CE, **`−21.3 pts`**) · `21.7%` (Text-Only) |
| **Causal Audio-Swap (`v7`, 300 val)** | Same-sentence cross-emotion swap (`V, W` fixed, `A` swapped) | **`37.7%`** flip to audio (`62.3%` change, Flow) vs. `29.3%` (RVQ-CE) · `0.0%` change (Text-Only) |
| **Proactive Intervention (`v7`)** | `Qualcomm` `P(Feedback in +1–2s)` AUROC | `0.575` (Raw Static) → **`0.660`** (**+8.6 pts**, RVQ-CE) |
| **Real-Time Speed (`RTX 3060 bf16`)** | Backbone latency per 20-tick forward pass | **`7.67 ms`** / `500 ms` tick (**65.2×** real-time headroom) |

---

## Architecture

1. **Frozen Unimodal Encoders (Zero Cross-Modal Pretraining):**
   - **Vision (`V`):** `facebook/dinov2-with-registers-base` (`768-d`; CLS in v1–v5, `2×2` spatial patches in `4V+4A+1W`)
   - **Audio (`A`):** `microsoft/wavlm-base-plus` (`768-d`; 0.5 s mean-pool in v1–v5, 4×125 ms / 8 Hz subframes in `4V+4A+1W`)
   - **Text (`W`):** `roberta-base` (`768-d` + RoBERTa BPE IDs)
2. **2 Hz Synchronized Internal Clock:** Separate modality tokens `[V_t, A_t, W_t]` per tick (no early pooling), **Diffusion-Forcing** input noise (`p=0.5` clean, `p=0.5` `σ ~ U(0.02, 0.15)`), and **stochastic channel dropout** (applied only to present modalities; zero loss on absent channels).
3. **Pure Shared Dense Backbone (`58.5M`):** `10L, d=512, 8H, SwiGLU`, **block-causal attention** (bidirectional within tick `t`, causal `t_k ≤ t_q`), per-head **QK-Norm**, and **1D Temporal RoPE**. No modality-specific FFN split (Bitter Lesson).
4. **Continuous Flow + BPE Heads:** Per-channel 3-layer AdaLN **MAR Flow-Matching heads** (`flow_num_samples=4`) plus a 2-layer causal subword LM head (`50k` BPE).

---

## Honest Limitations

- **Scale ceiling on a single 12 GB GPU:** Current main models are `58.5M` params trained on `~132h` (`~8.5×` more sync video than v4, still tiny compared to frontier video/audio pretraining). `v5_large` (`126M`) and full multi-token scaling are staged for A100 training (`scripts/train_a100_multitoken.py`).
- **Static-frame anchoring on short horizons:** With 1 CLS vision token per tick, Copy-Previous remains a strong baseline for low-motion `t+0.5s` vision frames; `4V+4A+1W` multi-token pilot improves AV-Sync (`87% → 94%`), but scaling it beyond 600 clips requires more compute.
- **Paradigm trade-offs are real:** Continuous Flow preserves prosody (`65.0%` vs `43.7%` RVQ on `CREMA-D`, `37.7%` vs `29.3%` causal audio-flip) and manifold norm (`≈ 1.08`), whereas `v6_det_mse` edges out Flow on binary AV-Sync (`97.3%`) and `v6_rvq_ce` leads on `+2s/+3s` Qualcomm future action anticipation (`50.0% / 57.8%` vs Flow `43.9% / 46.9%`).
- **Audio-patch demo nuance:** On the single same-sentence `.flv` pair in `demo_raw` (`1068_IEO_ANG_LO` ↔ `1059_IEO_HAP_HI`), swapping happy audio onto the angry face lowers Flow's Angry confidence (`97.7% → 70.3%`) while destabilizing RVQ to `Fear (77.0%)`, rather than cleanly flipping argmax to Happy on that specific clip. Full population-level causal swap across all 300 val clips is reported in `docs/results/v7/causal_swap_v7.json`.
- **Clean transcripts only in v3+:** Unvalidated `whisper-tiny` ASR was removed after v2; v3–v7 use only dataset-provided verified transcripts (`Shofo`, `FineVideo`, `Qualcomm`, `LibriSpeech`, `TinyStories`, `FineWeb-Edu`, `CREMA-D`).

---

## Reports & Repo Map

### Experiment Reports
- [**docs/RESULTS_V7_PROSODY.md**](docs/RESULTS_V7_PROSODY.md) — `CREMA-D` prosodic emotion, `Qualcomm` proactive intervention, RTX 3060 latency, and 1× split-screen demos
- [**docs/RESULTS_V6.md**](docs/RESULTS_V6.md) — Iso-compute Flow vs. Det MSE vs. RVQ-CE ablation, layer-sweep & future anticipation probes, `4V+4A+1W` multi-token pilot
- [**docs/RESULTS_V5.md**](docs/RESULTS_V5.md) — `132h` disjoint data scaling (`6h → 25h → 132h`), compute scaling, `ΔPPL`, AV-Sync, and linear probes
- Earlier iterations: [RESULTS_V4.md](docs/RESULTS_V4.md) · [RESULTS_V3.md](docs/RESULTS_V3.md) · [RESULTS_V2.md](docs/RESULTS_V2.md) · [RESULTS.md](docs/RESULTS.md)

### Key Code & Artifacts
- `src/mimir/` — `model_v4.py` (Pure Shared Dense + QK-Norm + DF + MAR Flow), `model_v6.py` (`DetMSE`, `RVQ`, `MultiToken`), `encoders.py`, `rvq.py` (superseded v1–v2 helpers archived in `src/mimir/legacy/`)
- `scripts/` — `run_train.py`, `train_a100_multitoken.py`, `extract_a100_multitoken.py`, `make_hero_figure.py`, `make_x_reel.py`, `make_phd_x_demo.py`
- `docs/results/` — `mimir_hero_figure.png`, `v4/`, `v5/`, `v6/`, `v7/causal_swap_v7.json`, `v7/demos/` (preview PNGs committed; `.mp4` videos gitignored)

### Plain-English Q&A Reference
- [**docs/commonly-asked-with-explanation/**](docs/commonly-asked-with-explanation/README.md) — plain-English explanations of delta-change prediction, multi-layer WavLM/DINOv2 fusion, why not a VAE, the 4-query Foveal Resampler, why 360M is the floor, modality subnetworks, and calibrated probe vs MCQ evaluation

### Turnkey Training Quickstart (Any GPU: 3060 / 3090 / A100 / H100)
```bash
git clone https://github.com/hungphongtrn/mimir && cd mimir
hf auth login
python scripts/run_train.py --preset 60m --steps 30000
```
`scripts/run_train.py` downloads [`hungphongtrn/mimir-multitoken-2hz`](https://huggingface.co/datasets/hungphongtrn/mimir-multitoken-2hz) in parallel while auto-tuning `(micro_bs, grad_accum, grad_checkpoint)` for maximum safe throughput (`≤ 85%` VRAM), then launches pure-Flow `4V+4A+1W` training (`--preset` choices: `60m`, `120m`, `150m`, `250m`).

### Quick Reproducibility Checks
```bash
# Re-generate the hero overview figure from verified JSON reports
.venv/bin/python scripts/make_hero_figure.py

# Smoke-test the A100 pure-Flow 4V+4A+1W training script
.venv/bin/python scripts/train_a100_multitoken.py --preset 150m --grad-checkpoint --smoke-test
```
