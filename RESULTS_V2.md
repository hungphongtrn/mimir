# Mimir v2 — Full Scale + Real Decoding Results

**Mimir v2** scales our Block-Causal Multi-Channel World Model **3.75× in data** and **~3× in backbone capacity** while wiring in **frozen off-the-shelf decoders** for real image, audio, and open-vocabulary text generation — keeping the **uniform 0.5s (2 Hz) internal clock + stochastic channel dropout** unchanged (no hand-crafted change-weighted losses).

---

## 1. Frozen Decoder Verification (Step 1)

| Modality | Frozen Decoder | Latent Space | Verified Input/Output | Peak VRAM |
|---|---|---|---|---|
| **Vision** | `nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08` (`diffusers.AutoencoderRAE`) | `[B, 768, 16, 16]` | **`[0, 1]` RGB 256×256** (verified visually; `[-1, 1]` washes out; 4-line key remap for `transformers 5.x`, `missing=0`) | **1.05 GB** |
| **Audio** | `bshall/knn-vc` (`WavLM-Large` L6 + prematched HiFi-GAN) | `[F, 1024]` at 50 Hz (`25 frames / 0.5s tick`, `std=3.41`) | 16 kHz mono `.wav` | **2.59 GB** |
| **Text** | `roberta-base` frozen embeddings + 2-layer causal subword LM head | `768-d` latent + `50,265` BPE vocab | Open-vocab subword strings | Shared |

---

## 2. Dataset Scaling & Disk Usage

| Metric | v1 | **v2** |
|---|---|---|
| Source | `chikuwa-AI/AudioSet_balanced_video` | `chikuwa-AI/AudioSet_balanced_video` |
| Clips (Train / Val) | 320 (272 / 48) | **1,200 (1,131 / 69)** *(3.75×)* |
| Synchronized 0.5s Ticks | 6,363 (53.0 min) | **23,841 (198.7 min = 3.31 hrs)** |
| Active Speech Ticks | 2,219 (34.9%) | **8,561 (35.9%)** |
| Spoken Words | 4,322 (267-word closed vocab) | **16,788 (50,265 RoBERTa BPE open vocab)** |
| Extra RAE `16×16` Latents | — | 100 train + all 69 val clips |
| Kept Val `.mp4` Clips | 5 (3.2 MB) | 8 (12 MB) |

### Disk Footprint
| Path | Size |
|---|---|
| `data/features_v2/` | **3.1 GB** |
| `data/val_clips_v2/` | **12 MB** |
| `checkpoints/` (v1 + v2 + upsampler) | **957 MB** |
| `results/decoded_samples/` (5 clips × strips + 4 wavs + text) | **11 MB** |
| Total repo (`/home/hungphongtrn/Workspace/mimir`) | **6.5 GB** *(well within budget)* |

---

## 3. Architecture & Training (RTX 3060 12 GB, `bf16`)

- **Backbone:** Scaled from `(6L, d=384, 6H)` → **`(8L, d=512, 8H)`**
- **Decoder-Bridge Heads (trained in latent space; RAE & HiFi-GAN stay frozen for eval only):**
  - `VisionGrid4Head`: `h_t^V → [16, 768]` (paired with `Grid4To16Upsampler` → frozen `AutoencoderRAE`)
  - `AudioFramesHead`: `h_t^A → [25, 1024]` (`50 Hz WavLM-Large L6` → frozen `kNN-VC` HiFi-GAN)
  - `CausalSubwordLMHead`: 2-layer causal Transformer decoder conditioned on `h_t^W` with frozen `roberta-base` token embeddings
- **Runs trained:**
  - `v2_det_dropout`: **43.86M** params, 50 epochs (**305.0s**), `drop_prob=0.35`, `full_clip_drop=0.15`, `recon_w=0.5`
  - `v2_flow_dropout`: **55.88M** params, 80 epochs (**523.9s**), MAR-style 3-layer AdaLN Flow-Matching head (`flow_num_samples=4`)
  - `v2_upsampler_4to16`: 2D Conv/ResNet upsampler on 1,984 train frames, 25 epochs (**76.9s**; val cos `0.8221` bilinear → `0.8229` learned)

---

## 4. v1 vs. v2 Scaling Comparison (`pool=128`, R@5)

Random chance `R@5 = 0.039`.

| Metric | v1 Det (`320` clips) | **v2 Det (`1,200` clips)** | v1 Flow `K=1` (`320` clips) | **v2 Flow `K=1` (`1,200` clips)** | v2 Flow `K=8` |
|---|---|---|---|---|---|
| **Full `V`** | 0.919 | **0.978** | 0.886 | **0.984** | 0.981 |
| **Full `A`** | 0.816 | **1.000** | 0.542 | **0.980 (+43.8 pts!)** | **0.998** |
| **Full `W`** | 0.159 | **0.220** | 0.125 | **0.170** | 0.177 |
| **Cross-modal `A → V`** | 0.145 | **0.233 (+61%)** | 0.059 | **0.192 (3.25×!)** | — |
| **Cross-modal `V → A`** | 0.116 | **0.228 (+97%)** | 0.089 | **0.180 (2.02×!)** | — |
| **Cross-modal `A → W`** | 0.153 | **0.144** | 0.130 | **0.114** | — |
| **Cross-modal `W → A`** | 0.119 | **0.177 (+49%)** | 0.098 | **0.153 (+56%)** | — |
| **Overall Score** | 0.3764 | **0.4518** | 0.2986 | **0.4247 (+42%)** | — |

> **Headline Finding:** Scaling data 3.75× and backbone to `(8L, d=512)` **massively unlocked the Flow-Matching head**: single-sample `K=1` Audio R@5 jumped **`0.542 → 0.980`**, Vision **`0.886 → 0.984`**, `A→V` **`0.059 → 0.192`**, and `V→A` **`0.089 → 0.180`**.

---

## 5. Split Vision Eval: All-Ticks vs. Top-25% High-Motion / Scene-Change

Top-25% largest `||V_{t+1} - V_t||_2` ticks (`n=325` held-out transitions).

| Model / Mode | All-Ticks `V` R@5 | **Top-25% High-Motion `V` R@5** |
|---|---|---|
| Copy-Previous Baseline | **0.989** | **0.933** |
| `v2_det_dropout` (Full) | 0.978 | 0.906 |
| `v2_flow_dropout` `K=1` (Full) | 0.984 | 0.891 |
| `v2_flow_dropout` `K=8` (Full) | 0.981 | 0.897 |
| **`v2_det_dropout` (`A → V`, Vision masked)** | **0.233** | **0.236** *(does NOT drop on high motion!)* |
| `v2_flow_dropout` `K=1` (`A → V`) | 0.192 | 0.122 |

> **Sharp insight:** Notice `v2_det_dropout` **`A → V` scores `0.236` on High-Motion scene-change ticks vs `0.233` on All-Ticks** — predicting upcoming visual semantics purely from Audio doesn't rely on static frame continuity at all!

### Norm Sharpness (`Pred / Target` L2 Norm Ratio, ideal = `1.00`) & Flow Diversity
| Mode | `v2_det_dropout` (`V / A / W`) | **`v2_flow_dropout` `K=1` (`V / A / W`)** |
|---|---|---|
| Full | `0.73 / 0.76 / 0.47` | **`1.04 / 1.16 / 0.97`** |
| `audio_only` | `0.44 / 0.76 / 0.42` | **`0.92 / 1.16 / 1.00`** |
| `vision_only` | `0.71 / 0.45 / 0.30` | **`1.04 / 1.11 / 1.02`** |
| `text_only` | `0.23 / 0.37 / 0.44` | **`0.94 / 1.11 / 1.01`** |
| `K=8` Sample Diversity | — | **`0.467 / 0.572 / 0.762`** |

Under cross-modal masking (`audio_only`), the deterministic head collapses Vision norm to **`0.44`**, whereas Flow-Matching maintains **`0.92`** — preserving full target manifold geometry even with two modalities missing!

---

## 6. Real Decoded Samples (`results/decoded_samples/`)

Saved for 5 held-out validation clips (`v2_0000`, `v2_0005`, `v2_0013`, `v2_0024`, `v2_0047`):
- `strip.png` (`[GT Frame | RAE(GT DINOv2) | RAE(Full Pred) | RAE(Audio-Only)]`)
- `gt.wav`, `hifigan_gt.wav`, `full_pred.wav`, `vision_only_pred.wav`
- `decoded_text.json` (open-vocab RoBERTa BPE subword decoding)

### Honest Qualitative Assessment
1. **Open-vocab Text Decoding (surprisingly strong!):**
   - `v2_0000` (`t=3.0s`): GT `"I'm"` → Full **`"now I'm"`**, A-only `"let's"`
   - `v2_0000` (`t=3.5s`): GT `"going to make a little bit more"` → Full **`"going to put"`**, A-only `"I'm not even going"`
   - `v2_0013` (`t=1.0–2.5s`): 4/4 exact `<SILENCE>` transitions; at `t=2.5s`, A-only predicts **`"So"`** right before GT says `"So"` at `t=3.0s`!
2. **Image Decoding (`strip.png`) — Clear Diagnostic Finding:**
   - Row 1 (`GT Frame`) vs. Row 2 (`RAE(GT DINOv2)`): **razor-sharp**, color-accurate reconstructions (phone, yellow cloth, PC tower, hands, bottle).
   - Row 3 (`RAE(Full Pred)`) & Row 4 (`RAE(Audio-Only)`): **grey/blurry low-frequency texture**.
   - **Why:** Deterministic SmoothL1+Cosine regression on `4×4` spatially pooled latents washes out high-frequency patch energy and shrinks norms, and our tiny `4×4 → 16×16` CNN upsampler barely beat bilinear (`0.8221 → 0.8229`). Frozen `AutoencoderRAE` expects **sharp, unit-variance `16×16` patch tokens**.
3. **Audio Decoding (`.wav`) — Same Shrinkage Signature:**
   - `v2_0000`: `gt.wav` RMS `0.073`, `hifigan_gt.wav` RMS `0.060` (clean!), `full_pred.wav` RMS `0.021`, `vision_only_pred.wav` RMS `0.012`.
   - `v2_0013`: `gt.wav` RMS `0.090`, `hifigan_gt.wav` RMS `0.069` (clean!), `full_pred.wav` RMS `0.042`, `vision_only_pred.wav` RMS `0.005`.

### Direct Next Fix for Sharp Visual & Audio Decoding (v3)
Replace the deterministic `VisionGrid4Head` + `AudioFramesHead` regression MLPs with **per-token generative Flow-Matching / DiT diffusion heads** predicting directly in **full `16×16` RAE patch space** and **50 Hz `WavLM-Large` frame space** (plus `guidance` / CFG for cross-modal `A→V` and `V→A`), eliminating regression blur and amplitude shrinkage!

---

## 7. Saved Plots & Files
- [`results/v2/v1_vs_v2_scaling.png`](results/v2/v1_vs_v2_scaling.png)
- [`results/v2/high_motion_eval.png`](results/v2/high_motion_eval.png)
- [`results/v2/eval_report_v2.json`](results/v2/eval_report_v2.json)
- [`results/decoded_samples/`](results/decoded_samples/) (5 held-out clips)
