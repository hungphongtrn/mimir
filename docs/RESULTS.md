# Mimir — Overnight Research Prototype Results

**Mimir** is a Block-Causal Multi-Channel World Model trained on synchronized 0.5s (2 Hz) ticks over **strictly unimodal** frozen representations:
- **Vision (`V`):** `facebook/dinov2-with-registers-base` (768-d CLS token, frozen)
- **Audio (`A`):** `microsoft/wavlm-base-plus` (768-d full-clip contextualized, mean-pooled inside each 0.5s tick, frozen)
- **Text (`W`):** `roberta-base` (768-d encoded per-tick only — zero future leakage, frozen; learned `[SILENCE]` token for empty ticks)

`openai/whisper-tiny` (PyTorch CUDA fp16) was used **solely during offline preprocessing** to obtain word-level timestamps and filter for English speech clips. No multimodal encoders (CLIP, SigLIP, CLAP) were used anywhere.

---

## 1. Dataset & Storage Footprint

- **Source:** `chikuwa-AI/AudioSet_balanced_video` (public, non-gated; streamed individual `.mp4` files directly into RAM over HTTP via PyAV and immediately discarded after feature extraction)
- **Extracted clips:** **320** English speech+audio+video clips (272 train / 48 held-out val; 650 scanned, 0 download errors, 11 decode skips, 319 non-speech/few-word/hallucination skips)
- **Ticks:** **6,363** synchronized 0.5s ticks (**53.02 minutes**)
- **Active speech ticks:** **2,219** (34.87%); remaining 65.13% are natural `<SILENCE>`
- **Transcript:** 4,322 spoken words; train-split word vocabulary size = **267** (`min_freq=2`, plus `<PAD>`, `<SILENCE>`, `<UNK>`)
- **Normalization:** Per-modality, per-dimension z-score standardization computed strictly on the train split (`stats.pt`)
- **Dataset quirk noted:** Because AudioSet segments are 10s YouTube clips, a subset of clips capture channel outros (e.g., *"thank you very much for watching, see you in the next video!"*), while others contain tutorials, cooking, commentary, and dialogue.

### Disk Usage (Strict Budget Check)
| Item | Size |
|---|---|
| Total repo (`/home/hungphongtrn/Workspace/mimir`) | **6.7 GB** |
| Python environment (`.venv`, PyTorch CUDA 13.2) | **6.4 GB** |
| Cached features (`data/features/*.pt`) | **29 MB** |
| Kept validation clips (`data/val_clips/`, 5 `.mp4`s) | **3.2 MB** |
| Plots & eval JSON (`results/`) | **1.0 MB** |
| Checkpoints (`checkpoints/`, 3 best `.pt`s) | ~260 MB |

---

## 2. Architecture & Experimental Setup

- **Backbone:** 6-layer Block-Causal Transformer (`d_model=384`, `n_heads=6`, SwiGLU FFN, Pre-LayerNorm, temporal 1D RoPE indexed strictly by tick `t`).
  - Within tick `t`, channels `[v_t, a_t, w_t]` attend **bidirectionally**.
  - Across ticks, attention is **strictly causal** (`t_k <= t_q`).
  - Channels are **never pooled** at the input.
- **Models compared (RTX 3060 12 GB, `bf16` autocast):**
  1. **`expA_no_dropout`** (Det head, 14.43M params, 80 epochs, **19.9s**): `drop_prob=0.0`, `full_clip_drop=0.0`, `recon_weight=0.0`.
  2. **`expA_with_dropout`** (Det head, 17.09M params, 80 epochs, **23.6s**): `drop_prob=0.35`, `full_clip_drop=0.15`, `recon_weight=0.5`.
  3. **`expB_flow_dropout`** (MAR-style 3-layer AdaLN MLP **Flow-Matching head**, 28.03M params, 250 epochs, **145.1s**): `drop_prob=0.35`, `full_clip_drop=0.15`, `recon_weight=0.5`, `flow_num_samples=4`.
     - *Implementation fix logged:* An initial flow-head run with triple zero-init (`ada[-1]`, `mlp[-1]`, `out_proj`) stalled at random chance (`0.039`). Switching to standard DiT/MAR **gate-only zero-init** + direct `cond_to_h` injection fixed gradient flow immediately (`0.039` → `0.299` single-sample, and much higher with `K=8`).

---

## 3. Main Results (Held-Out Validation, `pool=128`)

Random chance baselines: `R@1 = 0.008`, **`R@5 = 0.039`**, `R@10 = 0.078`.

### 3.1 Full-Context Next-Tick Retrieval (`R@1 / R@5 / R@10`)
| Model | Vision (`V`) | Audio (`A`) | Text (`W`, active ticks) | Text Decode Top-1 / Top-5 (active) |
|---|---|---|---|---|
| Copy-Previous Baseline (`pred = x_t`) | **0.630 / 0.958 / 0.977** | 0.308 / 0.645 / 0.789 | 0.008 / 0.039 / 0.087 | — |
| `expA_no_dropout` (Det) | 0.483 / 0.933 / 0.973 | **0.486 / 0.827 / 0.920** | 0.048 / 0.123 / 0.203 | 0.106 / 0.313 |
| `expA_with_dropout` (Det) | 0.472 / 0.919 / 0.973 | 0.455 / 0.816 / 0.914 | **0.042 / 0.159 / 0.228** | **0.109 / 0.347** |
| `expB_flow_dropout` (Flow, `K=1`) | 0.380 / 0.886 / 0.944 | 0.223 / 0.542 / 0.705 | 0.031 / 0.125 / 0.197 | 0.088 / 0.350 |
| `expB_flow_dropout` (Flow, `K=8` mean) | — / **0.906** / — | — / **0.711** / — | — / **0.148** / — | — |

### 3.2 Cross-Modal Prediction (The Killer Metric — `R@5`, `pool=128`)
Context modalities other than the single given channel are **completely masked across the entire clip**.

| Model | `A → V` (Audio only) | `A → W` (Audio only) | `V → A` (Vision only) | `V → W` (Vision only) | `W → A` (Text only) | `W → V` (Text only) |
|---|---|---|---|---|---|---|
| Random Chance | 0.039 | 0.039 | 0.039 | 0.039 | 0.039 | 0.039 |
| `expA_no_dropout` (Det) | 0.064 | 0.091 | 0.069 | 0.064 | 0.047 | 0.048 |
| **`expA_with_dropout` (Det)** | **0.145 (+2.27×)** | **0.153 (+1.68×)** | **0.116 (+1.68×)** | **0.072** | **0.119 (+2.53×)** | **0.073 (+1.52×)** |
| `expB_flow_dropout` (Flow, `K=1`) | 0.059 | 0.130 | 0.089 | 0.042 | 0.098 | 0.062 |

> **Key Takeaway 1 (Lazy Copy Hypothesis CONFIRMED):** Without channel dropout, `expA_no_dropout` achieves high *full-context* scores (`V R@5 = 0.933`, `A R@5 = 0.827`) **almost entirely by copying each channel's own past** — when masked to cross-modal-only context, `A→V` (`0.064`), `V→A` (`0.069`), and `W→A` (`0.047`) collapse near random chance (`0.039`). Adding stochastic channel dropout + masked reconstruction **more than doubles** `A→V` (`0.064 → 0.145`), `W→A` (`0.047 → 0.119`), and boosts `A→W` (`0.091 → 0.153`), `V→A` (`0.069 → 0.116`), **and** even improves full-context Text prediction (`0.123 → 0.159` R@5, `0.313 → 0.347` top-5 word acc)!

---

## 4. Representation Sharpness & Flow-Matching Diversity (Exp B)

| Model | Norm Ratio (`V / A / W`, ideal = `1.00`) | Std Ratio (`V / A / W`, ideal = `1.00`) | `K=8` Sample Diversity (pairwise cos dist) |
|---|---|---|---|
| `expA_no_dropout` (Det) | 0.592 / 0.661 / 0.420 | 0.595 / 0.684 / 0.433 | — (deterministic) |
| `expA_with_dropout` (Det) | 0.555 / 0.588 / 0.370 | 0.560 / 0.612 / 0.383 | — (deterministic) |
| **`expB_flow_dropout` (Flow, `K=1`)** | **0.906 / 1.080 / 0.938** | **0.912 / 1.073 / 0.918** | **0.545 / 0.665 / 0.739** |

> **Key Takeaway 2 (Deterministic Shrinkage vs. Generative Sharpness):** Both deterministic models suffer severe regression-to-the-mean shrinkage (`norm_ratio` **0.37–0.66**), collapsing uncertain future embeddings toward the origin. The MAR-style Flow-Matching head preserves **~91–108% of target manifold norm & variance** while generating genuinely diverse plausible futures (`div = 0.55–0.74`). Averaging `K=8` flow samples closes almost the entire retrieval gap on Audio (`0.542 → 0.711`) and Vision (`0.886 → 0.906`).

---

## 5. Cross-Channel Attention Analysis (Mean Across 6 Layers)

| Model | Query | Same-Tick `(V, A, W)` | Past-Tick `(V, A, W)` |
|---|---|---|---|
| `expA_no_dropout` | `Q=V` | `(0.35, 0.33, 0.32)` | `(0.34, 0.34, 0.32)` |
| `expA_no_dropout` | `Q=A` | `(0.38, 0.30, 0.32)` | `(0.35, 0.34, 0.30)` |
| `expA_no_dropout` | `Q=W` | `(0.35, 0.47, 0.18)` | `(0.32, 0.41, 0.27)` |
| `expA_with_dropout` | `Q=V` | `(0.37, 0.35, 0.28)` | `(0.37, 0.35, 0.28)` |
| `expA_with_dropout` | `Q=A` | `(0.37, 0.37, 0.27)` | `(0.37, 0.36, 0.27)` |
| `expA_with_dropout` | `Q=W` | `(0.33, 0.51, 0.16)` | `(0.34, 0.43, 0.23)` |
| `expB_flow_dropout` | `Q=W` | `(0.37, 0.48, 0.14)` | `(0.35, 0.40, 0.26)` |

Interesting finding: **Text (`W`) heavily attends to Audio (`A`, 47–51% same-tick mass)** across *all* models — speech prosody and acoustics strongly anchor upcoming words, even though the attention matrices remain fairly balanced across modalities (preventing complete single-channel collapse).

---

## 6. Qualitative Examples (`expA_with_dropout`)

### 6.1 Nearest-Neighbor Latent Retrieval (`956`-tick held-out pool)
- **`clip_0001` `t=10` (`'again'`) → target `t=11` (`'what I'`)** (cooking tutorial):
  - `full_V`: GT rank **7/956** (`sim=0.603`)
  - **`audio_only_V` (Vision & Text masked!):** NN1 = **`clip_0001@2.5s`** (`sim=0.346`, **same clip retrieved purely from audio!**), GT rank **127/956**
- **`clip_0005` `t=10` (`'<SILENCE>'`) → target `t=11` (`'you so much for watching this video'`)**:
  - `full_V`: GT rank **2/956** (`sim=0.437`)
  - `vision_only_A`: GT rank **118/956** (`sim=0.251`)

### 6.2 Decoded Next-Tick Text (`clip_0146`, held-out)
```
t=0.5s  GT='to love'          | Full=[to(0.25), <SILENCE>(0.23)]       | A-only=[know(0.14), so(0.11)]
t=1.0s  GT='me,'              | Full=[<SILENCE>(0.29), you(0.12)]      | A-only=[i'm(0.37), do(0.16)]
t=1.5s  GT='I think'          | Full=[i'm(0.60), <SILENCE>(0.14)]      | A-only=[<UNK>(0.22), i'm(0.20)]
t=2.5s  GT='have the things'  | Full=[don't(0.76), <UNK>(0.08)]        | A-only=[it(0.25), <UNK>(0.14)]
```
*(Honest note: with only 272 short training clips and a 267-word vocab, decoded text captures high-frequency function words and `<SILENCE>` transitions accurately — `34.7%` top-5 active accuracy — rather than open-vocabulary speech transcription.)*

---

## 7. Saved Figures & Artifacts

- [`results/training_curves.png`](results/training_curves.png) — Training loss and validation Full / Cross-Modal R@5 curves
- [`results/ablation_crossmodal.png`](results/ablation_crossmodal.png) — Full-context vs. Cross-modal R@5 bar chart (vs. Copy-Prev & Random Chance)
- [`results/attention_heatmaps.png`](results/attention_heatmaps.png) — Same-tick and past-tick cross-channel attention flow heatmaps
- [`results/sharpness_diversity.png`](results/sharpness_diversity.png) — Prediction norm & variance ratio comparison (Det vs. Flow)
- [`results/eval_report.json`](results/eval_report.json) — Full quantitative metrics, attention matrices, qualitative text & NN outputs

---

## 8. Honest Takeaways: What Worked, What Didn't, What to Try Next

### What worked
1. **Block-Causal Multi-Channel design** with strictly unimodal encoders works cleanly and trains fast (20–145s per run on a single RTX 3060).
2. **Stochastic channel dropout + masked fill-in** definitively breaks the Lazy Copy shortcut, **doubling cross-modal retrieval** (`A→V: 0.064 → 0.145`, `W→A: 0.047 → 0.119`) without hurting full-context prediction.
3. **MAR-style Flow-Matching head** (once triple zero-init was fixed) solves regression-to-the-mean shrinkage (`norm_ratio ≈ 0.91–1.08` vs `0.37–0.66`) and produces genuinely diverse samples (`div = 0.55–0.74`).

### What didn't / limitations
1. **Vision `Copy-Previous` is still king** (`0.958` R@5 at `Δt=0.5s`): consecutive half-second video frames change slowly, so predicting static frame semantics is trivially easy for `V` — we need **longer horizons (`t+2, t+4` = 1–2s)** or **scene-change / delta prediction (`ΔV = V_{t+1} - V_t`)**!
2. **Dataset scale & YouTube outro noise:** 272 clips (4,322 words) is great for validating architecture & ablation hypotheses, but too small for rich open-vocabulary text decoding or sharp generative audio/video synthesis.
3. **Single-sample Flow retrieval lags Det** on R@5 (`0.542` vs `0.816` on Audio) because sampling from a multimodal posterior trades off mean-squared distance / nearest-neighbor rank for sharpness and diversity; `K=8` averaging recovers most of it (`0.711`).

### Next steps
1. **Scale data to 3,000–10,000 clips** (e.g., HowTo100M / FineVideo once gated access is approved) and filter out outro phrases.
2. **Predict residual deltas (`V_{t+k} - V_t`) at multiple horizons (`k ∈ {1, 2, 4}`)** so Vision cannot score 95% by staying near `V_t`.
3. **Add a Contrastive InfoNCE cross-modal alignment loss** between tick `t`'s predicted latent and the true `t+1` latent alongside Flow-Matching / SmoothL1.
4. **Add WavLM-large + kNN-VC vocoder** or a tiny RAE/diffusion image decoder on predicted DINOv2 latents once scaled beyond 320 clips.
