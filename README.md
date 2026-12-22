# Mimir

**Mimir** is a compact research prototype exploring a **Block-Causal Multi-Channel World Model** over synchronized, purely-unimodal pretrained latent spaces:

- **Vision channel (`V`):** `facebook/dinov2-with-registers-base` (768-d, frozen)
- **Audio channel (`A`):** `microsoft/wavlm-base-plus` (768-d, frozen)
- **Text channel (`W`):** `roberta-base` (768-d, frozen)

Videos are sliced into synchronized ticks of `Δt = 0.5s` (2 Hz). At each tick `t`, the three modality tokens `[v_t, a_t, w_t]` remain separate (no early pooling), attend **bidirectionally within tick `t`**, and attend **strictly causally across ticks (`t_k <= t_q`)** with shared temporal RoPE per tick.

> **Strict unimodal constraint:** None of the three encoders are multimodally pretrained (no CLIP, SigLIP, CLAP, etc.). `faster-whisper` (`tiny`) is used **solely during offline preprocessing** to obtain word-level timestamps when the source dataset lacks them.

## Repository Layout

- `src/mimir/encoders.py` — Frozen unimodal DINOv2, WavLM, and RoBERTa wrappers
- `src/mimir/data.py` — Clip dataset, train-split z-score standardization, word vocabulary
- `src/mimir/model.py` — Block-Causal Multi-Channel Transformer with Deterministic and Flow-Matching (MAR-style) heads
- `src/mimir/losses.py` — Cosine+SmoothL1, Rectified Flow-Matching, stochastic channel dropout, text CE losses
- `src/mimir/eval_metrics.py` — Next-tick retrieval (R@1/5/10), cross-modal prediction, sample diversity, and attention flow analysis
- `scripts/extract_features.py` — Streaming Hugging Face dataset extraction (decodes in memory, deletes raw videos immediately, keeps 5 small val clips)
- `scripts/train.py` — Unified trainer for Exp A (dropout ablation) and Exp B (flow-matching head)
- `scripts/evaluate.py` — Comprehensive held-out evaluation + qualitative text decoding
- `scripts/make_plots.py` — Generates figures in `results/`

See `RESULTS.md` for full experimental results and takeaways.
