# 5. Should We Keep the Foveal Resampler Design?

Yes — keep `FovealAttentionResamplerV2` and scale it from 16 queries down to 4 queries.

## What worked

- `FovealAttentionResamplerV2` cured query collapse: clusters improved from **2/16 → 13/16**.
- It widened RealTalk `Full − Blind` from **−0.118 → −0.424 PPL**.

## What was broken

The problem was token count, not the foveal mechanism. Using 16 queries/frame (32 vision tokens/sec at 2 fps) together with 24 Hz audio produced 56 sensory tokens/sec (a 16:1 sensory-to-text ratio) inside a 360M backbone.

## v13 fix

Keep **4 learned foveal queries** attending to all 256 DINOv2 patches. The model can still dynamically zoom into eyes, mouth, hands, and scene — unlike a rigid 2×2 grid — while cutting visual tokens by **4×**.

`--vision-num-queries 4` uses this foveal path; `--vision-pool-mode pool2x2` is retained as a simple direct 2×2 spatial average-pool ablation (4 tokens) to compare against the learned fovea.
