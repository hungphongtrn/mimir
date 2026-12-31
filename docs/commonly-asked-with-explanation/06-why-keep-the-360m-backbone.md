# 6. Should We Shrink the LLM Below 360M to Iterate Faster?

No. 360M is already the minimum viable floor — shrink token bloat instead.

## Evidence from small multimodal models

2025–2026 scaling studies (SmolVLM2-500M built on SmolLM2-360M, Apollo, and speech-LLM ablations) show:

1. **Below ~300M**, English reasoning collapses and reading continuous WavLM/DINOv2 features gets harder because audio is parameter-heavy.
2. **Design wins at 360M–500M transfer cleanly** when scaled up to 1B–7B.

## What to shrink instead

Cutting sensory tokens from 24 Hz audio + 16 visual tokens/tick to **12 Hz audio + 4 visual tokens/tick** shrinks sequence length by about **2.8×**, giving nearly a **3× training speedup** on 4× RTX 3090s without giving up the 360M backbone's capacity.

So the priority is **token efficiency and representation quality**, not a smaller language model.
