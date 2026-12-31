# 7. Why Might a Dense 360M LLM Struggle to Self-Organize into Modality Subnetworks?

## The intuition

A human brain is one organ whose local regions specialize for vision, hearing, and language while still communicating globally. It feels natural that one shared Transformer should do the same.

## Why a pretrained 360M Transformer differs

1. **Different starting point:** in the brain, visual, auditory, and language cortices are dedicated local neuron groups wired by long-range connections; not every neuron fires for every sense. SmolLM2-360M starts pre-loaded with English text weights rather than blank like a baby brain, and we only train for a few thousand steps.
2. **Gradient competition:** an Oct 2026 scaling paper (arXiv:2610.14423) showed that in shared small weights, **vision gradients can actively crush audio learning**. Mimir's Wave-3b observed this directly on MUStARD: Vision-only **64.36%** beat Full A+V **63.01%**.
3. **Interference:** every dense LayerNorm and FFN neuron processes every modality token, so strong text or vision gradients overwrite weaker audio directions.

## The decoupled pathway option

Mimir keeps **global self-attention 100% shared** — every sensory region can talk to every other region — while giving Vision, Audio, and Text their own LayerNorm and lightweight per-modality adapters. These are exposed as optional flags (`--modality-decoupled-norm`, `--modality-lora-rank`) so experiments can compare 100% shared weights against separate pathways and let data decide.
