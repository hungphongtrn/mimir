# 8. Why Did the MUStARD Probe Score 67.2% While Multiple-Choice Daily-Omni Sat Near 25%?

## The mirror result

The V-JEPA-LM paper (Nov 2026, arXiv:2611.17831) reported the same split: a linear probe read motion speed from a frozen self-supervised encoder at **87%**, while an LLM plugged into that encoder answered at **random chance** on the same videos.

## Two causes

1. **Supervision shortcut:** standard next-token text training teaches an LLM to lean on language priors and ignore unaligned raw sensory vectors when generating text answers. A linear probe is forced to read the encoder; the LLM can bypass it.
2. **Measurement cliff at 360M:** asking a tiny 360M model for strict A/B/C/D output assignments often flatlines near 25% even while internal answer probabilities are improving. DataDecide (arXiv:2504.11393) and Stanford Hinted Scaling Laws (arXiv:2611.02270) highlight this gap.

## How Mimir v13 measures real multimodal grounding

- **Calibrated option log-probabilities:** length-normalized conditional log-likelihood averaged over 4 cyclic option permutations, plus PMI calibration (`log P(y|A,V,T) - log P(y|0,0,T)`), margin gaps, and a 6-condition grid: Full, Blind, Deaf, Text-Only, Pair-Swapped, Time-Shifted.
- **4-level Hinted Scaling curves:** 0%, 25%, 50%, 75% hints measure whether accuracy rises with partial cues instead of saturating at a 25% letter-output cliff.
- **Zero-training MSCD:** contrastive decoding of Full vs Text logits (`logits_Full - alpha * logits_Text`) checks whether grounding signal is already present but suppressed by the text prior.
- **Persistence Skill and anti-cheat flow audits:** compare flow loss against copy-last-observation baselines on raw and delta targets, measure in-clip retrieval R@1/R@5, and track effective rank at Layers 0, 16, and 31 to catch representation collapse.

These calibrated diagnostics predict downstream winners at 360M far better than strict letter-output accuracy alone.
