# 4. Does Multi-Layer Fusion Blow Up Context Length or Hurt Self-Attention?

No. Combining multiple encoder layers adds **zero tokens** to the context and less than **0.1 ms** of overhead.

## Fuse along channels, not along tokens

We do not insert each encoder layer as a separate token in the sequence. Instead, layers are merged side-by-side along the channel width inside a small projector before entering SmolLM2:

```text
For ONE audio slice (1/12 sec):
  WavLM L2  (768) ─► LayerNorm ─┐
  WavLM L6  (768) ─► LayerNorm ─┼─► concat width (3,072) ─► tiny MLP ─► 1 token (960) into SmolLM2
  WavLM L9  (768) ─► LayerNorm ─┤
  WavLM L12 (768) ─► LayerNorm ─┘
```

- **Context length:** 0% increase — still one token per audio slice. Combined with 12 Hz audio and 4 visual tokens per tick, total context is actually about **2.8× shorter** than v12.
- **Self-attention still operates per timestamp:** each audio slice (12/sec) and each foveal query (4/frame) remains its own token in self-attention.
- **Representation inside each token:** SmolLM2-360M has 15 attention heads over 960 dimensions, so different heads can attend to pitch, prosody, or word subspaces of the same token.

## The honest trade-off

Separate tokens per layer would let attention zero out pitch and read only words at the token level, but it would multiply sequence length 4× and attention cost ~16×, reintroducing the token flood we are removing.

## Caching cost

Saving DINOv2 pooled 4×4 patches (16 patches) across 3 layers (L4, L8, L12) = 48 vectors/frame, still **5.3× smaller on disk** than the previous 256-patch L12 cache, with zero extra GPU compute because DINOv2 already computes all layers in one pass.
