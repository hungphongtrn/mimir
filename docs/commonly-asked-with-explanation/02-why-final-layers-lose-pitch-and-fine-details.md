# 2. Why Don't Final Layers of WavLM / DINOv2 Keep Vocal Pitch and Fine Visual Details?

Residual connections make it tempting to assume Layer 12 contains everything from Layer 1. In practice, the final layer is trained to discard low-level details as distractions.

## WavLM (speech) behaves like a content funnel

| Depth | What is emphasized |
|---|---|
| **Layers 1–4 (early)** | Raw sound: vocal pitch (F0), loudness, voice texture, speaker identity |
| **Layers 5–8 (middle)** | Intonation, rhythm, emotion (*how* it was said) |
| **Layers 9–12 (top)** | Clean phonemes and words (*what* was said) |

A network optimized to recognize words deliberately makes an angry "okay" and a calm "okay" look more similar by Layer 12.

## DINOv2 (vision) shows the same pattern

- **Layers 4–8:** fine edges, subtle facial creases, small objects.
- **Layer 12:** high-level abstract scene summary ("person sitting in a room").

## Why residual paths are not enough

Any faint pitch signal surviving inside Layer 12 is drowned out by louder word features and mixed nonlinearly. Giving each layer its own `LayerNorm` and concatenating them side-by-side keeps pitch, emotion, and words on separate, equal-volume channels. SALMONN-2 (Jul 2026) reported about **+2.5 points** for per-layer normalization + concatenation versus **+0.1** for simple weighted averaging.

Mimir's next step is therefore to fuse multiple pure-SSL encoder layers (for example WavLM L2/L6/L9/L12 and DINOv2 L4/L8/L12) instead of reading only the final layer.
