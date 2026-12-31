# 1. Change-Vector (Delta) Prediction: Does Input Context Double or Drift?

## Short answer

No. The input context stays **1× length**, with **zero drift** and **100% reversibility**.

## How inputs and targets are split

- **Input at every tick:** always the full real observation — `DINOv2(frame_t)`, `WavLM(audio_t)`, and text. Never feed only changes back as inputs; errors would accumulate and the model would lose absolute state (like driving with a speedometer but no GPS).
- **Change vector Δ:** lives **only in the training loss target**.

```text
INPUT sequence:    [img_0, aud_0, text_0]   [img_1, aud_1, text_1]   [img_2, aud_2, text_2]
                              │                        │
LOSS TARGET only:    predict (x_1 - x_0)      predict (x_2 - x_1)
```

## Why Δ at +0.5s / +1.0s beats full x_{t+1} at 41 ms

- At 41 ms (24 Hz) a face or voice barely changes, so predicting full `x_{t+1}` allows a copy-last-frame cheat.
- Predicting `Δ = x_{t+0.5s} - x_t` cancels static background and steady voice, forcing the model to predict motion, lip movement, facial shifts, and pitch changes.
- If a full next frame is needed, it is directly recoverable: `predicted_next = current_frame + predicted_change`.

In Mimir v13, `--delta-flow-target` feeds full observations and stores only the normalized change `Δ_h = (x_{t+h} - x_t) / (rms + eps)` as the flow target at horizons `h in {1, 2}` ticks (+0.5 s, +1.0 s).
