# 3. Why Not Use a 100% Recoverable Audio/Video VAE Instead of WavLM + DINOv2?

Encoders occupy a three-way trade-off between raw-signal recoverability, conceptual structure, and suitability for a small 360M multimodal brain.

| Encoder type | Keeps raw signal recoverable? | Already organized into concepts for 360M? | Verdict on 4× RTX 3090 |
|---|---|---|---|
| **Text-trained (CLIP, Whisper)** | No — loses fine geometry, motion, subtle tone | Yes | Violates the pure self-supervised thesis |
| **Pure reconstruction VAE** | Yes — 100% recoverable pixels/waveform | Near zero — keeps every bit of background static and mic hiss | Too raw: a tiny LLM burns capacity learning what a face or word even is |
| **Multi-layer pure SSL (WavLM L2..L12 + DINOv2 L4..L12), or Mimi 12.5 Hz continuous latent** | Yes — early layers preserve pitch, timbre, edges, texture | Yes — late layers already encode faces, hands, phonemes | **Sweet spot:** recoverable signal plus ready-made structure |

A pure VAE is lossless but does the opposite of helping a 360M model: it spends context and parameters on irrelevant pixel noise and fine waveform detail. Multi-layer pure SSL retains early-layer pitch and visual texture while late layers already organize the scene into usable concepts.

*Note:* Kyutai Mimi at 12.5 Hz continuous (before quantization) is a promising future audio option because it is jointly trained for waveform reconstruction and WavLM semantic distillation.
