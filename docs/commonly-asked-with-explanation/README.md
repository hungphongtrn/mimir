# Project Mimir — Commonly Asked Questions (Plain-English Explanations)

A plain-English reference for the key architectural, training, and evaluation decisions in Project Mimir: a `SmolLM2-360M` backbone plugged into frozen pure self-supervised `DINOv2` + `WavLM` encoders (zero CLIP / SigLIP / Whisper).

## Topic Index

1. [Predicting the change vector (delta) without doubling or drifting context](01-change-vector-delta-prediction.md)
2. [Why the final layers of WavLM and DINOv2 lose vocal pitch and fine details](02-why-final-layers-lose-pitch-and-fine-details.md)
3. [Why not use a 100% recoverable audio/video VAE instead of WavLM + DINOv2?](03-why-not-an-audio-video-vae.md)
4. [Does combining multiple encoder layers blow up context length or self-attention?](04-multilayer-fusion-and-context-cost.md)
5. [Should we keep the Foveal Resampler design?](05-foveal-resampler-design.md)
6. [Should we shrink the LLM below 360M to iterate faster?](06-why-keep-the-360m-backbone.md)
7. [Why a dense 360M LLM may struggle to self-organize into modality subnetworks](07-modality-subnetworks-in-a-dense-llm.md)
8. [Why probes look strong while multiple-choice scoring sits near chance](08-probe-vs-mcq-and-evaluation.md)

> Source: `mimir/artifact:commonly-asked-with-explanation.md` (rev 1).
