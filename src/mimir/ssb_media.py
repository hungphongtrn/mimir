"""Shared zero-text SSB / Expresso media decoders (mimir-27).

The embedded MP4 decoder uses two independent PyAV containers (one for the AAC
audio stream, one for the H.264 video stream) because decoding one stream can
exhaust a shared demuxer and yield zero video frames on real MP4s.  Embedded
16 kHz WAV/FLAC bytes are decoded with soundfile.  No metadata/text is touched.
"""
from __future__ import annotations

import io
import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def decode_video_embedded_mp4(
    mp4_bytes: bytes,
    *,
    max_seconds: float = 30.0,
    fps: float = 2.0,
    size: int = 224,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Decode embedded MP4 bytes into (frames [S,3,size,size] in [0,1], wav [S*8000]).

    Uses PyAV for both H.264 video sampled at tick targets t/fps and AAC audio
    resampled to 16 kHz mono.  Audio and video each get an independent PyAV
    container.  No text/metadata is touched.
    """
    import av

    mp4_bytes = bytes(mp4_bytes)

    # Pass 1: AAC audio stream from its own container.
    audio_chunks = []
    container_dur_s = 0.0
    with av.open(io.BytesIO(mp4_bytes)) as a_container:
        if a_container.streams.audio:
            a_stream = a_container.streams.audio[0]
            try:
                resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            except Exception:
                resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in a_container.decode(a_stream):
                try:
                    outs = resampler.resample(frame)
                except Exception:
                    outs = [frame]
                for rf in outs:
                    arr = np.asarray(rf.to_ndarray(), dtype=np.float32).reshape(-1)
                    if arr.size:
                        audio_chunks.append(arr)
            try:
                for rf in resampler.resample(None):
                    arr = np.asarray(rf.to_ndarray(), dtype=np.float32).reshape(-1)
                    if arr.size:
                        audio_chunks.append(arr)
            except Exception:
                pass
        try:
            if a_container.duration and a_container.duration > 0:
                container_dur_s = float(a_container.duration) / float(av.time_base)
        except Exception:
            pass
    wav = np.concatenate(audio_chunks) if audio_chunks else np.zeros(0, dtype=np.float32)

    # Pass 2: H.264 video stream from a fresh, independent container.
    with av.open(io.BytesIO(mp4_bytes)) as v_container:
        if not v_container.streams.video:
            raise ValueError("MP4 has no video stream")
        v_stream = v_container.streams.video[0]
        dur_s = len(wav) / 16000.0
        try:
            if v_container.duration and v_container.duration > 0:
                dur_s = max(dur_s, float(v_container.duration) / float(av.time_base))
        except Exception:
            pass
        dur_s = max(dur_s, container_dur_s)
        if dur_s <= 0:
            if v_stream.duration and v_stream.time_base:
                dur_s = float(v_stream.duration * v_stream.time_base)
        if dur_s <= 0:
            raise ValueError("MP4 has zero duration (no audio/video length)")
        S = max(1, int(math.ceil(dur_s * fps)))
        S = min(S, max(1, int(math.ceil(max_seconds * fps))))

        frames_u8 = np.zeros((S, size, size, 3), dtype=np.uint8)
        targets = [i / float(fps) for i in range(S)]
        ti = 0
        last_img = None
        for frame in v_container.decode(v_stream):
            if ti >= S:
                break
            ft = frame.time
            if ft is None:
                try:
                    ft = float(frame.pts * v_stream.time_base)
                except Exception:
                    ft = targets[ti]
            if float(ft) + 1e-6 < targets[ti]:
                continue
            img = frame.reformat(width=int(size), height=int(size), format="rgb24").to_ndarray()
            last_img = img
            while ti < S and float(ft) + 1e-6 >= targets[ti]:
                frames_u8[ti] = img
                ti += 1
        if ti == 0 and last_img is None:
            raise ValueError("MP4 decoded zero video frames")
        if ti < S:
            if last_img is None:
                last_img = np.zeros((size, size, 3), dtype=np.uint8)
            frames_u8[ti:] = last_img
        frames = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 255.0
    target_samples = S * 8000
    wav_arr = np.zeros(target_samples, dtype=np.float32)
    n = min(len(wav), target_samples)
    if n > 0:
        wav_arr[:n] = wav[:n]
    return frames, wav_arr


def decode_audio_embedded_wav(
    media_bytes: bytes,
    *,
    max_seconds: float = 30.0,
    fps: float = 2.0,
) -> np.ndarray:
    """Decode embedded 16 kHz mono WAV (or FLAC/OGG) bytes into [S*8000] float32."""
    import soundfile as sf

    arr, sr = sf.read(io.BytesIO(bytes(media_bytes)), dtype="float32", always_2d=False)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if int(sr) != 16000:
        t = torch.from_numpy(arr).float().view(1, 1, -1)
        new_len = max(1, int(round(len(arr) * 16000.0 / float(sr))))
        arr = F.interpolate(t, size=new_len, mode="linear", align_corners=False).view(-1).numpy()
    if arr.size == 0:
        raise ValueError("Audio decoded zero samples")
    dur_s = len(arr) / 16000.0
    S = max(1, int(math.ceil(dur_s * fps)))
    S = min(S, max(1, int(math.ceil(max_seconds * fps))))
    target_samples = S * 8000
    out = np.zeros(target_samples, dtype=np.float32)
    n = min(len(arr), target_samples)
    out[:n] = arr[:n]
    return out
