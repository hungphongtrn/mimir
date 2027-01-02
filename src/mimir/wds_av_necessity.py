"""On-the-fly real-world V<->A necessity dataset (mimir-20).

Streams strictly vision+audio clips from the packed Mimir WebDataset
(`data/mimir_wds/pretrain`) and synthesizes balanced, mathematically
uncheatable audio-visual match/sync SFT examples:

  * Task A (`av_match`): 50% matched (frames_i, wav_i) -> " yes",
    50% swapped (frames_i, wav_j from a different clip_id AND group_id) -> " no".
  * Task B (`av_sync`): 50% synchronized -> " synchronized", 50% shifted -> " shifted".

av_sync modes (mimir-27):
  * "crop" (NEW DEFAULT, mathematically leak-free): no circular roll / splice.
    Given clip length T ticks, crop T_crop = min(14, max(6, T - 6)) ticks
    (clamped to T for tiny synthetic clips; falls back to legacy roll only
    when T - T_crop < 4 ticks).  With magnitude d = min(5, T - T_crop):
      Yes: 50% (t_v=0, t_a=0), 50% (t_v=d, t_a=d)
      No : 50% (t_v=0, t_a=d), 50% (t_v=d, t_a=0)
    Windows are exact sub-slices V=frames[t_v:t_v+T_crop] and
    A=wav[t_a*8000:(t_a+T_crop)*8000], so P(t_v=0|Yes)==P(t_v=0|No)==0.5
    and P(t_a=0|Yes)==P(t_a=0|No)==0.5 (exact marginal symmetry).
  * "roll" (legacy reproducibility only): circular roll_wav(wav_i, shift_s).

Held-out validation (`split="val"`) streams ONLY `realtalk_val` (96 unseen
clips -> zero train leakage) and deterministically yields 384 balanced items:
96 matched + 96 swapped (partner (i + 17) % 96) av_match and 96 synced +
96 shifted (+-2.5s) av_sync.

Output dicts match `collate_sft_live` / `MimirWdsSftDataset` exactly, including
`contiguous_text_label_ids` when `contiguous_text=True` (default).
"""
from __future__ import annotations

import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset, get_worker_info

from . import wds_format as wf
from .wds_dataset import _DatasetStream, make_backend

# Canonical val prompts (also phrasing #0 in train).
AV_MATCH_PROMPT = (
    "Question: Do the video and audio come from the same recording and match each other? "
    "Answer yes or no.\nAnswer:"
)
AV_SYNC_PROMPT = (
    "Question: Are the video and audio synchronized in time, or is the audio shifted out of sync? "
    "Answer synchronized or shifted.\nAnswer:"
)
AV_MATCH_PROMPTS: Tuple[str, ...] = (
    AV_MATCH_PROMPT,
    "Question: Do this video and audio come from the same recording? Answer yes or no.\nAnswer:",
    "Question: Are the video and audio from the same source clip? Answer yes or no.\nAnswer:",
)
AV_SYNC_PROMPTS: Tuple[str, ...] = (
    AV_SYNC_PROMPT,
    "Question: Are the video and audio in sync, or is the audio shifted? Answer synchronized or shifted.\nAnswer:",
    "Question: Does the audio sync with the video, or is it time-shifted? Answer synchronized or shifted.\nAnswer:",
)
AV_MATCH_TARGETS: Tuple[str, ...] = (" no", " yes")
AV_SYNC_TARGETS: Tuple[str, ...] = (" shifted", " synchronized")
AV_SYNC_TRAIN_SHIFTS: Tuple[float, ...] = (-3.5, -2.5, -1.5, 1.5, 2.5, 3.5)
AV_SYNC_VAL_SHIFT_S = 2.5
AV_SYNC_MODES: Tuple[str, ...] = ("crop", "roll")
AV_SYNC_DEFAULT_MODE = "crop"
AV_SYNC_CROP_MAX_TICKS = 14
AV_SYNC_CROP_MIN_TICKS = 6
AV_SYNC_CROP_MARGIN_TICKS = 6
AV_SYNC_CROP_MIN_SHIFT_TICKS = 4
AV_SYNC_CROP_PREFERRED_SHIFT_TICKS = 5

DEFAULT_AV_DATASETS: Tuple[str, ...] = ("seamless_interaction", "realtalk", "finevideo")
VAL_DATASET_NAME = "realtalk_val"


def roll_wav(wav: torch.Tensor, shift_s: float, sample_rate: int = wf.WDS_AUDIO_SR) -> torch.Tensor:
    """Circularly time-shift a mono waveform by `shift_s` seconds along the last dim."""
    shift = int(round(float(shift_s) * int(sample_rate)))
    if shift == 0:
        return wav.clone()
    return torch.roll(wav, shifts=shift, dims=-1)


def crop_length_ticks(num_ticks: int) -> int:
    """Leak-free crop length T_crop = min(14, max(6, T - 6)) clamped to T."""
    T = int(num_ticks)
    if T <= 0:
        return 0
    tc = min(AV_SYNC_CROP_MAX_TICKS, max(AV_SYNC_CROP_MIN_TICKS, T - AV_SYNC_CROP_MARGIN_TICKS))
    return max(1, min(T, tc))


def crop_shift_ticks(num_ticks: int, preferred: Optional[int] = None) -> int:
    """Choose magnitude d in [4, T - T_crop] (0 if clip too short for crop mode)."""
    T = int(num_ticks)
    tc = crop_length_ticks(T)
    max_off = T - tc
    if max_off < AV_SYNC_CROP_MIN_SHIFT_TICKS:
        return 0
    pref = AV_SYNC_CROP_PREFERRED_SHIFT_TICKS if preferred is None else int(preferred)
    d = min(int(pref), max_off)
    return max(AV_SYNC_CROP_MIN_SHIFT_TICKS, min(d, max_off))


def crop_offsets_for_variant(
    *,
    positive: bool,
    variant: int,
    num_ticks: int,
    shift_ticks: Optional[int] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Return (t_v_ticks, t_a_ticks, crop_ticks, d) or None if T too short.

    Exact marginal symmetry:
      Yes: variant 0 -> (0, 0); variant 1 -> (d, d)
      No : variant 0 -> (0, d); variant 1 -> (d, 0)
    """
    T = int(num_ticks)
    tc = crop_length_ticks(T)
    d = crop_shift_ticks(T, shift_ticks)
    if d <= 0:
        return None
    v = int(variant) % 2
    if positive:
        t_v, t_a = (0, 0) if v == 0 else (d, d)
    else:
        t_v, t_a = (0, d) if v == 0 else (d, 0)
    return int(t_v), int(t_a), int(tc), int(d)


def _encode_ids(tok, text: str) -> List[int]:
    return [int(x) for x in tok.encode(str(text), add_special_tokens=False)]


def _build_contiguous_text(prompt_ids: Sequence[int], answer_ids: Sequence[int], eos_id: int) -> Tuple[List[int], List[int]]:
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    if not a:
        return [], []
    flat = p + a
    labels = [-100] * len(flat)
    start = max(0, len(p) - 1)
    for j in range(start, len(flat) - 1):
        labels[j] = flat[j + 1]
    if start < len(flat):
        labels[-1] = int(eos_id)
    return flat, labels


def _chunk_ids(ids: Sequence[int], k: int) -> List[List[int]]:
    vals = [int(x) for x in ids]
    if not vals:
        return []
    return [vals[i : i + k] for i in range(0, len(vals), k)]


def _build_legacy_ticks(
    prompt_ids: Sequence[int], answer_ids: Sequence[int], eos_id: int, max_w_per_tick: int = 16
) -> Tuple[List[List[int]], List[List[int]]]:
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    if not a:
        return [], []
    flat = p + a
    p_len = len(p)
    chunks = _chunk_ids(flat, max_w_per_tick)
    tick_tokens: List[List[int]] = []
    tick_labels: List[List[int]] = []
    for ci, c in enumerate(chunks):
        L = len(c)
        g0 = ci * max_w_per_tick
        labels = [-100] * (1 + L)
        if g0 >= p_len:
            labels[0] = c[0]
        for i in range(L - 1):
            if g0 + i + 1 >= p_len:
                labels[1 + i] = c[i + 1]
        if ci == len(chunks) - 1:
            labels[L] = int(eos_id)
        tick_tokens.append(c)
        tick_labels.append(labels)
    return tick_tokens, tick_labels


def _fit_prompt_answer(
    prompt_ids: Sequence[int],
    answer_ids: Sequence[int],
    eos_id: int,
    *,
    desired_sensory_ticks: int,
    n_sensory: int,
    max_seq_len: int,
    contiguous_text: bool,
    max_w_per_tick: int = 16,
) -> Optional[Tuple[int, List[List[int]], List[List[int]], Optional[List[int]], List[int], List[int]]]:
    """Fit one contiguous or legacy SFT text example into `max_seq_len`."""
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    if not a:
        return None
    S = max(1, int(desired_sensory_ticks))
    while True:
        if contiguous_text:
            flat, labels = _build_contiguous_text(p, a, eos_id)
            total = S * (int(n_sensory) + 1) + len(flat)
            if flat and total <= int(max_seq_len):
                return S, [flat], [labels], labels, p, a
            if S > 1:
                excess = total - int(max_seq_len)
                dec = max(1, (excess + (int(n_sensory) + 1) - 1) // (int(n_sensory) + 1))
                S = max(1, S - dec)
                continue
            excess = total - int(max_seq_len)
            if excess <= 0 and flat:
                return S, [flat], [labels], labels, p, a
        else:
            ticks, tick_labels = _build_legacy_ticks(p, a, eos_id, max_w_per_tick)
            total = (S + len(ticks)) * (int(n_sensory) + 1) + sum(len(c) for c in ticks)
            if ticks and total <= int(max_seq_len):
                return S, ticks, tick_labels, None, p, a
            if S > 1:
                excess = total - int(max_seq_len)
                dec = max(1, (excess + (int(n_sensory) + 1) - 1) // (int(n_sensory) + 1))
                S = max(1, S - dec)
                continue
            excess = total - int(max_seq_len)
            if excess <= 0 and ticks:
                return S, ticks, tick_labels, None, p, a
        # No sensory ticks left to trim: shorten prompt first, then answer tail.
        if len(p) > 16:
            p = p[: max(16, len(p) - max(1, excess // 2))]
        elif len(a) > 1:
            a = a[: max(1, len(a) - max(1, excess // 2))]
        elif len(p) > 1:
            p = p[: max(1, len(p) - max(1, excess // 2))]
        else:
            return None
        if not a:
            return None


def _select_media_ticks(
    frames: Optional[torch.Tensor],
    wav: Optional[torch.Tensor],
    S: int,
    T: int,
    samples_per_tick: int = wf.WDS_SAMPLES_PER_TICK,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if S <= 0:
        return None, None
    if T <= 0 or S >= T:
        return frames, wav
    if S == 1:
        idxs = [T // 2]
    else:
        idxs = sorted({int(round(k * (T - 1) / float(S - 1))) for k in range(S)})
        while len(idxs) < S:
            idxs.append(idxs[-1])
        idxs = idxs[:S]
    fr_s = None
    if frames is not None:
        fr_s = frames[idxs].contiguous()
    wav_s = None
    if wav is not None:
        chunks = [wav[i * samples_per_tick : (i + 1) * samples_per_tick] for i in idxs]
        wav_s = torch.cat(chunks, dim=0).contiguous() if chunks else None
    return fr_s, wav_s


def _normalize_frames_len(frames: torch.Tensor, T: int) -> torch.Tensor:
    if frames.shape[0] == T:
        return frames
    if frames.shape[0] > T:
        return frames[:T].contiguous()
    if frames.shape[0] == 0:
        raise ValueError("decoded zero video frames")
    reps = [frames] + [frames[-1:]] * (T - frames.shape[0])
    return torch.cat(reps, dim=0).contiguous()


def _decode_frames(raw: dict, T: int, mp4_size: int) -> torch.Tensor:
    mp4 = raw.get("mp4")
    if mp4 is None:
        raise ValueError("clip has no mp4 bytes")
    frames = wf.decode_mp4_frames(mp4, target_size=mp4_size)
    return _normalize_frames_len(frames.float(), max(1, int(T)))


def _decode_wav(raw: dict, T: int) -> torch.Tensor:
    flac = raw.get("flac")
    if flac is None:
        raise ValueError("clip has no flac bytes")
    n = max(1, int(T)) * wf.WDS_SAMPLES_PER_TICK
    arr = wf.decode_flac_16k(flac, target_samples=n)
    return torch.from_numpy(arr.astype("float32", copy=True))


def _clip_id(raw: dict) -> str:
    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    return str(meta.get("clip_id", raw.get("key", "")))


def _group_id(raw: dict) -> str:
    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    return str(meta.get("group_id") or meta.get("clip_id") or raw.get("key", ""))


def _raw_meta(raw: dict) -> dict:
    meta = raw.get("meta")
    return meta if isinstance(meta, dict) else {}


def _valid_raw(raw: Optional[dict]) -> bool:
    if not isinstance(raw, dict):
        return False
    meta = raw.get("meta")
    if not isinstance(meta, dict):
        return False
    if not bool(meta.get("has_vision", False)) or not bool(meta.get("has_audio", False)):
        return False
    if raw.get("mp4") is None or raw.get("flac") is None:
        return False
    return True


def build_necessity_sample(
    *,
    task: str,
    positive: bool,
    primary: dict,
    partner: Optional[dict],
    shift_s: float,
    prompt: str,
    answer: str,
    tokenizer,
    num_ticks: int = 20,
    max_seq_len: int = 1024,
    n_sensory: int = 10,
    audio_num_layers: int = 13,
    audio_tokens_per_tick: int = 6,
    mp4_size: int = 224,
    contiguous_text: bool = True,
    eos_id: Optional[int] = None,
    av_sync_mode: str = AV_SYNC_DEFAULT_MODE,
    crop_variant: Optional[int] = None,
    shift_ticks: Optional[int] = None,
    t_v_ticks: Optional[int] = None,
    t_a_ticks: Optional[int] = None,
) -> Optional[dict]:
    """Decode one primary/partner clip pair into a collate_sft_live-ready dict."""
    if task not in ("av_match", "av_sync"):
        raise ValueError(f"unknown task {task!r}")
    sync_mode = str(av_sync_mode or AV_SYNC_DEFAULT_MODE).lower()
    if sync_mode not in AV_SYNC_MODES:
        raise ValueError(f"av_sync_mode must be one of {AV_SYNC_MODES}, got {av_sync_mode!r}")
    meta_i = _raw_meta(primary)
    T_i = int(meta_i.get("num_ticks", 0) or num_ticks)
    T_i = max(1, T_i)
    is_swap = bool(task == "av_match" and not positive)
    audio_raw = primary
    T_a = T_i
    if is_swap:
        if partner is None:
            return None
        meta_j = _raw_meta(partner)
        T_a = max(1, int(meta_j.get("num_ticks", 0) or num_ticks))
        audio_raw = partner

    crop_info = None
    effective_sync_mode = sync_mode
    if task == "av_sync" and sync_mode == "crop":
        T_min = min(T_i, T_a)
        co = crop_offsets_for_variant(
            positive=bool(positive),
            variant=0 if crop_variant is None else int(crop_variant),
            num_ticks=T_min,
            shift_ticks=shift_ticks,
        )
        if co is not None:
            tv, ta, tc, d = co
            if t_v_ticks is not None:
                tv = int(t_v_ticks)
            if t_a_ticks is not None:
                ta = int(t_a_ticks)
            if not (0 <= tv and tv + tc <= T_i and 0 <= ta and ta + tc <= T_a):
                raise ValueError(
                    f"crop window out of bounds: t_v={tv}, t_a={ta}, T_crop={tc}, T_i={T_i}, T_a={T_a}"
                )
            crop_info = (tv, ta, tc, d)
        else:
            # Tiny synthetic clip cannot fit a >=4-tick crop offset; fall back
            # to the legacy circular roll only in this degenerate case.
            effective_sync_mode = "roll"

    desired_S = max(1, min(int(num_ticks), T_i, T_a))
    if crop_info is not None:
        desired_S = max(1, min(int(crop_info[2]), desired_S))
    eos = int(eos_id if eos_id is not None else getattr(tokenizer, "eos_token_id", 0) or 0)
    pids = _encode_ids(tokenizer, prompt)
    aids = _encode_ids(tokenizer, answer)
    if not aids:
        return None
    fitted = _fit_prompt_answer(
        pids,
        aids,
        eos,
        desired_sensory_ticks=desired_S,
        n_sensory=int(n_sensory),
        max_seq_len=int(max_seq_len),
        contiguous_text=bool(contiguous_text),
    )
    if fitted is None:
        return None
    S, text_tokens, text_labels, contig_labels, p_used, a_used = fitted
    S = min(int(S), T_i, T_a)
    if S <= 0:
        return None

    try:
        frames_all = _decode_frames(primary, T_i, mp4_size=mp4_size)
        wav_all = _decode_wav(audio_raw, T_a)
        if crop_info is not None:
            tv, ta, tc, _d = crop_info
            frames_crop = frames_all[tv : tv + tc].contiguous()
            wav_crop = wav_all[ta * wf.WDS_SAMPLES_PER_TICK : (ta + tc) * wf.WDS_SAMPLES_PER_TICK].contiguous()
            if frames_crop.shape[0] != tc or wav_crop.shape[0] != tc * wf.WDS_SAMPLES_PER_TICK:
                raise ValueError("crop slice produced unexpected length")
            frames_sel, _ = _select_media_ticks(frames_crop, None, S, tc)
            _, wav_sel = _select_media_ticks(None, wav_crop, S, tc)
        else:
            frames_sel, _ = _select_media_ticks(frames_all, None, S, T_i)
            _, wav_sel = _select_media_ticks(None, wav_all, S, T_a)
    except Exception:
        return None
    if frames_sel is None or wav_sel is None:
        return None

    used_circular_roll = False
    if task == "av_sync" and not positive and effective_sync_mode == "roll":
        wav_sel = roll_wav(wav_sel, float(shift_s), sample_rate=wf.WDS_AUDIO_SR)
        used_circular_roll = True

    v_clip_id = _clip_id(primary)
    a_clip_id = _clip_id(audio_raw)
    group_id = _group_id(primary)
    is_negative = not bool(positive)
    if crop_info is not None:
        tv, ta, tc, d = crop_info
        relative_shift_ticks = int(ta - tv)
        recorded_shift_ticks = int(d)
        recorded_shift_s = float(relative_shift_ticks) * (wf.WDS_SAMPLES_PER_TICK / float(wf.WDS_AUDIO_SR))
        rec_t_v, rec_t_a, rec_crop = int(tv), int(ta), int(tc)
    else:
        relative_shift_ticks = None
        recorded_shift_ticks = None
        recorded_shift_s = float(shift_s) if (task == "av_sync" and not positive) else 0.0
        rec_t_v = 0 if task == "av_sync" and effective_sync_mode == "roll" else None
        rec_t_a = 0 if task == "av_sync" and effective_sync_mode == "roll" else None
        rec_crop = None
    return {
        "dataset": task,
        "task": task,
        "clip_id": f"{v_clip_id}|{a_clip_id}" if a_clip_id != v_clip_id else v_clip_id,
        "v_clip_id": v_clip_id,
        "a_clip_id": a_clip_id,
        "clip_ids": [v_clip_id, a_clip_id],
        "group_id": group_id,
        "group_ids": [_group_id(primary), _group_id(audio_raw)],
        "label": 1 if positive else 0,
        "positive": bool(positive),
        "is_negative": bool(is_negative),
        "is_swapped": bool(is_swap),
        "is_shifted": bool(task == "av_sync" and not positive),
        "shift_s": recorded_shift_s if task == "av_sync" else 0.0,
        "shift_ticks": recorded_shift_ticks,
        "relative_shift_ticks": relative_shift_ticks,
        "av_sync_mode": sync_mode if task == "av_sync" else None,
        "av_sync_effective_mode": effective_sync_mode if task == "av_sync" else None,
        "used_circular_roll": bool(used_circular_roll),
        "t_v_ticks": rec_t_v,
        "t_a_ticks": rec_t_a,
        "crop_ticks": rec_crop,
        "skip_aux_flow": bool(is_negative),
        "prompt": str(prompt),
        "answer": str(answer),
        "prompt_ids": list(p_used),
        "answer_ids": list(a_used),
        "frames": frames_sel,
        "wav": wav_sel,
        "v_patches": None,
        "a_feats": None,
        "ticks_per_clip": int(S + len(text_tokens)),
        "sensory_ticks": int(S),
        "tick_text_ids": [[] for _ in range(int(S))] + text_tokens,
        "tick_text_label_ids": [[-100] for _ in range(int(S))] + text_labels,
        "contiguous_text_label_ids": contig_labels,
        "drop_v": False,
        "drop_a": False,
        "text_only": False,
        "audio_num_layers": int(audio_num_layers),
        "audio_tokens_per_tick": int(audio_tokens_per_tick),
        "n_answer_tokens": len(a_used),
        "n_prompt_tokens": len(p_used),
    }


class MimirWdsAvNecessityDataset(Dataset):
    """Streaming V<->A match/sync necessity dataset over packed Mimir WDS clips."""

    def __init__(
        self,
        wds_dir: Optional[os.PathLike | str] = None,
        *,
        datasets: Sequence[str] = DEFAULT_AV_DATASETS,
        split: str = "train",
        tokenizer=None,
        num_ticks: int = 20,
        max_seq_len: int = 1024,
        n_sensory: int = 10,
        audio_num_layers: int = 13,
        audio_tokens_per_tick: int = 6,
        shuffle_buf: int = 256,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        length: Optional[int] = None,
        contiguous_text: bool = True,
        mp4_size: int = 224,
        hf_repo: Optional[str] = None,
        hf_token: Optional[str] = None,
        base_url: Optional[str] = None,
        backend=None,
        refresh_interval_s: float = 60.0,
        max_val_clips: int = 96,
        max_w_per_tick: int = 16,
        av_sync_mode: str = AV_SYNC_DEFAULT_MODE,
    ):
        if tokenizer is None:
            raise ValueError("MimirWdsAvNecessityDataset requires a tokenizer")
        self.split = str(split)
        if self.split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.av_sync_mode = str(av_sync_mode or AV_SYNC_DEFAULT_MODE).lower()
        if self.av_sync_mode not in AV_SYNC_MODES:
            raise ValueError(f"av_sync_mode must be one of {AV_SYNC_MODES}, got {av_sync_mode!r}")
        self.tokenizer = tokenizer
        self.tok = tokenizer
        self.num_ticks = int(num_ticks)
        self.max_seq_len = int(max_seq_len)
        self.n_sensory = int(n_sensory)
        self.audio_num_layers = int(audio_num_layers)
        self.audio_tokens_per_tick = int(audio_tokens_per_tick)
        self.shuffle_buf = max(2, int(shuffle_buf))
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.contiguous_text = bool(contiguous_text)
        self.mp4_size = int(mp4_size)
        self.max_w_per_tick = int(max_w_per_tick)
        self._explicit_length = length
        self.refresh_interval_s = max(0.0, float(refresh_interval_s))
        self.wds_dir = str(wds_dir) if wds_dir else None
        self.hf_repo = str(hf_repo) if hf_repo else None
        self._backend = backend if backend is not None else make_backend(
            wds_dir, hf_repo, hf_token=hf_token, base_url=base_url
        )
        if not getattr(self._backend, "supports_refresh", False):
            self.refresh_interval_s = 0.0

        if isinstance(datasets, str):
            req = [x.strip() for x in datasets.split(",") if x.strip()]
        else:
            req = [str(x).strip() for x in datasets if str(x).strip()]

        self._state_key = None
        self._rng: Optional[random.Random] = None
        self._pool: List[dict] = []
        self._streams: Dict[str, _DatasetStream] = {}
        self._indexes: Dict[str, List[dict]] = {}
        self._ds_ptr = 0
        self._counter = 0
        self._sync_yes_counter = 0
        self._sync_no_counter = 0
        self._val_clips: List[dict] = []

        if self.split == "val":
            self.datasets = [VAL_DATASET_NAME]
            available = set(self._backend.list_datasets("pretrain"))
            if VAL_DATASET_NAME not in available:
                raise ValueError(
                    f"realtalk_val not available in {self.wds_dir or self.hf_repo}; available={sorted(available)}"
                )
            entries = self._backend.get_index("pretrain", VAL_DATASET_NAME)
            self._indexes[VAL_DATASET_NAME] = entries
            clips: List[dict] = []
            for shard in entries:
                for raw in self._backend.iter_shard_samples("pretrain", VAL_DATASET_NAME, shard):
                    if not _valid_raw(raw):
                        continue
                    clips.append(raw)
                    if len(clips) >= int(max_val_clips):
                        break
                if len(clips) >= int(max_val_clips):
                    break
            if not clips:
                raise ValueError(f"no valid vision+audio clips found in {VAL_DATASET_NAME}")
            clips.sort(key=_clip_id)
            if len(clips) > int(max_val_clips):
                clips = clips[: int(max_val_clips)]
            self._val_clips = clips
            if len(clips) < 2:
                raise ValueError("av_necessity val split requires at least 2 realtalk_val clips")
        else:
            if VAL_DATASET_NAME in req:
                raise ValueError(f"{VAL_DATASET_NAME} is held-out validation and cannot be used for train")
            available = set(self._backend.list_datasets("pretrain"))
            self.datasets = [d for d in req if d in available]
            if not self.datasets:
                raise ValueError(
                    f"No pretrain AV datasets available in {self.wds_dir or self.hf_repo}; "
                    f"requested={req} available={sorted(available)}"
                )
            for ds in self.datasets:
                self._indexes[ds] = self._backend.get_index("pretrain", ds)

    # ------------------------------------------------------------------
    @staticmethod
    def _filter_meta(meta: dict) -> bool:
        return bool(meta.get("has_vision", False)) and bool(meta.get("has_audio", False))

    def _global_worker(self) -> Tuple[int, int]:
        info = get_worker_info()
        wid = int(info.id) if info is not None else 0
        nw = int(info.num_workers) if info is not None else 1
        return self.rank * nw + wid, self.world_size * nw

    def _make_stream(self, ds: str, wg: int, tw: int, epoch: int = 0) -> _DatasetStream:
        stream = _DatasetStream(
            self._backend,
            "pretrain",
            ds,
            self._indexes.get(ds, []),
            wg,
            tw,
            filter_fn=self._filter_meta,
        )
        if epoch > 0 and len(stream.assigned) > 1:
            rng = random.Random(self.seed + 1009 * wg + 17 * self.rank + 97 * epoch + len(ds))
            order = list(range(len(stream.assigned)))
            rng.shuffle(order)
            stream.assigned = [stream.assigned[i] for i in order]
            stream._sample_filters = [stream._sample_filters[i] for i in order]
        return stream

    def _ensure_state(self) -> None:
        wg, tw = self._global_worker()
        key = (os.getpid(), wg, tw)
        if self._state_key == key and self._rng is not None:
            return
        self._state_key = key
        self._rng = random.Random(self.seed + 1009 * wg + 17 * self.rank)
        self._pool = []
        self._counter = 0
        self._ds_ptr = 0
        self._sync_yes_counter = 0
        self._sync_no_counter = 0
        self._ds_epochs = {ds: 0 for ds in self.datasets}
        self._streams = {ds: self._make_stream(ds, wg, tw, 0) for ds in self.datasets}

    def _reset_stream(self, ds: str) -> None:
        wg, tw = self._global_worker()
        epoch = int(self._ds_epochs.get(ds, 0)) + 1
        self._ds_epochs[ds] = epoch
        self._streams[ds] = self._make_stream(ds, wg, tw, epoch)

    def _next_raw_stream(self) -> Optional[dict]:
        n = len(self.datasets)
        if n == 0:
            return None
        for _ in range(n * 4):
            ds = self.datasets[self._ds_ptr % n]
            self._ds_ptr += 1
            stream = self._streams[ds]
            raw = stream.next_raw()
            if raw is None:
                if self._indexes.get(ds):
                    self._reset_stream(ds)
                    raw = self._streams[ds].next_raw()
            if raw is None:
                continue
            if _valid_raw(raw):
                return raw
        return None

    def _fill_pool(self, target: int) -> None:
        tries = 0
        max_tries = max(32, int(target) * 8)
        while len(self._pool) < int(target) and tries < max_tries:
            tries += 1
            raw = self._next_raw_stream()
            if raw is None:
                break
            self._pool.append(raw)

    def _refresh_slot(self, idx: int) -> None:
        raw = self._next_raw_stream()
        if raw is not None and 0 <= idx < len(self._pool):
            self._pool[idx] = raw
        elif 0 <= idx < len(self._pool):
            self._pool.pop(idx)

    @staticmethod
    def _distinct(a: dict, b: dict) -> bool:
        return _clip_id(a) != _clip_id(b) and _group_id(a) != _group_id(b)

    def _val_item(self, idx: int) -> dict:
        clips = self._val_clips
        N = len(clips)
        idx = int(idx) % (4 * N)
        if idx < 2 * N:
            task = "av_match"
            i = idx // 2
            positive = (idx % 2 == 0)
            primary = clips[i]
            if positive:
                partner = primary
                answer = AV_MATCH_TARGETS[1]
                shift_s = 0.0
            else:
                j = (i + 17) % N
                if j == i:
                    j = (i + 1) % N
                guard = 0
                while not self._distinct(primary, clips[j]) and guard < N:
                    j = (j + 1) % N
                    guard += 1
                if not self._distinct(primary, clips[j]):
                    raise RuntimeError("unable to find a distinct realtalk_val swap partner")
                partner = clips[j]
                answer = AV_MATCH_TARGETS[0]
                shift_s = 0.0
            prompt = AV_MATCH_PROMPTS[0]
        else:
            task = "av_sync"
            k = idx - 2 * N
            i = k // 2
            positive = (k % 2 == 0)
            primary = clips[i]
            partner = primary
            if positive:
                answer = AV_SYNC_TARGETS[1]
                shift_s = 0.0
            else:
                answer = AV_SYNC_TARGETS[0]
                shift_s = AV_SYNC_VAL_SHIFT_S if (i % 2 == 0) else -AV_SYNC_VAL_SHIFT_S
            prompt = AV_SYNC_PROMPTS[0]
        sample = build_necessity_sample(
            task=task,
            positive=positive,
            primary=primary,
            partner=partner,
            shift_s=shift_s,
            prompt=prompt,
            answer=answer,
            tokenizer=self.tokenizer,
            num_ticks=self.num_ticks,
            max_seq_len=self.max_seq_len,
            n_sensory=self.n_sensory,
            audio_num_layers=self.audio_num_layers,
            audio_tokens_per_tick=self.audio_tokens_per_tick,
            mp4_size=self.mp4_size,
            contiguous_text=self.contiguous_text,
            eos_id=int(getattr(self.tokenizer, "eos_token_id", 0) or 0),
            av_sync_mode=self.av_sync_mode,
            crop_variant=(i % 2),
        )
        if sample is None:
            raise RuntimeError(f"failed to build av_necessity val item {idx}")
        return sample

    def _train_item(self) -> dict:
        self._ensure_state()
        rng = self._rng
        target_pool = self.shuffle_buf
        attempts = 0
        while attempts < 64:
            attempts += 1
            self._fill_pool(target_pool)
            if not self._pool:
                raise RuntimeError("MimirWdsAvNecessityDataset exhausted: no valid vision+audio clips")
            slot = int(self._counter % 4)
            task = "av_match" if slot < 2 else "av_sync"
            positive = (slot % 2 == 0)
            p_idx = rng.randrange(len(self._pool))
            primary = self._pool[p_idx]
            partner = primary
            shift_s = 0.0
            crop_variant = None
            if task == "av_match":
                prompt = rng.choice(AV_MATCH_PROMPTS)
                if positive:
                    answer = AV_MATCH_TARGETS[1]
                else:
                    answer = AV_MATCH_TARGETS[0]
                    cands = [
                        j for j in range(len(self._pool))
                        if j != p_idx and self._distinct(primary, self._pool[j])
                    ]
                    if not cands:
                        for _ in range(64):
                            raw = self._next_raw_stream()
                            if raw is None:
                                break
                            self._pool.append(raw)
                            if self._distinct(primary, raw):
                                cands = [len(self._pool) - 1]
                                break
                    if not cands:
                        self._refresh_slot(p_idx)
                        continue
                    q_idx = rng.choice(cands)
                    partner = self._pool[q_idx]
            else:
                prompt = rng.choice(AV_SYNC_PROMPTS)
                if positive:
                    answer = AV_SYNC_TARGETS[1]
                    shift_s = 0.0
                    crop_variant = int(self._sync_yes_counter % 2)
                else:
                    answer = AV_SYNC_TARGETS[0]
                    shift_s = float(rng.choice(AV_SYNC_TRAIN_SHIFTS))
                    crop_variant = int(self._sync_no_counter % 2)

            sample = build_necessity_sample(
                task=task,
                positive=positive,
                primary=primary,
                partner=partner,
                shift_s=shift_s,
                prompt=prompt,
                answer=answer,
                tokenizer=self.tokenizer,
                num_ticks=self.num_ticks,
                max_seq_len=self.max_seq_len,
                n_sensory=self.n_sensory,
                audio_num_layers=self.audio_num_layers,
                audio_tokens_per_tick=self.audio_tokens_per_tick,
                mp4_size=self.mp4_size,
                contiguous_text=self.contiguous_text,
                eos_id=int(getattr(self.tokenizer, "eos_token_id", 0) or 0),
                av_sync_mode=self.av_sync_mode,
                crop_variant=crop_variant,
            )
            if sample is None:
                self._refresh_slot(p_idx)
                continue
            self._refresh_slot(p_idx)
            self._counter += 1
            if task == "av_sync":
                if positive:
                    self._sync_yes_counter += 1
                else:
                    self._sync_no_counter += 1
            return sample
        raise RuntimeError("MimirWdsAvNecessityDataset failed to build a valid sample after 64 attempts")

    def __getitem__(self, idx: int):
        if self.split == "val":
            return self._val_item(int(idx))
        return self._train_item()

    def __len__(self) -> int:
        if self.split == "val":
            return int(4 * len(self._val_clips))
        if self._explicit_length is not None:
            return max(1, int(self._explicit_length))
        est = 0
        for ds in self.datasets:
            est += int(sum(int(e.get("n_clips", 0) or 0) for e in self._indexes.get(ds, [])))
        return max(1, est * 4)

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_state_key"] = None
        st["_rng"] = None
        st["_pool"] = []
        st["_streams"] = {}
        return st

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._state_key = None
        self._rng = None
        self._pool = []
        self._streams = {}
