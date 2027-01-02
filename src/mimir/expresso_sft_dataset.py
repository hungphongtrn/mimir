"""Optional speaker-disjoint Expresso expressive-speech SFT hook (mimir-27, default OFF).

Reads local parquet shards with ONLY audio bytes + metadata columns:
    id, speaker_id, style, audio (struct<bytes, path>)
Never requests or stores the 'text' transcript column.

Strict speaker-disjoint split:
    train = {'ex01', 'ex02', 'ex03'}
    val   = {'ex04'}

Clean audio-only style classification QA:
    "What speaking style or emotion is expressed in this voice? Choose one:
     confused, default, enunciated, happy, laughing, narration, sad, whisper,
     emphasis.\nAnswer:" -> " {style}"
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .ssb_media import decode_audio_embedded_wav

EXPRESSO_TRAIN_SPEAKERS = frozenset({"ex01", "ex02", "ex03"})
EXPRESSO_VAL_SPEAKERS = frozenset({"ex04"})
EXPRESSO_ALLOWED_SPEAKERS = EXPRESSO_TRAIN_SPEAKERS | EXPRESSO_VAL_SPEAKERS
EXPRESSO_STYLES: Tuple[str, ...] = (
    "confused", "default", "enunciated", "happy", "laughing",
    "narration", "sad", "whisper", "emphasis",
)
EXPRESSO_STYLE_PROMPT = (
    "What speaking style or emotion is expressed in this voice? Choose one: "
    "confused, default, enunciated, happy, laughing, narration, sad, whisper, emphasis.\n"
    "Answer:"
)
EXPRESSO_ALLOWED_COLUMNS = frozenset({"id", "speaker_id", "style", "audio"})
EXPRESSO_FORBIDDEN_TEXT_COLUMNS = frozenset({"text", "transcript", "sentence", "raw_text", "normalized_text"})
assert not (EXPRESSO_TRAIN_SPEAKERS & EXPRESSO_VAL_SPEAKERS)


def iter_parquet_batches(path: Path, columns: Sequence[str], batch_size: int = 64):
    """Yield sanitized rows reading ONLY allowlisted Expresso columns (never 'text')."""
    import pyarrow.parquet as pq

    req = list(columns)
    bad = set(req) & EXPRESSO_FORBIDDEN_TEXT_COLUMNS
    if bad:
        raise AssertionError(f"Refusing to read forbidden Expresso columns: {sorted(bad)}")
    extra = set(req) - EXPRESSO_ALLOWED_COLUMNS
    if extra:
        raise AssertionError(f"Refusing to read non-allowlisted Expresso columns: {sorted(extra)}")
    pf = pq.ParquetFile(str(path))
    available = set(pf.schema_arrow.names)
    cols = [c for c in req if c in available]
    if "audio" not in cols:
        return
    for batch in pf.iter_batches(batch_size=int(batch_size), columns=cols):
        for row in batch.to_pylist():
            yield {k: v for k, v in row.items() if k in EXPRESSO_ALLOWED_COLUMNS}


def _schema_columns(path: Path) -> List[str]:
    import pyarrow.parquet as pq

    return list(pq.ParquetFile(str(path)).schema_arrow.names)


def _audio_bytes(media: Any, parquet_dir: Optional[Path] = None) -> Optional[bytes]:
    if media is None:
        return None
    if isinstance(media, dict):
        b = media.get("bytes")
        if b is not None:
            raw = bytes(b)
            return raw if raw else None
        p = media.get("path")
        if p and parquet_dir is not None:
            cand = Path(str(p))
            if not cand.is_absolute():
                cand = parquet_dir / cand
            if cand.is_file():
                raw = cand.read_bytes()
                return raw if raw else None
        return None
    if isinstance(media, (bytes, bytearray, memoryview)):
        raw = bytes(media)
        return raw if raw else None
    return None


def _build_contiguous_text(
    prompt_ids: Sequence[int], answer_ids: Sequence[int], eos_id: int
) -> Tuple[List[int], List[int]]:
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


def _fit_prompt_answer(
    prompt_ids: Sequence[int],
    answer_ids: Sequence[int],
    eos_id: int,
    *,
    desired_sensory_ticks: int,
    n_sensory: int,
    max_seq_len: int,
) -> Optional[Tuple[int, List[int], List[int], List[int], List[int]]]:
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    if not a:
        return None
    S = max(1, int(desired_sensory_ticks))
    while True:
        flat, labels = _build_contiguous_text(p, a, eos_id)
        total = S * (int(n_sensory) + 1) + len(flat)
        if flat and total <= int(max_seq_len):
            return S, flat, labels, p, a
        if S > 1:
            excess = total - int(max_seq_len)
            dec = max(1, (excess + (int(n_sensory) + 1) - 1) // (int(n_sensory) + 1))
            S = max(1, S - dec)
            continue
        excess = total - int(max_seq_len)
        if excess <= 0 and flat:
            return S, flat, labels, p, a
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


class ExpressoSftDataset(Dataset):
    """Speaker-disjoint audio-only Expresso style QA SFT dataset."""

    def __init__(
        self,
        expresso_dir: os.PathLike | str,
        tokenizer,
        *,
        split: str = "train",
        num_ticks: int = 20,
        max_seq_len: int = 1024,
        n_sensory: int = 10,
        audio_num_layers: int = 13,
        audio_tokens_per_tick: int = 6,
        max_seconds: float = 30.0,
        length: Optional[int] = None,
    ):
        if tokenizer is None:
            raise ValueError("ExpressoSftDataset requires a tokenizer")
        self.expresso_dir = Path(expresso_dir)
        self.tokenizer = tokenizer
        self.tok = tokenizer
        self.split = str(split).lower()
        if self.split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.allowed_speakers = (
            EXPRESSO_TRAIN_SPEAKERS if self.split == "train" else EXPRESSO_VAL_SPEAKERS
        )
        self.other_speakers = (
            EXPRESSO_VAL_SPEAKERS if self.split == "train" else EXPRESSO_TRAIN_SPEAKERS
        )
        self.num_ticks = int(num_ticks)
        self.max_seq_len = int(max_seq_len)
        self.n_sensory = int(n_sensory)
        self.audio_num_layers = int(audio_num_layers)
        self.audio_tokens_per_tick = int(audio_tokens_per_tick)
        self.max_seconds = float(max_seconds)
        self._decode_cache: Dict[str, Tuple[torch.Tensor, int]] = {}

        if not self.expresso_dir.is_dir():
            raise FileNotFoundError(f"Expresso dir not found: {self.expresso_dir}")
        parquet_files = sorted(p for p in self.expresso_dir.rglob("*.parquet") if p.is_file())
        if not parquet_files:
            raise FileNotFoundError(f"No Expresso parquet shards found under {self.expresso_dir}")
        records: List[dict] = []
        seen = set()
        for pf in parquet_files:
            for row in iter_parquet_batches(pf, ("id", "speaker_id", "style", "audio")):
                for forbidden in EXPRESSO_FORBIDDEN_TEXT_COLUMNS:
                    if forbidden in row:
                        raise AssertionError(f"Forbidden Expresso column reached loader: {forbidden}")
                if set(row.keys()) - EXPRESSO_ALLOWED_COLUMNS:
                    raise AssertionError(f"Unexpected Expresso keys: {sorted(set(row.keys()) - EXPRESSO_ALLOWED_COLUMNS)}")
                spk = str(row.get("speaker_id", "") or "").strip().lower()
                if spk in self.other_speakers:
                    continue  # strict speaker-disjoint split
                if spk not in self.allowed_speakers:
                    continue
                style = str(row.get("style", "") or "").strip().lower()
                if style not in EXPRESSO_STYLES:
                    continue
                rid = str(row.get("id", "") or "").strip()
                if not rid:
                    rid = f"{spk}:{style}:{len(records)}"
                if rid in seen:
                    continue
                raw = _audio_bytes(row.get("audio"), pf.parent)
                if raw is None:
                    continue
                seen.add(rid)
                records.append({
                    "id": rid,
                    "speaker_id": spk,
                    "style": style,
                    "audio_bytes": raw,
                })
        if not records:
            raise ValueError(
                f"No usable Expresso {self.split} records (speakers={sorted(self.allowed_speakers)}) under {self.expresso_dir}"
            )
        self.records = records
        self.length = max(1, int(length) if length else len(self.records))

    def __len__(self) -> int:
        return self.length

    def _decode_record(self, rec: dict) -> Tuple[torch.Tensor, int]:
        rid = rec["id"]
        if rid in self._decode_cache:
            return self._decode_cache[rid]
        wav = decode_audio_embedded_wav(
            rec["audio_bytes"], max_seconds=self.max_seconds, fps=2.0,
        )
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        avail = int(wav.size) // 8000
        S = min(int(self.num_ticks), max(0, avail))
        if S <= 0:
            raise ValueError(f"decoded zero ticks for Expresso {rid}")
        wav_t = torch.from_numpy(wav[: S * 8000].copy()).to(torch.float32).contiguous()
        out = (wav_t, S)
        self._decode_cache[rid] = out
        return out

    def __getitem__(self, idx: int):
        n = len(self.records)
        start = int(idx) % n
        last_err = None
        for off in range(min(n, 8)):
            rec = self.records[(start + off) % n]
            try:
                wav, avail_S = self._decode_record(rec)
            except Exception as exc:
                last_err = exc
                continue
            prompt = EXPRESSO_STYLE_PROMPT
            answer = " " + rec["style"]
            pids = [int(x) for x in self.tokenizer.encode(prompt, add_special_tokens=False)]
            aids = [int(x) for x in self.tokenizer.encode(answer, add_special_tokens=False)]
            if not aids:
                continue
            eos_id = int(getattr(self.tokenizer, "eos_token_id", 0) or 0)
            fitted = _fit_prompt_answer(
                pids, aids, eos_id,
                desired_sensory_ticks=min(int(self.num_ticks), int(avail_S)),
                n_sensory=self.n_sensory,
                max_seq_len=self.max_seq_len,
            )
            if fitted is None:
                continue
            S, flat, labels, p_used, a_used = fitted
            S = min(int(S), int(avail_S))
            if S <= 0:
                continue
            w = wav[: S * 8000].contiguous()
            return {
                "dataset": "expresso",
                "task": "expresso_style",
                "qa_kind": "style",
                "clip_id": f"expresso:{rec['id']}",
                "speaker_id": rec["speaker_id"],
                "style": rec["style"],
                "prompt": prompt,
                "answer": answer,
                "prompt_ids": list(p_used),
                "answer_ids": list(a_used),
                "frames": None,
                "wav": w,
                "v_patches": None,
                "a_feats": None,
                "ticks_per_clip": int(S + 1),
                "sensory_ticks": int(S),
                "tick_text_ids": [[] for _ in range(int(S))] + [flat],
                "tick_text_label_ids": [[-100] for _ in range(int(S))] + [labels],
                "contiguous_text_label_ids": labels,
                "drop_v": True,
                "drop_a": False,
                "text_only": False,
                "skip_aux_flow": False,
                "audio_num_layers": int(self.audio_num_layers),
                "audio_tokens_per_tick": int(self.audio_tokens_per_tick),
                "n_answer_tokens": len(a_used),
                "n_prompt_tokens": len(p_used),
            }
        raise RuntimeError(f"ExpressoSftDataset failed to build item {idx}: {last_err}")

    def iter_forever(self, start_index: int = 0):
        """Infinite epoch-resetting train iteration."""
        idx = int(start_index)
        while True:
            yield self[idx]
            idx += 1


ExpressoStyleSftDataset = ExpressoSftDataset
ExpressoSFTDataset = ExpressoSftDataset
