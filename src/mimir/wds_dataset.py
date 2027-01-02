"""Native local + Hugging Face streaming WebDataset loader for Mimir.

Consumes the standardized schema_version=1 WebDataset written by
`scripts/pack_mimir_wds.py` (src/mimir/wds_format.py):

  - Local directory (`--wds-dir`) or private HF dataset repo
    (`--wds-hf-repo`) via direct HTTPS tarfile streaming (`mode="r|"`),
    optional `Authorization: Bearer <token>` header for private repos.
  - PyTorch DataLoader multi-worker + DDP rank sharding without overlap.
  - Per-worker raw-sample shuffle buffer (media is decoded only on pop).
  - On-the-fly tokenization of raw UTF-8 `tick_text` strings.
  - Pretrain (`MimirWdsPretrainDataset`), held-out VAL
    (`MimirWdsValDataset`) and SFT multi-QA (`MimirWdsSftDataset`) loaders.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from mimir import wds_format as wf

DEFAULT_PRETRAIN_DATASETS = (
    "realtalk",
    "multidialog",
    "seamless_interaction",
    "finevideo",
)
DEFAULT_SFT_DATASETS = ("omnivideo", "meld", "smol_smoltalk")
DATASET_ALIASES = {"text_inst": "smol_smoltalk", "text_smoltalk": "smol_smoltalk"}


# ---------------------------------------------------------------------------
# Token / HTTP helpers
# ---------------------------------------------------------------------------
def resolve_hf_token(token: Optional[str] = None) -> Optional[str]:
    if token:
        return str(token)
    for env in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env)
        if val:
            return val
    try:
        from huggingface_hub import get_token

        tok = get_token()
        if tok:
            return str(tok)
    except Exception:
        pass
    return None


def _auth_headers(token: Optional[str]) -> Dict[str, str]:
    headers = {"User-Agent": "mimir-wds"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _hf_url(repo_id: str, filename: str, base_url: Optional[str] = None) -> str:
    filename = str(filename).lstrip("/")
    if base_url:
        return base_url.rstrip("/") + "/" + urllib.parse.quote(filename, safe="/")
    try:
        from huggingface_hub import hf_hub_url

        return hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    except Exception:
        return f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(filename, safe='/')}"


def _open_url(url: str, token: Optional[str], timeout: float = 120.0):
    req = urllib.request.Request(url, headers=_auth_headers(token))
    return urllib.request.urlopen(req, timeout=timeout)


def _read_url_bytes(url: str, token: Optional[str], timeout: float = 120.0) -> bytes:
    with _open_url(url, token, timeout=timeout) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# Backends: local filesystem and direct HTTPS HF streaming
# ---------------------------------------------------------------------------
def _scan_tar_meta_local(path: Path, split: Optional[str] = None) -> dict:
    clip_ids: List[str] = []
    groups: List[str] = []
    n_qas = 0
    ds = None
    task = None
    try:
        with tarfile.open(str(path), mode="r:") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                _, ext = wf._split_member_name(m.name)
                if ext != ".json":
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                try:
                    meta = json.loads(f.read().decode("utf-8"))
                except Exception:
                    continue
                cid = str(meta.get("clip_id", ""))
                clip_ids.append(cid)
                groups.append(str(meta.get("group_id", cid)))
                n_qas += len(meta.get("qas") or [])
                ds = ds or meta.get("dataset")
                task = task or meta.get("task")
    except Exception:
        pass
    import re

    mseq = re.search(r"-(\d+)\.tar$", path.name)
    return {
        "file": path.name,
        "shard": int(mseq.group(1)) if mseq else 0,
        "split": split or ("val" if path.name.startswith("val-") else "train"),
        "dataset": ds,
        "task": task,
        "n_clips": len(clip_ids),
        "n_qas": int(n_qas),
        "clip_ids": clip_ids,
        "groups": groups,
        "size_bytes": path.stat().st_size,
        "sha256": "",
    }


class LocalWdsBackend:
    supports_refresh = True

    def __init__(self, root: os.PathLike | str):
        self.root = Path(root)

    def __repr__(self):
        return f"LocalWdsBackend({self.root})"

    def _dataset_dir(self, task: str, dataset: str) -> Optional[Path]:
        cands = [
            self.root / task / dataset,
            self.root / dataset,
            self.root / task,
            self.root,
        ]
        for c in cands:
            if not c.is_dir():
                continue
            if c.name == dataset or c == self.root or (c / "index.json").exists() or list(c.glob("*.tar")):
                if list(c.glob("*.tar")) or list(c.glob("index*.json")):
                    return c
        return None

    def list_datasets(self, task: str) -> List[str]:
        out: List[str] = []
        tdir = self.root / task
        if not tdir.is_dir() and self.root.name == task:
            tdir = self.root
        if tdir.is_dir():
            for d in sorted(p for p in tdir.iterdir() if p.is_dir()):
                if list(d.glob("*.tar")) or list(d.glob("index*.json")):
                    out.append(d.name)
        if not out:
            # root itself may point at one dataset directory
            if list(self.root.glob("*.tar")) or list(self.root.glob("index*.json")):
                out.append(self.root.name)
        return out

    def get_index(self, task: str, dataset: str) -> List[dict]:
        d = self._dataset_dir(task, dataset)
        if d is None:
            return []
        entries, _, _, _ = wf._load_indexes_for_dir(d)
        entries = [dict(e) for e in entries]
        seen = {str(e.get("file", "")) for e in entries}
        # Also merge newly committed shards that are present on disk but not yet
        # reflected in index.json (partial writers / merge in progress). Only
        # *.tar matches are considered, so in-progress *.tar.tmp files are ignored.
        for p in sorted(d.glob("*.tar")):
            if p.name in seen:
                continue
            entries.append(_scan_tar_meta_local(p))
            seen.add(p.name)
        entries.sort(key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))))
        return entries

    def iter_shard_samples(self, task: str, dataset: str, shard: dict) -> Iterator[dict]:
        d = self._dataset_dir(task, dataset)
        if d is None:
            return
        path = d / str(shard["file"])
        if not path.exists():
            return
        with open(path, "rb") as f:
            yield from wf.iter_tar_samples_fileobj(f, mode="r|")


class HfWdsBackend:
    """Direct HTTPS tar streaming from a (private-by-default) HF dataset repo."""

    supports_refresh = False

    def __init__(
        self,
        repo_id: str,
        token: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.repo_id = str(repo_id)
        self.token = resolve_hf_token(token)
        self.base_url = base_url.rstrip("/") if base_url else None
        self._manifest: Optional[dict] = None

    def __repr__(self):
        return f"HfWdsBackend({self.repo_id})"

    def _url(self, rel_path: str) -> str:
        return _hf_url(self.repo_id, rel_path, base_url=self.base_url)

    def _try_read(self, rel_path: str) -> Optional[bytes]:
        try:
            return _read_url_bytes(self._url(rel_path), self.token)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return None
            raise
        except Exception:
            return None

    def _rel_prefix(self, task: str, dataset: str) -> str:
        # Standard repo layout puts files under <task>/<dataset>/ (upload strips
        # nothing because wds_dir root contains pretrain/ and sft/).
        return f"{task}/{dataset}"

    def load_manifest(self) -> Optional[dict]:
        if self._manifest is not None:
            return self._manifest
        raw = self._try_read("manifest.json")
        if raw is not None:
            try:
                self._manifest = json.loads(raw.decode("utf-8"))
                return self._manifest
            except Exception:
                pass
        return None

    def list_datasets(self, task: str) -> List[str]:
        man = self.load_manifest()
        out: List[str] = []
        if isinstance(man, dict) and isinstance(man.get("datasets"), dict):
            prefix = f"{task}/"
            for key in sorted(man["datasets"].keys()):
                if key.startswith(prefix):
                    out.append(key[len(prefix):])
        if out:
            return out
        # Fallback: list repo files via huggingface_hub API when online.
        try:
            from huggingface_hub import HfApi

            files = HfApi(token=self.token).list_repo_files(self.repo_id, repo_type="dataset")
            prefix = f"{task}/"
            names = set()
            for f in files:
                if f.startswith(prefix) and "/" in f[len(prefix):]:
                    names.add(f[len(prefix):].split("/", 1)[0])
            return sorted(names)
        except Exception:
            return []

    def _load_index_file(self, rel_dir: str) -> Optional[dict]:
        for name in ("index.json",):
            raw = self._try_read(f"{rel_dir}/{name}".lstrip("/"))
            if raw is not None:
                try:
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    pass
        # Try partition indexes only if listable (best effort).
        try:
            from huggingface_hub import HfApi

            files = HfApi(token=self.token).list_repo_files(self.repo_id, repo_type="dataset")
            entries: List[dict] = []
            any_found = False
            for f in files:
                if f.startswith(rel_dir + "/index") and f.endswith(".json"):
                    raw = self._try_read(f)
                    if raw is None:
                        continue
                    obj = json.loads(raw.decode("utf-8"))
                    entries.extend(obj.get("shards", []))
                    any_found = True
            if any_found:
                return {"shards": entries}
        except Exception:
            pass
        return None

    def get_index(self, task: str, dataset: str) -> List[dict]:
        rel_dir = self._rel_prefix(task, dataset)
        obj = self._load_index_file(rel_dir)
        if obj is not None:
            entries = [dict(e) for e in obj.get("shards", []) if isinstance(e, dict)]
            # Attach dataset/task if omitted by compact manifest/index.
            for e in entries:
                e.setdefault("dataset", dataset)
                e.setdefault("task", task)
            if entries:
                return entries
        # Fallback: use manifest shard list (no clip ids/groups) or list files.
        man = self.load_manifest()
        if isinstance(man, dict) and isinstance(man.get("datasets"), dict):
            d = man["datasets"].get(f"{task}/{dataset}") or man["datasets"].get(dataset)
            if isinstance(d, dict) and d.get("shards"):
                entries = [dict(e) for e in d["shards"] if isinstance(e, dict)]
                for e in entries:
                    e.setdefault("dataset", dataset)
                    e.setdefault("task", task)
                return entries
        # Last resort: HfApi listing of tar files.
        try:
            from huggingface_hub import HfApi

            files = HfApi(token=self.token).list_repo_files(self.repo_id, repo_type="dataset")
            entries = []
            for f in sorted(files):
                if f.startswith(rel_dir + "/") and f.endswith(".tar"):
                    fname = f.rsplit("/", 1)[-1]
                    entries.append({"file": fname, "dataset": dataset, "task": task})
            return entries
        except Exception:
            return []

    def iter_shard_samples(self, task: str, dataset: str, shard: dict) -> Iterator[dict]:
        rel = f"{self._rel_prefix(task, dataset)}/{shard['file']}"
        url = self._url(rel)
        resp = _open_url(url, self.token)
        try:
            yield from wf.iter_tar_samples_fileobj(resp, mode="r|")
        finally:
            try:
                resp.close()
            except Exception:
                pass


def make_backend(
    wds_dir: Optional[os.PathLike | str] = None,
    hf_repo: Optional[str] = None,
    *,
    hf_token: Optional[str] = None,
    base_url: Optional[str] = None,
):
    if wds_dir:
        return LocalWdsBackend(wds_dir)
    if hf_repo:
        return HfWdsBackend(hf_repo, token=hf_token, base_url=base_url)
    raise ValueError("one of wds_dir or hf_repo is required")


# ---------------------------------------------------------------------------
# Sample builders (tokenization happens on the fly)
# ---------------------------------------------------------------------------
def tokenize_tick_text(
    tok,
    tick_text: Sequence[str],
    num_ticks: int,
    preserve_leading_space: bool = False,
) -> List[List[int]]:
    """Tokenize raw per-tick text strings into token-id chunks.

    When preserve_leading_space=False (default, legacy v12/v14/v14.5 behavior)
    every tick string is encoded exactly as stored. When True, non-first words/
    ticks get a natural BPE leading space (matching SmolLM2's word-boundary
    tokenization of concatenated text) without stripping any stored whitespace.
    """
    out: List[List[int]] = []
    emitted_text = False
    for t in range(int(num_ticks)):
        s = str(tick_text[t]) if t < len(tick_text) and tick_text[t] is not None else ""
        if not s.strip():
            out.append([])
            continue
        if preserve_leading_space:
            if emitted_text and not s[0].isspace():
                s = " " + s
            emitted_text = True
        out.append([int(x) for x in tok.encode(s, add_special_tokens=False)])
    return out


def _decode_meta_media(meta: dict, raw: dict, *, mp4_size: int = 224) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    frames = None
    wav = None
    has_v = bool(meta.get("has_vision", False))
    has_a = bool(meta.get("has_audio", False))
    T = int(meta.get("num_ticks", 0) or 0)
    if has_v and raw.get("mp4") is not None:
        try:
            frames = wf.decode_mp4_frames(raw["mp4"], target_size=mp4_size)
        except Exception:
            frames = None
    if has_a and raw.get("flac") is not None:
        try:
            n_samp = max(1, T) * wf.WDS_SAMPLES_PER_TICK
            arr = wf.decode_flac_16k(raw["flac"], target_samples=n_samp)
            wav = torch.from_numpy(np.asarray(arr, dtype=np.float32).copy())
        except Exception:
            wav = None
    return frames, wav


def build_pretrain_sample(
    raw: dict,
    tok,
    *,
    mp4_size: int = 224,
    preserve_leading_space: bool = False,
) -> Optional[dict]:
    meta = raw.get("meta")
    if not isinstance(meta, dict):
        return None
    try:
        wf.validate_sample_meta(meta)
    except Exception:
        return None
    num_ticks = int(meta["num_ticks"])
    task = str(meta.get("task", "pretrain"))
    if task != "pretrain":
        # SFT/text rows are not part of the pretraining stream unless packed as pretrain.
        return None
    frames, wav = _decode_meta_media(meta, raw, mp4_size=mp4_size)
    tick_strings = list(meta.get("tick_text") or [])
    tick_ids = tokenize_tick_text(
        tok, tick_strings, num_ticks, preserve_leading_space=preserve_leading_space
    )
    has_v = bool(meta.get("has_vision", False)) and frames is not None
    has_a = bool(meta.get("has_audio", False)) and wav is not None
    ds = str(meta.get("dataset", ""))
    is_rt = ds in ("realtalk", "realtalk_val") or (has_v and has_a)
    return {
        "dataset": ds,
        "clip_id": str(meta.get("clip_id", raw.get("key", ""))),
        "frames": frames if has_v else None,
        "wav": wav if has_a else torch.zeros(num_ticks * wf.WDS_SAMPLES_PER_TICK, dtype=torch.float32),
        "num_ticks": num_ticks,
        "tick_text": tick_ids,
        "is_rt": bool(is_rt),
        "drop_a": bool(not has_a),
        "pure_text": bool(not has_v and not has_a),
        "schema_version": int(meta.get("schema_version", wf.SCHEMA_VERSION)),
    }


# ---- SFT text packing (exact same math as train_v12_sft_stage15.py) ----
def _chunk_ids(ids: List[int], k: int) -> List[List[int]]:
    if not ids:
        return []
    return [list(ids[i : i + k]) for i in range(0, len(ids), k)]


def _build_sft_text_ticks(
    prompt_ids: List[int],
    answer_ids: List[int],
    eos_id: int,
    max_w_per_tick: int = 16,
) -> Tuple[List[List[int]], List[List[int]]]:
    if max_w_per_tick <= 0:
        raise ValueError("max_w_per_tick must be positive")
    prompt_ids = [int(t) for t in prompt_ids]
    answer_ids = [int(t) for t in answer_ids]
    if not answer_ids:
        return [], []
    flat = prompt_ids + answer_ids
    p_len = len(prompt_ids)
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
            gidx = g0 + i + 1
            if gidx >= p_len:
                labels[1 + i] = c[i + 1]
        if ci == len(chunks) - 1:
            labels[L] = int(eos_id)
        tick_tokens.append(c)
        tick_labels.append(labels)
    return tick_tokens, tick_labels


def _text_ticks_seq_len(sensory_ticks: int, ticks: List[List[int]], n_sensory: int = 28) -> int:
    return (sensory_ticks + len(ticks)) * (n_sensory + 1) + sum(len(c) for c in ticks)


def fit_sft_example(
    prompt_ids: List[int],
    answer_ids: List[int],
    eos_id: int,
    max_seq_len: int = 1024,
    desired_sensory_ticks: int = 20,
    n_sensory: int = 28,
    max_w_per_tick: int = 16,
) -> Optional[Tuple[int, List[List[int]], List[List[int]], List[int], List[int]]]:
    if not answer_ids:
        return None
    p = [int(t) for t in prompt_ids]
    a = [int(t) for t in answer_ids]
    desired = max(0, int(desired_sensory_ticks))
    min_s = 0 if desired == 0 else 1
    S = max(min_s, desired)
    while True:
        ticks, labels = _build_sft_text_ticks(p, a, eos_id, max_w_per_tick)
        total = _text_ticks_seq_len(S, ticks, n_sensory=n_sensory)
        if ticks and total <= max_seq_len:
            return S, ticks, labels, p, a
        if S > min_s:
            excess = total - max_seq_len
            dec = max(1, (excess + (n_sensory + 1) - 1) // (n_sensory + 1))
            S = max(min_s, S - dec)
            continue
        excess = total - max_seq_len
        if excess <= 0 and ticks:
            return S, ticks, labels, p, a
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


def _stable_u64(text: str) -> int:
    return int(hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:16], 16)


def is_val_group(key: str, val_frac: float) -> bool:
    if val_frac <= 0.0:
        return False
    return (_stable_u64(key) % 100000) < int(val_frac * 100000)


def _select_media_ticks(
    frames: Optional[torch.Tensor],
    wav: Optional[torch.Tensor],
    S: int,
    T: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if S <= 0:
        return None, None
    if T <= 0:
        return frames, wav
    if S >= T:
        return frames, wav
    if S == 1:
        idxs = [T // 2]
    else:
        idxs = sorted({int(round(k * (T - 1) / float(S - 1))) for k in range(S)})
        while len(idxs) < S:
            idxs.append(idxs[-1])
        idxs = idxs[:S]
    fr_s = frames[idxs].contiguous() if frames is not None else None
    wav_s = None
    if wav is not None:
        chunks = []
        for i in idxs:
            ii = min(i, max(0, T - 1))
            chunks.append(wav[ii * wf.WDS_SAMPLES_PER_TICK : (ii + 1) * wf.WDS_SAMPLES_PER_TICK])
        wav_s = torch.cat(chunks, dim=0).contiguous() if chunks else None
    return fr_s, wav_s


def build_sft_sample(
    raw: dict,
    tok,
    *,
    num_ticks: int = 20,
    max_seq_len: int = 1024,
    max_w_per_tick: int = 16,
    n_sensory: int = 28,
    audio_num_layers: int = 1,
    audio_tokens_per_tick: int = 24,
    qa_index: Optional[int] = None,
    mp4_size: int = 224,
    contiguous_text: bool = False,
) -> Optional[dict]:
    meta = raw.get("meta")
    if not isinstance(meta, dict):
        return None
    try:
        wf.validate_sample_meta(meta)
    except Exception:
        return None
    qas = meta.get("qas") or []
    if not qas:
        return None
    if qa_index is None:
        qa_index = 0
    qa = qas[int(qa_index) % len(qas)]
    prompt = str(qa.get("prompt", ""))
    answer = str(qa.get("answer", ""))
    if not prompt.strip() or not answer.strip():
        return None
    pids = [int(x) for x in tok.encode(prompt, add_special_tokens=False)]
    aids = [int(x) for x in tok.encode(answer, add_special_tokens=False)]
    if not aids:
        return None
    eos_id = int(getattr(tok, "eos_token_id", 0) or 0)
    task = str(meta.get("task", "sft"))
    has_meta_v = bool(meta.get("has_vision", False))
    has_meta_a = bool(meta.get("has_audio", False))
    text_only = (task == "text_sft") or (not has_meta_v and not has_meta_a)
    desired = 0 if text_only else int(min(max(1, num_ticks), max(1, int(meta.get("num_ticks", 0) or num_ticks))))
    contig_labels = None
    if contiguous_text:
        p = [int(t) for t in pids]
        a = [int(t) for t in aids]
        desired_s = max(0, int(desired))
        min_s = 0 if desired_s == 0 else 1
        S = max(min_s, desired_s)
        while True:
            flat = p + a
            labels = [-100] * len(flat)
            start = max(0, len(p) - 1)
            for j in range(start, len(flat) - 1):
                labels[j] = flat[j + 1]
            if start < len(flat):
                labels[-1] = int(eos_id)
            total = S * (int(n_sensory) + 1) + len(flat)
            if flat and total <= int(max_seq_len):
                break
            if S > min_s:
                excess = total - int(max_seq_len)
                dec = max(1, (excess + (int(n_sensory) + 1) - 1) // (int(n_sensory) + 1))
                S = max(min_s, S - dec)
                continue
            excess = total - int(max_seq_len)
            if excess <= 0 and flat:
                break
            if len(p) > 16:
                p = p[: max(16, len(p) - max(1, excess // 2))]
            elif len(a) > 1:
                a = a[: max(1, len(a) - max(1, excess // 2))]
            elif len(p) > 1:
                p = p[: max(1, len(p) - max(1, excess // 2))]
            else:
                return None
        text_tokens = [flat]
        text_labels = [labels]
        contig_labels = list(labels)
        p_used, a_used = p, a
    else:
        fitted = fit_sft_example(
            pids, aids, eos_id,
            max_seq_len=int(max_seq_len),
            desired_sensory_ticks=desired,
            n_sensory=int(n_sensory),
            max_w_per_tick=int(max_w_per_tick),
        )
        if fitted is None:
            return None
        S, text_tokens, text_labels, p_used, a_used = fitted
    frames = None
    wav = None
    if not text_only:
        T = int(meta.get("num_ticks", 0) or 0)
        fr_all, wav_all = _decode_meta_media(meta, raw, mp4_size=mp4_size)
        frames, wav = _select_media_ticks(fr_all, wav_all, S, T)
        if frames is None and wav is None:
            return None
    drop_v = frames is None
    drop_a = wav is None
    total_ticks = S + len(text_tokens)
    tick_text_ids = [[] for _ in range(S)] + text_tokens
    tick_labels = [[-100] for _ in range(S)] + text_labels
    ds = str(meta.get("dataset", ""))
    return {
        "dataset": ds,
        "clip_id": str(meta.get("clip_id", raw.get("key", ""))),
        "qa_id": str(qa.get("id", "")),
        "frames": frames,
        "wav": wav,
        "v_patches": None,
        "a_feats": None,
        "ticks_per_clip": total_ticks,
        "sensory_ticks": S,
        "tick_text_ids": tick_text_ids,
        "tick_text_label_ids": tick_labels,
        "contiguous_text_label_ids": contig_labels,
        "drop_v": bool(drop_v),
        "drop_a": bool(drop_a),
        "text_only": bool(total_ticks > 0 and S == 0),
        "audio_num_layers": int(audio_num_layers),
        "audio_tokens_per_tick": int(audio_tokens_per_tick),
        "n_answer_tokens": len(a_used),
        "n_prompt_tokens": len(p_used),
    }


# ---------------------------------------------------------------------------
# Streaming dataset base with DDP rank + DataLoader worker sharding
# ---------------------------------------------------------------------------
class _DatasetStream:
    """Iterates samples across assigned shards preserving deterministic order.

    Supports rolling discovery of newly committed shards via sync_entries():
    new shards are appended after already queued ones without replaying earlier
    shards, preserving the existing DDP/worker sharding scheme.
    """

    def __init__(
        self,
        backend,
        task: str,
        dataset: str,
        entries: List[dict],
        worker_global: int,
        total_workers: int,
        *,
        filter_fn=None,
    ):
        self.backend = backend
        self.task = task
        self.dataset = dataset
        self.worker_global = int(worker_global)
        self.total_workers = max(1, int(total_workers))
        self.filter_fn = filter_fn
        self.assigned: List[dict] = []
        self._sample_filters: List[bool] = []
        self.sample_shard_filter = False
        self._known_files: set = set()
        self._pos = 0
        self._gen: Optional[Iterator[dict]] = None
        self.exhausted = False
        self.sync_entries(entries)

    def sync_entries(self, entries: List[dict]) -> List[str]:
        """Append newly discovered shards assigned to this worker; return new files."""
        entries = sorted(
            entries,
            key=lambda e: (int(e.get("shard", 0)), str(e.get("file", ""))),
        )
        all_files = {str(e.get("file", "")) for e in entries}
        new_files = [e for e in entries if str(e.get("file", "")) not in self._known_files]
        if not new_files:
            return []
        new_names = {str(e.get("file", "")) for e in new_files}
        self._known_files.update(all_files)
        added: List[str] = []
        for pos, e in enumerate(entries):
            fname = str(e.get("file", ""))
            if fname not in new_names:
                continue
            if len(entries) >= self.total_workers and self.total_workers > 1:
                if pos % self.total_workers != self.worker_global:
                    continue
                sample_filter = False
            else:
                sample_filter = self.total_workers > 1
            self.assigned.append(e)
            self._sample_filters.append(sample_filter)
            added.append(fname)
        if added:
            self.sample_shard_filter = any(self._sample_filters)
            # New work became available after a prior pass finished: resume.
            self.exhausted = False
        return added

    def _raw_iter(self) -> Iterator[dict]:
        while self._pos < len(self.assigned):
            idx = self._pos
            shard = self.assigned[idx]
            sample_filter = self._sample_filters[idx]
            self._pos += 1
            for raw in self.backend.iter_shard_samples(self.task, self.dataset, shard):
                meta = raw.get("meta")
                if not isinstance(meta, dict):
                    continue
                cid = str(meta.get("clip_id", raw.get("key", "")))
                if sample_filter:
                    if (_stable_u64(cid) % self.total_workers) != self.worker_global:
                        continue
                if self.filter_fn is not None and not self.filter_fn(meta):
                    continue
                yield raw

    def next_raw(self) -> Optional[dict]:
        if self.exhausted:
            return None
        while True:
            if self._gen is None:
                self._gen = self._raw_iter()
            try:
                return next(self._gen)
            except StopIteration:
                self._gen = None
                self.exhausted = True
                return None
            except Exception:
                self._gen = None
                self.exhausted = True
                return None


class _WdsBaseDataset(Dataset):
    """Base class implementing shuffle buffer + DDP/worker sharding."""

    backend_cls = None

    def __init__(
        self,
        *,
        wds_dir: Optional[os.PathLike | str] = None,
        hf_repo: Optional[str] = None,
        task: str = "pretrain",
        datasets: Optional[Sequence[str]] = None,
        mix: Optional[Dict[str, float] | str] = None,
        split: str = "train",
        shuffle_buf: int = 256,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        hf_token: Optional[str] = None,
        base_url: Optional[str] = None,
        length: Optional[int] = None,
        prebuilt_backend=None,
        refresh_interval_s: float = 60.0,
    ):
        self.wds_dir = str(wds_dir) if wds_dir else None
        self.hf_repo = str(hf_repo) if hf_repo else None
        self.task = str(task)
        self.split = str(split)
        self.shuffle_buf = max(0, int(shuffle_buf))
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.hf_token = hf_token
        self.base_url = base_url
        self._backend = prebuilt_backend if prebuilt_backend is not None else make_backend(
            wds_dir, hf_repo, hf_token=hf_token, base_url=base_url
        )
        self.refresh_interval_s = max(0.0, float(refresh_interval_s))
        if not getattr(self._backend, "supports_refresh", False):
            self.refresh_interval_s = 0.0
        self._explicit_length = length
        weights = self._parse_weights(datasets, mix)
        available = set(self._backend.list_datasets(self.task))
        self.weights: "OrderedDict[str, float]" = OrderedDict()
        for name, w in weights.items():
            can = name if name in available else DATASET_ALIASES.get(name, name)
            if can not in available:
                continue
            if w > 0:
                self.weights[can] = self.weights.get(can, 0.0) + float(w)
        if not self.weights:
            raise ValueError(
                f"No WDS datasets available for task={self.task} in "
                f"{self.wds_dir or self.hf_repo}; requested={list(weights)} available={sorted(available)}"
            )
        self.datasets = list(self.weights.keys())
        self._indexes: Dict[str, List[dict]] = {}
        for ds in self.datasets:
            self._indexes[ds] = self._backend.get_index(self.task, ds)
        self._state_key = None
        self._streams: Dict[str, _DatasetStream] = {}
        self._buffer: List[dict] = []
        self._rng: Optional[random.Random] = None
        self._last_refresh_t: Dict[str, float] = {}
        self._names: List[str] = []
        self._cum_w: List[float] = []
        acc = 0.0
        for k in self.datasets:
            acc += self.weights[k]
            self._cum_w.append(acc)
            self._names.append(k)
        self._total_w = acc

    @staticmethod
    def _parse_weights(datasets, mix) -> "OrderedDict[str, float]":
        out: "OrderedDict[str, float]" = OrderedDict()
        if isinstance(mix, dict):
            for k, v in mix.items():
                out[str(k)] = float(v)
            return out
        if isinstance(mix, str) and mix.strip():
            for part in mix.split(","):
                part = part.strip()
                if not part:
                    continue
                if ":" in part:
                    name, w = part.rsplit(":", 1)
                    out[name.strip()] = float(w)
                else:
                    out[part] = 1.0
            return out
        if datasets is None:
            return OrderedDict((n, 1.0) for n in DEFAULT_PRETRAIN_DATASETS)
        if isinstance(datasets, str):
            names = [x.strip() for x in datasets.split(",") if x.strip()]
        else:
            names = [str(x).strip() for x in datasets if str(x).strip()]
        return OrderedDict((n, 1.0) for n in names)

    def _global_worker(self) -> Tuple[int, int]:
        info = get_worker_info()
        wid = int(info.id) if info is not None else 0
        nw = int(info.num_workers) if info is not None else 1
        return self.rank * nw + wid, self.world_size * nw

    def _filter_fn_for_split(self, meta: dict) -> bool:
        return True

    def _ensure_state(self):
        wg, tw = self._global_worker()
        key = (os.getpid(), wg, tw)
        if self._state_key == key and self._rng is not None:
            return
        self._state_key = key
        self._rng = random.Random(self.seed + 1009 * wg + 17 * self.rank)
        self._buffer = []
        self._streams = {}
        self._ds_epochs: Dict[str, int] = {ds: 0 for ds in self.datasets}
        now = time.monotonic()
        self._last_refresh_t = {ds: now for ds in self.datasets}
        for ds in self.datasets:
            self._streams[ds] = _DatasetStream(
                self._backend,
                self.task,
                ds,
                self._indexes.get(ds, []),
                wg,
                tw,
                filter_fn=self._filter_fn_for_split,
            )

    def _refresh_dataset(self, ds: str, *, force: bool = False) -> bool:
        """Rescan one local dataset's committed shards and append any new ones.

        Returns True iff this worker gained at least one new assigned shard.
        A zero refresh_interval_s disables rescans entirely.
        """
        if self.refresh_interval_s <= 0.0:
            return False
        now = time.monotonic()
        last = self._last_refresh_t.get(ds, 0.0)
        if not force and (now - last) < self.refresh_interval_s:
            return False
        self._last_refresh_t[ds] = now
        try:
            entries = self._backend.get_index(self.task, ds)
        except Exception:
            return False
        if not isinstance(entries, list):
            return False
        self._indexes[ds] = entries
        stream = self._streams.get(ds)
        if stream is None:
            return False
        return bool(stream.sync_entries(entries))

    def _maybe_refresh_due(self):
        if self.refresh_interval_s <= 0.0:
            return
        now = time.monotonic()
        for ds in self.datasets:
            if (now - self._last_refresh_t.get(ds, 0.0)) >= self.refresh_interval_s:
                self._refresh_dataset(ds, force=True)

    def _reset_single_stream(self, ds: str) -> _DatasetStream:
        """Start a fresh epoch for ONE dataset without touching other datasets.

        Preserves exact disjoint worker shard assignment (pos % total_workers ==
        worker_global) while deterministically shuffling only this worker's
        assigned shard order for the new epoch. _known_files is populated with
        all current files by sync_entries(), so future rolling refreshes still
        discover newly committed shards.
        """
        wg, tw = self._global_worker()
        epoch = int(self._ds_epochs.get(ds, 0)) + 1
        self._ds_epochs[ds] = epoch
        stream = _DatasetStream(
            self._backend,
            self.task,
            ds,
            self._indexes.get(ds, []),
            wg,
            tw,
            filter_fn=self._filter_fn_for_split,
        )
        if self.split == "train" and len(stream.assigned) > 1:
            rng = random.Random(_stable_u64(f"{self.seed}:{wg}:{epoch}:{ds}"))
            order = list(range(len(stream.assigned)))
            rng.shuffle(order)
            stream.assigned = [stream.assigned[i] for i in order]
            stream._sample_filters = [stream._sample_filters[i] for i in order]
        self._streams[ds] = stream
        return stream

    def _stream_raw(self, ds: str) -> Optional[dict]:
        stream = self._streams[ds]
        raw = stream.next_raw()
        if raw is not None:
            return raw
        # Stream finished a pass: rescan immediately for newly committed shards
        # before falling back to epoch replay.
        if self.refresh_interval_s > 0.0 and self._refresh_dataset(ds, force=True):
            raw = self._streams[ds].next_raw()
            if raw is not None:
                return raw
        # Train: replay ONLY this dataset's epoch immediately so small datasets
        # never drop out while larger ones are still streaming. One attempt
        # only; if still empty (e.g. all-filtered), leave it exhausted.
        if self.split == "train" and self._indexes.get(ds):
            stream = self._reset_single_stream(ds)
            raw = stream.next_raw()
            if raw is not None:
                return raw
        return None

    def _pick_dataset(self) -> Optional[str]:
        active = [k for k in self._names if not self._streams[k].exhausted]
        if not active:
            return None
        # re-normalize over non-exhausted datasets
        weights = [self.weights[k] for k in active]
        total = sum(weights)
        if total <= 0:
            return active[0]
        u = self._rng.random() * total
        acc = 0.0
        for k, w in zip(active, weights):
            acc += w
            if u <= acc:
                return k
        return active[-1]

    def _fill_buffer(self):
        if self.shuffle_buf <= 0:
            return
        tries = 0
        max_tries = self.shuffle_buf * 4 + 16
        while len(self._buffer) < self.shuffle_buf and tries < max_tries:
            tries += 1
            ds = self._pick_dataset()
            if ds is None:
                break
            raw = self._stream_raw(ds)
            if raw is None:
                continue
            self._buffer.append(raw)

    def _next_raw(self) -> Optional[dict]:
        self._ensure_state()
        self._maybe_refresh_due()
        if self.shuffle_buf <= 0:
            for _ in range(1000):
                ds = self._pick_dataset()
                if ds is None:
                    return None
                raw = self._stream_raw(ds)
                if raw is not None:
                    return raw
            return None
        self._fill_buffer()
        if not self._buffer:
            return None
        # Auto-recycle the stream for infinite training epochs if exhausted.
        if self.split == "train" and all(s.exhausted for s in self._streams.values()) and self._buffer:
            pass
        idx = self._rng.randrange(len(self._buffer)) if self.shuffle_buf > 1 else 0
        raw = self._buffer[idx]
        last = self._buffer.pop()
        if idx < len(self._buffer):
            self._buffer[idx] = last
        return raw

    def _reset_streams_for_epoch(self):
        wg, tw = self._global_worker()
        self._streams = {}
        self._buffer = []
        self._ds_epochs = {ds: 0 for ds in self.datasets}
        self._last_refresh_t = {ds: time.monotonic() for ds in self.datasets}
        for ds in self.datasets:
            self._streams[ds] = _DatasetStream(
                self._backend,
                self.task,
                ds,
                self._indexes.get(ds, []),
                wg,
                tw,
                filter_fn=self._filter_fn_for_split,
            )

    def reset_streams(self) -> None:
        """Reset all streaming state to the deterministic beginning of an epoch.

        Used by WDS validation loaders between eval milestones so every dataset
        stream is rewound consistently (no dataset silently vanishes after its
        first-pass shards are exhausted).
        """
        self._state_key = None
        self._rng = None
        self._streams = {}
        self._buffer = []
        self._ensure_state()

    def _build_sample(self, raw: dict) -> Optional[dict]:
        raise NotImplementedError

    def __getitem__(self, idx: int):
        self._ensure_state()
        attempts = 0
        while attempts < 10000:
            attempts += 1
            raw = self._next_raw()
            if raw is None:
                if self.split == "train":
                    self._reset_streams_for_epoch()
                    continue
                # Validation stream exhausted: deterministically restart for cycling.
                self._reset_streams_for_epoch()
                raw = self._next_raw()
                if raw is None:
                    raise IndexError("WDS validation stream exhausted")
            try:
                sample = self._build_sample(raw)
            except Exception:
                sample = None
            if sample is not None:
                return sample
        raise RuntimeError("WDS dataset failed to build a valid sample after 10000 attempts")

    def __len__(self) -> int:
        if self._explicit_length is not None:
            return max(1, int(self._explicit_length))
        total = 0
        for ds in self.datasets:
            total += self._estimate_len(ds)
        return max(1, int(total))

    def _estimate_len(self, ds: str) -> int:
        entries = self._indexes.get(ds, [])
        return int(sum(int(e.get("n_clips", 0) or 0) for e in entries))

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_state_key"] = None
        st["_streams"] = {}
        st["_buffer"] = []
        st["_rng"] = None
        return st

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._state_key = None
        self._streams = {}
        self._buffer = []
        self._rng = None


class MimirWdsPretrainDataset(_WdsBaseDataset):
    """Map-style WDS pretrain dataset with streaming shuffle buffer."""

    def __init__(
        self,
        *,
        wds_dir: Optional[os.PathLike | str] = None,
        hf_repo: Optional[str] = None,
        datasets: Optional[Sequence[str]] = None,
        mix: Optional[Dict[str, float] | str] = None,
        split: str = "train",
        tokenizer=None,
        num_ticks: int = 20,
        shuffle_buf: int = 256,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        hf_token: Optional[str] = None,
        base_url: Optional[str] = None,
        length: Optional[int] = None,
        mp4_size: int = 224,
        backend=None,
        refresh_interval_s: float = 60.0,
        preserve_leading_space: bool = False,
    ):
        if tokenizer is None:
            raise ValueError("MimirWdsPretrainDataset requires a tokenizer")
        self.tok = tokenizer
        self.num_ticks = int(num_ticks)
        self.mp4_size = int(mp4_size)
        self.preserve_leading_space = bool(preserve_leading_space)
        super().__init__(
            wds_dir=wds_dir,
            hf_repo=hf_repo,
            task="pretrain",
            datasets=datasets if datasets is not None else list(DEFAULT_PRETRAIN_DATASETS),
            mix=mix,
            split=split,
            shuffle_buf=shuffle_buf,
            rank=rank,
            world_size=world_size,
            seed=seed,
            hf_token=hf_token,
            base_url=base_url,
            length=length,
            prebuilt_backend=backend,
            refresh_interval_s=refresh_interval_s,
        )

    def _build_sample(self, raw: dict) -> Optional[dict]:
        return build_pretrain_sample(
            raw, self.tok, mp4_size=self.mp4_size,
            preserve_leading_space=self.preserve_leading_space,
        )


class MimirWdsValDataset(MimirWdsPretrainDataset):
    """Held-out RealTalk VAL WDS dataset (deterministic, no shuffle)."""

    def __init__(self, **kwargs):
        kwargs.setdefault("datasets", ["realtalk_val"])
        kwargs.setdefault("split", "val")
        kwargs.setdefault("shuffle_buf", 0)
        kwargs.setdefault("length", None)
        super().__init__(**kwargs)


class MimirWdsSftDataset(_WdsBaseDataset):
    """Streaming WDS SFT dataset sampling a QA per unique media clip."""

    def __init__(
        self,
        *,
        wds_dir: Optional[os.PathLike | str] = None,
        hf_repo: Optional[str] = None,
        datasets: Optional[Sequence[str]] = None,
        mix: Optional[Dict[str, float] | str] = None,
        split: str = "train",
        val_frac: float = 0.02,
        tokenizer=None,
        num_ticks: int = 20,
        max_seq_len: int = 1024,
        max_w_per_tick: int = 16,
        n_sensory: int = 28,
        audio_num_layers: int = 1,
        audio_tokens_per_tick: int = 24,
        contiguous_text: bool = False,
        shuffle_buf: int = 256,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        hf_token: Optional[str] = None,
        base_url: Optional[str] = None,
        length: Optional[int] = None,
        mp4_size: int = 224,
        backend=None,
        refresh_interval_s: float = 60.0,
    ):
        if tokenizer is None:
            raise ValueError("MimirWdsSftDataset requires a tokenizer")
        self.tok = tokenizer
        self.val_frac = float(val_frac)
        self.num_ticks = int(num_ticks)
        self.max_seq_len = int(max_seq_len)
        self.max_w_per_tick = int(max_w_per_tick)
        self.n_sensory = int(n_sensory)
        self.audio_num_layers = int(audio_num_layers)
        self.audio_tokens_per_tick = int(audio_tokens_per_tick)
        self.contiguous_text = bool(contiguous_text)
        self.mp4_size = int(mp4_size)
        self._qa_counter: Dict[str, int] = {}
        super().__init__(
            wds_dir=wds_dir,
            hf_repo=hf_repo,
            task="sft",
            datasets=datasets if datasets is not None else list(DEFAULT_SFT_DATASETS),
            mix=mix,
            split=split,
            shuffle_buf=shuffle_buf if split == "train" else 0,
            rank=rank,
            world_size=world_size,
            seed=seed,
            hf_token=hf_token,
            base_url=base_url,
            length=length,
            prebuilt_backend=backend,
            refresh_interval_s=refresh_interval_s,
        )

    def _filter_fn_for_split(self, meta: dict) -> bool:
        if self.split not in ("train", "val"):
            return True
        ds = str(meta.get("dataset", ""))
        gid = str(meta.get("group_id") or meta.get("clip_id") or "")
        is_val = is_val_group(f"{ds}:{gid}", self.val_frac)
        return is_val if self.split == "val" else (not is_val)

    def _estimate_len(self, ds: str) -> int:
        entries = self._indexes.get(ds, [])
        if self.split not in ("train", "val"):
            return sum(int(e.get("n_clips", 0) or 0) for e in entries)
        total = 0
        use_groups = all(e.get("groups") is not None for e in entries) and bool(entries)
        for e in entries:
            if use_groups:
                groups = e.get("groups") or []
                for g in groups:
                    iv = is_val_group(f"{ds}:{g}", self.val_frac)
                    if (iv and self.split == "val") or ((not iv) and self.split == "train"):
                        total += 1
            else:
                n = int(e.get("n_clips", 0) or 0)
                total += int(n * self.val_frac) if self.split == "val" else int(n * (1.0 - self.val_frac))
        return total

    def _build_sample(self, raw: dict) -> Optional[dict]:
        meta = raw.get("meta")
        if not isinstance(meta, dict):
            return None
        qas = meta.get("qas") or []
        if not qas:
            return None
        if self.split == "val":
            qi = 0
        else:
            # Deterministic rotation per clip avoids needing a mutable global counter
            # across workers while still covering multiple QAs over sampling repeats.
            cid = str(meta.get("clip_id", raw.get("key", "")))
            qi = self._rng.randrange(len(qas)) if qas else 0
        return build_sft_sample(
            raw,
            self.tok,
            num_ticks=self.num_ticks,
            max_seq_len=self.max_seq_len,
            max_w_per_tick=self.max_w_per_tick,
            n_sensory=self.n_sensory,
            audio_num_layers=self.audio_num_layers,
            audio_tokens_per_tick=self.audio_tokens_per_tick,
            qa_index=qi,
            mp4_size=self.mp4_size,
            contiguous_text=self.contiguous_text,
        )
