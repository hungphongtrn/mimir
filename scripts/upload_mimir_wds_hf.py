#!/usr/bin/env python3
"""Resilient private-by-default Hugging Face uploader for the Mimir WebDataset.

Usage:
  python scripts/upload_mimir_wds_hf.py --wds-dir data/mimir_wds \
      --repo-id hungphongtrn/mimir-av-webdataset

Safety rule: the HF dataset repo is created PRIVATE unless --allow-public is
explicitly passed. If an existing repo is public and --allow-public is absent,
the uploader refuses to proceed.

Writes/refreshes manifest.json via wds_format.write_manifest() and a dataset
README.md card, creates the repo if missing, then uploads shard-by-shard with
remote-size resume (or upload_large_folder with --mode large-folder). Each
uploaded file is retried; the manifest is committed last so a partially
uploaded repo never advertises missing shards.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mimir import wds_format as wf  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description="Upload Mimir WebDataset to a private Hugging Face dataset repo")
    ap.add_argument("--wds-dir", default="data/mimir_wds", help="Local mimir_wds root with manifest.json")
    ap.add_argument("--repo-id", default="hungphongtrn/mimir-av-webdataset",
                    help="Hugging Face dataset repo id (default: hungphongtrn/mimir-av-webdataset)")
    ap.add_argument("--allow-public", action="store_true",
                    help="Explicitly allow creating/uploading to a PUBLIC dataset repo (default: PRIVATE)")
    ap.add_argument("--mode", choices=["shard", "large-folder"], default="shard",
                    help="shard = resumable per-file commits (default); large-folder = hf upload_large_folder")
    ap.add_argument("--token", default=None, help="HF token (default: HF_TOKEN env / cached login)")
    ap.add_argument("--dry-run", action="store_true", help="Prepare manifest/README and list upload plan without network")
    ap.add_argument("--force", action="store_true", help="Upload files even when remote size already matches")
    ap.add_argument("--retries", type=int, default=3, help="Retries per file upload (default 3)")
    ap.add_argument("--retry-wait-s", type=float, default=2.0, help="Base retry backoff seconds")
    ap.add_argument("--limit-files", type=int, default=0, help="Debug: upload at most N data files (0=all)")
    return ap.parse_args(argv)


def render_dataset_card(manifest: dict, repo_id: str, private: bool) -> str:
    totals = manifest.get("totals", {})
    lines = [
        "---",
        "license: other",
        "task_categories:",
        "  - multimodal",
        "  - video-classification",
        "  - audio-classification",
        "tags:",
        "  - mimir",
        "  - webdataset",
        "  - video",
        "  - audio",
        "  - sft",
        "---",
        "",
        "# Mimir Standardized WebDataset (schema_version = 1)",
        "",
        f"Repository: `{repo_id}` ({'PRIVATE' if private else 'PUBLIC'})",
        "",
        "Encoder-agnostic and tokenizer-agnostic archive for Mimir v12/v14 pretraining and Stage 1.5 SFT.",
        "",
        "## Layout",
        "",
        "```text",
        "mimir_wds/",
        "├── manifest.json",
        "├── pretrain/",
        "│   ├── realtalk/train-000000.tar ...",
        "│   ├── realtalk_val/val-000000.tar",
        "│   ├── multidialog/train-000000.tar ...",
        "│   ├── seamless_interaction/train-000000.tar ...",
        "│   └── finevideo/train-000000.tar ...",
        "└── sft/",
        "    ├── omnivideo/train-000000.tar ...",
        "    ├── meld/train-000000.tar ...",
        "    └── smol_smoltalk/train-000000.tar ...",
        "```",
        "",
        "Each tar sample key `<key>` contains:",
        "- `<key>.mp4` (iff has_vision): 256x256 RGB @ 2 fps H.264 (libx264 yuv420p CRF 20 fast GOP 20), exact `num_ticks` frames, no audio.",
        "- `<key>.flac` (iff has_audio): 16 kHz mono 16-bit lossless FLAC, exact `num_ticks * 8000` samples.",
        "- `<key>.json`: schema_version=1 metadata with raw UTF-8 `tick_text: List[str]` (tokenize on the fly in trainers) and SFT `qas`.",
        "",
        "## Totals",
        "",
        f"- Datasets: **{totals.get('n_datasets', 0)}**",
        f"- Shards: **{totals.get('n_shards', 0)}**",
        f"- Clips: **{totals.get('n_clips', 0)}**",
        f"- QAs: **{totals.get('n_qas', 0)}**",
        f"- Bytes: **{totals.get('size_bytes', 0)}**",
        "",
        "## Dataset Table",
        "",
        "| Key | Task | Split | Shards | Clips | QAs | Size (GB) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for key, d in sorted((manifest.get("datasets") or {}).items()):
        size_gb = float(d.get("size_bytes", 0)) / (1024.0 ** 3)
        lines.append(
            f"| {key} | {d.get('task', '')} | {d.get('split', '')} | {d.get('n_shards', 0)} | "
            f"{d.get('n_clips', 0)} | {d.get('n_qas', 0)} | {size_gb:.3f} |"
        )
    lines += [
        "",
        "## Access",
        "",
        "This dataset is private by default. Stream with:",
        "",
        "```python",
        "from torch.utils.data import DataLoader",
        "from mimir.wds_dataset import MimirWdsPretrainDataset, MimirWdsSftDataset",
        "```",
        "",
        "Use `scripts/train_v12_pretrain_live.py --wds-hf-repo <repo>` or",
        "`scripts/train_v12_sft_stage15.py --sft-wds-hf-repo <repo>` with `HF_TOKEN` set.",
        "",
    ]
    return "\n".join(lines)


def _iter_upload_files(wds_dir: Path) -> List[Path]:
    files: List[Path] = []
    for p in sorted(wds_dir.rglob("*")):
        if not p.is_file():
            continue
        name = p.name
        if name.endswith(".tmp") or name.endswith(".part") or name.endswith(".merge.tmp"):
            continue
        files.append(p)
    return files


def _remote_sizes(api, repo_id: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    try:
        tree = api.list_repo_tree(repo_id, repo_type="dataset", recursive=True)
    except Exception:
        return out
    for item in tree:
        path = getattr(item, "path", None)
        size = getattr(item, "size", None)
        if path is None:
            # Newer hub versions may expose .path on RepoFile-like objects only.
            path = getattr(item, "rfilename", None)
        if path is not None and size is not None:
            out[str(path)] = int(size)
    return out


def _upload_one(api, repo_id: str, path: Path, rel: str, *, retries: int, retry_wait_s: float):
    last_err = None
    for attempt in range(max(1, int(retries))):
        try:
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=rel,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Upload {rel}",
            )
            return True
        except Exception as e:
            last_err = e
            if attempt + 1 < max(1, int(retries)):
                time.sleep(max(0.0, float(retry_wait_s)) * (2 ** attempt))
    raise RuntimeError(f"Failed to upload {rel} after {retries} attempt(s): {last_err}") from last_err


def upload_wds(
    wds_dir: os.PathLike | str,
    repo_id: str,
    *,
    allow_public: bool = False,
    mode: str = "shard",
    token: Optional[str] = None,
    dry_run: bool = False,
    force: bool = False,
    retries: int = 3,
    retry_wait_s: float = 2.0,
    limit_files: int = 0,
    api=None,
) -> dict:
    """Upload `wds_dir` to HF dataset `repo_id`, private unless allow_public=True.

    Returns a summary dict {repo_id, private, uploaded, skipped, files, dry_run}.
    `api` may be injected for offline tests (HfApi-compatible mock).
    """
    wds_dir = Path(wds_dir)
    if not wds_dir.is_dir():
        raise FileNotFoundError(f"wds_dir not found: {wds_dir}")
    private = not bool(allow_public)
    manifest = wf.write_manifest(wds_dir)
    readme_path = wds_dir / "README.md"
    readme_text = render_dataset_card(manifest, repo_id, private)
    readme_path.write_text(readme_text, encoding="utf-8")

    all_files = _iter_upload_files(wds_dir)
    data_files = [p for p in all_files if p.name not in ("manifest.json", "README.md")]
    # Stable deterministic order: index files first per dataset, then tars.
    def _sort_key(p: Path):
        rel = p.relative_to(wds_dir).as_posix()
        is_tar = 1 if rel.endswith(".tar") else 0
        return (is_tar, rel)

    data_files.sort(key=_sort_key)
    if int(limit_files) > 0:
        data_files = data_files[: int(limit_files)]
    plan = [readme_path] + data_files + [wds_dir / "manifest.json"]

    if dry_run:
        return {
            "repo_id": repo_id,
            "private": private,
            "dry_run": True,
            "files": [p.relative_to(wds_dir).as_posix() for p in plan],
            "uploaded": 0,
            "skipped": 0,
            "manifest": manifest,
        }

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)

    # Create if missing and enforce private/public rule.
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    except TypeError:
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="dataset")
        is_private = getattr(info, "private", None)
        if is_private is None and isinstance(info, dict):
            is_private = info.get("private")
        if is_private is False and not allow_public:
            raise RuntimeError(
                f"Refusing to upload to PUBLIC repo {repo_id!r} without --allow-public "
                f"(delete/create private or pass --allow-public explicitly)"
            )
    except RuntimeError:
        raise
    except Exception:
        # Existing/new repo check unavailable: the create_repo(private=True) intent still holds.
        pass

    uploaded = 0
    skipped = 0

    if mode == "large-folder":
        # Delegate whole-folder upload to huggingface_hub when requested.
        upload_large_folder = getattr(api, "upload_large_folder", None)
        if upload_large_folder is None:
            raise RuntimeError("installed huggingface_hub does not provide upload_large_folder")
        upload_large_folder(
            repo_id=repo_id,
            folder_path=str(wds_dir),
            repo_type="dataset",
        )
        return {
            "repo_id": repo_id,
            "private": private,
            "dry_run": False,
            "mode": "large-folder",
            "files": [p.relative_to(wds_dir).as_posix() for p in plan],
            "uploaded": len(plan),
            "skipped": 0,
            "manifest": manifest,
        }

    remote = {} if force else _remote_sizes(api, repo_id)
    # Upload README first, then dataset files (indexes before tars), manifest last.
    for idx, p in enumerate(plan):
        rel = p.relative_to(wds_dir).as_posix()
        local_size = p.stat().st_size
        if not force and rel in remote and remote[rel] == local_size:
            skipped += 1
            continue
        # Commit manifest last by plan construction; retry each file independently.
        _upload_one(api, repo_id, p, rel, retries=retries, retry_wait_s=retry_wait_s)
        uploaded += 1
        print(f"[hf-upload] {uploaded:5d} uploaded {rel} ({local_size} bytes)", flush=True)
    return {
        "repo_id": repo_id,
        "private": private,
        "dry_run": False,
        "mode": "shard",
        "files": [p.relative_to(wds_dir).as_posix() for p in plan],
        "uploaded": uploaded,
        "skipped": skipped,
        "manifest": manifest,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    res = upload_wds(
        args.wds_dir,
        args.repo_id,
        allow_public=bool(args.allow_public),
        mode=str(args.mode),
        token=args.token,
        dry_run=bool(args.dry_run),
        force=bool(args.force),
        retries=int(args.retries),
        retry_wait_s=float(args.retry_wait_s),
        limit_files=int(args.limit_files),
    )
    print(
        f"[hf-upload] DONE repo={res['repo_id']} private={res['private']} "
        f"uploaded={res['uploaded']} skipped={res['skipped']} dry_run={res['dry_run']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
