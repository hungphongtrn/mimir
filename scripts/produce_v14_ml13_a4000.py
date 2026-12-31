#!/usr/bin/env python3
"""Mimir v14 All-13-Layer WavLM (L0..L12) @ 12 Hz Rolling A4000 Producer.

Writes resumable atomic full-res shards to data/v14_ml13_cache/<dataset>/shard_*.pt
with:
  - v_patches: [T, 256, 768] fp16 (frozen DINOv2-base L12, exact v12 contract)
  - a_ml13_12hz: [T*6, 13, 768] fp16 (frozen WavLM-base-plus hidden_states L0..L12,
    12 Hz = 6 frames per 0.5s tick, matching MimirV12Live live extraction exactly)
  - text/transcript metadata identical to produce_v12_cache_a4000.py.

Reuses produce_v12_cache_a4000 decoders, strict zero-leakage splits, rolling
FineVideo / Seamless sources, atomic ShardWriter + index.json resume, and the
threaded CPU decode prefetcher. Supports --smoke-test for an offline synthetic
producer -> consumer shard -> MimirV12Live(audio_num_layers=13) round trip.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import produce_v12_cache_a4000 as v12  # noqa: E402

# Re-export commonly used helpers for tests / callers.
ShardWriter = v12.ShardWriter
Stats = v12.Stats
OrderedDecodePrefetcher = v12.OrderedDecodePrefetcher


def parse_args(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(description="Mimir v14 all-13-layer WavLM 12Hz cache producer")
    ap.add_argument("--cache-dir", default="data/v14_ml13_cache")
    ap.add_argument("--device", default="cuda:0", help="e.g. cuda:0 (use CUDA_VISIBLE_DEVICES=3 on hanoi) or cpu")
    ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M", help="Tokenizer matching the consumer LLM")
    ap.add_argument("--dino-name", default="facebook/dinov2-with-registers-base")
    ap.add_argument("--wavlm-name", default="microsoft/wavlm-base-plus")

    ap.add_argument("--realtalk-dir", default="data/raw_realtalk")
    ap.add_argument("--finevideo-dir", default="data/raw_finevideo")
    ap.add_argument("--multidialog-dir", default="data/raw_multidialog")
    ap.add_argument("--seamless-dir", default="data/raw_seamless_interaction")
    ap.add_argument("--datasets", default="realtalk,multidialog,seamless_interaction,finevideo")
    ap.add_argument("--num-ticks", type=int, default=20, help="0.5s ticks per clip (default 20 = 10s)")
    ap.add_argument("--no-val", action="store_true", help="Skip Priority-0 held-out RealTalk val shard")

    ap.add_argument("--clips-per-shard", type=int, default=0, help="Override clips/shard for all datasets (0=auto)")
    ap.add_argument("--clips-per-shard-va", type=int, default=128, help="V+A clips/shard")
    ap.add_argument("--clips-per-shard-audio", type=int, default=1024, help="A-only clips/shard")
    ap.add_argument("--val-clips-per-shard", type=int, default=256, help="Held-out val clips/shard")
    ap.add_argument("--turns-per-shard", type=int, default=8, help="Round-robin turns needed to fill one shard")

    ap.add_argument("--finevideo-windows-per-video", type=int, default=4)
    ap.add_argument("--finevideo-auto-download", action="store_true",
                    help="Rolling FineVideo: download selected parquet shards from HuggingFaceFV/finevideo")
    ap.add_argument("--finevideo-shard-range", default="",
                    help="FineVideo shard range START:END (half-open; empty=all 0:1357)")
    ap.add_argument("--finevideo-prefetch-window", type=int, default=10,
                    help="Rolling FineVideo: max raw parquet shards prefetched/kept on disk")
    ap.add_argument("--delete-raw-after-extract", action="store_true",
                    help="Rolling FineVideo/Seamless: delete raw parquet/.tar only after all clips committed to index.json")
    ap.add_argument("--seamless-split", default="naturalistic", choices=["naturalistic", "improvised"])
    ap.add_argument("--seamless-batch-range", default="0:10",
                    help="Seamless batch range START:END (half-open)")
    ap.add_argument("--seamless-max-shards-per-batch", type=int, default=40,
                    help="Seamless max archive_idx tars per batch")
    ap.add_argument("--seamless-prefetch-window", type=int, default=2,
                    help="Seamless rolling max raw .tar files kept on disk")
    ap.add_argument("--seamless-stride-s", type=float, default=10.0)
    ap.add_argument("--seamless-windows-per-interaction", type=int, default=0)
    ap.add_argument("--realtalk-stride-s", type=float, default=10.0)
    ap.add_argument("--realtalk-windows-per-video", type=int, default=0)
    ap.add_argument("--max-clips-per-dataset", type=int, default=0, help="Debug/testing cap (0=unlimited)")

    ap.add_argument("--encode-batch-va", type=int, default=None)
    ap.add_argument("--encode-batch-audio", type=int, default=None)
    ap.add_argument("--frame-batch", type=int, default=None)
    ap.add_argument("--audio-batch", type=int, default=None)
    ap.add_argument("--fast-a4000", action="store_true",
                    help="Hardware-saturation preset for RTX A4000 (batched encode + threaded CPU decode prefetch)")
    ap.add_argument("--decode-workers", type=int, default=None,
                    help="Threaded CPU decode prefetch workers (default 2; 4 with --fast-a4000)")
    ap.add_argument("--decode-prefetch", type=int, default=None,
                    help="Max in-flight prefetched decodes (default 4; 8 with --fast-a4000)")
    ap.add_argument("--log-every-s", type=float, default=15.0)
    ap.add_argument("--smoke-test", action="store_true",
                    help="Run offline synthetic producer -> consumer -> MimirV12Live(13-layer) forward/backward smoke test and exit")
    args = ap.parse_args(argv)
    if args.fast_a4000:
        defaults = {
            "frame_batch": 128,
            "encode_batch_va": 16,
            "encode_batch_audio": 32,
            "audio_batch": 32,
            "decode_workers": 4,
            "decode_prefetch": 8,
        }
    else:
        defaults = {
            "frame_batch": 16,
            "encode_batch_va": 4,
            "encode_batch_audio": 16,
            "audio_batch": 4,
            "decode_workers": 2,
            "decode_prefetch": 4,
        }
    for key, val in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, val)
    return args


class FeatureEncoder(v12.FeatureEncoder):
    """Frozen DINOv2 L12 + frozen WavLM all-13-layer (L0..L12) @ 12 Hz encoder."""

    @torch.inference_mode()
    def encode_audio_ml13(
        self, wavs: List[Optional[np.ndarray]], ticks_list: List[int]
    ) -> List[Optional[torch.Tensor]]:
        """wavs @16kHz -> a_ml13_12hz [T*6, 13, 768] fp16 (exact live-model parity)."""
        results: List[Optional[torch.Tensor]] = [None] * len(wavs)
        groups = {}
        for i, (w, T) in enumerate(zip(wavs, ticks_list)):
            if w is None:
                continue
            groups.setdefault(int(T), []).append(i)
        chunk_cap = max(1, min(int(self.audio_batch), 8))  # keep peak VRAM <4 GiB even with --fast-a4000
        for T, idxs in groups.items():
            n_samp = int(T) * 8000
            for j in range(0, len(idxs), chunk_cap):
                sub = idxs[j : j + chunk_cap]
                wav_t = torch.zeros(len(sub), n_samp, dtype=torch.float32)
                for k, ci in enumerate(sub):
                    arr = np.asarray(wavs[ci], dtype=np.float32).reshape(-1)
                    m = min(int(arr.size), n_samp)
                    if m > 0:
                        wav_t[k, :m] = torch.from_numpy(arr[:m].copy())
                wav_t = wav_t.to(self.device, non_blocking=True)
                with self._amp():
                    out = self.a_mod(wav_t.to(self.dtype), output_hidden_states=True)
                hs = out.hidden_states
                if hs is None or len(hs) != 13:
                    raise RuntimeError(f"Expected 13 WavLM hidden states (L0..L12), got {0 if hs is None else len(hs)}")
                st = torch.stack([h.float() for h in hs], dim=-2)  # [B,T50,13,768]
                B, T50, L, D = st.shape
                h48 = F.interpolate(
                    st.reshape(B, T50, L * D).transpose(1, 2),
                    size=int(T) * 24,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)  # [B,T*24,13*768]
                # 12 Hz = 6 frames/tick: 48Hz -> 4x avg pool.
                pooled = F.avg_pool1d(h48.transpose(1, 2), kernel_size=4, stride=4).transpose(1, 2)
                pooled = pooled.reshape(B, int(T) * 6, L, D).to(torch.float16).cpu()
                for k, ci in enumerate(sub):
                    results[ci] = pooled[k].contiguous()
        return results


def encode_and_add_v14(buffer: List[dict], writer, encoder: FeatureEncoder,
                       stats, device: torch.device):
    if not buffer:
        return
    frames_list = [c.get("frames") for c in buffer]
    wavs_list = [c.get("wav") if c.get("has_audio") else None for c in buffer]
    ticks_list = [int(c["num_ticks"]) for c in buffer]
    patches_list = encoder.encode_vision(frames_list)
    a_ml_list = encoder.encode_audio_ml13(wavs_list, ticks_list)
    for i, c in enumerate(buffer):
        vp = patches_list[i] if (c.get("has_vision") and patches_list[i] is not None) else None
        aml = a_ml_list[i] if (c.get("has_audio") and a_ml_list[i] is not None) else None
        if vp is not None and vp.dtype != torch.float16:
            vp = vp.to(torch.float16)
        if aml is not None and aml.dtype != torch.float16:
            aml = aml.to(torch.float16)
        rec = {
            "clip_id": c["clip_id"],
            "source": c["source"],
            "video_id": c.get("video_id"),
            "has_vision": bool(vp is not None),
            "has_audio": bool(aml is not None),
            "drop_a": bool(c.get("drop_a", aml is None)) or (aml is None),
            "num_ticks": int(c["num_ticks"]),
            "tick_text": c["tick_text"],
            "transcript": c.get("transcript", ""),
            "v_patches": vp,
            "a_ml13_12hz": aml,
        }
        entry = writer.add_clip(rec)
        stats.clips_encoded[writer.dataset] += 1
        if entry is not None:
            v12._log_shard(writer.dataset, entry, stats, device)


def run_smoke_test(args) -> dict:
    """Offline synthetic producer -> consumer shard -> model forward/backward round trip."""
    import train_v12_pretrain_live as train
    from mimir.model_v12_live import MimirV12Live
    from transformers import LlamaConfig, LlamaForCausalLM

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    class _FakeEncoder:
        def encode_vision(self, frames_list):
            out = []
            for f in frames_list:
                n = int(f.shape[0]) if f is not None else 0
                out.append(torch.randn(n, 256, 768).to(torch.float16) if n > 0 else None)
            return out

        def encode_audio_ml13(self, wavs, ticks_list):
            out = []
            for w, T in zip(wavs, ticks_list):
                if w is None:
                    out.append(None)
                else:
                    out.append(torch.randn(int(T) * 6, 13, 768).to(torch.float16))
            return out

    smoke_parent = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix=".v14_smoke_", dir=str(smoke_parent)) as td:
        root = Path(td)
        cache = root / "v14_ml13_cache"
        writer = ShardWriter(cache, "smoke", clips_per_shard=2)
        stats = Stats(["smoke"])
        T = 4
        buffer = []
        for i in range(2):
            buffer.append({
                "clip_id": f"smoke_{i}",
                "source": "smoke",
                "video_id": f"vid_{i}",
                "has_vision": True,
                "has_audio": True,
                "drop_a": False,
                "num_ticks": T,
                "tick_text": [[2, 3], [4], [5, 6], [7]],
                "transcript": "smoke test transcript",
                "frames": torch.zeros(T, 3, 224, 224),
                "wav": np.zeros(T * 8000, dtype=np.float32),
            })
        encode_and_add_v14(buffer, writer, _FakeEncoder(), stats, device)
        entry = writer.flush() or (writer.shards[-1] if writer.shards else None)
        assert entry is not None and entry["n_clips"] == 2, "shard flush failed"
        shard_path = writer.dir / entry["file"]
        assert shard_path.exists() and shard_path.stat().st_size > 0
        idx = json.loads(writer.index_path.read_text())
        assert any(e["file"] == entry["file"] for e in idx["shards"])

        shard = torch.load(str(shard_path), map_location="cpu", weights_only=False)
        clips = shard["clips"]
        assert len(clips) == 2
        for c in clips:
            assert tuple(c["v_patches"].shape) == (T, 256, 768), c["v_patches"].shape
            assert tuple(c["a_ml13_12hz"].shape) == (T * 6, 13, 768), c["a_ml13_12hz"].shape
            assert c["v_patches"].dtype == torch.float16 and c["a_ml13_12hz"].dtype == torch.float16

        samples = [train._cache_clip_to_sample(c) for c in clips]
        batch = train.collate_cache(samples, audio_num_layers=13, n_a=6)
        assert tuple(batch["a_ml13"].shape) == (2, T * 6, 13, 768)

        tiny_dir = root / "tiny_llama"
        cfg = LlamaConfig(
            vocab_size=96, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=1024,
        )
        LlamaForCausalLM(cfg).save_pretrained(str(tiny_dir))
        torch.manual_seed(0)
        model = MimirV12Live(
            hf_model_name=str(tiny_dir),
            load_frozen_encoders=False,
            grad_checkpoint=False,
            vision_resampler="v1",
            audio_target_hz=12.0,
            vision_num_queries=4,
            vision_pool_mode="fovea",
            audio_num_layers=13,
            audio_ml_target_mode="all",
            audio_ml_sample_layers=3,
            audio_ml_recon_weight=0.25,
            audio_ml_residual_skip=True,
        ).to(device).float()
        model.train()
        out = model.forward_batch(
            None, None, batch["ticks_per_clip"], batch["tick_text_ids"], 0,
            v_patches_list=batch["v_patches_list"],
            a_ml13=batch["a_ml13"].to(device),
            max_seq_len=384,
            v_cut_cos_thresh=-1.0,
        )
        for k in ("l_lm", "l_v", "l_a", "l_a_recon"):
            val = float(out[k].item())
            assert np.isfinite(val), (k, val)
        loss = out["l_lm"] + 0.5 * out["l_v"] + 0.5 * out["l_a"] + 0.25 * out["l_a_recon"]
        loss.backward()
        named = dict(model.named_parameters())
        for name in (
            "audio_mlf.0.weight", "audio_layer_emb.weight",
            "audio_skip_proj.weight", "audio_ml_recon_head.weight",
        ):
            p = named[name]
            assert p.grad is not None, f"missing grad: {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite grad: {name}"
            assert float(p.grad.abs().sum()) > 0.0, f"zero grad: {name}"

        summary = {
            "ok": True,
            "device": str(device),
            "shard_file": entry["file"],
            "a_ml13_shape": list(batch["a_ml13"].shape),
            "loss": round(float(loss.item()), 6),
            "l_lm": round(float(out["l_lm"].item()), 6),
            "l_v": round(float(out["l_v"].item()), 6),
            "l_a": round(float(out["l_a"].item()), 6),
            "l_a_recon": round(float(out["l_a_recon"].item()), 6),
        }
        print("[v14-smoke] OK " + json.dumps(summary), flush=True)
        return summary


def main():
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(args)
        return

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"--device {args.device} requested but CUDA is not available")
    device = torch.device(args.device)
    if device.type == "cuda":
        try:
            torch.cuda.set_device(device)
        except Exception:
            pass
        torch.backends.cuda.matmul.allow_tf32 = True

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.llm)
    print(
        f"[produce-v14] Mimir v14 all-13-layer WavLM 12Hz producer | cache={cache_dir} device={device} "
        f"llm_tok={args.llm} datasets={args.datasets} | clips/shard va={args.clips_per_shard_va} "
        f"a-only={args.clips_per_shard_audio} (override={args.clips_per_shard}) | "
        f"fast_a4000={args.fast_a4000} frame_batch={args.frame_batch} "
        f"audio_batch={args.audio_batch} encode_batch_va={args.encode_batch_va} "
        f"encode_batch_audio={args.encode_batch_audio} decode_workers={args.decode_workers} "
        f"decode_prefetch={args.decode_prefetch}",
        flush=True,
    )

    encoder = FeatureEncoder(device, args.dino_name, args.wavlm_name,
                             frame_batch=args.frame_batch, audio_batch=args.audio_batch)

    selected = [d.strip() for d in args.datasets.split(",") if d.strip()]
    selected = ["seamless_interaction" if d == "seamless" else d for d in selected]
    valid_known = {"finevideo", "realtalk", "multidialog", "stress17k", "seamless_interaction"}
    for d in selected:
        if d not in valid_known:
            raise ValueError(f"Unknown dataset in --datasets: {d} (valid: {sorted(valid_known)})")

    stats = Stats(["realtalk_val"] + selected)
    import threading
    ctx = {"st_ds_lock": threading.Lock()}

    # Route reused v12 task loops to the v14 multi-layer record writer.
    v12._encode_and_add = encode_and_add_v14

    if not args.no_val:
        v12.process_val_priority(cache_dir, tok, encoder, stats, device, args, ctx)

    states = []
    for ds in selected:
        if args.clips_per_shard > 0:
            per = int(args.clips_per_shard)
        else:
            per = int(args.clips_per_shard_va if ds in ("finevideo", "realtalk", "seamless_interaction") else args.clips_per_shard_audio)
        writer = ShardWriter(cache_dir, ds, per)
        extra_state = {}
        if ds == "finevideo":
            if args.finevideo_auto_download or args.delete_raw_after_extract or args.finevideo_shard_range:
                rolling = v12.FineVideoRollingSource(
                    Path(args.finevideo_dir), tok, args.num_ticks,
                    args.finevideo_windows_per_video, writer,
                    auto_download=args.finevideo_auto_download,
                    shard_range=args.finevideo_shard_range,
                    prefetch_window=args.finevideo_prefetch_window,
                    delete_raw=args.delete_raw_after_extract,
                    max_clips=args.max_clips_per_dataset,
                )
                gen = rolling.iter_tasks()
                extra_state["finalize_parquet"] = rolling.finalize_parquet
            else:
                gen = v12.iter_finevideo_tasks(
                    Path(args.finevideo_dir), tok, args.num_ticks,
                    args.finevideo_windows_per_video, writer.is_done,
                    max_clips=args.max_clips_per_dataset,
                )
            encode_batch = args.encode_batch_va
        elif ds == "realtalk":
            gen = v12.iter_realtalk_tasks(
                Path(args.realtalk_dir), tok, args.num_ticks, args.realtalk_stride_s,
                args.realtalk_windows_per_video, writer.is_done, heldout_only=False,
                dataset_name="realtalk", max_clips=args.max_clips_per_dataset,
            )
            encode_batch = args.encode_batch_va
        elif ds == "multidialog":
            gen = v12.iter_multidialog_tasks(
                Path(args.multidialog_dir), args.num_ticks, writer.is_done,
                max_clips=args.max_clips_per_dataset,
            )
            encode_batch = args.encode_batch_audio
        elif ds == "seamless_interaction":
            rolling = v12.SeamlessRollingSource(
                Path(args.seamless_dir), tok, args.num_ticks,
                args.seamless_stride_s, args.seamless_windows_per_interaction,
                writer,
                split=args.seamless_split,
                batch_range=args.seamless_batch_range,
                max_shards_per_batch=args.seamless_max_shards_per_batch,
                prefetch_window=args.seamless_prefetch_window,
                delete_raw=args.delete_raw_after_extract,
                max_clips=args.max_clips_per_dataset,
            )
            gen = rolling.iter_tasks()
            extra_state["finalize_parquet"] = rolling.finalize_tar
            encode_batch = args.encode_batch_va
        elif ds == "stress17k":
            st_ds, st_pool = v12.build_stress_zero_overlap()
            ctx["st_ds"] = st_ds
            gen = v12.iter_stress_tasks(st_pool, writer.is_done, max_clips=args.max_clips_per_dataset)
            encode_batch = args.encode_batch_audio
        else:
            continue
        chunk = max(1, per // max(1, args.turns_per_shard))
        states.append({
            "name": ds, "writer": writer, "gen": gen, "exhausted": False,
            "attempted": 0, "encode_batch": max(1, int(encode_batch)), "chunk": chunk,
            **extra_state,
        })
        print(
            f"[produce-v14] queued dataset={ds} clips_per_shard={per} chunk={chunk} "
            f"encode_batch={encode_batch} existing_shards={len(writer.shards)}",
            flush=True,
        )

    active = list(states)
    round_idx = 0
    try:
        while active:
            round_idx += 1
            for st in list(active):
                if st["exhausted"]:
                    continue
                v12._run_turn(st, st["chunk"], tok, encoder, stats, device, args, ctx)
                now = time.time()
                if now - stats.last_log >= args.log_every_s:
                    gpu_peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                    print(
                        f"[produce-v14] round={round_idx} {stats.format_rate()} | pending="
                        f"{ {s['name']: len(s['writer'].pending) for s in active} } | gpu_peak={gpu_peak:.2f}GB",
                        flush=True,
                    )
                    stats.last_log = now
            active = [st for st in active if not st["exhausted"]]
    finally:
        for st in states:
            v12._close_prefetcher(st, cancel=True)

    for st in states:
        entry = st["writer"].flush()
        if entry is not None:
            v12._log_shard(st["writer"].dataset, entry, stats, device)
        if st["writer"].skipped_dirty:
            st["writer"].persist_index()

    print(
        f"[produce-v14] ALL DONE | {stats.format_rate()} | shards={dict(stats.shards)} "
        f"bytes={ {k: round(v / 1e6, 1) for k, v in stats.bytes.items()} }",
        flush=True,
    )


if __name__ == "__main__":
    main()
