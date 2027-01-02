#!/usr/bin/env python3
"""Unit/integration tests for mimir-20 Phase 1:
V<->A necessity dataset, per-modality K/V LoRA, contiguous MCQ scoring,
stage15 wiring + val reset, and eval_av_necessity smoke.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir import wds_format as wf  # noqa: E402
from mimir.model import CH_AUDIO, CH_TEXT, CH_VISION  # noqa: E402
from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
)
from mimir.wds_av_necessity import (  # noqa: E402
    AV_MATCH_PROMPTS,
    AV_MATCH_TARGETS,
    AV_SYNC_PROMPTS,
    AV_SYNC_TARGETS,
    MimirWdsAvNecessityDataset,
    roll_wav,
)
import eval_v12_phase0_diagnostics as diag  # noqa: E402
import train_v12_sft_stage15 as sft  # noqa: E402


def _save_tiny_llama(tmpdir: str, vocab: int = 96, hidden: int = 64, layers: int = 4) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmpdir)
    tok_vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    idx = 3
    for w in ("yes", "no", "synchronized", "shifted"):
        tok_vocab[w] = idx
        idx += 1
    while idx < vocab:
        tok_vocab[f"tok{idx}"] = idx
        idx += 1
    tk = Tokenizer(WordLevel(vocab=tok_vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>",
        eos_token="</s>", pad_token="<unk>",
    )
    fast.save_pretrained(tmpdir)


class FakeDino(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 768)
        self.ln = nn.LayerNorm(768)

    def forward(self, pixel_values):
        m = pixel_values.float().mean(dim=(2, 3))
        y = self.ln(self.proj(m.to(self.proj.weight.dtype)))
        pos = torch.linspace(-0.05, 0.05, 261, device=y.device, dtype=y.dtype).view(1, 261, 1)
        return SimpleNamespace(last_hidden_state=y.unsqueeze(1) + pos)


class FakeWavLM(nn.Module):
    def __init__(self, n_layers: int = 13):
        super().__init__()
        self.proj = nn.Linear(1, 768)
        self.ln = nn.LayerNorm(768)
        self.n_layers = int(n_layers)

    def forward(self, input_values, output_hidden_states: bool = False, **kwargs):
        x = input_values.float().unsqueeze(1)
        t50 = max(1, int(input_values.shape[1]) // 256)
        x = F.adaptive_avg_pool1d(x, t50).transpose(1, 2)
        base = self.ln(self.proj(x.to(self.proj.weight.dtype)))
        hs = tuple(base + (float(l) * 0.01) for l in range(self.n_layers))
        if output_hidden_states:
            return SimpleNamespace(last_hidden_state=hs[-1], hidden_states=hs)
        return SimpleNamespace(last_hidden_state=hs[-1])


def _media_bytes(T: int = 2, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    frames = torch.rand(T, 3, 224, 224, generator=g)
    wav = (0.25 * np.sin(np.linspace(0, 2 * np.pi * (180 + seed * 13) * T * 0.5, T * 8000))).astype(np.float32)
    return frames, wav, wf.encode_mp4_256_2fps(frames), wf.encode_flac_16k(wav)


def _write_av_wds_root(root: Path, *, val_clips: int = 4, train_clips: int = 4, T: int = 2) -> None:
    media = [_media_bytes(T=T, seed=s) for s in range(max(val_clips, train_clips))]
    wr = wf.WdsShardWriter(root, "realtalk", task="pretrain", split="train", clips_per_shard=16)
    for i in range(train_clips):
        _, _, mp4, fl = media[i]
        meta = wf.build_sample_meta(
            clip_id=f"realtalk:c{i:04d}:t00000", dataset="realtalk", split="train", task="pretrain",
            group_id=f"g{i}", source_video_id=f"v{i}", num_ticks=T,
            has_vision=True, has_audio=True,
            tick_text=["hello", "there"][:T] + [""] * max(0, T - 2),
            transcript="hello there",
        )
        wr.add_clip(meta, mp4, fl)
    wr.close()
    wv = wf.WdsShardWriter(root, "realtalk_val", task="pretrain", split="val", clips_per_shard=16)
    for i in range(val_clips):
        _, _, mp4, fl = media[i]
        meta = wf.build_sample_meta(
            clip_id=f"realtalk_val:c{i:04d}:t00000", dataset="realtalk_val", split="val", task="pretrain",
            group_id=f"vg{i}", source_video_id=f"vv{i}", num_ticks=T,
            has_vision=True, has_audio=True,
            tick_text=["hold", "out"][:T] + [""] * max(0, T - 2),
            transcript="hold out",
        )
        wv.add_clip(meta, mp4, fl)
    wv.close()
    wf.write_manifest(root)


def _make_model(tmpdir: str, seed: int = 0, **kwargs) -> MimirV12Live:
    torch.manual_seed(seed)
    defaults = dict(
        hf_model_name=tmpdir,
        load_frozen_encoders=False,
        grad_checkpoint=False,
        vision_resampler="v1",
        audio_target_hz=12.0,
        vision_num_queries=4,
        vision_pool_mode="fovea",
        audio_num_layers=2,
        audio_ml_target_mode="l12",
        audio_ml_sample_layers=2,
        audio_ml_recon_weight=0.25,
        audio_ml_residual_skip=True,
        modality_decoupled_norm=True,
    )
    defaults.update(kwargs)
    return MimirV12Live(**defaults).float()


class TestAvNecessityAndKvLora(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tiny = os.path.join(cls.tmp.name, "tiny4")
        os.makedirs(cls.tiny, exist_ok=True)
        _save_tiny_llama(cls.tiny, layers=4)
        cls.tiny20 = os.path.join(cls.tmp.name, "tiny20")
        os.makedirs(cls.tiny20, exist_ok=True)
        _save_tiny_llama(cls.tiny20, layers=20)
        cls.tok = sft.load_tokenizer(cls.tiny)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ------------------------------------------------------------------
    # 1) Per-modality K/V LoRA: zero-init identity, grad flow, text mask,
    #    hook cleanup, safe ckpt load from rank=0.
    # ------------------------------------------------------------------
    def test_kv_lora_zero_init_exact_identity_and_grad_flow(self):
        base = _make_model(self.tiny, seed=7, modality_kv_lora_rank=0).eval()
        self.assertFalse(any("kv_lora_" in k for k in base.state_dict().keys()))

        lora = _make_model(self.tiny, seed=99, modality_kv_lora_rank=8).eval()
        kv_keys = [k for k in lora.state_dict() if k.startswith("kv_lora_")]
        self.assertGreater(len(kv_keys), 0)
        info = load_checkpoint_state_safe(lora, base.state_dict(), ckpt_resampler_version="v1")
        self.assertEqual(info["missing_required_count"], 0)
        self.assertGreater(info["missing_kv_lora_count"], 0)
        self.assertEqual(info["skipped_shape_count"], 0)
        # Up projections are zero => exact identity at step 0.
        for name in ("kv_lora_k_up", "kv_lora_v_up"):
            for layer_list in getattr(lora, name):
                for lin in layer_list:
                    self.assertEqual(float(lin.weight.abs().sum().item()), 0.0)

        S = 2
        eos_id = int(self.tok.eos_token_id)
        prompt_ids = [10, 11, 12, 13, 14]
        answer_ids = [20, 21]
        flat, labels = sft.build_contiguous_sft_text(prompt_ids, answer_ids, eos_id)
        vp = (torch.randn(S, 256, 768) * 0.2).to(torch.float16)
        L = int(base.audio_num_layers)
        am = (torch.randn(1, S * base.N_A, L, 768) * 0.2).to(torch.float16)
        tti = [[], [], flat]
        ttl = [[-100], [-100], labels]
        max_seq_len = 256

        def _run(model):
            torch.manual_seed(123)
            out = model.forward_batch(
                None, None, [S + 1], [tti], eos_id,
                drop_v_mask=torch.tensor([False]),
                drop_a_mask=torch.tensor([False]),
                max_seq_len=max_seq_len,
                v_patches_list=[vp],
                a_ml13=am,
                sensory_ticks=[S],
                tick_text_label_ids=[ttl],
                contiguous_text_after_sensory=True,
                contiguous_text_label_ids=[labels],
            )
            return out

        with torch.no_grad():
            out0 = _run(base)
            out8 = _run(lora)
        self.assertEqual(float((out0["h"].float() - out8["h"].float()).abs().max().item()), 0.0)
        self.assertEqual(float((out0["l_lm"] - out8["l_lm"]).abs().item()), 0.0)
        for layer in lora.llm.model.layers:
            self.assertEqual(len(layer.self_attn.k_proj._forward_hooks), 0)
            self.assertEqual(len(layer.self_attn.v_proj._forward_hooks), 0)

        # Make adapters nonzero: text k/v projections must remain bit-identical
        # while vision/audio positions visibly change.
        with torch.no_grad():
            for name in ("kv_lora_k_up", "kv_lora_v_up"):
                for layer_list in getattr(lora, name):
                    for lin in layer_list:
                        lin.weight.normal_(0.0, 0.02)
        layer0 = lora.llm.model.layers[0]
        mod = torch.tensor([[CH_TEXT, CH_VISION, CH_AUDIO]], dtype=torch.long)
        x = torch.randn(1, 3, lora.d_model)
        with torch.no_grad():
            base_y = {p: getattr(layer0.self_attn, p)(x) for p in ("k_proj", "v_proj")}
        hooks = lora._install_kv_lora_hooks(mod)
        try:
            with torch.no_grad():
                lora_y = {p: getattr(layer0.self_attn, p)(x) for p in ("k_proj", "v_proj")}
        finally:
            for hk in hooks:
                hk.remove()
        for p in ("k_proj", "v_proj"):
            # Text token row unchanged exactly.
            self.assertEqual(
                float((lora_y[p][0, 0] - base_y[p][0, 0]).abs().max().item()), 0.0
            )
            # Vision + audio token rows changed.
            self.assertGreater(float((lora_y[p][0, 1] - base_y[p][0, 1]).abs().max().item()), 0.0)
            self.assertGreater(float((lora_y[p][0, 2] - base_y[p][0, 2]).abs().max().item()), 0.0)
        self.assertEqual(len(layer0.self_attn.k_proj._forward_hooks), 0)
        self.assertEqual(len(layer0.self_attn.v_proj._forward_hooks), 0)

        # Grad from l_lm: at zero-init up weights get nonzero grad; after
        # perturbing up to nonzero both up & down get nonzero grad for BOTH
        # vision and audio experts on k_proj & v_proj.
        def _grad_sums(model):
            model.zero_grad(set_to_none=True)
            out = _run(model)
            out["l_lm"].backward()
            sums = {}
            for base_name in ("kv_lora_k_down", "kv_lora_k_up", "kv_lora_v_down", "kv_lora_v_up"):
                mods = getattr(model, base_name)
                for expert, ename in enumerate(("vision", "audio")):
                    total = 0.0
                    for layer_list in mods:
                        g = layer_list[expert].weight.grad
                        if g is not None:
                            total += float(g.abs().sum().item())
                    sums[(base_name, ename)] = total
            return sums

        # Restore exact zero-init up weights first, then check init grads.
        with torch.no_grad():
            for name in ("kv_lora_k_up", "kv_lora_v_up"):
                for layer_list in getattr(lora, name):
                    for lin in layer_list:
                        lin.weight.zero_()
        init_grads = _grad_sums(lora)
        for base_name in ("kv_lora_k_up", "kv_lora_v_up"):
            for ename in ("vision", "audio"):
                self.assertGreater(init_grads[(base_name, ename)], 0.0, f"zero grad {base_name}/{ename}")
        for base_name in ("kv_lora_k_down", "kv_lora_v_down"):
            for ename in ("vision", "audio"):
                self.assertEqual(init_grads[(base_name, ename)], 0.0)

        with torch.no_grad():
            for name in ("kv_lora_k_up", "kv_lora_v_up"):
                for layer_list in getattr(lora, name):
                    for lin in layer_list:
                        lin.weight.normal_(0.0, 0.02)
            for name in ("kv_lora_k_down", "kv_lora_v_down"):
                for layer_list in getattr(lora, name):
                    for lin in layer_list:
                        lin.weight.normal_(0.0, 0.02)
        nonzero_grads = _grad_sums(lora)
        for base_name in ("kv_lora_k_down", "kv_lora_k_up", "kv_lora_v_down", "kv_lora_v_up"):
            for ename in ("vision", "audio"):
                self.assertGreater(nonzero_grads[(base_name, ename)], 0.0, f"zero grad {base_name}/{ename}")

        # Pure-text batch: LoRA adapters are masked on CH_TEXT => zero grad.
        lora.zero_grad(set_to_none=True)
        out_text = lora.forward_batch(
            None, None, [1], [[flat]], eos_id,
            drop_v_mask=torch.tensor([True]),
            drop_a_mask=torch.tensor([True]),
            max_seq_len=max_seq_len,
            sensory_ticks=[0],
            pure_text_mask=[True],
            tick_text_label_ids=[[labels]],
            contiguous_text_after_sensory=True,
            contiguous_text_label_ids=[labels],
        )
        out_text["l_lm"].backward()
        for name in ("kv_lora_k_down", "kv_lora_k_up", "kv_lora_v_down", "kv_lora_v_up"):
            for layer_list in getattr(lora, name):
                for lin in layer_list:
                    g = lin.weight.grad
                    self.assertTrue(g is None or float(g.abs().sum().item()) == 0.0)
        for layer in lora.llm.model.layers:
            self.assertEqual(len(layer.self_attn.k_proj._forward_hooks), 0)
            self.assertEqual(len(layer.self_attn.v_proj._forward_hooks), 0)

    # ------------------------------------------------------------------
    # 2) WDS av_necessity dataset balance / anti-cheat / val determinism
    #    + live forward/backward with skip_aux_flow.
    # ------------------------------------------------------------------
    def test_wds_av_necessity_dataset_balanced_and_anti_cheat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "wds"
            _write_av_wds_root(root, val_clips=4, train_clips=4, T=2)

            ds_train = MimirWdsAvNecessityDataset(
                root, datasets=("realtalk",), split="train", tokenizer=self.tok,
                num_ticks=2, max_seq_len=256, n_sensory=10,
                audio_num_layers=2, audio_tokens_per_tick=6,
                shuffle_buf=4, seed=42, length=32, contiguous_text=True,
            )
            items = [ds_train[i] for i in range(16)]
            match = [x for x in items if x["task"] == "av_match"]
            sync = [x for x in items if x["task"] == "av_sync"]
            self.assertEqual(len(match), 8)
            self.assertEqual(len(sync), 8)
            self.assertEqual(sum(1 for x in match if x["label"] == 1), 4)
            self.assertEqual(sum(1 for x in match if x["label"] == 0), 4)
            self.assertEqual(sum(1 for x in sync if x["label"] == 1), 4)
            self.assertEqual(sum(1 for x in sync if x["label"] == 0), 4)
            for x in match:
                self.assertIn(x["prompt"], AV_MATCH_PROMPTS)
                self.assertIn(x["answer"], AV_MATCH_TARGETS)
                self.assertFalse(x["drop_v"])
                self.assertFalse(x["drop_a"])
                if x["label"] == 1:
                    self.assertFalse(x["skip_aux_flow"])
                    self.assertEqual(x["v_clip_id"], x["a_clip_id"])
                    self.assertEqual(x["answer"].strip(), "yes")
                else:
                    self.assertTrue(x["skip_aux_flow"])
                    self.assertNotEqual(x["v_clip_id"], x["a_clip_id"])
                    self.assertNotEqual(x["group_ids"][0], x["group_ids"][1])
                    self.assertEqual(x["answer"].strip(), "no")
            for x in sync:
                self.assertIn(x["prompt"], AV_SYNC_PROMPTS)
                self.assertIn(x["answer"], AV_SYNC_TARGETS)
                if x["label"] == 1:
                    self.assertFalse(x["skip_aux_flow"])
                    self.assertEqual(x["shift_s"], 0.0)
                    self.assertEqual(x["answer"].strip(), "synchronized")
                else:
                    self.assertTrue(x["skip_aux_flow"])
                    self.assertNotEqual(x["shift_s"], 0.0)
                    self.assertIn(x["shift_s"], (-3.5, -2.5, -1.5, 1.5, 2.5, 3.5))
                    self.assertEqual(x["answer"].strip(), "shifted")
            for x in items:
                self.assertIsNotNone(x["contiguous_text_label_ids"])
                self.assertEqual(len(x["tick_text_ids"]), x["sensory_ticks"] + 1)
                self.assertEqual(len(x["tick_text_ids"][-1]), len(x["contiguous_text_label_ids"]))
                self.assertEqual(x["frames"].shape[0], x["sensory_ticks"])
                self.assertEqual(x["wav"].shape[0], x["sensory_ticks"] * 8000)

            # roll_wav helper semantics (circular shift).
            w = torch.arange(8, dtype=torch.float32)
            self.assertTrue(torch.equal(roll_wav(w, 2.0, sample_rate=1), torch.roll(w, 2, dims=-1)))
            self.assertTrue(torch.equal(roll_wav(w, 0.0, sample_rate=1), w))

            # Held-out val: strictly realtalk_val, deterministic 4*N items balanced.
            ds_val = MimirWdsAvNecessityDataset(
                root, datasets=("realtalk",), split="val", tokenizer=self.tok,
                num_ticks=2, max_seq_len=256, n_sensory=10,
                audio_num_layers=2, audio_tokens_per_tick=6,
                shuffle_buf=0, contiguous_text=True,
            )
            self.assertEqual(len(ds_val), 16)
            val_items = [ds_val[i] for i in range(len(ds_val))]
            self.assertEqual(sum(1 for x in val_items if x["task"] == "av_match"), 8)
            self.assertEqual(sum(1 for x in val_items if x["task"] == "av_sync"), 8)
            for x in val_items:
                self.assertNotIn("realtalk:", x["v_clip_id"])
                canonical = AV_MATCH_PROMPTS[0] if x["task"] == "av_match" else AV_SYNC_PROMPTS[0]
                self.assertEqual(x["prompt"], canonical)
                if x["label"] == 0:
                    self.assertTrue(x["skip_aux_flow"])
                    if x["task"] == "av_match":
                        self.assertNotEqual(x["v_clip_id"], x["a_clip_id"])
                    else:
                        self.assertEqual(abs(x["shift_s"]), 2.5)
                else:
                    self.assertFalse(x["skip_aux_flow"])
            # Determinism + exact deterministic partner (i=0 -> partner index 1 when N=4).
            a0, a0b = ds_val[0], ds_val[0]
            self.assertEqual(a0["v_clip_id"], a0b["v_clip_id"])
            self.assertEqual(a0["a_clip_id"], a0b["a_clip_id"])
            swapped0 = ds_val[1]
            val_ids = sorted(set(x["v_clip_id"] for x in val_items))
            self.assertEqual(swapped0["v_clip_id"], val_ids[0])
            self.assertEqual(swapped0["a_clip_id"], val_ids[(0 + 17) % 4])

            # Clean live forward/backward through MimirV12Live(contiguous_text_after_sensory=True).
            model = _make_model(
                self.tiny, seed=5, audio_num_layers=13, audio_ml_target_mode="l12",
                audio_ml_sample_layers=3, audio_ml_recon_weight=0.25,
                audio_ml_residual_skip=True, modality_decoupled_norm=True,
            )
            model.dino = FakeDino()
            model.wavlm = FakeWavLM(13)
            model.train()
            pos_item = next(x for x in val_items if x["label"] == 1)
            neg_item = next(x for x in val_items if x["label"] == 0)
            batch = sft.collate_sft_live([pos_item, neg_item])
            eot_id = int(self.tok.eos_token_id)
            model.zero_grad(set_to_none=True)
            out = model.forward_batch(
                batch["frames_list"], batch["wavs"],
                batch["ticks_per_clip"], batch["tick_text_ids"], eot_id,
                drop_v_mask=batch["drop_v_mask"], drop_a_mask=batch["drop_a_mask"],
                max_seq_len=256,
                sensory_ticks=batch["sensory_ticks"],
                tick_text_label_ids=batch["tick_text_label_ids"],
                contiguous_text_after_sensory=True,
                contiguous_text_label_ids=batch["contiguous_text_label_ids"],
                skip_aux_flow_mask=batch["skip_aux_flow"],
            )
            self.assertTrue(torch.isfinite(out["l_lm"]))
            self.assertTrue(bool(out["has_v"].item()))
            self.assertTrue(bool(out["has_a"].item()))
            (out["l_lm"] + 0.1 * (out["l_v"] + out["l_a"])).backward()
            self.assertGreater(sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None), 0.0)

            # All-negative batch skips aux flow completely.
            neg_batch = sft.collate_sft_live([neg_item])
            with torch.no_grad():
                out_neg = model.forward_batch(
                    neg_batch["frames_list"], neg_batch["wavs"],
                    neg_batch["ticks_per_clip"], neg_batch["tick_text_ids"], eot_id,
                    drop_v_mask=neg_batch["drop_v_mask"], drop_a_mask=neg_batch["drop_a_mask"],
                    max_seq_len=256,
                    sensory_ticks=neg_batch["sensory_ticks"],
                    tick_text_label_ids=neg_batch["tick_text_label_ids"],
                    contiguous_text_after_sensory=True,
                    contiguous_text_label_ids=neg_batch["contiguous_text_label_ids"],
                    skip_aux_flow_mask=neg_batch["skip_aux_flow"],
                )
            self.assertTrue(torch.isfinite(out_neg["l_lm"]))
            self.assertFalse(bool(out_neg["has_v"].item()))
            self.assertFalse(bool(out_neg["has_a"].item()))

    # ------------------------------------------------------------------
    # 3) Stage15 wiring: av_necessity mix, kv-lora rank, contiguous, midskip,
    #    repeated VAL reset keeps all WDS datasets, checkpoint save/reload.
    # ------------------------------------------------------------------
    def test_sft_stage15_av_necessity_and_val_reset(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wds_root = root / "wds"
            # pretrain AV shards (realtalk) for av_necessity train
            _write_av_wds_root(wds_root, val_clips=4, train_clips=4, T=2)
            # SFT shard: enough val groups so first VAL pass exhausts omnivideo.
            def _find_groups(prefix: str, n: int, want_val: bool):
                out = []
                for i in range(2000):
                    g = f"{prefix}{i}"
                    if bool(sft.is_val_group(f"omnivideo:{g}", 0.5)) == want_val:
                        out.append(g)
                    if len(out) >= n:
                        break
                return out
            # Note SFT val filter prefixes dataset name from metadata: omnivideo / smol_smoltalk.
            omni_val_groups = []
            omni_train_groups = []
            for i in range(2000):
                g = f"om{i}"
                if sft.is_val_group(f"omnivideo:{g}", 0.5):
                    if len(omni_val_groups) < 2:
                        omni_val_groups.append(g)
                else:
                    if len(omni_train_groups) < 6:
                        omni_train_groups.append(g)
                if len(omni_val_groups) >= 2 and len(omni_train_groups) >= 6:
                    break
            smol_val_groups = []
            smol_train_groups = []
            for i in range(2000):
                g = f"sm{i}"
                if sft.is_val_group(f"smol_smoltalk:{g}", 0.5):
                    if len(smol_val_groups) < 12:
                        smol_val_groups.append(g)
                else:
                    if len(smol_train_groups) < 3:
                        smol_train_groups.append(g)
                if len(smol_val_groups) >= 12 and len(smol_train_groups) >= 3:
                    break
            _, _, mp4, fl = _media_bytes(T=2, seed=11)
            ws = wf.WdsShardWriter(wds_root, "omnivideo", task="sft", split="train", clips_per_shard=64)
            qas = [{"id": "q1", "type": "vqa", "prompt": "Question: What?\nAnswer:", "answer": " yes"}]
            for g in omni_train_groups + omni_val_groups:
                meta = wf.build_sample_meta(
                    clip_id=f"omnivideo:{g}", dataset="omnivideo", split="train", task="sft",
                    group_id=g, num_ticks=2, has_vision=True, has_audio=True,
                    tick_text=[""] * 2, qas=qas,
                )
                ws.add_clip(meta, mp4, fl)
            ws.close()
            wt = wf.WdsShardWriter(wds_root, "smol_smoltalk", task="sft", split="train", clips_per_shard=64)
            for g in smol_train_groups + smol_val_groups:
                meta = wf.build_sample_meta(
                    clip_id=f"smol_smoltalk:{g}", dataset="smol_smoltalk", split="train", task="text_sft",
                    group_id=g, num_ticks=0, has_vision=False, has_audio=False,
                    tick_text=[], qas=[{"id": "tq", "type": "instruction", "prompt": "Question: Hi\nAnswer:", "answer": " yes"}],
                )
                wt.add_clip(meta, None, None)
            wt.close()
            wf.write_manifest(wds_root)

            # Model instantiated with rank=8 + audio skip layer 16 (20-layer tiny LLM).
            model = _make_model(
                self.tiny20, seed=13, audio_num_layers=2, audio_ml_target_mode="l12",
                audio_ml_sample_layers=2, audio_ml_recon_weight=0.25,
                audio_ml_residual_skip=True, modality_decoupled_norm=True,
                modality_kv_lora_rank=8, audio_skip_inject_layer=16,
            )
            model.dino = FakeDino()
            model.wavlm = FakeWavLM(2)
            model = model.float()
            info = {
                "loaded": 1, "loaded_non_resampler": 1,
                "skipped_resampler_count": 0, "skipped_shape_count": 0,
                "missing_required_count": 0, "missing_required_keys": [],
                "missing_kv_lora_count": 0, "missing_kv_lora_keys": [],
                "model_config": {
                    "llm": self.tiny20, "vision_resampler": "v1", "audio_target_hz": 12.0,
                    "vision_num_queries": 4, "vision_pool_mode": "fovea",
                    "modality_decoupled_norm": True, "modality_lora_rank": 0,
                    "modality_kv_lora_rank": 8, "audio_num_layers": 2,
                    "audio_ml_target_mode": "l12", "audio_ml_sample_layers": 2,
                    "audio_ml_recon_weight": 0.25, "audio_ml_residual_skip": True,
                    "audio_skip_inject_layer": 16, "contiguous_text": True,
                    "v_cut_cos_thresh": 0.5, "v_flow_huber_beta": 1.0,
                },
                "n_sensory": model.N_SENSORY,
            }
            seen_kwargs = {}

            def fake_load(init_ckpt, llm_name=None, load_frozen_encoders=True,
                          grad_checkpoint=False, device=None, encoder_dtype=None, **kwargs):
                seen_kwargs.update(kwargs)
                return model, info, {"step": 0}

            out = root / "out"
            orig_load = sft.load_v12_model_from_checkpoint
            orig_setup = sft.setup_ddp
            orig_argv = sys.argv
            try:
                sft.load_v12_model_from_checkpoint = fake_load
                sft.setup_ddp = lambda: (0, 1, 0, torch.device("cpu"))
                sys.argv = [
                    "train_v12_sft_stage15.py", "--init-ckpt", "dummy.pt", "--llm", self.tiny20,
                    "--sft-wds-dir", str(wds_root),
                    "--sft-wds-mix", "omnivideo:0.8,smol_smoltalk:0.2",
                    "--sft-wds-shuffle-buf", "4",
                    "--av-necessity-weight", "0.35",
                    "--av-necessity-wds-dir", str(wds_root),
                    "--contiguous-text", "--audio-skip-inject-layer", "16",
                    "--modality-kv-lora-rank", "8",
                    "--steps", "2", "--micro-bs", "1", "--grad-accum", "1",
                    "--num-ticks", "2", "--max-seq-len", "256",
                    "--eval-every", "1", "--val-frac", "0.5", "--val-max-examples", "12",
                    "--aux-recon-weight", "0.1", "--out-dir", str(out),
                    "--no-wandb", "--num-workers", "0", "--seed", "42",
                ]
                sft.main()
            finally:
                sft.load_v12_model_from_checkpoint = orig_load
                sft.setup_ddp = orig_setup
                sys.argv = orig_argv

            self.assertEqual(seen_kwargs.get("modality_kv_lora_rank"), 8)
            self.assertEqual(seen_kwargs.get("audio_skip_inject_layer"), 16)
            step1 = torch.load(str(out / "step_00001.pt"), map_location="cpu", weights_only=False)
            step2 = torch.load(str(out / "step_00002.pt"), map_location="cpu", weights_only=False)
            self.assertTrue((out / "final.pt").exists())
            for name, ck in (("step1", step1), ("step2", step2)):
                self.assertIsNotNone(ck["val"])
                self.assertIn("omnivideo", ck["val"]["per_dataset"], f"omnivideo missing on {name} VAL pass")
                self.assertIn("smol_smoltalk", ck["val"]["per_dataset"])
                self.assertEqual(ck["config"]["modality_kv_lora_rank"], 8)
                self.assertTrue(ck["config"]["contiguous_text"])
                self.assertEqual(ck["config"]["audio_skip_inject_layer"], 16)
                self.assertEqual(ck["args"]["modality_kv_lora_rank"], 8)
                self.assertEqual(ck["args"]["av_necessity_weight"], 0.35)
            # Save/reload with real loader: config auto-detects mode + kv-lora keys load cleanly.
            cfg2 = resolve_model_config(step2)
            self.assertEqual(cfg2["modality_kv_lora_rank"], 8)
            self.assertTrue(cfg2["contiguous_text"])
            self.assertEqual(cfg2["audio_skip_inject_layer"], 16)
            model2, info2, _ck2 = sft.load_v12_model_from_checkpoint(
                str(out / "step_00002.pt"), llm_name=self.tiny20,
                load_frozen_encoders=False, grad_checkpoint=False,
                device=torch.device("cpu"), encoder_dtype=torch.float32,
            )
            self.assertEqual(model2.modality_kv_lora_rank, 8)
            self.assertEqual(model2.audio_skip_inject_layer, 16)
            self.assertEqual(info2["missing_required_count"], 0)
            self.assertEqual(info2["missing_kv_lora_count"], 0)
            self.assertTrue(any(k.startswith("kv_lora_") for k in model2.state_dict()))

            # Exact deterministic mix schedule over a full pass.
            class _DummyBase(torch.utils.data.Dataset):
                weights = {"omnivideo": 0.8, "smol_smoltalk": 0.2}
                def __len__(self): return 100
                def __getitem__(self, i): return ("base", int(i))
            class _DummyAv(torch.utils.data.Dataset):
                def __len__(self): return 100
                def __getitem__(self, i): return ("av", int(i))
            mix = sft._AvNecessityMixDataset(_DummyBase(), _DummyAv(), 0.35, length=100)
            picked = [mix[i][0] for i in range(100)]
            self.assertEqual(picked.count("av"), 35)
            self.assertAlmostEqual(mix.weights["av_necessity"], 0.35, places=6)
            self.assertAlmostEqual(sum(mix.weights.values()), 1.0, places=6)

    # ------------------------------------------------------------------
    # 4) eval_av_necessity.py --smoke-test JSON (all 4 conditions)
    # ------------------------------------------------------------------
    def test_eval_av_necessity_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "smoke.json"
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["HF_HUB_OFFLINE"] = "1"
            cmd = [
                sys.executable, str(ROOT / "scripts" / "eval_av_necessity.py"),
                "--smoke-test", "--device", "cpu", "--batch-size", "4",
                "--max-seq-len", "256", "--out-json", str(out_json),
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=240)
            self.assertEqual(proc.returncode, 0, f"smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["script"], "eval_av_necessity")
            self.assertTrue(data["smoke_test"])
            self.assertTrue(data["config"]["contiguous_text"])
            self.assertEqual(data["config"]["modality_kv_lora_rank"], 4)
            self.assertEqual(data["n_items"], 8)
            self.assertEqual(set(data["tasks"].keys()), {"av_match", "av_sync"})
            for cond in ("Full", "Blind", "Deaf", "Text-only"):
                self.assertIn(cond, data["conditions"])
                block = data["conditions"][cond]
                for field in ("accuracy", "macro_f1", "generation_exact_match", "n"):
                    self.assertIn(field, block)
                self.assertEqual(block["n"], 8)
                self.assertIn(cond, data["tasks"]["av_match"]["conditions"])
                self.assertIn(cond, data["tasks"]["av_sync"]["conditions"])

    # ------------------------------------------------------------------
    # 5) Daily-Omni MCQ contiguous scoring: zero dummy mask tokens
    # ------------------------------------------------------------------
    def test_score_rows_logits_contiguous_no_dummy_masks(self):
        model = _make_model(self.tiny, seed=3, modality_kv_lora_rank=0).eval()
        tok = self.tok
        row = {
            "prompt_chunks": [[10, 11, 12], [13, 14]],
            "cand_chunks": [[20, 21]],
            "media_tokens": {
                "v_tokens": torch.randn(2, model.N_V, model.d_model) * 0.05,
                "a_tokens": torch.randn(2, model.N_A, model.d_model) * 0.05,
                "a_skip": None,
            },
            "T_media": 2,
        }
        captured = {}

        def _pre_hook(_mod, args, kwargs):
            captured["inputs_embeds"] = kwargs.get("inputs_embeds", args[0] if args else None)

        handle = model.llm.model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        try:
            res_c = diag.score_rows_logits(
                model, tok, int(tok.eos_token_id), torch.device("cpu"), "fp32",
                [row], batch_size=1, return_logits=True, contiguous_text=True,
            )[0]
            len_c = captured["inputs_embeds"].shape[1]
            res_l = diag.score_rows_logits(
                model, tok, int(tok.eos_token_id), torch.device("cpu"), "fp32",
                [row], batch_size=1, return_logits=True, contiguous_text=False,
            )[0]
            len_l = captured["inputs_embeds"].shape[1]
        finally:
            handle.remove()
        flat_prompt = 3 + 2  # tokens in prompt_chunks
        cand_len = 2
        expected_c = 2 * (model.N_SENSORY + 1) + flat_prompt + cand_len
        self.assertEqual(len_c, expected_c)
        # Legacy layout adds dummy V/A/BOT ticks for prompt + candidate chunks.
        self.assertGreater(len_l, len_c)
        # Contiguous scoring targets candidate tokens + final eos (3 targets here).
        self.assertEqual(res_c["count"], cand_len + 1)
        self.assertTrue(math.isfinite(res_c["sum_lp"]))
        self.assertIsNotNone(res_c["logits"])
        self.assertEqual(tuple(res_c["logits"].shape), (cand_len + 1, model.vocab_size))


if __name__ == "__main__":
    unittest.main()
