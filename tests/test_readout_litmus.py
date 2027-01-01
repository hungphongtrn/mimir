#!/usr/bin/env python3
"""Unit/integration tests for mimir-19 readout litmus Phase 1."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model_v12_live import (  # noqa: E402
    MimirV12Live,
    load_checkpoint_state_safe,
    resolve_model_config,
)
import train_v12_sft_stage15 as sft  # noqa: E402
import eval_readout_litmus as litmus  # noqa: E402


def _save_tiny_llama(tmpdir: str, vocab: int = 96, hidden: int = 64, layers: int = 2) -> None:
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
    for i in range(3, vocab):
        tok_vocab[f"tok{i}"] = i
    tk = Tokenizer(WordLevel(vocab=tok_vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>",
        eos_token="</s>", pad_token="<unk>",
    )
    fast.save_pretrained(tmpdir)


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


class TestReadoutLitmus(unittest.TestCase):
    @staticmethod
    def _make_model(tmpdir: str, seed: int = 0, **kwargs) -> MimirV12Live:
        return _make_model(tmpdir, seed=seed, **kwargs)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _save_tiny_llama(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ------------------------------------------------------------------
    # 1) Contiguous text mode: no dummy masks, zero w_subpos_emb, causal
    #    text->sensory attention, exact next-token label alignment.
    # ------------------------------------------------------------------
    def test_contiguous_text_after_sensory_no_dummy_masks_and_exact_labels(self):
        model = self._make_model(self.tmp.name, seed=3).eval()
        S = 2
        eos_id = 1
        prompt_ids = [10, 11, 12, 13]
        answer_ids = [20, 21]
        flat, labels = sft.build_contiguous_sft_text(prompt_ids, answer_ids, eos_id)
        self.assertEqual(flat, prompt_ids + answer_ids)
        # Exact causal SFT label alignment:
        # prompt tokens 0..P-2 masked; last prompt predicts answer[0];
        # answer positions predict answer[1:] + eos.
        self.assertEqual(labels[:3], [-100, -100, -100])
        self.assertEqual(labels[3:], [answer_ids[0], answer_ids[1], eos_id])

        vp = torch.randn(S, 256, 768) * 0.2
        L = int(model.audio_num_layers)
        a_ml = (torch.randn(1, S * model.N_A, L, 768) * 0.2).to(torch.float16)
        tick_text_ids = [[], [], flat]
        tick_text_label_ids = [[-100], [-100], labels]
        max_seq_len = 256
        sens_len = S * (model.N_SENSORY + 1)
        expected_len = sens_len + len(flat)

        captured = {}

        def _capture_pre_hook(_mod, args, kwargs):
            captured["inputs_embeds"] = kwargs.get("inputs_embeds", args[0] if args else None)
            captured["attention_mask"] = kwargs.get("attention_mask")

        handle = model.llm.model.register_forward_pre_hook(_capture_pre_hook, with_kwargs=True)
        try:
            out = model.forward_batch(
                None, None, [S + 1], [tick_text_ids], eos_id,
                drop_v_mask=torch.tensor([False]),
                drop_a_mask=torch.tensor([False]),
                max_seq_len=max_seq_len,
                v_patches_list=[vp],
                a_ml13=a_ml,
                sensory_ticks=[S],
                tick_text_label_ids=[tick_text_label_ids],
                contiguous_text_after_sensory=True,
                contiguous_text_label_ids=[labels],
            )
        finally:
            handle.remove()

        self.assertEqual(tuple(out["h"].shape), (1, expected_len, model.d_model))
        # Zero dummy sensory slots / extra BOTs between prompt and answer:
        # total = S sensory ticks (N_SENSORY+BOT each) + len(prompt+answer).
        self.assertEqual(out["h"].shape[1], S * (model.N_SENSORY + 1) + len(flat))
        self.assertEqual(int(out["lm_tokens"].item()), len(answer_ids) + 1)

        # Exact next-token label alignment via manual CE on the returned h.
        h = out["h"]
        active_pos = [sens_len + 3, sens_len + 4, sens_len + 5]
        active_lbl = torch.tensor(labels[3:], dtype=torch.long)
        logits = model.decode_lm_logits(h[0, active_pos])
        manual_ce = F.cross_entropy(logits.float(), active_lbl)
        self.assertAlmostEqual(float(out["l_lm"].item()), float(manual_ce.item()), places=5)

        # Contiguous text tokens receive native embed_tokens + modality_norms[2]
        # ONLY (no w_subpos_emb, no dummy sensory slot embeddings).
        emb_layer = model.llm.get_input_embeddings()
        expected_x = model.modality_norms[2](emb_layer(torch.tensor(flat, dtype=torch.long)))
        captured_x = captured["inputs_embeds"]
        self.assertIsNotNone(captured_x)
        self.assertLess(
            float((captured_x[0, sens_len:].float() - expected_x.float()).abs().max().item()),
            1e-5,
        )

        # Causal attention mask: text attends to ALL sensory ticks + earlier text.
        attn_mask = captured["attention_mask"]
        allowed = attn_mask[0, 0] > -1e20  # [S_seq, S_seq]
        q_mid = sens_len + 2
        self.assertTrue(bool(allowed[q_mid, :sens_len].all()), "text must attend to all sensory ticks")
        self.assertTrue(bool(allowed[q_mid, sens_len : sens_len + 3].all()))
        self.assertFalse(bool(allowed[q_mid, sens_len + 3 : sens_len + len(flat)].any()))
        q_last = sens_len + len(flat) - 1
        self.assertTrue(bool(allowed[q_last, :sens_len].all()))
        self.assertTrue(bool(allowed[q_last, : q_last + 1].all()))

        # Auto-derived labels from legacy per-tick tick_text_label_ids match exact labels.
        chunks, chunk_labels = sft.build_sft_text_ticks(prompt_ids, answer_ids, eos_id, max_w_per_tick=16)
        with torch.no_grad():
            out_auto = model.forward_batch(
                None, None, [S + len(chunks)], [[[], [], *chunks]], eos_id,
                drop_v_mask=torch.tensor([False]),
                drop_a_mask=torch.tensor([False]),
                max_seq_len=max_seq_len,
                v_patches_list=[vp],
                a_ml13=a_ml,
                sensory_ticks=[S],
                tick_text_label_ids=[[[-100], [-100], *chunk_labels]],
                contiguous_text_after_sensory=True,
                contiguous_text_label_ids=None,
            )
        self.assertEqual(int(out_auto["lm_tokens"].item()), len(answer_ids) + 1)
        self.assertAlmostEqual(float(out_auto["l_lm"].item()), float(out["l_lm"].item()), places=5)

        # Safe truncation: keep all S sensory ticks + as many text tokens as fit.
        with torch.no_grad():
            out_trunc = model.forward_batch(
                None, None, [S + 1], [tick_text_ids], eos_id,
                drop_v_mask=torch.tensor([False]),
                drop_a_mask=torch.tensor([False]),
                max_seq_len=sens_len + 5,
                v_patches_list=[vp],
                a_ml13=a_ml,
                sensory_ticks=[S],
                tick_text_label_ids=[tick_text_label_ids],
                contiguous_text_after_sensory=True,
                contiguous_text_label_ids=[labels],
            )
        self.assertEqual(out_trunc["h"].shape[1], sens_len + 5)
        self.assertEqual(int(out_trunc["lm_tokens"].item()), 2)  # keep 5 tokens -> 2 answer labels

    # ------------------------------------------------------------------
    # 2) KILLER gradient-flow test + hook cleanup
    # ------------------------------------------------------------------
    def test_audio_skip_inject_layer_lm_grad_flow(self):
        model = self._make_model(self.tmp.name, seed=11).eval()
        S = 2
        eos_id = 1
        prompt_ids = [10, 11, 12]
        answer_ids = [20, 21]
        flat, labels = sft.build_contiguous_sft_text(prompt_ids, answer_ids, eos_id)
        vp = torch.randn(S, 256, 768) * 0.2
        a_ml = (torch.randn(1, S * model.N_A, model.audio_num_layers, 768) * 0.2).to(torch.float16)

        def _forward_and_lm_grad(inject_layer: int):
            model.audio_skip_inject_layer = int(inject_layer)
            model.zero_grad(set_to_none=True)
            out = model.forward_batch(
                None, None, [S + 1], [[[], [], flat]], eos_id,
                drop_v_mask=torch.tensor([False]),
                drop_a_mask=torch.tensor([False]),
                max_seq_len=256,
                v_patches_list=[vp],
                a_ml13=a_ml,
                sensory_ticks=[S],
                tick_text_label_ids=[[-100], [-100], labels],
                contiguous_text_after_sensory=True,
                contiguous_text_label_ids=[labels],
            )
            out["l_lm"].backward()
            grad = model.audio_skip_proj.weight.grad
            return out, grad

        # Default -1: post-Layer-31 trap -> l_lm cannot see audio skip -> exact 0 grad.
        out_legacy, g_legacy = _forward_and_lm_grad(-1)
        self.assertTrue(torch.isfinite(out_legacy["l_lm"]))
        if g_legacy is not None:
            self.assertEqual(float(g_legacy.abs().sum().item()), 0.0)

        # Mid-layer injection (layer 0 non-last output hook AND layer 1 last edge
        # case) -> strictly NONZERO lm_head gradient on audio_skip_proj.weight.
        for inject_layer in (0, 1):
            out_mid, g_mid = _forward_and_lm_grad(inject_layer)
            self.assertTrue(torch.isfinite(out_mid["l_lm"]))
            self.assertIsNotNone(g_mid, f"audio_skip_proj has no grad at inject layer {inject_layer}")
            self.assertTrue(bool(torch.isfinite(g_mid).all()))
            self.assertGreater(float(g_mid.abs().sum().item()), 0.0)
            for layer in model.llm.model.layers:
                self.assertEqual(len(layer._forward_hooks), 0)
                self.assertEqual(len(layer._forward_pre_hooks), 0)

        # Repeated forwards must not leak hooks or accumulate stale state.
        for inject_layer in (0, 1):
            for _ in range(3):
                model.audio_skip_inject_layer = inject_layer
                with torch.no_grad():
                    out_rep = model.forward_batch(
                        None, None, [S + 1], [[[], [], flat]], eos_id,
                        drop_v_mask=torch.tensor([False]),
                        drop_a_mask=torch.tensor([False]),
                        max_seq_len=256,
                        v_patches_list=[vp],
                        a_ml13=a_ml,
                        sensory_ticks=[S],
                        tick_text_label_ids=[[-100], [-100], labels],
                        contiguous_text_after_sensory=True,
                        contiguous_text_label_ids=[labels],
                    )
                self.assertTrue(torch.isfinite(out_rep["l_lm"]))
                for layer in model.llm.model.layers:
                    self.assertEqual(len(layer._forward_hooks), 0)
                    self.assertEqual(len(layer._forward_pre_hooks), 0)

    # ------------------------------------------------------------------
    # 3) SFT stage 15 contiguous-text + audio-skip-inject-layer integration
    # ------------------------------------------------------------------
    def test_sft_stage15_contiguous_text_forward_backward(self):
        with tempfile.TemporaryDirectory() as d:
            dpath = Path(d)
            base = self._make_model(self.tmp.name, seed=5).eval()
            init_ckpt = dpath / "tiny_init.pt"
            mcfg = {
                "llm": self.tmp.name,
                "vision_resampler": "v1",
                "audio_target_hz": 12.0,
                "vision_num_queries": 4,
                "vision_pool_mode": "fovea",
                "audio_num_layers": 2,
                "audio_ml_target_mode": "l12",
                "audio_ml_residual_skip": True,
                "modality_decoupled_norm": True,
            }
            torch.save({
                "step": 0,
                "args": mcfg,
                "config": mcfg,
                "resampler_version": "v1",
                "state": {k: v.detach().cpu() for k, v in base.state_dict().items()},
            }, init_ckpt)

            args = sft.parse_args([
                "--init-ckpt", str(init_ckpt),
                "--llm", self.tmp.name,
                "--contiguous-text",
                "--audio-skip-inject-layer", "0",
                "--steps", "1", "--micro-bs", "1", "--grad-accum", "1",
                "--num-workers", "0", "--no-wandb",
                "--out-dir", str(dpath / "out"),
            ])
            self.assertTrue(args.contiguous_text)
            self.assertEqual(args.audio_skip_inject_layer, 0)
            dargs = sft.parse_args(["--init-ckpt", str(init_ckpt), "--llm", self.tmp.name])
            self.assertFalse(dargs.contiguous_text)
            self.assertEqual(dargs.audio_skip_inject_layer, -1)

            model, info, _ck = sft.load_v12_model_from_checkpoint(
                str(init_ckpt), llm_name=self.tmp.name,
                load_frozen_encoders=False, grad_checkpoint=False,
                device=torch.device("cpu"), encoder_dtype=torch.float32,
                audio_skip_inject_layer=args.audio_skip_inject_layer,
            )
            model = model.float()
            self.assertEqual(model.audio_skip_inject_layer, 0)
            self.assertEqual(info["missing_required_count"], 0)

            # Build an example through SftMixedDataset contiguous branch (cached features).
            S = 2
            vp = (torch.randn(S, 256, 768) * 0.2).to(torch.float16)
            af = (torch.randn(S * 6, 2, 768) * 0.2).to(torch.float16)
            spec = {
                "prompt": "tok3 tok4 tok5",
                "answer": "tok10 tok11",
                "clip_id": "clip_a",
                "group": "g_a",
                "v_patches": vp,
                "a_feats": af,
            }
            src = sft.ListSftSource("omnivideo", [spec], val_frac=0.0)
            ds = sft.SftMixedDataset(
                {"omnivideo": src}, {"omnivideo": 1.0}, sft.load_tokenizer(self.tmp.name),
                split="train", num_ticks=S, max_seq_len=256, max_w_per_tick=16,
                length=1, rank=0, cache_mode=True,
                n_sensory=model.N_SENSORY, audio_num_layers=2, audio_tokens_per_tick=6,
                contiguous_text=True,
            )
            ex = ds[0]
            self.assertIsNotNone(ex["contiguous_text_label_ids"])
            self.assertEqual(len(ex["tick_text_ids"]), S + 1)
            flat = ex["tick_text_ids"][-1]
            labels = ex["contiguous_text_label_ids"]
            self.assertEqual(len(flat), len(labels))
            tok = sft.load_tokenizer(self.tmp.name)
            answer_ids = tok.encode("tok10 tok11", add_special_tokens=False)
            eos_id = int(tok.eos_token_id)
            self.assertGreaterEqual(len(answer_ids), 1)
            self.assertEqual(labels[-1], eos_id)
            self.assertEqual(labels[-len(answer_ids) - 1], answer_ids[0])
            for k in range(len(answer_ids) - 1):
                self.assertEqual(labels[-len(answer_ids) + k], answer_ids[k + 1])

            batch = sft.collate_sft_cache([ex])
            model.train()
            out = model.forward_batch(
                None, None, batch["ticks_per_clip"], batch["tick_text_ids"], eos_id,
                drop_v_mask=batch["drop_v_mask"], drop_a_mask=batch["drop_a_mask"],
                max_seq_len=256, v_patches_list=batch["v_patches_list"],
                a_ml13=batch["a_ml13"], sensory_ticks=batch["sensory_ticks"],
                tick_text_label_ids=batch["tick_text_label_ids"],
                contiguous_text_after_sensory=True,
                contiguous_text_label_ids=batch["contiguous_text_label_ids"],
            )
            loss, _aux = sft.compute_sft_loss(out, aux_flow_weight=0.1, aux_recon_weight=0.1)
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(int(out["lm_tokens"].item()), 0)
            loss.backward()
            self.assertIsNotNone(model.audio_skip_proj.weight.grad)
            self.assertGreater(float(model.audio_skip_proj.weight.grad.abs().sum().item()), 0.0)

            loader = DataLoader([ex], batch_size=1, collate_fn=sft.collate_sft_cache)
            ev = sft.eval_sft_loss(
                model, loader, eos_id, torch.device("cpu"), 256,
                cache_mode=True, max_batches=0, contiguous_text=True,
            )
            self.assertGreater(ev["n_tokens"], 0)
            self.assertTrue(torch.isfinite(torch.tensor(ev["lm_loss"])))

            ckpt_obj = sft.make_sft_checkpoint(model, args, step=1, val=ev, init_mcfg=mcfg)
            self.assertEqual(ckpt_obj["config"]["audio_skip_inject_layer"], 0)
            self.assertTrue(ckpt_obj["config"]["contiguous_text"])
            self.assertEqual(ckpt_obj["args"]["audio_skip_inject_layer"], 0)
            self.assertTrue(ckpt_obj["args"]["contiguous_text"])
            saved = dpath / "step_00001.pt"
            torch.save(ckpt_obj, saved)
            model2, info2, ck2 = sft.load_v12_model_from_checkpoint(
                str(saved), llm_name=self.tmp.name,
                load_frozen_encoders=False, grad_checkpoint=False,
                device=torch.device("cpu"), encoder_dtype=torch.float32,
            )
            self.assertEqual(model2.audio_skip_inject_layer, 0)
            self.assertEqual(info2["missing_required_count"], 0)
            cfg2 = resolve_model_config(torch.load(str(saved), map_location="cpu", weights_only=False))
            self.assertEqual(cfg2["audio_skip_inject_layer"], 0)
            self.assertTrue(cfg2["contiguous_text"])

    # ------------------------------------------------------------------
    # 4) eval_readout_litmus.py --smoke-test across all three arms
    # ------------------------------------------------------------------
    def test_eval_readout_litmus_smoke_all_three_arms(self):
        expected = {
            "legacy_masks": (False, -1),
            "clean_text": (True, -1),
            "clean_text_midskip": (True, 24),
        }
        with tempfile.TemporaryDirectory() as d:
            for arm, (contig, inject) in expected.items():
                out_json = Path(d) / f"smoke_{arm}.json"
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["HF_HUB_OFFLINE"] = "1"
                cmd = [
                    sys.executable, str(ROOT / "scripts" / "eval_readout_litmus.py"),
                    "--smoke-test", "--arm", arm, "--task", "both",
                    "--steps", "2", "--eval-every", "2", "--bs", "4",
                    "--out-json", str(out_json),
                ]
                proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=240)
                self.assertEqual(proc.returncode, 0, f"{arm} smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                data = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(data["script"], "eval_readout_litmus")
                self.assertEqual(data["arm"], arm)
                cfg = data["config"]
                self.assertEqual(cfg["contiguous_text_after_sensory"], contig)
                self.assertEqual(cfg["audio_skip_inject_layer"], inject)
                self.assertTrue(data["smoke_test"])
                self.assertIn("esd", data["tasks"])
                self.assertIn("mustard", data["tasks"])

                esd = data["tasks"]["esd"]
                self.assertGreater(esd["n_train"], 0)
                self.assertGreater(esd["n_test"], 0)
                self.assertFalse(set(esd["protocol"]["train_speakers"]) & set(esd["protocol"]["test_speakers"]))
                self.assertIn("final", esd)
                for cond in ("Audio-Present", "Text-Only"):
                    self.assertIn(cond, esd["final"])
                    block = esd["final"][cond]
                    for field in ("accuracy", "macro_f1", "generation_exact_match", "n"):
                        self.assertIn(field, block)
                self.assertIn("aud_linear_probe", esd)

                must = data["tasks"]["mustard"]
                self.assertGreater(must["n_train"], 0)
                self.assertGreater(must["n_test"], 0)
                self.assertFalse(set(must["protocol"]["train_speakers"]) & set(must["protocol"]["test_speakers"]))
                for cond in ("Full", "Blind", "Deaf", "Text-only", "Swapped"):
                    self.assertIn(cond, must["final"])
                    block = must["final"][cond]
                    for field in ("accuracy", "macro_f1", "generation_exact_match", "n"):
                        self.assertIn(field, block)
                self.assertTrue(len(esd["eval_history"]) >= 1)
                self.assertTrue(len(must["eval_history"]) >= 1)


if __name__ == "__main__":
    unittest.main()
