"""Tests for the ~40M Pure-AV Next-Vector 3060 bakeoff (model, objectives, SIGReg, stream/ckpt)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mimir.model_av_encoder import (  # noqa: E402
    AVEncoder,
    AVEncoderConfig,
    AVNextVecModel,
    SIGReg,
    load_av_checkpoint,
    save_av_checkpoint,
)
from train_av_nextvec_3060 import compute_losses, sample_modality_dropout  # noqa: E402

DELTA_RMS = {"v_h1": 0.485, "v_h2": 0.588, "a_h1": 1.291, "a_h2": 1.316}


def tiny_cfg() -> AVEncoderConfig:
    return AVEncoderConfig(d_model=64, n_layers=2, n_heads=4, ffn_hidden=128, max_ticks=48, dropout=0.0)


def tiny_model(objective: str) -> AVNextVecModel:
    return AVNextVecModel(
        cfg=tiny_cfg(),
        objective=objective,
        flow_hidden=64,
        flow_layers=2,
        flow_num_samples=2,
        delta_rms=DELTA_RMS if objective != "raw_flow" else {},
        sigreg_slices=16,
    )


def make_batch(B: int = 2, T: int = 8, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "v": torch.randn(B, T, 4, 768, generator=g),
        "a": torch.randn(B, T, 4, 768, generator=g),
        "valid": torch.ones(B, T, dtype=torch.bool),
        "lengths": torch.full((B,), T, dtype=torch.long),
        "T": T,
    }


def test_full_param_counts_and_shared_backbone():
    cfg = AVEncoderConfig()
    counts = {}
    enc_keys = {}
    for obj in AVNextVecModel.OBJECTIVES:
        m = AVNextVecModel(cfg=cfg, objective=obj, delta_rms=DELTA_RMS if obj != "raw_flow" else {})
        pc = m.parameter_count()
        counts[obj] = pc
        enc_keys[obj] = tuple(sorted(k for k in m.state_dict().keys() if k.startswith("encoder.")))
    # Shared backbone is identical across all 4 objectives (~26.5M) and total flow models ~37-39M
    enc_counts = {v["encoder"] for v in counts.values()}
    assert len(enc_counts) == 1
    assert 20_000_000 <= counts["raw_flow"]["encoder"] <= 35_000_000
    assert 35_000_000 <= counts["raw_flow"]["total"] <= 45_000_000
    assert 35_000_000 <= counts["delta_flow"]["total"] <= 45_000_000
    assert 35_000_000 <= counts["delta_flow_xmodal"]["total"] <= 45_000_000
    assert counts["delta_flow_xmodal"]["total"] > counts["delta_flow"]["total"]
    assert 20_000_000 <= counts["jepa_sigreg"]["total"] <= 40_000_000
    assert all(enc_keys["raw_flow"] == k for k in enc_keys.values())


def test_encode_shapes_masks_and_layers():
    torch.manual_seed(0)
    m = AVEncoder(tiny_cfg()).eval()
    B, T = 2, 5
    v = torch.randn(B, T, 4, 768)
    a = torch.randn(B, T, 4, 768)
    with torch.no_grad():
        h = m.encode(v, a)
        assert h.shape == (B, T, 8, 64)
        hv, ha = AVEncoder.split_modalities(h)
        assert hv.shape == (B, T, 4, 64) and ha.shape == (B, T, 4, 64)
        hs = m.encode(v, a, return_all_layers=True)
        assert isinstance(hs, list) and len(hs) == m.cfg.n_layers + 1
        assert all(x.shape == (B, T, 8, 64) for x in hs)
        vm = torch.ones(B, T, dtype=torch.bool)
        am = torch.zeros(B, T, dtype=torch.bool)
        h_va = m.encode(v, a, v_mask=vm, a_mask=am)
        assert torch.isfinite(h_va).all()
        assert not torch.allclose(h_va, h)
        # Audio-only encoding (V masked) is finite for every token
        h_a_only = m.encode(v, a, v_mask=torch.zeros(B, T, dtype=torch.bool), a_mask=torch.ones(B, T, dtype=torch.bool))
        assert torch.isfinite(h_a_only).all()


def test_block_causal_and_within_tick_bidirectional():
    torch.manual_seed(1)
    cfg = tiny_cfg()
    m = AVEncoder(cfg).eval()
    B, T = 1, 4
    v = torch.randn(B, T, 4, 768)
    a = torch.randn(B, T, 4, 768)
    with torch.no_grad():
        h0 = m.encode(v, a)
        v2, a2 = v.clone(), a.clone()
        # Perturb future tick t=2..3; past ticks 0..1 must be unchanged
        v2[:, 2:] += 10.0
        a2[:, 2:] -= 7.0
        h1 = m.encode(v2, a2)
        assert torch.allclose(h0[:, :2], h1[:, :2], atol=1e-5)
        assert not torch.allclose(h0[:, 2:], h1[:, 2:], atol=1e-4)
        # Perturb a token within tick 1: should change other tokens at tick 1 (bidirectional)
        v3 = v.clone()
        v3[:, 1, 0] += 5.0
        h3 = m.encode(v3, a)
        assert not torch.allclose(h0[:, 1, 4], h3[:, 1, 4], atol=1e-5)
        assert torch.allclose(h0[:, 0], h3[:, 0], atol=1e-5)


def test_modality_dropout_never_both():
    torch.manual_seed(0)
    for _ in range(20):
        dv, da = sample_modality_dropout(256, 1.0, 1.0, torch.device("cpu"))
        assert not bool((dv & da).any())


@pytest.mark.parametrize("objective", list(AVNextVecModel.OBJECTIVES))
def test_all_objectives_loss_finite_and_backward(objective):
    torch.manual_seed(2)
    m = tiny_model(objective)
    batch = make_batch(B=2, T=8)
    loss, metrics = compute_losses(
        m, batch, torch.device("cpu"), training=True,
        df_noise_p=0.5, use_df_noise=(objective != "jepa_sigreg"), num_samples=2,
    )
    assert torch.isfinite(loss)
    assert "loss" not in metrics
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    if objective == "jepa_sigreg":
        assert "l_sigreg" in metrics and "l_jepa" in metrics
    else:
        assert "l_flow" in metrics


def test_delta_flow_xmodal_variable_lengths_and_swap():
    torch.manual_seed(3)
    m = tiny_model("delta_flow_xmodal")
    batch = make_batch(B=4, T=12)
    # simulate variable clip lengths in a padded batch
    lengths = torch.tensor([5, 12, 7, 9], dtype=torch.long)
    valid = torch.zeros(4, 12, dtype=torch.bool)
    for i, L in enumerate(lengths.tolist()):
        valid[i, :L] = True
    batch["valid"] = valid
    batch["lengths"] = lengths
    loss, metrics = compute_losses(
        m, batch, torch.device("cpu"), training=True,
        df_noise_p=0.5, use_df_noise=True, num_samples=2,
    )
    assert torch.isfinite(loss)
    assert "l_infonce" in metrics and "l_pair_swap" in metrics
    loss.backward()


def test_sigreg_gaussian_vs_collapsed():
    torch.manual_seed(0)
    reg = SIGReg(d_model=64, num_slices=64, t_max=5.0, num_t=17)
    gauss = torch.randn(4096, 64)
    collapsed = torch.zeros(4096, 64)
    low_rank = torch.randn(4096, 4) @ torch.randn(4, 64)
    l_g = reg(gauss)
    l_c = reg(collapsed)
    l_lr = reg(low_rank)
    assert torch.isfinite(l_g) and torch.isfinite(l_c) and torch.isfinite(l_lr)
    assert l_g < 0.05
    assert l_c > l_g * 5
    assert l_lr > l_g * 5


def test_flow_loss_sample_and_deterministic():
    torch.manual_seed(0)
    m = tiny_model("delta_flow").eval()
    cond = torch.randn(7, 64)
    target = torch.randn(7, 768)
    loss = m.flow_loss(cond, target, "v", horizon=1, num_samples=2)
    assert torch.isfinite(loss)
    loss.backward()
    with torch.no_grad():
        s1 = m.sample_flow(cond, "v", horizon=2, num_steps=8, num_samples=2, seed=42)
        s2 = m.sample_flow(cond, "v", horizon=2, num_steps=8, num_samples=2, seed=42)
        assert s1.shape == (7, 768)
        assert torch.allclose(s1, s2)
    d = m.normalized_delta(torch.ones(2, 3), torch.ones(2, 3) * 2.0, 0.5)
    assert torch.allclose(d, torch.ones(2, 3) / 0.5001)


def test_eval_helpers_persistence_and_effective_rank():
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_av_nextvec_3060 import effective_rank, persistence_skill

    assert persistence_skill(0.5, 1.0) == pytest.approx(0.5)
    assert persistence_skill(1.5, 1.0) == pytest.approx(-0.5)
    assert persistence_skill(float("nan"), 1.0) == 0.0

    g = torch.Generator().manual_seed(0)
    full = torch.randn(512, 16, generator=g)
    low = torch.randn(512, 2, generator=g) @ torch.randn(2, 16, generator=g)
    assert effective_rank(full) > effective_rank(low) + 5.0
    assert effective_rank(torch.ones(64, 16)) == 0.0


def test_checkpoint_roundtrip_weights_config_only(tmp_path):
    m = tiny_model("delta_flow_xmodal")
    p = tmp_path / "best.pt"
    save_av_checkpoint(m, str(p), extra={"step": 123, "val_loss": 0.5})
    payload = torch.load(p, map_location="cpu", weights_only=False)
    assert "model" in payload and "config" in payload
    assert "optimizer" not in payload and "optimizer_state" not in payload
    m2, payload2 = load_av_checkpoint(str(p))
    assert m2.objective == "delta_flow_xmodal"
    assert m2.cfg.d_model == 64 and m2.cfg.n_layers == 2
    for (k1, v1), (k2, v2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
