"""Tests for multi-layer WavLM-only pilot (SALMONN-2 MLF, target modes, extractor, data compat)."""

from __future__ import annotations

import json
import math
import subprocess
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
    load_av_checkpoint,
    save_av_checkpoint,
)
from train_av_nextvec_3060 import (  # noqa: E402
    AVPairStream,
    collate_val_clips,
    compute_delta_rms,
    compute_losses,
    normalize_clip_slice,
    resolve_data_paths,
)
import extract_multilayer_wavlm_pilot as ml6  # noqa: E402

ML6_RMS = {
    "v_h1": 0.4, "v_h2": 0.5,
    "a_h1": 1.0, "a_h2": 1.1,
    "a_l2_h1": 0.7, "a_l2_h2": 0.75,
    "a_l4_h1": 0.8, "a_l4_h2": 0.9,
    "a_l6_h1": 0.9, "a_l6_h2": 0.95,
    "a_l8_h1": 1.0, "a_l8_h2": 1.05,
    "a_l10_h1": 1.1, "a_l10_h2": 1.15,
    "a_l12_h1": 1.2, "a_l12_h2": 1.3,
}
OLD_RMS = {"v_h1": 0.4, "v_h2": 0.5, "a_h1": 1.0, "a_h2": 1.1}


def tiny_cfg(audio_num_layers: int = 1) -> AVEncoderConfig:
    return AVEncoderConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_hidden=128,
        max_ticks=48, dropout=0.0, audio_num_layers=audio_num_layers,
    )


def make_batch(B: int = 2, T: int = 6, L: int = 6, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(B, T, 4, 768, generator=g)
    if L > 1:
        a = torch.randn(B, T, 4, L, 768, generator=g)
    else:
        a = torch.randn(B, T, 4, 768, generator=g)
    return {
        "v": v,
        "a": a,
        "valid": torch.ones(B, T, dtype=torch.bool),
        "lengths": torch.full((B,), T, dtype=torch.long),
        "T": T,
    }


def test_mlf_encoder_shapes_mask_no_extra_tokens_and_backward():
    torch.manual_seed(0)
    cfg = tiny_cfg(audio_num_layers=6)
    enc = AVEncoder(cfg)
    assert len(enc.a_layer_norms) == 6
    assert enc.audio_mlf[0].in_features == 6 * 768
    assert enc.audio_mlf[0].out_features == 1024
    assert enc.audio_mlf[2].out_features == cfg.d_model

    B, T = 2, 5
    v = torch.randn(B, T, 4, 768)
    a = torch.randn(B, T, 4, 6, 768)
    h = enc.encode(v, a)
    # EXACTLY 4V + 4A = 8 tokens/tick, zero extra sequence tokens
    assert h.shape == (B, T, 8, cfg.d_model)
    hv, ha = AVEncoder.split_modalities(h)
    assert hv.shape == (B, T, 4, cfg.d_model)
    assert ha.shape == (B, T, 4, cfg.d_model)
    assert torch.isfinite(h).all()

    hs = enc.encode(v, a, return_all_layers=True)
    assert len(hs) == cfg.n_layers + 1
    assert all(x.shape == (B, T, 8, cfg.d_model) for x in hs)

    # Modality masking: all-audio masked and all-vision masked stay finite and change output
    vm = torch.ones(B, T, dtype=torch.bool)
    am = torch.zeros(B, T, dtype=torch.bool)
    h_a_masked = enc.encode(v, a, v_mask=vm, a_mask=am)
    assert torch.isfinite(h_a_masked).all()
    assert not torch.allclose(h_a_masked, h)
    h_v_masked = enc.encode(v, a, v_mask=am, a_mask=vm)
    assert torch.isfinite(h_v_masked).all()
    assert not torch.allclose(h_v_masked, h)

    # Backward through MLF + encoder
    loss = h.pow(2).mean() + h_a_masked.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in enc.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in enc.a_layer_norms.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in enc.audio_mlf.parameters())

    # Wrong audio shape for multi-layer mode is rejected
    with pytest.raises(ValueError):
        enc.encode(v, torch.randn(B, T, 4, 768))


@pytest.mark.parametrize("target_mode,expected_dim", [("l12", 768), ("l4_l12", 1536)])
@pytest.mark.parametrize("objective", ["delta_flow", "delta_flow_xmodal"])
def test_multilayer_target_modes_loss_backward_and_sampling(target_mode, expected_dim, objective):
    torch.manual_seed(1)
    model = AVNextVecModel(
        cfg=tiny_cfg(audio_num_layers=6),
        objective=objective,
        flow_hidden=64,
        flow_layers=2,
        flow_num_samples=2,
        delta_rms=ML6_RMS,
        audio_target_mode=target_mode,
    )
    assert model.audio_target_dim == expected_dim
    assert model.a_flow.out_proj.out_features == expected_dim
    if target_mode == "l4_l12":
        assert model.audio_target_layers == [1, 5]
        assert model.audio_target_names == ["l4", "l12"]
    else:
        assert model.audio_target_layers == [5]
        assert model.audio_target_names == ["l12"]

    batch = make_batch(B=2, T=8, L=6)
    loss, metrics = compute_losses(
        model, batch, torch.device("cpu"), training=True,
        p_drop_v=0.0, p_drop_a=0.0, df_noise_p=0.5, use_df_noise=True, num_samples=2,
    )
    assert torch.isfinite(loss), metrics
    assert "loss" not in metrics
    assert "l_flow" in metrics
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert model.a_flow.out_proj.weight.grad is not None
    assert torch.isfinite(model.a_flow.out_proj.weight.grad).all()

    # Modality masking in loss space stays finite / NaN-free for both target modes
    loss_m, metrics_m = compute_losses(
        model, batch, torch.device("cpu"), training=True,
        p_drop_v=0.5, p_drop_a=0.5, df_noise_p=0.5, use_df_noise=True, num_samples=2,
    )
    assert torch.isfinite(loss_m), metrics_m
    assert all(math.isfinite(float(v)) for v in metrics_m.values())

    # Deterministic flow sampling returns the target dim for audio
    model.eval()
    cond = torch.randn(5, model.cfg.d_model)
    with torch.no_grad():
        s1 = model.sample_flow(cond, "a", horizon=1, num_steps=8, num_samples=2, seed=42)
        s2 = model.sample_flow(cond, "a", horizon=1, num_steps=8, num_samples=2, seed=42)
        sv = model.sample_flow(cond, "v", horizon=2, num_steps=8, num_samples=2, seed=42)
    assert s1.shape == (5, expected_dim)
    assert sv.shape == (5, 768)
    assert torch.isfinite(s1).all()
    assert torch.allclose(s1, s2)


def test_multilayer_l4_l12_rejects_single_layer_config():
    with pytest.raises(ValueError):
        AVNextVecModel(cfg=tiny_cfg(audio_num_layers=1), objective="delta_flow", audio_target_mode="l4_l12")


def test_single_layer_backward_compatible_state_dict_and_old_checkpoint(tmp_path):
    torch.manual_seed(2)
    cfg = AVEncoderConfig()
    assert cfg.audio_num_layers == 1
    m = AVNextVecModel(cfg=cfg, objective="delta_flow", delta_rms=OLD_RMS)
    assert m.audio_num_layers == 1
    assert m.audio_target_mode == "l12"
    assert m.audio_target_dim == 768
    assert m.a_flow.out_proj.out_features == 768
    keys = m.state_dict().keys()
    assert not any("audio_mlf" in k or "a_layer_norms" in k for k in keys)

    # Single-layer a_sub4 [B,T,4,768] still works untouched
    batch = make_batch(B=2, T=6, L=1)
    loss, metrics = compute_losses(
        m, batch, torch.device("cpu"), training=True,
        p_drop_v=0.15, p_drop_a=0.15, df_noise_p=0.5, use_df_noise=True, num_samples=2,
    )
    assert torch.isfinite(loss)
    loss.backward()

    # New checkpoint round-trip
    p = tmp_path / "new.pt"
    save_av_checkpoint(m, str(p))
    m2, _ = load_av_checkpoint(str(p))
    assert m2.audio_num_layers == 1 and m2.audio_target_mode == "l12"
    for (k1, v1), (k2, v2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

    # Simulate a pre-mimir-14 checkpoint payload (no audio_num_layers/audio_target_mode keys)
    payload = torch.load(p, map_location="cpu", weights_only=False)
    payload["config"].pop("audio_num_layers", None)
    payload["config"].pop("audio_target_mode", None)
    payload["config"]["encoder_cfg"].pop("audio_num_layers", None)
    payload["config"]["encoder_cfg"].pop("audio_mlf_hidden", None)
    old_p = tmp_path / "old.pt"
    torch.save(payload, old_p)
    m_old, _ = load_av_checkpoint(str(old_p))
    assert m_old.audio_num_layers == 1 and m_old.audio_target_mode == "l12"
    for (k1, v1), (k2, v2) in zip(m.state_dict().items(), m_old.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

    # Multi-layer checkpoint round-trip preserves config
    mm = AVNextVecModel(
        cfg=tiny_cfg(audio_num_layers=6), objective="delta_flow",
        flow_hidden=64, flow_layers=2, delta_rms=ML6_RMS, audio_target_mode="l4_l12",
    )
    pm = tmp_path / "ml6.pt"
    save_av_checkpoint(mm, str(pm))
    mm2, _ = load_av_checkpoint(str(pm))
    assert mm2.audio_num_layers == 6 and mm2.audio_target_mode == "l4_l12"
    assert mm2.a_flow.out_proj.out_features == 1536
    for (k1, v1), (k2, v2) in zip(mm.state_dict().items(), mm2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)


def test_audio_subframe_pooling_shapes_and_l12_identity():
    torch.manual_seed(4)
    T, L = 5, 6
    hidden = [torch.randn(23 + i, 768) for i in range(L)]
    subs = ml6.audio_hidden_to_subframes(hidden, T)
    assert subs.shape == (T, 4, L, 768)
    assert subs.dtype == torch.float32
    # layer -1 == single-layer L12 extraction (identical st/en subframe formula)
    only_last = ml6.audio_hidden_to_subframes([hidden[-1]], T)
    assert torch.allclose(subs[:, :, -1, :], only_last[:, :, 0, :])
    # manual check for first subframe of last layer
    h = hidden[-1].float()
    F_tot = h.shape[0]
    st = 0
    en = max(1, min(int(round(1 / (T * 4) * F_tot)), F_tot))
    assert torch.allclose(subs[0, 0, -1, :], h[st:en].mean(dim=0))


def test_extractor_smoke_test_cli(tmp_path):
    out_dir = tmp_path / "smoke"
    script = ROOT / "scripts" / "extract_multilayer_wavlm_pilot.py"
    res = subprocess.run(
        [sys.executable, str(script), "--smoke-test", "--out-dir", str(out_dir)],
        capture_output=True, text=True, timeout=180,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "[smoke] OK" in res.stdout
    probe_json = out_dir / "raw_l12_vs_ml6_probe.json"
    assert probe_json.exists()
    probe = json.loads(probe_json.read_text())
    assert probe["smoke"] is True
    for variant in ("raw_l12", "raw_ml6", "raw_scalar_weighted_sum"):
        for cond in ("full", "audio_only"):
            for h in ("linear", "mlp"):
                assert variant in probe["cremad"]["results"]
                assert h in probe["cremad"]["results"][variant][cond]
        for h in ("linear", "mlp"):
            v = probe["voxparadox"][variant][h]
            assert v["n_tasks"] == 10
            assert 0.0 <= v["macro_gt_acc"] <= 1.0
    stats = torch.load(out_dir / "stats_ml6.pt", map_location="cpu", weights_only=False)
    assert stats["v_mean"].shape == (768,)
    assert stats["a_ml6_mean"].shape == (6, 768)
    assert stats["a_ml6_std"].shape == (6, 768)
    assert stats["a_mean"].shape == (768,)
    assert torch.allclose(stats["a_mean"], stats["a_ml6_mean"][-1])
    crema = torch.load(out_dir / "cremad_ml6.pt", map_location="cpu", weights_only=False)
    assert crema["train"][0]["a_ml6"].shape[2] == 6
    assert crema["train"][0]["v_2x2"].shape[-1] == 768


def _make_pilot_dataset(tmp_path: Path, n_train: int = 3, n_val: int = 2, T: int = 6) -> Path:
    d = tmp_path / "pilot"
    (d / "train_shards").mkdir(parents=True)
    g = torch.Generator().manual_seed(7)
    tr = []
    for i in range(n_train):
        tr.append({
            "source": "finevideo", "clip_id": f"tr_{i}", "video_id": f"vid_tr_{i}",
            "is_val": False, "num_ticks": T, "has_v": True, "has_a": True,
            "v_2x2": torch.randn(T, 4, 768, generator=g).half(),
            "a_ml6": torch.randn(T, 4, 6, 768, generator=g).half(),
        })
    va = []
    for i in range(n_val):
        va.append({
            "source": "finevideo", "clip_id": f"va_{i}", "video_id": f"vid_va_{i}",
            "is_val": True, "num_ticks": T, "has_v": True, "has_a": True,
            "v_2x2": torch.randn(T, 4, 768, generator=g).half(),
            "a_ml6": torch.randn(T, 4, 6, 768, generator=g).half(),
        })
    torch.save(tr, d / "train_shards" / "pilot_ml6_s000.pt")
    torch.save(va, d / "val_ml6.pt")
    stats = ml6.compute_stats_from_records(tr)
    torch.save(stats, d / "stats_ml6.pt")
    return d


def test_pilot_dataset_stream_l1_slices_last_layer_and_l6_batches(tmp_path):
    d = _make_pilot_dataset(tmp_path)
    stats_path, val_path = resolve_data_paths(d)
    assert stats_path.name == "stats_ml6.pt"
    assert val_path.name == "val_ml6.pt"
    stats = torch.load(stats_path, map_location="cpu", weights_only=False)

    r = torch.load(d / "train_shards" / "pilot_ml6_s000.pt", map_location="cpu", weights_only=False)[0]
    v1, a1 = normalize_clip_slice(r, stats, 1, 0, 6)
    assert v1.shape == (6, 4, 768)
    assert a1.shape == (6, 4, 768)
    expected_a1 = (r["a_ml6"][:6].float()[:, :, -1, :] - stats["a_mean"]) / stats["a_std"]
    assert torch.allclose(a1, expected_a1, atol=1e-5)

    v6, a6 = normalize_clip_slice(r, stats, 6, 0, 6)
    assert a6.shape == (6, 4, 6, 768)

    rms = compute_delta_rms(d, stats, max_clips=10)
    for k in (
        "v_h1", "v_h2", "a_h1", "a_h2", "a_l4_h1", "a_l4_h2", "a_l12_h1", "a_l12_h2",
        "a_l2_h1", "a_l2_h2", "a_l6_h1", "a_l6_h2", "a_l8_h1", "a_l8_h2", "a_l10_h1", "a_l10_h2",
    ):
        assert k in rms and rms[k] > 0

    stream1 = AVPairStream(d, stats, max_ram_gb=0.5, seed=42, max_ticks=4, audio_num_layers=1)
    b1 = stream1.get_batch(2)
    assert b1["v"].shape == (2, 4, 4, 768)
    assert b1["a"].shape == (2, 4, 4, 768)
    assert torch.isfinite(b1["a"]).all()

    stream6 = AVPairStream(d, stats, max_ram_gb=0.5, seed=42, max_ticks=4, audio_num_layers=6)
    b6 = stream6.get_batch(2)
    assert b6["v"].shape == (2, 4, 4, 768)
    assert b6["a"].shape == (2, 4, 4, 6, 768)
    assert torch.isfinite(b6["a"]).all()

    val1 = collate_val_clips(d, stats, max_clips=2, max_ticks=6, audio_num_layers=1)
    assert val1["a"].shape == (2, 6, 4, 768)
    val6 = collate_val_clips(d, stats, max_clips=2, max_ticks=6, audio_num_layers=6)
    assert val6["a"].shape == (2, 6, 4, 6, 768)

    # eval loader normalization parity
    import eval_av_nextvec_3060 as ev
    ev_v1, ev_a1, ev_T = ev.normalize_clip(r, stats, audio_num_layers=1)
    assert ev_T == 6 and ev_a1.shape == (6, 4, 768)
    assert torch.allclose(ev_a1, a1, atol=1e-5)
    ev_v6, ev_a6, _ = ev.normalize_clip(r, stats, audio_num_layers=6)
    assert ev_a6.shape == (6, 4, 6, 768)
    clip_l6 = {"v": ev_v6, "a": ev_a6, "T": 6}
    raw_feats = ev.baseline_raw_features([clip_l6], "full")
    assert raw_feats.shape == (1, 2 * 768)  # raw baseline remains WavLM L12 dim


def test_eval_raw_ml6_baseline_matches_phase2_raw_probe():
    """Frozen eval raw ML6 baseline must be exactly SALMONN-2 LN+concat of raw a_ml6."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_av_nextvec_3060 as ev
    torch.manual_seed(5)
    T, L = 5, 6
    a_raw = torch.randn(T, 4, L, 768)
    v_raw = torch.randn(T, 4, 768)
    stats = {
        "v_mean": v_raw.mean((0, 1)), "v_std": v_raw.std((0, 1)).clamp(min=1e-3),
        "a_ml6_mean": a_raw.mean((0, 1)), "a_ml6_std": a_raw.std((0, 1)).clamp(min=1e-3),
        "a_mean": a_raw[:, :, -1, :].mean((0, 1)), "a_std": a_raw[:, :, -1, :].std((0, 1)).clamp(min=1e-3),
    }
    rec = {"v_2x2": v_raw.half(), "a_ml6": a_raw.half(), "num_ticks": T, "has_v": True, "has_a": True}
    v, a, Tn = ev.normalize_clip(rec, stats, audio_num_layers=6)
    feats = ev.baseline_raw_features([{"v": v, "a": a, "T": Tn}], "a_only", baseline_mode="raw_ml6", stats=stats)
    bank = ml6.raw_audio_feature_bank([rec], stats)
    assert feats.shape == (1, L * 768)
    assert torch.allclose(feats, bank["raw_ml6"], atol=1e-5)
    v1, a1, T1 = ev.normalize_clip(rec, stats, audio_num_layers=1)
    f1 = ev.baseline_raw_features([{"v": v1, "a": a1, "T": T1}], "a_only", stats=stats)
    assert f1.shape == (1, 768)
    assert torch.allclose(f1, bank["raw_l12"], atol=1e-5)


def test_legacy_features_a100_mt_dataset_still_loads(tmp_path):
    d = tmp_path / "legacy"
    d.mkdir()
    g = torch.Generator().manual_seed(9)
    T = 6
    stats = {
        "v_mean": torch.zeros(768), "v_std": torch.ones(768),
        "a_mean": torch.zeros(768), "a_std": torch.ones(768),
    }
    tr = [{
        "source": "shofo", "clip_id": f"s{i}", "is_val": False, "num_ticks": T,
        "has_v": True, "has_a": True,
        "v_2x2": torch.randn(T, 4, 768, generator=g),
        "a_sub4": torch.randn(T, 4, 768, generator=g),
    } for i in range(2)]
    va = [{
        "source": "shofo", "clip_id": "v0", "is_val": True, "num_ticks": T,
        "has_v": True, "has_a": True,
        "v_2x2": torch.randn(T, 4, 768, generator=g),
        "a_sub4": torch.randn(T, 4, 768, generator=g),
    }]
    torch.save(stats, d / "stats_mt.pt")
    torch.save(tr, d / "shofo_mt_shard_00.pt")
    torch.save(va, d / "val_mt.pt")
    sp, vp = resolve_data_paths(d)
    assert sp.name == "stats_mt.pt" and vp.name == "val_mt.pt"
    rms = compute_delta_rms(d, stats, max_clips=10)
    for k in ("v_h1", "v_h2", "a_h1", "a_h2"):
        assert k in rms and rms[k] >= 0
    stream = AVPairStream(d, stats, max_ram_gb=0.5, seed=0, max_ticks=4, audio_num_layers=1)
    b = stream.get_batch(2)
    assert b["a"].shape == (2, 4, 4, 768)
    val = collate_val_clips(d, stats, max_clips=2, max_ticks=6, audio_num_layers=1)
    assert val["a"].shape == (1, 6, 4, 768)
    # Requesting multi-layer on legacy a_sub4 data fails clearly
    with pytest.raises(ValueError):
        collate_val_clips(d, stats, max_clips=2, max_ticks=6, audio_num_layers=6)


def test_all6_layer_conditioned_delta_flow_loss_and_sampling():
    torch.manual_seed(11)
    model = AVNextVecModel(
        cfg=tiny_cfg(audio_num_layers=6),
        objective="delta_flow",
        flow_hidden=64,
        flow_layers=2,
        flow_num_samples=2,
        delta_rms=ML6_RMS,
        audio_target_mode="all6",
    )
    assert model.audio_target_dim == 768
    assert model.a_flow.out_proj.out_features == 768
    assert model.audio_target_layers == [0, 1, 2, 3, 4, 5]
    assert model.audio_target_names == ["l2", "l4", "l6", "l8", "l10", "l12"]
    assert isinstance(model.flow_layer_emb, torch.nn.Embedding)
    assert model.flow_layer_emb.num_embeddings == 6
    assert model.audio_rms_tensor(1).shape == (6 * 768,)

    batch = make_batch(B=2, T=8, L=6)
    loss, metrics = compute_losses(
        model, batch, torch.device("cpu"), training=True,
        p_drop_v=0.0, p_drop_a=0.0, df_noise_p=0.5, use_df_noise=True, num_samples=2,
    )
    assert torch.isfinite(loss), metrics
    assert "l_flow" in metrics and "flow_a_h1" in metrics and "flow_a_h2" in metrics
    loss.backward()
    assert model.flow_layer_emb.weight.grad is not None
    assert torch.isfinite(model.flow_layer_emb.weight.grad).all()
    assert model.flow_layer_emb.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Validation (training=False) evaluates all 6 layers deterministically and stays finite.
    loss_v, metrics_v = compute_losses(
        model, batch, torch.device("cpu"), training=False,
        p_drop_v=0.0, p_drop_a=0.0, df_noise_p=0.0, use_df_noise=False, num_samples=2,
    )
    assert torch.isfinite(loss_v) and "l_flow" in metrics_v

    # Flow sampling per layer is deterministic and layer-conditioned.
    model.eval()
    cond = torch.randn(5, model.cfg.d_model)
    with torch.no_grad():
        s0a = model.sample_flow(cond, "a", horizon=1, num_steps=8, num_samples=2, seed=42, layer_idx=0)
        s0b = model.sample_flow(cond, "a", horizon=1, num_steps=8, num_samples=2, seed=42, layer_idx=0)
        s5 = model.sample_flow(cond, "a", horizon=1, num_steps=8, num_samples=2, seed=42, layer_idx=5)
    assert s0a.shape == (5, 768) and torch.isfinite(s0a).all()
    assert torch.allclose(s0a, s0b)
    assert not torch.allclose(s0a, s5)


def test_all6_rejects_single_layer_config():
    with pytest.raises(ValueError):
        AVNextVecModel(cfg=tiny_cfg(audio_num_layers=1), objective="delta_flow", audio_target_mode="all6")


def test_ml6_recon_head_loss_backward_and_masked_on_audio_drop():
    torch.manual_seed(12)
    model = AVNextVecModel(
        cfg=tiny_cfg(audio_num_layers=6),
        objective="delta_flow",
        flow_hidden=64,
        flow_layers=2,
        flow_num_samples=2,
        delta_rms=ML6_RMS,
        audio_target_mode="all6",
        ml6_recon_weight=0.25,
    )
    assert model.ml6_recon_head is not None
    assert model.ml6_recon_head.in_features == 64
    assert model.ml6_recon_head.out_features == 6 * 768
    batch = make_batch(B=2, T=8, L=6)
    loss, metrics = compute_losses(
        model, batch, torch.device("cpu"), training=True,
        p_drop_v=0.0, p_drop_a=0.0, df_noise_p=0.5, use_df_noise=True, num_samples=2,
    )
    assert torch.isfinite(loss) and "l_recon" in metrics
    assert metrics["l_recon"] > 0.0
    loss.backward()
    g = model.ml6_recon_head.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0

    # When audio is fully dropped by modality dropout, recon loss is masked to zero.
    loss_drop, metrics_drop = compute_losses(
        model, batch, torch.device("cpu"), training=True,
        p_drop_v=0.0, p_drop_a=1.0, df_noise_p=0.5, use_df_noise=True, num_samples=2,
    )
    assert torch.isfinite(loss_drop)
    assert metrics_drop["l_recon"] == pytest.approx(0.0, abs=1e-8)
    assert metrics_drop.get("flow_a_h1", 0.0) == pytest.approx(0.0, abs=1e-8)
    loss_drop.backward()


def test_ml6_residual_skip_shape_masking_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(13)
    cfg = tiny_cfg(audio_num_layers=6)
    model = AVNextVecModel(
        cfg=cfg,
        objective="delta_flow",
        flow_hidden=64,
        flow_layers=2,
        flow_num_samples=2,
        delta_rms=ML6_RMS,
        audio_target_mode="all6",
        ml6_recon_weight=0.25,
        ml6_residual_skip=True,
    )
    assert model.ml6_residual_skip is True
    assert model.cfg.residual_skip is True
    enc = model.encoder
    assert isinstance(enc.audio_skip_proj, torch.nn.Linear)
    assert enc.audio_skip_proj.in_features == 6 * 768
    assert enc.audio_skip_proj.out_features == cfg.d_model
    assert enc.audio_skip_gate is not None

    B, T = 2, 5
    v = torch.randn(B, T, 4, 768)
    a = torch.randn(B, T, 4, 6, 768)
    h = enc.encode(v, a)
    # Output remains strictly 512-d (d_model), never raw 4608-d.
    assert h.shape == (B, T, 8, cfg.d_model)
    assert torch.isfinite(h).all()
    hs = enc.encode(v, a, return_all_layers=True)
    assert len(hs) == cfg.n_layers + 1
    assert hs[-1].shape == (B, T, 8, cfg.d_model)

    # Skip wire is masked to 0 when audio is dropped: output independent of audio values.
    vm = torch.ones(B, T, dtype=torch.bool)
    am_zero = torch.zeros(B, T, dtype=torch.bool)
    h_drop1 = enc.encode(v, a, v_mask=vm, a_mask=am_zero)
    h_drop2 = enc.encode(v, torch.randn_like(a) * 3.0, v_mask=vm, a_mask=am_zero)
    assert torch.allclose(h_drop1, h_drop2, atol=1e-5)

    # With audio present, skip wire receives gradients and produces finite grads.
    loss = h.pow(2).mean()
    loss.backward()
    assert enc.audio_skip_proj.weight.grad is not None
    assert torch.isfinite(enc.audio_skip_proj.weight.grad).all()
    assert enc.audio_skip_gate.grad is not None and torch.isfinite(enc.audio_skip_gate.grad).all()

    # Full training loss (all6 + recon + skip) finite/backward.
    model.zero_grad(set_to_none=True)
    batch = make_batch(B=2, T=8, L=6)
    loss_m, metrics = compute_losses(
        model, batch, torch.device("cpu"), training=True,
        p_drop_v=0.5, p_drop_a=0.5, df_noise_p=0.5, use_df_noise=True, num_samples=2,
    )
    assert torch.isfinite(loss_m)
    assert all(math.isfinite(float(x)) for x in metrics.values())
    loss_m.backward()

    # Checkpoint round-trip preserves all new config/head/skip weights.
    p = tmp_path / "all6_recon_skip.pt"
    save_av_checkpoint(model, str(p))
    m2, payload = load_av_checkpoint(str(p))
    assert m2.audio_target_mode == "all6"
    assert m2.ml6_recon_weight == pytest.approx(0.25)
    assert m2.ml6_residual_skip is True
    assert m2.cfg.residual_skip is True
    assert m2.ml6_recon_head is not None
    assert m2.encoder.audio_skip_proj is not None
    assert m2.flow_layer_emb is not None
    assert m2.a_flow.out_proj.out_features == 768
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

