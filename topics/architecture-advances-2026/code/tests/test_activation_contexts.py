from __future__ import annotations

import json
from pathlib import Path

import pytest

from arch_adv_2026.activation_contexts import (
    ALL_MODES,
    BASELINE_MODE,
    SCHEMA_VERSION,
    WRITE_MODES,
    ActivationContextLab,
    CompiledActivationContext,
    FrozenBackboneConfig,
    LatentTamperError,
    PolicyEnvelope,
    render_benchmark_markdown,
    run_activation_context_benchmark,
    run_single_seed_benchmark,
    verify_latent_context,
    write_benchmark_artifacts,
)
from arch_adv_2026.torch_model import check_torch

TORCH_AVAILABLE = check_torch().available


def test_policy_envelope_digest_deterministic() -> None:
    p1 = PolicyEnvelope(policy_id="sovereign-v7", allowed_write_modes=WRITE_MODES, max_latent_slots=4)
    p2 = PolicyEnvelope(policy_id="sovereign-v7", allowed_write_modes=WRITE_MODES, max_latent_slots=4)
    p3 = PolicyEnvelope(policy_id="sovereign-v7", allowed_write_modes=("input_embedding",), max_latent_slots=4)
    assert p1.digest() == p2.digest()
    assert p1.digest() != p3.digest()


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_frozen_backbone_parameter_digest_unchanged_after_training() -> None:
    import torch

    cfg = FrozenBackboneConfig()
    lab = ActivationContextLab(cfg, seed=42, warm_start_steps=10)
    digest_before = lab.backbone_sha256

    g = torch.Generator().manual_seed(42)
    train_ctx = torch.randint(0, 64, (32, 32), dtype=torch.long, generator=g)
    train_q = torch.randint(0, 64, (32, 2), dtype=torch.long, generator=g)
    train_y = torch.randint(0, 8, (32,), dtype=torch.long, generator=g)

    for idx, mode in enumerate(WRITE_MODES):
        lab.train_encoder(
            mode,
            train_ctx,
            train_q,
            train_y,
            logit_slice=slice(32, 40),
            steps=8,
            batch_size=16,
            lr=5e-3,
            seed=42 + idx,
        )
        assert all(not p.requires_grad for p in lab.backbone.parameters())
        assert all(p.grad is None for p in lab.backbone.parameters())
        assert lab.backbone.parameter_digest() == digest_before


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_all_three_write_modes_forward_and_shapes() -> None:
    import torch

    cfg = FrozenBackboneConfig()
    lab = ActivationContextLab(cfg, seed=7, warm_start_steps=0)
    bsz, ctx_len, qry_len = 3, 48, 2
    ctx = torch.randint(0, cfg.vocab_size, (bsz, ctx_len), dtype=torch.long)
    qry = torch.randint(0, cfg.vocab_size, (bsz, qry_len), dtype=torch.long)

    # 1. input_embedding: (B, M, d_model)
    enc_ie = lab.create_encoder("input_embedding", seed=11)
    prefix_embeds = enc_ie(ctx)
    assert tuple(prefix_embeds.shape) == (bsz, cfg.latent_slots, cfg.d_model)
    logits_ie = lab.forward_with_mode("input_embedding", qry, prefix_embeds)
    assert tuple(logits_ie.shape) == (bsz, qry_len, cfg.vocab_size)

    # 2. hidden_residual: dict[layer_idx -> (B, 1, d_model)]
    enc_hr = lab.create_encoder("hidden_residual", seed=12)
    residual_deltas = enc_hr(ctx)
    assert set(residual_deltas.keys()) == set(range(cfg.n_layers))
    for layer_idx in range(cfg.n_layers):
        assert tuple(residual_deltas[layer_idx].shape) == (bsz, 1, cfg.d_model)
    logits_hr = lab.forward_with_mode("hidden_residual", qry, residual_deltas)
    assert tuple(logits_hr.shape) == (bsz, qry_len, cfg.vocab_size)

    # 3. all_layer_kv: dict[layer_idx -> ((B, n_kv_heads, M, head_dim), (B, n_kv_heads, M, head_dim))]
    enc_kv = lab.create_encoder("all_layer_kv", seed=13)
    prefix_kv = enc_kv(ctx)
    assert set(prefix_kv.keys()) == set(range(cfg.n_layers))
    for layer_idx in range(cfg.n_layers):
        k, v = prefix_kv[layer_idx]
        assert tuple(k.shape) == (bsz, cfg.n_kv_heads, cfg.latent_slots, cfg.head_dim)
        assert tuple(v.shape) == (bsz, cfg.n_kv_heads, cfg.latent_slots, cfg.head_dim)
    logits_kv = lab.forward_with_mode("all_layer_kv", qry, prefix_kv)
    assert tuple(logits_kv.shape) == (bsz, qry_len, cfg.vocab_size)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_latent_context_receipt_provenance_and_tamper_rejection() -> None:
    import torch

    cfg = FrozenBackboneConfig()
    policy = PolicyEnvelope(max_latent_slots=4)
    lab = ActivationContextLab(cfg, seed=42, warm_start_steps=0)
    ctx = torch.randint(0, 64, (1, 48), dtype=torch.long, generator=torch.Generator().manual_seed(9))

    packet = lab.compile_context(
        "all_layer_kv",
        ctx,
        policy=policy,
        human_summary="Compiled 48-token retrieval context into 4 KV slots.",
        seed=42,
    )
    assert packet.receipt.compression_ratio == 12.0
    assert packet.receipt.raw_token_count == 48
    assert packet.receipt.latent_slot_count == 4
    assert verify_latent_context(
        packet,
        expected_backbone_sha256=lab.backbone_sha256,
        policy=policy,
        source_tokens=ctx,
    )

    # 1. 1e-4 perturbation to latent tensor fails closed
    tampered_payload = dict(packet.payload)
    k0, v0 = tampered_payload[0]
    tampered_payload[0] = (k0.clone() + 1e-4, v0.clone())
    tampered_packet = CompiledActivationContext(
        write_mode=packet.write_mode,
        payload=tampered_payload,
        receipt=packet.receipt,
    )
    with pytest.raises(LatentTamperError, match="Latent tensor tamper"):
        verify_latent_context(
            tampered_packet,
            expected_backbone_sha256=lab.backbone_sha256,
            policy=policy,
            source_tokens=ctx,
        )

    # 2. Modified source tokens fail closed
    with pytest.raises(LatentTamperError, match="Source token tamper"):
        verify_latent_context(
            packet,
            expected_backbone_sha256=lab.backbone_sha256,
            policy=policy,
            source_tokens=ctx + 1,
        )

    # 3. Wrong backbone digest fails closed (cross-model replay blocked)
    with pytest.raises(LatentTamperError, match="Backbone digest mismatch"):
        verify_latent_context(
            packet,
            expected_backbone_sha256="f" * 64,
            policy=policy,
            source_tokens=ctx,
        )

    # 4a. Disallowed write mode fails closed
    restrictive_policy = PolicyEnvelope(policy_id="restricted", allowed_write_modes=("input_embedding",))
    with pytest.raises(LatentTamperError, match="disallowed by policy"):
        verify_latent_context(
            packet,
            expected_backbone_sha256=lab.backbone_sha256,
            policy=restrictive_policy,
            source_tokens=ctx,
        )

    # 4b. Different policy digest with allowed write mode fails closed
    different_policy = PolicyEnvelope(policy_id="other-policy", allowed_write_modes=WRITE_MODES, max_latent_slots=4)
    with pytest.raises(LatentTamperError, match="Policy envelope digest mismatch"):
        verify_latent_context(
            packet,
            expected_backbone_sha256=lab.backbone_sha256,
            policy=different_policy,
            source_tokens=ctx,
        )

    # 5. Empty human_summary_projection fails closed
    with pytest.raises(LatentTamperError, match="human_summary_projection"):
        lab.compile_context(
            "all_layer_kv",
            ctx,
            policy=policy,
            human_summary="   ",
            seed=42,
        )

    # 6. Exceeding max_latent_slots fails closed
    tiny_slot_policy = PolicyEnvelope(policy_id="tiny", allowed_write_modes=WRITE_MODES, max_latent_slots=2)
    with pytest.raises(LatentTamperError, match="violates policy max"):
        lab.compile_context(
            "all_layer_kv",
            ctx,
            policy=tiny_slot_policy,
            human_summary="Too many slots.",
            seed=42,
        )


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_activation_context_benchmark_deterministic_and_refutation_distinct(tmp_path: Path) -> None:
    report = run_activation_context_benchmark(primary_seed=42, refutation_seed=137)
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["gate_passed"] is True
    assert report["backbone_frozen_verified"] is True
    assert report["tamper_verification_passed"] is True
    assert report["refutation_distinct"] is True
    assert len(report["report_sha256"]) == 64

    for run_key in ("primary_run", "refutation_run"):
        run = report[run_key]
        assert run["backbone_sha256_before"] == run["backbone_sha256_after"]
        assert run["summary"]["all_workloads_latent_beats_text"] is True
        assert run["summary"]["best_compaction_speedup_vs_text_x"] > 1.0
        for w_name in ("retrieval_compression", "trajectory_resumption", "multi_agent_synthesis"):
            modes = run["workloads"][w_name]["modes"]
            assert set(modes.keys()) == set(ALL_MODES)
            best_lat = max(modes[m]["accuracy"] for m in WRITE_MODES)
            assert best_lat > modes[BASELINE_MODE]["accuracy"]

    # Verify artifact serialization & markdown rendering
    json_path, md_path = write_benchmark_artifacts(report, tmp_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["report_sha256"] == report["report_sha256"]
    md_text = render_benchmark_markdown(report)
    assert "Programmable Latent Context Benchmark" in md_text
    assert md_path.read_text(encoding="utf-8") == md_text


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_repeated_same_seed_metrics_deterministic() -> None:
    run1, receipt1, tamper1 = run_single_seed_benchmark(
        42,
        n_train=64,
        n_eval=32,
        train_steps=12,
        batch_size=16,
        warm_start_steps=10,
    )
    run2, receipt2, tamper2 = run_single_seed_benchmark(
        42,
        n_train=64,
        n_eval=32,
        train_steps=12,
        batch_size=16,
        warm_start_steps=10,
    )
    assert tamper1 is True and tamper2 is True
    assert run1["run_digest"] == run2["run_digest"]
    assert run1["backbone_sha256_before"] == run2["backbone_sha256_before"]
    assert run1["backbone_sha256_after"] == run2["backbone_sha256_after"]
    assert run1["summary"]["mode_mean_accuracy"] == run2["summary"]["mode_mean_accuracy"]
    assert receipt1 == receipt2
