"""Unit and integration tests for inference_systems_lab.roofline (F17 + Contract 1)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from inference_systems_lab.roofline import (
    A100_80GB,
    BF16_BYTES,
    H100_SXM,
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    RTX_4090,
    ArchitectureSpec,
    HardwareSpec,
    analyze_decode,
    analyze_prefill,
    batch_size_crossover,
    benchmark_gemv_vs_gemm,
    compare_kv_footprints,
    kv_cache_bytes,
    kv_cache_bytes_gqa,
    kv_cache_bytes_hybrid_deltanet,
    kv_cache_bytes_mha,
    kv_cache_bytes_mla,
    max_vram_batch_size,
)


def test_hardware_presets_and_ridge_point() -> None:
    assert H100_SXM.ridge_point == pytest.approx(989e12 / 3.35e12, rel=1e-12)
    assert A100_80GB.ridge_point == pytest.approx(312e12 / 2.0e12, rel=1e-12)
    assert RTX_4090.ridge_point == pytest.approx(165e12 / 1.008e12, rel=1e-12)
    assert set(HARDWARE_PRESETS.keys()) == {"h100_sxm", "a100_80gb", "rtx_4090"}

    custom = HardwareSpec("Custom", peak_flops=100e12, memory_bandwidth_bytes_per_s=1e12, vram_bytes=16 * 1024**3)
    assert custom.ridge_point == pytest.approx(100.0)
    assert custom.to_dict()["ridge_point"] == pytest.approx(100.0)

    with pytest.raises(ValueError):
        HardwareSpec("Bad", peak_flops=0.0, memory_bandwidth_bytes_per_s=1e12, vram_bytes=1024)


def test_contract1_exact_kv_cache_formulas() -> None:
    # MHA: 2 * n_layers * n_query_heads * head_dim * seq_len * batch_size * dtype_bytes
    assert kv_cache_bytes_mha(32, 32, 128, seq_len=1024, batch_size=2, dtype_bytes=BF16_BYTES) == (
        2 * 32 * 32 * 128 * 1024 * 2 * 2
    )
    # GQA: 2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * dtype_bytes
    assert kv_cache_bytes_gqa(32, 8, 128, seq_len=1024, batch_size=2, dtype_bytes=BF16_BYTES) == (
        2 * 32 * 8 * 128 * 1024 * 2 * 2
    )
    # MLA: n_layers * (d_c + d_rope) * seq_len * batch_size * dtype_bytes
    assert kv_cache_bytes_mla(61, 512, 64, seq_len=4096, batch_size=3, dtype_bytes=BF16_BYTES) == (
        61 * (512 + 64) * 4096 * 3 * 2
    )
    # Hybrid Gated DeltaNet: linear O(1)-in-S + attention linear-in-S
    kv_per_layer_tok = 2 * 8 * 128 * BF16_BYTES
    hybrid_s100 = kv_cache_bytes_hybrid_deltanet(
        n_linear_layers=24,
        n_linear_heads=32,
        d_k=128,
        d_v=128,
        n_attn_layers=8,
        kv_attn_bytes_per_layer_per_token=kv_per_layer_tok,
        seq_len=100,
        batch_size=2,
        state_dtype_bytes=BF16_BYTES,
    )
    expected_s100 = 24 * 32 * 128 * 128 * 2 * 2 + 8 * kv_per_layer_tok * 100 * 2
    assert hybrid_s100 == expected_s100


def test_unified_kv_cache_dispatch_and_scaling_properties() -> None:
    mha = MODEL_PRESETS["mha_7b"]
    gqa = MODEL_PRESETS["llama3_8b_gqa"]
    mla = MODEL_PRESETS["deepseek_v3_mla"]
    hybrid = MODEL_PRESETS["hybrid_deltanet_3to1"]

    # GQA with 8 KV heads vs MHA with 32 query heads -> exact 4x reduction
    assert kv_cache_bytes(mha, 4096) == 4 * kv_cache_bytes(gqa, 4096)

    # MLA drastically smaller than equivalent 128-head MHA
    equiv_mha_bytes = kv_cache_bytes_mha(
        mla.n_layers, mla.n_query_heads, mla.head_dim, seq_len=4096, batch_size=1
    )
    mla_bytes = kv_cache_bytes(mla, 4096)
    assert mla_bytes < equiv_mha_bytes / 40

    # Pure linear DeltaNet (0 attention layers) has strictly O(1) state size independent of seq_len
    pure_linear = ArchitectureSpec(
        name="Pure-DeltaNet",
        attention_type="hybrid_deltanet",
        n_layers=16,
        d_model=2048,
        n_query_heads=16,
        head_dim=128,
        n_kv_heads=16,
        total_params=1_500_000_000,
        active_params=1_500_000_000,
        n_linear_layers=16,
        n_linear_heads=16,
        d_k=128,
        d_v=128,
    )
    assert kv_cache_bytes(pure_linear, 512) == kv_cache_bytes(pure_linear, 131072)

    # Hybrid 3:1 DeltaNet beats GQA at long sequences (e.g., 32k)
    assert kv_cache_bytes(hybrid, 32768) < kv_cache_bytes(gqa, 32768)


def test_prefill_vs_decode_regimes_and_prefix_cache_savings() -> None:
    model = MODEL_PRESETS["llama3_8b_gqa"]
    prefill = analyze_prefill(model, H100_SXM, batch_size=1, seq_len=2048)
    decode = analyze_decode(model, H100_SXM, batch_size=1, seq_len=2048)

    assert prefill.regime == "compute_bound"
    assert decode.regime == "memory_bound"
    assert prefill.arithmetic_intensity > H100_SXM.ridge_point
    assert decode.arithmetic_intensity < H100_SXM.ridge_point
    assert prefill.mfu == pytest.approx(1.0, rel=1e-6)
    assert decode.mfu < 0.05

    # Prefix caching reduces prefill FLOPs and TTFT substantially
    cached_prefill = analyze_prefill(model, H100_SXM, batch_size=1, seq_len=2048, cached_prefix_len=1800)
    assert cached_prefill.uncached_tokens == 248
    assert cached_prefill.flops < prefill.flops * 0.2
    assert cached_prefill.latency_s < prefill.latency_s * 0.5

    # Full cache hit -> 0 latency
    full_hit = analyze_prefill(model, H100_SXM, batch_size=1, seq_len=2048, cached_prefix_len=2048)
    assert full_hit.regime == "cached"
    assert full_hit.latency_s == 0.0


def test_batch_size_crossover_exactness_and_infinite_regime() -> None:
    # At S=256 on H100 SXM, Llama-3-8B GQA has a finite crossover batch size B*
    model = MODEL_PRESETS["llama3_8b_gqa"]
    seq_len = 256
    b_star = batch_size_crossover(model, H100_SXM, seq_len=seq_len)
    assert math.isfinite(b_star) and b_star > 1.0

    below = analyze_decode(model, H100_SXM, batch_size=max(1, int(math.floor(b_star)) - 1), seq_len=seq_len)
    above = analyze_decode(model, H100_SXM, batch_size=int(math.ceil(b_star)) + 1, seq_len=seq_len)
    assert below.regime == "memory_bound"
    assert above.regime == "compute_bound"

    # DeepSeek-V3 MLA keeps KV cache small enough to reach finite B* even at S=2048 on H100
    mla = MODEL_PRESETS["deepseek_v3_mla"]
    b_star_mla = batch_size_crossover(mla, H100_SXM, seq_len=2048)
    assert math.isfinite(b_star_mla) and b_star_mla > 1.0

    # For MHA on high-ridge H100 at long context, KV bandwidth dominates -> B* == inf
    mha = MODEL_PRESETS["mha_7b"]
    b_star_extreme = batch_size_crossover(mha, H100_SXM, seq_len=4096)
    assert math.isinf(b_star_extreme)


def test_max_vram_batch_size_and_compare_kv_footprints() -> None:
    gqa = MODEL_PRESETS["llama3_8b_gqa"]
    b_max = max_vram_batch_size(gqa, H100_SXM, seq_len=4096)
    assert b_max > 50

    # Verify b_max fits and b_max + 1 exceeds usable VRAM
    usable = int(H100_SXM.vram_bytes * 0.95)
    assert gqa.total_weight_bytes + kv_cache_bytes(gqa, 4096, b_max) <= usable
    assert gqa.total_weight_bytes + kv_cache_bytes(gqa, 4096, b_max + 1) > usable

    # DeepSeek-V3 671B doesn't fit in a single 80GB GPU
    assert max_vram_batch_size(MODEL_PRESETS["deepseek_v3_mla"], H100_SXM, seq_len=4096) == 0

    rows = compare_kv_footprints([MODEL_PRESETS["mha_7b"], gqa], seq_lengths=(512, 2048))
    assert len(rows) == 4
    assert all(r["kv_bytes"] > 0 for r in rows)


def test_empirical_gemv_vs_gemm_benchmark() -> None:
    points = benchmark_gemv_vs_gemm(
        in_dim=512,
        out_dim=512,
        batch_sizes=(1, 8, 64),
        repeats=5,
        dtype=np.float32,
        seed=7,
    )
    assert len(points) == 3
    # Arithmetic intensity must strictly increase with batch size
    assert points[0].arithmetic_intensity < points[1].arithmetic_intensity < points[2].arithmetic_intensity
    # Every timed matmul must report positive throughput and exact FLOPs/bytes accounting
    for p in points:
        assert p.flops == 2 * p.batch_size * 512 * 512
        assert p.bytes_transferred == (p.batch_size * 512 + 512 * 512 + p.batch_size * 512) * 4
        assert p.latency_s > 0.0
        assert p.achieved_gflops > 0.0
        assert p.achieved_gb_per_s > 0.0
    assert points[0].to_dict()["batch_size"] == 1


def test_compare_kv_footprints_batch_size_zero_and_negative() -> None:
    """Regression test: compare_kv_footprints(batch_size=0) must not raise ZeroDivisionError."""
    rows = compare_kv_footprints([MODEL_PRESETS["llama3_8b_gqa"]], [128], batch_size=0)
    assert len(rows) == 1
    assert rows[0]["kv_bytes"] == 0
    assert rows[0]["kv_mib"] == 0.0
    assert rows[0]["bytes_per_token"] == 0.0

    with pytest.raises(ValueError, match="batch_size"):
        compare_kv_footprints([MODEL_PRESETS["llama3_8b_gqa"]], [128], batch_size=-1)


def test_hardware_spec_rejects_non_finite_floats() -> None:
    """Defensive hardening: HardwareSpec rejects nan and inf compute/bandwidth values."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="peak_flops"):
            HardwareSpec("Bad", peak_flops=bad, memory_bandwidth_bytes_per_s=1e12, vram_bytes=1024)
        with pytest.raises(ValueError, match="memory_bandwidth_bytes_per_s"):
            HardwareSpec("Bad", peak_flops=1e12, memory_bandwidth_bytes_per_s=bad, vram_bytes=1024)

