from __future__ import annotations

import json

import numpy as np
import pytest

from arch_adv_2026.mla import (
    BF16_BYTES,
    MLAConfig,
    MLAKVCache,
    MultiHeadLatentAttention,
    benchmark_kv_cache_footprint,
    kv_cache_bytes_gqa,
    kv_cache_bytes_mha,
    kv_cache_bytes_mla,
    main,
    verify_absorption_equivalence,
)


@pytest.mark.parametrize("d_q", [24, None])
def test_mla_materialized_vs_absorbed_full_and_decode_float64(d_q: int | None) -> None:
    cfg = MLAConfig(
        d_model=48,
        n_heads=4,
        d_nope=12,
        d_rope=8,
        d_v=12,
        d_c=16,
        d_q=d_q,
        dtype="float64",
    )
    res = verify_absorption_equivalence(cfg, batch_size=2, prefill_len=7, decode_steps=5, seed=13)
    assert res.allclose_full
    assert res.allclose_decode
    assert res.max_abs_diff_full < 1e-10
    assert res.max_abs_diff_decode < 1e-10
    assert res.cache_nbytes == res.expected_cache_nbytes


def test_mla_materialized_vs_absorbed_float32() -> None:
    cfg = MLAConfig(
        d_model=32,
        n_heads=4,
        d_nope=8,
        d_rope=8,
        d_v=8,
        d_c=12,
        d_q=16,
        dtype="float32",
    )
    res = verify_absorption_equivalence(cfg, batch_size=2, prefill_len=6, decode_steps=4, seed=19)
    assert res.allclose_full
    assert res.allclose_decode
    assert res.max_abs_diff_full < 1e-5
    assert res.max_abs_diff_decode < 1e-5


def test_mla_chunked_absorbed_decode_and_cache_shapes() -> None:
    cfg = MLAConfig(d_model=32, n_heads=4, d_nope=8, d_rope=6, d_v=8, d_c=10, d_q=16)
    mla = MultiHeadLatentAttention(cfg, seed=5)
    rng = np.random.default_rng(6)
    x = rng.standard_normal((2, 11, cfg.d_model))

    ref = mla.forward_materialized(x)
    cache = MLAKVCache()
    chunks = [x[:, :4, :], x[:, 4:7, :], x[:, 7:, :]]
    outs = [mla.forward_absorbed(c, kv_cache=cache) for c in chunks]
    combined = np.concatenate(outs, axis=1)

    assert np.allclose(ref, combined, atol=1e-10)
    assert cache.seq_len == 11
    assert cache.c_kv is not None and cache.c_kv.shape == (2, 11, cfg.d_c)
    assert cache.k_rope is not None and cache.k_rope.shape == (2, 11, cfg.d_rope)
    assert cache.nbytes == kv_cache_bytes_mla(
        n_layers=1,
        d_c=cfg.d_c,
        d_rope=cfg.d_rope,
        seq_len=11,
        batch_size=2,
        dtype_bytes=8,
    )


def test_mla_causal_masking_and_decoupled_rope_offset() -> None:
    cfg = MLAConfig(d_model=32, n_heads=4, d_nope=8, d_rope=8, d_v=8, d_c=12, d_q=16)
    mla = MultiHeadLatentAttention(cfg, seed=9)
    rng = np.random.default_rng(10)
    x = rng.standard_normal((1, 8, cfg.d_model))
    x_perturbed = x.copy()
    x_perturbed[:, 5:, :] += 5.0

    y1 = mla.forward_absorbed(x)
    y2 = mla.forward_absorbed(x_perturbed)
    assert np.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-12)
    assert not np.allclose(y1[:, 5:, :], y2[:, 5:, :], atol=1e-4)

    # RoPE is relative: shifting both Q and K by the same offset preserves dot products
    y_off0 = mla.forward_absorbed(x[:, :3, :], offset=0)
    y_off7 = mla.forward_absorbed(x[:, :3, :], offset=7)
    assert np.allclose(y_off0, y_off7, atol=1e-12)

    # Changing relative distance between query and cached keys MUST change attention output
    cache_a = MLAKVCache()
    cache_b = MLAKVCache()
    mla.forward_absorbed(x[:, :3, :], offset=0, kv_cache=cache_a)
    mla.forward_absorbed(x[:, :3, :], offset=0, kv_cache=cache_b)
    y_rel3 = mla.forward_absorbed(x[:, 3:4, :], offset=3, kv_cache=cache_a)
    y_rel10 = mla.forward_absorbed(x[:, 3:4, :], offset=10, kv_cache=cache_b)
    assert not np.allclose(y_rel3, y_rel10, atol=1e-4)


def test_contract1_kv_cache_byte_formulas() -> None:
    # Contract 1 exact formulas
    assert kv_cache_bytes_mha(61, 128, 128, 4096, batch_size=2, dtype_bytes=BF16_BYTES) == (
        2 * 61 * 128 * 128 * 4096 * 2 * 2
    )
    assert kv_cache_bytes_gqa(61, 8, 128, 4096, batch_size=2, dtype_bytes=BF16_BYTES) == (
        2 * 61 * 8 * 128 * 4096 * 2 * 2
    )
    assert kv_cache_bytes_mla(61, 512, 64, 4096, batch_size=2, dtype_bytes=BF16_BYTES) == (
        61 * (512 + 64) * 4096 * 2 * 2
    )

    rows = benchmark_kv_cache_footprint(seq_lens=(1024, 4096))
    assert len(rows) == 2
    assert rows[0].mla_bytes < rows[0].gqa_bytes < rows[0].mha_bytes
    assert rows[1].mla_bytes == 4 * rows[0].mla_bytes
    assert rows[0].mla_vs_mha_compression == pytest.approx((2 * 128 * 128) / (512 + 64))
    assert rows[0].mla_vs_gqa_compression == pytest.approx((2 * 8 * 128) / (512 + 64))


def test_mla_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--json", "--seq-lens", "1024", "4096"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["equivalence"]["allclose_full"] is True
    assert payload["equivalence"]["allclose_decode"] is True
    assert len(payload["kv_footprint"]) == 2
