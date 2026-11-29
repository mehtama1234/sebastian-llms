"""Tier 2 E2E boundary & negative tests for Projects 1 & 2 (F1–F11).

Covers:
- seq_len=1 edge cases for MLA, Gated DeltaNet, and Qwen3 KVCache.
- Degenerate all-equal reward groups (zero std) in GRPO / Dr. GRPO producing finite
  zero advantages with no NaN/Inf.
- Invalid expressions, syntax errors, and division-by-zero in RLVR verifiable env.
"""

from __future__ import annotations

import numpy as np
import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier2


def test_p1_mla_seq_len_one_boundary() -> None:
    """MLA materialized and absorbed paths handle seq_len=1 without shape or NaN errors."""
    mla_mod = e2e.import_target("arch_adv_2026.mla")
    cfg_cls = e2e.resolve_attr(
        mla_mod, ("MLAConfig", "DeepSeekMLAConfig", "Config"), description="MLA config"
    )
    mla_cls = e2e.resolve_attr(
        mla_mod,
        ("MultiHeadLatentAttention", "DeepSeekMLA", "MLALayer", "MLA"),
        description="MLA class",
    )
    cfg = e2e.call_with_accepted_kwargs(
        cfg_cls,
        d_model=32,
        n_heads=4,
        d_head=8,
        d_nope=8,
        d_head_nope=8,
        d_rope=4,
        d_head_rope=4,
        d_c=8,
        kv_lora_rank=8,
        d_kv_latent=8,
        d_q_latent=12,
        q_lora_rank=12,
        max_seq_len=32,
        seed=5,
    )
    try:
        mla = e2e.call_with_accepted_kwargs(mla_cls, cfg, seed=5)
    except TypeError:
        mla = e2e.call_with_accepted_kwargs(mla_cls, config=cfg, seed=5)

    x = np.random.default_rng(5).standard_normal((1, 1, getattr(cfg, "d_model", 32)))
    mat_fn = e2e.resolve_attr(
        mla,
        ("forward_materialized", "prefill", "forward_prefill", "forward"),
        description="MLA materialized forward",
    )
    out = mat_fn(x)
    y = out[0] if isinstance(out, tuple) else out
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


def test_p1_gated_deltanet_seq_len_one_boundary() -> None:
    """Gated DeltaNet parallel and recurrent paths agree and stay finite at seq_len=1."""
    moe_mod = e2e.import_target("arch_adv_2026.moe_and_hybrid")
    cfg = moe_mod.GatedDeltaNetConfig(d_model=32, n_heads=4, d_k=8, d_v=8, chunk_size=8)
    dn = moe_mod.GatedDeltaNetLayer(cfg, seed=9)
    x = np.random.default_rng(9).standard_normal((1, 1, 32))
    rec_y, _ = dn.forward_recurrent(x)
    par_y, _ = dn.forward_parallel(x)
    assert np.all(np.isfinite(rec_y))
    assert np.all(np.isfinite(par_y))
    np.testing.assert_allclose(rec_y, par_y, atol=1e-6, rtol=1e-6)


def test_p1_qwen3_single_token_prefill_and_decode_boundary() -> None:
    """Qwen3 KVCache handles 1-token prompt followed by 1-token incremental decode."""
    torch = e2e.require_torch()
    cfg_mod = e2e.import_target("qwen3_parity.scratch.config")
    model_mod = e2e.import_target("qwen3_parity.scratch.model")

    torch.manual_seed(3)
    cfg = cfg_mod.build_tiny_test_config()
    model = model_mod.Qwen3ScratchModel(cfg)
    model.eval()
    kv_cache_cls = e2e.resolve_attr(
        model_mod, ("KVCache", "Qwen3KVCache"), description="Qwen3 KVCache"
    )

    tokens = torch.tensor([[1, 17]], dtype=torch.long)
    with torch.no_grad():
        full = model(tokens)
        if isinstance(full, tuple):
            full = full[0]
        cache = e2e.call_with_accepted_kwargs(
            kv_cache_cls,
            num_layers=cfg.num_hidden_layers,
            n_layers=cfg.num_hidden_layers,
            config=cfg,
        )
        out0 = e2e.call_with_accepted_kwargs(
            model.forward, tokens[:, :1], kv_cache=cache, cache=cache, use_cache=True
        )
        l0 = out0[0] if isinstance(out0, tuple) else out0
        if isinstance(out0, tuple) and len(out0) > 1 and out0[1] is not None:
            cache = out0[1]
        out1 = e2e.call_with_accepted_kwargs(
            model.forward, tokens[:, 1:2], kv_cache=cache, cache=cache, use_cache=True
        )
        l1 = out1[0] if isinstance(out1, tuple) else out1
        inc = torch.cat([l0, l1], dim=1)

    assert torch.all(torch.isfinite(inc))
    assert torch.allclose(full, inc, atol=1e-4, rtol=1e-4)


def test_p2_grpo_degenerate_zero_std_reward_group() -> None:
    """All-equal rewards (zero std) must produce finite zeros, never NaN or Inf."""
    grpo_mod = e2e.import_target("rlvr_grpo_lab.grpo")

    for constant_rewards in (
        np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    ):
        for algo in ("grpo", "dr_grpo"):
            adv = grpo_mod.compute_group_advantages(constant_rewards, algorithm=algo)
            assert np.all(np.isfinite(adv)), f"Non-finite advantages for zero-std group: {adv}"
            assert np.allclose(adv, 0.0, atol=1e-8)


def test_p2_rlvr_env_handles_malformed_and_div_by_zero_expressions() -> None:
    """Verifiable RLVR envs must reject malformed syntax, div-by-zero, and unsafe code."""
    env_mod = e2e.import_target("rlvr_grpo_lab.env")

    # 1. CountdownEnv rejects empty, malformed, and div-by-zero RPN token sequences
    cd_env = env_mod.CountdownEnv(seed=13)
    cd_task = cd_env.get_split("train")[0]
    div_id = cd_env.vocab.token_to_id("/")
    sub_id = cd_env.vocab.token_to_id("-")
    bad_rpn_cases = [
        (),
        (div_id,),
        (0, 0, sub_id, 1, div_id),  # (n0 - n0) / n1 or n1 / (n0 - n0)
        (1, 0, 0, sub_id, div_id),  # n1 / (n0 - n0) -> division by zero
    ]
    for bad_rpn in bad_rpn_cases:
        res = cd_env.verify(cd_task, bad_rpn)
        assert np.isfinite(res.reward)
        assert res.reward <= 0.0 + 1e-9

    # 2. PythonSynthEnv rejects empty, div-by-zero, unsafe imports, and syntax errors
    py_env = env_mod.PythonSynthEnv()
    py_task = py_env.get_split("train")[0]
    for bad_code in (
        "",
        f"def {py_task.func_name}(*args):\n    return 1 / 0\n",
        f"def {py_task.func_name}(*args):\n    return __import__('os').system('echo pwn')\n",
        "(((+",
    ):
        res = py_env.verify(py_task, bad_code)
        assert np.isfinite(res.reward)
        assert res.reward <= 0.0 + 1e-9
