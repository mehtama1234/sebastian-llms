"""Tier 1 E2E feature tests for Project 1 (F7): Qwen3-from-scratch KVCache & generate().

All PyTorch imports are performed lazily via ``require_torch()`` so collection
succeeds in non-torch environments and executes in full under ``/tmp/sebastian-venv``.
"""

from __future__ import annotations

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def test_f7_qwen3_prefill_vs_incremental_kv_cache_equivalence() -> None:
    """F7: Full-sequence prefill logits must match incremental KV-cached decode logits."""
    torch = e2e.require_torch()
    cfg_mod = e2e.import_target("qwen3_parity.scratch.config")
    model_mod = e2e.import_target("qwen3_parity.scratch.model")

    torch.manual_seed(0)
    cfg = cfg_mod.build_tiny_test_config()
    model = model_mod.Qwen3ScratchModel(cfg)
    model.eval()

    kv_cache_cls = e2e.resolve_attr(
        model_mod,
        ("KVCache", "Qwen3KVCache"),
        description="Qwen3 KVCache class",
    )

    tokens = torch.tensor([[1, 7, 13, 29, 42, 55, 88]], dtype=torch.long)
    with torch.no_grad():
        full_logits = model(tokens)
        if isinstance(full_logits, tuple):
            full_logits = full_logits[0]

        # Incremental: prefill first 4 tokens, then decode remaining 3 tokens one-by-one.
        cache = e2e.call_with_accepted_kwargs(
            kv_cache_cls,
            num_layers=cfg.num_hidden_layers,
            n_layers=cfg.num_hidden_layers,
            config=cfg,
        )
        prefix_out = e2e.call_with_accepted_kwargs(
            model.forward, tokens[:, :4], kv_cache=cache, cache=cache, use_cache=True
        )
        prefix_logits = prefix_out[0] if isinstance(prefix_out, tuple) else prefix_out
        if isinstance(prefix_out, tuple) and len(prefix_out) > 1 and prefix_out[1] is not None:
            cache = prefix_out[1]

        step_logits = [prefix_logits]
        for idx in range(4, tokens.shape[1]):
            tok = tokens[:, idx : idx + 1]
            out = e2e.call_with_accepted_kwargs(
                model.forward, tok, kv_cache=cache, cache=cache, use_cache=True
            )
            logits_t = out[0] if isinstance(out, tuple) else out
            if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                cache = out[1]
            step_logits.append(logits_t)

        incremental_logits = torch.cat(step_logits, dim=1)

    assert incremental_logits.shape == full_logits.shape
    assert torch.allclose(full_logits, incremental_logits, atol=1e-4, rtol=1e-4), (
        f"Max diff between prefill and incremental KV-cached decode: "
        f"{(full_logits - incremental_logits).abs().max().item():.6e}"
    )


def test_f7_qwen3_state_dict_keys_preserved() -> None:
    """F7: Adding KVCache support must preserve canonical Qwen3ScratchModel state_dict keys."""
    torch = e2e.require_torch()
    cfg_mod = e2e.import_target("qwen3_parity.scratch.config")
    model_mod = e2e.import_target("qwen3_parity.scratch.model")

    cfg = cfg_mod.build_tiny_test_config()
    model = model_mod.Qwen3ScratchModel(cfg)
    keys = set(model.state_dict().keys())

    assert "embed_tokens.weight" in keys
    assert "norm.weight" in keys
    assert "lm_head.weight" in keys
    assert "layers.0.self_attn.q_proj.weight" in keys
    assert "layers.0.self_attn.k_proj.weight" in keys
    assert "layers.0.self_attn.v_proj.weight" in keys
    assert "layers.0.self_attn.o_proj.weight" in keys
    assert all("kv_cache" not in k and "cache" not in k for k in keys), (
        f"Transient KV cache tensors leaked into state_dict: {sorted(k for k in keys if 'cache' in k)}"
    )


def test_f7_qwen3_generate_greedy_and_top_p_temperature() -> None:
    """F7: generate() must support deterministic greedy decoding and top-p/temperature sampling."""
    torch = e2e.require_torch()
    cfg_mod = e2e.import_target("qwen3_parity.scratch.config")
    model_mod = e2e.import_target("qwen3_parity.scratch.model")

    torch.manual_seed(42)
    cfg = cfg_mod.build_tiny_test_config()
    model = model_mod.Qwen3ScratchModel(cfg)
    model.eval()

    generate_fn = e2e.resolve_attr(
        model,
        ("generate",),
        description="Qwen3ScratchModel.generate() method",
    )

    prompt = torch.tensor([[1, 5, 9]], dtype=torch.long)
    max_new = 6

    with torch.no_grad():
        greedy_a = e2e.call_with_accepted_kwargs(
            generate_fn,
            prompt,
            max_new_tokens=max_new,
            temperature=0.0,
            do_sample=False,
            eos_token_id=None,
        )
        greedy_b = e2e.call_with_accepted_kwargs(
            generate_fn,
            prompt,
            max_new_tokens=max_new,
            temperature=0.0,
            do_sample=False,
            eos_token_id=None,
        )
    assert torch.equal(greedy_a, greedy_b), "Greedy generate() must be deterministic"
    assert greedy_a.shape == (1, prompt.shape[1] + max_new)
    assert int(greedy_a.min()) >= 0 and int(greedy_a.max()) < cfg.vocab_size

    torch.manual_seed(123)
    with torch.no_grad():
        sampled = e2e.call_with_accepted_kwargs(
            generate_fn,
            prompt,
            max_new_tokens=max_new,
            temperature=0.9,
            top_p=0.9,
            do_sample=True,
            eos_token_id=None,
        )
    assert sampled.shape == (1, prompt.shape[1] + max_new)
    assert int(sampled.min()) >= 0 and int(sampled.max()) < cfg.vocab_size
