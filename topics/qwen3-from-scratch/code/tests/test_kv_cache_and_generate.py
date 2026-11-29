from __future__ import annotations

import torch

from qwen3_parity.load_weights import load_official_weights_into_scratch
from qwen3_parity.scratch.config import build_tiny_test_config
from qwen3_parity.scratch.layers import KVCache
from qwen3_parity.scratch.model import Qwen3ScratchModel, build_causal_mask
from qwen3_parity.weight_map import build_weight_mapping


def test_state_dict_keys_preserved_for_weight_mapping() -> None:
    config = build_tiny_test_config()
    model = Qwen3ScratchModel(config)
    mapping = build_weight_mapping(config)
    mapped_scratch_keys = {entry.scratch_key for entry in mapping}
    assert set(model.state_dict().keys()) == mapped_scratch_keys

    # Partial official weight loading continues to work identically
    partial_state = {
        entry.official_key: model.state_dict()[entry.scratch_key].clone()
        for entry in mapping[:5]
    }
    load_result = load_official_weights_into_scratch(model, partial_state)
    assert load_result.loaded_count == 5


def test_build_causal_mask_past_len_shapes_and_values() -> None:
    m0 = build_causal_mask(4, past_len=0, dtype=torch.float32)
    assert m0.shape == (1, 1, 4, 4)
    assert torch.all(m0[0, 0].tril() == 0.0)
    triu_r, triu_c = torch.triu_indices(4, 4, offset=1)
    assert torch.all(torch.isneginf(m0[0, 0, triu_r, triu_c]))

    # Single decode step with 5 past tokens attends to all 6 keys
    m1 = build_causal_mask(1, past_len=5, dtype=torch.float32)
    assert m1.shape == (1, 1, 1, 6)
    assert torch.all(m1 == 0.0)

    # Multi-token chunk (seq_len=3) with past_len=2
    m2 = build_causal_mask(3, past_len=2, dtype=torch.float32)
    assert m2.shape == (1, 1, 3, 5)
    assert torch.all(m2[0, 0, 0, :3] == 0.0) and torch.all(torch.isneginf(m2[0, 0, 0, 3:]))
    assert torch.all(m2[0, 0, 1, :4] == 0.0) and torch.isneginf(m2[0, 0, 1, 4])
    assert torch.all(m2[0, 0, 2, :] == 0.0)


def test_prefill_vs_incremental_kv_cache_exact_equivalence() -> None:
    torch.manual_seed(42)
    config = build_tiny_test_config()
    model = Qwen3ScratchModel(config).eval()

    batch_size = 2
    seq_len = 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        full_logits = model(input_ids)

        # Prefill 4 tokens, then decode remaining 6 tokens one by one
        kv_cache = model.create_kv_cache()
        prefill_logits = model(input_ids[:, :4], kv_cache=kv_cache)
        assert kv_cache.seq_len == 4
        assert kv_cache.offset == 4

        # Verify cache stores un-repeated KV heads (num_key_value_heads, not num_attention_heads)
        layer0_kv = kv_cache.get(0)
        assert layer0_kv is not None
        assert layer0_kv[0].shape == (batch_size, config.num_key_value_heads, 4, config.head_dim)
        assert layer0_kv[1].shape == (batch_size, config.num_key_value_heads, 4, config.head_dim)

        step_logits = [prefill_logits]
        for pos in range(4, seq_len):
            next_logits = model(input_ids[:, pos : pos + 1], kv_cache=kv_cache)
            step_logits.append(next_logits)

        incremental_logits = torch.cat(step_logits, dim=1)

    assert kv_cache.seq_len == seq_len
    assert torch.allclose(full_logits, incremental_logits, atol=1e-5, rtol=1e-5)

    # Also verify reset() clears cache cleanly
    kv_cache.reset()
    assert kv_cache.seq_len == 0
    assert kv_cache.get(0) is None


def test_chunked_kv_cache_equivalence() -> None:
    torch.manual_seed(7)
    config = build_tiny_test_config()
    model = Qwen3ScratchModel(config).eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 9))

    with torch.no_grad():
        full_logits = model(input_ids)
        kv_cache = KVCache(config.num_hidden_layers)
        c1 = model(input_ids[:, :3], kv_cache=kv_cache)
        c2 = model(input_ids[:, 3:5], kv_cache=kv_cache)
        c3 = model(input_ids[:, 5:], kv_cache=kv_cache)
        chunked_logits = torch.cat((c1, c2, c3), dim=1)

    assert torch.allclose(full_logits, chunked_logits, atol=1e-5, rtol=1e-5)


def test_generate_greedy_cached_matches_uncached() -> None:
    torch.manual_seed(123)
    config = build_tiny_test_config()
    model = Qwen3ScratchModel(config).eval()
    prompt = torch.randint(0, config.vocab_size, (2, 5))

    out_cached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
    out_uncached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=False)

    assert out_cached.shape == (2, 13)
    assert torch.equal(out_cached, out_uncached)

    # max_new_tokens == 0 returns prompt unchanged
    out_zero = model.generate(prompt, max_new_tokens=0)
    assert torch.equal(out_zero, prompt)


def test_generate_temperature_top_p_and_eos_stopping() -> None:
    torch.manual_seed(321)
    config = build_tiny_test_config()
    model = Qwen3ScratchModel(config).eval()
    prompt = torch.randint(0, config.vocab_size, (1, 4))

    g1 = torch.Generator().manual_seed(999)
    g2 = torch.Generator().manual_seed(999)
    out_cached = model.generate(
        prompt, max_new_tokens=6, temperature=0.8, top_p=0.9, use_cache=True, generator=g1
    )
    out_uncached = model.generate(
        prompt, max_new_tokens=6, temperature=0.8, top_p=0.9, use_cache=False, generator=g2
    )
    assert out_cached.shape == (1, 10)
    assert torch.equal(out_cached, out_uncached)

    # Verify eos_token_id early stopping: pick the first greedy next token as eos_token_id
    first_next = int(model.generate(prompt, max_new_tokens=1, temperature=0.0)[0, -1].item())
    out_eos = model.generate(
        prompt, max_new_tokens=10, temperature=0.0, eos_token_id=first_next, use_cache=True
    )
    assert out_eos.shape == (1, 5)
    assert int(out_eos[0, -1].item()) == first_next
