# Qwen3 From Scratch — KV Cache & Generation Parity

PyTorch from-scratch implementation of Qwen3 (`qwen3_parity.scratch`) with official weight-mapping parity, per-layer GQA `KVCache`, RoPE position offset wiring, and autoregressive `generate()`.

## Key Additions

- **`KVCache`** (`code/src/qwen3_parity/scratch/layers.py`, re-exported from `model.py`):
  - Stores un-repeated per-layer `(k, v)` tensors of shape `(batch, num_key_value_heads, cached_len, head_dim)` after `k_norm` and `apply_rope(..., offset=offset)` and before GQA `repeat_interleave`.
  - Exposes `seq_len` / `offset`, `get(layer_idx)`, `update(layer_idx, k, v)`, and `reset()`.
- **`build_causal_mask(seq_len, *, past_len=0, ...)`** (`code/src/qwen3_parity/scratch/model.py`):
  - Supports both prefill (`past_len=0`) and cached incremental/chunked decode (`past_len > 0`) with shape `(1, 1, seq_len, past_len + seq_len)`.
- **`Qwen3ScratchModel.forward` & `generate`** (`code/src/qwen3_parity/scratch/model.py`):
  - `forward(input_ids, *, kv_cache=None, offset=None) -> Tensor` preserves 100% identical `state_dict()` keys and default return signature for full compatibility with `load_official_weights_into_scratch` and `smoke.py`.
  - `generate(input_ids, *, max_new_tokens, temperature=0.0, top_p=1.0, eos_token_id=None, use_cache=True, generator=None)` supports greedy decoding and temperature + top-p nucleus sampling with optional EOS early stopping.

## Running Tests & Smoke Check

```bash
PYTHONPATH=$PWD/topics/qwen3-from-scratch/code/src pytest -q topics/qwen3-from-scratch/code/tests
PYTHONPATH=$PWD/topics/qwen3-from-scratch/code/src python -m qwen3_parity.smoke
```
