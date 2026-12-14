# Sovereign Agent OS v7 — Programmable Latent Context Benchmark

- **Schema Version:** `activation-context-benchmark.v1`
- **Gate Passed:** `True`
- **Backbone Frozen Verified (100% `requires_grad=False`, SHA-256 unchanged):** `True`
- **Fail-Closed Tamper Verification Passed:** `True`
- **Refutation Seed Distinct (`seed=42` vs `seed=137`):** `True`
- **Report SHA-256 (deterministic fields):** `fce0ffd775043ce666722a0d2116d8c7f9bfebc41fcc9838e85648865cfa0a2b`

## Primary Run (`seed=42`) — Accuracy & Compression by Workload

- Backbone SHA-256 Before: `acfab40c27abb4a4a56cd1e73b7ec20b213acb16f1d5fbe5d74fe1a885ed126e`
- Backbone SHA-256 After:  `acfab40c27abb4a4a56cd1e73b7ec20b213acb16f1d5fbe5d74fe1a885ed126e`
- Run Digest: `c1c9d51bfc4523eeb6dcfa31a3c4fc799f4040e7c233fc86208a25342a53a16b`

| Workload | Compression | `text_truncation` | `input_embedding` | `hidden_residual` | `all_layer_kv` | Best Latent Gain |
|---|---:|---:|---:|---:|---:|---:|
| `retrieval_compression` | `12.0x` | 13.3% | 26.6% | 14.8% | 20.3% | +13.3 pp |
| `trajectory_resumption` | `16.0x` | 14.1% | 75.0% | 10.9% | 21.1% | +60.9 pp |
| `multi_agent_synthesis` | `16.0x` | 55.5% | 100.0% | 100.0% | 61.7% | +44.5 pp |

## Trajectory Resumption — Real CPU Compaction Speedup (`seed=42`)

| Mode | Compaction Latency (ms) | Speedup vs Autoregressive Text | Resumption Accuracy |
|---|---:|---:|---:|
| `text_truncation` | 1023.572 | 1.00x | 14.1% |
| `input_embedding` | 8.166 | 125.35x | 75.0% |
| `hidden_residual` | 8.461 | 120.98x | 10.9% |
| `all_layer_kv` | 7.884 | 129.83x | 21.1% |

## Primary vs Refutation Summary

| Run | Seed | Best Latent Mode | Best Latent Mean Acc | `text_truncation` Mean Acc | Gain | Best Compaction Speedup |
|---|---:|---|---:|---:|---:|---:|
| Primary | 42 | `input_embedding` | 67.2% | 27.6% | +39.6 pp | 129.83x |
| Refutation | 137 | `all_layer_kv` | 50.3% | 21.9% | +28.4 pp | 119.71x |

## Sample Dual-Channel Provenance Envelope (`LatentContextReceipt`)

- **Receipt ID:** `bee439b4e0435146`
- **Write Mode:** `all_layer_kv` (`64 -> 4` slots, `16.0x`)
- **Source SHA-256:** `a84723e79cd0f0b8cdbbaa0dc2f1732f177eb3f9509c76724e29ca7d8867d5b2`
- **Latent Tensor SHA-256:** `7f83437e23fa7be13f18151c3cc2fcb71f97615245c7787311b2d9f00fb80d15`
- **Backbone SHA-256:** `acfab40c27abb4a4a56cd1e73b7ec20b213acb16f1d5fbe5d74fe1a885ed126e`
- **Policy Envelope Digest:** `6846a5a7b63226004d0dfc3cb1632fc95c97ca796f6fda1bea5876de1ae0f095`
- **Human Summary Projection:** Compiled 4 subagent trajectories (64 tokens) into 4 all-layer KV slots (16.0x compression) with verifier-pass trace preserved for main-agent synthesis.
