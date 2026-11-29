# Architecture Advances 2026 — Modern LLM Architecture Micro-Lab

Self-contained pure-NumPy implementations (plus optional PyTorch/HF parity tools) of modern LLM architectural primitives in `code/src/arch_adv_2026/`.

## New Micro-Lab Modules

1. **True DeepSeek Multi-Head Latent Attention (`arch_adv_2026.mla`)**
   - Compressed KV latent $c^{KV} = h W^{DKV} \in \mathbb{R}^{d_c}$ and optional compressed query latent $c^Q = h W^{DQ} \in \mathbb{R}^{d_q}$.
   - **Decoupled RoPE** with per-head $q^R$ and shared single-head $k^R$.
   - Both **materialized prefill** (`forward_materialized`) and **decode-time weight absorption** (`forward_absorbed` / `decode_step_absorbed`, absorbing $W^{UK}$ into $W^{UQ}$ and $W^{UV}$ into $W^O$ so $k^C, v^C$ are never materialized during decode).
   - Numerical equivalence verification (`verify_absorption_equivalence`) and Contract 1 KV-cache byte footprint benchmark (`kv_cache_bytes_mha`, `kv_cache_bytes_gqa`, `kv_cache_bytes_mla`, `benchmark_kv_cache_footprint`).

2. **True DSA Lightning Indexer (`arch_adv_2026.dsa_indexer`)**
   - MQA-style Lightning Indexer projecting $q^I_{t,j}$, shared $k^I_s$, and head weights $w^I_{t,j}$ with ReLU scoring $I_{t,s} = \sum_j w^I_{t,j} \text{ReLU}(q^I_{t,j} \cdot k^I_s)$ and strict causal top-$k$ selection (`select_topk_causal`).
   - **Detached KL-divergence distillation** (`distill_lightning_indexer`) with analytical backpropagation in pure NumPy: Stage 1 (dense warm-up with frozen main attention) aligns the indexer with L1-normalized summed dense attention weights, followed by Stage 2 (sparse attention over top-$k$ selected keys).

3. **DeepSeekMoE + Gated DeltaNet (`arch_adv_2026.moe_and_hybrid`)**
   - **DeepSeekMoE** (`DeepSeekMoELayer`): shared + fine-grained routed SwiGLU experts with biased top-$K$ selection, unbiased gating weights, and DeepSeek-V3 **auxiliary-loss-free bias load balancing** ($b_i \leftarrow b_i - \gamma \cdot \text{sign}(c_i - \bar{c})$) without gradient interference.
   - **Gated DeltaNet** (`GatedDeltaNetLayer`): recurrent state $S_t = \alpha_t (I - \beta_t k_t k_t^T) S_{t-1} + \beta_t k_t v_t^T$ with both step-by-step recurrent (`forward_recurrent` / `decode_step`) and exact chunkwise/parallel WY (`forward_chunkwise` / `forward_parallel`) forms, constant $O(1)$ per-token decode state size, and Contract 1 hybrid memory accounting (`hybrid_memory_bytes`).

## CLI Demos

Run from the repository root with an absolute `PYTHONPATH`:

```bash
PYTHONPATH=$PWD/topics/architecture-advances-2026/code/src python -m arch_adv_2026.mla
PYTHONPATH=$PWD/topics/architecture-advances-2026/code/src python -m arch_adv_2026.dsa_indexer
PYTHONPATH=$PWD/topics/architecture-advances-2026/code/src python -m arch_adv_2026.moe_and_hybrid
```

All three CLIs also support `--json` and are registered under `[project.scripts]` in `code/pyproject.toml` (`arch-adv-2026-mla`, `arch-adv-2026-dsa-indexer`, `arch-adv-2026-moe-hybrid`).

## Running Tests

```bash
PYTHONPATH=$PWD/topics/architecture-advances-2026/code/src pytest -q topics/architecture-advances-2026/code/tests
```
