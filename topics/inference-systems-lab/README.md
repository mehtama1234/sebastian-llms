# Inference & Serving Systems Lab

A pure-Python + NumPy systems engineering lab covering the three foundational pillars of modern LLM inference serving:

1. **Roofline & KV-Cache Memory Modeling** (`roofline.py`) — Exact KV-cache / recurrent-state byte accounting across MHA, GQA, DeepSeek MLA, and Hybrid Gated DeltaNet; prefill (compute-bound) vs. decode (memory-bandwidth-bound) arithmetic intensity; analytical batch-size crossover $B^*$; VRAM capacity $B_{\max}(S)$; and an empirical NumPy GEMV vs. GEMM roofline knee probe.
2. **SGLang-Style Radix Tree KV Cache** (`radix_cache.py`) — Compressed radix trie KV-cache manager with edge splitting, edge coalescing, request pinning, strict LRU leaf eviction, and multi-turn coding-agent workload benchmarks comparing **prefix-stable** vs. **prefix-breaking** prompt layouts.
3. **Lossless Speculative Decoding & Multi-Token Prediction (MTP)** (`speculative.py`) — Exact Leviathan et al. (2023) / DeepSeek-V3 MTP draft-verify rejection sampling with exact single-step marginal proofs, multi-step Monte Carlo TV + pure-NumPy chi-squared equivalence tests, and analytical speedup modeling.

---

## Key Equations & Design Notes

### 1. KV-Cache & Recurrent-State Footprint (Contract 1)

Matching the byte accounting in `topics/architecture-advances-2026/` (`BF16_BYTES = 2` or configurable `dtype_bytes`):

| Attention Family | Formula (bytes) | Scaling in $S$ |
|---|---|---|
| **MHA** | $2 \cdot L \cdot n_q \cdot d_h \cdot S \cdot B \cdot b$ | $O(S)$ |
| **GQA** | $2 \cdot L \cdot n_{kv} \cdot d_h \cdot S \cdot B \cdot b$ | $O(S)$ (reduced by $n_q / n_{kv}$) |
| **MLA** (DeepSeek-V2/V3) | $L \cdot (d_c + d_R) \cdot S \cdot B \cdot b$ | $O(S)$ (compressed latent + decoupled RoPE) |
| **Hybrid Gated DeltaNet** | $L_{\text{lin}} \cdot n_{lh} \cdot d_k \cdot d_v \cdot B \cdot b_{\text{state}} + L_{\text{attn}} \cdot \text{KV}_{\text{attn}}(S, B)$ | $O(1)$ linear state + $O(S)$ sparse full-attn |

**Roofline & Batch-Size Crossover $B^*$**:
- Accelerator ridge point: $I_{\text{ridge}} = \frac{\text{Peak FLOP/s}}{\text{Peak HBM Bandwidth (B/s)}}$ (e.g., $\approx 295.2$ FLOP/B on H100 SXM).
- Decode step arithmetic intensity at batch $B$ and context $S$:
  $$I_{\text{decode}}(B, S) = \frac{B \cdot f_1(S)}{W_{\text{active}} + B \cdot k_1(S)}$$
- Setting $I_{\text{decode}}(B^*, S) = I_{\text{ridge}}$ gives:
  $$B^*(S) = \frac{I_{\text{ridge}} \cdot W_{\text{active}}}{f_1(S) - I_{\text{ridge}} \cdot k_1(S)}$$
  When $f_1(S) \le I_{\text{ridge}} \cdot k_1(S)$ (e.g., MHA at long context), $B^* = \infty$: decode remains memory-bandwidth-bound at *every* batch size.

### 2. SGLang-Style Radix Tree KV Cache (Contract 2)

- **Compressed edges**: each node stores a `tuple[int, ...]` of token IDs; partial matches split edges, and evicting/unpinning a sibling coalesces single-child unpinned internal nodes back into a single edge.
- **Pinning & LRU eviction**: active in-flight requests increment `ref_count`; eviction strictly removes unpinned leaves (`ref_count == 0 and not children`) by minimum `(last_access_step, node_id)`, raising `EvictionError` cleanly (with full structural rollback) if capacity cannot be freed.
- **Coding-Agent Prompt Layouts**: ingests Contract 2 JSON/JSONL turn traces (`session_id`, `turn_index`, `layout_mode`, `prefix_text`, `full_prompt_text`, `segments`, `compacted`) exported by `topics/coding-agents/v2/` or generated via `generate_coding_agent_workload(...)`, wired directly into `roofline.analyze_prefill` to quantify TTFT savings.

### 3. Exact Lossless Speculative Decoding & DeepSeek-V3 MTP

Given target distribution $p(x)$ and draft distribution $q(x)$ (or position-dependent MTP head $q_i(x)$):
- Accept draft token $\tilde{x} \sim q$ with probability $\min\!\left(1, \frac{p(\tilde{x})}{q(\tilde{x})}\right)$.
- On rejection, draw a corrected token from the exact residual distribution:
  $$p'_{\text{res}}(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}$$
- Single-step marginal identity (holds even when $q(x) = 0$ where $p(x) > 0$):
  $$P_{\text{spec}}(x) = \min(p(x), q(x)) + (1 - \beta) \frac{\max(0, p(x) - q(x))}{1 - \beta} = p(x), \quad \beta = \sum_x \min(p(x), q(x)) = 1 - \text{TV}(p, q)$$
- Expected tokens per verification step and wall-clock speedup (draft cost ratio $c = T_{\text{draft}} / T_{\text{target}}$):
  $$\mathbb{E}[\text{tokens}] = \frac{1 - \beta^{K+1}}{1 - \beta}, \qquad \text{Speedup} = \frac{1 - \beta^{K+1}}{(1 - \beta)(c K + 1)}$$
  In DeepSeek-V3 MTP, draft heads share backbone hidden states ($c \ll 1$), enabling deeper $K^*$ and higher speedup than standalone draft models.

---

## Cross-References

- **Contract 1 (KV-Cache Byte Accounting)**: [`topics/architecture-advances-2026/`](../architecture-advances-2026/) — MLA compressed KV latent + decoupled RoPE and Gated DeltaNet $O(1)$ recurrent state.
- **Contract 2 (Multi-Turn Coding-Agent Prompt Traces)**: [`topics/coding-agents/v2/`](../coding-agents/v2/) — Prefix-stable vs. prefix-breaking prompt layout traces consumed directly by `radix_cache.load_prompt_traces`.

---

## Quickstart

```bash
cd topics/inference-systems-lab/code
pytest -v
PYTHONPATH=src python -m inference_systems_lab.cli demo
```

See [`code/README.md`](code/README.md) for full CLI flags and module layout.
