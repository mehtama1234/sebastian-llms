# How can an AI remember long histories without forgetting or rewiring its brain?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** notebook, summary, shelf, adapter, frozen

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does stuffing long documents into an AI model either erase key facts or slow the computer to a crawl?

An AI model runs out of room when it must store every past word in full detail. Cutting text short drops hidden facts, while writing plain-text summaries takes too long. A small adapter can pack long notes straight into a frozen model's working memory, as long as the main brain stays locked and verified.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** Compress long histories inside the model's own memory space using low-rank attention compression, sparse top-k selection, and a lightweight adapter that writes compact memory slots into a frozen model.
2. **Why it helps:** Packing key signals into compact internal memory slots avoids dropping facts through text truncation and avoids slow word-by-word text rewriting.
3. **Why that matters:** Hardware memory space and memory transfer bandwidth cap how many past words a model can attend to before latency spikes or context overflows.
4. **Simple picture:** Instead of photocopying a 500-page binder for every meeting or ripping out the last 400 pages, an assistant hands you four color-coded index cards in your own shorthand.
5. **What would disprove it:** If compact internal memory slots score no better than cutting text short, or if writing them silently alters the frozen main model weights, the design fails.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A court stenographer uses compact shorthand symbols to keep up with fast speech without losing details that a rough summary would miss.
- **Where the analogy breaks:** A human can read shorthand back out loud word for word; internal model memory slots are numeric vectors that humans cannot read unless paired with a plain-English summary receipt.
- **Boundary / counterexample:** Compact internal memory cannot be audited by eye alone and requires a paired plain-English receipt plus SHA-256 tamper checks; gains also depend on matching the adapter to the specific frozen model.
- **Transfer puzzle:** A regional airline switches from printing 40-page weather binders for pilots to sending 4 compact digital map overlays directly into the cockpit display, without changing the flight computer software. *Why does this preserve pilot judgment faster than verbal summaries, and what safety check is required on the overlays?*
  - *Strong answer:* Explains that compact overlays retain spatial detail without slow verbal reading while leaving the certified flight computer unchanged, and requires cryptographic tamper checks plus a human-readable summary.
  - *Common misconception:* Believes shorter plain-text summaries always keep the same information as structured internal memory.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Multi-Head Latent Attention (MLA)** (compressing per-token attention keys and values into a small shared latent vector), **DeepSeek Sparse Attention (DSA)** (selecting only the most relevant past tokens instead of scanning every token), **Mixture of Experts (MoE)** (activating only a small subset of specialist sub-networks per token), **Activation Contexts** (compact internal memory slots written directly into a frozen model), **Gated DeltaNet** (linear-time recurrent memory layer that updates a fixed-size state)
- **Source:** `topics/architecture-advances-2026/results/activation_context_benchmark.json` (SHA-256: `b62114bd07886574…`)
- **What proof does not establish:** Measured on a compact 3-layer GQA CPU PyTorch model across 3 synthetic workloads (seed=42); proves frozen-backbone bit-exactness (38/38 tensors), tamper checks (32/32), and relative compaction speedup (129.83x) and accuracy gain (+39.59 pp), not absolute 70B+ cloud model scores.
