# Epoch 3 North Star Synthesis: `HarnessMM` (`arXiv:2610.32813v3`) × `Programmable Latent Context` (`arXiv:2612.15697v1`)

> **Evidence pin:**
> 1. **`HarnessMinusMinus` (`arXiv:2610.32813v3`)** — Yuhua Jiang, Chang Xu, Feifei Gao, Li Zhao (Tsinghua University & Microsoft Research Asia, Oct 23, 2026; `https://github.com/microsoft/HarnessMinusMinus`). Inspected via indexed arXiv v1/v3 excerpts, official GitHub README, and independent XSci / community audits (direct PDF browse blocked by network access limits). Paired with validated MML packet [`harnessmm-recursive-efficiency-2610.32813.packet.json`](./harnessmm-recursive-efficiency-2610.32813.packet.json).
> 2. **`Harness/Model Co-Design at the Architectural Level via Programmable Latent Context` (`arXiv:2612.15697v1`)** — Amadou Latyr Ngom & Tim Kraska (MIT CSAIL, Dec 9, 2026). Inspected verbatim from page 1 (Title, Authors, full Abstract, Section 1 Introduction) via user-attached screenshot + DAIR.AI Academy summary. Paired with validated MML packet [`programmable-latent-context-2612.15697.packet.json`](./programmable-latent-context-2612.15697.packet.json).
> **MML Status:** Both packets validated (`why_ladder.py validate` exit `0`), `review_status: "draft_awaiting_meaning_review"`, `claims_allowed: false`.

---

## 0. Start Here in Plain English (No AI Background Needed)

> **The big idea in 3 sentences:** Today's AI coding agents waste most of their time and budget in two ways: (1) they call a slow, expensive AI model after *every* routine tool step even when the next step is already obvious, and (2) whenever they pass notes between steps or helper agents, they squash everything into long, lossy text summaries.
>
> **Epoch 3 (`Sovereign Agent OS v7`)** fixes both at once:
> 1. **Skip unnecessary AI calls with signed receipts (`HarnessMM`):** The AI writes a checked mini-flowchart up front. Whenever a tool finishes and matches a pre-checked rule, the system runs the next tool directly (**0 AI tokens**) and writes a tamper-proof receipt proving it stayed within the rules.
> 2. **Pass compact internal memory instead of giant text logs (`MIT CSAIL Activation Contexts`):** When the AI *does* need to think, small helper adapters compress long files or sub-agent work directly into the AI's internal working memory — without changing a single weight of the base AI model.

| Term in This Paper | Everyday Meaning |
|---|---|
| **Token** | A small chunk of text (roughly ¾ of a word). Fewer tokens = faster and cheaper. |
| **Slow Callback** | Pausing work to ask the main AI model "what should I do next?" after a tool finishes. |
| **EDG / GDR / CCS** | A checked flowchart (**EDG**), a rule checker that only trusts real tool outputs (**GDR**), and a signed receipt proving an AI call was safely skipped (**CCS**). |
| **Substitution Paradox** | A common trap: adding a "fast path" that actually costs *more* total tokens once you count setup, retries, and failures. |
| **Frozen Base Model** | Keeping the main AI's learned parameters 100% locked so nothing accidentally breaks its general intelligence. |
| **Activation Contexts / KV Pairs** | Compact internal memory notes injected straight into the AI's layers instead of pasting pages of plain text. |

---

## 1. Deep Review of Paper 1: `HarnessMinusMinus` (`arXiv:2610.32813v3`)

### What It Actually Introduces
Most efficiency work compresses *what goes into* an LLM call (prompt compression, observation masking, `2K` output caps). `HarnessMM` asks a sharper question: **after a tool returns a receipt, did we need to call the LLM at all?**

1. **Executable Decision Graphs (EDGs):** The slow LLM authors an acyclic episode-specific graph of resolved tool actions, **literal arguments**, causal prerequisite edges, and public-state guards.
2. **Guarded Decision Reuse (GDR):** After each tool call, guards are evaluated **strictly against observed public receipts** (never predicted outputs). If an eligible closed-argument node exists, it activates; otherwise control returns to the slow LLM.
3. **Certified Callback Substitution (CCS):** Executes the eligible native tool directly and writes a **receipt-bound omission certificate** (`graph_hash`, `decision_id`, predecessor receipt, exact arguments, actual tool receipt, omitted slow callback ID) proving $N_{\text{slow}}^{\text{parent}} - N_{\text{slow}}^{\text{HarnessMM}} \ge 1$.
4. **Offline Recursive Self-Improvement (RSI):** Tunes companion prompt, context, and graph-edit rules on `TRAIN`, freezes winners on `VALIDATION`, and evaluates complete-task cost on `TEST` with model weights fixed.

### The Honest Numbers (Separating Confounded Headlines From Clean Isolation)
| Benchmark / Setting | Baseline | `HarnessMM` | Token Saving | Honest Attribution Caveat |
|---|---:|---:|---:|---|
| **HumanEval — Codex (98 tasks)** | `90.82%` / `66.72k` | `90.82%` / `47.02k` | **`-29.54%`** | Paired outcomes: `5` fixed / `5` broken (within noise); complete-task accounting |
| **HumanEval — DeepSeek Harness (98 tasks)** | `71.43%` / `96.28k` | `85.71%` / `11.62k` | **`-87.93%`** | **Confounded:** bundles RSI prompt, context compaction, and finalization edits with EDG reuse (`22` fixed / `8` broken, McNemar `p=0.0161`) |
| **MBPP-Sanitized Clean Ablation (257 tasks, Qwen3.5-4B)** | `93.00%` / `18.03k` (w/o GDR)<br>`93.39%` / `16.37k` (w/o CCS) | **`93.77%` / `13.17k`** (`407` substitutions = `1.58/task`) | **`-26.91%`** vs. single-use<br>**`-19.52%`** vs. retained callbacks | **Cleanest causal proof** of GDR+CCS (`98.33%` CI `4.01%–45.57%` vs. single-use); accuracy delta not statistically significant |

### Most Transferable Principle: **The Substitution Paradox**
> *Every fast-path, cache, router, or subagent layer must name the exact slow LLM callback it removed AND prove complete-task token reduction (charging authorship, selectors, fallbacks, retries, and failed runs).*

---

## 2. Deep Review of Paper 2: MIT CSAIL *Programmable Latent Context* (`arXiv:2612.15697v1`)

### What It Actually Introduces
Ngom & Kraska (MIT CSAIL) diagnose the **deepest remaining structural bottleneck** in all of 2026 harness engineering — including post-training co-design (RLVR/GRPO):

> *Current harness/model co-design leaves the communication channel fixed to flat text/audiovisual tokens, forcing lossy truncation at four critical points: long-trajectory compaction summaries, final-answer-only subagent returns, truncated retrieval snippets, and repeated prefill of reused corpora.*

Their architectural breakthrough — **Activation Contexts**:
- Keep the **base LLM weights 100% frozen**.
- Let the harness dynamically program small specialized sub-models that compile arbitrary external state into **Activation Contexts** — latent values written directly into the frozen model as:
  1. **Input-layer embeddings**,
  2. **Hidden-layer residuals**, or
  3. **Directly ingested all-layer KV pairs**.

### Verified Results Across All 4 Workloads (Base Model Frozen)
| Workload | Result With Activation Contexts | Comparison Baseline |
|---|---|---|
| **1. Retrieval QA** | Matches or exceeds full-text accuracy | **`9×–19×` fewer tokens** |
| **2. Corpus Compression (`LongHealth`)** | **`79.5%`** (matches full text) at **`10×` fewer tokens**; **`81.5%`** with further training | `Cartridges`: **`69%`** despite **`~100×` more training tokens** |
| **3. Compacted Agent Trajectory Resumption** | Preserves full-context info; needs **fewer continuation tokens** on hardest tasks | Compacts **`5.6×` faster** than text summarization |
| **4. Multi-Agent Synthesis (`DeepMath-103K`)** | Main agent reads subagents' *latent trajectories* → picks correct run **`86.6%`** of the time | Text-based synthesis: **`76.5%–77.2%`** (**`+9.4` to `+10.1 pp`**) |

---

## 3. THE NORTH STAR — Unifying Both Papers Into **Sovereign Agent OS v7 ("Epoch 3")**

Look at how these two papers form the **exact two orthogonal pillars of the post-text-ReAct era**:

| Epoch | Core Mechanism | Fundamental Limit Hit |
|---|---|---|
| **Epoch 1 (2024–2025): Flat Text Scaffolding** | Call LLM after every tool receipt; flatten all state into text prompts | `1.33×–5.1×` Harness Tax, quadratic context growth, lossy summaries |
| **Epoch 2 (2026): Sovereign Agent OS v1–v6** | Minimal 4-tool core, `2K` output cap, 2-level outer/inner KV-aware routing, `SharedArtifactBus`, `AgentSec-Bench`, `master.db`, Bird's-Eye Mission Control | Optimizes the **text-token ReAct loop to its physical floor**, but still calls the LLM on deterministic tool receipts and serializes all state through text |
| **Epoch 3 (North Star): Zero-Callback + Latent-Channel Sovereign OS** | **1. `HarnessMM` EDG/GDR/CCS:** Skip the LLM entirely (`0` tokens) on execution-only receipts with receipt-bound Omission Certificates.<br>**2. `MIT CSAIL` Activation Contexts:** When you *must* call a frozen open-weight LLM, inject compiled KV/residual Activation Contexts (`10×–19×` compression, `5.6×` faster compaction, `+10 pp` multi-agent synthesis).<br>**3. Sovereign v4–v6 Trust Kernel:** Dual-channel readable projection + `ActionFirewall` + `PolicyEnvelope` + paired sign-flip/Holm/TOST `CanaryPromotionGate` + Bird's-Eye Mission Control | **Solves the hidden danger of Epoch 3:** opaque latent KV states and self-mutating EDGs break human auditability and create latent-injection risk unless paired with our deterministic governance & sense-making kernel! |

---

## 4. Concrete North-Star Roadmap for Our Repos (`sebastian-llms` + `harnessresearchsurvey`)

1. **Zero-Callback EDG / GDR / CCS Engine (`coding-agents/v2` + `inference-systems-lab`):**
   - Add pure-stdlib `ExecutableDecisionGraph`, `GuardedDecisionReuse`, and `CallbackOmissionCertificate` into `coding_agent_v2`, wired directly into `HarnessTaxTracer` with **strict Substitution Paradox complete-task accounting** (charging plan authorship, selector overhead, fallbacks, and failures) and `CanaryPromotionGate` paired sign-flip/TOST verification.
2. **Programmable Latent Context Lab (`architecture-advances-2026` + `inference-systems-lab` + `coding-agents/v2`):**
   - Build a zero-GPU PyTorch **Activation Context Prototype** on top of our existing `qwen3-from-scratch` / `KVCache` transformer (`sebastian-llms/topics/architecture-advances-2026/`): keep base transformer weights **frozen**, train lightweight latent-context projector sub-models writing **(a) input embeddings, (b) hidden residuals, and (c) all-layer KV pairs**, and benchmark all 3 write modes on retrieval compression, trajectory resumption, and multi-agent trace synthesis!
3. **Dual-Channel Trust & Sense-Making Bridge (`agent-evals` + `safe-hpo` + `harnessresearchsurvey`):**
   - Enforce that every **Callback Omission Certificate** and every **Latent Activation Context packet** carries a **human-readable causal receipt + SHA-256 provenance + `ActionFirewall` policy check** surfaced directly in our **Bird's-Eye Mission Control (`sovereign_mission_control.html`)** — ensuring Epoch 3 efficiency never sacrifices human sense-making or zero-breach security.
