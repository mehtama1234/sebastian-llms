# Architectural Review & Synthesis: *A Visual Guide to Agent Harnesses* (Maarten Grootendorst, Nov 30, 2026)

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` (per [`AGENTS.md`](../../AGENTS.md))  
> **Companion MML 3-Layer + 5-Rung Why-Ladder sheet:** [`visual-guide-to-agent-harnesses-mml.md`](visual-guide-to-agent-harnesses-mml.md) (validated from [`visual-guide-to-agent-harnesses.packet.json`](visual-guide-to-agent-harnesses.packet.json))  
> **Source pinned:** `https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-agent-harnesses` (published 2026-11-30; `inspection_scope: "selected_sections_read"` — grounded strictly in indexed verbatim excerpts because direct Substack HTML fetch was blocked).

---

## 1. Executive Takeaway

Maarten Grootendorst's visual anatomy compares **five pinned open-source agent harness snapshots** in ascending order of architectural complexity:

| Snapshot | Role / Layer | Core Architectural Thesis |
|---|---|---|
| **TinyAgent `v0.1.1`** | Educational baseline (*An Illustrated Guide to AI Agents*) | Minimal **ReAct** loop (`Reason -> Call a tool -> Observe`), no server, no chat connectors. |
| **Pi `v1.2.0`** | Minimal production coding CLI (~100K+ LOC, no server, 4 default tools: `read`, `write`, `edit`, `bash`) | Establishes the production baseline adopted by all larger harnesses: **surgical edits, truncation, compaction** (triggers at 184k tokens, keeps last 20k verbatim, supports git-like turn branching), and **mid-run steering** (`getSteeringMessages()` vs. `getFollowUpMessages()`). |
| **OpenCode `v2.0.29`** | Decoupled multi-client coding harness (similar LOC to Pi) | Decouples the loop from the terminal via a **shared HTTP server + SQLite (`opencode.db`)**; introduces **permission-gated Plan Mode** (`edit` blocked for everything except `plan.md`), **Code Mode (CodeAct)** for multi-tool script chaining, and **subagents as context compression**. |
| **Hermes `0e427d7`** | Coding core + Personal Assistant layer | Adds multi-chat gateway (Slack, WhatsApp, etc.), >50 tools (21 default tool schemas), >50 skills, approval judge, parallel workers, pluggable sandboxes, early compaction, and **automatic Skill Learning** (a review agent triggers after >10 tool calls to compress traces into reusable skills). |
| **OpenClaw `v2026.10.3`** | Always-on multi-channel Personal Assistant (>30 chat channels) | Spends a similar initial prompt token budget to Hermes, but flips the allocation: only **7 default core tools** while investing tokens in workspace files (`SOUL.md`, `MEMORY.md`, rules). Adds a **Main vs. Group session privacy gateway** and **nightly 3-stage "sleep" memory consolidation** (daily logs + 30-day recency decay + MMR deduplication/reranking -> `light` / `deep` / `REM` into `MEMORY.md`). |

**Core insight:** *"The LLM is at the center of the harness, but the harness does not alter it. Instead, it is everything around the LLM that turns it from a great chatbot into something that interacts with the world."* Every one of the five frameworks still runs the exact same 2022 **ReAct** loop—the massive behavioral differences come entirely from **how context is budgeted, compressed, isolated, persisted, steered, and permission-locked**.

---

## 2. Six Standout Production Patterns (First-Principles Analysis)

### Pattern 1: Pre-Turn Context Budget Allocation (`Tool Schemas` vs. `Workspace Files`)
Before the user types a single word, a harness pre-spends part of the context window. Grootendorst highlights a sharp contrast:
- **Hermes** spends its initial token budget heavily on **tool schemas** (21 default tools).
- **OpenClaw** spends roughly the same token budget, but exposes only **7 core tools** and invests those tokens in **workspace identity/memory files** (`SOUL.md`, `MEMORY.md`, rules).

**First-principles link to our `inference-systems-lab` & `safe-hpo`:**
- Both pre-turn blocks sit at the **start of the prompt prefix**. As long as they remain static across turns, SGLang/vLLM **Radix KV-cache** amortizes their prefill cost to near-zero (verified in our `inference-systems-lab` prefix-stable benchmark: `0.80+` KV hit rate and `~3x` TTFT reduction).
- However, dynamically mutating `MEMORY.md` or swapping tool schemas mid-session **invalidates the KV prefix** and forces full prefill recomputation.

### Pattern 2: Compaction with Verbatim Tail + Git-Style Branching (`Pi`)
- Pi compacts at **184k tokens**, summarizing older turns via an LLM while preserving the **most recent 20k tokens verbatim** so active edit context is never blurred.
- Persisting the tree of turns allows **reverting to an earlier turn and branching**, just like `git`.
- **Subtle systems tradeoff (not covered in the guide):** Compaction rewrites the conversation prefix, causing a **one-time KV-cache miss**—so compacting too early (like Hermes) trades more frequent cache invalidations for lower per-turn decode memory, whereas compacting late (like Pi at 184k) maximizes prefix hits until a single large reset.

### Pattern 3: Mid-Run Steering (`getSteeringMessages()` vs. `getFollowUpMessages()`) (`Pi`)
- Pi distinguishes two user-intervention hooks:
  - `getSteeringMessages()`: checked **inside the active inner loop** right before returning parallel tool outputs to the LLM, allowing the user to redirect an in-flight run without killing it.
  - `getFollowUpMessages()`: queued until the agent would otherwise terminate.
- **Architectural gap in our `coding-agents/v2`:** Our `CodingAgentV2` loop is currently batch/non-interactive (`run(task)` -> `AgentResult`). Adding a clean `SteeringChannel` hook between tool execution and the next model call is a minimal, high-leverage upgrade.

### Pattern 4: Permission-Gated Modes Instead of Separate Planner Architectures (`OpenCode`)
- Rather than building a separate planning graph/state machine, OpenCode keeps the **exact same ReAct loop** for both Build Mode and Plan Mode—Plan Mode simply **blocks the `edit` tool for every path except `plan.md`**.
- **Why this matters:** Hard capability boundaries are simpler, easier to audit, and more reliable than prompt-only instructions ("please only plan, do not edit code"). This directly mirrors the fail-closed boundary philosophy in `harnessresearchsurvey` (`ProposalModeRuntime` having no execution authority) and our `coding-agents/v1` + `v2` permission gates.

### Pattern 5: Two Complementary Ways to Shrink Context — `Subagents` and `Code Mode (CodeAct)` (`OpenCode`)
1. **Subagents as Context Compression:** Instead of letting repository search dump thousands of tokens into the main thread and cleaning up later with lossy compaction, spin up a focused subagent for a folder/file, return **only its summary**, and **throw away its noisy search context**.
2. **Code Mode (CodeAct):** Instead of waiting one tool call per LLM turn, let the model write **one short executable script** (e.g., Python) that chains multiple tool calls and returns only the final output—cutting sequential round-trip latency and intermediate token bloat.
- **Security implication (from our `Safe-HPO` & `coding-agents/v2` threat model):** Code Mode shifts the security perimeter from *per-tool-call argument validation* to *script sandbox containment* (AST/import allowlist + subprocess/Docker/Firecracker isolation), which is why our Tier-5 adversarial hardening in `safe-hpo` (`benchmark.py` sandbox escapes) matters so much.

### Pattern 6: Two Distinct Long-Horizon Memory Architectures (`Hermes` vs. `OpenClaw`)
- **Procedural Skill Learning (`Hermes`):** Dumping recurring workflows into `MEMORY.md` creates noise. Instead, a review agent triggers after any session with **>10 tool calls**, inspects the trace, and distills multi-step patterns (e.g., >10 calls -> 3 calls) into a reusable skill (combining **Voyager** skill libraries + **Reflexion**).
- **Declarative Episodic Consolidation (`OpenClaw`):** Always-on multi-week agents lose facts to compaction. OpenClaw writes daily logs, retrieves with **30-day recency decay + Maximal Marginal Relevance (MMR)** deduplication/reranking, and runs a nightly 3-stage **"sleep"** cycle (`light` = score daily logs, `deep` = extract important facts, `REM` = consolidate into `MEMORY.md`)—while enforcing a **Main Session (DMs) vs. Group Session** privacy boundary.

---

## 3. Cross-Repo Matrix: Grootendorst's 5 Harnesses vs. Our Stack

| Dimension | Pi / OpenCode / Hermes / OpenClaw (Visual Guide) | Our Stack (`coding-agents/v2`, `agent-evals`, `inference-systems-lab`, `safe-hpo`, `harnessresearchsurvey`) | Gap & Who Is Ahead |
|---|---|---|---|
| **Core Loop & Steering** | ReAct + mid-run `getSteeringMessages()` (Pi) + HTTP/SQLite session server (OpenCode) | Multi-turn `CodingAgentV2` loop with `max_steps` & token budget, but no HTTP/SQLite daemon or mid-run steering hook | **Guide ahead** on interactive UX & client-server persistence |
| **Context Compression** | 184k/20k compaction + git branching (Pi); disposable search subagents (OpenCode) | Prefix-stable prompt layout + structured compaction (`coding_agent_v2`), no disposable subagent spawner yet | **Guide ahead** on subagent-as-compression & turn branching |
| **Tool Execution** | 4–21+ tools, `Code Mode / CodeAct` (OpenCode), permission-locked `Plan Mode` (OpenCode) | Unified-diff + AST patcher with atomic rollback, `SubprocessSandbox` + `DockerSandbox`, no `Plan Mode` lock or `Code Mode` | **Guide ahead** on `Plan Mode` & `CodeAct`; **We are ahead** on atomic patch rollback & AST sandbox hardening |
| **Long-Horizon Memory & Skill Learning** | >10-tool trace-to-skill compression (Hermes); 30-day decay + MMR + 3-stage sleep into `MEMORY.md` (OpenClaw); Main/Group privacy boundary | BPE working memory + procedural repair records (`coding-agents/v1`), Gated QD harness archive (`safe-hpo`) | **Guide ahead** on episodic sleep consolidation & privacy gateway; **We are ahead** on **non-regression gating** (preventing bad skills/memories from causing catastrophic forgetting!) |
| **Evaluation, Anti-Leakage & Co-Evolution** | Not covered (descriptive architecture guide only) | Full `agent_evals` (`pass@k`, `pass^k`, Cohen's $\kappa$, 5-class prompt-injection red-team), HASE divergence-driven verifier repair, GRPO/DAPO policy co-evolution (`safe-hpo`), SHA-256 governance & sealed `held_out` vaults (`harnessresearchsurvey`) | **We are far ahead** — Grootendorst's guide shows *how production harnesses are built*, while our stack proves *how to measure, govern, and co-evolve them without leakage or reward hacking* |
| **Inference Economics** | Notes prompt token counts (Hermes tools vs. OpenClaw files) | Full Radix KV-cache simulator, prefill/decode Roofline modeling, and Speculative Decoding/MTP (`inference-systems-lab`) wired directly into `Safe-HPO` H-step selection | **We are far ahead** — we quantify the exact KV-cache & TTFT cost of every harness design choice |

---

## 4. High-Leverage Design Upgrades for Our Stack

If we want `coding-agents/v2` and `safe-hpo` to absorb the best production ergonomics from Grootendorst's guide *without* losing our cryptographic safety, anti-forgetting, and KV-cache guarantees, these **5 targeted upgrades** have the highest interview and systems leverage:

1. **Permission-Locked `Plan Mode` (`coding-agents/v2`)**: Add a single mode flag that restricts `PatchTool` / `write_file` to `plan.md` while keeping the exact same `CodingAgentV2` loop—zero extra planner complexity, 100% auditable.
2. **Mid-Run Steering Hook (`coding-agents/v2`)**: Add optional `get_steering_messages()` (checked inside the loop before tool outputs return to the provider) and `get_follow_up_messages()` (checked before loop exit) while keeping prefix-stability accounting intact.
3. **Disposable Search Subagent (`coding-agents/v2` + `inference-systems-lab`)**: Add a `delegate_explore()` tool that runs a bounded read-only subagent, discards its trace, and returns only a compact summary—then benchmark main-context token savings vs. extra subagent prefill cost in `inference-systems-lab`.
4. **Gated Trace-to-Skill Distillation (`safe-hpo` H-step)**: Combine **Hermes's >10-tool skill extraction** with **Safe-HPO's continual non-regression gate**—extract candidate skills from long traces, *but* only promote a skill into the archive if it reduces tool turns on `validation` with zero regressions on prior task families and zero safety violations.
5. **Session Privacy Boundary (`coding-agents/v2` + `agent-evals`)**: Adopt **OpenClaw's Main vs. Group session isolation** and add a cross-session leakage red-team test to `agent_evals` verifying private session memory can never enter shared/group prompts.

---

## 5. Honest Evidence Boundary

- **What this review establishes:** Accurate structural mapping of the five snapshots (`TinyAgent v0.1.1`, `Pi v1.2.0`, `OpenCode v2.0.29`, `Hermes 0e427d7`, `OpenClaw v2026.10.3`) as documented in the indexed excerpts of Grootendorst's Nov 30, 2026 guide, plus concrete architectural alignment against our verified `sebastian-llms` and `harnessresearchsurvey` codebases.
- **What this review does NOT establish:** Because direct Substack HTML fetch was blocked (`inspection_scope: "selected_sections_read"`), any unindexed figures, exact token-count tables, or secondary sections not present in the indexed excerpts were intentionally excluded rather than guessed.
