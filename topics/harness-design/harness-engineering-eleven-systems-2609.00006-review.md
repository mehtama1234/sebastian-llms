# Deep Technical Review & Trilogy Synthesis: *Harness Engineering: Anatomy, Architecture, and Evolution of Coding Agents* (`arXiv:2609.00006v1`)

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` (per [`AGENTS.md`](../../AGENTS.md))  
> **Companion MML 3-Layer + 5-Rung Why-Ladder sheet:** [`harness-engineering-eleven-systems-2609.00006-mml.md`](harness-engineering-eleven-systems-2609.00006-mml.md) (validated from [`harness-engineering-eleven-systems-2609.00006.packet.json`](harness-engineering-eleven-systems-2609.00006.packet.json))  
> **Primary Source:** Paul Barbaste, Tristan Darrigol, Germain Vu, Tom Wiltberger (Wavestone AI Lab / Inclusive Brains), *Harness Engineering: Anatomy, Architecture, and Evolution of Coding Agents — A Source-Code Study of Eleven Systems*, [`arXiv:2609.00006v1`](https://arxiv.org/abs/2609.00006) (submitted Jul 15, 2026; 83 pages, 7 figures, 18 tables) · `inspection_scope: "selected_sections_read"` (Abstract, full TOC, Sections 1–4.1, Tables 1–2 read directly from arXiv HTML; Sections 5–17 truncated in fetch and cross-checked with verified summaries).

---

## 1. Why This Paper Is the Canonical Reference of Harness Engineering

While benchmark papers report SWE-bench scores without reading code, and vendor blogs advocate heuristics without cross-system evidence, Barbaste et al. perform a **4-million-LOC static source-code autopsy** across **11 production harnesses + 1 meta-harness** in Python, TypeScript, and Rust—**pinned twice across 90 days (April 2026 vs. July 2026)** to measure real longitudinal evolution:

- **4 Provider-Native Flagships:** Claude Code (Anthropic, TS), Codex CLI (OpenAI, Rust), Gemini CLI (Google, TS — v0.50.0, last major OSS state before closed-source Go Antigravity CLI), Mistral Vibe (Mistral AI, Python).
- **7 Open-Source Harnesses:** OpenHands (v1.34.0, event-sourced SDK), Aider (v0.86.3.dev, 13 polymorphic edit formats), Mini-SWE-Agent (100-line research floor), Hermes (Nous Research, fastest-growing, self-improving skill loop), Pi (minimal-core countertrend), OpenCode (most-starred dedicated coding agent, client/server split), OpenClaw (multi-channel gateway contrast point).
- **1 Meta-Harness Contrast Point:** **Omnigent** (Databricks, Apache-2.0, June 2026) — orchestrates 11 vendor harnesses behind one common API with uniform OS sandboxing and cross-harness policies, implementing no editing loop of its own.

**Core Thesis:** *"In the first half of 2026, the coding harness completed a turn from tool to platform."*

---

## 2. The Seven Canonical Subsystems (Minimal vs. Maximal Observed Form)

Every coding harness—from a 90-line scaffold to a million-line CLI—takes a position on **7 subsystems** plus **2 cross-cutting surfaces** (*Interface Layer*: TUI/IDE/SDK/server; *Session Substrate*: transcripts/resume/fork):

| # | Subsystem | Minimal Observed Form | Maximal Observed Form |
|---|---|---|---|
| **D1** | **Agent Loop** | Mini-SWE-Agent: linear `while` over one `bash` tool | OpenHands: event-sourced conversation engine over persistent event log with parallel action batches |
| **D2** | **LLM Integration** | Mini-SWE-Agent: one LiteLLM call, one Jinja template | Hermes: 5 owned transports, 29 provider profiles; Codex: server-delivered model catalog + per-model prompts |
| **D3** | **Tools & Actions** | Mini-SWE-Agent: `bash` only | Claude Code: 43 typed tools with deferred loading; Codex: tool calls as V8-executed code |
| **D4** | **Memory & Context** | Mini-SWE-Agent: unbounded linear history | Codex: agent-maintained cross-session memory pipeline; Gemini CLI: graph-based context distillation |
| **D5** | **Safety & Permissions** | Mini-SWE-Agent: cost & step limits | Codex: 4-layer stack (Starlark execution policy + lifecycle hooks + Guardian LLM approval reviewer + 3-platform native OS sandbox) |
| **D6** | **Orchestration** | Aider: none (single-agent by design) | Claude Code: recursive composition + context forking + coordinator mode; Omnigent: cross-vendor meta-layer |
| **D7** | **Extensibility** | Mini-SWE-Agent: Python structural typing | Pi: everything-is-an-extension runtime; Codex: marketplace-distributed plugins |

---

## 3. Five Headline Empirical Findings

### 3.1 The Twin Absences (Verified Twice Across ~4M LOC & 12 Trees)
1. **Zero Agentic Frameworks (`0/11`):** Across Python, TypeScript, and Rust, **not a single production coding harness imports a general-purpose agentic framework** (LangChain, LangGraph, AutoGen, CrewAI, Pydantic AI, Genkit, Semantic Kernel, Google ADK—even Gemini CLI uses neither of Google's own). Ironically, the term *"harness engineering"* was popularized inside LangChain, which responded not by lobbying for library adoption but by shipping a harness of its own (*Deep Agents*).
2. **Zero Vector Embeddings for Code Retrieval (`0/11`):** Every coding harness uses **deterministic, on-demand retrieval**—`ripgrep`, `tree-sitter`, `glob`, auto-discovered Markdown context files (`AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`), LSP diagnostics, and `git status`. The sole default embedding store in the corpus (`OpenClaw`'s `sqlite-vec` KNN + `FTS5/BM25`) is for **conversation memory only**, never source code.

### 3.2 Extensibility Resolved: `SKILL.md` Overtakes MCP; ACP Gains Harness Hosting
- **`SKILL.md` skills (`9/11`) beat MCP (`8/11`):** Converged on `.agents/skills/` with **deferred/progressive loading**, conditional activation, trust tiers, and the corpus's first agent-authored skills (Hermes).
- **ACP (`6/11`) gained a third role — Harness Hosting:** Beyond editor–agent boundaries and cross-vendor A2A (Gemini CLI), OpenHands now runs Claude Code, Codex, or Gemini CLI as interchangeable step backends via ACP.

### 3.3 Ninety Days of Longitudinal Evolution (April → July 2026)
- **Convergence became direct imitation ("harness mimicry"):** Codex adopted Claude Code's hook vocabulary verbatim and shipped an importer for Claude Code's sessions and settings; OpenHands reads Claude Code's plugin format.
- **Behavioral policy migrated out of prompt prose into configuration:** Codex's execution policy moved to **Starlark** (not TOML or prompt text), paired with lifecycle hooks, Guardian LLM approval reviewer, and cross-platform native OS sandboxes (Gemini CLI became the second cross-platform sandboxer).
- **Safety as Architecture:** Hermes enforces a policy floor that survives `YOLO` mode; OpenCode uses syntax-aware command permissioning; OpenClaw uses scope-based authorization.

### 3.4 Notable Patterns Cataloged (29 Total, 12 New in July Edition)
Standout patterns directly relevant to our engineering work:
- **Verify-on-stop guard (Hermes):** Intercepts a text-only final answer and forces a continuation turn whenever code changed without fresh verification.
- **Lineage compaction (Hermes)** & **Session-tree version control (Pi)** & **Anchored incremental summaries (OpenCode)**.
- **Bit-perfect prefixes (Hermes)** & **Modular assembly with cache boundary (Claude Code)** & **Cache-dialect fanout**.
- **Log-as-queue loop (OpenCode)** & **Functional core with steering queues (Pi)**.

### 3.5 The Platform Turn & Meta-Harness Layer
Coding harnesses have become **platforms with switching costs**: importable SDKs, skill/plugin marketplaces with supply-chain trust tiers, cross-vendor session importers, MDM enterprise governance, agent-as-a-model OpenAI-compatible endpoints, and **Omnigent** sitting *above* vendor harnesses to arbitrage proprietary runtimes under one uniform sandbox and policy plane.

---

## 4. The Complete 2026 Harness Trilogy: Reconciling All Three Landmarks

We now have three complementary 2026 landmarks in `topics/harness-design/`—and reading them together resolves every apparent contradiction:

| Lens | **Barbaste et al. (`2609.00006`, Jul 2026)** | **Grootendorst (*Visual Guide*, Nov 30, 2026)** | **Zeng et al. (*Freehand*, `2612.02442`, Dec 1, 2026)** |
|---|---|---|---|
| **Method** | 83-page static source-code audit of 11 harnesses + Omnigent + 90-day diff | Illustrated 5-snapshot progression (`TinyAgent` → `Pi` → `OpenCode` → `Hermes` → `OpenClaw`) | Controlled empirical benchmarks across 5 domains, 3 frontier + 3 lower-tier models |
| **Core Thesis** | Harnesses turned from **tools into platforms** (7 subsystems, Twin Absences, policy in config) | Same ReAct loop; UX/memory/steering/skill layers differentiate production harnesses | **Crutch-to-Cage Reversal:** upfront A1–A3 presets help weaker models (+5.1–6.7 pp) but hurt frontier models (-5.1 pp, +96% cost) |
| **Where They Agree** | No agentic frameworks; no code vector RAG; **safety/sandboxing must be architectural, not prompt prose** | Permission-locked `Plan Mode` (`plan.md`-only) and `Code Mode (CodeAct)` beat complex planners/wrappers | Host-side permissions, sandboxing, and total budgets stay with the host; return strategy/tools/memory to frontier models |
| **Where They Tension** | Documents 23–43 typed tools, multi-stage compactors, and growing platform surfaces | Celebrates rich tool/memory/sleep-consolidation ergonomics | Shows those exact A1–A3 presets **cost +49% more and score -5.1 pp lower** once model capability crosses the frontier threshold |

**The Unifying Synthesis (Interview & Research Gold):**
> **Separate the Harness into Two Planes:**
> 1. **The Platform & Governance Plane (Keep & Strengthen — `2609.00006` + `harnessresearchsurvey` + `Safe-HPO`):** Hand-rolled async loop, deterministic code search, host OS/microVM sandboxing, config-driven permission policies (`Plan Mode`, Starlark/policy floor), privacy boundaries (`Main` vs. `Group`), deferred `SKILL.md` loading, verify-on-stop guards, cryptographic SHA-256 governance, and meta-harness routing.
> 2. **The Task-Solving Preset Plane (Shrink as Models Scale — `Freehand 2612.02442`):** Prescriptive workflow prose (A1), narrow single-step tool wrappers & hardcoded timeouts (A2), and blind threshold auto-compaction (A3). Keep as an **adaptive crutch** for smaller/local models (e.g., Qwen3-8B / `Self-HPO`), and shed into **Freehand mode** (`bash(command, timeout_s?)` + mutable `transcript.json` + resource meter) for frontier models.

---

## 5. Direct Tie-In to Our Repositories (`sebastian-llms` & `harnessresearchsurvey`)

### Where Our Stack Already Matches `2609.00006`'s Production Findings
| `2609.00006` Finding | Our Implementation | Status |
|---|---|---|
| **Twin Absence #1:** 0/11 agentic frameworks | Zero-framework hand-rolled Python across `coding-agents/v1`, `coding-agents/v2`, `safe-hpo`, `finance_harness` | **Aligned** |
| **Twin Absence #2:** 0/11 code vector RAG | Deterministic lexical/symbol retrieval + `delegate_explore` + `AGENTS.md` | **Aligned** |
| **Policy in code/config, not prose** | `Plan Mode` (`plan.md`-only lock), `SessionPrivacyGateway`, `ProposalModeRuntime`, `KillSwitch`, `GatedQDArchive` | **Aligned** |
| **Bit-perfect cache prefixes** | Prefix-stable prompt builder in `coding-agents/v2` + `RadixKVCache` cost evaluator in `inference-systems-lab` & `safe-hpo` | **Aligned (and empirically quantified!)** |
| **Steering queues (Pi)** | `get_steering_messages` / `get_follow_up_messages` in `coding_agent_v2/loop.py` | **Implemented (`3b5c34e`)** |
| **Agent-authored skills (Hermes) + Gating** | `GatedSkillBank` in `safe_hpo/skill_distiller.py` (improves on Hermes with continual non-regression & safety gates) | **Implemented (`3b5c34e`)** |
| **Scope-based privacy (OpenClaw)** | `SessionPrivacyGateway` + `cross_session_privacy_leakage` red-team suite | **Implemented (`3b5c34e`)** |

### Concrete Gaps Surfaced by `2609.00006` + `Freehand` (`2612.02442`)
1. **Verify-on-Stop Guard (`coding-agents/v2`):** Borrow Hermes's signature guard—if any file was mutated since the last passing test run, intercept text-only termination / `finish` and inject a continuation turn requiring fresh verification.
2. **Deferred `SKILL.md` Progressive Loader (`coding-agents/v2` + `safe-hpo`):** Load only skill names/1-line triggers into the static prefix and hydrate full skill bodies on demand, preserving `Freehand`-level tiny static prefixes while keeping `GatedSkillBank` capabilities.
3. **`mode="freehand"` + Sawtooth `transcript.json` KV-Cache Breakeven (`coding-agents/v2` + `inference-systems-lab` + `safe-hpo`):** Add `Freehand` mode (`bash(command, timeout_s?)` + mutable `transcript.json` + 1-line resource meter) alongside `"build"` and `"plan"`, benchmark monotonic vs. threshold vs. sawtooth KV-cache economics, and make `harness_regime` (`crutch_structured` vs. `freehand_minimal`) an evolvable axis in `Safe-HPO`'s QD archive.
