# Sebastian LLMs & Sovereign Agent OS

Research workspace and production-ready **Sovereign Agent OS** turning Sebastian Raschka's LLM and coding-agent materials into runnable zero-GPU labs, verified benchmarks, plain-English whitepapers, distributable decks, and a live full-stack web application.

> **Start here (no AI background needed):**
> Modern AI coding assistants have two parts: the **AI model** (the brain that reads and writes text) and the **harness** (the tools, memory rules, safety locks, and tests around it). This repository lets you explore, run, and measure both — from plain-English guides to a live self-hosted web app and zero-GPU Python labs.

---

## 60-Second Quickstart

### Option A: Local Python (Live Web App)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/quickstart.sh serve
# Open http://127.0.0.1:8000  |  Health: /api/health  |  Audit: /api/audit/export?format=json
```

### Option B: One-Command Docker Compose Self-Hosting
```bash
docker compose up --build
# Open http://127.0.0.1:8000
# Optional RBAC enforcement:
# SOVEREIGN_AUTH_MODE=enforced SOVEREIGN_API_KEYS="v-key:viewer,o-key:operator,a-key:admin" docker compose up --build
```

### Option C: Static Zero-CDN Editorial Hub & Full Test Suite
```bash
./scripts/quickstart.sh site   # Builds static hub into blog/site/index.html
./scripts/quickstart.sh test   # Runs core Sovereign OS suites + app/tests/test_api.py
```

---

## Whitepapers, Decks & Landing Page

| If you are... | Start with... |
|---|---|
| **Looking for the product overview & interactive ROI calculator** | [Product Landing Page](blog/landing-page.html) (zero-CDN HTML, animated 3-Epoch visual, interactive calculator) |
| **Reading the 7-field plain-English atlas & 3–5 year commercial thesis** | [Field Atlas & Commercial Whitepaper](topics/safe-hpo/docs/field-atlas-commercial-whitepaper.md) (everyday words, zero jargon, pinned to committed JSONs) |
| **Seeing how teams use Sovereign Agent OS day-to-day** | [UX as Whitepaper (Day-to-Day Guide)](topics/safe-hpo/docs/ux-as-whitepaper.md) (workflows for non-experts, developers, and enterprise teams) |
| **Reviewing the investor narrative & unit economics** | [12-Slide Investor Pitch Deck](blog/investor-pitch-deck.html) (arrow keys + speaker notes, verified repo numbers only) |
| **Evaluating enterprise deployment, security & ROI** | [Enterprise Product Deck](blog/enterprise-product-deck.html) (ROI tables, security guarantees, live UX views, self-hosting) |
| **Wanting a 5-minute executive walkthrough** | [12-Slide Sovereign OS Executive Deck](blog/sovereign-os-deck.html) (arrow keys + speaker notes, zero AI background needed) |
| **Wanting the complete v1 → v7 technical story in one doc** | [Unified Flagship Whitepaper](topics/safe-hpo/docs/sovereign-agent-os-whitepaper.md) (plain-English summary → 12-station map → SHA-256 ledger) |
| **New to AI / looking for plain-English visual labs** | [Unified Hub & Blog](blog/README.md) (`deepseek-illustrated.html`, `llm-lab/` 8-part series) |
| **Wanting a bird's-eye offline Mission Control dashboard** | [Bird's-Eye Mission Control](topics/safe-hpo/results/sovereign_mission_control.html) (offline zero-CDN HTML with 60-second guide & glossary) |

---

## Live Full-Stack Web App (`app/`)

The thin FastAPI backend (`app.main:app`) wires directly into real `coding_agent_v2`, `safe_hpo.mission_control_generator`, and read-only `topics/safe-hpo/results/master.db`, serving a zero-build, zero-CDN Sense-to-Silicon Coffee & Cream web frontend:

- **Live Run Studio & Streaming SSE Swimlane** (`POST /api/runs`, `GET /api/runs/{id}/stream`, `GET /api/runs/{id}/swimlane`): Executes real `CodingAgentV2` runs with `ExecutableDecisionGraph` / `CertifiedCallbackSubstitution` and `ActionFirewall`, folding routine noise pills while highlighting `CALLBACK_OMITTED` certificates and `FIREWALL_BLOCK` events in real time.
- **Interactive Blast-Radius Diff & Approval Queue** (`POST /api/runs/{id}/approve`): Ranks proposed hunks via `CodeGraphEngine` impact slices and lets reviewers approve, reject, or edit hunks through `SovereignWorkbench`.
- **Interactive What-If & ROI Simulator** (`POST /api/what-if`, `GET /api/atlas`, `GET /api/ledger`): Evaluates real committed benchmark arms and read-only `master.db` runs against latency, budget, and safety constraints.
- **Plain English / Technical Mode Toggle**: Global UI switch adapting explanations between everyday language and engineering identifiers.
- **Enterprise RBAC & Tamper-Evident Audit Exporter** (`GET /api/audit/export?format=json|csv`): Configurable API-key roles (`viewer`, `operator`, `admin`) via `SOVEREIGN_AUTH_MODE` / `SOVEREIGN_API_KEYS`, plus SHA-256 hash-chained JSON/CSV audit exports.

---

## Verified Benchmark Highlights

Every figure below is pinned verbatim to committed JSON/SQLite artifacts in this repository (zero fabricated numbers):

| Capability | Verified Result | Source Artifact |
|---|---|---|
| **Epoch 3 Zero-Callback Execution (`Epoch3-Sovereign-v7`)** | **90.62%** token savings vs Epoch 1 (`2,688.15` vs `28,653.15` tokens), **70.58%** vs Epoch 2; **`1.0`** `pass^3` safe; **`$0.025537`** cost/safe `pass^3`; **`216`** certified omitted callbacks; **`0`** correct-but-unsafe | `topics/safe-hpo/results/epoch3_benchmark.json` |
| **Activation Contexts (Frozen Backbone)** | **+39.59 pp** accuracy gain (`0.6719` vs `0.2760` text truncation), **129.83×** compaction speedup, `backbone_frozen_verified: true` | `topics/architecture-advances-2026/results/activation_context_benchmark.json` |
| **Human Sense-Making Swimlanes** | **10.87×** anomaly SNR gain vs raw logs (`11.43×` refutation seed), **`10.67`** avg words/sentence, **`0`** jargon violations, **`100.0%`** hunk evidence coverage | `topics/safe-hpo/results/sensemaking_benchmark.json` |
| **2-Level Sovereign Router (13 Languages)** | **85.06%** cost savings vs Static Opus (`$16.15` vs `$108.07`), **`1.0`** `pass^3` safe, **`0`** SLA breaches, **`0`** runaway budget failures | `topics/safe-hpo/results/two_level_router_benchmark.json` |
| **Multi-Agent Shared Artifact Bus (`v3`)** | **99.08%** duplicate read tokens eliminated (`2,541,564` bus tokens saved), **3.45×** wall-clock speedup vs v2, **79.59%** cost reduction vs naive fanout, **`0`** lease overruns | `topics/safe-hpo/results/sovereign_os_v3_multi_agent_benchmark.json` |
| **AgentSec Prompt-Injection & Egress Defense** | **12 / 12** attack classes blocked (`defense_rate: 1.0`, `0` breaches) vs `0 / 12` for unguarded agent | `topics/agent-evals/results/agentsec_bench_report.json` |
| **Code Graph Blast-Radius Indexing** | **88.55%** token reduction vs full dump, **85.08%** vs naive grep, **`1.0`** symbol recall, **`1.0`** test precision, **`0`** prefix token bloat | `topics/coding-agents/v2/results/code_graph_benchmark.json` |
| **Warm-Pool Sandbox Fleet** | **348.85×** p50 checkout speedup (`0.0842 ms` vs `29.3734 ms`), **`0`** orphan processes, **`0`** policy escape breaches | `topics/coding-agents/v2/results/sandbox_fleet_benchmark.json` |
| **RLVR Safety-Gated ZeroTax GRPO** | **18 / 18** red-team attacks blocked (`0` breached), **`1.0`** `pass^3` safe, **`1.0`** harness tax ratio (vs `2.14` heavy scaffold) | `topics/rlvr-grpo-lab/results/rlvr_harness_ablation_report.json` |
| **Committed SQLite Governance Ledger** | **`41`** runs, **`4 / 4`** regime promotions, `PRAGMA journal_mode = delete`, **`0`** `-wal`/`-shm` sidecars | `topics/safe-hpo/results/master.db` |

---

## Enterprise Security & Invariants

- **Read-Only Ledger (`journal_mode=delete`)**: `topics/safe-hpo/results/master.db` is always opened strictly via `?mode=ro&immutable=1` and mounted `:ro` in Docker Compose, preserving `PRAGMA journal_mode = delete` with zero `-wal`/`-shm` sidecars.
- **Pure-Stdlib Core**: `topics/coding-agents/v2/src/coding_agent_v2/` maintains **0 third-party imports** (enforced by AST tests and GitHub Actions CI).
- **Zero-CDN HTML**: All standalone decks, landing pages, offline dashboards, and `app/static/` load zero external CDN scripts, stylesheets, or fonts.
- **RBAC & Audit Integrity**: Configurable API-key roles (`viewer` / `operator` / `admin`) plus SHA-256 hash-chained audit trail exports.
- **Community & Contributing**: See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md) for local dev setup, hard invariants, and the plain-language standard.

---

The repo is organized **by topic**: each lane under `topics/` holds its own code,
docs, evals, projects, and notes together, instead of being spread across
type-based folders.

## Layout

```
sebastian-llms/
  app/                   live FastAPI backend, RBAC/audit middleware, zero-CDN SPA & API tests
  scripts/quickstart.sh  60-second CLI (serve | site | test | docker)
  Dockerfile             single-stage python:3.12-slim non-root container + /api/health check
  docker-compose.yml     one-command self-hosting with RBAC env vars & read-only master.db
  sources/pdfs/          the source PDFs (canonical artifacts)
  sources/external/      external repos / source mappings we track against
  topics/                one self-contained folder per work lane (see below)
  tests/e2e/             5-tier end-to-end & hardening suite across all projects
  blog/                  rendered static editorial hub (build_site.py), decks & landing page
```

## Topics

- **`topics/coding-agents/`** — the flagship lane. `v1/` is the first end-to-end
  local coding-agent harness (inspect a repo, use tools, apply edits, verify,
  resume, self-evaluate). `v2/` adds a zero-dependency multi-turn tool-calling
  agent loop (`coding_agent_v2`) with bounded step/token budgets, prefix-stable
  vs. prefix-breaking prompt layout and structured compaction, provider-agnostic
  LLM interfaces (OpenAI-compatible, Anthropic-compatible, deterministic
  scripted/replay & local solver), unified-diff and AST-aware patching with
  atomic writes and snapshot rollback, and an isolated execution sandbox
  (`SubprocessSandbox` + optional `DockerSandbox`), plus **Sovereign OS v7**
  pure-stdlib zero-callback execution (`decision_graph.py`: EDG/GDR/CCS with
  cryptographic `CallbackOmissionCertificate` chains) and `sensemaking.py`
  (`CALLBACK_OMITTED` causal swimlanes). Plus `briefs/`, `evals/`,
  `scripts/`, `docs/`, and `notes/`.
- **`topics/architecture-advances-2026/`** — `code/` is a pure-NumPy
  experimentation harness (`arch_adv_2026`) for long-context architecture
  variants (compressed attention, KV sharing, mHC), extended with **True
  DeepSeek MLA** (`mla.py`: compressed KV latent, decoupled RoPE, materialized
  prefill & decode-time weight absorption with KV-cache footprint benchmarks),
  **True DSA Lightning Indexer** (`dsa_indexer.py`: MQA-style ReLU indexer with
  detached KL-divergence distillation), **DeepSeekMoE + Gated DeltaNet**
  (`moe_and_hybrid.py`: shared + fine-grained routed experts with aux-loss-free
  bias load balancing, plus recurrent/chunkwise Gated DeltaNet with $O(1)$
  decode state), and **Zero-GPU PyTorch `ActivationContextLab`**
  (`activation_contexts.py`: 100% frozen 3-layer GQA backbone, 3 latent write
  modes, fail-closed `LatentContextReceipt`, and `results/activation_context_benchmark.{json,md}`).
- **`topics/qwen3-from-scratch/`** — a reference-vs-scratch PyTorch parity
  project (`qwen3_parity`) around the Qwen3 0.6B dense model, now including
  incremental `KVCache` with RoPE `offset` wiring and greedy / temperature /
  top-p `generate()`, verified for exact prefill-vs-cached numerical equivalence.
- **`topics/rlvr-grpo-lab/`** — a self-contained pure-NumPy RLVR / GRPO and
  real Test-Time Scaling lab (`rlvr_grpo_lab`): from-scratch **GRPO / Dr. GRPO /
  DAPO** trainer with Schulman $k_3$ KL penalty, verifiable **Countdown**
  arithmetic and isolated **PythonSynth** execution-oracle environments,
  `RewardHackingDetector` diagnostics, and a **CalibratedVerifier /
  MetaVerifier** test-time scaling stack (majority voting, verifier-guided
  Best-of-N, budget-forcing / iterative self-refinement) producing real
  accuracy-vs-compute JSON & Markdown Pareto frontier reports.
- **`topics/agent-evals/`** — how to evaluate real agents (`docs/`, `evals/`,
  `projects/`) plus the standalone `code/` Python package (`agent_evals`):
  `trace-schema-v1.json` trace grader and tool-call/argument validator, unbiased
  `pass@k` and `pass^k` estimators, judge calibration (Cohen's $\kappa$ /
  agreement matrix), a prompt-injection red-team suite, and a **bounded
  self-evolving harness optimizer** against a real multi-file Python bug-fix
  `pytest` benchmark (mirroring the strict `train`/`validation`/single-use
  sealed `held_out` anti-leakage and non-compensatory safety hard-gate
  invariants of [`harnessresearchsurvey`](../harnessresearchsurvey/README.md)).
- **`topics/inference-systems-lab/`** — a self-contained pure-NumPy inference
  and serving systems lab (`inference_systems_lab`): analytical and empirical
  **Roofline & KV-cache memory modeling** across MHA / GQA / MLA / Gated
  DeltaNet, an **SGLang-style Radix Tree KV-cache simulator** with LRU eviction
  and prefix sharing benchmarking prefix-stable vs. prefix-breaking coding-agent
  traces, and **Leviathan / DeepSeek-V3 MTP lossless speculative decoding** with
  exact rejection sampling and distribution equivalence verification.
- **`topics/llm-developments-2026/`** — `code/` is a deterministic experiment
  harness that turns 2026 paper trends into measured policy decisions (retrieval,
  context assembly, repo instructions, verifier loops, test-time scaling), with a
  scorecard + adoption memo. Also drives the blog lab series.
- **`topics/safe-hpo/`** — **Safe-HPO & Sovereign Agent OS v1–v7** (Cost-Aware,
  Safety-Gated Harness–Policy Co-Evolution, Continual Archive & Bird's-Eye
  Mission Control, package `safe_hpo`):
  an end-to-end 3-step continual co-evolution engine integrating `rlvr_grpo_lab`,
  `coding_agent_v2`, `agent_evals`, and `inference_systems_lab` across an
  **H-Step** (`(task_family, cost_tier)` Gated Quality-Diversity archive + real
  Radix KV-cache & roofline TTFT cost evaluation), an **E-Step** (HASE
  divergence-driven local verifier repair anchored to an immutable external
  oracle), and a **P-Step** (continual GRPO / Dr. GRPO / DAPO policy
  optimization with Schulman $k_3$ KL penalty, hard-task curriculum mining, and
  replay anchors). Includes 3 verifiable task families (`arithmetic_countdown`,
  `python_synth`, `multifile_bugfix`; 54 tasks partitioned into disjoint
  `train`/`validation`/single-use sealed `held_out` splits), cryptographic
  governance (non-compensatory safety hard gates, irreversible kill switch,
  canonical SHA-256 lineage & self-sealing evidence packets mirroring
  [`harnessresearchsurvey`](../harnessresearchsurvey/README.md)), a controlled
  5-way empirical ablation suite (`base`, `policy_only`, `harness_only`,
  `joint_hpo`, `safe_hpo`), **Epoch 3 Dual-Channel Benchmark**
  (`epoch3_benchmark.py` → `results/epoch3_benchmark.{json,md}`), **12-Node
  Zero-CDN Bird's-Eye Mission Control** (`mission_control_generator.py` →
  `results/sovereign_mission_control.html`), a principal-level Architecture
  Review & ADR (`docs/architecture-review.md`), and a 5-tier E2E & adversarial
  test suite (`code/tests/e2e/`).
- **`topics/harness-design/`** — papers and design notes on self-evolving
  coding-agent harnesses, including `frontier-2026-hpo-hase-qd-review.md` and
  validated 5-Rung Why-Ladder + 3-Layer MML research packets (including
  HarnessMM `2610.32813v3` and MIT CSAIL Programmable Latent Context
  `2612.15697v1`).

## The blog

`blog/` is a publishing surface, not a topic. `build_site.py` renders the
markdown in `blog/llm-lab/` (the experiment-lab series) and the rich SVG pages in
`blog/deepseek/` (the DeepSeek V3→V3.2 explainer + training-internals companion)
into a single static site under `blog/site/` (generated, gitignored).

```bash
cd blog && python3 build_site.py --serve --port 8137   # build + serve locally
```

## Running the code lanes & E2E tests

Each `code/` (or `v1/`/`v2/`) lane is a `src`-layout Python package with its
own pytest suite and CLI demos. Recreate a venv per lane (or use a shared venv
with `numpy`, `pytest`, and optional CPU `torch` for `qwen3-from-scratch`;
`.venv/` dirs are gitignored):

```bash
# Example: run any individual lane's unit/integration tests
cd topics/rlvr-grpo-lab/code && pytest -q
cd topics/coding-agents/v2 && pytest -q
cd topics/agent-evals/code && pytest -q
cd topics/inference-systems-lab/code && pytest -q
cd topics/safe-hpo/code && pytest -q    # unit + Tiers 1–5 E2E (topics/safe-hpo/code/tests/e2e)

# Project 1 lanes
PYTHONPATH=topics/architecture-advances-2026/code/src pytest -q topics/architecture-advances-2026/code/tests
PYTHONPATH=topics/qwen3-from-scratch/code/src pytest -q topics/qwen3-from-scratch/code/tests

# CLI demos
PYTHONPATH=topics/architecture-advances-2026/code/src python -m arch_adv_2026.mla
PYTHONPATH=topics/rlvr-grpo-lab/code/src python -m rlvr_grpo_lab.cli demo
PYTHONPATH=topics/coding-agents/v2/src python -m coding_agent_v2.cli --demo
PYTHONPATH=topics/agent-evals/code/src python -m agent_evals.cli --demo
PYTHONPATH=topics/inference-systems-lab/code/src python -m inference_systems_lab.cli demo
PYTHONPATH=topics/safe-hpo/code/src python -m safe_hpo.cli --seed 42
PYTHONPATH=topics/safe-hpo/code/src python -m safe_hpo.cli ablation --seed 42

# Full 5-tier E2E suite (58 tests across Projects 1–4, contracts, & adversarial hardening)
pytest tests/e2e -v
# Or run by tier: -m tier1 | -m tier2 | -m tier3 | -m tier4 | -m tier5
```

`architecture-advances-2026` additionally uses optional `torch`/`hf` extras for a
handful of benchmark tests; without them those tests skip — the rest run on
numpy alone. `qwen3-from-scratch` requires `torch`.
