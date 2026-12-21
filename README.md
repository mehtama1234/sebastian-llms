# Sebastian LLMs

Research workspace for turning Sebastian Raschka's LLM and coding-agent materials
into runnable projects, experiments, and writeups.

> **Start here (no AI background needed):**
> Modern AI coding assistants have two parts: the **AI model** (the brain that reads and writes text) and the **harness** (the tools, memory rules, safety locks, and tests around it). This repository lets you explore, test, and measure both — from plain-English visual guides to runnable Python labs that require zero GPUs.

| If you are... | Start with... |
|---|---|
| **Wanting a 5-minute executive walkthrough** | [12-Slide Interactive Executive Deck](blog/sovereign-os-deck.html) (arrow keys + speaker notes, zero AI background needed) |
| **Wanting the complete v1 → v7 story in one doc** | [Unified Flagship Whitepaper](topics/safe-hpo/docs/sovereign-agent-os-whitepaper.md) (plain-English summary → 12-station map → SHA-256 ledger) |
| **New to AI / looking for plain English** | [Unified Hub & Blog](blog/README.md) (`deepseek-illustrated.html`, `llm-lab/` 8-part series) |
| **Wanting a bird's-eye visual overview** | [Bird's-Eye Mission Control](topics/safe-hpo/results/sovereign_mission_control.html) (offline HTML with 60-second guide & glossary) |
| **Building coding agents** | [`topics/coding-agents/v2/`](topics/coding-agents/v2/README.md) (zero-dependency Python agent loop + zero-callback EDG engine) |
| **Studying safety, cost & continual improvement** | [`topics/safe-hpo/`](topics/safe-hpo/README.md) & [Architecture Review](topics/safe-hpo/docs/architecture-review.md) |
| **Exploring 2026 model architectures** | [`topics/architecture-advances-2026/`](topics/architecture-advances-2026/README.md) (MLA, DSA, MoE, Activation Contexts) |

The repo is organized **by topic**: each lane under `topics/` holds its own code,
docs, evals, projects, and notes together, instead of being spread across
type-based folders.

## Layout

```
sebastian-llms/
  sources/pdfs/          the source PDFs (canonical artifacts)
  sources/external/      external repos / source mappings we track against
  topics/                one self-contained folder per work lane (see below)
  tests/e2e/             5-tier end-to-end & hardening suite across all projects
  blog/                  a single rendered site (build_site.py) with plain-language
                         writeups; sources grouped in blog/llm-lab and blog/deepseek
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
