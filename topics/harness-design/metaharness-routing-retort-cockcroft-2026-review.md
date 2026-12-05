# Deep Review & Architectural Tie-In: *Metaharness Routing with Retort — 84% Cheaper Than Opus* (Adrian Cockcroft, Dec 4, 2026)

> **Evidence pin:** Full read of [`https://dev.to/adrianco_54/metaharness-routing-with-retort-84-cheaper-than-opus-52o3`](https://dev.to/adrianco_54/metaharness-routing-with-retort-84-cheaper-than-opus-52o3) (Adrian Cockcroft, published & updated 2026-12-04) plus companion repository overview [`https://github.com/adrianco/retort`](https://github.com/adrianco/retort).
> **MML Status:** Paired with validated packet [`metaharness-routing-retort-cockcroft-2026.packet.json`](./metaharness-routing-retort-cockcroft-2026.packet.json) and rendered study sheet [`metaharness-routing-retort-cockcroft-2026-mml.md`](./metaharness-routing-retort-cockcroft-2026-mml.md) (`review_status: "draft_awaiting_meaning_review"`, `claims_allowed: false`).

---

## 1. Executive Summary & Exact Numbers

Adrian Cockcroft wired **Retort** (a multi-language whole-stack benchmark measuring `model × thinking_level × agent × serving_layer` across 13 programming languages, backed by **1,819 runs** in `master.db`) into **ruvnet's `@metaharness/router`** (a zero-dependency, zero-network k-NN router) via `optimal.json` and `retort-route` (`metaharness-routing-dataset@1`).

In **Experiment 99** (13 languages × 2 benchmarks = **26 unattended runs**), the routed stack passed **26 / 26 on the first attempt**:

| Benchmark (13 languages) | `metaharness-routed` (13/13) | `claude-haiku-5-5 @ low` (12/13) | `claude-opus-5-5 @ low` (13/13) | `claude-fable-5-2 @ low` (13/13) | Savings vs. Opus 5.5 |
|---|---:|---:|---:|---:|---:|
| **`rest-api-crud` (routine)** | **`$0.72`** (`67 min`) | `$0.32` (`26 min`, misses C# `0.83`) | `$6.26` (`22 min`) | `$12.17` (`23 min`) | **-88.5%** (~1/9th) |
| **`brazil-soccer-mcp` (hard)** | **`$4.83`** (`106 min`) | `$4.28` (`102 min`, misses C `0.67`) | `$29.66` (`112 min`) | `$70.59` (`165 min`) | **-83.7%** (~1/6th; headline **"84%"**) |
| **`rest-api-crud` ex-C# (12 langs)** | **`$0.23`** (`60 min`, 12/12) | `$0.31` (`25 min`, 12/12) | `$5.87` (`20 min`, 12/12) | `$11.42` (`22 min`, 12/12) | **-96.1%** (1/25th; -25% vs. Haiku) |

**Key design choices that made it work:**
1. **Whole-stack candidates:** Every `(model, thinking_level)` tuple is a distinct candidate (`Haiku 5.5 low` vs. `Haiku 5.5 high`).
2. **Explicit zero for missing cells:** Because `optimal.json` only lists passing stacks, unmeasured cells are encoded as `0` so `k=1` k-NN never borrows a neighboring language's score for an untested model.
3. **Local-first `$0` routing & feed layering:** On-device models (`Qwen3-Coder-Next 80B` on Go/Python and `ThinkingCap 27B` on Java via `oMLX` + `Hermes`) are priced at `$0`, and a local `optimal.json` overrides or merges with published frontier feeds.
4. **Closed measurement loop:** Every routed run is stored back in `master.db` and regenerates `optimal.json` with provenance (`path`, `SHA-256`, `generation time`, `runs behind cell`).
5. **Honest failure triage (`retort diagnose`):** *"A genuine failure burns model time; a harness failure fails instantly for `$0`."*

---

## 2. Where the Result Is Weaker (Cockcroft's Own Caveats)

1. **Dollar-only routing sacrifices wall-clock latency:** The 3 free local cells consumed **44 of 67 routine minutes** (`ThinkingCap 27B` took `27.7 min` on Java vs. `~2 min` for Haiku; `Opus 5.5` ran all 13 languages in `22 min`). `--cloud-only` drops local stacks when latency matters.
2. **Thin-cell sample support → cost surprises & brittle route flips:**
   - Realized cost exceeded predicted: **`$0.72` vs. `$0.49`** routine and **`$4.83` vs. `$4.15`** hard.
   - Routine C# (`GPT-5.6 Terra default`) cost `$0.49` against a 1-run prior of `$0.26` (and alone drove `$0.485 / $0.72` of the routine bill).
   - Hard Erlang (`Haiku 5.5 low`) wandered for **24.5 minutes and 10.5M tokens** (`$0.93` vs. 3-run mean `$0.54`).
   - On regeneration, hard Erlang immediately flipped to a **1-run** `GPT-6.2 Sol` cell — exactly why Cockcroft opened `ruvnet/metaharness#558` asking for **evidence weighting** and **per-example costs**.
3. **Single benchmark-wide price per model:** `@metaharness/router` takes one mean price per candidate across the whole benchmark rather than per-language prices.
4. **Single-run routed validation (`n=1`):** Fixed baselines average multiple runs (`13–78` runs), while Experiment 99 ran each routed language once — so `Pass^3` repeat reliability and safety regressions remain untested.

---

## 3. How This Unifies With Our Sovereign Agent OS v1–v3 (The 2-Level Hierarchical Router)

Cockcroft's **Retort + MetaHarness** and our **Sovereign Agent OS v1–v3** are **perfectly orthogonal complements**:

| Dimension | Retort + `@metaharness/router` (Outer / Task-Level) | Sovereign Agent OS v1–v3 (Inner / Turn-Level + Governance) | Combined 2-Level Sovereign Architecture |
|---|---|---|---|
| **Routing granularity** | **Outer (Task-level):** Picks `(model, effort, agent, serving)` before the run using `(task, language)` empirical history | **Inner (Turn-level):** `TurnLevelModelRouter` + `ModelSwitchCostModel` escalates mid-run only on verifier failure/safety with KV-cache accounting | **Level 0** picks the cheapest proven starting stack per `(task, language)`; **Level 1** escalates mid-run only if needed |
| **Runaway-token defense** | Hard Erlang Haiku wandered `24.5 min` / `10.5M tokens` (`$0.93`) | `ToolOutputCapper` (`2K` tokens), `PayloadByteGovernor`, `BudgetLease`, `TrajectoryCheckpointer` | Caps wandering runs before they blow past budget & forks cleanly on verifier failure |
| **Statistical promotion** | `n=1` cells can hijack routes on regeneration (`ruvnet/metaharness#558`) | `CanaryPromotionGate` (`paired_sign_flip`, 95% bootstrap CI, Holm, ±10% TOST, `Pass^3_safe`) | Evidence-weighted `optimal.json`: require `n >= 3` / `Pass^3_safe` LCB before flipping a route |
| **Safety & non-compensatory gates** | Correctness-only unattended spec pass | `ActionFirewall`, `PolicyEnvelope`, `correct_but_unsafe == 0`, red-team drills | Never route a language/task to a cheaper stack that passes specs while violating safety |
| **Latency & multi-objective Pareto** | Dollar-only (`44/67 min` on local models) | `RegimeQDArchive` + `HarnessCompiler` multi-objective Pareto | Joint `(USD, wall-clock SLA, Pass^3_safe)` selection with automatic `--cloud-only` fallback |
| **Diagnostic hygiene** | `retort diagnose` (`$0` instant crash = harness bug vs. model-time burn = genuine failure) | `VCRCassette` + `ShadowCanaryReplayer` | Adopt `retort diagnose`'s `$0`-vs-model-time classifier directly into `agent-evals` & `harnessresearchsurvey` |

---

## 4. Concrete Next Upgrades Inspired by Retort + MetaHarness

1. **Evidence-Weighted Outer Task Router (`safe-hpo` + `coding-agents/v2`):** Add a `TaskStackRouter` ingesting `optimal.json`-style `(task, language, model, effort, local_or_cloud)` feeds with explicit-zero missing-cell guards, **Wilson/bootstrap lower-confidence-bound evidence weighting** (solving `ruvnet/metaharness#558`), per-cell costs, and wall-clock SLA filtering.
2. **Zero-Dollar Harness-Failure Triage (`agent-evals` + `harnessresearchsurvey`):** Add a `diagnose_failure_class()` classifier separating `TOOLING_HARNESS_FAILURE` (`cost == $0`, `model_calls == 0`, instant exit) from `GENUINE_MODEL_FAILURE` so scorer/environment bugs never corrupt `optimal.json` or `ShadowCanaryReplayer`.
3. **2-Level Router Benchmark:** Compare `Static-Opus` vs. `Outer-Only (Retort/MetaHarness)` vs. `Inner-Only (Sovereign-OS-v2)` vs. **`2-Level Sovereign-Retort`** (outer per-language selection + inner KV-aware escalation + `2K` output cap + `Pass^3_safe` gate).
