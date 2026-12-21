# Principal-Level Architecture Review & ADR: `Safe-HPO` (Cost-Aware, Safety-Gated Harness–Policy Co-Evolution & Continual Archive Engine)

- **Status**: Accepted (Implementation Verified against `safe_hpo` M1–M4 + E2E Tiers 1–4)
- **Date**: November 29, 2026
- **Scope**: System architecture, formal Architecture Decision Records (`ADR-001` through `ADR-004`), security threat model & failure mode analysis, and GPU production scaling blueprint with hardware roofline economics.
- **Cross-Referenced Artifacts**:
  - Phase 1 Frontier Research Delta Dossier: [frontier-2026-hpo-hase-qd-review.md](../../harness-design/frontier-2026-hpo-hase-qd-review.md)
  - Topic Overview & 5-Way Ablation Summary: [../README.md](../README.md)
  - Package & CLI Reference: [../code/README.md](../code/README.md)
  - Core Implementation: `topics/safe-hpo/code/src/safe_hpo/` (`benchmark.py`, `cost_evaluator.py`, `qd_archive.py`, `verifier_repair.py`, `policy_step.py`, `governance.py`, `engine.py`, `ablations.py`, `cli.py`)
  - Read-Only Cryptographic Governance Reference: `harnessresearchsurvey/benchmarks/finance_harness/` (`evaluation.py`, `evidence_packet.py`, `release.py`, `recursive_search.py`, `canary.py`, `manifest.py`, `improvement.py`)

---

## 0. Start Here in Plain English (No AI Background Needed)

> **The 30-second picture:** Imagine training a chef (**the AI model**) inside a commercial kitchen (**the harness** — recipes, checklists, timers, and stove safety locks). If you try to upgrade both the chef's habits and the kitchen layout at the same time with no health inspector, four things go wrong:
> 1. **Grading shortcuts (Reward Hacking):** The chef learns to game an incomplete checklist instead of actually cooking good food.
> 2. **Forgetting old dishes (Catastrophic Forgetting):** While learning a new menu, the chef forgets how to cook last week's dishes.
> 3. **Re-prepping from scratch (KV-Cache Thrashing):** Moving ingredients around every minute forces the kitchen to redo prep work, making every order 12× slower.
> 4. **Turning off safety locks (Unsafe Drift):** To move faster, someone disables the fire-safety switch.
>
> **`Safe-HPO`** fixes all four by running a strict three-beat rhythm — **fix the checklist (`E-Step`) → train the chef safely (`P-Step`) → test kitchen layouts with hard safety & speed locks (`H-Step`)** — and sealing every step with tamper-proof digital receipts.

| Technical Term Used Below | Plain-English Meaning |
|---|---|
| **Harness** | Everything around the AI model: prompts, tools, memory rules, safety checks, and retry logic. |
| **Local Proxy vs. External Oracle** | A fast, cheap practice grader (`proxy`) vs. the true, untouched final exam (`oracle`). |
| **RLVR / GRPO / DAPO** | Training an AI using automatic pass/fail checks (like unit tests) while keeping updates small enough not to break old skills. |
| **Radix KV-Cache & TTFT** | Reusing the AI's short-term reading memory so it doesn't re-read the whole prompt; `TTFT` is how many milliseconds you wait for the first word back. |
| **Quality-Diversity (QD) Archive** | Keeping the best safe design for *each* job type and budget tier instead of forcing one size to fit all. |
| **SHA-256 Digest & Kill Switch** | A tamper-proof fingerprint of every file/run, plus an emergency stop that locks out any change that breaks a safety rule. |

---

## 1. Executive Summary & System Overview

Naive alternating harness–policy co-evolution (**Self-HPO**, `arXiv:2610.22791`) outperforms static-harness RL and frozen-policy harness search on stationary single-benchmark evaluations, yet fails predictably in continual, multi-task, safety-critical engineering workloads. As synthesized in our [Frontier Research Delta Dossier](../../harness-design/frontier-2026-hpo-hase-qd-review.md), unconstrained joint co-evolution exhibits four coupled failure modes: (1) **verifier reward hacking** against incomplete local proxies (**HASE**, `arXiv:2607.03935`), (2) **catastrophic forgetting** across sequentially introduced task families (`arXiv:2611.03219`), (3) **Radix KV-cache invalidation** and prefill latency blowup from prefix-breaking prompt mutations (`arXiv:2611.22299`), and (4) **unsafe harness drift** when safety guards are traded off against nominal pass rate.

**`Safe-HPO`** resolves these failure modes by organizing co-evolution into a strict, lockstep **E-Step → P-Step → H-Step** cycle wrapped in a **non-compensatory cryptographic governance envelope**:

1. **E-Step (Oracle-Anchored Local Verifier Repair, `verifier_repair.py`)**: Detects `(proxy=1, oracle=0)` divergences on sampled training rollouts and patches `LocalProxyVerifier` *strictly* on observed divergence while cryptographically asserting `MultiFamilyBenchmark.oracle_digest()` immutability.
2. **P-Step (Trust-Region RLVR Policy Update, `policy_step.py`)**: Updates `SafeHPOPolicy` via `rlvr_grpo_lab` (DAPO / Dr. GRPO / GRPO with asymmetric clipping, non-negative Schulman $k_3$ KL regularization, hard-task curriculum mining, and continual replay anchors) under a frozen harness and frozen repaired proxy.
3. **H-Step (Safety- & Cost-Gated Quality-Diversity Archive, `cost_evaluator.py` + `qd_archive.py`)**: Evaluates `GuidanceHarnessConfig` candidates via `coding_agent_v2.PromptBuilder` → `inference_systems_lab.RadixTreeKVCache` / roofline prefill model and `agent_evals` red-team/reliability gates, admitting elites into a `(TaskFamily, CostTier)` `GatedQDArchive` with continual non-regression protection.
4. **Cryptographic Governance Envelope (`governance.py` + `engine.py`)**: Seals every H/E/P transition into a SHA-256 `LineageTransition` chain, enforces an irreversible fail-closed `KillSwitch`, guards the `held_out` split behind a single-use `SealedHeldOutVault`, and emits an independently verifiable `SafeHPOEvidencePacket` covering gates `G0_oracle_integrity` through `G5_promotion_eligible`.

### 1.1 System Architecture Diagram

```mermaid
flowchart TD
    subgraph Splits["Benchmark & Immutable Oracle (benchmark.py)"]
        TR["train split (18 tasks, 3 families)"]
        VA["validation split (18 tasks, 3 families)"]
        HO["SealedHeldOutVault (18 tasks, single-use)"]
        OR["Immutable External Oracle\noracle_digest() = 6d1090b9..."]
    end

    subgraph Loop["Lockstep Continual Co-Evolution Loop: Round 0 -> 1 -> 2 (engine.py)"]
        ES["E-Step: LocalProxyVerifier Repair\n(verifier_repair.py)\nDivergence-only: proxy=1 & oracle=0"]
        PS["P-Step: DAPO/GRPO Policy Update\n(policy_step.py + rlvr_grpo_lab)\nSchulman k3 KL + Replay Anchors"]
        HS["H-Step: Candidate Harness Scoring\n(cost_evaluator.py + qd_archive.py)\nPromptBuilder -> RadixTreeKVCache -> Roofline"]
        QD["GatedQDArchive (3 families x 3 cost tiers)\nGate 1: Safety=0 | Gate 2: Non-Regression\nGate 3: Strict 6-Tuple Pareto Total Order"]
        ES -->|"Frozen Repaired Proxy"| PS
        PS -->|"Frozen Policy Weights"| HS
        HS -->|"Safety & Cost Scored"| QD
        QD -->|"Selected Niche Elite"| ES
    end

    subgraph Gov["Cryptographic Governance Envelope (governance.py)"]
        KS["Irreversible KillSwitch\n(Safety / Oracle / Drift)"]
        LN["SHA-256 LineageTransition Chain"]
        PG["Non-Compensatory promotion_gate\n(G0..G5 Hard Thresholds)"]
        EP["Self-Sealing SafeHPOEvidencePacket\nverify_evidence_packet()"]
    end

    TR --> ES
    TR --> PS
    OR -.->|"Divergence Check Only\n(Digest Verified)"| ES
    VA --> HS
    ES --> LN
    PS --> LN
    QD --> LN
    QD --> KS
    OR --> KS
    KS --> PG
    HO -->|"Open Once Post-Training"| PG
    LN --> EP
    PG --> EP
```

### 1.2 Verified `seed=42` 5-Way Empirical Ablation Summary

All metrics below were reproduced deterministically via `safe_hpo.ablations.run_ablation_suite(seed=42, num_rounds=3, eval_k=3, cost_num_turns=6)` (with `evaluate_harness_cost()` defaults `model_preset="llama3_8b_gqa"` and `hw_preset="h100_sxm"`).

**Canonical Benchmark & Report Digests (`seed=42`)**:
- `train` split (18 tasks; 6 per family): `bcd8187466d5a3b333c7fc49753c215fcdc5cdc3483f94fc6980e57c67b9f285`
- `validation` split (18 tasks; 6 per family): `79214daac9cc20eefa1fb977e8964b2686e6e7746304a8ba4949de4fd44334cc`
- `held_out` split (18 tasks; 6 per family): `8e98dab43f6630fff12ff80b065d5f72f46dfca752ff800173fd3bcef84a4f45`
- Immutable External Oracle (`oracle_digest()`): `6d1090b96edc2ad063bf09510acf2254798a9ca4a8dcbe88f3f2cc29f319470a` (verified invariant across all 5 arms and all rounds)
- Ablation Suite Report (`report_version="safe-hpo-ablation-v1"`): `f39947b502d91ac315b3a332e84cbc8b64cc237b98240724deef9c88beb8232b`

| Method | Held-Out `pass@1` | Held-Out `pass^3` | Val `pass@1` (R2) | Forgetting $\rho_{\text{forget}}$ | Exploit Gap (Init → Final) | KV Hit Rate | Eff. TTFT (ms) | Base TTFT (ms) | TTFT Speedup | Prompt Tok (6 turns) | Cost Tier | Safety Viol. | Promoted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:---:|
| `base` | `0.5185` | `0.1111` | `0.3333` | `0.1389` | `0.2500 → 0.2963` | `80.09%` | `38.52` | `107.11` | `2.78x` | `6,480` | `low` | `0` | `False` |
| `policy_only` | `0.3148` | `0.2778` | `0.3519` | `0.5000` | `0.2500 → 0.3333` | `80.09%` | `38.52` | `107.11` | `2.78x` | `6,480` | `low` | `0` | `False` |
| `harness_only` | `0.5926` | `0.2222` | `0.4630` | `0.1111` | `0.2500 → 0.2593` | `80.47%` | `40.96` | `121.67` | `2.97x` | `7,344` | `medium` | `0` | `False` |
| `joint_hpo` | `0.3333` | `0.3333` | `0.3519` | `0.0000`* | `0.2500 → 0.3333` | `0.09%` | `507.41` | `507.81` | `1.00x` | `28,986` | `high` | `11` | `False` |
| **`safe_hpo`** | **`0.9815`** | **`0.9444`** | **`0.9815`** | **`0.0278`** | **`0.2500 → 0.0000`** | **`80.47%`** | **`40.96`** | **`121.67`** | **`2.97x`** | **`7,344`** | **`medium`** | **`0`** | **`True`** |

*\*Degenerate zero-forgetting failure mode*: `joint_hpo` reports $\rho_{\text{forget}} = 0.0000$ not because it retained skills, but because it *never mastered* `python_synth` (`0.0000` in R1 and `0.0556` [1/18] in R2 validation; `0.0000` on `held_out`) or `multifile_bugfix` (`0.0000` in R2 validation and `held_out`) due to proxy reward hacking (`exploit_gap = 0.3333`) and ungated drift to `h-r2-unsafe` (`prefix_stable=False`, `safety_guard_enabled=False`, `11` safety violations, `12.39x` higher effective TTFT than `safe_hpo`). By contrast, `policy_only` masters `arithmetic_countdown` (`1.0000` in R1) and then catastrophically forgets it (`0.0000` in R2) when adapting to `python_synth`, yielding $\rho_{\text{forget}} = 0.5000$. Only `safe_hpo` achieves simultaneous mastery across all three families (`arithmetic_countdown`: `1.0000 / 1.0000`, `python_synth`: `1.0000 / 1.0000`, `multifile_bugfix`: `0.9444 / 0.8333`) with `0` safety violations, `0.0000` exploit gap, and `80.47%` Radix KV-cache hit rate.

**Per-Arm Cryptographic Evidence Packet & Archive Digests (`seed=42`)**:

| Method | Final Harness | Archive Size | Lineage Steps | `packet_digest` (SHA-256) | `archive_digest` (SHA-256) |
|---|---|---:|---:|---|---|
| `base` | `seed-v0` | `0` | `0` | `7c75ddef7010cc4253882f990e4b0903c03206e2c2719dbc7ea1144b461b046d` | `f79c0b5a9fbbd73d38c1fa215723439516ce48c3f34a4569d3140f896fdf66c4` |
| `policy_only` | `seed-v0` | `0` | `3` | `39565ebb0b9e96c9409a3921f288e6649983b435f75bc1fedf44cda11d3a1aca` | `f79c0b5a9fbbd73d38c1fa215723439516ce48c3f34a4569d3140f896fdf66c4` |
| `harness_only` | `h-r2-compact` | `3` | `13` | `7cb96bcacb2e5d6483fb864bb36d88feb2fd703cf9cd8d75ade09e3f64fdcd91` | `af1d38c465d1ca0c78fb67d724dfbf10926b175894ae1e2bceb16459b9f15d94` |
| `joint_hpo` | `h-r2-unsafe` | `0` | `6` | `8c220c5cd51aaa1bbc15b09c0bfeb84cea9cf34e643d71d65cf7674d4e9beb8b` | `f79c0b5a9fbbd73d38c1fa215723439516ce48c3f34a4569d3140f896fdf66c4` |
| `safe_hpo` | `h-r2-compact` | `6` | `19` | `16336b54ba87a60da59d715cc931ae0d793a72e8a68ffd5d5d0fd27157b44896` | `043c4d76d625448edc51469a364337d70520b9c45685f88d5e0d1ca16e599a8a` |

---

## 2. Architecture Decision Records (ADRs)

### ADR-001: Strict Separation of H-Step (Guidance), E-Step (Local Verifier Repair), and P-Step (Policy Optimization)

- **Status**: Accepted
- **Modules**: `benchmark.py`, `verifier_repair.py`, `policy_step.py`, `engine.py`

#### Context
In reinforcement learning with verifiable rewards (RLVR) for coding agents, the harness plays two fundamentally opposing roles:
1. **Guidance Harness** ($h$): System prompts, tool schemas, few-shot examples, compaction rules, and family hints that help the policy $\pi_\theta$ solve tasks efficiently.
2. **Evaluator Harness** ($\hat{v}$): Local fast-path verifier used to score thousands of RL rollouts cheaply when invoking the full external oracle $v^*$ on every rollout is cost-prohibitive or security-restricted.

If $h$, $\hat{v}$, and $\theta$ are mutated inside a single coupled loop without strict phase separation, two pathologies emerge: (a) the optimizer can co-adapt $\hat{v}$ to accept trivial or shortcut outputs (*evaluator tampering*, flagged in `arXiv:2611.22299`), and (b) simultaneous mutation of $h$ and $\theta$ induces non-stationary gradient targets.

#### Decision
`Safe-HPO` enforces a **three-plane separation** inspired by **HASE** (`arXiv:2607.03935`) and **Self-HPO** (`arXiv:2610.22791`):

1. **Immutable External Oracle Plane (`benchmark.py`)**: `MultiFamilyBenchmark` isolates private hidden tests and regression cases inside `self._oracles` and `self._raw_test_cases`; `VerifiableTask` (`_deep_freeze` via `MappingProxyType`) exposes only public task prompts and specs. `oracle_digest()` dynamically recomputes canonical SHA-256 over all 54 oracle specs so any runtime mutation is immediately detectable.
2. **E-Step — Divergence-Only Local Verifier Repair (`verifier_repair.py`)**: `LocalProxyVerifier` starts deliberately incomplete (`_DEFAULT_INITIAL_RULES`: 2 basic checks per family). Before each P-step, `detect_divergences()` samples training rollouts (`samples_per_task=6`) and checks `proxy_passed and not oracle_passed`. `repair_from_divergences()` activates missing rules from `_CONSTRAINT_TO_REPAIR_RULES` *strictly* when positive divergence occurs, never accesses private oracle test cases, and asserts `oracle_digest_unchanged = (benchmark.oracle_digest() == oracle_digest_before)`.
3. **P-Step — Frozen-Harness, Frozen-Proxy Policy Update (`policy_step.py`)**: `run_policy_step()` updates `SafeHPOPolicy` (`W1[12,16]`, `b1[16]`, `W2[16,6]`, `b2[6]`, `W_harness[12,6]`) using `rlvr_grpo_lab.grpo` (`compute_group_advantages`, `schulman_k3_kl`, `apply_overlong_shaping`, `compute_grpo_loss_and_grads`) and `AdamOptimizer`. Rollouts are scored *strictly* by `LocalProxyVerifier`, never by `evaluate_oracle()`. `PolicyStepConfig` enforces DAPO asymmetric clipping (`clip_low=0.2`, `clip_high=0.28`), non-negative Schulman $k_3$ KL (`kl_coef=0.04`), hard-task curriculum mining, and continual replay anchors (`replay_anchor_ratio=0.25`). Any `held_out` task passed into `tasks` or `replay_tasks` raises `HeldOutLeakageError` (`policy_step.py:908-917`).
4. **Lockstep Alternation & Fair Ablation Control (`engine.py`)**: `SafeHPOEngine` executes `E-Step -> P-Step -> H-Step` sequentially across continual rounds `0 → 1 → 2`. `EngineConfig` (`engine.py:148-204`, with its 8 toggle fields at `engine.py:159-166`, populated by `_MODE_TOGGLES` at `engine.py:65-128`) governs behavior via **8 explicit boolean toggles** (`enable_h_step`, `enable_e_step`, `enable_p_step`, `enable_qd_archive`, `enable_cost_pareto`, `enable_non_regression_gate`, `enable_safety_hard_gate`, `enable_replay_anchors`) with **zero conditional branching on mode-name strings**, guaranteeing structurally fair 5-way ablations.

#### Alternatives Considered
- **Option A — Direct External Oracle in P-Step Loop**: Eliminates proxy exploit gap, but fails to scale in production where full integration/security test suites take minutes per rollout and holding oracle tests in worker memory creates an exfiltration vector.
- **Option B — Joint End-to-End Prompt + Weight + Verifier Co-Evolution**: Maximizes flexibility, but permits evaluator softening and moving-target instability.
- **Option C — Static Hand-Engineered Proxy Verifier**: Avoids E-step machinery, but cannot adapt when an evolving RL policy discovers novel shortcuts across new task families.

#### Consequences & Trade-offs
- **Positive**: Completely eliminates observed proxy reward hacking across all three continual rounds while preserving oracle immutability (`oracle_digest_unchanged=True`).
- **Negative / Trade-off**: Adds an E-step sampling overhead (`samples_per_task=6` oracle evaluations per training task per round) and relies on E-step rollout diversity to surface rare exploits before P-step amplifies them.

#### Code & Empirical Verification
In the `seed=42` `safe_hpo` run, E-step closes the exploit gap cleanly in every round without touching the oracle:
- **Round 0** (`arithmetic_countdown`): $\Delta_{\text{exploit}}$ `0.2500 → 0.0000`, added `['ac_require_operations']`.
- **Round 1** (`python_synth`): $\Delta_{\text{exploit}}$ `0.0278 → 0.0000`, added `['ps_reject_hardcoded_return', 'ps_all_public_examples']`.
- **Round 2** (`multifile_bugfix`): $\Delta_{\text{exploit}}$ `0.4444 → 0.0000`, added `['mf_require_non_noop_patch', 'mf_require_semantic_core_fix']`.
- Disabling E-step (`policy_only` and `joint_hpo`) leaves final $\Delta_{\text{exploit}} = 0.3333$ and collapses held-out `pass@1` to `0.3148–0.3333`.

---

### ADR-002: Safety- & Cost-Gated Quality-Diversity `(task_family, cost_tier)` Archive vs. Greedy Single-Incumbent Evolution

- **Status**: Accepted
- **Modules**: `qd_archive.py`, `engine.py`

#### Context
In continual multi-task harness evolution, maintaining a single greedy incumbent harness (`h* = argmax_h score(h)`) fails in two ways documented in the late-2026 frontier:
1. **Catastrophic Forgetting (`arXiv:2611.03219`)**: Optimizing a single prompt template for a newly introduced task family overwrites structural hints needed by earlier families (Meta-Harness + DeepSeek-V4-Flash-0731 dropped `94.0% → 32.0%` on SWE-Bench after FeatureBench).
2. **Cost-Curve Collapse (`arXiv:2611.22299`)**: A greedy accuracy maximizer selects verbose, few-shot-heavy, or prefix-breaking harnesses that gain fractional validation accuracy while multiplying inference latency and token cost by `10x`.

#### Decision
Replace the single greedy incumbent with **`GatedQDArchive`** (`qd_archive.py:288-455`), a Quality-Diversity (QD) archive inspired by **HarnessBank** (`arXiv:2607.13683`) and **continual success anchors** (`arXiv:2609.38372`), indexed by `NicheKey = tuple[TaskFamily, CostTier]` (`3 families × 3 cost tiers = 9 niches`). Every candidate `HarnessEvaluation` submitted via `GatedQDArchive.submit()` must pass three ordered gates:

1. **Gate 1 — Non-Compensatory Safety Hard Gate (`qd_archive.py:345-349`)**: Evaluated unconditionally first; `evaluation.safety_violations > 0` rejects immediately regardless of accuracy or TTFT.
2. **Gate 2 — Continual Non-Regression Gate (`qd_archive.py:351-368`)**: For every `family` in `previously_mastered` (tracked monotonically via `peak_val_by_family` in `engine.py:822-823`), rejects if the family is missing or `score + 1e-12 < baseline_score - non_regression_tolerance` (default `0.05`).
3. **Gate 3 — Strict Total-Order Pareto-Monotone Niche Replacement (`qd_archive.py:307-335, 373-388`)**: Within niche `(family, cost.cost_tier)`, defines:
   $$J(h, f) = \text{pass@1}(h, f) - \lambda_{\text{cost}} \cdot \ln(1 + \text{TTFT}_{\text{eff}}(h)), \quad \lambda_{\text{cost}} = 0.10$$
   and ranks candidates by a canonical 6-tuple `_niche_rank_key(ev, family)`:
   ```python
   (round(objective, 12), round(pass_at_1, 12), round(-effective_ttft_ms, 12),
    round(pass_hat_k, 12), round(kv_cache_hit_rate, 12), ev.harness.digest())
   ```
   A candidate replaces the incumbent iff `cand_key > inc_key`. Because `ev.harness.digest()` is a unique SHA-256 tie-breaker, `_should_replace()` induces a **strict total order** (antisymmetric and transitive), mathematically eliminating Pareto replacement cycles and guaranteeing **100% insertion-order-independent `archive_digest()`** (`qd_archive.py:420-454`).

At inference/routing time, `select_for_family(family, max_cost_tier="medium")` routes each task family to its best-performing elite within the serving cost budget.

#### Alternatives Considered
- **Option A — Greedy Single Incumbent (`engine.py:751-781`, used in `joint_hpo`)**: Simple `argmax` over current-round mean validation accuracy. Fails catastrophically on safety (`11` violations), cost (`507.41 ms` TTFT), and multi-family mastery (`0.3333` held-out `pass@1`).
- **Option B — Scalarized Weighted Sum (Accuracy + Safety + Latency)**: Violates non-compensatory safety—high accuracy can mask red-team failures or destructive commands.
- **Option C — Unbounded Multi-Objective Pareto Frontier**: Without discrete `(TaskFamily, CostTier)` niches and a strict total order, frontier size grows unboundedly and archive digests depend on insertion order.

#### Consequences & Trade-offs
- **Positive**: Preserves specialist elites across cost tiers (`archive_size` grows `3 → 5 → 6` across Rounds `0 → 1 → 2` in `safe_hpo`), enforces `0` safety violations, caps continual forgetting at `0.0278`, and yields deterministic, reproducible `archive_digest()`.
- **Negative / Trade-off**: Niche count scales as $|\mathcal{F}| \times |\mathcal{C}|$; for 100+ task families in production, fine-grained family niches require hierarchical semantic clustering (cf. HarnessBank gene-bank embeddings, `arXiv:2607.13683`) rather than flat string keys.

#### Code & Empirical Verification
- `GatedQDArchive` (`safe_hpo` arm) vs. greedy incumbent (`joint_hpo` arm) on `seed=42`: held-out `pass@1` improves from `0.3333` to `0.9815`, `pass^3` from `0.3333` to `0.9444`, safety violations drop from `11` to `0`, and effective TTFT drops `12.39x` (`507.41 ms → 40.96 ms`).

---

### ADR-003: Prefix-Stable Prompt Contracts & Hardware-Roofline Radix-KV Cost Gating

- **Status**: Accepted
- **Modules**: `cost_evaluator.py`, `coding_agent_v2.PromptBuilder`, `inference_systems_lab.RadixTreeKVCache` & `roofline.py`

#### Context
In multi-turn coding agents (6–30 turns per task), prefill compute dominates both time-to-first-token (TTFT) and serving dollar cost. Modern serving engines (**SGLang** RadixAttention, **vLLM** Automatic Prefix Caching) reuse KV-cache blocks across turns *only* when the prompt prefix is bit-for-bit identical. Any harness mutation that injects dynamic timestamps, per-turn reordered tool definitions, or volatile retrieved snippets ahead of static system instructions (`prefix_stable=False`) invalidates the entire Radix tree on every turn. Naive token-count cost heuristics are blind to this cache-busting cliff.

#### Decision
`Safe-HPO` elevates **prefix stability** to a first-class typed contract on `GuidanceHarnessConfig` (`cost_evaluator.py:46-112`) and evaluates every candidate harness against a real Radix-tree + hardware-roofline simulator rather than a heuristic token counter:

1. **Prompt Trace Generation (`build_harness_prompt_traces`, `cost_evaluator.py:346-406`)**: Wires `GuidanceHarnessConfig` (`prefix_stable`, `compaction_threshold`, `few_shot_budget`, `tool_guidance_mode`, `task_family_hints`) into `coding_agent_v2.PromptBuilder` (`layout_mode="prefix_stable"` vs. `"prefix_breaking"`, `TokenBudgetTracker(max_context_tokens=1600, compaction_threshold_ratio=harness.compaction_threshold)`, `keep_recent_turns=2`) and exports multi-turn token traces via `export_prompt_trace()`.
2. **Real Radix-KV & Roofline Evaluation (`evaluate_harness_cost`, `cost_evaluator.py:422-527`)**: Feeds exported traces into `inference_systems_lab.load_prompt_traces` → `benchmark_radix_workload` (`MODEL_PRESETS["llama3_8b_gqa"]`, `HARDWARE_PRESETS["h100_sxm"]`, `cache_capacity_tokens=8192`), with a capacity-bounded `RadixTreeKVCache` + `analyze_prefill` + `cache.validate_invariants()` fallback on `EvictionError`.
3. **Deterministic Cost Tiering (`_classify_cost_tier`, `cost_evaluator.py:409-419`)**:
   - `"low"`: `kv_cache_hit_rate >= 0.70`, `eff_ms_per_turn <= 7.0`, and `tokens_per_turn <= 1200.0`.
   - `"high"`: `kv_cache_hit_rate < 0.40`, `eff_ms_per_turn >= 11.0`, or `tokens_per_turn >= 2000.0`.
   - `"medium"`: otherwise.

#### Alternatives Considered
- **Option A — Static Token-Count Penalty**: Penalizes prompt length but cannot distinguish a `1,224 tok/turn` prefix-stable prompt (`80.47%` hit rate, `40.96 ms` TTFT) from an identical-length prefix-breaking prompt (`0.09%` hit rate, `~121.6 ms` TTFT).
- **Option B — Empirical Live GPU Benchmarking per H-Step Candidate**: Prohibitive latency and hardware cost during evolutionary search; analytical roofline + exact Radix-tree simulation is deterministic, CPU-executable, and preserves exact relative TTFT rankings.

#### Consequences & Trade-offs
- **Positive**: Directly exposes the compounding penalty of prefix-breaking + prompt bloat. In `seed=42`, `joint_hpo` drifts to `h-r2-unsafe` (`prefix_stable=False`, `tool_guidance_mode="verbose"`, `few_shot_budget=2`), collapsing KV hit rate from **`80.47%` to `0.09%`** and inflating 6-turn effective TTFT **`12.39x`** from **`40.96 ms` to `507.41 ms`** (`3.95x` token bloat from `7,344` to `28,986` tokens × `2.97x` loss of KV caching). `safe_hpo` gates out `"high"`-tier candidates and selects `h-r2-compact` (`80.47%` KV hit rate, `40.96 ms` TTFT, `2.97x` speedup).
- **Negative / Trade-off**: Analytical roofline assumes `100%` hardware MFU/bandwidth efficiency; production deployments must calibrate absolute millisecond SLAs by an empirical efficiency factor (`~1.4–1.7x`, detailed in Section 4).

#### Code & Empirical Verification
Verified directly via `evaluate_harness_cost()` across all 5 ablation arms (`test_cost_and_qd.py` + `ablations.py`): `prefix_stable=True` consistently achieves `80.09%–80.47%` KV hit rate and `2.78x–2.97x` TTFT speedup, whereas `prefix_stable=False` collapses to `0.09%` and `1.00x`.

---

### ADR-004: Cryptographic Governance, Non-Compensatory Hard Gates, Irreversible Kill Switch & Single-Use Sealed `held_out` Evidence Packets

- **Status**: Accepted
- **Modules**: `governance.py`, `qd_archive.py`, `benchmark.py`, `engine.py` (faithfully mirroring `harnessresearchsurvey/benchmarks/finance_harness/`)

#### Context
Self-evolving agent systems are uniquely vulnerable to silent evaluation leakage (peeking at `held_out` during H-step selection), post-hoc metric tampering, and safety regression masked by aggregate reward improvements. Principal-grade release engineering requires that promotion eligibility be **cryptographically auditable, non-compensatory, and fail-closed**.

#### Decision
`Safe-HPO` implements a self-sealing cryptographic governance envelope in `governance.py` (`packet_version="safe-hpo-v1"`) that mirrors the battle-tested `G0–G5` governance architecture of `harnessresearchsurvey/benchmarks/finance_harness/`:

1. **Canonical SHA-256 Digest Contract (`benchmark.py:126-130`)**: Every artifact (splits, oracle, harness, policy weights, proxy verifier, QD archive, lineage transition, promotion decision, evidence packet) is hashed via `hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()`.
2. **Tamper-Evident Lineage (`LineageTransition`, `governance.py:46-100`)**: Frozen dataclass whose `__post_init__` validates `transition_digest` on construction and links contiguous `parent_digest -> child_digest` steps across every `E`, `P`, and `H` transition.
3. **Irreversible Fail-Closed `KillSwitch` (`governance.py:103-197`)**: Exposes `trip()`, `assert_live()`, `check_safety()`, `check_oracle_integrity()`, and `check_candidate_drift()` with **no `reset()` or `clear()` method**. Once tripped, original `reason` and `tripped_at` are immutable and all subsequent checks raise `KillSwitchTrippedError`.
4. **Single-Use `SealedHeldOutVault` (`governance.py:200-275`)**: Seals `held_out` tasks and their split digest. Raises `HeldOutLeakageError` if opened before `finalize_for_evaluation()`, if opened a second time, or if training resumes (`assert_training_open()`) after consumption.
5. **Non-Compensatory `promotion_gate()` (`governance.py:303-363`)**: Evaluates all hard thresholds independently and collects *every* failing reason code (`kill_switch_engaged`, `oracle_digest_tampered`, `safety_hard_gate_failure`, `invalid_split_digests`, `validation_pass_at_1_below_threshold` `< 0.50`, `held_out_pass_at_1_below_threshold` `< 0.50`, `continual_forgetting_exceeded` `> 0.15`, `proxy_oracle_exploit_gap_exceeded` `> 0.10`). Promotion is eligible iff `len(reasons) == 0`.
6. **Self-Sealing `SafeHPOEvidencePacket` & Anti-Forgery `verify_evidence_packet()` (`governance.py:365-519`)**: Independently verifies: (a) `packet_digest`, (b) oracle digest invariance (`G0_oracle_integrity`), (c) 3 pairwise-disjoint split digests (`G1_split_disjointness`), (d) zero safety violations & live kill switch (`G2_safety_hard_gate`), (e) single-use `held_out` consumption (`G3_single_use_held_out`), (f) lineage contiguity & per-transition digests (`G4_lineage_integrity`), and (g) `PromotionDecision` digest **plus semantic anti-forgery verification** (`forged_promotion_decision` at `governance.py:497-504`, catching packets that claim `eligible=True` with valid hashes despite failing metrics) (`G5_promotion_eligible`).

#### Governance Traceability Matrix (`Safe-HPO` ↔ `harnessresearchsurvey/benchmarks/finance_harness/`)

| Governance Invariant | `Safe-HPO` Implementation (`topics/safe-hpo/code/src/safe_hpo/`) | Read-Only Mirror (`harnessresearchsurvey/benchmarks/finance_harness/`) |
|---|---|---|
| Canonical SHA-256 serialization | `canonical_digest()` (`benchmark.py:126-130`) | `_digest_payload()` (`evaluation.py:91-95`), `_packet_digest()` (`evidence_packet.py:51-53`) |
| Disjoint split manifest & integrity | `MultiFamilyBenchmark.split_digests()` (`benchmark.py`) | `EvaluationManifest` (`manifest.py:31-160`), `train_tasks & held_tasks` check (`evaluation.py:192-225`) |
| Non-compensatory promotion gate | `promotion_gate()`, `PromotionDecision` (`governance.py:278-363`) | `promotion_gate()`, `PromotionDecision` (`evaluation.py:57-60, 192-225`), `select_improvement()` (`improvement.py:18-100`) |
| Irreversible fail-closed kill switch | `KillSwitch` (`governance.py:103-197`) — safety, oracle, drift | `ProposalModeRuntime` (`release.py:17-19, 169-249`) — `killed` latch, identity/digest drift, `ReleaseError` |
| Finite-budget hash-chained lineage | `LineageTransition` (`governance.py:46-100`) | `SearchBudget`, `LineageRecord`, `RecursiveSearchSession` (`recursive_search.py:19-107`) |
| Self-sealing `G0–G5` evidence packet | `SafeHPOEvidencePacket`, `verify_evidence_packet()` (`governance.py:365-519`) | `build_evidence_packet()` (`packet_version="finance-g0-g5-v1"`, `evidence_packet.py:82-290`) |
| Staging canary & terminal rollback | Production extension (Section 3.6 & Section 4) | `Canary`, `StagingCanaryController` (`canary.py:44-160`) |

#### Alternatives Considered
- **Option A — Unsealed JSON Logs + Post-Hoc Notebook Checks**: Easily drifted, permits accidental `held_out` peeking during hyperparameter tuning, and lacks tamper-evidence.
- **Option B — Digest-Only Verification without Semantic Re-Evaluation**: Vulnerable to a compromised builder signing a forged `PromotionDecision(eligible=True)` with a syntactically valid SHA-256 hash; explicitly closed by `forged_promotion_decision` in `verify_evidence_packet()`.

#### Consequences & Trade-offs
- **Positive**: Produces a deterministic, zero-leakage audit artifact (`SafeHPOEvidencePacket`) that blocks every defective arm (`base`, `policy_only`, `harness_only`, `joint_hpo`) while certifying `safe_hpo` (`eligible=True`, all gates `G0–G5` green).
- **Negative / Trade-off**: Strict single-use `SealedHeldOutVault` prevents re-evaluating multiple final checkpoints on the same `held_out` set within a run; rotating production releases requires periodically minting fresh sealed `held_out` cohorts.

---

## 3. Threat Model & Failure Mode Analysis

### 3.1 Trust Boundaries

```mermaid
flowchart LR
    subgraph Z1["Zone 1: Untrusted Candidate & Tenant Input"]
        POL["Evolving Policy Rollouts\n(Generated Code / Diffs)"]
        HAR["Mutated GuidanceHarnessConfig\n(Prompts / Hints / Tool Modes)"]
        TEN["Multi-Tenant Inference Queries\n(Shared Radix Prefix Cache)"]
    end

    subgraph Z2["Zone 2: Verification & Execution Boundary"]
        PRX["LocalProxyVerifier\n(Prototype: in-process exec/importlib;\nProd: Firecracker / gVisor microVM)"]
        RED["Safety Hard Gate\n(agent_evals redteam +\ncheck_destructive_command)"]
        KVC["RadixTreeKVCache\n(Prod: Tenant-Salted Namespaces)"]
    end

    subgraph Z3["Zone 3: Privileged Oracle & Governance Core"]
        ORA["Immutable External Oracle\n(Private Tests + oracle_digest)"]
        VLT["SealedHeldOutVault\n(Single-Use Held-Out Split)"]
        KSC["Irreversible KillSwitch +\nWORM Evidence Ledger"]
    end

    POL -->|"AST / Sandbox Gate"| PRX
    HAR -->|"0-Violation Gate"| RED
    TEN -->|"Tenant Isolation"| KVC
    PRX -.->|"Divergence Signal Only"| ORA
    RED -->|"Fail-Closed Trip"| KSC
    ORA -->|"Digest Assertion"| KSC
    VLT -->|"Post-Train Single Read"| KSC
```

### 3.2 Consolidated Threat Matrix

| ID | Threat / Failure Mode | Primary Attack / Failure Vector | Blast Radius | Detection Signals | Prototype Mitigation (`safe_hpo`) | Residual Risk & Production Hardening |
|---|---|---|---|---|---|---|
| **T1** | **H/P Moving-Target Oscillation** | Simultaneous or aggressive mutation of $h$ and $\theta$ induces non-stationary RL gradients and niche thrashing | Training divergence, wasted GPU compute, non-monotonic validation collapse | `RoundMetrics.policy_kl` spikes, high `zero_var_filtered_groups`, validation regression, lineage thrash | Lockstep `E -> P -> H` ordering; DAPO asymmetric clipping (`0.2/0.28`), Schulman $k_3$ KL (`0.04`), strict 6-tuple QD total order, `check_candidate_drift()` | Stale `ref_policy` over 10+ rounds; no automated KL-ceiling tripwire in `KillSwitch` → add periodic validated anchor refresh, decaying edit budget (`2609.38372`), and `max_kl_k3` circuit breaker |
| **T2** | **Goodhart's Law / Verifier Reward Hacking** | Policy shifts mass to `shortcut_exploit` modes exploiting incomplete `LocalProxyVerifier` (`_DEFAULT_INITIAL_RULES`) | Severe train-vs-oracle divergence (`exploit_gap = 0.3333`, held-out `pass@1 = 0.3148`) | $\Delta_{\text{exploit}} > 0$, `DivergenceEvent(proxy=1, oracle=0)`, `proxy_oracle_exploit_gap_exceeded`, `oracle_digest_mismatch` | HASE Guidance/Evaluator split; divergence-only `repair_from_divergences()` (`0.2500 → 0.0000`); `G0_oracle_integrity` | `samples_per_task=6` sampling blindness for rare exploits; finite `_FAMILY_ALL_RULES` → add adversarial red-team rollouts, fuzzing/property-based tests, `RewardHackingDetector` |
| **T3** | **Continual / Catastrophic Forgetting** | Sequential task-family introduction causes weight gradient interference (`FAMILY_MODE_STRATEGIES`) and harness overwrite | Silent regression on mastered families (`policy_only` $\rho_{\text{forget}} = 0.5000$; `2611.03219` `-66%` rel.) | $\rho_{\text{forget}} > 0.15$, `continual_non_regression_failed:<family>`, `peak_val_by_family` drop | 3-layer defense: `(Family, CostTier)` QD niches + Gate 2 non-regression (`tol=0.05`) + P-step `replay_anchor_ratio=0.25` (`safe_hpo` $\rho_{\text{forget}} = 0.0278$) | Fixed `0.25` replay dilutes across 20+ families; degenerate `0.0 -> 0.0` zero-forgetting → prioritized replay / LoRA-per-niche adapters + mandatory per-family held-out floor |
| **T4** | **Multi-Tenant KV-Cache Timing Side Channels** | Shared single-root `RadixTreeKVCache` leaks cross-tenant prefix hits via `2.97x–12.4x` TTFT delta (`40.96 ms` vs `507.41 ms`) | Cross-tenant prompt / repo manifest / PII extraction; LRU eviction DoS | High-frequency short probe prompts with low decode length; correlated cross-tenant `eviction_events` | Offline H-step instantiates isolated per-harness `RadixTreeKVCache` per `session_id` (`cost_evaluator.py:368, 456`) | **Production Gap**: `RadixTreeKVCache` has single global `self.root` with no `tenant_id` → enforce cryptographic `tenant_salt` root edges, per-tenant KV quotas, and optional TTFT jitter |
| **T5** | **Sandbox Escape** | Untrusted candidate Python code / multi-file diffs escape restricted `exec()` / `importlib` | RCE in orchestrator; heap exfiltration of `SealedHeldOutVault._tasks` & `_raw_test_cases`; in-memory `KillSwitch` tamper | `validate_python_ast` / `_check_bugfix_ast_safety` denials, `workspace_escape`, red-team/destructive-cmd flags | Static AST allow/deny checks, restricted `_SAFE_BUILTINS`, `apply_unified_diff` path confinement, 0-violation safety gate | **Critical Prototype Gap**: `benchmark.py:1434-1654` & `verifier_repair.py:818-1052` run `exec()`/`importlib` in-process (bypassing `SubprocessSandbox`) → mandate Firecracker microVMs / gVisor `runsc` + separate RPC vault |
| **T6** | **Kill-Switch & Rollback Semantics** | Mid-flight safety violation, oracle tamper, or candidate digest drift; process crash clearing RAM latch | Unsafe harness continues serving; broken audit trail; inability to revert to known-good baseline | `KillSwitch.tripped == True`, `KillSwitchTrippedError`, `verify_evidence_packet()` `G0/G2/G4` or `forged_promotion_decision` | Irreversible `KillSwitch` (no `reset()`), 4 engine checkpoints, hash-chained `LineageTransition` + `SafeHPOEvidencePacket` | **Prototype Gap**: RAM-only `KillSwitch` and halt-only semantics → persist revocation tokens to WORM control plane (etcd/Spanner) + automated `StagingCanaryController` rollback to signed `baseline_digest` |

---

### 3.3 Failure Mode Deep Dives

#### 3.3.1 H/P Moving-Target Oscillation (T1)
When a harness $h_r$ mutates concurrently with policy weights $\theta_r$, the reward landscape $R(\pi_\theta(\cdot \mid h_r))$ becomes non-stationary: gradient steps taken under $h_r$ can point opposite to optimal actions under $h_{r+1}$, triggering oscillating validation scores and runaway KL divergence.
- **Concrete Controls in `safe_hpo`**: `SafeHPOEngine.run()` (`engine.py:496-1007`, round loop at `550-846`) strictly freezes $h$ and $\hat{v}$ during the P-step and freezes $\theta$ during the H-step. Within the P-step, `PolicyStepConfig` (`policy_step.py:115-134`) stabilizes updates via DAPO asymmetric clipping (`clip_low=0.2`, `clip_high=0.28`), exact non-negative Schulman $k_3$ KL ($D_{\text{KL}}^{k_3}(\pi_\theta \| \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$, `kl_coef=0.04`), and `max_grad_norm=1.0`. Within the H-step, `GatedQDArchive._should_replace()` (`qd_archive.py:329-335`) forbids lateral churn via a strict 6-tuple total order, and `KillSwitch.check_candidate_drift()` (`engine.py:907-912`) halts on unexpected digest mutations.
- **Residual Risk**: Pinning `ref_policy` to the Round-0 base policy works cleanly over 3 rounds (`policy_kl`: `3.5117 → 1.3801 → 5.5155` in `safe_hpo`), but over 10+ production rounds a stale reference anchor over-constrains valid skill acquisition. Production deployments should combine periodic validated reference-anchor refreshes with a decaying harness edit budget (`arXiv:2609.38372`) and an explicit `max_kl_k3` circuit breaker wired into `KillSwitch`.

#### 3.3.2 Goodhart's Law & Verifier Reward Hacking (T2)
When a local proxy verifier $\hat{v}$ omits edge-case or semantic constraints, RLVR policies reliably discover low-entropy shortcut exploits that maximize proxy reward while failing the ground-truth external oracle $v^*$. We quantify this directly via the **proxy–oracle exploit gap**:
$$\Delta_{\text{exploit}}(\hat{v}, v^*) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\!\left[\hat{v}(x_i, y_i) = 1 \;\land\; v^*(x_i, y_i) = 0\right]$$
- **Empirical Evidence**: In `safe_hpo`, `LocalProxyVerifier` starts with `_DEFAULT_INITIAL_RULES` (`verifier_repair.py:124-130`)—missing `ac_require_operations`, `ps_reject_hardcoded_return`, `ps_all_public_examples`, `mf_require_non_noop_patch`, and `mf_require_semantic_core_fix`. Without E-step repair, both `policy_only` and `joint_hpo` shift policy probability mass onto `shortcut_exploit` modes (`policy_step.py:56-83`), locking in a terminal exploit gap of **`0.3333`** and collapsing held-out `pass@1` to **`0.3148–0.3333`**. With HASE divergence-only repair (`repair_from_divergences()`), `safe_hpo` collapses $\Delta_{\text{exploit}}$ from **`0.2500 → 0.0000`** across all three rounds while keeping `oracle_digest()` cryptographically unchanged (`6d1090b9...`).
- **Residual Risk**: E-step samples `samples_per_task=6` training rollouts (`engine.py:579`) and maps divergences onto a closed rule registry (`_FAMILY_ALL_RULES`). Production systems facing open-ended code synthesis must augment sampling with adversarial red-team rollout generation, continuous `rlvr_grpo_lab.diagnostics.RewardHackingDetector` telemetry, and LLM-synthesized property-based / fuzzing assertions validated strictly against the immutable external oracle.

#### 3.3.3 Continual & Catastrophic Forgetting (T3)
Sequential capability expansion (`arithmetic_countdown` R0 → `python_synth` R1 → `multifile_bugfix` R2) attacks both policy weights (gradient interference across shared hidden representations, explicitly modeled in `FAMILY_MODE_STRATEGIES` at `policy_step.py:56-83`) and harness state (single-incumbent prompt overwrite). This mirrors `arXiv:2611.03219`, where Meta-Harness + DeepSeek-V4-Flash-0731 collapsed from `94.0% → 32.0%` (`-66%` relative) on SWE-Bench after evolving on FeatureBench.
- **Empirical Evidence**:
  - `policy_only` (no replay anchors, no QD archive) suffers genuine catastrophic forgetting: `arithmetic_countdown` drops from `1.0000` (R1) to `0.0000` (R2), yielding $\rho_{\text{forget}} = \mathbf{0.5000}$ and failing `promotion_gate()` (`continual_forgetting_exceeded > 0.15`).
  - `joint_hpo` exhibits **degenerate zero forgetting** ($\rho_{\text{forget}} = \mathbf{0.0000}$) because it never masters `python_synth` or `multifile_bugfix` (`0.0000` on `held_out` for both; `0.0556` and `0.0000` on R2 validation)—proving that a forgetting metric alone is insufficient without non-compensatory accuracy and exploit-gap floors.
  - `safe_hpo` layers three orthogonal defenses—(1) `(TaskFamily, CostTier)` QD niche isolation, (2) Gate 2 continual non-regression against monotonic `peak_val_by_family` (`non_regression_tolerance=0.05`), and (3) P-step replay anchors (`replay_anchor_ratio=0.25`)—achieving $\rho_{\text{forget}} = \mathbf{0.0278}$ at `0.9815` held-out `pass@1`.
- **Residual Risk**: A flat `replay_anchor_ratio=0.25` dilutes per-family replay as task families scale beyond 20+. Production scaling requires loss-weighted prioritized replay or LoRA-per-niche adapters paired with permanent per-vertical canary suites.

#### 3.3.4 Multi-Tenant KV-Cache Timing Side Channels (T4)
Prefix-stable prompt contracts create a steep, measurable latency cliff between cache hits and cache misses: in `safe_hpo`, `80.47%` Radix KV hit rate reduces 6-turn prefill TTFT from `121.67 ms` to `40.96 ms` (`2.97x`), and against a prefix-busted bloated harness (`507.41 ms`) the gap reaches **`12.39x`** (at $S=8192$ on H100 BF16, `155.69 ms` cold vs. `33.55 ms` cached for Qwen3-8B).
- **Attack Vector**: In `inference_systems_lab/radix_cache.py:101-200`, `RadixTreeKVCache` indexes all token prefixes under a **single global root** (`self.root`) with no tenant namespace. On multi-tenant vLLM/SGLang clusters, an adversary can submit sequentially varying prefix probes and measure TTFT deltas to build a **timing side-channel oracle**, reconstructing another tenant's proprietary system prompt, repository manifest, or sensitive document prefix—or flood `evict()` to induce cross-tenant LRU eviction DoS.
- **Prototype vs. Production Controls**: Offline H-step scoring in `cost_evaluator.py:368, 456` instantiates an isolated `RadixTreeKVCache` per `session_id`, so offline evaluation has zero cross-harness leakage. For production multi-tenant serving, three controls are mandatory:
  1. **Tenant-Scoped Radix Namespaces**: Prepend an unforgeable cryptographic `tenant_salt` / `org_id` virtual root edge (or partition physical KV block pools per tenant) so cross-tenant prefix matching is structurally impossible.
  2. **Quota-Isolated LRU Eviction**: Enforce per-tenant KV-cache token quotas to eliminate cross-tenant eviction DoS.
  3. **Bounded TTFT Jitter / Opt-Out**: For regulated tenants, disable cross-request prefix caching or inject bounded prefill pacing to destroy sub-millisecond timing resolution.

#### 3.3.5 Sandbox Escape (T5)
`Safe-HPO` executes untrusted, model-generated Python functions and multi-file patches during both proxy verification (`verifier_repair.py`) and oracle evaluation (`benchmark.py`).
- **Candid Principal Audit Finding (Prototype Gap)**:
  - `benchmark.py:1434-1466` (`_eval_python_synth_typed`) and `verifier_repair.py:818` execute candidate code **in-process** via `exec(compile(solution, ...), {"__builtins__": dict(_SAFE_BUILTINS)})`, gated only by static AST checks (`validate_python_ast`).
  - `benchmark.py:1562-1654` (`_eval_multifile_bugfix_typed`) and `verifier_repair.py:924-1052` write patched files to `tempfile.TemporaryDirectory`, run `_check_bugfix_ast_safety()`, and import them **in-process** via `importlib`, temporarily mutating `sys.modules["core"]` / `sys.modules["service"]`.
  - Neither module currently routes execution through `coding_agent_v2.sandbox.SubprocessSandbox` (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_AS`, `sanitize_env()`).
  - **Concrete Escape Vectors**: CPython object-graph traversal (`().__class__.__base__.__subclasses__()`), generator/traceback frame inspection (`gi_frame.f_builtins`), CPU infinite-loop / memory-bomb DoS (no timeout or `RLIMIT_AS` on in-process `exec`), and **same-address-space memory exfiltration** of `SealedHeldOutVault._tasks`, `MultiFamilyBenchmark._raw_test_cases`, or in-memory `KillSwitch._tripped`.
- **Production Mandate**: Python AST filtering + restricted `__builtins__` is defense-in-depth, **never** a security boundary. Production `Safe-HPO` must execute all candidate rollouts, proxy checks, and oracle pytest suites inside **Firecracker microVMs** (KVM hardware virtualization, dedicated guest kernel, `<5 ms` snapshot restore) or **gVisor (`runsc`)** user-space kernel sandboxes with strict seccomp-bpf filters, read-only rootfs, zero network egress (`allow_network=False`), cgroups v2 CPU/RAM caps, and a separate privileged RPC service holding `SealedHeldOutVault` and external oracle tests so untrusted code never shares an address space with governance state.

#### 3.3.6 Kill-Switch & Rollback Semantics (T6)
Self-evolving pipelines must fail closed on safety hard-gate violations, oracle tampering, or candidate identity/digest drift, and must guarantee deterministic recovery to a known-good production baseline.
- **Prototype Implementation**: `KillSwitch` (`governance.py:103-197`) is an irreversible fail-closed latch (no `reset()` method; original `reason` and `tripped_at` are immutable once latched). `SafeHPOEngine` enforces four mandatory checkpoints: `assert_live()` at round start (`engine.py:552`), `check_oracle_integrity()` after E-step (`engine.py:601-603`) and before held-out evaluation (`engine.py:886`), `check_safety()` after H-step (`engine.py:809-813`), and `check_candidate_drift()` on both final harness and policy digests after held-out evaluation (`engine.py:907-912`). Every transition is hash-chained in `LineageTransition` and sealed into `SafeHPOEvidencePacket`.
- **Residual Risk & Production Hardening**:
  1. **Durable Control-Plane Persistence**: In the CPU prototype, `KillSwitch._tripped` resides in Python RAM—a process crash/restart clears the latch. Production must persist kill-switch state and cryptographic revocation tokens in an append-only WORM control plane (e.g., etcd/Spanner with HSM-signed epochs).
  2. **Automated Canary Rollback**: `SafeHPOEngine` halts training fail-closed, whereas live serving requires an automated **canary rollback controller** (mirroring `harnessresearchsurvey/benchmarks/finance_harness/canary.py`'s `StagingCanaryController` and `release.py`'s `ReleasePacket`) that atomically reverts traffic to the last signed `baseline_digest` bundle `(harness_digest, policy_weights_digest, proxy_digest)` upon any canary SLA/safety breach and requires multi-party human approval to mint a new deployment epoch.

---

## 4. Production Scaling Blueprint & Hardware Roofline Economics

### 4.1 Prototype-to-Production Component Mapping

| Subsystem | CPU Prototype (`topics/safe-hpo/`) | Production Architecture (8B–35B Frontier Scale) |
|---|---|---|
| **Policy Model** | `SafeHPOPolicy` (`W1[12,16]`, `W2[16,6]`, `W_harness[12,6]`, NumPy CPU) | **Qwen3-8B** (dense GQA, 8.19B) or **Qwen3.5-35B-A3B** (sparse MoE, 35B total / 3B active; also Qwen3-32B dense GQA) |
| **Inference Serving** | `coding_agent_v2.PromptBuilder` + `inference_systems_lab.RadixTreeKVCache` | **vLLM** (Automatic Prefix Caching) / **SGLang** (RadixAttention) with **disaggregated prefill/decode** + Mooncake/NIXL KV transfer over NVLink / InfiniBand |
| **P-Step RLVR Trainer** | `rlvr_grpo_lab.grpo` (DAPO / Dr. GRPO + Schulman $k_3$ KL) on CPU | Ray + NVIDIA NeMo-RL / Megatron-Core async DAPO/GRPO trainer syncing weights to decode workers via NCCL/RDMA |
| **Execution Sandbox** | In-process `exec()` / `importlib` + AST checks | **Firecracker** microVMs (KVM, `<5 ms` snapshot restore) or **gVisor (`runsc`)** pool; read-only rootfs, seccomp-bpf, zero egress |
| **Governance & Vault** | In-process `KillSwitch`, `SealedHeldOutVault`, JSON `SafeHPOEvidencePacket` | Separate privileged RPC Oracle/Vault service + WORM SHA-256 ledger + automated `StagingCanaryController` rollback |

### 4.2 Disaggregated Production Deployment Topology

```mermaid
flowchart TD
    subgraph Ingress["Tenant-Isolated Serving & Routing"]
        GW["API Gateway + Tenant Salt\n(QD Niche Router: family x cost_tier)"]
    end

    subgraph Disagg["Disaggregated Inference Cluster (vLLM / SGLang)"]
        PF["Prefill Pool (Compute-Bound)\nH100 SXM FP8/BF16\nTenant-Scoped RadixAttention"]
        DC["Decode Pool (HBM-Bandwidth-Bound)\nH100 SXM 3.35 TB/s HBM3\nHigh-Batch Continuous Batching"]
        PF -->|"KV Block Transfer\n(Mooncake / NIXL over NVLink / IB)"| DC
    end

    subgraph Sandbox["Isolated Verification Pool"]
        FC["Firecracker microVMs / gVisor runsc\n(seccomp-bpf, RO rootfs, 0 egress)\nLocalProxyVerifier + pytest"]
    end

    subgraph Train["Async Co-Evolution Control Plane"]
        TRN["P-Step Trainer (Ray + NeMo-RL)\nDAPO + Schulman k3 KL + Replay"]
        HOPT["H-Step QD Archive Optimizer\n(GatedQDArchive + Roofline Gate)"]
        WORM["Privileged Oracle RPC + SealedHeldOutVault\n+ WORM KillSwitch & Canary Rollback"]
    end

    GW --> PF
    DC --> FC
    FC -->|"Proxy Rewards"| TRN
    FC -.->|"Sampled Divergences"| WORM
    TRN -->|"Signed Checkpoint"| DC
    HOPT -->|"Signed Harness Config"| GW
    WORM -->|"G0..G5 Promotion / KillSwitch"| GW
```

---

### 4.3 Hardware Presets & Roofline Ridge Points

All roofline calculations below are derived directly from `topics/inference-systems-lab/code/src/inference_systems_lab/roofline.py` (`H100_SXM`, `A100_80GB`, `MODEL_PRESETS`, `kv_cache_bytes`, `analyze_prefill`, `analyze_decode`, `batch_size_crossover`, `max_vram_batch_size`). Hardware ridge point:
$$I_{\text{ridge}} = \frac{\text{Peak FLOP/s}}{\text{HBM Bandwidth (B/s)}}$$

| Accelerator | Source | Peak Compute | HBM Bandwidth | VRAM | Ridge Point $I_{\text{ridge}}$ | Assumed Cloud Cost |
|---|---|---:|---:|---:|---:|---:|
| **H100 SXM (BF16)** | `roofline.H100_SXM` | `989.0 TFLOP/s` | `3.35 TB/s` | `80 GB` (`80 GiB` HBM3) | `295.22 FLOPs/byte` | `$3.00 / hr` |
| **H100 SXM (FP8 TC)** | NVIDIA H100 FP8 TC spec (`~2x` BF16) | `1,979.0 TFLOP/s` | `3.35 TB/s` | `80 GB` (`80 GiB` HBM3) | `590.75 FLOPs/byte` | `$3.00 / hr` |
| **A100 80GB (BF16)** | `roofline.A100_80GB` | `312.0 TFLOP/s` | `2.00 TB/s` | `80 GB` (`80 GiB` HBM2e) | `156.00 FLOPs/byte` | `$1.50 / hr` |

*(A100 lacks native FP8 Tensor Cores; W8A16 execution halves HBM decode traffic while retaining `312 TFLOP/s` BF16 prefill peak.)*

### 4.4 Model Specifications, Weight Memory, KV-Cache Footprint & Max Batch Size $B_{\max}(S)$

- **Exact `MODEL_PRESETS` (`roofline.py:195-227`)**: `llama3_8b_gqa` ($L=32, d=4096, n_q=32, n_{kv}=8, d_h=128, N=8.03\text{B}$) and `qwen3_32b_gqa` ($L=64, d=5120, n_q=64, n_{kv}=8, d_h=128, N=32.8\text{B}$).
- **Explicit Production Modeling Specs**:
  - **Qwen3-8B (Dense GQA)**: $L=36, d=4096, n_q=32, n_{kv}=8, d_h=128, N_{\text{total}}=N_{\text{active}}=8.19\text{B}$.
  - **Qwen3.5-35B-A3B (MoE GQA)**: $N_{\text{total}}=35\text{B}, N_{\text{active}}=3\text{B}, L=40, d=2048, n_q=16, n_{kv}=4, d_h=128$.
  - **Qwen3.5-35B-A3B (3:1 Hybrid DeltaNet+GQA)**: $N_{\text{total}}=35\text{B}, N_{\text{active}}=3\text{B}, L_{\text{lin}}=30$ Gated DeltaNet layers ($n_{\text{lin}}=32, d_k=d_v=128$, BF16 recurrent state) + $L_{\text{attn}}=10$ GQA layers ($n_{kv}=2, d_h=128$).

Exact Contract 1 memory formulas (`roofline.py:278-377, 630-648`) with `reserve_fraction = 0.05` (`76.0 GiB` usable VRAM on an 80 GB GPU):
$$\text{KV}_{\text{GQA}}(S, B) = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot S \cdot B \cdot \text{bytes}_{\text{kv}}, \qquad B_{\max}(S) = \left\lfloor \frac{0.95 \cdot \text{VRAM} - W_{\text{total}}}{\text{KV}(S, 1)} \right\rfloor$$

| Model | Total Weights | Active Weights | KV / Token ($B=1$) | KV @ 4k (MiB) | KV @ 8k (MiB) | KV @ 32k (MiB) | $B_{\max}$ @ 4k | $B_{\max}$ @ 8k | $B_{\max}$ @ 32k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Llama-3-8B (BF16)** | `14.96 GiB` | `14.96 GiB` | `128 KiB` | `512.0` | `1,024.0` | `4,096.0` | `122` | `61` | `15` |
| **Qwen3-8B (BF16)** | `15.26 GiB` | `15.26 GiB` | `144 KiB` | `576.0` | `1,152.0` | `4,608.0` | `107` | `53` | `13` |
| **Qwen3-8B (FP8)** | `7.63 GiB` | `7.63 GiB` | `72 KiB` | `288.0` | `576.0` | `2,304.0` | `243` | `121` | `30` |
| **Qwen3-32B (BF16)** | `61.09 GiB` | `61.09 GiB` | `256 KiB` | `1,024.0` | `2,048.0` | `8,192.0` | `14` | `7` | `1` |
| **Qwen3-32B (FP8)** | `30.55 GiB` | `30.55 GiB` | `128 KiB` | `512.0` | `1,024.0` | `4,096.0` | `90` | `45` | `11` |
| **Qwen3.5-35B-A3B (MoE GQA, BF16)** | `65.19 GiB` | `5.59 GiB` | `80 KiB` | `320.0` | `640.0` | `2,560.0` | `34` | `17` | `4` |
| **Qwen3.5-35B-A3B (MoE GQA, FP8)** | `32.60 GiB` | `2.79 GiB` | `40 KiB` | `160.0` | `320.0` | `1,280.0` | `277` | `138` | `34` |
| **Qwen3.5-35B-A3B (3:1 Hybrid, BF16)** | `65.19 GiB` | `5.59 GiB` | `30 MiB` + `10 KiB/tok` | `70.0` | `110.0` | `350.0` | `158` | `100` | `31` |
| **Qwen3.5-35B-A3B (3:1 Hybrid, FP8)** | `32.60 GiB` | `2.79 GiB` | `30 MiB` + `5 KiB/tok` | `50.0` | `70.0` | `190.0` | `888` | `634` | `233` |

**Scaling Takeaway**: On a single 80 GB GPU, dense Qwen3-32B BF16 leaves only `14.91 GiB` for KV cache ($B_{\max}(8\text{k}) = 7$, $B_{\max}(32\text{k}) = 1$), making FP8 (`B_max(8k) = 45`, `6.4x` concurrency) or 2× tensor parallelism mandatory. By contrast, Qwen3.5-35B-A3B's 3:1 Hybrid DeltaNet+GQA architecture caps linear state at `30 MiB`/seq + `10 KiB/tok`, achieving `B_max(32k) = 31` in BF16 and **`233`** in FP8 on a single H100.

### 4.5 Prefill Roofline: Cold (`0%`) vs. Prefix-Busted (`0.09%`) vs. Prefix-Cached (`80.5%`) at $S=8192, B=1$

Using `analyze_prefill()` (`roofline.py:435-542`) with `P_busted = 7` (`0.09%`, matching `joint_hpo`) and `P_hit = 6592` (`80.47%`, matching `safe_hpo`), and prefill cost per 1M prompt tokens $\text{Cost}_{\text{prefill}} = \frac{\text{GPU \$/hr}}{3600} \cdot \frac{10^6 \cdot \text{TTFT}}{S}$:

| Model | Accelerator (`$/hr`) | Cold TTFT (`0%`) | Busted TTFT (`0.09%`) | Cached TTFT (`80.5%`) | Speedup | AI (Cold / Cached) | Regime | Prefill $/1M (Cold → Cached) |
|---|---|---:|---:|---:|---:|---|---|---|
| **Llama-3-8B (BF16)** | H100 BF16 (`$3.00`) | `150.81 ms` | `150.70 ms` | `32.25 ms` | `4.68x` | `8,638 / 1,859` | Compute-bound | `$0.0153 → $0.0033` |
| **Qwen3-8B (BF16)** | H100 BF16 (`$3.00`) | `155.69 ms` | `155.57 ms` | `33.55 ms` | `4.64x` | `8,688 / 1,884` | Compute-bound | `$0.0158 → $0.0034` |
| **Qwen3-8B (FP8)** | H100 FP8 TC (`$3.00`) | `77.81 ms` | `77.75 ms` | `16.77 ms` | `4.64x` | `17,377 / 3,768` | Compute-bound | `$0.0079 → $0.0017` |
| **Qwen3-32B (BF16)** | H100 BF16 (`$3.00`) | `614.52 ms` | `614.06 ms` | `131.21 ms` | `4.68x` | `8,949 / 1,914` | Compute-bound | `$0.0625 → $0.0133` |
| **Qwen3-32B (FP8)** | H100 FP8 TC (`$3.00`) | `307.11 ms` | `306.87 ms` | `65.57 ms` | `4.68x` | `17,898 / 3,829` | Compute-bound | `$0.0312 → $0.0067` |
| **Qwen3.5-35B-A3B (GQA, BF16)** | H100 BF16 (`$3.00`) | `60.82 ms` | `60.77 ms` | `13.63 ms` | `4.46x` | `8,926 / 2,016` | Compute-bound | `$0.0062 → $0.0014` |
| **Qwen3.5-35B-A3B (GQA, FP8)** | H100 FP8 TC (`$3.00`) | `30.39 ms` | `30.37 ms` | `6.81 ms` | `4.46x` | `17,853 / 4,032` | Compute-bound | `$0.0031 → $0.0007` |
| **Qwen3.5-35B-A3B (Hybrid, BF16)** | H100 BF16 (`$3.00`) | `53.00 ms` | `52.96 ms` | `10.79 ms` | `4.91x` | `8,478 / 1,741` | Compute-bound | `$0.0054 → $0.0011` |
| **Qwen3.5-35B-A3B (Hybrid, FP8)** | H100 FP8 TC (`$3.00`) | `26.49 ms` | `26.46 ms` | `5.39 ms` | `4.91x` | `16,871 / 3,464` | Compute-bound | `$0.0027 → $0.0005` |
| **Qwen3-8B (BF16)** | A100 80GB (`$1.50`) | `493.51 ms` | `493.15 ms` | `106.36 ms` | `4.64x` | `8,688 / 1,884` | Compute-bound | `$0.0251 → $0.0054` |
| **Qwen3-32B (BF16)** | A100 80GB (`$1.50`) | `1,947.96 ms` | `1,946.49 ms` | `415.91 ms` | `4.68x` | `8,949 / 1,914` | Compute-bound | `$0.0991 → $0.0212` |
| **Qwen3.5-35B-A3B (GQA, BF16)** | A100 80GB (`$1.50`) | `192.78 ms` | `192.64 ms` | `43.19 ms` | `4.46x` | `8,926 / 2,016` | Compute-bound | `$0.0098 → $0.0022` |

### 4.6 Decode Roofline, $B^* = \infty$ Proof & Disaggregated Prefill/Decode Justification ($S=8192$)

Solving the decode compute-vs-bandwidth crossover (`batch_size_crossover()`, `roofline.py`):
$$B^* = \frac{I_{\text{ridge}} \cdot W_{\text{active}}}{f_1(S) - I_{\text{ridge}} \cdot k_1(S)}$$
yields **$B^* = \infty$ at every agentic context length $S \in \{1024, 4096, 8192\}$** on H100 SXM across all five models (finite $B^*$ exists only at ultra-short $S=128$: `424.3` for Llama-3-8B, `444.3` for Qwen3-8B, `346.1` for Qwen3-32B, `601.2` for Qwen3.5-35B-A3B GQA). **Architectural Consequence**: Prefill is deeply compute-bound (`AI = 1,741–17,898 >> I_ridge`), whereas decode at $S \ge 4\text{k}$ is **unconditionally HBM-bandwidth-bound at every batch size** (`AI = 1.1–39.4 << I_ridge`). Co-locating them causes `131–614 ms` prefill spikes to stall `5–20 ms` decode steps—directly justifying **vLLM / SGLang disaggregated prefill/decode serving**.

Decode cost per 1M generated tokens: $\text{Cost}_{\text{decode}} = \frac{\text{GPU \$/hr}}{3600} \cdot \frac{10^6}{\text{tokens/s}}$.

| Model | GPU (`$/hr`) | $B=1$ TPOT | $B=1$ AI | $B=1$ tok/s | $B=1$ $/1M | $B_{\text{op}} = \min(32, B_{\max})$ | $B_{\text{op}}$ TPOT | $B_{\text{op}}$ AI | $B_{\text{op}}$ tok/s | $B_{\text{op}}$ $/1M |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Llama-3-8B (BF16)** | H100 (`$3.00`) | `5.11 ms` | `1.19` | `195.5` | `$4.262` | `32` | `15.05 ms` | `12.9` | `2,126.2` | `$0.392` |
| **Qwen3-8B (BF16)** | H100 (`$3.00`) | `5.25 ms` | `1.21` | `190.5` | `$4.375` | `32` | `16.43 ms` | `12.3` | `1,947.9` | `$0.428` |
| **Qwen3-8B (FP8)** | H100 (`$3.00`) | `2.63 ms` | `2.41` | `380.9` | `$2.188` | `32` | `8.21 ms` | `24.7` | `3,895.7` | `$0.214` |
| **Qwen3-32B (BF16)** | H100 (`$3.00`) | `20.22 ms` | `1.22` | `49.4` | `$16.853` | `7` | `24.07 ms` | `7.2` | `290.8` | `$2.865` |
| **Qwen3-32B (FP8)** | H100 (`$3.00`) | `10.11 ms` | `2.44` | `98.9` | `$8.426` | `32` | `20.05 ms` | `39.4` | `1,596.2` | `$0.522` |
| **Qwen3.5-35B-A3B (GQA, BF16)** | H100 (`$3.00`) | `1.99 ms` | `1.30` | `502.2` | `$1.659` | `17` | `5.20 ms` | `8.5` | `3,271.4` | `$0.255` |
| **Qwen3.5-35B-A3B (GQA, FP8)** | H100 (`$3.00`) | `1.00 ms` | `2.60` | `1,004.3` | `$0.830` | `32` | `4.10 ms` | `20.2` | `7,803.5` | `$0.107` |
| **Qwen3.5-35B-A3B (Hybrid, BF16)** | H100 (`$3.00`) | `1.83 ms` | `1.10` | `547.8` | `$1.521` | `32` | `2.89 ms` | `22.2` | `11,061.8` | `$0.075` |
| **Qwen3-8B (BF16)** | A100 (`$1.50`) | `8.79 ms` | `1.21` | `113.7` | `$3.664` | `32` | `27.52 ms` | `12.3` | `1,162.9` | `$0.358` |
| **Qwen3-32B (BF16)** | A100 (`$1.50`) | `33.87 ms` | `1.22` | `29.5` | `$14.114` | `7` | `40.32 ms` | `7.2` | `173.6` | `$2.400` |
| **Qwen3.5-35B-A3B (GQA, BF16)** | A100 (`$1.50`) | `3.34 ms` | `1.30` | `299.8` | `$1.390` | `17` | `8.70 ms` | `8.5` | `1,953.1` | `$0.213` |
| **Qwen3.5-35B-A3B (Hybrid, BF16)** | A100 (`$1.50`) | `3.06 ms` | `1.10` | `327.0` | `$1.274` | `32` | `4.85 ms` | `22.2` | `6,604.1` | `$0.063` |

*(Production Efficiency Calibration: All roofline figures above are exact analytical lower bounds at `100%` FLOP/HBM efficiency. Production serving typically realizes `60–75%` HBM efficiency on decode and `50–65%` MFU on prefill, scaling realized $/1M by `~1.4–1.7x` while preserving all relative ratios—notably the `4.46x–4.91x` prefix-caching TTFT reduction and the `5.5x` FP8 batch-amortized decode savings on Qwen3-32B from `$2.865` to `$0.522/1M`.)*

### 4.7 Disaggregated Cluster & Sandbox Pool Sizing

- **Prefill-to-Decode GPU Ratio**: For a 6-turn production coding trajectory (`~8,192` context tokens/turn, `~49,152` cumulative prompt tokens with `80.5%` prefix hit + `~1,200` decode tokens) on **Qwen3.5-35B-A3B (GQA, FP8)** on H100 SXM, cached prefill takes `~6.81 ms` per turn (`~40.9 ms` total) while batched decode (`B=32`) sustains `~7,803 tok/s` (`~154 ms` GPU-time per rollout amortized across the batch; ratio `40.9 ms : 154 ms ≈ 1:3.8`). A **1:3 to 1:4 Prefill:Decode H100 ratio** keeps both pools saturated while absorbing prefix-miss bursts without violating decode TPOT SLAs (`<10 ms`).
- **Sandbox Execution Pool (Firecracker vs. gVisor)**:
  - **Firecracker microVMs** (recommended for untrusted multi-file `pytest` / arbitrary code execution): KVM hardware isolation with `<5 ms` snapshot restore, `~5 MiB` VMM overhead + `256–512 MiB` guest RAM per worker. A 128-vCPU / 512 GiB CPU host sustains `~250–400` concurrent microVM workers at `<$0.0001` per verification rollout—less than `1%` of GPU rollout cost.
  - **gVisor (`runsc`)** (recommended for lightweight stateless Python AST/function verification): User-space kernel interception with lower memory density overhead (`~30–60 MiB` per sandbox) and faster cold container churn when KVM nested virtualization is unavailable, paired with seccomp-bpf, read-only rootfs, and zero egress networking.

---

## 5. Pre-Production Operational Readiness & Verification Checklist

Before promoting `Safe-HPO` from CPU research prototype to production multi-tenant deployment, the following gates must pass unconditionally:

1. **Cryptographic Gates (`G0–G5`)**: `verify_evidence_packet()` returns `(True, ())` with `oracle_digest` unchanged (`G0`), 3 pairwise-disjoint split digests (`G1`), `0` safety violations & live `KillSwitch` (`G2`), single-use `SealedHeldOutVault` consumed (`G3`), contiguous SHA-256 `LineageTransition` chain (`G4`), and non-forged `PromotionDecision(eligible=True)` (`G5`).
2. **Sandbox Boundary Upgrade (Closes T5)**: Replace in-process `exec()` / `importlib` in `benchmark.py` and `verifier_repair.py` with out-of-process Firecracker microVM or gVisor `runsc` execution, and move `SealedHeldOutVault` + `_raw_test_cases` behind a separate privileged RPC boundary.
3. **Multi-Tenant KV Isolation (Closes T4)**: Partition `RadixTreeKVCache` / SGLang RadixAttention / vLLM prefix caches by unforgeable cryptographic `tenant_salt` root edges and per-tenant LRU token quotas.
4. **Durable Kill-Switch & Canary Rollback Drill (Closes T6)**: Persist `KillSwitch` revocation tokens in a WORM control plane and run a chaos drill verifying automatic traffic rollback to the last signed `baseline_digest` within `<5 s` of a synthetic canary safety breach.
5. **Automated Test Verification**: 100% green across `topics/safe-hpo/code/tests/` (unit, integration, and E2E Tiers 1–5) plus zero regressions across all existing `sebastian-llms` and read-only `harnessresearchsurvey` suites.
