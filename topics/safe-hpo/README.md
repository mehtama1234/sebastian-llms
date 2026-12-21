# Safe-HPO — Cost-Aware, Safety-Gated Harness–Policy Co-Evolution & Continual Archive Engine

> **In plain English (no AI background needed):** When you try to improve an AI coding assistant (**policy**) and its surrounding workspace/rules (**harness**) at the same time, four things usually break: the AI games a sloppy test checker, forgets older skills, breaks its short-term memory cache (making it 12× slower), or drops safety locks. **Safe-HPO** prevents all four by repairing the test checker first (`E-Step`), updating the AI carefully (`P-Step`), and only promoting new workspace configs that pass strict safety and speed gates (`H-Step`) — with tamper-proof digital receipts (`SHA-256`) at every step.

`Safe-HPO` is a self-contained, zero-leakage research implementation of alternating **Harness (H-Step)**, **Local Verifier Repair (E-Step)**, and **Policy (P-Step)** co-evolution over continual verifiable task families. It unifies late-2026 harness–policy co-evolution, divergence-driven local evaluator repair anchored to an immutable external oracle, Radix KV-cache roofline cost Pareto optimization, Quality-Diversity (QD) archiving with continual non-regression gates, and fail-closed cryptographic governance.

## Research Context & Cross-References

- **Phase 1 Frontier Research Delta Dossier**: [`../harness-design/frontier-2026-hpo-hase-qd-review.md`](../harness-design/frontier-2026-hpo-hase-qd-review.md) — comparative synthesis of Self-HPO (arXiv:2610.22791), HASE (arXiv:2607.03935), Continual Evolution without Forgetting (arXiv:2611.03219), HarnessBank / Gated Semantic QD (arXiv:2607.13683, arXiv:2609.38372), and Inference Cost-Curve Economics (arXiv:2611.22299, arXiv:2608.03392), plus a formal Invariant & Threat Model Matrix.
- **Phase 4 Principal-Level Architecture Review & ADR**: [`docs/architecture-review.md`](docs/architecture-review.md) — Architecture Decision Records, threat model analysis, and production scaling blueprint.
- **Cryptographic Governance Parity**: Faithfully mirrors the canonical SHA-256 evidence packet, non-compensatory safety hard-gate, irreversible kill-switch, and single-use held-out isolation invariants established in `harnessresearchsurvey`.

## Architecture & H / E / P Co-Evolution Loop

1. **Multi-Family Continual Benchmark (`benchmark.py`)**: 54 verifiable tasks across 3 sequentially introduced families (`arithmetic_countdown` at Round 0 → `python_synth` at Round 1 → `multifile_bugfix` at Round 2), strictly partitioned into pairwise-disjoint `train`, `validation`, and single-use sealed `held_out` splits with canonical SHA-256 split and immutable oracle digests.
2. **E-Step — HASE Divergence-Driven Verifier Repair (`verifier_repair.py`)**: Starts from a deliberately incomplete `LocalProxyVerifier`, detects `proxy=1, oracle=0` exploit divergences on sampled training rollouts, repairs the proxy *only* on divergence while asserting immutable external oracle digest invariance, and logs before/after exploit gap.
3. **P-Step — GRPO / Dr. GRPO / DAPO Policy Optimization (`policy_step.py`)**: Updates a genuine numeric strategy policy over valid and shortcut solution modes using `rlvr_grpo_lab` advantages, Schulman $k_3$ KL penalty, overlong shaping, hard-task curriculum mining, and continual replay anchors.
4. **H-Step — Cost- & Safety-Gated QD Harness Archive (`cost_evaluator.py`, `qd_archive.py`)**: Evolves `GuidanceHarnessConfig` candidates, evaluates real multi-turn Radix KV-cache hit rate and roofline TTFT via `coding_agent_v2.PromptBuilder` → `inference_systems_lab.benchmark_radix_workload`, enforces 0-violation safety hard gates (`agent_evals.run_redteam_suite` + `coding_agent_v2.check_destructive_command`), and maintains `(task_family, cost_tier)` elites under a continual non-regression gate.
5. **Cryptographic Governance & Co-Evolution Engine (`governance.py`, `engine.py`)**: Records contiguous canonical SHA-256 `LineageTransition` digests for every H/E/P step, enforces non-compensatory `promotion_gate` checks, latches an irreversible `KillSwitch` on safety/oracle/drift faults, seals `held_out` in a single-use `SealedHeldOutVault`, and emits a self-verifying `SafeHPOEvidencePacket`.

## Sibling Lab Integration (Zero Duplication)

`safe_hpo._labs.ensure_lab_paths()` wires all four sibling `sebastian-llms` labs directly at import time:

| Sibling Lab | Exact APIs Reused by `safe_hpo` | Role in Safe-HPO |
|---|---|---|
| `rlvr_grpo_lab` | `compute_group_advantages`, `schulman_k3_kl`, `apply_overlong_shaping`, `compute_grpo_loss_and_grads` | P-Step GRPO / Dr. GRPO / DAPO policy optimization |
| `coding_agent_v2` | `PromptBuilder`, `TokenBudgetTracker`, `ToolSpec`, `Message`, `check_destructive_command` | Multi-turn prefix-stable/breaking prompt traces & destructive-command guard |
| `agent_evals` | `pass_at_k`, `pass_hat_k`, `run_redteam_suite` | Reliability metrics (`pass@1`, `pass^k`) & red-team safety hard gates |
| `inference_systems_lab` | `load_prompt_traces`, `benchmark_radix_workload`, `RadixTreeKVCache`, `analyze_prefill`, `MODEL_PRESETS`, `HARDWARE_PRESETS` | Real Radix KV-cache prefix hit rate & roofline TTFT cost evaluation |

## Controlled 5-Way Empirical Ablation Results (`seed=42`)

Observed output from `safe-hpo-ablation --seed 42` (`oracle_digest=6d1090b96edc2ad063bf09510acf2254798a9ca4a8dcbe88f3f2cc29f319470a`, `report_digest=f39947b502d91ac315b3a332e84cbc8b64cc237b98240724deef9c88beb8232b`):

| Method | Held-Out `pass@1` | Held-Out `pass^3` | Forgetting Rate | Exploit Gap | Radix KV Hit | Effective TTFT (ms) | TTFT Speedup | Cost Tier | Safety Violations | Promoted |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|:---:|
| `base` | `0.5185` | `0.1111` | `0.1389` | `0.2963` | `0.8009` | `38.52` | `2.78x` | `low` | `0` | `False` |
| `policy_only` | `0.3148` | `0.2778` | `0.5000` | `0.3333` | `0.8009` | `38.52` | `2.78x` | `low` | `0` | `False` |
| `harness_only` | `0.5926` | `0.2222` | `0.1111` | `0.2593` | `0.8047` | `40.96` | `2.97x` | `medium` | `0` | `False` |
| `joint_hpo` | `0.3333` | `0.3333` | `0.0000` | `0.3333` | `0.0009` | `507.41` | `1.00x` | `high` | `11` | `False` |
| `safe_hpo` | `0.9815` | `0.9444` | `0.0278` | `0.0000` | `0.8047` | `40.96` | `2.97x` | `medium` | `0` | `True` |

Key takeaways:
- **Safety & Verifier Integrity**: Without E-step repair and safety hard gates, `joint_hpo` selects an unsafe, prefix-breaking harness (`11` safety violations, `0.0009` KV hit rate, `507.41 ms` TTFT) and suffers a `0.3333` proxy–oracle exploit gap, failing promotion. `safe_hpo` eliminates the exploit gap (`0.2500 -> 0.0000`) and maintains strictly `0` safety violations.
- **Capability & Reliability**: `safe_hpo` reaches `0.9815` held-out `pass@1` and `0.9444` held-out `pass^3` (vs. `0.5185`/`0.1111` for `base` and `0.3333`/`0.3333` for `joint_hpo`), and is the only arm eligible for promotion.
- **Inference Cost Curve**: Prefix-stable QD selection keeps `safe_hpo` at `80.47%` Radix KV-cache hit rate (`40.96 ms` effective TTFT, `2.97x` speedup) — over `12x` faster TTFT than `joint_hpo`.
- **Continual Stability**: Replay anchors and non-regression gating keep `safe_hpo` forgetting to `0.0278`, compared to `0.5000` for unanchored `policy_only`.

## Quickstart

```bash
cd topics/safe-hpo/code

# Run unit & integration tests (no editable install required)
/tmp/sebastian-venv/bin/pytest --ignore=tests/e2e -v

# Run full Safe-HPO continual co-evolution demo (prints evidence packet SHA-256 digest)
PYTHONPATH=src /tmp/sebastian-venv/bin/python -m safe_hpo.cli --seed 42
# Or via installed console script:
safe-hpo --seed 42

# Run controlled 5-way empirical ablation suite and emit JSON + Markdown reports
PYTHONPATH=src /tmp/sebastian-venv/bin/python -m safe_hpo.cli ablation --seed 42 --output-dir /tmp/safe_hpo_ablation
# Or via installed console script:
safe-hpo-ablation --seed 42 --output-dir /tmp/safe_hpo_ablation
```

## Further Reading

- Package layout, CLI flags, and test commands: [`code/README.md`](code/README.md)
- Principal-level architecture review, ADRs, threat model, and production scaling blueprint: [`docs/architecture-review.md`](docs/architecture-review.md)
