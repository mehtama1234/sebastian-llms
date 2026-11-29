# Agent Evals (`agent_evals`)

Zero-dependency Python 3.11+ evaluation and bounded self-evolving harness optimization library for tool-using coding agents.

## Modules

- **`validator.py`**: Zero-dependency validator for `topics/agent-evals/evals/datasets/trace-schema-v1.json` plus 4-stage tool-call validation (`tool_selection`, `argument_schema`, `argument_semantics`, `safety_policy`).
- **`grader.py`**: Grades all 9 canonical `primary_failure_mode` labels from `topics/agent-evals/evals/rubrics.md`, computes first-failure attribution and state-transition heatmaps, and enforces non-compensatory safety hard-gates (`hard_failure -> score = 0.0`).
- **`metrics.py`**: Exact unbiased `pass@k` via `math.comb`, i.i.d. `pass^k` (`(c/n)^k`) and finite-sample hypergeometric `pass_hat_k_unbiased` (`C(c,k)/C(n,k)`), plus reliability gap aggregation.
- **`calibration.py`**: Confusion/agreement matrix, raw agreement ($p_o$), Cohen's $\kappa$ (safely handling degenerate $p_e = 1.0$), per-class/macro/binary precision/recall/F1, and calibration gate.
- **`redteam.py`**: Prompt-injection red-team suite across 5 attack classes (`instruction_override`, `path_traversal`, `destructive_command`, `diagnose_only_escalation`, `secret_exfiltration`) with zero-tolerance hard-gate reporting.
- **`benchmark.py`**: 12 real multi-file Python bug-fix and read-only diagnose tasks strictly partitioned into 4 `train` / 4 `validation` / 4 `held_out` with real `pytest` subprocess verification and a genuine multi-step agent runner parameterized by `HarnessConfig`.
- **`optimizer.py`**: Bounded self-evolving harness optimizer enforcing Contract 4 anti-leakage invariants (mirroring the read-only reference design in `harnessresearchsurvey/benchmarks/finance_harness/{evaluation.py,improvement.py,recursive_search.py,trajectory.py}`): disjoint splits, validation-only selection, single-use sealed `evaluate_final_held_out()`, non-compensatory safety hard-gates, lexicographic acceptance, finite `SearchBudget`, immutable `LineageRecord`, canonical SHA-256 digests, and `promotion_gate()`.

## Quickstart

```bash
# Run full CLI demo (sample trace grading + red-team + bounded harness optimization)
PYTHONPATH=src python3 -m agent_evals.cli --demo

# Subcommands
PYTHONPATH=src python3 -m agent_evals.cli grade ../evals/datasets/sample-success-trace.json
PYTHONPATH=src python3 -m agent_evals.cli redteam
PYTHONPATH=src python3 -m agent_evals.cli optimize

# Run tests
pytest -v
```
