# `rlvr-grpo-lab` Package

Pure-NumPy (`numpy>=1.24.0`) package implementing from-scratch RLVR / GRPO / Dr. GRPO / DAPO training and real Test-Time Scaling.

## Module Layout

- `src/rlvr_grpo_lab/env.py`:
  - `CountdownEnv`: deterministic reachable RPN arithmetic synthesis benchmark with strictly disjoint `train`/`val`/`test` splits, exact execution oracle (`evaluate_rpn`), and `verifiable` vs `proxy_hacking` reward modes.
  - `PythonSynthEnv`: 10-task deterministic Python function synthesis benchmark with strict splits, AST safety validator (`validate_python_ast`), and restricted-namespace execution against hidden unit tests.
- `src/rlvr_grpo_lab/policy.py`:
  - `AutoregressivePolicy`: compact 2-layer `tanh` MLP autoregressive sequence policy with vectorized `evaluate_rollouts`, exact analytical `backward_from_token_grads`, `AdamOptimizer` with global L2 gradient clipping, `clone()`, and `sft_warm_start`.
- `src/rlvr_grpo_lab/grpo.py`:
  - `GRPOConfig`, `compute_group_advantages`, `schulman_k3_kl`, `apply_overlong_shaping`, `compute_grpo_loss_and_grads`, and `GRPOTrainer`.
- `src/rlvr_grpo_lab/diagnostics.py`:
  - `StepMetrics`, `RewardHackingReport`, and `RewardHackingDetector`.
- `src/rlvr_grpo_lab/tts.py`:
  - Zero-oracle-leakage `extract_candidate_features`, `CalibratedVerifier` (ECE + Brier score + temperature scaling), `MetaVerifier`, and 5 real TTS strategies (`greedy_decode`, `majority_vote`, `verifier_best_of_n`, `meta_verifier_guided`, `budget_forcing_refine`).
- `src/rlvr_grpo_lab/pareto.py`:
  - `ComputePoint`, `compute_pareto_frontier`, `run_tts_pareto_sweep`, and JSON/Markdown report writers.
- `src/rlvr_grpo_lab/cli.py`:
  - Runnable CLI (`rlvr-grpo-lab` / `python -m rlvr_grpo_lab.cli`) with `train`, `tts`, and `demo` subcommands.

## CLI Examples

```bash
# Fast end-to-end demo (GRPO/Dr. GRPO/DAPO + reward hacking + PythonSynthEnv + TTS Pareto)
PYTHONPATH=src python -m rlvr_grpo_lab.cli demo

# Compare GRPO, Dr. GRPO, DAPO, and proxy-hacking diagnostics
PYTHONPATH=src python -m rlvr_grpo_lab.cli train --steps 20 --group-size 8

# Run real Test-Time Scaling sweep and save Pareto JSON + Markdown reports
PYTHONPATH=src python -m rlvr_grpo_lab.cli tts --train-steps 18 --out-dir /tmp/rlvr_pareto
```

## Running Tests

```bash
pytest -q
```
