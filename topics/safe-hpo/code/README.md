# `safe-hpo` Package

`safe-hpo` is a self-contained Python 3.11+ (`numpy>=1.24.0`) package implementing the **Cost-Aware, Safety-Gated Harness–Policy Co-Evolution & Continual Archive Engine**. It automatically wires the four sibling `sebastian-llms` labs (`rlvr_grpo_lab`, `coding_agent_v2`, `agent_evals`, `inference_systems_lab`) via `safe_hpo._labs.ensure_lab_paths()` and `pyproject.toml` (`pythonpath = ["src"]`), so tests and CLIs run out-of-the-box under `/tmp/sebastian-venv` without editable installs.

## Package Layout

```text
topics/safe-hpo/code/
├── pyproject.toml                   # Package metadata, pytest pythonpath, CLI scripts
├── README.md                        # This package & CLI guide
├── src/safe_hpo/
│   ├── __init__.py                  # Public API exports (M2–M4) + lab path bootstrap
│   ├── _labs.py                     # Sibling lab sys.path resolver
│   ├── benchmark.py                 # 3 verifiable families, disjoint splits, continual rounds, immutable oracle
│   ├── cost_evaluator.py            # GuidanceHarnessConfig + PromptBuilder -> Radix KV-cache & roofline TTFT
│   ├── qd_archive.py                # (task_family, cost_tier) QD archive, safety hard gates, non-regression gate
│   ├── verifier_repair.py           # HASE E-step incomplete proxy, divergence detection, oracle-anchored repair
│   ├── policy_step.py               # P-step GRPO/Dr.GRPO/DAPO + Schulman k3 KL + curriculum + replay anchors
│   ├── governance.py                # Canonical SHA-256 lineage, promotion_gate, KillSwitch, SealedHeldOutVault, EvidencePacket
│   ├── engine.py                    # SafeHPOEngine alternating H/E/P continual co-evolution loop
│   ├── ablations.py                 # Controlled 5-way ablation runner + deterministic JSON/Markdown emitters
│   └── cli.py                       # Runnable safe-hpo and safe-hpo-ablation CLI entrypoints
└── tests/
    ├── test_benchmark.py            # Benchmark splits, continual rounds, immutable oracle tests
    ├── test_cost_and_qd.py          # Radix KV cost evaluator & GatedQDArchive tests
    ├── test_unit_verifier_repair.py # HASE divergence detection & oracle-anchored repair tests
    ├── test_unit_policy_step.py     # GRPO/DAPO policy step & replay anchor tests
    ├── test_governance_and_engine.py# Cryptographic governance, kill switch, vault & engine tests
    ├── test_ablations_and_cli.py    # 5-way ablation suite, determinism & CLI tests
    └── e2e/                         # Opaque-box E2E test suite (Tiers 1–4)
```

## CLI Usage (`safe-hpo` & `safe-hpo-ablation`)

`pyproject.toml` declares two console scripts:
- `safe-hpo = "safe_hpo.cli:main"`
- `safe-hpo-ablation = "safe_hpo.cli:main_ablation"`

Both can also be run directly from `topics/safe-hpo/code/` without installing:

```bash
# Run the full Safe-HPO co-evolution engine (default: --mode safe_hpo --seed 42 --rounds 3)
PYTHONPATH=src /tmp/sebastian-venv/bin/python -m safe_hpo.cli --seed 42
# Or with installed entrypoint:
safe-hpo --mode safe_hpo --seed 42 --rounds 3 --output-dir /tmp/safe_hpo_demo

# Run the controlled 5-way empirical ablation suite
PYTHONPATH=src /tmp/sebastian-venv/bin/python -m safe_hpo.cli ablation --seed 42 --output-dir /tmp/safe_hpo_ablation
# Or with installed entrypoint:
safe-hpo-ablation --seed 42 --output-dir /tmp/safe_hpo_ablation
```

### Supported Flags & Error Handling
- `safe-hpo`: `--mode {base,policy_only,harness_only,joint_hpo,safe_hpo}`, `--seed <non-negative int>`, `--rounds {1,2,3}`, `--output-dir <path>` (writes `evidence_packet.json`).
- `safe-hpo-ablation`: `--seed <non-negative int>`, `--rounds {1,2,3}`, `--output-dir <path>` (creates nested directories automatically and writes `ablation_report.json` + `ablation_report.md`).
- Invalid flags, non-integer/negative seeds, or unwritable/file-blocked `--output-dir` paths fail fast with a clean error message on `stderr` and a non-zero exit code (no unhandled Python tracebacks).

## Generated Artifacts

- `ablation_report.json`: Canonical, wall-clock-free deterministic JSON containing `report_version`, `seed`, `num_rounds`, `eval_k`, `cost_num_turns`, `split_digests`, `oracle_digest`, per-method metrics (`pass_at_1`, `pass_hat_k`, `forgetting_rate`, `exploit_gap`, `kv_cache_hit_rate`, `effective_ttft_ms`, `ttft_speedup`, `cost_tier`, `safety_violations`, `promotion_eligible`, `kill_switch_tripped`, `packet_digest`), and a self-sealing SHA-256 `report_digest`.
- `ablation_report.md`: GitHub-Flavored Markdown comparison table and per-family governance breakdown across all 5 ablation arms.

## Running Tests

From `topics/safe-hpo/code/`:

```bash
# Unit & integration test suite
/tmp/sebastian-venv/bin/pytest --ignore=tests/e2e -v

# Full test discovery check (unit + E2E)
/tmp/sebastian-venv/bin/pytest --collect-only -q
```
