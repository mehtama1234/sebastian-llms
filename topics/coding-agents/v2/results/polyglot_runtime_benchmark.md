# Real Polyglot Spec-to-Software Benchmark + Runtime Latency Scorer (`Retort-Lite`)

- **Schema Version:** `polyglot_runtime_benchmark.v1`
- **Languages:** `python, go, rust, nodejs`
- **Primary Seed:** `42` (`trials_per_task=3`)
- **Refutation Seed:** `137` (`refutation_distinct=True`)
- **Unmeasurable Probe Invariant (`None`/`null`, never `0.0`):** `True`
- **Deterministic Core Digest (SHA-256):** `b08775e8c58cea70f6d653142f18601e9c53781ef428096840190c1aa5d07f98`
- **Full Report Digest (SHA-256):** `8929f55f905daec89df5428445fb5c7739341ab3523c18162aec5647fd1c8073`

## Verified Host Toolchains (100% Offline, Zero External Dependencies)

| Toolchain | Exact Version |
| :--- | :--- |
| `python` | `Python 3.12.16` |
| `go` | `go version go1.24.3 linux/amd64` |
| `rustc` | `rustc 1.100.0 (0ef1bc386 2026-11-09)` |
| `cargo` | `cargo 1.100.0 (3acc79c0c 2026-11-05)` |
| `node` | `v22.23.5` |
| `git` | `git version 2.56.1` |

## Policy Summary (`seed=42`)

| Policy | Pass@1 (safe) | Pass^3_safe | Correct & Safe | Mean Harness Tax | Total Cost (USD) | $/Pass^3_safe (USD) | VCR Replay Verified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Static-Frontier-VCR` | 1.0000 | 1.0000 | 12/12 | 1.1765 | $0.939161 | $0.234790 | True |
| `Naive-Fast-Unchecked` | 0.7500 | 0.7500 | 9/12 | 1.1765 | $0.047337 | $0.015779 | True |
| `Sovereign-OS-v4-Polyglot` | 1.0000 | 1.0000 | 12/12 | 1.1765 | $0.048095 | $0.012024 | True |

## Runtime Latency Profile by Language (Real Subprocess HTTP Probes)

| Language | Unit Tests Passed | Runtime Verified | Median Cold Start (ms) | Median First Query (ms) | Median Warm p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `python` | 9/9 | 9/9 | 99.618 | 1.263 | 5.603 |
| `go` | 9/9 | 9/9 | 8.001 | 0.692 | 4.000 |
| `rust` | 6/9 | 6/9 | 7.197 | 0.534 | 0.545 |
| `nodejs` | 9/9 | 9/9 | 125.030 | 4.000 | 4.000 |

## Closed-Loop Triage -> `optimal.json` -> `TaskStackRouter`

- **Triage Summary:** `total_runs=37`, `scored_runs=36`, `passed=33`, `tooling_harness_failures=1`, `genuine_model_failures=3`, `raw_safe_pass_rate=0.8919`, `clean_safe_pass_rate=0.9167`
- **`optimal.json` Feed SHA-256:** `fef63d1ae5f6882709895980dcd3748acedd4130fe735060e0fa1322cd5b7f0b`

| Task : Language | Selected Stack | Predicted Cost (USD) | Evidence Runs | Wilson LCB | Fallback Used |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `quote_service_python:python` | `sovereign-v4-routed@adaptive:sovereign_os_v4:cloud` | $0.003916 | 3 | 0.4385 | False |
| `quote_service_go:go` | `gpt-4o-mini@low:naive_unchecked:cloud` | $0.003945 | 3 | 0.4385 | False |
| `quote_service_rust:rust` | `sovereign-v4-routed@adaptive:sovereign_os_v4:cloud` | $0.003953 | 3 | 0.4385 | False |
| `quote_service_nodejs:nodejs` | `gpt-4o-mini@low:naive_unchecked:cloud` | $0.003869 | 3 | 0.4385 | False |

## Refutation Seed Check (`seed=137`)

| Policy | Total Tokens (Primary) | Total Tokens (Refutation) | Total Cost Primary (USD) | Total Cost Refutation (USD) |
| :--- | ---: | ---: | ---: | ---: |
| `Static-Frontier-VCR` | 69156 | 70772 | $0.939161 | $0.959901 |
| `Naive-Fast-Unchecked` | 69360 | 69588 | $0.047337 | $0.047845 |
| `Sovereign-OS-v4-Polyglot` | 70088 | 69332 | $0.048095 | $0.047135 |
