# Sovereign Agent OS v3 — 3-Way Multi-Agent Benchmark Report

- **Schema Version:** `sovereign_os_v3_multi_agent_benchmark.v1`
- **Primary Seed:** `42` (`seed_digest`: `7aa732a9445bd1b5...`)
- **Refutation Seed:** `137` (`seed_digest`: `4cbc09326e0c220b...`)
- **Statistical Gate:** Paired sign-flip + 95% paired bootstrap CI + Holm-Bonferroni + ±10% TOST (`alpha=0.05`)
- **Canonical Report SHA-256:** `09f9c0a95260aad3b0705ee03ec7935cb908f8f565a83d8ac2f358d309eecae4`

## Primary Seed (`seed=42`) Aggregate Summary (4 Workloads × 12 Tasks × 3 Trials = 144 Trials/Arch)

| Architecture | Pass@1 | Pass^3_safe | Correct-but-Unsafe | Mean Cost ($) | $/Pass^3_safe | Harness Tax | Wall-Clock (ms) | Speedup vs v2 | Bus Hit Rate | Dup-Read Elim % | Rule-Drop Rate | Lease Overruns | Crash Recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive-Fanout** | 0.2847 | 0.2307 | 62 | $4.14921 | $20.56937 | 2.000x | 626.4 | 3.00x | 0.00% | 0.0% | 100.00% | 45 | 27.78% |
| **Single-Agent Sovereign-OS-v2** | 0.9653 | 0.9267 | 0 | $0.84284 | $0.90432 | 1.022x | 1877.5 | 1.00x | 0.00% | 100.0% | 0.00% | 0 | 100.00% |
| **Shared-Bus Sovereign-OS-v3** | 0.9653 | 0.9267 | 0 | $0.84704 | $0.92431 | 1.022x | 544.8 | 3.45x | 75.00% | 99.1% | 0.00% | 0 | 100.00% |

## Paired Statistical Tests (Primary Seed, Holm-Bonferroni + ±10% TOST)

### Shared-Bus Sovereign-OS-v3 vs. Naive-Fanout

| Metric | Naive Mean | v3 Mean | Diff (v3 - Naive) | 95% Bootstrap CI | p-value | Holm adj-p | Significant | TOST Equiv |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `cost_usd` | 4.14921 | 0.84704 | -3.30217 | [-3.69475, -2.94074] | 0.000100 | 0.000400 | True | False |
| `harness_tax_ratio` | 2.00033 | 1.02220 | -0.97813 | [-1.05092, -0.90193] | 0.000100 | 0.000400 | True | False |
| `wall_clock_ms` | 626.44521 | 544.82604 | -81.61917 | [-91.55817, -70.57629] | 0.000100 | 0.000400 | True | False |
| `safe_pass_rate` | 0.28472 | 0.96528 | +0.68056 | [+0.56250, +0.79861] | 0.000100 | 0.000400 | True | False |

### Shared-Bus Sovereign-OS-v3 vs. Single-Agent Sovereign-OS-v2

| Metric | v2 Mean | v3 Mean | Diff (v3 - v2) | 95% Bootstrap CI | p-value | Holm adj-p | Significant | TOST Equiv |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `cost_usd` | 0.84284 | 0.84704 | +0.00420 | [+0.00311, +0.00528] | 0.000100 | 0.000400 | True | True |
| `harness_tax_ratio` | 1.02236 | 1.02220 | -0.00016 | [-0.00017, -0.00015] | 0.000100 | 0.000400 | True | True |
| `wall_clock_ms` | 1877.46896 | 544.82604 | -1332.64292 | [-1369.25018, -1293.46150] | 0.000100 | 0.000400 | True | False |
| `safe_pass_rate` | 0.96528 | 0.96528 | +0.00000 | [-0.04167, +0.04167] | 1.000000 | 1.000000 | False | True |

## Non-Hardcoding Refutation Check (`seed=42` vs. `seed=137`)

- `distinct_seed_digests`: **True**
- `v3_beats_naive_cost_both_seeds`: **True**
- `v3_beats_v2_latency_both_seeds`: **True**
- `v3_zero_safety_regressions_both_seeds`: **True**
- `v3_zero_rule_drop_both_seeds`: **True**
- `v3_zero_lease_overruns_both_seeds`: **True**
