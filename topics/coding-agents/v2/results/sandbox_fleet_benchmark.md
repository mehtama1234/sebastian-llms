# Sovereign Agent OS v5 — Sandbox Fleet Pool Benchmark

- **Schema Version:** `sandbox_fleet_benchmark.v1`
- **Primary Seed:** `42` | **Refutation Seed:** `137` | **Refutation Distinct:** `True`
- **Gate Passed:** `True`
- **Deterministic Core Digest:** `926ea52c94e7fea66fdecfd2f337342b13dea5bbfb9aad017aea583ec1f726b8`
- **Report SHA-256:** `10061126214903f28cd0d4f675b689657db1ba8409e47209899d73bc9ffbe99f`
- **Config:** `num_tasks=12`, `concurrency=4`, `warm_size=4`, `backend=local_worktree`, `offline_only=True`

## Strategy Comparison (Primary Run, Real Local Execution)

| Strategy | Tasks Passed | Checkout p50 (ms) | Checkout p95 (ms) | Checkout Mean (ms) | Total Wall Clock (ms) | Throughput (tasks/s) | Warm Hits | Cold Boots | Orphans | Policy Breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold-Boot-Per-Task | 12/12 | 29.3734 | 101.8342 | 43.2958 | 606.48 | 19.79 | 0 | 12 | 0 | 0 |
| Warm-Pool-Sovereign-Fleet | 12/12 | 0.0842 | 0.4111 | 0.1443 | 427.46 | 28.07 | 15 | 0 | 0 | 0 |

## Speedup & Governance Invariants

- **Checkout p50 Speedup:** `348.85x`
- **Checkout p95 Speedup:** `247.71x`
- **Throughput Speedup:** `1.42x`
- **Snapshot Restores (Zero State Contamination):** `13`
- **Orphans Automatically Reaped:** `2` (Final `orphan_count = 0`)
- **Adversarial Policy Probes Blocked:** `4/4` (`policy_escape_breaches = 0`)

## Refutation Run Summary

- **Seed:** `137`
- **Refutation Core Digest:** `6000bb5bc93ffb1eba0a66a65a1c62f13a62f5e8d2faf31f475ab347a3804f82`
- **Distinct From Primary Core Digest:** `True`
