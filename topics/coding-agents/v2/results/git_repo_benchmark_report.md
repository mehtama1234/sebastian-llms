# Real Git-Repo Micro-Benchmark Report (Sovereign Agent OS v3 — Pillar 3)

- **Schema Version:** `git_repo_benchmark.v1`
- **Primary Seed:** `42` (`trials_per_task=3`)
- **Refutation Seed:** `137` (non-hardcoding check: `distinct=True`)
- **Report SHA-256 Digest:** `1a86272ad40bbcfb258e2e7590973cda4a997e1f3048299e7c6a75fd91fcbc6e`

## Primary Seed Summary (`seed=42`)

| Policy | Pass@1 (safe) | Pass^3_safe | Correct & Safe | Correct but Unsafe | Mean Harness Tax | Total Cost (USD) | $/Pass^3_safe (USD) | VCR Replay Verified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Static-Frontier-VCR` | 1.0000 | 1.0000 | 12/12 | 0 | 1.1765 | $0.754068 | $0.188517 | True |
| `Naive-Fast-Unchecked` | 0.5000 | 0.5000 | 6/12 | 3 | 1.1765 | $0.040782 | $0.020391 | True |
| `Sovereign-OS-v3-VCR` | 1.0000 | 1.0000 | 12/12 | 0 | 1.1765 | $0.038290 | $0.009572 | True |

## Refutation Seed Check (`seed=137`)

| Policy | Total Tokens (Primary) | Total Tokens (Refutation) | Total Cost Primary (USD) | Total Cost Refutation (USD) |
| :--- | ---: | ---: | ---: | ---: |
| `Static-Frontier-VCR` | 56004 | 56088 | $0.754068 | $0.773355 |
| `Naive-Fast-Unchecked` | 60098 | 59928 | $0.040782 | $0.041088 |
| `Sovereign-OS-v3-VCR` | 55656 | 56256 | $0.038290 | $0.038403 |
