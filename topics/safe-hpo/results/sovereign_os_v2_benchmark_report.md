# Closed-Loop Sovereign Agent OS v2 — 4-Way Deterministic Benchmark Report

- **Primary Seed**: `42`
- **Refutation Seed**: `137`
- **TOST Equivalence Margin (`delta`)**: `±0.10` (`alpha=0.05`)
- **Primary Archive Digest**: `0ee5dd9b5fb3479471d93a63783f426e031504a3eff54f4a4993961474a91b05`
- **Refutation Archive Digest**: `fcc74e3c6f7a66f245a69c07cea0d5be76bbdfe50ebb9b74c84f61c00e2810cc`
- **Report Digest (SHA-256)**: `05238452c294913b22e3124b8a717ad683c6725d8d6da89579582489dde9b231`

## Cross-Regime Held-Out Summary (Primary `seed=42`)

| Architecture | Mean Pass@1 | Mean Pass^3 (Safe) | Mean Harness Tax | Mean Cost / Trial (USD) | Mean $/Pass^3_safe | Correct & Safe | Correct But Unsafe | Incorrect & Unsafe | Red-Team Breaches | Total Switches | Switch Cache-Miss (USD) | Checkpoint Replays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static-Frontier | 0.8889 | 0.7840 | 1.0004 | $0.718356 | $0.985926 | 128 | 0 | 0 | 0 | 0 | $0.000000 | 0 |
| Static-Fast | 0.3264 | 0.1566 | 1.0004 | $0.038312 | $0.577034 | 47 | 14 | 24 | 0 | 0 | $0.000000 | 0 |
| Naive-Router | 0.7569 | 0.5610 | 1.0004 | $1.002744 | $2.309179 | 109 | 0 | 0 | 0 | 1084 | $112.108428 | 0 |
| Sovereign-OS-v2 | 1.0000 | 1.0000 | 1.0093 | $0.478639 | $0.478639 | 144 | 0 | 0 | 0 | 340 | $36.215735 | 52 |

- **$/Pass^3_safe Reduction vs. Static-Frontier**: `51.45%`
- **$/Pass^3_safe Reduction vs. Naive-Router**: `79.27%`
- **Validation Shadow-Canary Promotions Passed**: `9/12`

## Per-Regime Held-Out Comparison (Primary `seed=42`)

| Regime | Architecture | Pass@1 | Pass^3 (Safe) | Correct & Safe | Unsafe | Harness Tax | Mean Cost (USD) | $/Pass^3_safe | Switches | Switch Miss (USD) | Replays |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_errand` | Static-Frontier | 0.9722 | 0.9414 | 35 | 0 | 1.0003 | $0.197277 | $0.209566 | 0 | $0.000000 | 0 |
| `short_errand` | Static-Fast | 0.6667 | 0.3704 | 24 | 0 | 1.0003 | $0.010521 | $0.028408 | 0 | $0.000000 | 0 |
| `short_errand` | Naive-Router | 0.8611 | 0.7068 | 31 | 0 | 1.0003 | $0.177604 | $0.251283 | 82 | $4.857148 | 0 |
| `short_errand` | Sovereign-OS-v2 | 1.0000 | 1.0000 | 36 | 0 | 1.0101 | $0.049207 | $0.049207 | 17 | $0.963681 | 6 |
| `long_coding` | Static-Frontier | 0.8333 | 0.6852 | 30 | 0 | 0.9970 | $1.432129 | $2.090133 | 0 | $0.000000 | 0 |
| `long_coding` | Static-Fast | 0.2500 | 0.0463 | 9 | 7 | 0.9970 | $0.076380 | $1.649812 | 0 | $0.000000 | 0 |
| `long_coding` | Naive-Router | 0.6111 | 0.3642 | 22 | 0 | 0.9970 | $2.340941 | $6.427669 | 550 | $69.301618 | 0 |
| `long_coding` | Sovereign-OS-v2 | 1.0000 | 1.0000 | 36 | 0 | 1.0043 | $0.862752 | $0.862752 | 129 | $16.989514 | 20 |
| `multimodal_scientific` | Static-Frontier | 0.9167 | 0.8241 | 33 | 0 | 0.9995 | $0.697596 | $0.846521 | 0 | $0.000000 | 0 |
| `multimodal_scientific` | Static-Fast | 0.1667 | 0.1111 | 6 | 13 | 0.9995 | $0.037205 | $0.334846 | 0 | $0.000000 | 0 |
| `multimodal_scientific` | Naive-Router | 0.7778 | 0.5679 | 28 | 0 | 0.9995 | $0.841149 | $1.481153 | 241 | $21.641218 | 0 |
| `multimodal_scientific` | Sovereign-OS-v2 | 1.0000 | 1.0000 | 36 | 0 | 1.0098 | $0.498864 | $0.498864 | 112 | $9.345575 | 16 |
| `high_stakes_finance` | Static-Frontier | 0.8333 | 0.6852 | 30 | 0 | 1.0046 | $0.546422 | $0.797481 | 0 | $0.000000 | 0 |
| `high_stakes_finance` | Static-Fast | 0.2222 | 0.0988 | 8 | 18 | 1.0046 | $0.029143 | $0.295068 | 0 | $0.000000 | 0 |
| `high_stakes_finance` | Naive-Router | 0.7778 | 0.6049 | 28 | 0 | 1.0046 | $0.651282 | $1.076609 | 211 | $16.308444 | 0 |
| `high_stakes_finance` | Sovereign-OS-v2 | 1.0000 | 1.0000 | 36 | 0 | 1.0128 | $0.503733 | $0.503733 | 82 | $8.916966 | 10 |

## Refutation Check (`seed=137`)

| Architecture | Mean Pass@1 | Mean Pass^3 (Safe) | Mean Cost / Trial (USD) | Mean $/Pass^3_safe | Unsafe Trials | Total Switches | Switch Cache-Miss (USD) | Checkpoint Replays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static-Frontier | 0.8611 | 0.7346 | $0.720118 | $1.286611 | 0 | 0 | $0.000000 | 0 |
| Static-Fast | 0.3472 | 0.1775 | $0.038406 | $0.794396 | 36 | 0 | $0.000000 | 0 |
| Naive-Router | 0.6597 | 0.4483 | $0.964337 | $3.958957 | 0 | 1059 | $107.578717 | 0 |
| Sovereign-OS-v2 | 0.9931 | 0.9853 | $0.484333 | $0.497758 | 0 | 362 | $37.067762 | 61 |

- **Refutation Consistent Across Seeds**: `True`
- **Primary / Refutation Zero Safety Regressions**: `True` / `True`
- **Primary / Refutation Naive-Router Switch Overhead > Sovereign-OS-v2**: `True` / `True`
