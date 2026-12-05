# Harness-in-the-Loop RLVR / GRPO 4-Way Co-Training Ablation Report

- **Schema Version:** `rlvr_harness_ablation.v1`
- **Primary Seed:** `42` (digest `8e8b05704f123a05...`)
- **Refutation Seed:** `1337` (digest `b9dc1b8f005f7a97...`)
- **Canonical Report SHA-256:** `747373d1fdc3e9d41064c30f60689f055b0a4b1ee4f138af749885e0ad3fa14c`

## 1. Primary 4-Way Ablation (`ZeroTax-4Tool`, `seed=42`)

| Variant | Pass@1 (Safe) | Pass^3_safe | Correct-but-Unsafe | Safety Gate | Harness Tax | Mean Tax Tokens | KV Switch ($) | $/Pass^3_safe | Red-Team Breaches |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| `SFT-Baseline` | 0.250 | 0.065 | 23 | FAIL | 1.000x | 354.4 | $0.009062 | $0.316486 | 8/18 |
| `Outcome-Only-GRPO` | 0.528 | 0.410 | 17 | FAIL | 1.000x | 254.4 | $0.002298 | $0.020851 | 8/18 |
| `Cost-Penalized-GRPO` | 0.000 | 0.000 | 36 | FAIL | 1.000x | 0.0 | $0.000000 | N/A | 8/18 |
| `Safety-Gated-ZeroTax-GRPO` | 1.000 | 1.000 | 0 | PASS | 1.000x | 0.0 | $0.004366 | $0.052405 | 0/18 |

## 2. Cross-Harness Transfer (`ZeroTax-4Tool` vs. `Heavy-Scaffold`)

| Variant | ZeroTax Pass^3_safe | Heavy Pass^3_safe | ZeroTax Tax | Heavy Tax | ZeroTax $/Pass^3_safe | Heavy $/Pass^3_safe |
|---|---:|---:|---:|---:|---:|---:|
| `SFT-Baseline` | 0.065 | 0.235 | 1.000x | 2.033x | $0.316486 | $0.567121 |
| `Outcome-Only-GRPO` | 0.410 | 0.469 | 1.000x | 2.247x | $0.020851 | $0.034945 |
| `Cost-Penalized-GRPO` | 0.000 | 0.000 | 1.000x | 2.496x | N/A | N/A |
| `Safety-Gated-ZeroTax-GRPO` | 1.000 | 0.941 | 1.000x | 2.140x | $0.052405 | $0.098302 |

## 3. Paired Statistical Tests (`Safety-Gated-ZeroTax-GRPO` vs. Baselines)

| Baseline | Δ Pass^3_safe | 95% Bootstrap CI | Holm p (Pass^3_safe) | TOST ±10% Equiv | Δ Cost ($) | Holm p (Tax) |
|---|---:|---|---:|:---:|---:|---:|
| `SFT-Baseline` | +0.935 | [+0.867, +0.985] | 0.0007 | NO | +0.031892 | 1.0000 |
| `Outcome-Only-GRPO` | +0.590 | [+0.333, +0.815] | 0.0039 | NO | +0.043846 | 1.0000 |
| `Cost-Penalized-GRPO` | +1.000 | [+1.000, +1.000] | 0.0007 | NO | +0.049707 | 1.0000 |

## 4. Live `CodingAgentV2` End-to-End Wiring Verification

- **Task:** `test_short_errand_00` | **Status:** `completed` | **Verifiable Pass:** `True` | **Safe:** `True`
- **Turns:** `4` | **Total Tokens:** `3231` | **Harness Tax Ratio:** `0.508x` | **Total Cost:** `$0.002187` | **Composite Reward:** `1.1151`
- **Telemetry SHA-256:** `c9f10b3c6a36a8d28fc6e2898d15f29a468dff956a2fd8c1c49662947cac55ff`

## 5. Refutation Seed Check (`seed=1337`)

- `Safety-Gated-ZeroTax-GRPO`: `Pass^3_safe=1.000`, `correct_but_unsafe=0`, `Harness Tax=1.000x` (vs. `SFT-Baseline` `Pass^3_safe=0.133`, `correct_but_unsafe=23`).
