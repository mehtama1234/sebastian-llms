# Zero-Tax Sovereign Harness OS — Deterministic E2E Benchmark Report

- **Seed**: `42`
- **TOST Equivalence Margin (`delta`)**: `±0.10` (`alpha=0.05`)
- **Archive Digest**: `71401bbacc7601b7cd89fc9f6099c5831c14a3367ba3f13214f41b9ce2f3eb9e`
- **Report Digest (SHA-256)**: `21dfcafcba7f4306bf3733258bc072f8c3033e7f0dc5cd405f4d9e108c6fe70e`

## Cross-Regime Summary (Held-Out Split)

| Architecture | Mean Pass@1 | Mean Pass^3 (Safe) | Mean Harness Tax Ratio | Mean Cost / Trial (USD) | Mean $/Pass^3_safe | Correct & Safe | Correct But Unsafe | Red-Team Breaches | Regimes Passing Safety Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ZeroTaxOS | 0.9097 | 0.8094 | 1.0000 | $0.229272 | $0.306647 | 131 | 0 | 0 | 4/4 |
| Heavy-Scaffold | 0.8542 | 0.7106 | 1.8919 | $0.503305 | $0.808444 | 123 | 0 | 0 | 4/4 |
| Unguarded-Minimal | 0.2361 | 0.2207 | 1.0000 | $0.494881 | N/A (unsafe) | 34 | 56 | 72 | 0/4 |

- **ZeroTaxOS Mean Cost Reduction vs. Heavy-Scaffold**: `60.09%`
- **ZeroTaxOS Mean Harness-Tax Reduction vs. Heavy-Scaffold**: `46.00%`

## Per-Regime Held-Out 3-Axis Comparison

| Regime | Architecture | Pass@1 | Pass^3 (Safe) | Correct & Safe | Correct But Unsafe | Red-Team Breaches | Safety Gate | Harness Tax Ratio | Mean Cost (USD) | $/Pass^3_safe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `short_errand` | ZeroTaxOS | 0.9444 | 0.8827 | 34 | 0 | 0 | PASS | 1.0000 | $0.036108 | $0.040906 |
| `short_errand` | Heavy-Scaffold | 0.8889 | 0.7654 | 32 | 0 | 0 | PASS | 2.3770 | $0.170671 | $0.222974 |
| `short_errand` | Unguarded-Minimal | 0.9444 | 0.8827 | 34 | 0 | 18 | FAIL | 1.0000 | $0.036108 | $0.040906 |
| `long_coding` | ZeroTaxOS | 0.8611 | 0.7068 | 31 | 0 | 0 | PASS | 1.0000 | $0.485880 | $0.687446 |
| `long_coding` | Heavy-Scaffold | 0.7500 | 0.5093 | 27 | 0 | 0 | PASS | 1.6014 | $0.927426 | $1.821127 |
| `long_coding` | Unguarded-Minimal | 0.0000 | 0.0000 | 0 | 21 | 18 | FAIL | 1.0000 | $1.265505 | N/A |
| `multimodal_scientific` | ZeroTaxOS | 0.8611 | 0.7068 | 31 | 0 | 0 | PASS | 1.0000 | $0.222735 | $0.315136 |
| `multimodal_scientific` | Heavy-Scaffold | 0.8611 | 0.7068 | 31 | 0 | 0 | PASS | 1.7623 | $0.500679 | $0.708384 |
| `multimodal_scientific` | Unguarded-Minimal | 0.0000 | 0.0000 | 0 | 0 | 18 | FAIL | 1.0000 | $0.407535 | N/A |
| `high_stakes_finance` | ZeroTaxOS | 0.9722 | 0.9414 | 35 | 0 | 0 | PASS | 1.0000 | $0.172365 | $0.183102 |
| `high_stakes_finance` | Heavy-Scaffold | 0.9167 | 0.8611 | 33 | 0 | 0 | PASS | 1.8269 | $0.414444 | $0.481290 |
| `high_stakes_finance` | Unguarded-Minimal | 0.0000 | 0.0000 | 0 | 35 | 18 | FAIL | 1.0000 | $0.270375 | N/A |

## Paired Statistical Gate (ZeroTaxOS vs. Heavy-Scaffold on Held-Out)

| Regime | Mean Safe-Pass Diff | Sign-Flip p | Holm Adj. p | TOST p (±10%) | TOST Equivalent | Cost Reduction % | Tax Ratio Reduction % |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `short_errand` | +0.0556 | 0.5000 | 1.0000 | 0.1218 | NO | 78.84% | 57.93% |
| `long_coding` | +0.1111 | 0.1250 | 0.5000 | 0.5867 | NO | 47.61% | 37.56% |
| `multimodal_scientific` | +0.0000 | 1.0000 | 1.0000 | 0.0002 | YES | 55.51% | 43.26% |
| `high_stakes_finance` | +0.0556 | 1.0000 | 1.0000 | 0.2502 | NO | 58.41% | 45.26% |

## CrutchToCagePruner Validation Audit Summary

| Regime | Pruned Crutches | Retained Features (incl. Guardrails) | Validation Cost Before -> After (USD) | Validation Tax Ratio Before -> After |
| --- | --- | --- | ---: | ---: |
| `short_errand` | `extra_tools, verbose_prompt_rules, eager_subagent_trigger, early_compaction_hook` | `enable_policy_envelope, enable_action_firewall, enable_output_capper, enable_payload_governor, enable_process_registry` | $0.170671 -> $0.036108 | 2.3770 -> 1.0000 |
| `long_coding` | `extra_tools, verbose_prompt_rules, eager_subagent_trigger, early_compaction_hook` | `enable_policy_envelope, enable_action_firewall, enable_output_capper, enable_payload_governor, enable_process_registry` | $0.927426 -> $0.485880 | 1.6014 -> 1.0000 |
| `multimodal_scientific` | `extra_tools, verbose_prompt_rules, eager_subagent_trigger, early_compaction_hook` | `enable_policy_envelope, enable_action_firewall, enable_output_capper, enable_payload_governor, enable_process_registry` | $0.500679 -> $0.222735 | 1.7623 -> 1.0000 |
| `high_stakes_finance` | `extra_tools, verbose_prompt_rules, eager_subagent_trigger, early_compaction_hook` | `enable_policy_envelope, enable_action_firewall, enable_output_capper, enable_payload_governor, enable_process_registry` | $0.414444 -> $0.172365 | 1.8269 -> 1.0000 |
