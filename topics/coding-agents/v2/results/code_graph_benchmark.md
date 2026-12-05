# Sovereign Agent OS v5 — Cross-Repo Semantic Code Graph Benchmark

- **Schema Version:** `code_graph_benchmark.v1`
- **Primary Seed:** `42` | **Refutation Seed:** `1337` | **Refutation Distinct:** `True`
- **Index SHA-256:** `723dc40c180f03d49faceafb2db243703136dfd36b2400694a89fcc91abd4d68`
- **Report SHA-256:** `c9dc890cd82b02d6e9ebe28b163ea792588328456cbbc64ac6bed5fcceb11ea7`
- **Repos Indexed:** `core-lib, api-gateway, worker-rs` (51 files, 120 nodes, 140 edges)
- **Languages:** `python, go, typescript, rust`
- **Zero Prefix Bloat Verified:** `True` (`delta_prefix_tokens=0`)
- **Zero SQLite WAL Sidecars:** `True`

## Strategy Comparison (Primary Run, `seed=42`)

| Strategy | Symbol Recall | Cross-Repo Test Precision | Cross-Repo Test Recall | Cross-Repo Test F1 | Mean Context Tokens | Harness Tax Ratio | Token Reduction vs Full Dump |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full-Repo-Dump** | 1.0000 | 0.7500 | 1.0000 | 0.8542 | 10237.00 | 12.3263 | 0.00% |
| **Naive-Grep** | 1.0000 | 0.5000 | 0.2708 | 0.3500 | 7853.75 | 9.4567 | 23.28% |
| **CodeGraph-Budgeted-Slice** | 1.0000 | 1.0000 | 0.9375 | 0.9643 | 1172.00 | 1.4112 | 88.55% |

## Key Headline Deltas

- **Context Token Reduction vs Full-Repo-Dump:** `88.55%`
- **Context Token Reduction vs Naive-Grep:** `85.08%`
- **Harness Tax Reduction vs Full-Repo-Dump:** `88.55%`
- **Harness Tax Reduction vs Naive-Grep:** `85.08%`
- **Cross-Repo Test Discovery Precision:** `1.0000` (vs Naive-Grep `0.5000`, Full-Repo-Dump `0.7500`)

## Per-Query Breakdown

| Query | Target Symbol | Repos Touched | Full-Dump Tokens | Naive-Grep Tokens | CodeGraph Tokens | CodeGraph Symbol Recall | CodeGraph Test Precision |
|---|---|---|---:|---:|---:|---:|---:|
| `q1_compute_risk_score` | `compute_risk_score` | `api-gateway, core-lib, worker-rs` | 10237 | 8554 | 1180 | 1.0000 | 1.0000 |
| `q2_risk_quote` | `RiskQuote` | `api-gateway, core-lib, worker-rs` | 10237 | 8459 | 1193 | 1.0000 | 1.0000 |
| `q3_validate_exposure` | `validate_exposure` | `api-gateway, core-lib, worker-rs` | 10237 | 7136 | 1140 | 1.0000 | 1.0000 |
| `q4_format_audit_receipt` | `format_audit_receipt` | `api-gateway, core-lib, worker-rs` | 10237 | 7266 | 1175 | 1.0000 | 1.0000 |

## Refutation Check (`seed=1337`)

- **Primary Report Digest:** `3a0bbc486cfbfac716295db7af58e49b6de8df9312e46515c03c6019d49cdb71`
- **Refutation Report Digest:** `14c4cf18b73de5c1508479b39ca87dd7f86b51334bad4cb15c36e6f7c9116d8b`
- **Primary Index Digest:** `723dc40c180f03d49faceafb2db243703136dfd36b2400694a89fcc91abd4d68`
- **Refutation Index Digest:** `0cd112654c0be8a438e56e20c265edf243e9f57f75cacf0dcece20e536d052f5`
- **Distinct Outputs Confirmed:** `True`
