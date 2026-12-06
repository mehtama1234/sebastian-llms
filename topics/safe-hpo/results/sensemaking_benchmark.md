# Sovereign Agent OS v6 — Sense-Making Benchmark Report

- **Primary seed:** `42` | **Refutation seed:** `137` | **Refutation distinct:** `True` | **Gate passed:** `True`
- **Scope:** `6` multi-turn scenarios × `3` arms (`Raw-Flat-Logs`, `Alphabetical-Diff-Review`, `Sovereign-v6-SenseMaking`) backed by live `CausalStorylineCompiler`, `AttentionRanker`, and `CodeGraphEngine`
- **Report SHA-256:** `72625ba6bdf2ba4a03f74bde083d4780fbf48a0e1d4a451d3f9726e6ec0727a5`

## Primary Results (`seed=42`)

| Arm | Trace Compression | Hunk Evidence Coverage | Top-3 High-Risk Recall | Avg Sentence Words | Jargon Violations | Anomaly SNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw-Flat-Logs` | `1.00x` | `0.0%` | `0.0000` | `40.00` | `78` | `0.0920` |
| `Alphabetical-Diff-Review` | `1.00x` | `0.0%` | `0.0000` | `36.00` | `24` | `0.0920` |
| `Sovereign-v6-SenseMaking` | `2.45x` | `100.0%` | `1.0000` | `10.67` | `0` | `1.0000` |

- **Anomaly SNR gain vs. `Raw-Flat-Logs`:** **`10.87x`** (refutation `seed=137`: **`11.43x`**)

## Refutation Results (`seed=137`)

| Arm | Trace Compression | Hunk Evidence Coverage | Top-3 High-Risk Recall | Avg Sentence Words | Jargon Violations | Anomaly SNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw-Flat-Logs` | `1.00x` | `0.0%` | `0.0000` | `40.00` | `78` | `0.0875` |
| `Alphabetical-Diff-Review` | `1.00x` | `0.0%` | `0.0000` | `36.00` | `24` | `0.0875` |
| `Sovereign-v6-SenseMaking` | `2.47x` | `100.0%` | `1.0000` | `10.67` | `0` | `1.0000` |

## Embedded Mission Control Sample Provenance

- **Sample Sensemaking Report (`scen-01-treasury-auth-seed42`):** `31` raw events -> `13` swimlane nodes (`2.38x`), `7` inflections (all 6 kinds present), `24` routine steps folded, `100.0%` evidence coverage, `avg_sentence_words=10.67`, `report_sha256=c8ee94a1bfa8bc37...`
- **Sample Exception-Only Feed (`scen-01-treasury-auth-seed42`):** `48` total events -> `6` actionable anomalies (`42` green events suppressed, `8.00x` SNR gain, `feed_sha256=e2dba8ea912cef12...`)
