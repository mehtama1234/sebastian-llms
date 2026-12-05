# 2-Level Hierarchical Router Benchmark Report

- **Primary seed:** `42` | **Refutation seed:** `137` | **Consistent across seeds:** `True`
- **Scope:** 13 programming languages × 2 tiers (`rest-api-crud`, `brazil-soccer-mcp`) × 3 repeats (`Pass^3_safe`), wall-clock SLA `<= 15.0 min`
- **Report SHA-256:** `6358c925e6645fb5dfba04f95e99f68cb4cac02760af2cfcf898cad157847fe6`

## Primary Results (`seed=42`)

| Architecture | `Pass@1` (Safe) | `Pass^3_safe` | Total Cost (USD) | `$/Pass^3_safe` | Total Wall-Clock (min) | Max Cell (min) | SLA Breaches | Unsafe Runs | Runaway Runs | Thin-Cell Routes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static-Opus` | `0.9103` | `0.8276` | `$108.0651` | `$1.673986` | `435.5` | `24.5` | `2` | `0` | `2` | `0` |
| `Outer-Only-Retort` | `0.9103` | `0.8447` | `$15.7155` | `$0.238515` | `518.5` | `29.4` | `4` | `0` | `1` | `1` |
| `Inner-Only-Sovereign-v2` | `1.0000` | `1.0000` | `$55.7699` | `$0.714998` | `301.1` | `6.7` | `0` | `0` | `0` | `0` |
| `2-Level-Sovereign-Retort` | `1.0000` | `1.0000` | `$16.1494` | `$0.207044` | `435.3` | `11.9` | `0` | `0` | `0` | `0` |

- **`2-Level-Sovereign-Retort` total cost savings vs. `Static-Opus`:** **`85.06%`** (refutation `seed=137`: **`85.17%`**)

## Paired Statistical Tests (`2-Level-Sovereign-Retort` vs. Baselines, `seed=42`)

| Baseline | Mean Cost Diff (USD) | Sign-Flip `p` | Holm Adj. `p` | Cost Significantly Lower? | `Pass^3` ±10pp TOST Equivalent? |
| --- | ---: | ---: | ---: | :---: | :---: |
| `Static-Opus` | `$-1.1784` | `0.000100` | `0.000300` | `True` | `False` |
| `Outer-Only-Retort` | `$0.0056` | `0.773523` | `0.773523` | `False` | `False` |
| `Inner-Only-Sovereign-v2` | `$-0.5080` | `0.000100` | `0.000300` | `True` | `True` |
