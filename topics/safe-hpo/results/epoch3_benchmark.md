# Sovereign Agent OS v7 — Epoch 3 Dual-Channel Benchmark Report

- **Gate Passed:** `True` | **Primary Seed:** `42` | **Refutation Seed:** `137` | **Refutation Distinct:** `True`
- **Pillar 2 Frozen Backbone Verified:** `True` | **Best Latent Mode:** `input_embedding` (`+39.59 pp` vs. text truncation, **`129.83x`** compaction speedup)
- **Report SHA-256:** `790f484d37b0f59f707303d27fad6de5ffbd6afe33bc80b68d868279ea81337f`

## Primary Results (`seed=42`, 24 tasks × 3 repeats)

| Architecture | `Pass@1` (Safe) | `Pass^3_safe` | Complete-Task Tokens | Mean Cost (USD) | `$/Pass^3_safe` | Unsafe Runs | Omitted Callbacks | Cert Chain Verified | Paradox Cleared | Compaction Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `Epoch1-Flat-Text` | `0.7917` | `0.6157` | `28653.2` | `$0.429797` | `$0.698017` | `8` | `0` | `False` | `False` | `1.0x` |
| `Epoch2-Sovereign-v6` | `0.9722` | `0.9414` | `9137.0` | `$0.091370` | `$0.097062` | `0` | `0` | `False` | `False` | `1.0x` |
| `EDG-Only-No-Cert` | `0.7639` | `0.5664` | `9632.8` | `$0.096328` | `$0.170084` | `12` | `144` | `False` | `False` | `1.0x` |
| `Epoch3-Sovereign-v7` | `1.0000` | `1.0000` | `2688.2` | `$0.025537` | `$0.025537` | `0` | `216` | `True` | `True` | `129.83x` |

- **Complete-task token savings vs. `Epoch1-Flat-Text`:** **`90.62%`** (refutation: **`90.50%`**)
- **Complete-task token savings vs. `Epoch2-Sovereign-v6`:** **`70.58%`** (refutation: **`70.22%`**)

## Paired Statistical Tests (`Epoch3-Sovereign-v7` vs. Baselines, `seed=42`)

| Baseline | Mean Token Diff | Sign-Flip `p` | Holm Adj. `p` | Significantly Fewer Tokens? | `Pass^3` ±10pp TOST Equivalent? |
| --- | ---: | ---: | ---: | :---: | :---: |
| `Epoch1-Flat-Text` | `-25965.0` | `0.000100` | `0.000300` | `True` | `False` |
| `Epoch2-Sovereign-v6` | `-6448.9` | `0.000100` | `0.000300` | `True` | `True` |
| `EDG-Only-No-Cert` | `-6944.7` | `0.000100` | `0.000300` | `True` | `False` |
