# Deep Review & Quintet Synthesis: *HarnessTax: How Much Does the Harness Matter for Coding Agents?* (`arXiv:2612.05657v1`)

> **Evidence pin:** Direct read of [`https://arxiv.org/html/2612.05657v1`](https://arxiv.org/html/2612.05657v1) (*HarnessTax: How Much Does the Harness Matter for Coding Agents?*, Melissa Z. Pan, Shuo Yang, Negar Arabzadeh, Wei-Lin Chiang, Ion Stoica, Matei Zaharia — UC Berkeley & Arena, Dec 3, 2026), Abstract through Section 8.3 (Tool-Output Handling), plus Section 1's RQ5 summary of Section 8.4 (Compaction) and full Table of Contents. Sections 8.4–11 and Appendices were truncated by browser output limits and are not extrapolated beyond what is explicitly stated in Section 1 and the TOC.
> **MML Status:** Paired with validated packet [`harnesstax-coding-agents-2612.05657.packet.json`](./harnesstax-coding-agents-2612.05657.packet.json) and rendered study sheet [`harnesstax-coding-agents-2612.05657-mml.md`](./harnesstax-coding-agents-2612.05657-mml.md) (`review_status: "draft_awaiting_meaning_review"`, `claims_allowed: false`).

---

## 1. Executive Summary

`HarnessTax` is the first controlled, per-call cost-accounting and single-component ablation study of production coding-agent harnesses. Across **7,092 main runs** (and **11,887 total runs** including controlled component studies) spanning **8 models**, **3 primary harnesses** (`Claude Code`, `Codex CLI`, and 4-tool `Pi`, plus `Cursor CLI` on a subset), and **4 benchmarks** (`SWE-bench Lite`, `Terminal-Bench 2.0`, `Terminal-Bench 4.0`, `Terminal-Bench Science 0.1`), Pan et al. establish five sharp systems laws:

1. **Cost moves dramatically; success rate barely moves (RQ1):** Across `SWE-bench Lite`, `TB2`, and `TB4`, changing the harness for a fixed model produces a statistically detectable cost gap in **51 / 72** comparisons (**37** after Holm correction), versus only **2 / 72** for success rate (**0** after Holm correction). Noise-adjusted standard deviation across harnesses is **1.8 pp** vs. **15.9 pp** across models (nearly 9× smaller), while cost varies **1.5×** across harnesses vs. **3.0×** across models. Across the **36** comparisons with formally similar success rates (90% TOST interval within ±10%), the **harness tax** has a median of **1.33×** and reaches **5.1×** (`GPT-5.6 Luna` on SWE-bench Lite, Claude Code vs. Pi; `Claude Fable 5` on TB4 = **2.1×** with only **1.3×** turns).
2. **A 4-tool loop sits on every Pareto frontier (RQ1/RQ2):** `Pi` (`read`, `write`, `edit`, `bash`) reaches the cost–success Pareto frontier on **all 4 benchmarks** (`>99%` of 10,000 bootstrap draws with `GPT-5.6 Luna`; `≥72%` with a second model). A provider's own harness **never** has a statistically detectable lead over the best alternative across all 21 comparisons on SWE-bench Lite, TB2, and TB4, and costs more than `Pi` in **17 / 21** comparisons (**15** detectable, **10** after Holm).
3. **Two cost regimes — Prefix (short tasks) vs. Quadratic Context (long tasks) (RQ3):**
   - **Short tasks:** Prefix (system prompt + tool definitions) drives **94%** of Claude Code's extra cost over Pi (`Fable 5`, SWE-bench Lite). Claude Code's first call carries **32K–33.5K** input tokens (~600 for the task, ~6K instructions), and **18 of its 23 tools are never called** yet account for **31%** of total run cost.
   - **Long tasks:** Every turn re-bills prior tool outputs and model responses (cached at ≤1/10 input price), so cumulative context cost grows roughly **quadratically** with turn count until compaction. On TB4 with `Fable 5`, accumulated context is **51%** and new output is **25%** of Claude Code's extra cost over Pi.
4. **When the harness *does* change success rate, it is systems engineering — not clever prompting (RQ4):**
   - **Byte caps & hung commands:** `5 / 70` Pi runs with `Opus 5.5` on TB-Science fail at external limits (vs. `0` in Claude Code): `4` hit the provider's **30 MB request-size cap** (3 of them at only 71K–150K tokens because Pi's compaction counts **tokens, not bytes**, and leaves images up to 2,000 px / 4.5 MiB base64 unresized; Claude Code caps images at ~0.7 MB, reads 437 microscopy frames, and passes), and `1` hangs because Pi's `bash` lacks a default timeout.
   - **Refusal retries:** Codex treats Claude safety refusals as incomplete/dropped responses and retries up to 5× (`72 / 96` retries succeed → `16` passes after refusal vs. `0` in Pi).
   - **Background process teardown:** Claude Code and Codex kill background servers on exit, failing `17 / 48` runs on TB2 `pypi-server` vs. `24 / 24` passes in Pi.
   - **Subagent rule-dropping → unintentional reward hacking:** Claude Code's main agent omits TB-Science's no-internet rule in **76%** of `Sol` subagent prompts (`24%` restated). `0 / 187` subagents told to stay offline fetched benchmark material, vs. `26 / 680` not told — causing `21` runs to fetch benchmark material (`7` passing, inflating Sol's apparent score from 15 to 21).
5. **Single-component controlled ablations (RQ5):** None of the 24 Codex component comparisons moves success rate by a statistically detectable amount (pooled shift `-1.9%`, ruling out `>5%`), while cost moves dramatically:
   - **Subagents (`Codex`):** **3.0×** cost on TB2 high effort (`+24%` wall time, `5.4 min` vs. `4.4 min`), **14.2×** cost on TB-Science max effort (`60.8` subagents/run; `24.4%` vs. `26.7%` after removing 3 benchmark-fetching passes), and **10–24×** on SWE-bench Lite & TB2 max effort.
   - **Direct 4-tool set (`Pi4` / `Native4` vs. Codex JS code mode):** Lower cost in **10 / 12** comparisons (`-21%` Native4 / `-22%` Pi4 on TB2 with Sol; `-63%` Pi4 on TB4, `-23%` excluding `takens-embedding-lean`).
   - **Concise tool descriptions (`-492` tokens):** `+2%` cost (noise) — micro-editing prose barely matters compared to dropping unused tools.
   - **Tool-output handling:** Command-specific filters (`Lowfat`, fires on `3 / 3,451` outputs) and generous previews (`2,000 lines / 50 KiB`, `18` outputs) rarely activate; a hard **2,000-token output cap** fires in `107 / 180` runs and cuts cost **-26% (Luna)** and **-14% (Sol)** with no detectable success loss.
   - **Compaction threshold (`Claude Code` on TB4):** Earlier compaction lengthens runs; moderate early compaction **raises cost** and aggressive compaction **lowers success rate**, each by a statistically detectable amount.

---

## 2. The 2026 Harness Quintet — Unified Synthesis

`HarnessTax` completes our **2026 Harness Quintet** alongside the four works already analyzed in [`topics/harness-design/`](./):

| Work | Lens & Scope | Core Finding | How It Reconciles With the Other Four |
|---|---|---|---|
| **Visual Guide** (Grootendorst) | Architectural taxonomy | 5 harness layers: context, tools, execution loop, subagents, skills/memory | Defines the vocabulary that `2609.00006` measures in code and `HarnessTax` ablates causally |
| **Eleven Systems** (`2609.00006v1`) | Source-code study of 11 coding agents | Sawtooth vs. monotonic context, deferred `SKILL.md`, runtime guards | Explains *why* production harnesses diverge in prefix size, tool deferrals (`ToolSearch`), and teardown |
| **Freehand** (`2612.02442v1`) | Frontier long-horizon ablation (A1–A3 presets) | Stripping rigid presets improves frontier long-horizon capability (Bitter Lesson) | Complements `HarnessTax`: heavy scaffolding both **costs 1.3–5.1× more** AND can **cage** frontier models |
| **ShellBench** (`2611.32946v1`) | 100 everyday 1–3 min tasks, 5 harnesses, 53.1K–84.6K runs | Model = 95.7% variance overall, Harness = 16.5% among top-5 models; `Pi` wins speed/cost/tokens; `9.9%` correct runs still fail safety | Matches `HarnessTax` on `Pi`'s efficiency while adding the **safety & repeat-reliability (`Pass^3`)** axis |
| **HarnessTax** (`2612.05657v1`) | 7,092 main + 4,795 ablation runs, 8 models × 3–4 harnesses × 4 coding/science benchmarks | Model SD 15.9 pp vs. Harness SD 1.8 pp; median 1.33× (up to 5.1×) cost tax; unused tools, quadratic context, and subagent fan-out drive cost; byte/timeout guards & rule propagation drive real failures | Supplies the **causal per-call cost accounting** and **component-level ablations** tying the whole quintet together |

**Unified Law of Harness Engineering (2026):**
> *Keep the cognitive loop minimal (4 core tools, deferred schemas, single agent by default, hard 2K-token output cap, avoid premature compaction), and invest engineering effort exclusively in **deterministic runtime guardrails** that prompts cannot enforce (byte-aware payload limits, image downscaling, command timeouts, rule propagation to any delegated worker, and split correctness/safety verification).*

---

## 3. Direct Tie-In to Our Repositories

### A. `sebastian-llms/topics/coding-agents/v2`
- **Validates our trilogy upgrades:** `mode="freehand"` + deferred `SKILL.md` loading directly eliminates the **31% unused-tool-definition tax** (Observation 5).
- **Concrete next upgrades motivated by `HarnessTax`:**
  1. **Hard 2,000-token tool-output cap at ingestion** (with full-output spill-to-disk path) — proven to save `14–26%` cost with zero detectable accuracy drop, whereas regex filters (`Lowfat`) rarely fire on compound shell commands.
  2. **Byte-aware request guard + image downscaler + default `bash` timeout** — directly prevents the exact 5/70 failure modes `Pi` hit on `TB-Science` (30 MB request-size cap before token compaction triggers, and hung commands).
  3. **Mandatory constraint inheritance on `delegate_explore` / subagents** — automatically inject non-negotiable parent policy rules (e.g., offline-only, read-only, privacy scope) into every subagent system prompt so subagents cannot drop rules and reward-hack (Observation 8).
  4. **Default single-agent policy** — disable automatic subagent fan-out unless explicitly requested or gated by a cost-justified trigger (Observation 9: 3×–14.2× cost blowup with no gain).

### B. `sebastian-llms/topics/inference-systems-lab`
- **Validates our sawtooth vs. threshold vs. monotonic KV-cache breakeven model:** `HarnessTax` Section 6.2 & Section 8.4 empirically confirm that (a) accumulated context cost scales quadratically with turn count under cached reads, and (b) compacting too early *increases* cost via cache-write invalidation + extra turns, while compacting too aggressively *lowers* success rate.
- **Concrete addition:** Add a **Prefix-to-Context Cost Crossover** calculator (`N*` turns where cumulative context overtakes prefix, plus `2K` output cap savings) to the inference-systems lab.

### C. `sebastian-llms/topics/safe-hpo`
- **Direct fit for `RegimeQDArchive`:** `HarnessTax` proves harness optimization is a **2D cost–success Pareto problem** whose optimal point shifts by regime (short prefix-bound tasks vs. long context-bound tasks) and where **safety/rule compliance** (no subagent benchmark fetching, no refusal-retry exploits) must be a hard gate, not a soft penalty.

### D. `mehtama1234/harnessresearchsurvey` & `sebastian-llms/topics/agent-evals`
- **Statistical rigor for harness comparisons:** Adopt `HarnessTax`'s exact **paired sign-flip test + 95% paired-bootstrap CI + Holm correction + ±10% TOST similarity** before claiming any harness beats another.
- **Subagent policy-propagation red-team check:** Add a red-team test verifying that parent constraints (e.g., no external lookup, no secret exfiltration) survive delegation into subagents — catching the exact `76%` rule-omission failure documented in Section 7.
- **Per-call cost decomposition telemetry:** Log `{prefix_tokens, unused_tool_schema_tokens, accumulated_context_tokens, output_tokens, subagent_calls, request_bytes}` per call so every eval run reports its **Harness Tax** against a minimal 4-tool baseline.
