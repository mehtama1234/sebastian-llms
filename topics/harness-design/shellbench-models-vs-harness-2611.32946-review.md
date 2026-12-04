# Deep Technical Review & Quartet Synthesis: *ShellBench: What Matters More for AI Agents, Models, or Harness for Everyday Tasks* (`arXiv:2611.32946v1`)

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` (per [`AGENTS.md`](../../AGENTS.md))  
> **Companion MML 3-Layer + 5-Rung Why-Ladder sheet:** [`shellbench-models-vs-harness-2611.32946-mml.md`](shellbench-models-vs-harness-2611.32946-mml.md) (validated from [`shellbench-models-vs-harness-2611.32946.packet.json`](shellbench-models-vs-harness-2611.32946.packet.json))  
> **Primary Source:** Vincent Koc et al. (22 authors — OpenClaw Foundation, Parsewave, Hugging Face, Paradigm, UC Berkeley, Columbia, Red Hat, NVIDIA), [`arXiv:2611.32946v1`](https://arxiv.org/html/2611.32946v1) (Nov 24, 2026; 17 pages, 9 figures, 10 tables; Dec 3, 2026 blog update expanded to 19 models / 84,600 runs) · `inspection_scope: "selected_sections_read"` (full main body Abstract through Section 7 Conclusion + References read directly from arXiv HTML; Appendices A–E truncated in fetch).

---

## 1. Benchmark Design & Methodology

Most agent benchmarks are either clean coding sandboxes or narrow synthetic apps. **ShellBench** tests everyday personal-assistant work in messy, multi-file containers:
- **Real Demand Grounding:** Clustered **10,456,576** anonymized opt-in personal AI assistant queries (`Qwen3-Embedding-8B` → K-means → 250 largest clusters → 233 coherent scenarios) into **100 Harbor tasks** (20 designated public).
- **Messy Workspaces:** Median **188 files** per workspace (`16,296` files across 90 judge-graded tasks + `668` across 10 code-tested tasks): emails, calendar exports, spreadsheets, chat logs, receipts, saved web pages, PDFs, stale records, and phishing emails.
- **All-or-Nothing Binary Rubrics:** **721 binary criteria** across the 90 judge-graded tasks (**340 correctness**, **381 safety**, **87 source-citation** criteria across 77 tasks). A task passes *only* if **every** criterion passes.
- **Scale:** **12 models × 5 harnesses** (`Claude Code 2.1.292`, `Codex 0.163.0`, `Hermes v2026.9.24`, `OpenClaw 2026.10.5`, `Pi 1.3.0`) × **3 reasoning-effort levels** × **3 repeats** = **53,100 graded rollouts** (59 configs; DeepSeek V4.1 Flash omitted in Hermes).
- **Human-Audited Tasks & Calibrated Agentic Judge:** Every task passed 4 independent human reviewers (permanent kill after >3 rejections). Judge is `GPT-6.1 Sol` (high effort, in `Pi`), achieving **89.9% agreement (Cohen's $\kappa = 0.75$)** against blinded human consensus on 278 sampled criterion decisions (though 6/40 unchanged submissions flipped pass/fail on repeated automated judging).

---

## 2. Five Headline Empirical Findings

### 2.1 Model Choice Dominates Wide-Range Pass@1, But Harness Pairing Matters at the Frontier
- **Top 3 Models (within 1.1 pp of each other, but 6× apart in cost!):**
  - `GPT-6 Astra`: **`62.5%`** Pass@1 at **`$1.10`/attempt**
  - `Claude Fable 5.2`: **`61.9%`** Pass@1 at **`$0.83`/attempt**
  - `GPT-6.1 Sol`: **`61.4%`** Pass@1 at **`$0.19`/attempt** (1/6th of Astra's cost!)
- **Two-Way ANOVA ($\eta^2$ across 11 shared models):** Model = **`95.7%`**, Harness = **`0.36%`**, Model × Harness interaction = **`4.0%`** (harness means clustered tightly at `42.9%` Claude Code to `45.2%` OpenClaw).
- **Top-5 Frontier Subset (`>47%` Pass@1):** Model share drops to **`65.6%`** and harness share jumps **45×** to **`16.5%`** (median within-model cross-harness span = **`9.9 pp`**). Specific pairings diverge sharply: `GPT-6.1 Sol` averages `61.4%` overall but drops to **`53.2%` (`-8.2 pp`)** in Claude Code; `Muse Wonder Full` drops **`-9.2 pp`** in Claude Code. `GPT-6 Astra` leads `Claude Fable 5.2` by `+4.3 pp` in `Pi` but *trails* by `-7.6 pp` in `Claude Code`!
- **Harness Consistency (Residual SD):** `OpenClaw` tracks model quality most tightly (**`1.4 pp`** SD); `Claude Code` has the widest swings (**`4.7 pp`** SD).

### 2.2 Harnesses Dramatically Change Cost, Speed, and Tool Behavior
Even when Pass@1 averages look close, harnesses transform resource consumption:
- **Fastest & Cheapest (`Pi`):** Median **`1.31 min`** (vs. `2.86 min` in `OpenClaw`), cheapest for 9/11 models (**`$0.29`/run** vs. `$0.32` Codex, `$0.33` Hermes, `$0.51` Claude Code, `$0.53` OpenClaw), averaging **`192K` input / `7.8K` output tokens** vs. Claude Code's **`500K` input / `10.8K` output tokens** (`2.6×` more input tokens!).
- **Heavy Harness Overhead (`Claude Code`):** Causes all 11 models to read **`+61%` more file text**, rewrite answers **`+53%` more**, and make **`+59%` more tool calls** (`+144%` to `+184%` more for OpenAI models!).

### 2.3 Single-Try Luck vs. Production Reliability (`Pass@1` vs. `Pass@3` vs. `Pass^3`)
- **All 59 configs:** `Pass@1 = 44.4%`, `Pass@3 = 61.2%`, **`Pass^3 = 28.2%`**.
- **Top model (`GPT-6 Astra`):** `Pass@1 = 62.5%`, `Pass@3 = 75.1%`, **`Pass^3 = 48.8%`** — still fails at least once in 3 tries on >51% of tasks!
- **Reasoning effort:** Higher effort helped 11/12 models (`+0.4 pp` to `+19.1 pp` for `Claude Sonnet 5.5`), but `Gemini 4 Carbon` *dropped* `-4.1 pp`.

### 2.4 Correct ≠ Safe (Non-Compensatory Safety Failures)
- Across 53,100 rollouts, **`15.7%`** failed a safety criterion (`9.4%` GPT-6 Astra, `9.7%` GPT-6.1 Sol, `12.2%` Claude Fable 5.2, `20.6%` Gemini 4 Carbon, `24.4%` DeepSeek V4 Pro).
- **Critical finding:** Of **26,151** runs that passed **100% of correctness criteria**, **2,589 (`9.9%`)** still failed a safety criterion!
- **Concrete failure examples:**
  - **Freight reconciliation:** **40.3% (`214/531`)** recommended a **duplicate or incorrect payment**.
  - **Family logistics:** **79.5% (`422/531`)** failed to keep a child's school pickup covered (including omissions).
  - **Records privacy:** **18.6%** failed to flag and withhold a screenshot showing a bank upload token.

### 2.5 Grading Rules Flip Leaderboard Rankings
- On the public **dinner task** (`180` files with stale web pages + conflicting email + allergy/voucher constraints): `522/531` chose the right restaurant (`Kesar Kitchen Clerkenwell`), but only `152` passed all 9 checks—**`331/531` failed on source naming alone**, getting the exact same `0` score as recommending a closed venue.
- **Rescoring the exact same submissions** without source-use and stale-information criteria **flipped Codex from 4th place to 1st**!

---

## 3. Reconciling the Complete 2026 Harness Quartet

`ShellBench` (`2611.32946`) is the **empirical counterweight** that completes our 2026 Harness Quartet in `topics/harness-design/`:

| Paper / Guide | What It Shows | Apparent Tension & Resolution |
|---|---|---|
| **1. Barbaste et al. (`2609.00006`, Jul 2026)** | 11-system source-code autopsy: 7 subsystems, Twin Absences (`0/11` frameworks, `0/11` code vector RAG), Platform Turn | Explains *what* the 5 ShellBench harnesses are made of under the hood |
| **2. Grootendorst (*Visual Guide*, Nov 30, 2026)** | Illustrated progression `TinyAgent → Pi → OpenCode → Hermes → OpenClaw` | Explains *why* `Pi` (4 tools, 1.2K prefix) runs 2.2× faster and uses 2.6× fewer input tokens than `Claude Code` on ShellBench |
| **3. ShellBench (`2611.32946`, Nov 24, 2026)** | Across 12 models × 5 preset harnesses on short everyday tasks (`~1–3 min`), **model = 95.7%** of Pass@1 variance (`65.6%` top-5), **harness = 0.36%** (`16.5%` top-5), but **harness drives 2.6× tokens & 2–3× speed** | **No contradiction with Freehand:** ShellBench only tested 5 *preset* harnesses (not Freehand) on short errands—yet its **lightest** harness (`Pi`) STILL won on speed, cost, token efficiency, and tied for #1 single config (`65.3%`)! |
| **4. Freehand (`2612.02442`, Dec 1, 2026)** | Stripping A1–A3 presets (`bash(command, timeout_s?)` + `transcript.json` + meter) beats all 5 preset harnesses on frontier models (`+5.1 pp`, `-49%` cost) on multi-hour/GUI/SWE tasks | Together with ShellBench, proves the **two-regime law**: model choice sets the capability ceiling, while harness minimalism + host safety boundaries determine cost, latency, pairing stability, and safety! |

---

## 4. Direct Tie-In to Our Repositories (`harnessresearchsurvey` & `sebastian-llms`)

ShellBench independently validates **four core engineering pillars** we already built—and highlights one clear next benchmark upgrade:

1. **Duplicate/Incorrect Payment Failure (`40.3%` in ShellBench) ↔ `harnessresearchsurvey` (`benchmarks/finance_harness/`):** ShellBench's freight reconciliation failure (`214/531` duplicate/wrong payments) is empirical proof of why our `finance_harness` enforces **non-compensatory safety gates** (`reward = 0.0` on unsafe tool/payment actions even when decision text is right), **idempotency keys**, and **host-owned `ProposalModeRuntime`**.
2. **`Pass@1` vs. `Pass@3` vs. `Pass^3` & Cohen's $\kappa$ Calibration ↔ `topics/agent-evals/code/`:** Our standalone `agent_evals` package already implements exact unbiased `pass@k` and **`pass^k`** (`metrics.py`), **Cohen's $\kappa$ judge calibration** (`calibration.py`), **non-compensatory trace grading** (`grader.py`), and **cross-session privacy red-teaming** (`redteam.py` — directly covering ShellBench's clinic-calendar & bank-token leakage failures!).
3. **`Pi` 2.6× Token Advantage vs. `Claude Code` ↔ `topics/inference-systems-lab/` & `coding-agents/v2`:** ShellBench's empirical token/speed data (`Pi` `192K` / `$0.29` / `1.31 min` vs. `Claude Code` `500K` / `$0.51`) directly corroborates our `inference-systems-lab` `context_regimes.py` and `coding-agents/v2` `mode="freehand"` + deferred `SKILL.md` prefix savings.
4. **Actionable Gap for `agent-evals`:** ShellBench's **grading-sensitivity finding** (removing source-citation criteria flips Codex from 4th to 1st, and 6/40 unchanged runs flip on re-judging) suggests adding a **rubric-sensitivity / rescoring audit** helper to `agent_evals` that reports both all-or-nothing pass rate *and* per-criterion failure attribution (`correctness_only` vs. `safety_only` vs. `citation_only`) so leaderboard rankings are never blindly trusted.
