# Deep Technical Review & Synthesis: *Freehand: The Bitter Lesson Comes to Agent Harnesses* (`arXiv:2612.02442v1`)

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` (per [`AGENTS.md`](../../AGENTS.md))  
> **Companion MML 3-Layer + 5-Rung Why-Ladder sheet:** [`freehand-bitter-lesson-2612.02442-mml.md`](freehand-bitter-lesson-2612.02442-mml.md) (validated from [`freehand-bitter-lesson-2612.02442.packet.json`](freehand-bitter-lesson-2612.02442.packet.json))  
> **Primary Source:** Zezi Zeng et al. (MSRA / XJTU), *Freehand: The Bitter Lesson Comes to Agent Harnesses*, [`arXiv:2612.02442v1`](https://arxiv.org/html/2612.02442v1) (Dec 1, 2026) · Code: `https://github.com/microsoft/FreeHand` · `inspection_scope: "selected_sections_read"` (full main body Abstract through Section 7 Conclusion read directly; Appendices A–H truncated in HTML fetch).

---

## 1. Core Thesis: The "Crutch-to-Cage" Reversal

Rich Sutton's **Bitter Lesson** argues that human-engineered priors help early on and are eventually outgrown by general methods. Zeng et al. bring this thesis directly to agent harnesses:

> **Every preset a harness fixes before seeing the task—how to plan (A1), how to act & how long to wait (A2), and what to remember (A3)—pays off only while the errors it prevents outweigh the better in-task adjustments it blocks.**

- On **weaker / lower-tier models**, those presets act as a **crutch** (lifting scores by **+5.1 to +6.7 pp**).
- On **frontier reasoning models**, the sign flips completely: those exact same presets become a **cage**, hurting accuracy while nearly doubling cost and inflating runtime.

**Crucial distinction (explicitly stated in Section 1):** Returning task-solving control to the model does **not** mean removing host safety boundaries. *"What stays with the host are the boundaries around them: permissions, sandboxing, and total budgets limit what an agent may do, not how it should solve the task."*

---

## 2. Nine-Harness Mechanism Audit (Table 1 of `2612.02442v1`)

Before building Freehand, the authors audited production harnesses across **three upfront intervention axes**:
- **A1 (Behavioral Guidance):** Multi-thousand-word workflows, tool-preference rules, and recurring runtime reminders.
- **A2 (Specialized Action/Observation Wrappers):** 4–34 narrow tools, MCP schemas, and hardcoded command timeouts.
- **A3 (Threshold-Driven Context Management):** Append-only history + passive threshold-triggered auto-summarization.

| Harness | Static Prefix | A1: Representative Preset Rules | A2: Default Tools | A3: Context Management |
|---|---:|---|---:|---|
| **Codex CLI** | `~15.1K` tok | Parallel batching, `rg`-first search, targeted test rules | `23` | Auto-summarization at 90% window |
| **Gemini CLI** | `~9.5K` tok | Research → Strategy → Execution lifecycle + loop checker from turn 30 | `16` | Threshold compression + >256 KiB output masking |
| **Claude Code** | `~8.5K` tok | Read-before-edit, tool priority, recurring `<system-reminder>` blocks | `22` | Auto-summarization (`~window - 33K`) + output clearing |
| **DeepSeek Harness** | `~6.5K` tok | Concurrent sub-agents, read-before-edit, reminders after 3/5/8 repeats | `34` | 8,192-char middle pruning + 80% auto-summary (16% tail) |
| **OpenCode** | `~5.2K` tok | Dedicated-tool priority, batch reads, `apply_patch` | `10` | Overflow summary + recent-tail retention |
| **Pi** | `~1.2K` tok | Explicit `read`/`edit`/`write` tool rules | `4` | Auto-summarization at `window - 16,384` |
| **Freehand (Ours)** | **`~0.35K` tok** | **None (~200-word runtime description only)** | **`1` (`bash`)** | **Direct model-side `transcript.json` self-management + 1-line meter** |

---

## 3. Freehand's Architecture: "A Shell, Its Own Memory, and a Meter"

Freehand keeps the standard ReAct observe–reason–act loop, changing only **who makes decisions inside it**:

1. **Descriptive ~200-word prompt (`A1`):** Explains only how the runtime works (*"Nothing else is decided for you. How you approach the task, how you use your context, and so on are all yours to manage."*). Zero workflow checklists, zero runtime reminders. Cuts static prefix tokens by **93–98%** vs. mainstream harnesses.
2. **Single `bash(command, timeout_s?)` primitive (`A2`):** Model chooses its own timeout per command and writes custom probes/scripts/parsers at the natural granularity of the problem. Replying without a tool call cleanly terminates the loop.
3. **Mutable `transcript.json` + One-Line Resource Meter (`A3`):**
   - Active conversation history lives on disk as a mutable JSON file in the **provider's native message schema**.
   - Via `bash`, the model can prune stale logs, condense finished subtasks, checkpoint results to disk, or even **base64-encode cropped screenshots into `transcript.json` as native image blocks** (gaining vision without a vision tool) and prune them once done.
   - After every turn, the harness appends a single-line status footer: **turn index, active context size, cumulative tokens & cost, and elapsed time**—giving feedback without rules.

---

## 4. Empirical Results, Ablations, & Case Studies

### 4.1 Frontier Sweep: 11/11 Settings (Better, Cheaper, and Faster Simultaneously)
Evaluated across **5 domains** (`Terminal-Bench 4` [63 tasks], `Terminal-Bench Science` [70], `Agents' Last Exam` [105], `OSWorld 2.1` [108 GUI tasks], `AutomationBench` [600]) and **3 frontier models** (`GPT-6-astra`, `Claude Opus 5.5`, `Gemini 4 Carbon` on TB4; 191 total rounds):

- **Vs. First-Party Harnesses (Codex, Claude Code, Gemini CLI):** Freehand wins **11/11 settings** in both score and cost: **+5.1 pp mean score** (up to `+7.9 pp` on OSWorld 2.1 Astra, `+7.6 pp` on TB4 Carbon, `+7.0 pp` on TB4 Opus) at **49% lower cost** (`$3.73` vs. `$7.34`; `-30%` to `-74%`). In a controlled same-machine, same-API 5-way lockstep rerun, rivals took **17–62% longer**.
- **10-Setting Frontier Average (`GPT-6-astra` + `Claude Opus 5.5`):**
  - **Freehand:** `63.2%` | `$3.23/task` | `31.7 min`
  - **Pi:** `59.3%` | `$4.49` | `36.5 min`
  - **First-Party:** `58.4%` | `$6.70` | `33.0 min`
  - **DeepSeek Harness:** `57.4%` | `$12.76` | `35.1 min`
  - **OpenCode:** `56.8%` | `$5.16` | `32.0 min`
- **GUI without GUI tools (`OSWorld 2.1`):** Freehand beats GUI-equipped Codex and Claude Code on both Astra (`76.2%`, `$3.96`, `12.0 min` vs. Codex `68.3%`, `$14.94`, `23.2 min`) and Opus (`80.1%`, `$2.09`, `15.5 min` vs. Claude Code `74.9%`, `$7.49`, `28.2 min`).

### 4.2 Controlled Ablations (Isolating What Actually Drives Gains)
Inside the identical Freehand loop on `GPT-6-astra`:
1. **Removing Context Self-Management (`w/o Self-Management`, replacing with 90% threshold compaction):** Accuracy is statistically unchanged (`ALE`: `67.7%` vs. `67.5%`; `TB4`: `56.8%` vs. `57.1%`), but cost rises **+19%** on ALE (`$2.28` vs. `$1.92`, input tokens `+56%`) and **+7%** on TB4 (`$3.35` vs. `$3.12`, input tokens `+41%`). On multi-hour `TB-Science` (Opus), self-management cuts cumulative input from `24.54M` → `8.92M` (`-64%`).
2. **Restoring First-Party Prompt + Tools (`+Codex Prompt+Tools`):** Drops accuracy by **-3.8 pp** on ALE (`67.5%` → `63.7%`) at **+68% cost** (`$1.92` → `$3.23`), and **-2.5 pp** on TB4 (`57.1%` → `54.6%`) at **+53% cost** (`$3.12` → `$4.78`). **Conclusion:** Removing prescriptive prompts and specialized tools drives *both* the accuracy gain and the bulk of cost savings; self-managed memory adds further long-horizon cost savings.
3. **Bash-Only Is Not Enough (`mini-swe-agent` v2.4.6):** Exposes only `bash`, yet trails Freehand on TB4 by **-3.5 pp** (`53.7%` vs. `57.1%`) at **+35% cost** (`$4.21` vs. `$3.12`) and nearly 2× cross-round SD (`±5.5` vs. `±3.0`) because of its hardcoded 30s timeout and 6-step SWE checklist.

### 4.3 Direct Proof of Crutch-to-Cage Reversal (Terminal-Bench 4, 5 Rounds)
| Model Tier | Model | First-Party Harness | Freehand | Delta (Freehand − 1P) | Regime |
|---|---|---:|---:|---:|---|
| Lower-tier | GPT-6 Sol | `34.9%` (Codex) | `29.2%` | **`-5.7 pp`** | **Crutch** (presets help) |
| Lower-tier | Claude Sonnet 5.5 | `41.6%` (Claude Code) | `34.9%` | **`-6.7 pp`** | **Crutch** (presets help) |
| Lower-tier | DeepSeek V4.1 Flash | `28.9%` (DeepSeek) | `23.8%` | **`-5.1 pp`** | **Crutch** (presets help) |
| Frontier | GPT-6-astra | `54.6%` (Codex) | `57.1%` | **`+2.5 pp`** | **Cage** (presets hurt) |
| Frontier | Claude Opus 5.5 | `54.9%` (Claude Code) | `61.9%` | **`+7.0 pp`** | **Cage** (presets hurt) |
| Frontier | Gemini 4 Carbon | `49.5%` (Gemini CLI) | `57.1%` | **`+7.6 pp`** | **Cage** (presets hurt) |

### 4.4 Four Concrete Failure Mechanisms Exposed by Trajectories
1. **Tool-space anchoring (`OSWorld Task 065` & `ALE sec_10k`):** 20+ GUI tools pull Codex into 430 click/screenshot turns (`$57.45`, fail) vs. Freehand's batched `pyautogui` script (`$9.95`, pass). OpenCode's `read` tool loads a 78-page SEC 10-K PDF into context on Turn 3 (`9.09M` input tokens, `$13.09`) vs. Freehand running `pdftotext | grep` on disk (`1.16M` tokens, `$2.66`, same score).
2. **Fixed-timeout polling blowup (`TB4 ctr-optimization`):** `mini-swe-agent`'s 30s cutoff interrupts 60% of TB4 tasks, turning one long job into **334 polling calls** (`403` calls, `$70.77`) vs. Freehand setting a 24-minute `timeout_s` (`42` calls, `$2.28` — 12× cheaper 5-round mean).
3. **Sawtooth subtask resets vs. monotonic climb (`TB-Science microarch-modeling`):** Freehand executes 6 subtask-boundary resets capping peak context 5× lower (`48.7K` vs. Codex's `241.6K`), cutting cost `-66%` (`$8.60` vs. `$25.13`).
4. **Heavy prompts causing benign-task false refusals (`ALE zdock`):** Swapping *only* Codex's system prompt into Freehand (zero biosecurity clauses!) flips a benign protein-docking task from **10/10 passes** to **10/10 Turn-1 refusals**.

---

## 5. Broader Research Context: Microsoft's `AgentOpt` 4-Paper Ecosystem & Late-2026 Frontier

`Freehand` (`2612.02442`) is one pillar of Microsoft Research's **4-part `AgentOpt` series** (Dec 2026), which maps almost **1-to-1** onto the architecture we just built in `Safe-HPO`:

| `AgentOpt` Pillar | What It Optimizes | Key Mechanism | Direct Counterpart in Our Repos |
|---|---|---|---|
| **`Freehand`** (`2612.02442`) | **Runtime Harness** | Strip A1–A3 presets for frontier models (`bash(command, timeout_s?)` + `transcript.json` + meter); keep host boundaries | `coding-agents/v2` + `inference-systems-lab` + `harnessresearchsurvey` host boundaries |
| **`EvalOpt`** (`2612.02431`) | **Evaluators** | Disagreement-based preference mining + depth-first evaluator evolution from human feedback (`69.6%` held-out accuracy across 19 domains, `+8.0 pp` over seed, `+5.5 pp` over GEPA) | `safe_hpo/verifier_repair.py` (HASE divergence-driven local verifier repair) + `agent_evals/calibration.py` |
| **`SkillOpt`** (2026) | **Skills (External Text State)** | Scored minibatches → structured add/delete/replace skill edits → accept *only* when validation improves | `safe_hpo/skill_distiller.py` (`GatedSkillBank` with continual non-regression & safety gates) |
| **`EnvOpt`** (2026) | **Training Environments** | Behavioral map of dev failures → synthesize targeted RL environments → online RL policy updates | `safe_hpo/policy_step.py` (GRPO/DAPO P-step with hard-task curriculum mining) |

**How Freehand resolves the apparent tension with `Visual Guide to Agent Harnesses` (Grootendorst) & `Self-HPO` (`2610.22791`):**
- **Grootendorst's Visual Guide** catalogues *current production crutches & UX ergonomics* (`Pi`, `OpenCode`, `Hermes`, `OpenClaw`). Notice that Freehand directly benchmarks and beats `Pi` (`63.2%` vs. `59.3%`), `OpenCode` (`56.8%`), and `DeepSeek Harness` (`57.4%`) on frontier models—while Grootendorst's **Code Mode (CodeAct)** and **Plan Mode** permission lock point in the exact same minimalist direction!
- **`Self-HPO` (`2610.22791`) & `HASE` (`2607.03935`)** evaluate mid-sized open-weight models (`Qwen3-8B`, `Qwen3.5-35B-A3B`)—right in the **crutch / crossover zone**, where structured harness evolution *does* deliver large gains! Meanwhile, Freehand cites Zhao et al. showing that **evolving heavy benchmark-specific presets** causes cross-task degradation (which is *exactly* why our `Safe-HPO` enforces continual non-regression gating across task families!).

---

## 6. Critical Audit of `Freehand` (What It Does *Not* Solve)

To use Freehand wisely in production or interviews, four real limitations matter:
1. **Enterprise Governance & Irreversible Side Effects:** Isolated benchmark containers have no live ERP/payment endpoints, human approval workflows, segregation-of-duties, or multi-tenant privacy boundaries. In regulated finance or multi-channel assistants, host-side boundaries (`harnessresearchsurvey`'s `ProposalModeRuntime`, `KillSwitch`, `ControlledSandboxAdapter`; `coding-agents/v2`'s `Plan Mode` & `SessionPrivacyGateway`) are **non-negotiable**.
2. **Radix KV-Cache Prefix Invalidation Tradeoff:** Editing `transcript.json` rewrites earlier turns and **invalidates the KV-cache prefix** from the edited point onward. Freehand shows that on multi-hour tasks (`TB-Science`), a 5× peak-context drop easily beats a handful of prefix rebuilds—but on latency-sensitive, high-QPS serving clusters, *frequent* mid-history edits could thrash SGLang/vLLM Radix caches unless gated by a cost-curve model (exactly what our `inference-systems-lab` measures!).
3. **Security Perimeter Shift:** Collapsing 22 typed tools into `bash(command, timeout_s?)` eliminates tool-wrapper friction *only* by shifting 100% of security enforcement to the OS/microVM/network sandbox (Firecracker/gVisor + egress policy + secretless runtime).
4. **Model-Tier Dependency:** Freehand loses by **5.1–6.7 pp** on lower-tier models (`Sol`, `Sonnet 5.5`, `DeepSeek V4.1 Flash`). Any real platform serving mixed model tiers (routing cheap/fast models for simple tasks and frontier models for hard tasks) needs **tier-aware harness adaptation**, not a single hardcoded minimalist or maximalist preset.

---

## 7. Direct Tie-In & Actionable Blueprint for Our Repositories

`Freehand` unlocks **4 concrete, high-signal upgrades** across `sebastian-llms` and `harnessresearchsurvey`:

1. **Add `FreehandMode` to `coding-agents/v2`** (`mode="freehand"` alongside `"build"` and `"plan"`):
   - Expose a single `bash(command, timeout_s?)` primitive (bounded by host `max_timeout_s` + `SubprocessSandbox`/`DockerSandbox` + destructive-command guard), a mutable `transcript.json` inside the session workspace, a ~200-word descriptive prompt, and a 1-line resource meter footer (`turn | ctx_tokens | cum_tokens | est_cost | elapsed_s`).
   - Keep host-level `SessionPrivacyGateway` and sandbox boundaries strictly outside the model's edit surface.
2. **Model Sawtooth `transcript.json` Edits in `inference-systems-lab`:**
   - Extend `RadixKVCache` benchmarks to compare **3 regimes** on long-horizon coding traces: (a) monotonic append-only (high prefix hit rate, quadratic cumulative input tokens), (b) threshold auto-compaction at 80–90%, and (c) **Freehand sawtooth subtask-boundary resets** (periodic prefix miss vs. 5× lower peak context)—quantifying the exact breakeven horizon!
3. **Add `harness_regime` (`crutch_structured` vs. `freehand_minimal`) as an Evolvable Axis in `Safe-HPO`:**
   - Directly test the **Crutch-to-Cage Reversal** inside `Safe-HPO`'s Gated QD Archive (`(task_family, model_tier, cost_tier)` niches): verify that `Safe-HPO` automatically selects structured crutches for weaker/micro policies and transitions to `freehand_minimal` as policy capability improves via P-step GRPO/DAPO!
4. **Strengthen `harnessresearchsurvey` Thesis:**
   - `Freehand` validates the exact architectural split already built into `benchmarks/finance_harness/`: **separate host-enforced invariants** (cannot be overridden by the model: `ProposalModeRuntime`, `KillSwitch`, `ControlledSandboxAdapter`, `SealedHeldOutVault`) from **model-side task strategy** (which should shrink as frontier reasoning models improve).
