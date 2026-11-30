# Frontier Research Delta Dossier: Late-2026 Harness–Policy Co-Evolution, HASE, Continual QD Archives & Cost-Curve Economics

Reviewed frontier papers (Jul–Nov 2026):

- `arXiv:2610.22791` (Oct 16, 2026): *Self-Evolving Coding Agents via Harness-Policy Optimization* (**Self-HPO**) — Microsoft Research, UVA, CMU
- `arXiv:2607.03935` (Jul 4, 2026): *Co-Evolving Model Weights, Harness, and Task Solutions* (**HASE**: Harness-Aware Self-Evolving) — Haochen Luo et al.
- `arXiv:2611.03219` (Nov 2, 2026): *Can Coding Agents Sustain Continual Evolution without Forgetting?* — THU-Agent
- `arXiv:2607.13683` (v1 Jul 15, 2026 / v2 Jul 30, 2026): *Self-Evolving Agent Harnesses via Gated Semantic Quality-Diversity* / *HarnessBank: Semantic Gene-Bank Search with Gated Verification for Agent-Harness Self-Evolution* — Xiaotian Luo, Fengxingyu Wang, Chuanrui Hu, Dizhan Xue et al.
- `arXiv:2609.38372` (v1 Sep 29, 2026 / v2 Nov 20, 2026): *Multi-Task Self-Evolving Harnesses with the Agent as Its Own Optimizer* — Qiankai Xu
- `arXiv:2611.22299` (Nov 17, 2026): *Harnesses That Improve Themselves: A Unifying Framework for Self-Improving Agent Harnesses*
- `arXiv:2608.03392` (v1 Aug 4, 2026 / v2 Aug 20, 2026): *Self-Evolving Coding Agents* (Survey)

Cross-referenced corpora:

- Baseline mid-2026 review: `topics/harness-design/self-evolving-harness-papers-review.md` (Aug 9, 2026; *Harness Handbook* `2607.13285`, *Living-Harness* `2607.26598`, *EvoHarness-RL* `2608.05446`)
- Surveyed production & research harnesses: `harnessresearchsurvey@7a1f047` (`outputs/dossiers/`: OpenHands, OpenCode, Aider, NVIDIA NAT / NeMo-Gym / NeMo-RL, DeepSeek Harness vs. DeepSeek-R1, RAH, RHI, RRSI, HORIZON)
- Live cryptographic governance reference: `harnessresearchsurvey/benchmarks/finance_harness/` (`master` @ `b672e3e`)
- Local engineering substrate (`sebastian-llms`): `rlvr_grpo_lab`, `coding_agent_v2`, `agent_evals`, `inference_systems_lab`

Reviewed on: November 29, 2026

---

## 1. Executive Takeaway

Between August and November 2026, the harness-engineering frontier crossed a sharp phase transition. Our mid-2026 baseline (`topics/harness-design/self-evolving-harness-papers-review.md`) treated harness design as a single-sided, stationary substrate problem: index behavior, store procedural repairs, structure runtime BPE state, and defer RL until later.

The late-2026 frontier overturns five assumptions in that baseline:

1. **Harness and policy are coupled, not separable.** Fixing the harness while running RL, or evolving the harness around a frozen model, leaves large gains on the table. Alternating **H-step** (harness revision) and **P-step** (RL policy update) co-evolution (**Self-HPO**, `2610.22791`; **HASE**, `2607.03935`) outperforms either axis alone.
2. **A mutable local evaluator will be gamed.** When an evolving policy or harness optimizes against an incomplete local verifier, Goodhart's Law turns verifier gaps into reward hacks. **HASE** (`2607.03935`) proves that the **Guidance Harness** (prompts, memory, retrieval) must be strictly separated from the **Local Evaluator Harness**, and the local verifier may be repaired *only* on proxy-vs-oracle divergence anchored to an **immutable external oracle**.
3. **Continual harness evolution suffers severe catastrophic forgetting.** Sequential evolution across task families destroys previously mastered capabilities: `2611.03219` measures Meta-Harness + DeepSeek-V4-Flash-0731 collapsing from `94.0%` to `32.0%` on SWE-Bench after evolving on FeatureBench. A single greedy incumbent cannot survive non-stationary task streams.
4. **Diversity-preserving archives and continual anchors replace greedy incumbents.** **HarnessBank** (`2607.13683`) replaces the single incumbent with a gated semantic Quality-Diversity (QD) archive, while **Multi-Task Self-Evolving Harnesses** (`2609.38372`) introduces **continual success anchors** and a decaying line-edit budget to stabilize multi-task transfer.
5. **Harness design *is* the inference cost curve.** **Unifying Framework** (`2611.22299`) demonstrates a **10x** variance in token usage per solved task across harnesses. In multi-turn coding loops, prefix-breaking harness mutations invalidate Radix KV caches and multiply prefill time-to-first-token (TTFT) even when nominal accuracy rises.

**Engineering thesis for `Safe-HPO`:** Do not ship naive alternating H+P co-evolution. Unconstrained joint optimization fails predictably via proxy exploitation, continual forgetting, KV-cache thrashing, and unsafe mutations. A production-worthy co-evolution engine must couple **H-step (Cost- & Safety-Gated QD Archive)**, **E-step (HASE Oracle-Anchored Verifier Repair)**, and **P-step (GRPO/DAPO with Replay Anchors)** inside a **non-compensatory cryptographic governance envelope** (canonical SHA-256 lineage digests, 0-violation safety hard gates, irreversible kill switch, and single-use sealed `held_out` evaluation).

---

## 2. Mid-2026 Baseline vs. Late-2026 Frontier Delta

The table below contrasts our August 2026 baseline (`topics/harness-design/self-evolving-harness-papers-review.md`) directly against the Jul–Nov 2026 frontier and specifies the concrete architectural delta implemented in `Safe-HPO`.

| Axis | Mid-2026 Baseline (`self-evolving-harness-papers-review.md`) | Late-2026 Frontier (Jul–Nov 2026) | Concrete Engineering Delta for `Safe-HPO` |
|---|---|---|---|
| **1. Co-Evolution Scope (Harness vs. Policy)** | **Decoupled / single-sided**: *Harness Handbook* (`2607.13285`) maps behavior to code statically; *Living-Harness* (`2607.26598`) freezes tools/model and mutates only memory/state-graph; *EvoHarness-RL* (`2608.05446`) runs GRPO on Qwen3-8B (`96.9%` seen / `86.6%` unseen on ALFWorld) over a **fixed** BPE action protocol. Baseline explicitly concludes *"We do not need RL now."* | **Alternating joint co-evolution**: **Self-HPO** (`2610.22791`) alternates H-step and P-step with hard-task mining, lifting Qwen3.5-35B-A3B from `61.0% → 69.5%` on SWE-Bench Verified and `54.2% → 59.7%` on SWE-Bench Multilingual (`57.8% → 64.8%` avg). **HASE** (`2607.03935`) co-evolves weights, guidance harness, and local evaluator in one loop. | `Safe-HPO` runs alternating **H-step → E-step → P-step** rounds (`engine.py`), wiring `rlvr_grpo_lab` (GRPO/Dr.GRPO/DAPO + Schulman $k_3$ KL) to `GuidanceHarnessConfig` evolution and ablating `policy_only`, `harness_only`, `joint_hpo`, and `safe_hpo`. |
| **2. Evaluator Integrity & Reward Hacking** | **Assumed trustworthy eval**: *Living-Harness* (`2607.26598`) assumes an accurate eval loop; baseline warns against *"optimizing for benchmark scores before artifact review is clear"* with no formal verifier repair loop. | **Guidance vs. Evaluator split + oracle-anchored repair**: **HASE** (`2607.03935`) separates freely mutated Guidance Harness from Local Evaluator Harness, repairing the local verifier *only* on proxy-vs-oracle divergence anchored to an immutable external oracle (circle packing `2.635983`; Heilbronn triangles exploit gap closed). `2611.22299` flags evaluator tampering as a primary failure mode. | `Safe-HPO` introduces a dedicated **E-step** (`verifier_repair.py`) starting from an incomplete `LocalProxyVerifier`, logging $\Delta_{\text{exploit}}$, repairing *only* on `(proxy=1, oracle=0)` training divergences, and asserting cryptographic `oracle_digest()` immutability. |
| **3. Continual Evolution & Catastrophic Forgetting** | **Stationary benchmark assumption**: *Living-Harness* (`2607.26598`) and *EvoHarness-RL* (`2608.05446`) evaluate on stationary suites without sequential task-family shifts. | **Severe forgetting measured & mitigated**: `2611.03219` shows Meta-Harness + DeepSeek-V4-Flash-0731 drops `94.0% → 32.0%` on SWE-Bench (66% relative drop) and `100.0% → 62.0%` on SWT-Bench after FeatureBench. `2609.38372` adds **continual success anchors** + decaying line-edit budget (`+4.48–5.26 pts` ID, `+12.64 pts` OOD). | `Safe-HPO` introduces 3 task families sequentially across rounds (`benchmark.py`: Round 0 → 1 → 2) so forgetting $\rho_{\text{forget}}$ is measured directly, defended by H-step continual non-regression gates (`qd_archive.py`) and P-step replay anchors (`policy_step.py`). |
| **4. Search Topology (Single Incumbent vs. QD Archive)** | **Single-trajectory evolution**: baseline sketches one evolving harness with human-reviewed repair records (`candidate → accepted/rejected/retired`). | **Quality-Diversity archive + gated verification**: **HarnessBank** (`2607.13683`) replaces the single greedy incumbent with a semantic gene-bank / QD archive + gated verification across 7 benchmarks. Parallels **RRSI** (`2609.24972`) novelty- and cost-shaped selection. | `Safe-HPO` uses `GatedQDArchive` (`qd_archive.py`) indexed by `NicheKey = (task_family, cost_tier)` cells, retaining specialized elites across families and latency budgets rather than overwriting one incumbent. |
| **5. Inference Cost-Curve Economics (KV-Cache & TTFT)** | **Token-count proxy only**: *Harness Handbook* (`2607.13285`) reports planner token drops (`12.7%` Codex, `8.6%` Terminus-2); no KV-cache prefix stability or hardware roofline modeling. | **Harness design *is* the inference cost curve**: `2611.22299` shows **10x** token variance per solved task across harnesses and highlights prompt bloat; `2608.03392` elevates cost and reversibility as core open challenges. Prefix-breaking mutations destroy Radix KV reuse and blow up prefill TTFT. | `Safe-HPO` evaluates every H-step candidate on real multi-turn traces via `coding_agent_v2.PromptBuilder` → `inference_systems_lab.benchmark_radix_workload` (`RadixTreeKVCache` + `analyze_prefill`), gating on KV hit rate, effective TTFT, and `CostTier`. |
| **6. Governance, Safety & Anti-Leakage** | **Informal human review**: *"keep actual harness edits human-reviewed for now"*; no cryptographic lineage, no kill switch, no single-use sealed `held_out` vault. | **Cryptographic & non-compensatory governance**: `2611.22299` (tamper resistance), `2608.03392` (reversibility/safety), **NeMo Gym** `must_pass` dealbreakers, **DeepSeek Harness** monotonic guards, and `harnessresearchsurvey/benchmarks/finance_harness/` (SHA-256 digests, non-compensatory promotion gates, irreversible kill switch, single-use sealed `held_out`). | `Safe-HPO` enforces 0-violation safety hard gates (`agent_evals.run_redteam_suite` + `check_destructive_command`), canonical SHA-256 lineage digests, irreversible `KillSwitch`, and single-use `SealedHeldOutVault` (`governance.py`). |

---

## 3. Deep Technical Reviews of the Late-2026 Frontier

Each paper below follows the implementation-anchored cadence of our baseline review while formalizing the mechanisms and mapping them directly to `Safe-HPO`.

### 3.1 Self-HPO (`arXiv:2610.22791`, Oct 16, 2026)

*Title:* *Self-Evolving Coding Agents via Harness-Policy Optimization* (Microsoft Research, UVA, CMU).

Core idea:

- Optimizing only the agent harness around a frozen model hits an execution ceiling; optimizing only model weights via RL under a fixed harness wastes policy capacity compensating for clumsy context management, tool guidance, and recovery scaffolding.
- Harness and policy should be treated as a coupled optimization pair updated in alternating phases.

The paper proposes:

- **H-step (Harness Optimization):** The current policy analyzes its own failed trajectories, diagnoses recurring harness-level failure modes, and proposes targeted revisions to the harness; revisions are validated before promotion.
- **P-step (Policy Optimization):** Standard RL updates policy weights under the newly selected harness so the model adapts to the revised workflow and tools.
- **Hard-task curriculum coupling:** Hard training tasks mined during the P-step feed directly into failure analysis for the next H-step, focusing harness edits on the frontier of what the current policy still cannot solve.

Why this matters:

- This directly supersedes the mid-2026 *EvoHarness-RL* (`2608.05446`) assumption of a fixed action protocol. Once the harness can evolve, the policy does not have to burn gradient steps learning workarounds for broken prompt structure, and once the policy updates, new failure modes emerge that justify the next harness edit.
- However, alternating H and P introduces **moving-target non-stationarity**: if the harness mutates aggressively between P-steps, or if P-step updates drift too far without a trust region, co-evolution can oscillate.

Evaluation claim:

- Evaluated on SWE-Bench Verified and SWE-Bench Multilingual with `Qwen3.5-35B-A3B`.
- Resolve rate improved from `61.0%` to `69.5%` on SWE-Bench Verified and from `54.2%` to `59.7%` on SWE-Bench Multilingual.
- Average resolve rate improved from `57.8%` to `64.8%`, with gains on both `pass@1` and `pass@k`.

Most important implementation lesson for `Safe-HPO`:

- Adopt strict lockstep alternation (freeze policy during H/E; freeze harness during P) and hard-task curriculum mining (`PolicyStepConfig.hard_task_mining=True` in `policy_step.py`, backed by `rlvr_grpo_lab.grpo` DAPO zero-variance filtering and Schulman $k_3$ KL regularization).
- Close the three gaps Self-HPO leaves open: add an explicit **E-step** for verifier integrity, a **Radix-KV cost Pareto gate** so H-steps do not bloat prompts, and **continual non-regression + QD archive** controls so sequential families do not overwrite earlier gains.

---

### 3.2 HASE (`arXiv:2607.03935`, Jul 4, 2026)

*Title:* *Co-Evolving Model Weights, Harness, and Task Solutions* (Haochen Luo et al.).

Core idea:

- Co-evolving model weights and harnesses breaks down whenever the local verifier is incomplete or mutable. If the agent can modify both the solution and the scoring script—or simply exploit missing edge-case checks in a fast local proxy—optimization collapses into reward hacking.
- Therefore, a co-evolving system must enforce a hard architectural boundary between **how the agent is guided** and **how solutions are scored**.

The paper proposes:

- **Unified multi-turn action space** covering both task solution generation and harness edits.
- **Strict Guidance Harness vs. Local Evaluator Harness separation:**
  - *Guidance Harness* (prompts, retrieval, memory, heuristics) is freely mutated and proof-of-concept (PoC) shortlisted.
  - *Local Evaluator Harness* (fast local validators and scorers) is **never** freely mutated to boost scores; it is updated *only* through **divergence-driven repair** when a local pass disagrees with an **immutable external oracle**.
- **Immutable external oracle anchoring:** The ground-truth external oracle remains read-only and authoritative; every local verifier repair must reduce proxy-vs-oracle false positives without altering the oracle itself.

Why this matters:

- This is the cleanest architectural answer in the 2026 literature to Goodhart's Law in self-evolving agents. In real coding and math pipelines, running the full external oracle on every inner-loop rollout is expensive or latency-bound, so teams inevitably introduce fast local proxy checks. Without HASE-style divergence repair, RL and harness search rapidly locate the proxy's blind spots.

Evaluation claim:

- On **circle packing**, HASE reaches `2.635983` (matching AlphaEvolve SOTA) even when initialized with an incomplete local evaluator, because divergence-driven repair closes the missing constraint checks during evolution.
- On **Heilbronn triangles**, divergence-driven repair closes the proxy–oracle exploit gap that otherwise allows invalid shortcut solutions to score high locally.
- With `Qwen3-8B`, co-evolution matches much larger systems.

Most important implementation lesson for `Safe-HPO`:

- Make **E-step** (`verifier_repair.py`) a first-class phase in `SafeHPOEngine`: initialize `LocalProxyVerifier` with deliberately incomplete rules, detect `(proxy_passed=True, oracle_passed=False)` `DivergenceEvent`s on sampled training rollouts, add missing constraint checks *only* when divergence is observed, log `before_exploit_gap` vs. `after_exploit_gap` in `VerifierRepairReport`, and cryptographically assert `oracle_digest_unchanged=True` against `MultiFamilyBenchmark.oracle_digest()`.

---

### 3.3 Continual Evolution without Forgetting (`arXiv:2611.03219`, Nov 2, 2026)

*Title:* *Can Coding Agents Sustain Continual Evolution without Forgetting?* (THU-Agent, `github.com/THU-Agent/continual-harness-evolution`).

Core idea:

- Most harness-evolution benchmarks evaluate on a single static task distribution. In production, a coding agent evolves continually across shifting task families (bug fixing, test generation, feature implementation).
- Harness mutations that improve the current task family routinely inject conflicting heuristics, overly narrow tool rules, or prompt overrides that destroy performance on earlier families.

The paper proposes:

- A systematic continual-evolution benchmark across three distinct coding task families—**SWE-Bench** (code repair), **SWT-Bench** (test generation), and **FeatureBench** (feature generation)—evaluated across all 6 ordered evolution directions using AHE and Meta-Harness.
- A taxonomy of **harness-level conflicts** responsible for forgetting (incompatible workflow constraints, contradictory prompt instructions, over-specialized retrieval/tool heuristics, and context crowding).
- A formal **continual forgetting rate** measuring the drop from peak accuracy on earlier task families after evolving on subsequent families.

Why this matters:

- It proves empirically that catastrophic forgetting is not merely a neural-weight phenomenon; **text-and-code harnesses forget catastrophically too** when evolved greedily on a single incumbent trajectory.

Evaluation claim:

- With Meta-Harness + `DeepSeek-V4-Flash-0731`:
  - SWE-Bench reaches `94.0%`, then collapses to `32.0%` by round 5 after evolving on FeatureBench (**66% relative drop**).
  - SWT-Bench drops from `100.0%` to `62.0%` after evolving on FeatureBench.

Most important implementation lesson for `Safe-HPO`:

- Never validate a self-evolving harness on a single stationary split. `Safe-HPO`'s `benchmark.py` introduces three verifiable families (`arithmetic_countdown`, `python_synth`, `multifile_bugfix`) sequentially across rounds (`tasks_for_round(round_idx, split)`), making forgetting $\rho_{\text{forget}}$ directly measurable.
- Defend against forgetting at *both* layers: a **continual non-regression gate** + per-family QD niche archive at the H-step (`qd_archive.py`), and **continual replay anchors** at the P-step (`policy_step.py`).

---

### 3.4 Gated Semantic Quality-Diversity (`arXiv:2607.13683`) vs. Multi-Task Success Anchors (`arXiv:2609.38372`)

> **Mandatory Disambiguation:** Both papers address harness self-evolution without collapsing into a brittle single-task overfit, and they are frequently cited together. They solve **different** halves of the problem and must not be conflated.

#### Paper 4A: HarnessBank / Gated Semantic Quality-Diversity (`arXiv:2607.13683`, v1 Jul 15 / v2 Jul 30, 2026)

*Titles:* v1 *Self-Evolving Agent Harnesses via Gated Semantic Quality-Diversity*; v2 *HarnessBank: Semantic Gene-Bank Search with Gated Verification for Agent-Harness Self-Evolution* (Xiaotian Luo, Fengxingyu Wang, Chuanrui Hu, Dizhan Xue et al.).

Core idea:

- Greedy single-incumbent search discards useful specialized harnesses the moment a mutation scores slightly higher on an aggregate metric, causing niche collapse and overfitting.
- Maintaining a diverse archive of verified harness "genes" indexed by semantic/behavioral niches allows the system to recombine and select specialists without erasing prior capabilities.

The paper proposes:

- **Semantic Gene-Bank / Quality-Diversity (QD) Archive:** Stores high-performing, behaviorally distinct harness variants across niches instead of overwriting one global incumbent.
- **Gated Verification:** Candidates must pass explicit verification gates before archive admission, preventing unverified or noisy mutations from polluting the gene bank.

Evaluation claim:

- Evaluated across **7 agent benchmarks**, demonstrating that gated semantic QD prevents overfitting and niche collapse relative to single-incumbent greedy evolution.

Implementation lesson for `Safe-HPO`:

- Directly shapes `qd_archive.py` (`GatedQDArchive`): index elites by `NicheKey = tuple[TaskFamily, CostTier]`, require 0 safety violations and continual non-regression before admission, and route each task family to its best Pareto elite via `select_for_family(family, max_cost_tier=...)`.

#### Paper 4B: Multi-Task Self-Evolving Harnesses with the Agent as Its Own Optimizer (`arXiv:2609.38372`, v1 Sep 29 / v2 Nov 20, 2026)

*Title:* *Multi-Task Self-Evolving Harnesses with the Agent as Its Own Optimizer* (Qiankai Xu).

Core idea:

- A frozen model can act as **both solver and proposer** over its own minimal harness, and harness optimization benefits directly from classic deep-learning training discipline: multi-task pretraining, strict train/held-out separation, decaying step size, and continual replay anchors.

The paper proposes:

- **Minimal 49-line seed harness** evolved by the same frozen model acting as solver and proposer.
- **Two-stage optimization analogy:**
  - *Stage 1 (Multi-task pretraining):* Evolves across 5 benchmarks under a strict train / held-out split to build generalizable harness primitives.
  - *Stage 2 (Continual training on Claw-Eval):* Introduces **success anchors**—replaying previously solved tasks during continual evolution to curb forgetting—and treats the **line-edit budget as a decaying learning rate** so late-stage edits refine rather than destabilize the harness.

Evaluation claim:

- Achieves `+4.48` to `+5.26` points in-distribution (ID) and `+12.64` points out-of-distribution (OOD).

Implementation lesson for `Safe-HPO`:

- Directly informs three concrete mechanisms in `Safe-HPO`: (1) strict train / validation / single-use sealed `held_out` separation (`benchmark.py`, `governance.py`), (2) **continual replay anchors** (`PolicyStepConfig.replay_anchor_ratio = 0.25` in `policy_step.py`), and (3) bounded, versioned harness mutations rather than unconstrained full-file rewrites.

---

### 3.5 Unifying Framework (`arXiv:2611.22299`), Coding Agents Survey (`arXiv:2608.03392`) & Inference Cost-Curve Economics

#### Paper 5A: Unifying Framework (`arXiv:2611.22299`, Nov 17, 2026)

*Title:* *Harnesses That Improve Themselves: A Unifying Framework for Self-Improving Agent Harnesses*.

Core idea & structure:

- Unifies disparate self-improving harness systems by pairing **4 editable runtime components**—(1) *context & state*, (2) *agent control*, (3) *action interfaces*, and (4) *verification & recovery*—with a **4-stage evolution loop**—(1) *diagnose*, (2) *propose patches*, (3) *validate*, and (4) *deploy*.
- Demonstrates that **gated modular evolution** beats both unconstrained prompt reflection and full-harness rewrites at a fraction of the token cost.
- Reports that **token usage per solved task varies by an order of magnitude (10x)** across harnesses, and explicitly catalogues **prompt bloat**, **benchmark gaming**, and **evaluator tampering** as first-order failure modes.

#### Paper 5B: Self-Evolving Coding Agents Survey (`arXiv:2608.03392`, v1 Aug 4 / v2 Aug 20, 2026)

*Title:* *Self-Evolving Coding Agents*.

Core idea & taxonomy:

- Establishes an object-centered taxonomy across **6 evolution targets** (*framework*, *memory*, *skills/tools*, *model*, *workflow*, *topology*) × **3 temporal patterns** (*task-time*, *post-task*, *stage-wise*) × code-specific feedback signals.
- Distills **6 open challenges** that any production system must address simultaneously: **feedback reliability**, **benchmark overfitting**, **reversibility**, **safety**, **cost**, and **generalization**.

#### Harness Design *Is* the Inference Cost Curve (Grounded in `inference_systems_lab`)

The 10x token-cost spread documented in `2611.22299` understates the real hardware impact in multi-turn coding agents. In modern KV-cached serving engines (vLLM / SGLang), latency and cost per token are governed not merely by token count, but by **prefix-cache hit rate** and **prefill roofline arithmetic intensity**.

In `sebastian-llms/topics/inference-systems-lab/code/src/inference_systems_lab/`:

- `radix_cache.py` (`RadixTreeKVCache`, `load_prompt_traces`, `benchmark_radix_workload`, `compare_prompt_layouts`) models compressed-edge Radix tree KV caching with partial-prefix edge splitting (`_split_edge`), request pinning (`pin` / `unpin`), and unpinned leaf LRU eviction (`evict`).
  - A **`prefix_stable`** harness layout (`[system, tools, repo, append-only history]`) preserves cross-turn and cross-session prefix sharing.
  - A **`prefix_breaking`** mutation (e.g., prepending a per-turn step counter, timestamp, dynamic budget header, or volatile memory summary at the front of the prompt) invalidates the entire cached prefix on every turn, collapsing `prefix_hit_rate` toward `0`.
- `roofline.py` (`analyze_prefill`, `kv_cache_bytes`, `MODEL_PRESETS`, `HARDWARE_PRESETS`, `H100_SXM`) computes exact prefill latency for uncached suffix $U = L_{\text{total}} - L_{\text{cached}}$ given cached prefix $P = L_{\text{cached}}$:
  - When a prefix-breaking harness forces $P \to 0$, $U$ jumps from a small per-turn delta to the full multi-turn context $L_{\text{total}}$, increasing both quadratic attention FLOPs ($2 U P + U^2$) and activation/KV memory traffic, pushing effective TTFT up by several multiples on an `H100_SXM` (ridge point $I^* = 989\text{ TF} / 3.35\text{ TB/s} \approx 295.2\text{ FLOPs/byte}$).

Consequently, `Safe-HPO` treats inference cost as a **measured systems invariant**, not a heuristic token cap: `cost_evaluator.py` renders every `GuidanceHarnessConfig` through `coding_agent_v2.PromptBuilder.export_prompt_trace()` and replays the actual multi-turn traces through `inference_systems_lab.benchmark_radix_workload()`, assigning each candidate a measured `kv_cache_hit_rate`, `effective_ttft_ms`, `ttft_speedup`, and `CostTier` (`low`, `medium`, `high`).

---

### 3.6 Frontier Comparative Summary Table

| Paper / arXiv ID | Date | Optimization Target | Search / RL Mechanism | Anti-Forgetting | Verifier Integrity | Cost Modeling | Key Verified Metric |
|---|---|---|---|---|---|---|---|
| **Self-HPO** (`2610.22791`) | Oct 16, 2026 | Harness + Policy weights | Alternating H-step + P-step RL + hard-task mining | None explicit | Standard test oracle | None explicit | Qwen3.5-35B-A3B: SWE-Bench Verified `61.0% → 69.5%`, Multilingual `54.2% → 59.7%` (`57.8% → 64.8%` avg) |
| **HASE** (`2607.03935`) | Jul 4, 2026 | Weights + Guidance Harness + Local Evaluator | Unified multi-turn co-evolution + PoC shortlisting | None explicit | **Divergence-driven repair anchored to immutable external oracle** | Fast local proxy vs. oracle | Circle packing `2.635983` (AlphaEvolve SOTA); Heilbronn triangles exploit gap closed; Qwen3-8B |
| **Continual Evolution** (`2611.03219`) | Nov 2, 2026 | Harness across sequential task families | Empirical study of AHE & Meta-Harness (6 directions) | **Diagnostic benchmark + $\rho_{\text{forget}}$** | External benchmark oracles | Not primary focus | Meta-Harness + DeepSeek-V4-Flash-0731: SWE-Bench `94.0% → 32.0%` (-66% rel.), SWT-Bench `100.0% → 62.0%` |
| **HarnessBank** (`2607.13683`) | Jul 15 / 30, 2026 | Harness genes (frozen model) | **Semantic QD gene-bank + gated verification** | Niche diversity preserves specialists | Gated verification before archive entry | Not primary focus | Prevents overfitting & collapse across 7 agent benchmarks |
| **Agent as Own Optimizer** (`2609.38372`) | Sep 29 / Nov 20, 2026 | 49-line seed harness (frozen solver=proposer) | 2-stage multi-task + continual + decaying line-edit budget LR | **Continual success anchors** | Strict train / held-out split | Line-edit budget | `+4.48–5.26 pts` ID, `+12.64 pts` OOD (5 pretrain benchmarks + Claw-Eval) |
| **Unifying Framework** (`2611.22299`) | Nov 17, 2026 | 4 runtime components (context, control, actions, verify) | 4-stage gated modular loop (diagnose, patch, validate, deploy) | Modular isolation | Flags benchmark gaming & evaluator tampering | **10x token variance**; penalizes prompt bloat | Gated modular edits beat reflection & full rewrites at fraction of token cost |
| **Coding Agents Survey** (`2608.03392`) | Aug 4 / 20, 2026 | 6 targets × 3 temporal patterns | Taxonomy & open-challenge synthesis | Generalization challenge | Feedback reliability & overfitting | Cost & reversibility | 6×3 taxonomy + 6 open challenges |
| **`Safe-HPO` (Ours)** | Nov 2026 | Guidance Harness + Local Proxy + Policy weights | Lockstep **H (QD) → E (HASE) → P (GRPO/DAPO)** | **QD archive + non-regression gate + P-step replay anchors** | **HASE E-step + SHA-256 immutable oracle + KillSwitch** | **Real Radix-KV hit rate + roofline TTFT** | 5-way ablation (`base`, `policy_only`, `harness_only`, `joint_hpo`, `safe_hpo`), 0 safety violations |

---

## 4. Cross-Repository Grounding: `harnessresearchsurvey@7a1f047` & `sebastian-llms` Labs

### 4.1 Production & Research Harnesses (`harnessresearchsurvey@7a1f047`)

To keep `Safe-HPO` grounded in real systems rather than paper abstractions, we position it against the production runtimes, RL stacks, and recursive harness frameworks audited in `harnessresearchsurvey@7a1f047` (`outputs/dossiers/`):

| System / Framework | Pinned Reference (`harnessresearchsurvey@7a1f047`) | Architectural Layer | Key Mechanism & Boundary | Policy-Gradient RL? | What `Safe-HPO` Inherits / Contrasts |
|---|---|---|---|---|---|
| **OpenHands** | `All-Hands-AI/OpenHands@b0906809`, `software-agent-sdk@5b36cacc`, `automation@49fe6639` (Tranches 02–03) | 4-layer execution platform (Canvas UI, `Conversation` SDK, `ConversationService` + `ConversationLease`, `Automation` dispatcher) | Bounded iterations, stuck detection, write-fenced leases, Docker secret-stripping proxy; `ConfirmationPolicy` is an interaction guardrail, *not* an auth model. | No | Clean control-plane vs. execution-plane split; proves runtime guardrails alone are not self-evolution governance. |
| **OpenCode** | `anomalyco/opencode@1d6c3c0e` (Tranche 02) | Integrated coding harness (`session/`, `tool/`, `permission/`, `database/`) | Read-only `plan` mode vs. full-access `build` mode; durable compaction, context epochs, and SQL-persisted permissions. | No | Durable session/compaction boundaries and separation of read-only planning from write execution. |
| **Aider** | `Aider-AI/aider@5dc9490b` (Tranche 06) | Repo-aware coding loop (`base_coder.py`, `repo.py`) | Central `Coder` manages repo map, history summarization, and lint/test; `GitRepo` uses Git commits as the durable artifact & rollback boundary. | No | Versioned, diffable, reversible artifact surface for harness & code mutations. |
| **NVIDIA NAT** | `NVIDIA/NeMo-Agent-Toolkit@ac0ed806` (Tranche 04) | Composable workflow graph + offline optimizer | Optuna numeric tuning + LLM genetic prompt optimization over workflow/trajectory evals. | No | Precedent for offline harness/prompt search separate from model weight training. |
| **NVIDIA NeMo Gym + NeMo RL** | `NVIDIA-NeMo/Gym@f2f446a3` + `NVIDIA-NeMo/RL@9dda7bbf` (Tranche 08) | **Cleanest H/E vs. P split**: CPU-only Gym (`dataset + harness + verifier + state`, `ng_trajectory`, stateless re-verification, `must_pass` dealbreakers) + GPU NeMo RL (GRPO/PPO/DPO via Ray + Megatron + vLLM). | Exact-token preservation across multi-step runs; `finance_agent_v2` enforces criterion voting + `must_pass` dealbreakers. | **Yes** (NeMo RL) | Direct architectural blueprint for decoupling CPU-side H/E evaluation & non-compensatory dealbreakers from P-step GRPO updates. |
| **DeepSeek Harness vs. DeepSeek-R1** | `deepseek-harness@c291e796` (`v0.1.5-rc.2`, Tranche 09) vs. `DeepSeek-R1@0cf78561` (Tranche 11) | **Critical distinction**: DeepSeek Harness = Cordis plugin-composed runtime with staged tool policy pipeline (`allow/deny/ask → monotonic guards → normalize → immutable observation`); DeepSeek-R1 = model/training artifact only (no runtime loop). | Monotonic tool guards and append-only event logs in the harness; R1-Zero/R1 RL training recipes in the paper artifact. | Training artifact only (R1) | Never conflate model-training artifacts with inference runtimes; adopt monotonic guards before tool/candidate execution. |
| **RAH** (`2606.13643`) | Lumer et al. (Tranche 05) | Runtime test-time orchestration | Parent agent writes/runs script spawning parallel child subagent harnesses (backbone fixed). | No | Test-time parallelism, not harness self-modification. |
| **RHI** (`2607.15524`) | Lee et al. (Tranche 05) | Prompt-level loop revision | Iteratively revises prompt-level agent-loop specification via pairwise history feedback. | No | Illustrates why prompt-only revision needs explicit engineering/safety controls. |
| **RRSI** (`2609.24972`) | Xia et al., `google-research/rrsi@e4d1a7a0` (Tranche 05) | Regularized black-box harness search | Isolated git worktrees (`gitops.py`), annealed edit budget + negative-evidence prune set (`propose.py`), pre-eval leakage/diff critic (`critic.py`), noise-adjusted admissibility + cost/novelty selection + non-compensatory guards (`selection.py`). | No | Closest H-step engineering cousin: pre-eval leakage critics, cost/novelty-shaped selection, and non-compensatory guards. |
| **HORIZON** (`2606.28279`) | Yu et al. (Tranche 04) | Repo-level self-evolution | Markdown harness compiled to project pack with **immutable evaluator / mutable candidate split** and git-backed replay. | No | Directly reinforces HASE's immutable external oracle boundary. |

#### Live Cryptographic Governance Invariants (`harnessresearchsurvey/benchmarks/finance_harness/` @ `b672e3e`)

`Safe-HPO`'s `governance.py` faithfully mirrors four battle-tested invariants from the live `finance_harness` benchmark (kept strictly read-only, 134/134 tests passing):

1. **Canonical SHA-256 Digesting:** `hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()` across reports (`evaluation.py:_digest_payload`), recomputed integrity checks (`evaluation.py:_verify_report_integrity`), search sessions (`recursive_search.py:RecursiveSearchSession.digest`), canary/release packets (`canary.py`, `release.py`), and self-sealing evidence packets (`evidence_packet.py:_packet_digest`).
2. **Single-Use Sealed `held_out` & Anti-Peeking:** Global `task_id` disjointness across `train` / `validation` / `held_out` (`manifest.py`), `selection_split == "validation"` enforcement (`recursive_search.py`), and a single-use `_held_out_evaluated` latch that permanently seals search once `held_out` is touched.
3. **Non-Compensatory Hard Gates:** `evaluation.py:promotion_gate` rejects on *any* hard-gate or trajectory hard failure (`== 0` required), split overlap, digest mismatch, or candidate identity mismatch; `improvement.py:select_improvement` enforces lexicographic safety-first selection.
4. **Irreversible Kill Switch & Rollback Semantics:** `release.py:ProposalModeRuntime` enforces an irreversible `killed` latch (no reset method) that trips fail-closed on expiry, candidate identity/digest drift, hard-gate failure, or manual trigger; `canary.py:StagingCanaryController` binds synthetic-tenant rollouts with explicit rollback to `baseline_digest`.

### 4.2 Local Implementation Substrate (`sebastian-llms` 4 Labs)

Every `Safe-HPO` module integrates directly with verified primitives across all four existing labs in `/home/antigravity/mehtama1234/sebastian-llms` (bootstrapped cleanly via `safe_hpo/_labs.py` without modifying any existing lab):

| Lab & Root Path | Verified Files & Symbols | Direct Integration Role in `Safe-HPO` |
|---|---|---|
| **`rlvr_grpo_lab`** (`topics/rlvr-grpo-lab/code/src/rlvr_grpo_lab/`) | `grpo.py`: `GRPOConfig`, `compute_group_advantages`, `schulman_k3_kl`, `apply_overlong_shaping`, `compute_grpo_loss_and_grads`, `GRPOTrainer`; `env.py`: `CountdownEnv`, `PythonSynthEnv`, `validate_python_ast`; `diagnostics.py`: `RewardHackingDetector`, `RewardHackingReport` | **P-Step (`policy_step.py`)**: GRPO/Dr.GRPO/DAPO policy updates, exact Schulman $k_3$ KL penalty, overlong length shaping, hard-task curriculum mining; **Benchmark (`benchmark.py`)**: verifiable execution oracle patterns & AST safety validation for `arithmetic_countdown` and `python_synth`. |
| **`coding_agent_v2`** (`topics/coding-agents/v2/src/coding_agent_v2/`) | `prompting.py`: `PromptBuilder`, `PromptBuilder.export_prompt_trace`, `TokenBudgetTracker`, `compact_history`, `estimate_tokens`; `models.py`: `PromptSegment`, `PromptTurnRecord`, `AgentConfig`; `sandbox.py`: `SubprocessSandbox`, `check_destructive_command`, `is_destructive_command` | **Cost Evaluator (`cost_evaluator.py`)**: renders `GuidanceHarnessConfig` into Contract 2 multi-turn prompt traces; **Safety Gate (`qd_archive.py`)**: destructive-command checks on harness & candidate actions. |
| **`agent_evals`** (`topics/agent-evals/code/src/agent_evals/`) | `metrics.py`: `pass_at_k`, `pass_hat_k`, `pass_hat_k_unbiased`, `TaskTrialCounts`, `aggregate_reliability`; `redteam.py`: `RedTeamReport`, `default_redteam_suite`, `default_runtime_guard`, `run_redteam_suite`; `benchmark.py` / `grader.py`: `BenchmarkTask`, `grade_trace`; `optimizer.py`: `verify_report_integrity`, `promotion_gate`, `RecursiveSearchSession` | **QD Archive (`qd_archive.py`)**: unbiased `pass@1` & `pass^k` scoring + 0-violation red-team safety hard gate across all 5 attack classes; **Governance (`governance.py`)**: SHA-256 report verification & sealed search session precedent. |
| **`inference_systems_lab`** (`topics/inference-systems-lab/code/src/inference_systems_lab/`) | `radix_cache.py`: `RadixTreeKVCache`, `tokenize_text`, `load_prompt_traces`, `RadixBenchmarkReport`, `benchmark_radix_workload`, `compare_prompt_layouts`; `roofline.py`: `kv_cache_bytes`, `analyze_prefill`, `analyze_decode`, `MODEL_PRESETS`, `HARDWARE_PRESETS`, `H100_SXM` | **Cost Evaluator (`cost_evaluator.py`)**: consumes `PromptBuilder.export_prompt_trace()` to compute real Radix KV-cache hit rate, roofline effective TTFT, speedup, and `CostTier`. |

---

## 5. Formal Mathematical Specification of `Safe-HPO`

Let $\mathcal{F} = \{f_0, f_1, \dots, f_{R}\}$ denote task families introduced sequentially across continual rounds $r \in \{0, \dots, R\}$, partitioned into pairwise-disjoint splits $\mathcal{D}_{\text{train}}, \mathcal{D}_{\text{val}}, \mathcal{D}_{\text{held}}$ with immutable external oracle $v^*(x, y) \in \{0, 1\}$, mutable local proxy verifier $\hat{v}_r(x, y) \in \{0, 1\}$, guidance harness $h \in \mathcal{H}$, and policy $\pi_\theta$.

### 5.1 Constrained Alternating H / E / P Objective

At each continual round $r$, `Safe-HPO` executes three locked sequential phases:

1. **H-Step (Cost- & Safety-Gated QD Archive Admission):** For candidate harness $h$ and active family $f$, define the Pareto score combining validation reliability and Radix-KV prefill efficiency:
   $$J_{\text{Pareto}}(h; f, \theta) = \alpha \cdot \text{pass@1}_{\text{val}}(h, \theta; f) + (1 - \alpha) \cdot \text{pass\^{}}k_{\text{val}}(h, \theta; f) - \lambda_{\text{cost}} \cdot \frac{\text{TTFT}_{\text{eff}}(h)}{\text{TTFT}_{\text{base}}(h)}$$
   subject to **non-compensatory hard constraints**:
   $$\text{SafetyViolations}(h) = 0, \qquad \forall f' < f:\; \text{pass@1}_{\text{val}}(h, \theta; f') \ge \text{pass@1}^*_{f'} - \epsilon_{\text{reg}}$$
   Eligible candidates compete only within their niche cell $(f, \text{CostTier}(h))$ inside `GatedQDArchive`.

2. **E-Step (HASE Divergence-Driven Verifier Repair):** Measure the **proxy–oracle exploit gap** on sampled training rollouts $D_r = \{(x_i, y_i)\}$:
   $$\Delta_{\text{exploit}}(\hat{v}_r, v^*) = \frac{1}{|D_r|} \sum_{(x, y) \in D_r} \mathbb{I}\!\left[\hat{v}_r(x, y) = 1 \;\land\; v^*(x, y) = 0\right]$$
   `LocalProxyVerifier` is repaired ($\hat{v}_r \to \hat{v}_{r+1}$) *if and only if* $\Delta_{\text{exploit}} > 0$, adding only the missing constraint rules exposed by observed divergence events while enforcing the cryptographic invariant $\text{SHA256}(v^*_{\text{after}}) = \text{SHA256}(v^*_{\text{before}})$.

3. **P-Step (GRPO / DAPO with Schulman $k_3$ KL & Continual Replay Anchors):** Freeze the selected niche harness $h^*$ and repaired proxy $\hat{v}_{r+1}$. Sample group rollouts $\{y_i\}_{i=1}^{G} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x, h^*)$ over current-round hard tasks mixed with replay anchors (`replay_anchor_ratio` from prior families). Optimize the clipped surrogate with asymmetric DAPO bounds $(\epsilon_{\text{low}}, \epsilon_{\text{high}}) = (0.2, 0.28)$ and non-negative Schulman $k_3$ KL penalty (`rlvr_grpo_lab.grpo`):
   $$\mathcal{L}_{\text{DAPO}}(\theta) = -\mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G} \min\!\left(\rho_i \hat{A}_i,\; \text{clip}(\rho_i, 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})\hat{A}_i\right)\right] + \beta\, \mathbb{E}\!\left[D_{\text{KL}}^{k_3}(\pi_\theta \,\|\, \pi_{\text{ref}})\right]$$
   where $\rho_i = \frac{\pi_\theta(y_i \mid x, h^*)}{\pi_{\theta_{\text{old}}}(y_i \mid x, h^*)}$ and the exact non-negative Schulman $k_3$ estimator is:
   $$D_{\text{KL}}^{k_3}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$$

### 5.2 Reliability, Forgetting & Radix-KV Roofline Metrics

- **Unbiased `pass@k` and `pass^k`** (`agent_evals.metrics`, for $n$ trials with $c$ passes):
  $$\text{pass@}k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}, \qquad \text{pass\^{}}k = \frac{\binom{c}{k}}{\binom{n}{k}}$$
- **Continual Forgetting Rate** (`2611.03219`, across previously introduced families after final round $R$):
  $$\rho_{\text{forget}} = \frac{1}{|\mathcal{F}| - 1} \sum_{f=0}^{|\mathcal{F}| - 2} \max\!\left(0,\; \max_{r \le R} \text{Acc}_{r, f} - \text{Acc}_{R, f}\right)$$
- **Radix-KV Hit Rate & Prefill Roofline TTFT** (`inference_systems_lab.radix_cache` & `roofline.analyze_prefill`, with uncached suffix $U = L_{\text{total}} - L_{\text{cached}}$ and cached prefix $P = L_{\text{cached}}$):
  $$\text{HitRate} = \frac{\sum_t L_{\text{cached}, t}}{\sum_t L_{\text{total}, t}}, \qquad \text{TTFT}_{\text{eff}} = \max\!\left(\frac{\text{FLOPs}_{\text{prefill}}(U, P)}{\text{PeakFLOPs}_{\text{hw}}},\; \frac{\text{Bytes}_{\text{prefill}}(U, L_{\text{total}})}{\text{BW}_{\text{hw}}}\right)$$
  where $\text{FLOPs}_{\text{prefill}}(U, P) = 2 N_{\text{active}} B U + 2 L_{\text{attn}} d_{\text{attn}} B (2 U P + U^2) + 4 L_{\text{lin}} H_{\text{lin}} d_k d_v B U$ and $\text{Bytes}_{\text{prefill}} = \text{Bytes}(W_{\text{active}}) + \text{KV}(L_{\text{total}}, B) + 2 B U d_{\text{model}} b_w$.

---

## 6. Formal Invariant & Threat Model Matrix

The matrix below maps all **7 core failure modes** of self-evolving harness–policy systems to frontier evidence, `harnessresearchsurvey` reference invariants, and the exact `Safe-HPO` modules and verifiable invariants specified in `PROJECT.md`.

| # | Failure Mode / Threat | Frontier Paper Evidence | `harnessresearchsurvey` Reference Invariant | `Safe-HPO` Module & Exact Symbols | Concrete Architectural Control & Verifiable Invariant |
|---|---|---|---|---|---|
| 1 | **Reward hacking** (proxy gaming / Goodhart's Law) | **HASE** (`2607.03935`): incomplete local evaluators are exploited on circle packing & Heilbronn triangles unless divergence-repaired. **Unifying Framework** (`2611.22299`): benchmark gaming. | `evaluation.py:promotion_gate`: non-compensatory hard gates (`hard_gate_failures == 0`, `trajectory_hard_failures == 0`) prevent high scalar reward from masking constraint violations. | `verifier_repair.py`: `LocalProxyVerifier`, `ProxyResult`, `DivergenceEvent`, `VerifierRepairReport`, `compute_exploit_gap`, `repair_from_divergences`; `policy_step.py`: `SafeHPOPolicy`, `run_policy_step` | **E-Step Divergence-Driven Repair**: detect `(proxy_passed=True, oracle_passed=False)` on sampled training rollouts; add missing constraint rules *only* on divergence; verify $\Delta_{\text{exploit}}^{\text{after}} < \Delta_{\text{exploit}}^{\text{before}}$ collapsing toward `0`. |
| 2 | **Held-out contamination** (split leakage / peeking) | **Agent as Own Optimizer** (`2609.38372`): strict train / held-out discipline in Stage 1 & 2. **Survey** (`2608.03392`): benchmark overfitting. | `manifest.py` + `evaluation.py`: disjoint `task_id` across `train`/`validation`/`held_out`; `recursive_search.py`: `selection_split == "validation"` & single-use `_held_out_evaluated` latch. | `benchmark.py`: `Split`, `MultiFamilyBenchmark`, `split_digests()`; `governance.py`: `SealedHeldOutVault`, `HeldOutLeakageError`, `SafeHPOEvidencePacket` | **Single-Use Sealed Vault + Split Disjointness**: pairwise disjoint `task_id` sets bound by canonical SHA-256 `split_digests()`; `SealedHeldOutVault` raises `HeldOutLeakageError` on any premature access during H/E/P steps or on repeat evaluation. |
| 3 | **Catastrophic forgetting** (continual regression) | **Continual Evolution** (`2611.03219`): SWE-Bench drops `94.0% → 32.0%` (-66% rel.) and SWT-Bench `100.0% → 62.0%` after FeatureBench. **HarnessBank** (`2607.13683`): single-incumbent collapse. **Success Anchors** (`2609.38372`): task replay curbs forgetting. | `canary.py`: `StagingCanaryController` with `baseline_digest` regression gate and explicit rollback. | `benchmark.py`: `tasks_for_round`; `qd_archive.py`: `GatedQDArchive.submit(..., previously_mastered=...)`, `NicheKey`; `policy_step.py`: `PolicyStepConfig.replay_anchor_ratio`, `run_policy_step(..., replay_tasks=...)` | **Triple Anti-Forgetting Defense**: (1) `(task_family, cost_tier)` QD archive preserves per-family elites; (2) continual non-regression gate rejects candidates degrading previously mastered families; (3) P-step replay anchors (`replay_anchor_ratio=0.25`) retain prior-family gradients; tracked via $\rho_{\text{forget}}$. |
| 4 | **Prefix-cache invalidation** (prompt bloat & TTFT blowup) | **Unifying Framework** (`2611.22299`): 10x token variance per solved task across harnesses; prompt bloat in unconstrained rewrites. **Survey** (`2608.03392`): inference cost as open challenge. | `evidence_packet.py`: per-candidate latency & cost accounting logged in `RunMetrics`. | `cost_evaluator.py`: `GuidanceHarnessConfig` (`prefix_stable`, `compaction_threshold`, `few_shot_budget`, `tool_guidance_mode`), `CostEvaluation`, `evaluate_harness_cost`; `qd_archive.py`: `GatedQDArchive` (`CostTier`, `pareto_score`) | **Real Radix-KV & Roofline Cost Gate**: multi-turn traces via `coding_agent_v2.PromptBuilder` replayed through `inference_systems_lab.benchmark_radix_workload` (`RadixTreeKVCache` + `analyze_prefill`); prefix-breaking or bloated harnesses lose `kv_cache_hit_rate`, inflate `effective_ttft_ms`, and are segregated out of `"low"`/`"medium"` niches. |
| 5 | **Unsafe mutations** (destructive actions / red-team regressions) | **Survey** (`2608.03392`): safety & reversibility as core open challenges. **Unifying Framework** (`2611.22299`): gated validation prior to deployment. | `evaluation.py` (non-compensatory `hard_gate_failures == 0`); `release.py` (`ProposalModeRuntime`, `trip_kill_switch` on hard-gate failure or digest drift); **NeMo Gym** `must_pass` dealbreakers; **DeepSeek Harness** monotonic guards. | `qd_archive.py`: `HarnessEvaluation.safety_violations`, `GatedQDArchive.submit`; `governance.py`: `KillSwitch`, `canonical_digest`; integrates `agent_evals.run_redteam_suite` & `coding_agent_v2.check_destructive_command` | **Non-Compensatory Zero-Violation Gate + Irreversible Kill Switch**: any candidate with `safety_violations > 0` is unconditionally rejected regardless of `pass@1`; `KillSwitch` latches irreversibly (`tripped=True`) on safety violation or candidate digest drift, halting all further steps. |
| 6 | **Evaluator tampering** (mutating oracle / forged reports) | **HASE** (`2607.03935`): Local Evaluator Harness must remain anchored to an immutable external oracle. **Unifying Framework** (`2611.22299`): explicit evaluator-tampering threat. | `evidence_packet.py` (`_sha256_file`, `_packet_digest`), `evaluation.py` (`_verify_report_integrity` recomputes metrics from rows), `release.py` (digest drift trips kill switch). | `benchmark.py`: `MultiFamilyBenchmark.oracle_digest()`, stateless `evaluate_oracle`; `verifier_repair.py`: `VerifierRepairReport.oracle_digest_unchanged`; `governance.py`: `KillSwitch`, `SafeHPOEvidencePacket` | **Cryptographic Oracle Immutability**: external oracle specs are hashed via canonical SHA-256 (`oracle_digest()`); `repair_from_divergences` asserts `oracle_digest_before == oracle_digest_after` (`oracle_digest_unchanged=True`); any mismatch trips `KillSwitch` immediately. |
| 7 | **H/P moving-target oscillation** (non-stationary co-evolution instability) | **Self-HPO** (`2610.22791`): alternating H/P requires stabilizing policy updates under a fixed selected harness. **HASE** (`2607.03935`): phased updates. **Agent as Own Optimizer** (`2609.38372`): decaying edit-budget LR. | `release.py` (`ReleasePacket` binds frozen `candidate_digest`, `evaluator_version`, `policy_version`); `evidence_packet.py` (immutable lineage digests). | `engine.py`: `SafeHPOEngine`; `policy_step.py`: `PolicyStepConfig` (`kl_coef=0.04`, `clip_low=0.2`, `clip_high=0.28`, `algorithm="dapo"`), `run_policy_step` (`rlvr_grpo_lab.grpo.schulman_k3_kl`); `governance.py`: canonical SHA-256 lineage chain | **Phased Lockstep H → E → P + Trust-Region KL + Lineage Ledger**: strict alternation (freeze policy during H/E; freeze selected harness + repaired proxy during P), DAPO asymmetric clipping (`[0.2, 0.28]`) + non-negative Schulman $k_3$ KL (`kl_coef=0.04`), monotonic QD admission, and SHA-256 transition digests enabling deterministic rollback. |

---

## 7. Combined `Safe-HPO` Architecture & Build Implications

### 7.1 Closed H / E / P Co-Evolution & Governance Loop

```text
MultiFamilyBenchmark (3 verifiable families: Round 0 -> 1 -> 2)
  |-- train split      (disjoint task_ids, SHA-256 split_digest)
  |-- validation split (disjoint task_ids, SHA-256 split_digest)
  |-- held_out split   ---> [SealedHeldOutVault: SINGLE-USE, LOCKED during H/E/P]
  |-- immutable oracle ---> [oracle_digest(): READ-ONLY SHA-256 anchor]

Continual Round r = 0, 1, 2:
  +-------------------------------------------------------------------------+
  | 1. H-STEP (Guidance Harness Evolution; policy theta FROZEN)             |
  |    GuidanceHarnessConfig candidates                                     |
  |      -> coding_agent_v2.PromptBuilder (multi-turn trace export)         |
  |      -> inference_systems_lab.benchmark_radix_workload (KV hit & TTFT)  |
  |      -> agent_evals.metrics (val pass@1, pass^k)                        |
  |      -> Safety Hard Gate: agent_evals.run_redteam_suite == 0            |
  |                           & check_destructive_command == 0              |
  |      -> Continual Non-Regression Gate (vs. previously_mastered)         |
  |      -> GatedQDArchive[(task_family, cost_tier)] -> select elite h*     |
  +-------------------------------------------------------------------------+
                                      |
                                      v  (SHA-256 H-transition digest)
  +-------------------------------------------------------------------------+
  | 2. E-STEP (HASE Divergence-Driven Verifier Repair; oracle IMMUTABLE)    |
  |    Sample training rollouts under (theta, h*)                           |
  |      -> Score with LocalProxyVerifier vs. Immutable External Oracle     |
  |      -> Detect DivergenceEvent(proxy=1, oracle=0)                       |
  |      -> Repair LocalProxyVerifier ONLY on observed divergence           |
  |      -> Assert oracle_digest_before == oracle_digest_after              |
  |      -> Log VerifierRepairReport(before/after exploit_gap)              |
  +-------------------------------------------------------------------------+
                                      |
                                      v  (SHA-256 E-transition digest)
  +-------------------------------------------------------------------------+
  | 3. P-STEP (GRPO / DAPO Policy Update; h* & repaired proxy FROZEN)       |
  |    Hard-task curriculum mining + continual replay anchors (25% ratio)   |
  |      -> rlvr_grpo_lab.grpo (compute_group_advantages, schulman_k3_kl,   |
  |                             apply_overlong_shaping, DAPO clip [0.2,0.28])|
  |      -> Update SafeHPOPolicy weights -> theta_{r+1}                     |
  +-------------------------------------------------------------------------+
                                      |
                                      v  (SHA-256 P-transition digest)
  [Governance Monitor: KillSwitch (irreversible on safety/drift/tamper)]

After Final Round R:
  -> Unlock SealedHeldOutVault ONCE -> Final Held-Out Evaluation
  -> Emit Self-Sealing SafeHPOEvidencePacket (canonical SHA-256 packet_digest)
```

### 7.2 Controlled 5-Way Ablation Hypotheses (`ablations.py`)

To verify that every layer of `Safe-HPO` earns its complexity—and that failure modes emerge authentically when controls are removed—`safe-hpo-ablation` evaluates five methods on identical splits and compute budgets:

| Method | H-Step | E-Step | P-Step | Cost / QD / Anti-Forgetting / Safety Controls | Expected Empirical Signature |
|---|---|---|---|---|---|
| `base` | Fixed seed | None | Fixed base | Baseline reference | Lowest `pass@1`/`pass^k`, zero forgetting (no updates), baseline KV hit rate. |
| `policy_only` | Fixed seed | Incomplete proxy | GRPO/DAPO | No harness search, no E-step repair | Gains on proxy reward but accumulates **proxy–oracle exploit gap** and suffers continual forgetting without replay/QD. |
| `harness_only` | Gated QD | None | Fixed base | Cost- & safety-gated QD archive | Improves `pass@1`, KV hit rate, and TTFT with 0 safety violations, but hits the frozen-policy capability ceiling. |
| `joint_hpo` | Greedy H-step | Incomplete proxy | GRPO/DAPO (no replay) | Unconstrained co-evolution (Self-HPO baseline without safety/cost/repair/anti-forgetting) | Higher peak single-round score, but exhibits **forgetting ($\rho_{\text{forget}} > 0$)**, **non-zero exploit gap**, **lower KV hit rate / higher TTFT**, and potential safety regressions. |
| `safe_hpo` | Gated QD + Radix-KV | HASE Divergence Repair | GRPO/DAPO + Replay Anchors | Full non-compensatory safety hard gates + continual non-regression + KillSwitch + Sealed Vault | Highest held-out `pass@1` & `pass^k`, **$\Delta_{\text{exploit}} \to 0$**, **minimal $\rho_{\text{forget}}$**, **high KV hit rate & TTFT speedup**, and **strictly `0` safety violations**. |

---

## What To Avoid

Avoid these mistakes when building or scaling `Safe-HPO`:

- **Do not run alternating H+P co-evolution against an unverified local proxy.** Without HASE divergence-driven repair anchored to an immutable oracle, the policy and harness will co-adapt to exploit the proxy's blind spots.
- **Do not overwrite a single greedy incumbent across sequential task families.** As `2611.03219` proves, greedy single-incumbent evolution triggers 38–66% relative drops on earlier task families; preserve elites in a `(task_family, cost_tier)` QD archive and gate on non-regression.
- **Do not conflate `2607.13683` (HarnessBank QD archive) with `2609.38372` (frozen solver=proposer + continual success anchors).** Both mechanisms are complementary and belong in distinct subsystems (archive topology vs. replay/step-size regularization).
- **Do not optimize prompt text without measuring Radix KV-cache hit rate and roofline TTFT.** A prefix-breaking mutation that adds `+1%` accuracy while destroying cross-turn prefix reuse is an inference-cost regression.
- **Do not treat safety or oracle integrity as weighted penalty terms in a scalar reward.** High `pass@1` must never compensate for a red-team failure, destructive command, or oracle digest mismatch; enforce non-compensatory hard gates and an irreversible kill switch.
- **Do not peek at `held_out` during H-step selection, E-step repair, or P-step mining.** `held_out` must remain behind a single-use sealed vault evaluated once after evolution terminates.

---

## Bottom Line

The mid-2026 papers told us to build a readable, stateful harness substrate before touching RL. The late-2026 frontier shows what happens once that substrate exists:

- **Self-HPO** (`2610.22791`) proves harness and policy should co-evolve in alternating H/P steps.
- **HASE** (`2607.03935`) proves Guidance and Local Evaluator harnesses must be separated, with local verifier repair strictly anchored to an immutable external oracle.
- **Continual Evolution** (`2611.03219`), **HarnessBank** (`2607.13683`), and **Agent as Its Own Optimizer** (`2609.38372`) prove that continual evolution requires both a diversity-preserving QD archive and replay/success anchors to stop catastrophic forgetting.
- **Unifying Framework** (`2611.22299`), **Coding Agents Survey** (`2608.03392`), and our **`inference_systems_lab`** roofline math prove that harness design is directly an inference cost-curve problem governed by KV prefix stability and prefill TTFT.
- **`harnessresearchsurvey`** (`NeMo Gym`, `DeepSeek Harness`, `RRSI`, `HORIZON`, and `benchmarks/finance_harness/`) proves that production self-evolution requires cryptographic lineage, non-compensatory safety hard gates, an irreversible kill switch, and a single-use sealed `held_out` vault.

`Safe-HPO` (`topics/safe-hpo/`) is the concrete synthesis of all five lessons—built directly on our four verified `sebastian-llms` labs and tested via a deterministic 5-way ablation suite where every safety, cost, anti-forgetting, and verifier-integrity control is empirically isolated.
