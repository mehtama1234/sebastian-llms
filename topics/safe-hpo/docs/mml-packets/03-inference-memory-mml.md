# Why does changing one word at the top of a prompt make an AI slow and expensive?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** bookmark, prefix, switch, overhead, budget

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do AI systems slow down and burn extra money when their wrapper adds timestamps, swaps models mid-task, or packs bloated instructions?

An AI saves its reading notes from the start of a conversation so it does not re-read from page one. Changing one word at the top or switching to a different model throws those saved notes away. Keeping the start steady and using a slim wrapper cuts wait time and cost, unless you strip away safety checks.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Keep the prompt prefix byte-stable across turns, cut unnecessary wrapper bloat to a zero-tax baseline, and route tasks to the right model tier at task start instead of switching models back and forth every turn.
2. **Why it helps:** A byte-stable prefix lets the serving engine reuse saved reading memory instead of recomputing every earlier word from scratch on every turn.
3. **Why that matters:** Recomputing long prompts and reloading model weights across memory buses is bounded by chip memory bandwidth and network latency, which drives both wait time and dollar cost.
4. **Simple picture:** Reading a textbook with sticky-note bookmarks lets you start at chapter nine immediately; erasing your notes every time you turn a page forces you to re-read chapters one through eight.
5. **What would disprove it:** If keeping the prompt prefix stable and cutting wrapper bloat fails to lower cost per safe pass or raises unsafe actions compared to a heavy wrapper, the design fails.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A bakery pre-heats one oven and bakes batches in sequence instead of turning the oven off and on or moving half-baked loaves between different kitchens.
- **Where the analogy breaks:** An oven loses heat gradually over minutes; an AI prefix cache invalidates instantly at the exact first changed character, throwing away everything after it.
- **Boundary / counterexample:** Cutting wrapper overhead by removing safety locks produces fast but dangerous runs; in the ZeroTax benchmark, Unguarded-Minimal fails 0/4 regimes with 56 correct-but-unsafe runs and 72 red-team breaches.
- **Transfer puzzle:** A customer-support team puts the current second-by-second clock at line 1 of every AI prompt to help the model know the date, and notices their monthly serving bill triples. *Why did adding a tiny timestamp triple the bill, and where should the time be placed instead?*
  - *Strong answer:* Explains that changing line 1 breaks prefix cache reuse for the entire prompt on every turn, and moves dynamic time into the tail message or tool metadata while keeping the prefix byte-stable.
  - *Common misconception:* Thinks a 5-word timestamp only costs 5 extra tokens per request.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **KV-Cache / Radix Prefix Cache** (saved reading memory tree reused whenever requests share an identical opening prefix), **Harness Tax Ratio** (ratio of total wrapper-plus-retry tokens to useful task tokens), **Roofline Operational Intensity** (balance between chip math speed and memory data-movement speed), **Speculative Decoding** (drafting several words cheaply and verifying them in one lossless pass), **Model-Switch Cache Miss Penalty** (extra cost paid to re-read full history when swapping models mid-run)
- **Source:** `topics/safe-hpo/results/zero_tax_benchmark_report.json` (SHA-256: `b02ad8bc5c41ab05…`)
- **What proof does not establish:** Measured on deterministic CPU simulation of 4 operating regimes with calibrated pricing and latency models; establishes exact relative cost, cache-miss, and safety behavior rather than live cloud GPU cluster telemetry.
