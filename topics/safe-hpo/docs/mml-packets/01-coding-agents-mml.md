# Why do coding assistants waste most of their budget on routine steps?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** helper, checklist, receipt, guard, memory

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does an AI helper spend nine out of ten dollars repeating the same simple steps instead of writing real code?

An AI helper wastes money when it stops to ask its expensive brain after every tiny step. A pre-checked checklist lets the computer run routine steps directly with a signed receipt. That change only saves money when the total cost of making the checklist and handling errors stays smaller than the skipped calls.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Replace step-by-step plain-text calls to a large model with a pre-checked decision graph, a rule guard that reads real tool receipts, and signed skip receipts for routine steps.
2. **Why it helps:** Routine file reads and test checks run directly in local code without sending the full chat history back to a slow remote model on every turn.
3. **Why that matters:** Every extra round-trip waits on network and model compute while resending thousands of repeated words, which burns budget and adds chances for the helper to drift off course.
4. **Simple picture:** Instead of phoning a head chef after chopping every single carrot, a line cook follows a written prep card and stamps each finished step on a clipboard.
5. **What would disprove it:** If counting the cost of writing the prep card, checking guards, and fixing failed steps costs more total tokens than calling the model every turn, the fast path failed.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A warehouse picker follows a printed pick list with barcode scans instead of calling the floor manager after every single box.
- **Where the analogy breaks:** A human warehouse picker can improvise safely if a box is torn; software automation must stop immediately and hand control back whenever a barcode or safety check fails.
- **Boundary / counterexample:** When a task is genuinely ambiguous at every turn or the step map fails frequently, setup and fallback costs wipe out the savings and direct model calls are cheaper.
- **Transfer puzzle:** A hospital lab automates routine blood-tube sorting with a barcode rule machine so technicians only inspect flagged tubes, but forgets to stop the belt when a barcode is smudged. *What goes wrong and which missing guard prevents it?*
  - *Strong answer:* Predicts that smudged tubes will be misrouted silently without technician review, and names a fail-closed guard that halts the fast path and escalates any unreadable scan.
  - *Common misconception:* Assumes automation speed alone reduces errors because fewer human steps occur.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Executable Decision Graph (EDG)** (pre-checked step map authored once for routine sequences), **Grounded Decision Rules (GDR)** (rule checker that trusts only real tool outputs), **Certified Callback Substitution (CCS)** (signed receipt proving a slow model call was safely skipped), **Substitution Paradox** (trap where a fast path costs more total tokens once setup and retries are counted), **ActionFirewall** (hard safety lock that blocks unsafe commands before execution)
- **Source:** `topics/safe-hpo/results/epoch3_benchmark.json` (SHA-256: `63ad76a45a400bee…`)
- **What proof does not establish:** Measured on 24 deterministic CPU benchmark tasks x 3 repeats (seed=42 and refutation seed=137); proves mechanism direction, safety invariants, and complete-task token accounting, not live production accuracy across every cloud model.
