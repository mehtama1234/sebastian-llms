# Why do humans miss the one dangerous code change buried in an AI run?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** noise, risk, ripple, brief, receipt

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** When an AI edits ten files and prints hundreds of log lines, why do reviewers approve bad changes without noticing the real risk?

Raw logs and alphabetical file lists bury the riskiest edit under routine noise. Folding routine steps away and ranking edits by ripple risk puts the top dangers first in plain words. That helps reviewers catch real bugs only when every ranked edit links back to real test and safety proof.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** Compile raw agent traces into a folded decision storyline, rank code hunks by cross-repo ripple risk and sensitive surfaces, and write a plain-English five-second brief backed by clickable proof badges.
2. **Why it helps:** Folding routine green steps and sorting by risk instead of file name removes distraction and brings the exact high-impact lines to the top of the screen.
3. **Why that matters:** Human attention is finite; when critical anomalies make up less than ten percent of a log, reviewers suffer alert fatigue and miss real defects.
4. **Simple picture:** An emergency room nurse triages patients by danger level instead of alphabetical last name, so a heart attack is seen before a scraped knee.
5. **What would disprove it:** If reviewers using alphabetical file lists or raw logs achieve the same top-3 high-risk recall and signal-to-noise ratio as the risk-ranked brief, then sense-making compilation adds no value.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A car dashboard hides thousands of normal engine sensor readings and lights up one clear red warning icon only when oil pressure drops.
- **Where the analogy breaks:** A car warning light hides the underlying sensor trace from the driver; in software review, the human must still be able to click any folded group or proof badge to inspect the exact underlying code and receipt.
- **Boundary / counterexample:** Risk ranking relies on accurate code-graph dependencies and surface rules; if a sensitive file has an unusual name and no graph links, its risk score could be underestimated unless human reviewers also check unmapped files.
- **Transfer puzzle:** A hospital IT team reviews 40 nightly database changes sorted alphabetically by table name, so a risky change to `zzz_patient_dosage` sits at the bottom after 35 harmless `aaa_audit_label` edits. *Why will reviewers miss the dosage bug, and how should the review queue be ordered instead?*
  - *Strong answer:* Explains that alphabetical ordering buries high-risk tables behind harmless noise, and orders the queue by sensitive surface (patient dosage) plus downstream ripple count with linked verification badges.
  - *Common misconception:* Assumes reviewers read every line of a 40-table diff with equal attention from top to bottom.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Causal Storyline Compiler** (engine that folds routine log noise into a clean decision swimlane), **Blast-Radius Ranking** (sorting edits by how many callers, repos, and sensitive surfaces they affect), **Anomaly Signal-to-Noise Ratio (SNR)** (share of visible events that represent real risks or decisions rather than routine noise), **Hunk Evidence Coverage** (percentage of code edits carrying linked test and safety proof badges), **Readability Guard** (automated check enforcing short sentences and zero unanchored jargon in briefs)
- **Source:** `topics/safe-hpo/results/sensemaking_benchmark.json` (SHA-256: `2c8fd31650a9b8f4…`)
- **What proof does not establish:** Measured across 6 multi-repo security/payment scenarios (seed=42 and refutation seed=137), achieving 2.45x trace compression, 100% Top-3 high-risk recall (vs 0% raw/alphabetical), 10.87x SNR gain, 10.67 avg sentence words, and 0 jargon violations; does not replace live user-study timing trials.
