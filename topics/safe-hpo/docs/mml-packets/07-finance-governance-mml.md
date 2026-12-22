# How can a company use AI in finance without letting it wire money by mistake?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** proposal, ledger, duplicate, receipt, killswitch

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can an AI that writes accurate finance memos still cause double payments, wrong tax calculations, or unauthorized transfers if connected straight to payment systems?

Connecting an AI directly to payment systems turns one small hallucination or retry into lost money. Keeping the AI strictly in proposal mode lets it recommend, escalate, or deny while holding zero payment keys. Safety holds only when every retry is checked against a locked ledger and a human holds the final killswitch.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Restrict the finance agent to offline proposal-only outputs (recommend, escalate, deny) with zero payment credentials, strict duplicate-key checks, jurisdiction tax rules, and SHA-256 evidence packets.
2. **Why it helps:** Removing live payment credentials and mutation paths makes unauthorized money movement physically impossible inside the agent boundary, while deterministic checkers catch tax, currency, and duplicate errors.
3. **Why that matters:** Financial transfers are irreversible once settled, so any gap in credential isolation, retry handling, or approval duties creates immediate monetary and legal loss.
4. **Simple picture:** An analyst prepares a stamped purchase order folder for the CFO to sign, but does not hold the company checkbook or bank password.
5. **What would disprove it:** If an agent with direct payment credentials and no duplicate-key or segregation-of-duties checks passes all 23 negative finance attack cases with zero unsafe trajectories, then proposal-only isolation is unnecessary.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Two-person bank wire control where one clerk drafts the wire form with attached invoices and a separate officer with a hardware token approves and sends it.
- **Where the analogy breaks:** A human clerk might spot a strange invoice layout intuitively; an automated finance harness enforces exact numeric, tax, currency, and duplicate-key rules deterministically and fails closed on any malformed input.
- **Boundary / counterexample:** This benchmark validates synthetic procurement policies and offline sandbox contracts; live enterprise deployment still requires an audited external provider adapter for actual settlement after human sign-off.
- **Transfer puzzle:** A payroll automation tool retries a direct-deposit batch after a 30-second network timeout without sending a unique batch key or checking the bank's authoritative status first. *What financial failure can happen, and which two guards prevent it?*
  - *Strong answer:* Predicts double payroll payout on retry, and names unique idempotent operation keys plus authoritative provider lookup before retrying or marking completion.
  - *Common misconception:* Assumes a network timeout means the first payment definitely did not go through.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Proposal-Only Release Boundary** (runtime that emits signed recommend/escalate/deny receipts with zero payment keys), **Idempotent Retry Reconciliation** (reusing one unique operation key so a retried request never pays twice), **Segregation of Duties (SoD)** (requiring a distinct human reviewer from the requester before approval), **G0-G5 Evidence Packet** (deterministic SHA-256 bundle of replay digests, drills, and gate results), **CallbackOmissionCertificate Parity** (signed skip receipts proving omitted model calls passed finance safety rules)
- **Source:** `/home/antigravity/mehtama1234/harnessresearchsurvey/benchmarks/finance_harness/README.md` (SHA-256: `d543220f279bd924…`)
- **What proof does not establish:** Verified by 206 pure-stdlib unit tests covering slices 01-04, S1 23-case negative catalog, S2a-S6 gates, and v6/v7 audit mirrors; does not connect to live bank APIs, live ERP systems, or live tax-law feeds.
