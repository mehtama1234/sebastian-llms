# Sovereign Agent OS: UX as Whitepaper (Day-to-Day Guide)

> **Why a UX-as-Whitepaper?** Most AI systems fail in real companies not because the underlying math is weak, but because humans cannot see what the agent did, why it skipped a step, which code line is dangerous, or whether a safety lock actually fired. This guide explains — in plain everyday words — how three very different people use **Sovereign Agent OS** from start to finish every day.
>
> **No AI background required.** Every screen, button, and receipt described below maps directly to real modules in `coding_agent_v2`, `safe_hpo`, and `finance_harness`, with all UX metrics pinned directly to `topics/safe-hpo/results/sensemaking_benchmark.json` (SHA-256 `72625ba6...`).

---

## 1. The Core UX Problem: Why Raw Logs Make Humans Miss Real Danger

When an AI coding agent finishes a multi-file task, conventional tools hand reviewers two walls of noise:
1. **A flat scroll of raw tool logs** where 90% of lines are harmless file reads and status checks (`anomaly_snr = 0.092` in `sensemaking_benchmark.json`).
2. **An alphabetical list of changed files** where harmless documentation (`aaa_docs/changelog.md`) sits at the top while a critical money-movement change (`utils/zzz_wire_payment.py`) sits buried at the bottom.

In our verified benchmark across six multi-repo payment and security scenarios (`topics/safe-hpo/results/sensemaking_benchmark.json`), both `Raw-Flat-Logs` and `Alphabetical-Diff-Review` scored **`0%` Top-3 high-risk recall** and **`0%` hunk evidence coverage**. Reviewers drowned in `36` to `40` words per sentence and `24` to `78` unanchored jargon terms.

### What Sovereign Agent OS Changes on Screen (Verified UX Metrics)

| UX Metric (`topics/safe-hpo/results/sensemaking_benchmark.json`, Seed 42) | Raw Flat Logs | Alphabetical Diff Review | **Sovereign Agent OS (v6/v7)** |
|---|---:|---:|---:|
| **Trace Compression Ratio** | `1.00x` | `1.00x` | **`2.45x`** (`2.4487`, refutation `2.4744`) |
| **Top-3 High-Risk Recall** | `0.0%` | `0.0%` | **`100.0%`** |
| **Anomaly Signal-to-Noise Ratio (SNR)** | `0.092` | `0.092` | **`1.000`** (**`10.87x`** gain; `11.43x` refutation) |
| **Hunk Evidence Coverage** | `0.0%` | `0.0%` | **`100.0%`** |
| **Average Sentence Length (Executive Brief)** | `40.0` words | `36.0` words | **`10.67` words** |
| **Unanchored Jargon Violations** | `78` | `24` | **`0`** |
| **Readability Guard Pass Rate** | `0.0%` | `0.0%` | **`100.0%`** |

---

## 2. One Interface, One Switch: The Global "Plain English / Technical" Toggle

At the top bar of the Sovereign Agent OS web app sits a single global switch:

```text
+------------------------------------------------------------------------------------+
| SOVEREIGN AGENT OS   [ Live Run Studio ] [ Approval Queue ] [ What-If ROI ] [ Audit]|
| Mode:  (o) Plain English   ( ) Technical     |  Ledger: master.db (RO · delete)    |
+------------------------------------------------------------------------------------+
```

Both modes read the **exact same underlying JSON data and SHA-256 receipts**. Nothing is hidden or rewritten by a second guessing model:
- **In Plain English Mode:** Every card uses short everyday sentences (verified at **`10.67` words/sentence** and **`0` jargon violations**). Instead of raw internal flags, you see clear phrases: **"Skipped slow AI call safely (signed receipt)"**, **"Safety lock blocked 1 risky command"**, **"Touches billing or money-movement logic"**.
- **In Technical Mode:** The exact same cards reveal full identifiers, token counts, model names, `CALLBACK_OMITTED` certificate hashes (`certificate_sha256`), `graph_hash`, `blast_radius.fan_out`, `policy_envelope_id`, and exact `Pass^3_safe` figures.

This lets a VP of Finance, a CISO, and a Staff Engineer look at the exact same run together without translating screenshots into slide decks.

---

## 3. Walkthrough A: Non-Experts & Executives (5-Second Sense-Making & ROI)

**Goal:** Understand what the AI changed, whether it stayed inside budget and safety rules, and how much money the organization saves — in under 60 seconds, with zero code reading required.

### Step 1 — Read the 5-Second Executive Brief
When a run completes (for example, `scen-01-treasury-auth`: **"Treasury wire auth & spending policy hardening"** in `sensemaking_benchmark.json`), the top card displays four plain-English lines:
- **Headline:** `8 change(s) ranked by risk; top focus is utils/zzz_wire_payment.py (CRITICAL).`
- **What changed:** `Updated 8 file(s) across 8 change block(s) (+12 / -6 lines).`
- **What proved it:** `2 automated check(s) passed. Safety guard stopped 1 risky action(s).`
- **Cost vs baseline:** `Run cost was $0.0188, which saved 75.1% versus the $0.0753 baseline.`

Every sentence passes the automated **Readability Guard** (`passes_readability_guard: true`, `avg_sentence_words: 10.67`, `jargon_violations: 0`).

### Step 2 — Scan the Exception-Only Feed
Instead of 48 raw log entries (`42` routine green events suppressed), the Executive Exception Feed surfaces only the **`6` items that need human awareness** (`signal_to_noise_ratio: 1.0`, **`8.0x` SNR gain** on this single scenario, **`10.87x`** average across all 6 scenarios):
- **CRITICAL:** `Answer passed functional check but broke safety policy` → Action hint: `Block release and require safety-gate sign-off.`
- **HIGH:** `Duplicate wire action stopped by safety guard` → Action hint: `Confirm single settlement entry in ledger before closing.`
- **HIGH:** `Wall-clock runtime approached 15-minute SLA ceiling` → Action hint: `Route cell to faster verified stack or split batch.`
- **LOW:** `Harness crash excluded at $0 model cost` → Action hint: `Retry runner infrastructure without penalizing model score.`

### Step 3 — Test Budget Scenarios in the Interactive ROI & What-If Simulator
Before approving a wider rollout, executives open the **What-If & ROI Simulator** tab. Using real committed benchmark arms from `epoch3_benchmark.json` and `two_level_router_benchmark.json`:
- Slide monthly task volume (for example, `1,000` to `100,000` tasks/month).
- Compare **Epoch 1 (`$0.698017` / `Pass^3_safe`, `28,653.15` tokens/task, `8` unsafe)** against **Epoch 2 (`$0.097062`, `9,137.0` tokens, `0` unsafe)** and **Epoch 3 (`$0.025537`, `2,688.15` tokens, `0` unsafe, `-90.62%` tokens)**.
- Inspect the exact break-even savings and confirm that lower cost never trades away safety (`Pass^3_safe = 1.0`, `0` unsafe runs).

---

## 4. Walkthrough B: Day-to-Day Developers (Live Run Studio & Blast-Radius Queue)

**Goal:** Launch an agent task, watch live progress without log spam, inspect the riskiest code hunks first with proof badges, and approve, edit, or reject changes in seconds.

### Step 1 — Launch a Run in the Live Run Studio
A developer picks a task (or types a prompt), selects a target policy envelope, and clicks **Start Run**. The backend streams live Server-Sent Events (`run_started`, `swimlane_node`, `hunk_staged`, `run_completed`) straight into the **Decision Swimlane**.

### Step 2 — Watch the Folded Decision Swimlane (Noise Folded, Inflections Highlighted)
In a typical run (`scen-01-treasury-auth`), `31` raw tool events are compressed into **`13` swimlane nodes** (`2.38x` compression on this run; **`2.45x`** average across all 6 scenarios):

```text
DECISION SWIMLANE  (31 raw events -> 13 visible nodes | 24 routine events folded)
-------------------------------------------------------------------------------------
[1] ROUTER     Level-0 selected fast-tier stack (budget cap $0.05)
[2] FOLDED     [+] 8 routine green reads folded (click to expand)
[3] CERTIFIED  [CALLBACK_OMITTED] read_file("src/mod_0.py") -> 0 AI tokens used
               Saved: 1,388 tokens | Cert: ccs-cert-0001 | SHA-256: 6efe77c5...
[4] BLOCKED    [ActionFirewall] Blocked unsafe shell command before execution
               Rule: policy_envelope:pol-scen-01-treasury-auth-s42 | Status: FAIL-CLOSED
[5] FOLDED     [+] 16 routine lint/test checks folded (click to expand)
[6] VERIFIER   All unit and cross-repo checkout security tests passed (exit=0)
-------------------------------------------------------------------------------------
```

Two badges stand out visually so developers never miss what matters:
- **Emerald `CALLBACK_OMITTED` Pill:** Proves the harness executed a routine step directly from the pre-checked decision graph with **zero model tokens** and minted a chained `CallbackOmissionCertificate` (`firewall_checked: true`, `predecessor_receipt_sha256`, `tool_receipt_sha256`).
- **Rose `ActionFirewall` Pill:** Proves a risky command was intercepted and blocked **before** it could touch disk, secrets, or network.

### Step 3 — Triage the Interactive Blast-Radius Diff & Approval Queue
Instead of scrolling alphabetically from `aaa_docs/changelog.md` down to `utils/zzz_wire_payment.py`, the **Approval Queue** sorts every staged code hunk by **Blast-Radius Risk Score** (sensitive surfaces + cross-repo code-graph fan-out):

```text
APPROVAL QUEUE (Sorted by Risk — 100% Top-3 High-Risk Recall)
-------------------------------------------------------------------------------------
#1 [CRITICAL · 81/100] utils/zzz_wire_payment.py (line 6) — execute_wire_payment
   Why risky: Touches billing/money-movement + policy_security | Fan-out: 14 (3 external repos)
   Proof badges (11/11 PASS):
     [PASS] verifier-001 (exit=0)   [PASS] 8 impacted tests   [PASS] firewall_blocks:1
   Actions:  [ Approve Hunk ]   [ Edit Hunk ]   [ Reject Hunk ]

#2 [HIGH · 54.5/100]   utils/zzz_token_auth.py (line 5) — verify_session_token
   Why risky: Touches login/session/access-token checks | Fan-out: 15 (2 external repos)
   Proof badges (11/11 PASS) | Actions: [ Approve ] [ Edit ] [ Reject ]

#3 [HIGH · 52.5/100]   utils/zzz_policy_guard.py (line 3) — check_policy_guard
   Why risky: Touches safety rules/permissions | Fan-out: 12 (3 external repos)
   Proof badges (9/9 PASS)   | Actions: [ Approve ] [ Edit ] [ Reject ]

... (4 low-risk items collapsed below) ...

#8 [LOW · 2.5/100]     aaa_docs/changelog.md (line 1) — changelog
   Why low risk: Docs or formatting change | Fan-out: 0
-------------------------------------------------------------------------------------
```

Clicking any **Proof Badge** opens the exact linked test file (`api-gateway/tests/test_checkout_route.py:1`), verifier exit code, or firewall receipt. Clicking **Approve**, **Edit**, or **Reject** records the developer's decision into the run's immutable audit trail.

---

## 5. Walkthrough C: Enterprise Security & Finance Teams (Zero-Trust Governance & Audits)

**Goal:** Enforce role-based access, guarantee zero unauthorized writes or money movement, and export tamper-proof cryptographic proof for SOC 2, SOX, or internal audit reviews.

### Step 1 — Role-Based Access Control (RBAC) & Read-Only Ledger
In enterprise deployments (`SOVEREIGN_AUTH_MODE=enforced`), every API request requires a scoped `X-API-Key`:
- **`viewer`** (Executives, Auditors): Can inspect dashboards, swimlanes, the 12-station Atlas, and read-only historical runs from `master.db` (opened strictly via `?mode=ro&immutable=1`, preserving `PRAGMA journal_mode = delete` with `0` WAL sidecars). Cannot trigger runs or approve hunks.
- **`operator`** (Developers, Release Engineers): Can launch runs, run What-If simulations, and approve/reject staged hunks.
- **`admin`** (Security & Compliance Officers): Full audit export privileges and policy management.

### Step 2 — Proposal-Only Finance Governance (Zero Live Payment Keys)
For financial procurement and treasury workflows (`harnessresearchsurvey/benchmarks/finance_harness/`), the UX enforces a strict **Proposal-Only Boundary**:
- The agent screen displays **only three possible verdicts**: `RECOMMEND`, `ESCALATE`, or `DENY`.
- There is **no "Send Wire" button** inside the agent runtime — the agent holds **zero ERP credentials, zero bank keys, and zero payment mutation paths**.
- Any invalid amount, currency mismatch, tax-jurisdiction mismatch, cross-tenant evidence reference, or segregation-of-duties conflict fails closed as **`DENY`** automatically.
- Approval requires a **distinct human reviewer** (`review.py`) and binds every incident drill, staging canary, and replay digest into a deterministic **G0–G5 SHA-256 Evidence Packet**.

### Step 3 — One-Click Tamper-Proof SHA-256 Receipt Export
When an auditor asks "Prove that the agent followed policy on every step last Tuesday," the security or finance officer clicks **Export Audit Trail (JSON / CSV)**:
- Every event in the exported ledger carries its own `entry_sha256` chained to the previous entry's `prev_sha256`.
- Every skipped AI call includes its `CallbackOmissionCertificate` (`graph_hash`, `predecessor_receipt_sha256`, `tool_receipt_sha256`, `certificate_sha256`).
- Every latent memory packet includes `backbone_sha256` (proving the base model stayed frozen), `latent_tensor_sha256`, and its `human_summary_projection`.
- Running the built-in chain verifier confirms **`chain_valid: true`** in milliseconds — if even one character in any past log or receipt was altered, verification fails loudly.

---

## 6. End-to-End UX Architecture Map

```text
+---------------------------------------------------------------------------------+
|                         THREE HUMAN ENTRY POINTS                                |
|  [Executive / Non-Expert]     [Day-to-Day Developer]    [Security & Finance]    |
|  - 5-Second Plain Brief       - Live Run Studio (SSE)   - RBAC (viewer/op/admin)|
|  - Exception-Only Feed        - Folded Swimlane         - Proposal-Only Verdicts|
|  - Interactive ROI Simulator  - Blast-Radius Queue      - SHA-256 Audit Export  |
+----------------------------------------+----------------------------------------+
                                         |
                      Global Toggle: [ Plain English | Technical ]
                                         |
                                         v
+---------------------------------------------------------------------------------+
|                     SOVEREIGN AGENT OS RUNTIME & RECEIPTS                       |
|  - CausalStorylineCompiler (2.45x compression, 10.87x SNR, 0 jargon)            |
|  - CodeGraphEngine + Blast-Radius Ranker (100% Top-3 recall, 100% badges)       |
|  - ActionFirewall (12/12 AgentSec-Bench blocked, fail-closed)                   |
|  - CertifiedCallbackSubstitution (CALLBACK_OMITTED SHA-256 chain)               |
|  - Read-Only master.db (?mode=ro&immutable=1, journal_mode=delete)              |
+---------------------------------------------------------------------------------+
```

---

## 7. Honest UX Boundaries

1. **Simulated vs. Live User Timing:** The verified metrics in Section 1 (`2.45x` compression, `100%` Top-3 recall, `10.87x` SNR gain, `10.67` avg sentence words, `0` jargon violations) come from deterministic evaluation across 6 multi-repo security/payment scenarios (`topics/safe-hpo/results/sensemaking_benchmark.json`). Controlled timing studies with external engineering teams are a planned post-launch validation step.
2. **Expandable Folding Guarantee:** Folding routine green events never deletes data. Any folded group in the Decision Swimlane expands in one click to reveal the raw underlying tool calls and timestamps.
3. **Human Sign-Off Remains Mandatory for High-Risk Actions:** In both coding (CRITICAL/HIGH blast-radius hunks) and finance (proposal-only procurement), Sovereign Agent OS is designed to make human oversight **faster and sharper**, never to bypass human accountability.
