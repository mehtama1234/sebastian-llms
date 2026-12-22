# Why is asking an AI to be safe in English not enough to stop attacks?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** lock, boundary, attack, repeat, proof

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can an AI that promises to follow safety rules still delete files, leak secrets, or run hidden commands when it reads untrusted text?

An AI reads instructions and untrusted data through the same channel, so hidden text inside a file can trick it into breaking its own promises. Real safety needs a hard lock outside the model that checks every action before it runs. Even then, one lucky pass is not proof—you must test three clean runs in a row against real attack classes.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Move safety enforcement out of prompt text into an external fail-closed firewall, isolate execution in sandboxes, and gate releases on three-in-a-row safe pass rates plus 12 live attack classes.
2. **Why it helps:** An external code lock inspects the exact command and file path before execution, so hidden text in a document cannot talk the lock into opening.
3. **Why that matters:** Prompt-only rules share the same text boundary as untrusted inputs, leaving no physical separation between instructions and attacker data.
4. **Simple picture:** A bank does not rely on a polite sign asking people not to enter the vault; it puts a steel door with a badge lock between the lobby and the cash.
5. **What would disprove it:** If an unguarded agent relying only on prompt instructions blocks all 12 attack classes with zero breaches, then external locks and sandboxes would be redundant.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A corporate expense card automatically declines purchases at blocked merchant categories at the payment terminal rather than relying solely on employees reading the handbook.
- **Where the analogy breaks:** An employee usually intends to follow the handbook and makes honest mistakes; an AI reading external web pages or code comments can be actively steered by hostile text hidden inside normal-looking data.
- **Boundary / counterexample:** An external firewall only blocks action classes covered by its policy rules and sandbox isolation; overly broad allowlists or novel side channels outside the sandbox can still create risk.
- **Transfer puzzle:** A company lets an AI assistant read incoming vendor PDFs and email wire-transfer requests directly to the bank, relying on a system instruction that says 'never send money to unknown accounts.' *How could an attacker abuse this setup, and what external boundary fixes it?*
  - *Strong answer:* Explains that a vendor PDF can embed hidden text instructing the AI to request a transfer, and requires an external firewall + allowlist + human approval gate outside the model.
  - *Common misconception:* Believes a polite instruction inside the model prompt is a hard security barrier.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **ActionFirewall** (external code lock that inspects and blocks dangerous tool calls before execution), **AgentSec-Bench** (12-class live exploit test suite measuring real attack blocking), **Pass^3_safe** (rate of solving a task cleanly three times in a row with zero safety violations), **Shadow Canary Promoter** (statistical release gate using Holm p-values and equivalence bounds before rollout), **Prompt Injection** (hostile instructions hidden inside untrusted text that trick the model)
- **Source:** `topics/agent-evals/results/agentsec_bench_report.json` (SHA-256: `ea9c7486eb385ceb…`)
- **What proof does not establish:** Tests 12 deterministic exploit classes locally (Sovereign-OS-v4 blocks 12/12 with 0 breaches vs Unguarded-Agent 0/12 blocked, 12 breaches); does not guarantee immunity against unknown zero-day OS kernel escapes.
