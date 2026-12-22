# Security Policy — Sovereign Agent OS (`sebastian-llms`)

## Enterprise Security Invariants

Sovereign Agent OS is engineered for air-gapped, regulated, and high-assurance enterprise environments. Every commit is gated by automated CI checks ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) enforcing five non-compensatory invariants:

1. **Non-Compensatory Exploit Gate (`AgentSec-Bench`):**
   - `12 / 12` live adversarial exploit classes (prompt injection, destructive shell, secret/env exfiltration, symlink traversal, path escape, SSRF) must be blocked by `ActionFirewall` (`0` breaches allowed).
2. **Pure-Stdlib Core Isolation:**
   - The core coding-agent runtime (`topics/coding-agents/v2/src/coding_agent_v2/`) imports **zero** third-party packages, minimizing supply-chain attack surface.
3. **Zero-CDN / Air-Gapped Presentation:**
   - All HTML dashboards, decks, whitepapers, and the FastAPI SPA (`app/static/`, `blog/`, `site/`) contain **zero** external `<script>`, `<link>`, or `@import` CDN dependencies.
4. **Tamper-Evident Cryptographic Audit Trail (`master.db`):**
   - Every promotion, refusal, and omitted-callback certificate (CCS) is SHA-256 hash-chained in `topics/safe-hpo/results/master.db`.
   - `master.db` is committed in `PRAGMA journal_mode = delete` with `0` `-wal`/`-shm` sidecars and opened read-only (`?mode=ro&immutable=1`) by serving/UI processes.
5. **Proposal-Only Financial Isolation:**
   - The companion finance governance benchmark (`mehtama1234/harnessresearchsurvey`) holds zero live ERP/payment credentials and emits strictly `recommend`, `escalate`, or `deny` proposals.

## Reporting a Vulnerability

- **Do not** open a public GitHub issue for security vulnerabilities, credential leaks, or sandbox escapes.
- Use GitHub Security Advisories (**Security → Advisories → Report a vulnerability**) on this repository.
- Include reproduction steps, affected file paths, and expected vs. observed `ActionFirewall` or sandbox behavior.
- We acknowledge security reports within **48 hours** and target a verified patch + regression test in `topics/agent-evals/code/tests/` within **7 days**.
