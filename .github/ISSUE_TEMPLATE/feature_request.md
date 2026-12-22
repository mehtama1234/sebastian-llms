---
name: Feature Request
about: Propose a new lab, benchmark, web-app capability, or plain-English guide
title: "[Feature]: "
labels: enhancement
assignees: ""
---

## Problem Statement (Plain English)
What concrete limitation or user need does this address? Avoid jargon or vague claims.

## Proposed Solution
Describe the proposed design, API contract, or experiment clearly.

## Target Area
- [ ] Live Web App (`app/`)
- [ ] Coding Agents v2 (`topics/coding-agents/v2/` — must remain 100% pure Python stdlib)
- [ ] Safe-HPO / Mission Control (`topics/safe-hpo/`)
- [ ] Other Topic Lab (`topics/*/`)
- [ ] Docs / Decks / MML Research Packet (`blog/`, `topics/*/docs/`)
- [ ] Enterprise Packaging / CI (`Dockerfile`, `docker-compose.yml`, `.github/`)

## Verification & Evidence Plan
How will correctness be verified deterministically without GPUs?
- Unit / integration tests:
- Benchmark artifact or disproof test:
- Invariants preserved (pure-stdlib core, read-only `master.db`, zero-CDN HTML, zero fabricated numbers):
