---
name: Bug Report
about: Report a reproducible defect in Sovereign Agent OS, a topic lab, or the web app
title: "[Bug]: "
labels: bug
assignees: ""
---

## Summary
A concise, plain-English description of what went wrong and what you expected to happen.

## Affected Area
- [ ] Live Web App (`app/`)
- [ ] Coding Agents v2 (`topics/coding-agents/v2/`)
- [ ] Safe-HPO / Mission Control (`topics/safe-hpo/`)
- [ ] Model Architectures / Inference / RLVR / Evals (`topics/*/`)
- [ ] Static Hub / Decks / Docs (`blog/`, `topics/safe-hpo/docs/`)
- [ ] Packaging / Docker / Quickstart (`Dockerfile`, `docker-compose.yml`, `scripts/quickstart.sh`)

## Steps to Reproduce
1. Command or API request:
   ```bash
   # paste exact command or curl invocation
   ```
2. Expected behavior:
3. Actual behavior (paste verbatim traceback / output):

## Environment
- OS:
- Python version (`python3 --version`):
- Running via: [ ] Local venv  [ ] Docker Compose  [ ] CI
- Commit SHA (`git rev-parse --short HEAD`):

## Invariant Impact Check
Does this affect any hard invariant (`coding-agents/v2/src` pure-stdlib, `master.db` `journal_mode=delete`, zero-CDN HTML, or benchmark provenance)?
- [ ] Yes (explain below)
- [ ] No
