## Summary
Describe what changed and why in plain English.

## Related Issue
Closes #

## Verification Commands & Results
Paste the exact commands run and their summary results:
```bash
./scripts/quickstart.sh test
python3 blog/build_site.py
```

## Hard Invariants Checklist
- [ ] **Pure-stdlib core preserved:** `topics/coding-agents/v2/src/coding_agent_v2/` has 0 third-party imports.
- [ ] **Read-only `master.db` preserved:** `topics/safe-hpo/results/master.db` remains in `PRAGMA journal_mode = delete` with 0 `-wal`/`-shm` sidecars.
- [ ] **Zero-CDN HTML preserved:** No external CDN `<link>`, `<script src>`, or `@import` URLs added to `blog/*.html` or `app/static/`.
- [ ] **Zero fabricated numbers:** Every cited metric matches a committed JSON artifact in `topics/*/results/`.
- [ ] **Plain-language standard (`AGENTS.md`):** Research notes / whitepapers follow the MML 3-Layer + 5-Rung Why-Ladder standard where applicable.
- [ ] **Clean git hygiene:** No `.agents/`, `.venv/`, `blog/site/`, or temporary files committed.
