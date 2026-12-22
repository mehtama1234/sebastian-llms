# Contributing to Sovereign Agent OS (`sebastian-llms`)

Thank you for your interest in contributing! This repository turns LLM architecture, inference, RLVR/GRPO, agent evaluation, and coding-agent research into runnable, verifiable, zero-GPU labs and the **Sovereign Agent OS** full-stack web application.

---

## 1. Local Development Setup

### Prerequisites
- **Python 3.12+**
- **Git**
- Optional: **Docker & Docker Compose** (for container self-hosting verification)

### Quick Setup
```bash
git clone https://github.com/mehtama1234/sebastian-llms.git
cd sebastian-llms

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Launch the Live Web App or Static Hub
```bash
# Start the Live Full-Stack Web App on http://127.0.0.1:8000
./scripts/quickstart.sh serve

# Build the static zero-CDN editorial hub into blog/site/
./scripts/quickstart.sh site
```

---

## 2. Running Test Lanes

Run all core Sovereign Agent OS suites + Web App API tests in one command:
```bash
./scripts/quickstart.sh test
```

Or run individual topic lanes directly (using absolute `PYTHONPATH` so subprocess CLI tests resolve cleanly):
```bash
PYTHONPATH="${PWD}/topics/coding-agents/v2/src" pytest -q topics/coding-agents/v2/tests
PYTHONPATH="${PWD}/topics/safe-hpo/code/src" pytest -q topics/safe-hpo/code/tests --ignore=topics/safe-hpo/code/tests/e2e
PYTHONPATH="${PWD}/topics/architecture-advances-2026/code/src" pytest -q topics/architecture-advances-2026/code/tests
PYTHONPATH="${PWD}/topics/agent-evals/code/src" pytest -q topics/agent-evals/code/tests
PYTHONPATH="${PWD}/topics/inference-systems-lab/code/src" pytest -q topics/inference-systems-lab/code/tests
PYTHONPATH="${PWD}/topics/rlvr-grpo-lab/code/src" pytest -q topics/rlvr-grpo-lab/code/tests
pytest -q app/tests/test_api.py
```

> **Optional `torch` note:** `topics/rlvr-grpo-lab/code/tests/test_harness_grpo_ablation.py` requires optional `torch`. In a lightweight `requirements.txt` environment without `torch`, `./scripts/quickstart.sh test` automatically skips it; if running `pytest` manually, pass `--ignore=topics/rlvr-grpo-lab/code/tests/test_harness_grpo_ablation.py`.

---

## 3. Hard Architectural Invariants (Non-Negotiable)

Every pull request must preserve these five invariants — they are enforced by automated unit tests and CI:

1. **Pure-Stdlib Core (`topics/coding-agents/v2/src/coding_agent_v2/`)**:
   - **Zero third-party imports** are allowed inside `topics/coding-agents/v2/src/`.
   - Web, FastAPI, or UI code belongs in repo-root `app/` — never inside `coding-agents/v2/src/`.
2. **Read-Only `master.db` in `journal_mode=delete` (`topics/safe-hpo/results/master.db`)**:
   - Always open `master.db` strictly via `sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)`.
   - Never instantiate `SovereignLedger` directly against `topics/safe-hpo/results/master.db` (it switches journal mode to `WAL`).
   - Zero `-wal` or `-shm` sidecar files may exist in `topics/safe-hpo/results/`.
3. **Zero External CDN URLs in HTML Surfaces**:
   - All standalone HTML decks, landing pages (`blog/*.html`), offline dashboards, and the web app frontend (`app/static/`) must load **zero external CDN stylesheets, scripts, or fonts** (`<link>`, `<script src>`, `@import` pointing to `http://` or `https://`).
4. **Zero Fabricated Numbers (Evidence Pinning)**:
   - Every quantitative claim in documentation, decks, whitepapers, or UI views must trace directly to a committed JSON artifact in `topics/*/results/` or `topics/safe-hpo/results/master.db`. Never invent benchmark figures, customer counts, or revenue numbers.
5. **Plain-Language & First-Principles Standard (`AGENTS.md`)**:
   - Research notes, whitepapers, and benchmark syntheses must follow the 5-Rung Why-Ladder + MML 3-Layer everyday-words-first standard documented in [`AGENTS.md`](AGENTS.md) (Layer 1: ordinary words only, zero jargon, zero clichés, `<= 26` words/sentence average; validated via `why_ladder.py validate`).

---

## 4. Pull Request Checklist

Before opening a pull request, confirm:
- [ ] `./scripts/quickstart.sh test` passes with zero regressions.
- [ ] `python3 blog/build_site.py` builds cleanly if docs or `blog/` assets changed.
- [ ] `topics/coding-agents/v2/src/` has 0 third-party imports.
- [ ] `topics/safe-hpo/results/master.db` remains in `PRAGMA journal_mode = delete` with 0 `-wal`/`-shm` sidecars.
- [ ] Any modified HTML files have 0 external CDN resource URLs.
- [ ] All cited benchmark numbers match committed JSON artifacts verbatim.
- [ ] No local scratch files, `.venv/`, `blog/site/`, or `.agents/` metadata are staged.

---

## 5. Community & Support

- Found a defect? Open a [Bug Report](.github/ISSUE_TEMPLATE/bug_report.md).
- Have an idea for a new lab, benchmark, or Sovereign OS capability? Open a [Feature Request](.github/ISSUE_TEMPLATE/feature_request.md).
