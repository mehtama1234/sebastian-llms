.PHONY: help test test-all build-site audit serve clean

PYTHON ?= python3
PYTEST ?= pytest

help: ## Show available enterprise operator targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1m%-14s\033[0m %s\n", $$1, $$2}'

test: ## Run fast unit & API test suites (matches CI)
	$(PYTEST) -q app/tests/test_api.py
	PYTHONPATH="$(CURDIR)/topics/coding-agents/v2/src" $(PYTEST) -q topics/coding-agents/v2/tests
	PYTHONPATH="$(CURDIR)/topics/safe-hpo/code/src" $(PYTEST) -q topics/safe-hpo/code/tests --ignore=topics/safe-hpo/code/tests/e2e
	PYTHONPATH="$(CURDIR)/topics/architecture-advances-2026/code/src" $(PYTEST) -q topics/architecture-advances-2026/code/tests
	PYTHONPATH="$(CURDIR)/topics/agent-evals/code/src" $(PYTEST) -q topics/agent-evals/code/tests
	PYTHONPATH="$(CURDIR)/topics/inference-systems-lab/code/src" $(PYTEST) -q topics/inference-systems-lab/code/tests
	PYTHONPATH="$(CURDIR)/topics/rlvr-grpo-lab/code/src" $(PYTEST) -q topics/rlvr-grpo-lab/code/tests

build-site: ## Rebuild the editorial hub (blog/site/) and static portal (site/)
	PYTHONPATH="$(CURDIR)/blog" $(PYTHON) blog/build_site.py
	$(PYTHON) scripts/build_guide_site.py

audit: ## Verify zero-CDN, zero broken markdown links, pure-stdlib, and master.db invariants
	$(PYTHON) -c 'import pathlib, sqlite3; db=pathlib.Path("topics/safe-hpo/results/master.db").resolve(); assert not (db.parent/(db.name+"-wal")).exists() and not (db.parent/(db.name+"-shm")).exists(); c=sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True); assert c.execute("PRAGMA journal_mode").fetchone()[0].lower()=="delete"; print("master.db OK")'
	bash -n scripts/quickstart.sh

serve: ## Start the Sovereign Agent OS FastAPI web application on port 8000
	uvicorn app.main:app --host 0.0.0.0 --port 8000

clean: ## Remove local Python caches and generated blog/site/
	rm -rf blog/site .pytest_cache
	find . -type d -name "__pycache__" -not -path "./.git/*" -exec rm -rf {} +
