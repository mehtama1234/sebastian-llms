#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PORT="${SOVEREIGN_PORT:-8000}"

usage() {
  cat <<'EOF'
Sovereign Agent OS — 60-Second Quickstart CLI

Usage:
  ./scripts/quickstart.sh [command]

Commands:
  serve       Start the live FastAPI web app + dark-mode SPA (default)
  site        Build the static zero-CDN editorial hub (blog/site/)
  test        Run core Sovereign OS test suites + app/tests/test_api.py
  docker      Build and start the self-hosted container via Docker Compose
  -h, --help  Show this help message and exit

Environment Variables:
  SOVEREIGN_PORT        Port for the web server (default: 8000)
  SOVEREIGN_AUTH_MODE   "open" (default) or "enforced" (requires X-API-Key)
  SOVEREIGN_API_KEYS    Comma-separated key:role pairs (viewer|operator|admin)
  SOVEREIGN_PYTHON      Explicit Python interpreter path (optional)

Examples:
  ./scripts/quickstart.sh
  SOVEREIGN_PORT=8080 ./scripts/quickstart.sh serve
  SOVEREIGN_AUTH_MODE=enforced ./scripts/quickstart.sh serve
  ./scripts/quickstart.sh site
  ./scripts/quickstart.sh test
  ./scripts/quickstart.sh docker
EOF
}

resolve_python() {
  if [[ -n "${SOVEREIGN_PYTHON:-}" && -x "${SOVEREIGN_PYTHON}" ]]; then
    echo "${SOVEREIGN_PYTHON}"
    return 0
  fi
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    echo "${REPO_ROOT}/.venv/bin/python"
    return 0
  fi
  if [[ -x "/tmp/sebastian-venv/bin/python" ]]; then
    echo "/tmp/sebastian-venv/bin/python"
    return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return 0
  fi
  echo "Error: Python 3.12+ not found. Install Python 3 or set SOVEREIGN_PYTHON." >&2
  return 1
}

cmd_serve() {
  local py_bin
  py_bin="$(resolve_python)"

  if ! "${py_bin}" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
    if command -v python3 >/dev/null 2>&1 && python3 -c "import fastapi, uvicorn" >/dev/null 2>&1; then
      py_bin="$(command -v python3)"
    else
      echo "Error: 'fastapi' and 'uvicorn' are not installed in ${py_bin}." >&2
      echo "Install them with:" >&2
      echo "  ${py_bin} -m pip install -r ${REPO_ROOT}/requirements.txt" >&2
      exit 1
    fi
  fi

  export SOVEREIGN_AUTH_MODE="${SOVEREIGN_AUTH_MODE:-open}"
  export SOVEREIGN_PORT="${PORT}"

  echo "============================================================"
  echo "  Sovereign Agent OS — Live Full-Stack Web App"
  echo "============================================================"
  echo "  Python:       ${py_bin}"
  echo "  Auth mode:    ${SOVEREIGN_AUTH_MODE}"
  echo "  Web UI:       http://127.0.0.1:${PORT}"
  echo "  Health check: http://127.0.0.1:${PORT}/api/health"
  echo "  Audit export: http://127.0.0.1:${PORT}/api/audit/export?format=json"
  echo "============================================================"

  cd "${REPO_ROOT}"
  exec "${py_bin}" -m uvicorn app.main:app --host 127.0.0.1 --port "${PORT}"
}

cmd_site() {
  local py_bin
  py_bin="$(resolve_python)"
  echo "Building static zero-CDN editorial hub..."
  cd "${REPO_ROOT}"
  "${py_bin}" blog/build_site.py
  echo "Static hub built at: ${REPO_ROOT}/blog/site/index.html"
}

cmd_test() {
  local py_bin
  py_bin="$(resolve_python)"
  if ! "${py_bin}" -m pytest --version >/dev/null 2>&1; then
    echo "Error: pytest is not installed in ${py_bin}." >&2
    echo "Install test requirements with: ${py_bin} -m pip install -r ${REPO_ROOT}/requirements.txt" >&2
    exit 1
  fi

  cd "${REPO_ROOT}"
  echo "Running core Sovereign Agent OS test suites..."
  PYTHONPATH="${REPO_ROOT}/topics/coding-agents/v2/src" "${py_bin}" -m pytest -q topics/coding-agents/v2/tests
  PYTHONPATH="${REPO_ROOT}/topics/safe-hpo/code/src" "${py_bin}" -m pytest -q topics/safe-hpo/code/tests --ignore=topics/safe-hpo/code/tests/e2e
  PYTHONPATH="${REPO_ROOT}/topics/architecture-advances-2026/code/src" "${py_bin}" -m pytest -q topics/architecture-advances-2026/code/tests
  PYTHONPATH="${REPO_ROOT}/topics/agent-evals/code/src" "${py_bin}" -m pytest -q topics/agent-evals/code/tests
  PYTHONPATH="${REPO_ROOT}/topics/inference-systems-lab/code/src" "${py_bin}" -m pytest -q topics/inference-systems-lab/code/tests
  if "${py_bin}" -c "import torch" 2>/dev/null; then
    PYTHONPATH="${REPO_ROOT}/topics/rlvr-grpo-lab/code/src" "${py_bin}" -m pytest -q topics/rlvr-grpo-lab/code/tests
  else
    echo "Note: optional 'torch' not installed; skipping torch-dependent test_harness_grpo_ablation.py."
    PYTHONPATH="${REPO_ROOT}/topics/rlvr-grpo-lab/code/src" "${py_bin}" -m pytest -q topics/rlvr-grpo-lab/code/tests --ignore=topics/rlvr-grpo-lab/code/tests/test_harness_grpo_ablation.py
  fi

  if [[ -f "${REPO_ROOT}/app/tests/test_api.py" ]]; then
    echo "Running Sovereign Agent OS Web App API tests..."
    "${py_bin}" -m pytest -q app/tests/test_api.py
  else
    echo "Note: app/tests/test_api.py not found yet; skipping web API suite."
  fi
}

cmd_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    echo "Error: docker CLI not found on PATH." >&2
    exit 1
  fi
  cd "${REPO_ROOT}"
  echo "Launching Sovereign Agent OS via Docker Compose on port ${PORT}..."
  exec docker compose up --build
}

main() {
  local cmd="${1:-serve}"
  case "${cmd}" in
    serve)
      cmd_serve
      ;;
    site)
      cmd_site
      ;;
    test)
      cmd_test
      ;;
    docker)
      cmd_docker
      ;;
    -h|--help|help)
      usage
      ;;
    *)
      echo "Unknown command: ${cmd}" >&2
      echo >&2
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
