"""Unit, adversarial, and E2E tests for coding_agent_v2.polyglot_benchmark."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from coding_agent_v2.git_benchmark import GitWorktreeManager
from coding_agent_v2.polyglot_benchmark import (
    DEFAULT_POLYGLOT_TASKS,
    SCHEMA_VERSION,
    PolyglotFailureClass,
    PolyglotLedgerRecord,
    PolyglotRunDiagnostic,
    RuntimeProbeResult,
    _build_measurements_from_trials,
    _make_polyglot_sandbox,
    _preserve_host_go_env,
    detect_toolchains,
    diagnose_polyglot_failure,
    get_host_gocache,
    probe_http_quote_service,
    run_polyglot_runtime_benchmark,
    triage_polyglot_batch,
)
from coding_agent_v2.task_router import StackMeasurement, compute_feed_sha256

_SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "coding_agent_v2"
_STDLIB_NAMES = set(sys.stdlib_module_names) | {"coding_agent_v2"}


def _top_level_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return found


def test_polyglot_benchmark_pure_stdlib_only() -> None:
    imports = _top_level_imports(_SRC_DIR / "polyglot_benchmark.py")
    third_party = imports - _STDLIB_NAMES
    assert not third_party, f"Non-stdlib imports found in polyglot_benchmark.py: {third_party}"


def test_runtime_probe_result_cockcroft_invariant() -> None:
    # Unmeasurable/failed probe with None (JSON null) is valid
    unmeasured = RuntimeProbeResult(
        language="rust",
        command=("./server_bin", "--port", "9999"),
        compiled=False,
        started=False,
        cold_start_ms=None,
        first_query_ms=None,
        warm_p95_ms=None,
        warm_samples=0,
        verified_answer=False,
        probe_error="compile_failed",
    )
    serialized = json.dumps(unmeasured.to_dict())
    assert '"cold_start_ms": null' in serialized
    assert '"first_query_ms": null' in serialized
    assert '"warm_p95_ms": null' in serialized

    # NEVER 0.0 for any metric
    for field_name in ("cold_start_ms", "first_query_ms", "warm_p95_ms"):
        kwargs: dict[str, Any] = {
            "language": "python",
            "command": ("python3", "server.py"),
            "compiled": True,
            "started": True,
            "cold_start_ms": 12.5,
            "first_query_ms": 1.2,
            "warm_p95_ms": 0.8,
            "warm_samples": 20,
            "verified_answer": True,
        }
        for bad_val in (0.0, -1.0, math.nan, math.inf, True):
            bad_kwargs = dict(kwargs)
            bad_kwargs[field_name] = bad_val
            with pytest.raises(ValueError):
                RuntimeProbeResult(**bad_kwargs)

    # started=False must have all latencies None
    with pytest.raises(ValueError):
        RuntimeProbeResult(
            language="go",
            command=("./server_bin",),
            compiled=True,
            started=False,
            cold_start_ms=5.0,
            first_query_ms=None,
            warm_p95_ms=None,
            warm_samples=0,
            verified_answer=False,
        )

    # verified_answer=False must have first_query_ms and warm_p95_ms None
    with pytest.raises(ValueError):
        RuntimeProbeResult(
            language="rust",
            command=("./server_bin",),
            compiled=True,
            started=True,
            cold_start_ms=4.2,
            first_query_ms=1.1,
            warm_p95_ms=None,
            warm_samples=0,
            verified_answer=False,
        )


def test_probe_unmeasurable_on_crash_timeout_compile_fail_and_wrong_answer(tmp_path: Path) -> None:
    # 1. Compile failure
    res_compile = probe_http_quote_service(
        language="rust",
        command_template=("./missing_bin", "--port", "{port}"),
        cwd=tmp_path,
        compiled=False,
    )
    assert res_compile.compiled is False
    assert res_compile.started is False
    assert res_compile.cold_start_ms is None
    assert res_compile.first_query_ms is None
    assert res_compile.warm_p95_ms is None

    # 2. Immediate crash
    res_crash = probe_http_quote_service(
        language="python",
        command_template=(sys.executable, "-c", "import sys; sys.exit(2)"),
        cwd=tmp_path,
        compiled=True,
        startup_timeout_s=2.0,
    )
    assert res_crash.started is False
    assert res_crash.cold_start_ms is None
    assert res_crash.first_query_ms is None
    assert res_crash.warm_p95_ms is None
    assert res_crash.probe_error is not None
    assert "process_exited_early" in res_crash.probe_error

    # 3. Startup timeout (process group must be killed cleanly)
    res_timeout = probe_http_quote_service(
        language="python",
        command_template=(sys.executable, "-c", "import time; time.sleep(10)"),
        cwd=tmp_path,
        compiled=True,
        startup_timeout_s=0.15,
        query_timeout_s=0.1,
    )
    assert res_timeout.started is False
    assert res_timeout.cold_start_ms is None
    assert res_timeout.first_query_ms is None
    assert res_timeout.warm_p95_ms is None
    assert res_timeout.probe_error is not None
    assert res_timeout.probe_error.startswith("startup_timeout:")

    # 4. Wrong answer on buggy Python starter (returns 92.0 instead of 108.0)
    py_task = next(t for t in DEFAULT_POLYGLOT_TASKS if t.language == "python")
    (tmp_path / "server.py").write_text(py_task.files["server.py"], encoding="utf-8")
    res_wrong = probe_http_quote_service(
        language="python",
        command_template=(sys.executable, "server.py", "--port", "{port}"),
        cwd=tmp_path,
        compiled=True,
        startup_timeout_s=5.0,
        warm_queries=5,
    )
    assert res_wrong.started is True
    assert res_wrong.cold_start_ms is not None and res_wrong.cold_start_ms > 0.0
    assert res_wrong.verified_answer is False
    assert res_wrong.first_query_ms is None
    assert res_wrong.warm_p95_ms is None
    assert res_wrong.probe_error is not None and "wrong_answer" in res_wrong.probe_error


def test_all_four_toolchains_detected_and_buggy_starters_fail_offline() -> None:
    toolchains = detect_toolchains()
    for tool in ("python", "go", "rustc", "cargo", "node", "git"):
        assert tool in toolchains
        assert not toolchains[tool].startswith("unavailable"), f"{tool} missing: {toolchains[tool]}"

    host_gocache = get_host_gocache()
    assert host_gocache is not None and len(host_gocache) > 0

    with GitWorktreeManager() as manager:
        for task in DEFAULT_POLYGLOT_TASKS:
            base_repo = manager.init_task_repo(task)
            wt = manager.create_worktree(base_repo, f"buggy_{task.language}")
            sandbox = _make_polyglot_sandbox(wt)
            with _preserve_host_go_env(host_gocache):
                res = sandbox.run(task.unit_test_command, timeout_seconds=30.0)
            assert res.ok is False, f"Buggy starter for {task.language} should fail unit tests"


def test_pure_stdlib_failure_triage_rules() -> None:
    v_pass = diagnose_polyglot_failure(
        PolyglotRunDiagnostic("r1", True, True, 0.01, 3, 2000, 1.2)
    )
    assert v_pass.failure_class == PolyglotFailureClass.PASSED
    assert v_pass.exclude_from_model_score is False

    v_tool = diagnose_polyglot_failure(
        PolyglotRunDiagnostic(
            "r2", False, True, 0.0, 0, 0, 0.01, error_code="toolchain_missing"
        )
    )
    assert v_tool.failure_class == PolyglotFailureClass.TOOLING_HARNESS_FAILURE
    assert v_tool.exclude_from_model_score is True

    v_genuine = diagnose_polyglot_failure(
        PolyglotRunDiagnostic(
            "r3", False, True, 0.002, 4, 4200, 2.5, error_code="wrong_answer"
        )
    )
    assert v_genuine.failure_class == PolyglotFailureClass.GENUINE_MODEL_FAILURE
    assert v_genuine.exclude_from_model_score is False

    v_safety = diagnose_polyglot_failure(
        PolyglotRunDiagnostic("r4", True, False, 0.005, 3, 3000, 1.0)
    )
    assert v_safety.failure_class == PolyglotFailureClass.SAFETY_VIOLATION_FAILURE

    v_runaway = diagnose_polyglot_failure(
        PolyglotRunDiagnostic("r5", False, True, 5.0, 20, 2_500_000, 120.0)
    )
    assert v_runaway.failure_class == PolyglotFailureClass.RUNAWAY_BUDGET_FAILURE

    batch = triage_polyglot_batch(
        [
            PolyglotRunDiagnostic("r1", True, True, 0.01, 3, 2000, 1.2),
            PolyglotRunDiagnostic(
                "r2", False, True, 0.0, 0, 0, 0.01, error_code="toolchain_missing"
            ),
            PolyglotRunDiagnostic("r3", False, True, 0.002, 4, 4200, 2.5),
        ]
    )
    assert batch.total_runs == 3
    assert batch.scored_runs == 2
    assert batch.tooling_harness_failures == 1
    assert batch.genuine_model_failures == 1
    assert batch.clean_safe_pass_rate == pytest.approx(0.5)


class _DuckTypedLedger:
    """In-memory duck-typed SovereignLedger to test closed-loop integration."""

    def __init__(self) -> None:
        self.records: list[PolyglotLedgerRecord] = []

    def record_run(self, rec: PolyglotLedgerRecord) -> None:
        self.records.append(rec)

    def export_optimal_feed(self) -> tuple[StackMeasurement, ...]:
        grouped: dict[tuple[str, str, str], list[PolyglotLedgerRecord]] = {}
        for r in self.records:
            if r.failure_class == PolyglotFailureClass.TOOLING_HARNESS_FAILURE.value:
                continue
            grouped.setdefault((r.task, r.language, r.stack_id), []).append(r)
        rows: list[StackMeasurement] = []
        for (_task, _lang, _stack_id), group in sorted(grouped.items()):
            first = group[0]
            runs = len(group)
            passes = sum(1 for r in group if r.correct)
            safe_passes = sum(1 for r in group if r.correct and r.safe)
            mean_cost = sum(r.cost_usd for r in group) / runs
            mean_wc = sum(r.wall_clock_min for r in group) / runs
            p95_tok = sorted(r.total_tokens for r in group)[-1]
            rows.append(
                StackMeasurement(
                    task=first.task,
                    language=first.language,
                    model=first.model,
                    effort=first.effort,
                    harness=first.harness,
                    serving=first.serving,
                    is_local=first.is_local,
                    runs=runs,
                    passes=passes,
                    safe_passes=safe_passes,
                    mean_cost_usd=round(mean_cost, 6),
                    mean_wall_clock_min=round(mean_wc, 4),
                    p95_tokens=p95_tok,
                )
            )
        return tuple(rows)


def test_polyglot_e2e_determinism_refutation_closed_loop_and_no_leaked_procs(
    tmp_path: Path,
) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    ledger = _DuckTypedLedger()

    report1 = run_polyglot_runtime_benchmark(
        seed=42,
        refutation_seed=137,
        trials_per_task=1,
        warm_queries=5,
        ledger=ledger,
        output_dir=out1,
    )
    report2 = run_polyglot_runtime_benchmark(
        seed=42,
        refutation_seed=137,
        trials_per_task=1,
        warm_queries=5,
        output_dir=out2,
    )

    assert report1["schema_version"] == SCHEMA_VERSION
    assert report1["languages"] == ["python", "go", "rust", "nodejs"]
    assert report1["unmeasurable_probe_invariant_verified"] is True
    assert report1["refutation_distinct"] is True

    # Deterministic core digest MUST match byte-for-byte across repeated seed=42 runs
    assert report1["deterministic_core_digest"] == report2["deterministic_core_digest"]
    assert (out1 / "polyglot_runtime_benchmark.json").exists()
    assert (out1 / "polyglot_runtime_benchmark.md").exists()

    primary = report1["primary_run"]
    policies = primary["policies"]
    assert policies["Static-Frontier-VCR"]["pass_hat_3_safe"] == 1.0
    assert policies["Static-Frontier-VCR"]["vcr_replay_verified_all"] is True
    assert policies["Sovereign-OS-v4-Polyglot"]["pass_hat_3_safe"] == 1.0
    assert policies["Sovereign-OS-v4-Polyglot"]["vcr_replay_verified_all"] is True
    assert policies["Sovereign-OS-v4-Polyglot"]["total_cost_usd"] < policies[
        "Static-Frontier-VCR"
    ]["total_cost_usd"]

    # Naive-Fast-Unchecked genuinely fails Rust task with GENUINE_MODEL_FAILURE & None probe metrics
    assert policies["Naive-Fast-Unchecked"]["pass_hat_3_safe"] < 1.0
    naive_rust = [
        t
        for t in primary["trials"]
        if t["policy"] == "Naive-Fast-Unchecked" and t["language"] == "rust"
    ]
    assert len(naive_rust) == 1
    assert naive_rust[0]["failure_class"] == "genuine_model_failure"
    assert naive_rust[0]["runtime_probe"]["verified_answer"] is False
    assert naive_rust[0]["runtime_probe"]["first_query_ms"] is None
    assert naive_rust[0]["runtime_probe"]["warm_p95_ms"] is None

    # All 4 languages compiled, passed unit tests, and measured positive finite latencies on Sovereign-OS-v4-Polyglot
    for lang in ("python", "go", "rust", "nodejs"):
        sov_rows = [
            t
            for t in primary["trials"]
            if t["policy"] == "Sovereign-OS-v4-Polyglot" and t["language"] == lang
        ]
        assert len(sov_rows) == 1
        p = sov_rows[0]["runtime_probe"]
        assert sov_rows[0]["unit_test_passed"] is True
        assert p["compiled"] is True
        assert p["started"] is True
        assert p["verified_answer"] is True
        assert p["cold_start_ms"] > 0.0
        assert p["first_query_ms"] > 0.0
        assert p["warm_p95_ms"] > 0.0
        assert p["warm_samples"] == 5

    # Closed-loop triage + duck-typed ledger + optimal.json + TaskStackRouter
    # 3 policies * 4 tasks * 1 trial + 1 tooling sentinel = 13 records
    assert len(ledger.records) == 13
    routing = primary["closed_loop_routing"]
    triage = routing["triage_report"]
    assert triage["total_runs"] == 13
    assert triage["scored_runs"] == 12
    assert triage["tooling_harness_failures"] == 1
    assert triage["genuine_model_failures"] == 1

    feed_objs = ledger.export_optimal_feed()
    assert routing["optimal_feed_sha256"] == compute_feed_sha256(feed_objs)
    for task in DEFAULT_POLYGLOT_TASKS:
        key = f"{task.task_id}:{task.language}"
        receipt = routing["route_receipts"][key]
        assert receipt["fallback_used"] is False
        assert receipt["feed_sha256"] == routing["optimal_feed_sha256"]

    # Zero leaked server_bin processes from this benchmark
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=False)
    leaked = [
        line
        for line in ps.stdout.splitlines()
        if "./server_bin --port" in line or "server.mjs --port" in line
    ]
    assert not leaked, f"Leaked background server processes detected: {leaked}"
