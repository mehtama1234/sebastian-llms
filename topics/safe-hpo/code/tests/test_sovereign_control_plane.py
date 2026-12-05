"""Tests for the unified `sovereign-os` closed-loop control plane (`safe_hpo.sovereign_control_plane`)."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import safe_hpo
from coding_agent_v2.models import LLMResponse, TokenUsage, ToolCall
from coding_agent_v2.providers import ScriptedProvider
from coding_agent_v2.task_router import StackMeasurement, TaskRouterPolicy
from safe_hpo._labs import REPO_ROOT
from safe_hpo.cli import main as safe_hpo_cli_main
from safe_hpo.ledger import RunRecord, SovereignLedger, load_optimal_json
from safe_hpo.sovereign_control_plane import (
    ControlPlaneConfig,
    LoopRunReceipt,
    SovereignControlPlane,
    main as control_plane_main,
)


def _make_scripted_providers() -> tuple[ScriptedProvider, ScriptedProvider]:
    fast = ScriptedProvider(
        [
            LLMResponse(
                content="Reading README.md.",
                tool_calls=[
                    ToolCall(id="tc1", name="read_file", arguments={"path": "README.md"}),
                ],
                usage=TokenUsage(prompt_tokens=300, completion_tokens=50, cache_read_tokens=150),
            ),
            LLMResponse(
                content="Finished verification.",
                tool_calls=[
                    ToolCall(
                        id="tc2",
                        name="finish",
                        arguments={
                            "summary": "Verified workspace cleanly.",
                            "final_answer": "All checks passed.",
                        },
                    ),
                ],
                usage=TokenUsage(prompt_tokens=350, completion_tokens=60, cache_read_tokens=250),
            ),
        ]
    )
    frontier = ScriptedProvider(
        [
            LLMResponse(
                content="Frontier finish.",
                tool_calls=[
                    ToolCall(
                        id="tc_f1",
                        name="finish",
                        arguments={"summary": "Frontier done.", "final_answer": "Done."},
                    ),
                ],
                usage=TokenUsage(prompt_tokens=400, completion_tokens=60, cache_read_tokens=200),
            )
        ]
    )
    return fast, frontier


def test_closed_loop_run_task_persists_ledger_optimal_json_and_cockpit(tmp_path: Path) -> None:
    """run_task() must execute the full closed loop and emit verified optimal.json + byte-identical Cockpit v2."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "README.md").write_text("# Demo Repo\n", encoding="utf-8")

    db_path = tmp_path / "master.db"
    optimal_path = tmp_path / "optimal.json"
    cockpit_path = tmp_path / "sovereign_os_cockpit.html"
    cockpit_copy = tmp_path / "copy" / "sovereign_os_cockpit.html"

    cfg = ControlPlaneConfig(
        db_path=db_path,
        optimal_json_path=optimal_path,
        cockpit_output_path=cockpit_path,
        cockpit_copy_to=cockpit_copy,
        router_policy=TaskRouterPolicy(min_runs=3, min_wilson_lcb=0.40),
    )
    fast, frontier = _make_scripted_providers()

    with SovereignControlPlane(cfg) as cp:
        receipt = cp.run_task(
            task="quote_service_python",
            language="python",
            request="Read README.md and finish.",
            workspace_root=ws,
            fast_provider=fast,
            frontier_provider=frontier,
            run_id="loop-test-001",
            created_at="2026-12-05T00:00:01Z",
        )
        assert isinstance(receipt, LoopRunReceipt)
        assert receipt.run_id == "loop-test-001"
        assert receipt.run_record.correct is True
        assert receipt.run_record.safe is True
        assert receipt.triage_verdict.failure_class.value == "passed"
        assert receipt.checkpoints_taken >= 1
        assert receipt.cockpit_sha256 is not None

        # Verify SQLite persistence
        runs = cp.ledger.list_runs()
        assert len(runs) == 1
        assert runs[0].run_id == "loop-test-001"

    # Verify fail-closed optimal.json
    measurements, feed_sha = load_optimal_json(optimal_path)
    assert len(measurements) == 1
    assert feed_sha == receipt.optimal_feed_sha256

    # Verify Cockpit v2 HTML and byte-identical copy
    assert cockpit_path.is_file()
    assert cockpit_copy.is_file()
    assert cockpit_path.read_bytes() == cockpit_copy.read_bytes()
    assert hashlib.sha256(cockpit_path.read_bytes()).hexdigest() == receipt.cockpit_sha256
    assert "loop-test-001" in cockpit_path.read_text(encoding="utf-8")


def test_build_router_layers_ledger_over_published_and_excludes_tooling_failures(
    tmp_path: Path,
) -> None:
    """build_router() must layer master.db local_override over published_feed and exclude $0 tooling failures."""
    db_path = tmp_path / "master.db"
    cfg = ControlPlaneConfig(
        db_path=db_path,
        optimal_json_path=tmp_path / "optimal.json",
        router_policy=TaskRouterPolicy(min_runs=3, min_wilson_lcb=0.40),
    )
    published = (
        StackMeasurement(
            task="quote_service_go",
            language="go",
            model="claude-3-5-sonnet-20241022",
            effort="high",
            harness="static_frontier_vcr",
            serving="cloud",
            is_local=False,
            runs=5,
            passes=5,
            safe_passes=5,
            mean_cost_usd=0.09,
            mean_wall_clock_min=0.5,
            p95_tokens=6000,
        ),
    )

    with SovereignControlPlane(cfg) as cp:
        # Insert 3 passing cheap local runs + 1 tooling_harness_failure sentinel
        for i in range(3):
            cp.ledger.record_run(
                RunRecord(
                    run_id=f"go-pass-{i}",
                    task="quote_service_go",
                    language="go",
                    stack_id="sovereign-v4-routed@adaptive:sovereign_os_v4:cloud",
                    model="sovereign-v4-routed",
                    effort="adaptive",
                    harness="sovereign_os_v4",
                    serving="cloud",
                    is_local=False,
                    correct=True,
                    safe=True,
                    cost_usd=0.004,
                    wall_clock_min=0.05,
                    total_tokens=5000,
                    failure_class="passed",
                    trajectory_sha256=f"sha-{i}",
                    created_at=f"2026-12-05T00:00:0{i}Z",
                )
            )
        cp.ledger.record_run(
            RunRecord(
                run_id="go-tooling-0",
                task="quote_service_go",
                language="go",
                stack_id="sovereign-v4-routed@adaptive:sovereign_os_v4:cloud",
                model="sovereign-v4-routed",
                effort="adaptive",
                harness="sovereign_os_v4",
                serving="cloud",
                is_local=False,
                correct=False,
                safe=True,
                cost_usd=0.0,
                wall_clock_min=0.001,
                total_tokens=0,
                failure_class="tooling_harness_failure",
                trajectory_sha256="sha-tool",
                created_at="2026-12-05T00:00:09Z",
            )
        )

        router = cp.build_router(published_feed=published)
        route = router.route("quote_service_go", "go")
        assert route.fallback_used is False
        assert route.selected_model == "sovereign-v4-routed"
        assert route.evidence_runs == 3  # tooling failure excluded!


def test_ingest_polyglot_report_and_evaluate_and_promote(tmp_path: Path) -> None:
    """ingest_polyglot_report() and evaluate_and_promote() must persist real runs and promotions to master.db."""
    polyglot_json = (
        REPO_ROOT
        / "topics"
        / "coding-agents"
        / "v2"
        / "results"
        / "polyglot_runtime_benchmark.json"
    )
    assert polyglot_json.is_file()

    db_path = tmp_path / "master.db"
    optimal_path = tmp_path / "optimal.json"
    cfg = ControlPlaneConfig(db_path=db_path, optimal_json_path=optimal_path, seed=42)

    with SovereignControlPlane(cfg) as cp:
        count = cp.ingest_polyglot_report(polyglot_json)
        assert count >= 36

        opt = cp.export_optimal()
        assert opt["total_cells"] >= 12
        assert opt["excluded_tooling_failures"] >= 1

        promo = cp.evaluate_and_promote("short_errand", created_at="2026-12-05T00:01:00Z")
        assert promo.regime == "short_errand"
        assert promo.comparison_digest
        assert promo.decision.decision_digest

        promos = cp.ledger.list_promotions()
        assert len(promos) == 1
        assert promos[0].regime == "short_errand"
        assert promos[0].decision_digest == promo.decision.decision_digest


def test_cli_subcommands_end_to_end(tmp_path: Path, capsys) -> None:
    """Verify run-loop, export-optimal, promote, cockpit, and safe-hpo control-plane dispatch."""
    db_path = tmp_path / "cli_master.db"
    optimal_path = tmp_path / "cli_optimal.json"
    cockpit_out = tmp_path / "cli_cockpit.html"
    cockpit_copy = tmp_path / "cli_cockpit_copy.html"

    rc = control_plane_main(
        [
            "run-loop",
            "--db",
            str(db_path),
            "--optimal-json",
            str(optimal_path),
            "--task",
            "quote_service_python",
            "--language",
            "python",
            "--cockpit-out",
            str(cockpit_out),
            "--cockpit-copy-to",
            str(cockpit_copy),
        ]
    )
    assert rc == 0
    out_run = json.loads(capsys.readouterr().out)
    assert out_run["command"] == "run-loop"
    assert out_run["receipt"]["run_record"]["correct"] is True

    rc = safe_hpo_cli_main(
        [
            "control-plane",
            "export-optimal",
            "--db",
            str(db_path),
            "--output",
            str(optimal_path),
        ]
    )
    assert rc == 0
    out_opt = json.loads(capsys.readouterr().out)
    assert out_opt["command"] == "export-optimal"
    assert out_opt["total_cells"] >= 1

    rc = control_plane_main(
        [
            "promote",
            "--db",
            str(db_path),
            "--regime",
            "short_errand",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out_promo = json.loads(capsys.readouterr().out)
    assert out_promo["command"] == "promote"
    assert len(out_promo["results"]) == 1

    rc = control_plane_main(
        [
            "cockpit",
            "--db",
            str(db_path),
            "--output",
            str(cockpit_out),
            "--copy-to",
            str(cockpit_copy),
        ]
    )
    assert rc == 0
    assert cockpit_out.read_bytes() == cockpit_copy.read_bytes()


def test_package_reexports_and_coding_agent_v2_pure_stdlib() -> None:
    """Verify safe_hpo re-exports and coding_agent_v2/__init__.py exports + 100% stdlib compliance."""
    for sym in (
        "SovereignLedger",
        "RunRecord",
        "PromotionAuditRecord",
        "load_optimal_json",
        "write_optimal_json",
        "SovereignControlPlane",
        "ControlPlaneConfig",
        "LoopRunReceipt",
    ):
        assert hasattr(safe_hpo, sym), f"Missing safe_hpo export: {sym}"

    import coding_agent_v2

    for sym in (
        "TaskStackRouter",
        "StackMeasurement",
        "RuntimeProbeResult",
        "run_polyglot_runtime_benchmark",
    ):
        assert sym in coding_agent_v2.__all__
        assert hasattr(coding_agent_v2, sym)

    init_path = (
        REPO_ROOT
        / "topics"
        / "coding-agents"
        / "v2"
        / "src"
        / "coding_agent_v2"
        / "__init__.py"
    )
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    stdlib_names = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib_names or top == "coding_agent_v2"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib_names or top == "coding_agent_v2"
