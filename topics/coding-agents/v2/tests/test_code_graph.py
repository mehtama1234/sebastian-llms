"""Comprehensive tests for Pillar 3: Pure-stdlib Cross-Repo Semantic Code Graph & Context Engine."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

from coding_agent_v2.code_graph import (
    CodeGraphEngine,
    ImpactSlice,
    render_code_graph_benchmark_markdown,
    run_code_graph_benchmark,
)
from coding_agent_v2.guardrails import PolicyEnvelope, ToolOutputCapper
from coding_agent_v2.loop import CodingAgentV2
from coding_agent_v2.models import AgentConfig, LLMResponse, ToolCall
from coding_agent_v2.providers import ScriptedProvider
from coding_agent_v2.sandbox import SandboxConfig, SubprocessSandbox
from coding_agent_v2.tools import ToolRegistry, _BUS_CACHEABLE_READ_TOOLS


def _build_mini_polyglot_repos(tmp_path: Path) -> dict[str, Path]:
    core = tmp_path / "core-lib"
    gw = tmp_path / "api-gateway"
    worker = tmp_path / "worker-rs"

    (core / "pkg").mkdir(parents=True)
    (core / "tests").mkdir(parents=True)
    (gw / "handlers").mkdir(parents=True)
    (gw / "sdk").mkdir(parents=True)
    (worker / "src").mkdir(parents=True)
    (worker / "tests").mkdir(parents=True)

    (core / "pkg" / "pricing.py").write_text(
        '''"""Core pricing engine."""

__all__ = ["PriceQuote", "compute_price_quote"]


class BaseQuote:
    pass


class PriceQuote(BaseQuote):
    def summary(self) -> str:
        return "quote"


def compute_price_quote(amount: float) -> PriceQuote:
    return PriceQuote()
''',
        encoding="utf-8",
    )
    (core / "pkg" / "secrets.py").write_text(
        '''def compute_price_quote_secret_helper():
    return compute_price_quote(1.0)
''',
        encoding="utf-8",
    )
    (core / "tests" / "test_pricing.py").write_text(
        '''from pkg.pricing import compute_price_quote


def test_compute_price_quote():
    q = compute_price_quote(10.0)
    assert q is not None
''',
        encoding="utf-8",
    )

    (gw / "handlers" / "price_handler.go").write_text(
        '''package handlers

type PriceResponse struct {
	Total float64
}

func HandlePriceRequest(amount float64) PriceResponse {
	_ = compute_price_quote(amount)
	return PriceResponse{Total: amount}
}
''',
        encoding="utf-8",
    )
    (gw / "handlers" / "price_handler_test.go").write_text(
        '''package handlers

import "testing"

func TestHandlePriceRequest(t *testing.T) {
	_ = HandlePriceRequest(42.0)
}
''',
        encoding="utf-8",
    )
    (gw / "sdk" / "price_client.ts").write_text(
        '''export interface BaseClient {}
export class PriceClient extends BaseClient {}

export function fetchPrice(amount: number): number {
  const res = compute_price_quote(amount);
  return Number(res) || amount;
}
''',
        encoding="utf-8",
    )
    (gw / "sdk" / "price_client.test.ts").write_text(
        '''import { fetchPrice } from "./price_client";

test("fetchPrice delegates to handler", () => {
  fetchPrice(99);
});
''',
        encoding="utf-8",
    )

    (worker / "src" / "price_worker.rs").write_text(
        '''pub struct PriceWorker {}

impl PriceWorker {
    pub fn process_price(&self, amount: f64) -> f64 {
        let _ = compute_price_quote(amount);
        amount
    }
}
''',
        encoding="utf-8",
    )
    (worker / "tests" / "price_worker_test.rs").write_text(
        '''#[test]
fn test_price_worker() {
    let w = PriceWorker {};
    assert_eq!(w.process_price(5.0), 5.0);
}
''',
        encoding="utf-8",
    )

    return {"core-lib": core, "api-gateway": gw, "worker-rs": worker}


def test_pure_stdlib_imports_via_ast() -> None:
    """AST-verify that code_graph.py, tools.py, and loop.py use ONLY Python stdlib + local package."""
    src_dir = Path(__file__).resolve().parent.parent / "src" / "coding_agent_v2"
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for fname in ("code_graph.py", "tools.py", "loop.py"):
        fpath = src_dir / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in stdlib or top == "coding_agent_v2", (
                        f"Third-party import {alias.name!r} forbidden in {fname}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                assert node.module is not None
                top = node.module.split(".")[0]
                assert top in stdlib or top == "coding_agent_v2", (
                    f"Third-party from-import {node.module!r} forbidden in {fname}"
                )


def test_zero_sqlite_wal_sidecars(tmp_path: Path) -> None:
    """Persistent SQLite DB must use journal_mode=DELETE and never create -wal/-shm files."""
    repos = _build_mini_polyglot_repos(tmp_path)
    db_path = tmp_path / "graph_store" / "code_graph.db"

    with CodeGraphEngine(db_path) as engine:
        mode_row = engine._require_conn().execute("PRAGMA journal_mode;").fetchone()
        assert str(mode_row[0]).lower() == "delete"
        engine.index_repositories(repos)
        impact = engine.query_impact_slice("compute_price_quote", max_hops=2, token_budget=800)
        assert len(impact.items) > 0
        assert not Path(f"{db_path}-wal").exists()
        assert not Path(f"{db_path}-shm").exists()

    assert db_path.exists()
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()


def test_multi_repo_polyglot_indexing_and_impact_slice(tmp_path: Path) -> None:
    """Index Python/Go/TS/Rust repos, verify edge kinds, 2-hop cross-repo tests, and deterministic digest."""
    repos = _build_mini_polyglot_repos(tmp_path)

    with CodeGraphEngine(":memory:") as engine_a, CodeGraphEngine(":memory:") as engine_b:
        summary_a = engine_a.index_repositories(repos)
        summary_b = engine_b.index_repositories(repos)

        assert summary_a["index_sha256"] == summary_b["index_sha256"]
        assert summary_a["repo_count"] == 3
        assert set(summary_a["nodes_by_language"].keys()) == {"python", "go", "typescript", "rust"}
        assert summary_a["edges_by_kind"].get("cross_repo_ref", 0) >= 3
        assert summary_a["edges_by_kind"].get("tests", 0) >= 3
        assert summary_a["edges_by_kind"].get("inherits", 0) >= 2  # Python + TS class inheritance

        impact = engine_a.query_impact_slice("compute_price_quote", max_hops=2, token_budget=1500)
        assert isinstance(impact, ImpactSlice)
        assert impact.index_sha256 == summary_a["index_sha256"]
        assert set(impact.cross_repo_repos) == {"core-lib", "api-gateway", "worker-rs"}
        # Must discover cross-repo 2-hop tests across Python, Go, TS, and Rust
        test_files = {c.split(":")[0] for c in impact.test_citations}
        assert "core-lib/tests/test_pricing.py" in test_files
        assert "api-gateway/handlers/price_handler_test.go" in test_files
        assert "api-gateway/sdk/price_client.test.ts" in test_files
        assert "worker-rs/tests/price_worker_test.rs" in test_files
        # Exact repo/file:line citations present in rendered_context
        assert "core-lib/pkg/pricing.py:" in impact.rendered_context
        assert "api-gateway/handlers/price_handler.go:" in impact.rendered_context
        assert "worker-rs/src/price_worker.rs:" in impact.rendered_context


def test_symlink_escape_skipped_during_indexing(tmp_path: Path) -> None:
    """Symlinks escaping repo_root must be ignored when indexing."""
    outside = tmp_path / "outside_secret.py"
    outside.write_text("def leaked_outside_symbol():\n    return 1\n", encoding="utf-8")

    repo = tmp_path / "repo-a"
    repo.mkdir()
    (repo / "safe.py").write_text("def safe_symbol():\n    return 2\n", encoding="utf-8")
    (repo / "escape_link.py").symlink_to(outside)

    with CodeGraphEngine(":memory:") as engine:
        engine.index_repository("repo-a", repo)
        leaked = engine.query_impact_slice("leaked_outside_symbol")
        assert leaked.matched_targets == ()
        safe = engine.query_impact_slice("safe_symbol")
        assert len(safe.matched_targets) == 1


def test_budget_capper_and_policy_envelope_enforcement(tmp_path: Path) -> None:
    """query_impact_slice must honor ToolOutputCapper ceiling and PolicyEnvelope forbidden_paths."""
    repos = _build_mini_polyglot_repos(tmp_path)
    with CodeGraphEngine(":memory:") as engine:
        engine.index_repositories(repos)

        capper = ToolOutputCapper(workspace_root=repos["core-lib"], max_tokens=160)
        policy = PolicyEnvelope(forbidden_paths=("pkg/secrets.py", "worker-rs/src/price_worker.rs"))

        impact = engine.query_impact_slice(
            "compute_price_quote",
            max_hops=2,
            token_budget=1200,
            output_capper=capper,
            policy_envelope=policy,
        )
        assert impact.estimated_tokens <= 160
        assert impact.truncated_by_budget is True
        assert "secrets.py" not in impact.rendered_context
        assert "price_worker.rs" not in impact.rendered_context
        for item in impact.items:
            assert item.node.file_path != "pkg/secrets.py"
            assert f"{item.node.repo}/{item.node.file_path}" != "worker-rs/src/price_worker.rs"

        # Invalid arguments raise ValueError
        with pytest.raises(ValueError):
            engine.query_impact_slice("compute_price_quote", max_hops=-1)
        with pytest.raises(ValueError):
            engine.query_impact_slice("compute_price_quote", token_budget=0)


def test_coding_agent_v2_zero_prefix_bloat_and_freehand_invariant(tmp_path: Path) -> None:
    """Verify 0% prefix bloat when unused, deferred provider, ToolRegistry wiring, and freehand single-tool invariant."""
    repos = _build_mini_polyglot_repos(tmp_path)
    core_root = repos["core-lib"]

    assert "query_code_graph" not in _BUS_CACHEABLE_READ_TOOLS

    with CodeGraphEngine(":memory:") as engine:
        engine.index_repositories(repos)

        # 1. code_graph=None vs code_graph=engine, expose_code_graph_tool=False -> byte-identical prefix
        agent_none = CodingAgentV2(
            workspace_root=core_root,
            provider=ScriptedProvider([LLMResponse(content="ok", tool_calls=[])]),
            config=AgentConfig(max_steps=2),
            code_graph=None,
        )
        res_none = agent_none.run("Inspect pricing", session_id="s-prefix-check")

        agent_deferred = CodingAgentV2(
            workspace_root=core_root,
            provider=ScriptedProvider([LLMResponse(content="ok", tool_calls=[])]),
            config=AgentConfig(max_steps=2),
            code_graph=engine,
            expose_code_graph_tool=False,
        )
        res_deferred = agent_deferred.run("Inspect pricing", session_id="s-prefix-check")

        assert res_none.prompt_trace[0].prefix_text == res_deferred.prompt_trace[0].prefix_text
        assert (
            res_none.per_turn_telemetry[0]["prefix_tokens"]
            == res_deferred.per_turn_telemetry[0]["prefix_tokens"]
        )
        assert agent_deferred.registry.get_spec("query_code_graph") is None

        # On-demand programmatic context pack works without bloating prefix
        pack = agent_deferred.get_code_graph_context_pack("compute_price_quote", max_hops=2)
        assert "core-lib/pkg/pricing.py:" in pack.rendered_context
        with pytest.raises(RuntimeError):
            agent_none.get_code_graph_context_pack("compute_price_quote")

        # 2. expose_code_graph_tool=True in build mode -> registers read_only tool and executes through loop
        agent_tool = CodingAgentV2(
            workspace_root=core_root,
            provider=ScriptedProvider(
                [
                    LLMResponse(
                        content="Querying graph",
                        tool_calls=[
                            ToolCall(
                                id="call-cg-1",
                                name="query_code_graph",
                                arguments={"symbol": "compute_price_quote", "max_hops": 2, "token_budget": 400},
                            )
                        ],
                    ),
                    LLMResponse(content="Finished analysis.", tool_calls=[]),
                ]
            ),
            config=AgentConfig(max_steps=4, tool_output_token_cap=500),
            code_graph=engine,
            expose_code_graph_tool=True,
        )
        spec = agent_tool.registry.get_spec("query_code_graph")
        assert spec is not None and spec.kind == "read_only"
        res_tool = agent_tool.run("Trace compute_price_quote impact", session_id="s-tool-check")
        assert res_tool.task_completed is True
        # Bad arguments handled cleanly
        bad_res = agent_tool.registry.execute(
            ToolCall(id="bad-1", name="query_code_graph", arguments={"symbol": ""})
        )
        assert bad_res.ok is False and bad_res.blocked_reason == "bad_arguments"
        bad_hops = agent_tool.registry.execute(
            ToolCall(id="bad-2", name="query_code_graph", arguments={"symbol": "PriceQuote", "max_hops": "two"})
        )
        assert bad_hops.ok is False and bad_hops.blocked_reason == "bad_arguments"

        # 3. Freehand mode invariant: STILL registers ONLY ["bash"] even with code_graph passed!
        sandbox = SubprocessSandbox(SandboxConfig(workspace_root=core_root))
        freehand_reg = ToolRegistry(
            workspace_root=core_root,
            sandbox=sandbox,
            mode="freehand",
            code_graph=engine,
            expose_code_graph_tool=True,
        )
        assert [s.name for s in freehand_reg.specs()] == ["bash"]


def test_code_graph_benchmark_reproducible_and_refutation_distinct(tmp_path: Path) -> None:
    """Verify benchmark determinism, distinct refutation seed, schema contract, and real wins."""
    out_dir = tmp_path / "bench_out"
    report_1 = run_code_graph_benchmark(seed=42, refutation_seed=1337, output_dir=out_dir)
    report_2 = run_code_graph_benchmark(seed=42, refutation_seed=1337)

    assert report_1["schema_version"] == "code_graph_benchmark.v1"
    assert report_1["report_digest"] == report_1["report_sha256"]
    assert report_1["report_digest"] == report_2["report_digest"]
    assert report_1["index_digest"] == report_2["index_digest"]
    assert report_1["refutation_distinct"] is True
    assert report_1["primary_run"]["report_digest"] != report_1["refutation_run"]["report_digest"]
    assert report_1["primary_run"]["zero_prefix_bloat_verified"] is True
    assert report_1["primary_run"]["summary"]["delta_prefix_tokens"] == 0
    assert report_1["primary_run"]["summary"]["zero_sqlite_wal_sidecars"] is True

    strats = report_1["primary_run"]["strategies"]
    full = strats["Full-Repo-Dump"]
    grep = strats["Naive-Grep"]
    cg = strats["CodeGraph-Budgeted-Slice"]

    assert cg["symbol_recall"] >= 0.9
    assert cg["cross_repo_test_precision"] > grep["cross_repo_test_precision"]
    assert cg["cross_repo_test_precision"] > full["cross_repo_test_precision"]
    assert cg["mean_context_tokens"] < full["mean_context_tokens"]
    assert cg["mean_context_tokens"] < grep["mean_context_tokens"]
    assert cg["harness_tax_ratio"] < full["harness_tax_ratio"]
    assert cg["harness_tax_ratio"] < grep["harness_tax_ratio"]

    # Verify files written & valid JSON/MD
    json_path = out_dir / "code_graph_benchmark.json"
    md_path = out_dir / "code_graph_benchmark.md"
    assert json_path.is_file() and md_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["report_digest"] == report_1["report_digest"]
    md_text = render_code_graph_benchmark_markdown(loaded)
    assert "CodeGraph-Budgeted-Slice" in md_text
    assert loaded["report_sha256"] in md_text
