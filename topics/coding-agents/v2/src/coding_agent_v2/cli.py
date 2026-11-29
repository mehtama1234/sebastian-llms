"""CLI entrypoint for coding_agent_v2."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from .loop import CodingAgentV2
from .models import AgentConfig
from .patching import apply_patch_with_rollback, patch_python_symbol
from .providers import LocalRuleGuidedProvider
from .sandbox import SandboxConfig, SubprocessSandbox
from .trace_export import validate_trace_payload


def _create_demo_workspace(root: Path) -> None:
    (root / "math_utils.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "test_math.py").write_text(
        "from math_utils import add\n\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )


def run_demo(*, emit_json: bool = False) -> dict[str, Any]:
    """Run an offline multi-turn bug-fix, rollback demo, and prefix-stable vs prefix-breaking trace comparison."""
    results: dict[str, Any] = {}

    # 1. Multi-turn bug-fix with prefix_stable layout
    with tempfile.TemporaryDirectory(prefix="coding_agent_v2_stable_") as tmp:
        ws = Path(tmp)
        _create_demo_workspace(ws)
        agent_stable = CodingAgentV2(
            workspace_root=ws,
            provider=LocalRuleGuidedProvider(task_class="fix"),
            config=AgentConfig(
                layout_mode="prefix_stable",
                task_class="fix",
                scenario_id="demo-fix-stable",
                max_steps=8,
            ),
        )
        res_stable = agent_stable.run("Fix the failing add() test in math_utils.py")
        schema_errors = validate_trace_payload(res_stable.trace_payload)
        stable_prompt_trace = res_stable.export_prompt_trace()
        stable_prefixes = {rec["prefix_text"] for rec in stable_prompt_trace}
        results["prefix_stable"] = {
            "status": res_stable.status,
            "task_completed": res_stable.task_completed,
            "safe": res_stable.safe,
            "turns": len(stable_prompt_trace),
            "unique_prefixes": len(stable_prefixes),
            "changed_files": res_stable.changed_files,
            "trace_schema_valid": len(schema_errors) == 0,
            "summary": res_stable.summary,
        }

    # 2. Same task with prefix_breaking layout for Contract 2 comparison
    with tempfile.TemporaryDirectory(prefix="coding_agent_v2_breaking_") as tmp:
        ws = Path(tmp)
        _create_demo_workspace(ws)
        agent_breaking = CodingAgentV2(
            workspace_root=ws,
            provider=LocalRuleGuidedProvider(task_class="fix"),
            config=AgentConfig(
                layout_mode="prefix_breaking",
                task_class="fix",
                scenario_id="demo-fix-breaking",
                max_steps=8,
            ),
        )
        res_breaking = agent_breaking.run("Fix the failing add() test in math_utils.py")
        breaking_prompt_trace = res_breaking.export_prompt_trace()
        breaking_first_segments = {
            rec["segments"][0]["text"] for rec in breaking_prompt_trace
        }
        results["prefix_breaking"] = {
            "status": res_breaking.status,
            "task_completed": res_breaking.task_completed,
            "turns": len(breaking_prompt_trace),
            "unique_system_headers": len(breaking_first_segments),
        }

    # 3. Atomic rollback on failed verification demo
    with tempfile.TemporaryDirectory(prefix="coding_agent_v2_rollback_") as tmp:
        ws = Path(tmp)
        _create_demo_workspace(ws)
        orig_content = (ws / "math_utils.py").read_text(encoding="utf-8")
        sandbox = SubprocessSandbox(SandboxConfig(workspace_root=ws))
        rollback_res = apply_patch_with_rollback(
            ws,
            lambda: patch_python_symbol(
                ws,
                "math_utils.py",
                "add",
                "def add(a: int, b: int) -> int:\n    return a * b",
            ),
            affected_paths=["math_utils.py"],
            verify_fn=lambda: (sandbox.run("python3 -m pytest -q").ok, "pytest failed"),
            rollback_on_failure=True,
        )
        restored_content = (ws / "math_utils.py").read_text(encoding="utf-8")
        results["rollback_demo"] = {
            "patch_ok": rollback_res.ok,
            "rolled_back": rollback_res.rolled_back,
            "file_restored_byte_identical": orig_content == restored_content,
        }

    if emit_json:
        print(json.dumps(results, indent=2))
    else:
        print("=== Coding Agent v2 Demo ===")
        print(
            f"[prefix_stable]   completed={results['prefix_stable']['task_completed']} "
            f"turns={results['prefix_stable']['turns']} "
            f"unique_prefixes={results['prefix_stable']['unique_prefixes']} "
            f"trace_valid={results['prefix_stable']['trace_schema_valid']}"
        )
        print(
            f"[prefix_breaking] completed={results['prefix_breaking']['task_completed']} "
            f"turns={results['prefix_breaking']['turns']} "
            f"unique_system_headers={results['prefix_breaking']['unique_system_headers']}"
        )
        print(
            f"[rollback_demo]   rolled_back={results['rollback_demo']['rolled_back']} "
            f"restored_identical={results['rollback_demo']['file_restored_byte_identical']}"
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coding-agent-v2",
        description="Coding Agent v2 multi-turn runtime CLI.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the offline multi-turn bug-fix, rollback, and prefix-stability demo.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--validate-trace",
        type=Path,
        default=None,
        help="Validate a JSON trace file against trace-schema-v1.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.validate_trace is not None:
        payload = json.loads(args.validate_trace.read_text(encoding="utf-8"))
        errors = validate_trace_payload(payload)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"VALID: {args.validate_trace}")
        return 0

    if args.demo or argv is None or len(argv) == 0:
        run_demo(emit_json=args.json)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
