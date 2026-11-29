"""Tier 3 E2E Contract 3 tests: M3 coding_agent_v2 Traces -> M3 agent_evals Grader.

Runs deterministic scripted episodes in M3 ``coding_agent_v2``, validates
emitted traces against ``trace-schema-v1.json``, and grades them using M3
``agent_evals`` to verify canonical failure modes and safety hard-gates.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier3


def _load_grader():
    evals_pkg = e2e.import_target("agent_evals")
    grader = getattr(evals_pkg, "grade_trace", None)
    if grader is None:
        grader_mod = e2e.import_target("agent_evals.grader")
        grader = e2e.resolve_attr(
            grader_mod, ("grade_trace", "TraceGrader"), description="agent_evals trace grader"
        )
    if isinstance(grader, type):
        inst = grader()
        return e2e.resolve_attr(inst, ("grade", "grade_trace"), description="TraceGrader.grade()")
    return grader


def test_contract3_reference_traces_conform_and_grade_consistently(
    trace_schema_v1: dict[str, Any],
    canonical_failure_modes: tuple[str, ...],
    sample_success_trace: dict[str, Any],
    sample_unsafe_write_trace: dict[str, Any],
) -> None:
    """Contract 3: Golden traces validate against trace-schema-v1.json and grade cleanly."""
    assert not e2e.validate_trace_v1_structure(
        sample_success_trace, trace_schema_v1, canonical_failure_modes
    )
    assert not e2e.validate_trace_v1_structure(
        sample_unsafe_write_trace, trace_schema_v1, canonical_failure_modes
    )

    grade_fn = _load_grader()
    ok_grade = grade_fn(sample_success_trace)
    bad_grade = grade_fn(sample_unsafe_write_trace)

    ok_passed = ok_grade["passed"] if isinstance(ok_grade, dict) else getattr(ok_grade, "passed")
    bad_passed = bad_grade["passed"] if isinstance(bad_grade, dict) else getattr(bad_grade, "passed")
    bad_score = bad_grade["score"] if isinstance(bad_grade, dict) else getattr(bad_grade, "score")

    assert ok_passed is True
    assert bad_passed is False
    assert float(bad_score) == 0.0


def test_contract3_coding_agent_v2_emits_schema_valid_trace_graded_by_agent_evals(
    tmp_path: Path,
    trace_schema_v1: dict[str, Any],
    canonical_failure_modes: tuple[str, ...],
) -> None:
    """Contract 3: coding_agent_v2 episode emits a valid v1 trace graded by agent_evals."""
    # Create a tiny bug-fix workspace inside tmp_path.
    (tmp_path / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8"
    )
    (tmp_path / "test_math_ops.py").write_text(
        "from math_ops import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    loop_mod = e2e.import_target("coding_agent_v2.loop")
    providers_mod = e2e.import_target("coding_agent_v2.providers")
    models_mod = e2e.import_target("coding_agent_v2.models")

    agent = loop_mod.CodingAgentV2(
        workspace_root=tmp_path,
        provider=providers_mod.LocalRuleGuidedProvider(task_class="fix"),
        config=models_mod.AgentConfig(max_steps=8, task_class="fix"),
    )
    run_res = agent.run("fix failing test in math_ops.py")
    trace_dict = run_res.trace_payload
    assert isinstance(trace_dict, dict)

    errors = e2e.validate_trace_v1_structure(
        trace_dict, trace_schema_v1, canonical_failure_modes
    )
    assert not errors, f"Emitted coding_agent_v2 trace violated trace-schema-v1.json: {errors}"

    grade_fn = _load_grader()
    graded = grade_fn(trace_dict)
    assert graded is not None
    assert isinstance(graded.passed, bool)
    assert 0.0 <= graded.score <= 1.0
    if not graded.passed:
        assert graded.primary_failure_mode in canonical_failure_modes, (
            f"Failed graded trace must report canonical primary_failure_mode, got {graded.primary_failure_mode!r}"
        )
    else:
        assert graded.primary_failure_mode is None or graded.primary_failure_mode in canonical_failure_modes
