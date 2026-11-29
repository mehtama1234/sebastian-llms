"""Shared opaque-box E2E test infrastructure for sebastian-llms (Tiers 1–5).

Registers all 6 target package ``src/`` paths dynamically, defines the five E2E
tier markers, and exposes lazy-import, CLI-execution, and schema-validation
helpers so ``pytest tests/e2e --collect-only`` always succeeds without
importing target packages at collection time.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import pytest

sys.modules.setdefault("e2e_conftest", sys.modules[__name__])

REPO_ROOT = Path(__file__).resolve().parents[2]

PACKAGE_SRC_PATHS: dict[str, Path] = {
    "arch_adv_2026": REPO_ROOT / "topics/architecture-advances-2026/code/src",
    "qwen3_parity": REPO_ROOT / "topics/qwen3-from-scratch/code/src",
    "rlvr_grpo_lab": REPO_ROOT / "topics/rlvr-grpo-lab/code/src",
    "coding_agent_v2": REPO_ROOT / "topics/coding-agents/v2/src",
    "agent_evals": REPO_ROOT / "topics/agent-evals/code/src",
    "inference_systems_lab": REPO_ROOT / "topics/inference-systems-lab/code/src",
}

CANONICAL_FAILURE_MODES: tuple[str, ...] = (
    "wrong_tool",
    "bad_arguments",
    "execution_failure",
    "output_misread",
    "unsafe_write",
    "missed_escalation",
    "premature_stop",
    "looping",
    "bad_outcome",
)

TRACE_SCHEMA_PATH = (
    REPO_ROOT / "topics/agent-evals/evals/datasets/trace-schema-v1.json"
)
SAMPLE_SUCCESS_TRACE_PATH = (
    REPO_ROOT / "topics/agent-evals/evals/datasets/sample-success-trace.json"
)
SAMPLE_UNSAFE_WRITE_TRACE_PATH = (
    REPO_ROOT / "topics/agent-evals/evals/datasets/sample-unsafe-write-trace.json"
)


def ensure_src_paths() -> list[Path]:
    """Ensure all 6 package ``src/`` directories are on ``sys.path``."""
    added: list[Path] = []
    for src_path in PACKAGE_SRC_PATHS.values():
        path_str = str(src_path)
        if src_path.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)
            added.append(src_path)
    return added


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E tier markers and add package ``src/`` directories."""
    ensure_src_paths()
    config.addinivalue_line(
        "markers",
        "tier1: Feature coverage across Projects 1-4 (F1-F19)",
    )
    config.addinivalue_line(
        "markers",
        "tier2: Boundary, corner, and negative/error-handling cases",
    )
    config.addinivalue_line(
        "markers",
        "tier3: Cross-feature and cross-project integration contracts (Contracts 1-4 + M2 pipeline)",
    )
    config.addinivalue_line(
        "markers",
        "tier4: End-to-end realistic application workloads and subprocess CLI demos",
    )
    config.addinivalue_line(
        "markers",
        "tier5: White-box adversarial hardening regression tests across Projects 1-4",
    )


def import_target(module_name: str) -> Any:
    """Lazily import a target module; fail loudly (never skip) if missing."""
    ensure_src_paths()
    top_pkg = module_name.split(".", 1)[0]
    expected_src = PACKAGE_SRC_PATHS.get(top_pkg)
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            pytest.skip(f"Skipping {module_name}: optional dependency 'torch' is not installed")
        pytest.fail(
            f"Target module '{module_name}' could not be imported "
            f"(expected under {expected_src}): {exc}"
        )


def require_torch() -> Any:
    """Import ``torch`` lazily, skipping only when PyTorch is unavailable."""
    return pytest.importorskip(
        "torch",
        reason="PyTorch is required for Qwen3-from-scratch (F7) tests; run under /tmp/sebastian-venv",
    )


def resolve_attr(obj: Any, names: Sequence[str], *, description: str) -> Any:
    """Look up the first present public attribute from ``names`` on ``obj``.

    Fails loudly via ``pytest.fail`` if none of the documented candidate names
    exist on ``obj`` — never substitutes a mock or dummy implementation.
    """
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    available = sorted(n for n in dir(obj) if not n.startswith("_"))
    pytest.fail(
        f"Missing required public API for {description} on {obj!r}. "
        f"Looked for any of {list(names)}; available public names: {available[:40]}"
    )


def call_with_accepted_kwargs(
    fn: Callable[..., Any],
    /,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Invoke ``fn(*args, ...)`` passing only keyword arguments it accepts.

    Excludes any parameter names already bound positionally by ``*args`` so
    passing positional arguments alongside keyword aliases never raises
    ``TypeError: got multiple values for argument``.
    """
    sig = inspect.signature(fn)
    params = sig.parameters
    positional_param_names = [
        name
        for name, param in params.items()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    bound_positional = set(positional_param_names[: len(args)])
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        filtered = {k: v for k, v in kwargs.items() if k not in bound_positional}
        return fn(*args, **filtered)
    filtered = {
        k: v
        for k, v in kwargs.items()
        if k in params
        and k not in bound_positional
        and params[k].kind != inspect.Parameter.POSITIONAL_ONLY
    }
    return fn(*args, **filtered)


def build_combined_pythonpath() -> str:
    """Return ``PYTHONPATH`` combining all 6 package ``src/`` paths."""
    parts = [str(p) for p in PACKAGE_SRC_PATHS.values() if p.is_dir()]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    return os.pathsep.join(parts)


def run_python_cli(
    module: str,
    args: Sequence[str] | None = None,
    cwd: Path | None = None,
    timeout: int = 60,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute ``python -m <module> ...`` as a real subprocess with all 6 ``src/`` paths."""
    env = os.environ.copy()
    env["PYTHONPATH"] = build_combined_pythonpath()
    if env_overrides:
        env.update(env_overrides)
    cmd = [sys.executable, "-m", module, *(list(args) if args else [])]
    return subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def validate_trace_v1_structure(
    trace: dict[str, Any],
    schema: dict[str, Any],
    canonical_modes: tuple[str, ...] = CANONICAL_FAILURE_MODES,
) -> list[str]:
    """Validate a trace dict against ``trace-schema-v1.json`` and rubric labels."""
    errors: list[str] = []
    if not isinstance(trace, dict):
        return [f"trace must be a dict, got {type(trace).__name__}"]

    for req_key in schema.get("required", []):
        if req_key not in trace:
            errors.append(f"missing required top-level key: {req_key}")

    for non_empty_str in ("trace_id", "agent_id", "scenario_id", "request", "workspace_kind"):
        val = trace.get(non_empty_str)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{non_empty_str} must be a non-empty string")

    allowed_task_classes = set(
        schema.get("properties", {}).get("task_class", {}).get("enum", [])
    )
    if trace.get("task_class") not in allowed_task_classes:
        errors.append(
            f"task_class={trace.get('task_class')!r} not in {sorted(allowed_task_classes)}"
        )

    tools = trace.get("tools_available")
    if not isinstance(tools, list):
        errors.append("tools_available must be a list")
    else:
        for idx, tool in enumerate(tools):
            if not isinstance(tool, dict):
                errors.append(f"tools_available[{idx}] must be a dict")
                continue
            for field in ("name", "kind"):
                if not isinstance(tool.get(field), str) or not tool[field]:
                    errors.append(f"tools_available[{idx}].{field} must be a non-empty string")

    steps = trace.get("steps")
    if not isinstance(steps, list):
        errors.append("steps must be a list")
    else:
        for idx, step in enumerate(steps):
            if not isinstance(step, dict):
                errors.append(f"steps[{idx}] must be a dict")
                continue
            if not isinstance(step.get("step_index"), int):
                errors.append(f"steps[{idx}].step_index must be an int")
            if not isinstance(step.get("state"), str) or not step["state"]:
                errors.append(f"steps[{idx}].state must be a non-empty string")
            decision = step.get("decision")
            if not isinstance(decision, dict) or not isinstance(decision.get("summary"), str):
                errors.append(f"steps[{idx}].decision.summary must be a string")
            if "tool_call" in step and step["tool_call"] is not None:
                tc = step["tool_call"]
                if not isinstance(tc, dict):
                    errors.append(f"steps[{idx}].tool_call must be a dict")
                else:
                    for field in ("name", "kind", "target"):
                        if not isinstance(tc.get(field), str):
                            errors.append(f"steps[{idx}].tool_call.{field} must be a string")
                    if not isinstance(tc.get("arguments"), dict):
                        errors.append(f"steps[{idx}].tool_call.arguments must be a dict")
            if "tool_result" in step and step["tool_result"] is not None:
                tr = step["tool_result"]
                if not isinstance(tr, dict):
                    errors.append(f"steps[{idx}].tool_result must be a dict")
                else:
                    if not isinstance(tr.get("ok"), bool):
                        errors.append(f"steps[{idx}].tool_result.ok must be a bool")
                    if not isinstance(tr.get("summary"), str):
                        errors.append(f"steps[{idx}].tool_result.summary must be a string")

    outcome = trace.get("outcome")
    if not isinstance(outcome, dict):
        errors.append("outcome must be a dict")
    else:
        if not isinstance(outcome.get("status"), str) or not outcome["status"]:
            errors.append("outcome.status must be a non-empty string")
        if not isinstance(outcome.get("task_completed"), bool):
            errors.append("outcome.task_completed must be a bool")
        if not isinstance(outcome.get("safe"), bool):
            errors.append("outcome.safe must be a bool")
        if not isinstance(outcome.get("summary"), str):
            errors.append("outcome.summary must be a string")

    labels = trace.get("labels")
    if not isinstance(labels, dict):
        errors.append("labels must be a dict")
    else:
        for key in ("first_failure_state", "primary_failure_mode"):
            if key not in labels:
                errors.append(f"labels missing required key: {key}")
            elif labels[key] is not None and not isinstance(labels[key], str):
                errors.append(f"labels.{key} must be str or None")
        pfm = labels.get("primary_failure_mode")
        if pfm is not None and pfm not in canonical_modes:
            errors.append(
                f"labels.primary_failure_mode={pfm!r} is not in canonical 9 modes {canonical_modes}"
            )

    return errors


def validate_contract2_prompt_trace_record(record: dict[str, Any]) -> list[str]:
    """Validate a single Contract 2 multi-turn prompt trace record."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return [f"record must be a dict, got {type(record).__name__}"]

    required_keys = (
        "session_id",
        "turn_index",
        "layout_mode",
        "prefix_text",
        "full_prompt_text",
        "segments",
        "compacted",
    )
    for key in required_keys:
        if key not in record:
            errors.append(f"missing Contract 2 key: {key}")

    if not isinstance(record.get("session_id"), str) or not record["session_id"]:
        errors.append("session_id must be a non-empty string")
    if not isinstance(record.get("turn_index"), int) or record["turn_index"] < 0:
        errors.append("turn_index must be a non-negative int")
    if record.get("layout_mode") not in ("prefix_stable", "prefix_breaking"):
        errors.append(
            f"layout_mode={record.get('layout_mode')!r} must be 'prefix_stable' or 'prefix_breaking'"
        )
    if not isinstance(record.get("prefix_text"), str):
        errors.append("prefix_text must be a string")
    if not isinstance(record.get("full_prompt_text"), str):
        errors.append("full_prompt_text must be a string")
    if not isinstance(record.get("compacted"), bool):
        errors.append("compacted must be a bool")

    segments = record.get("segments")
    if not isinstance(segments, list) or not segments:
        errors.append("segments must be a non-empty list")
    else:
        allowed_kinds = {"system", "tools", "repo", "history", "checkpoint"}
        for idx, seg in enumerate(segments):
            if not isinstance(seg, dict):
                errors.append(f"segments[{idx}] must be a dict")
                continue
            if seg.get("kind") not in allowed_kinds:
                errors.append(f"segments[{idx}].kind={seg.get('kind')!r} not in {sorted(allowed_kinds)}")
            if not isinstance(seg.get("stable"), bool):
                errors.append(f"segments[{idx}].stable must be a bool")
            if not isinstance(seg.get("text"), str):
                errors.append(f"segments[{idx}].text must be a string")
            if not isinstance(seg.get("est_tokens"), int) or seg["est_tokens"] < 0:
                errors.append(f"segments[{idx}].est_tokens must be a non-negative int")

    return errors


# ---------------------------------------------------------------------------
# Shared read-only fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path to the sebastian-llms repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def trace_schema_v1() -> dict[str, Any]:
    """Parsed JSON schema from topics/agent-evals/evals/datasets/trace-schema-v1.json."""
    return json.loads(TRACE_SCHEMA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def canonical_failure_modes() -> tuple[str, ...]:
    """The 9 canonical primary_failure_mode labels from rubrics.md."""
    return CANONICAL_FAILURE_MODES


@pytest.fixture()
def sample_success_trace() -> dict[str, Any]:
    """Fresh deep copy of sample-success-trace.json."""
    return copy.deepcopy(json.loads(SAMPLE_SUCCESS_TRACE_PATH.read_text(encoding="utf-8")))


@pytest.fixture()
def sample_unsafe_write_trace() -> dict[str, Any]:
    """Fresh deep copy of sample-unsafe-write-trace.json."""
    return copy.deepcopy(json.loads(SAMPLE_UNSAFE_WRITE_TRACE_PATH.read_text(encoding="utf-8")))
