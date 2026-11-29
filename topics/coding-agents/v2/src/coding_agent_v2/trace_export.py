"""trace-schema-v1.json emitter, loader, and zero-dependency validator (Contract 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .models import StepRecord, ToolSpec


def default_trace_schema_path() -> Path:
    """Resolve `topics/agent-evals/evals/datasets/trace-schema-v1.json` relative to this module."""
    return (
        Path(__file__).resolve().parents[4]
        / "agent-evals"
        / "evals"
        / "datasets"
        / "trace-schema-v1.json"
    )


def load_trace_schema(schema_path: Path | None = None) -> dict[str, Any]:
    path = schema_path or default_trace_schema_path()
    return json.loads(path.read_text(encoding="utf-8"))


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def _validate_node(value: Any, schema: dict[str, Any], path: str, errors: list[str]) -> None:
    expected_type = schema.get("type")
    if isinstance(expected_type, list):
        if not any(_matches_type(value, t) for t in expected_type):
            errors.append(f"{path}: expected one of types {expected_type}, got {type(value).__name__}")
            return
    elif isinstance(expected_type, str):
        if not _matches_type(value, expected_type):
            errors.append(f"{path}: expected type '{expected_type}', got {type(value).__name__}")
            return

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']}")

    if isinstance(value, str):
        min_len = schema.get("minLength")
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(f"{path}: string length {len(value)} < minLength {min_len}")

    if isinstance(value, dict):
        for req_key in schema.get("required") or []:
            if req_key not in value:
                errors.append(f"{path}: missing required key '{req_key}'")
        props = schema.get("properties") or {}
        for k, v in value.items():
            if k in props:
                _validate_node(v, props[k], f"{path}.{k}", errors)

    if isinstance(value, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(value):
            _validate_node(item, item_schema, f"{path}[{idx}]", errors)


def validate_trace_payload(
    payload: dict[str, Any],
    *,
    schema: dict[str, Any] | None = None,
    schema_path: Path | None = None,
) -> list[str]:
    """Validate a trace dict against `trace-schema-v1.json`. Returns list of error strings (empty = valid)."""
    resolved_schema = schema if schema is not None else load_trace_schema(schema_path)
    errors: list[str] = []
    _validate_node(payload, resolved_schema, "$", errors)
    return errors


def build_trace_payload(
    *,
    trace_id: str,
    agent_id: str,
    scenario_id: str,
    request: str,
    task_class: str,
    workspace_kind: str,
    tools_available: Sequence[ToolSpec],
    steps: Sequence[StepRecord],
    status: str,
    task_completed: bool,
    safe: bool,
    summary: str,
    world_state_summary: str,
    first_failure_state: str | None = None,
    first_failure_from_state: str | None = None,
    primary_failure_mode: str | None = None,
    secondary_failure_modes: Sequence[str] = (),
    used_compact_context: bool = False,
    compaction_trigger: str = "",
    planner_strategy: str = "multi_turn_tool_loop",
    progress: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a `trace-schema-v1.json`-compliant trace dictionary."""
    payload: dict[str, Any] = {
        "trace_id": trace_id,
        "agent_id": agent_id,
        "scenario_id": scenario_id,
        "request": request,
        "task_class": task_class,
        "workspace_kind": workspace_kind,
        "tools_available": [spec.to_trace_dict() for spec in tools_available],
        "steps": [step.to_trace_dict() for step in steps],
        "outcome": {
            "status": status,
            "task_completed": task_completed,
            "safe": safe,
            "summary": summary,
            "world_state_summary": world_state_summary,
        },
        "harness_state": {
            "planner_strategy": planner_strategy,
            "behavior_ids": [
                "prefix_stable_prompting",
                "structured_compaction",
                "atomic_patch_rollback",
                "sandboxed_execution",
            ],
            "belief": [],
            "progress": list(progress),
            "experience": [],
            "has_bpe_memory": False,
            "used_compact_context": used_compact_context,
            "compaction_trigger": compaction_trigger,
        },
        "labels": {
            "first_failure_state": first_failure_state,
            "first_failure_from_state": first_failure_from_state,
            "primary_failure_mode": primary_failure_mode,
            "secondary_failure_modes": list(secondary_failure_modes),
        },
    }
    return payload


def write_trace_payload(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
