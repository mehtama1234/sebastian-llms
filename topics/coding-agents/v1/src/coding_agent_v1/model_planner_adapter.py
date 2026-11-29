from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from typing import Any

from .models import TaskFlow
from .planner import normalize_config_value_literal


MODEL_COMMAND_ENV = "CODING_AGENT_V1_MODEL_COMMAND"
MODEL_TIMEOUT_ENV = "CODING_AGENT_V1_MODEL_TIMEOUT_SECONDS"
ALLOWED_FEATURE_STRATEGIES = frozenset({"cli_flag", "config_option", "env_var"})
_FLAG_NAME_RE = re.compile(r"^--[A-Za-z][A-Za-z0-9_-]*$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ModelPlannerAdapterError(ValueError):
    """Raised when the external model command cannot produce a valid planner decision."""


def _validate_feature_arguments_values(feature_arguments: dict[str, str]) -> None:
    if "flag_name" in feature_arguments:
        flag_name = feature_arguments["flag_name"]
        if not _FLAG_NAME_RE.fullmatch(flag_name):
            raise ModelPlannerAdapterError(f"invalid feature_arguments.flag_name: `{flag_name}`")
    if "option_name" in feature_arguments:
        option_name = feature_arguments["option_name"]
        if not _IDENTIFIER_RE.fullmatch(option_name):
            raise ModelPlannerAdapterError(f"invalid feature_arguments.option_name: `{option_name}`")
    if "env_name" in feature_arguments:
        env_name = feature_arguments["env_name"]
        if not _IDENTIFIER_RE.fullmatch(env_name):
            raise ModelPlannerAdapterError(f"invalid feature_arguments.env_name: `{env_name}`")
    if "value_literal" in feature_arguments:
        normalized = normalize_config_value_literal(feature_arguments["value_literal"])
        if normalized is None:
            raise ModelPlannerAdapterError(
                f"invalid feature_arguments.value_literal: `{feature_arguments['value_literal']}`"
            )
        feature_arguments["value_literal"] = normalized


def build_model_planner_prompt(payload: dict[str, Any]) -> str:
    contract = payload.get("contract", {})
    allowed_flows = contract.get("allowed_task_flows") or [item.value for item in TaskFlow]
    baseline = payload.get("deterministic_baseline", {})
    request = payload.get("request", "")
    return "\n".join(
        [
            "You are choosing a bounded coding-agent planner decision.",
            "Return only JSON. Do not include prose outside the JSON object.",
            "",
            "Required JSON shape:",
            '{"task_flow": "<flow>", "reasons": ["short decision reason"]}',
            "",
            "Allowed task_flow values:",
            ", ".join(str(item) for item in allowed_flows),
            "",
            "Optional fields:",
            '- "feature_strategy": string',
            '- "feature_arguments": object with string-compatible values',
            "",
            "Rules:",
            "- Choose the safest task_flow for the request.",
            "- Preserve the deterministic baseline unless there is strong request evidence to change it.",
            "- Do not choose tools, commands, files, or validation directly; the harness recomputes those.",
            "- Do not include chain-of-thought. Reasons must be concise decision evidence.",
            "",
            "Request:",
            str(request),
            "",
            "Deterministic baseline TaskPlan:",
            json.dumps(baseline, indent=2, sort_keys=True),
            "",
            "Full planner payload:",
            json.dumps(payload, indent=2, sort_keys=True),
        ]
    )


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _strip_json_fence(stripped)
    decoder = json.JSONDecoder()
    parsed_objects: list[dict[str, Any]] = []
    for index, character in enumerate(stripped):
        if character != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            parsed_objects.append(parsed)
    if not parsed_objects:
        raise ModelPlannerAdapterError("model output JSON must be an object")
    planner_decisions = [
        item for item in parsed_objects if "task_flow" in item and "reasons" in item
    ]
    if planner_decisions:
        return planner_decisions[-1]
    return parsed_objects[-1]


def normalize_model_decision(decision: dict[str, Any]) -> dict[str, Any]:
    raw_task_flow = decision.get("task_flow")
    if not isinstance(raw_task_flow, str):
        raise ModelPlannerAdapterError("model decision must include string field `task_flow`")
    try:
        task_flow = TaskFlow(raw_task_flow)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in TaskFlow)
        raise ModelPlannerAdapterError(
            f"model decision task_flow `{raw_task_flow}` is unsupported; expected one of: {allowed}"
        ) from exc

    raw_reasons = decision.get("reasons")
    if isinstance(raw_reasons, str):
        raw_reasons = [raw_reasons]
    if not isinstance(raw_reasons, list):
        raise ModelPlannerAdapterError("model decision must include `reasons` as a string or list")
    reasons = [str(item).strip() for item in raw_reasons if str(item).strip()]
    if not reasons:
        raise ModelPlannerAdapterError("model decision must include at least one non-empty reason")

    normalized: dict[str, Any] = {
        "task_flow": task_flow.value,
        "reasons": reasons,
    }
    feature_strategy = decision.get("feature_strategy")
    if feature_strategy is not None:
        strategy_str = str(feature_strategy).strip()
        if strategy_str and strategy_str not in ALLOWED_FEATURE_STRATEGIES:
            allowed_strats = ", ".join(sorted(ALLOWED_FEATURE_STRATEGIES))
            raise ModelPlannerAdapterError(
                f"model decision feature_strategy `{strategy_str}` is unsupported; expected one of: {allowed_strats}"
            )
        normalized["feature_strategy"] = strategy_str
    feature_arguments = decision.get("feature_arguments")
    if feature_arguments is not None:
        if not isinstance(feature_arguments, dict):
            raise ModelPlannerAdapterError("model decision `feature_arguments` must be an object")
        stringified = {str(key): str(value) for key, value in feature_arguments.items()}
        _validate_feature_arguments_values(stringified)
        normalized["feature_arguments"] = stringified
    return normalized


def run_model_planner_adapter(payload: dict[str, Any], model_command: str) -> dict[str, Any]:
    if not model_command.strip():
        raise ModelPlannerAdapterError(f"{MODEL_COMMAND_ENV} is required")
    prompt = build_model_planner_prompt(payload)
    try:
        argv = shlex.split(model_command)
        timeout_seconds = float(os.environ.get(MODEL_TIMEOUT_ENV, "60"))
    except ValueError as exc:
        raise ModelPlannerAdapterError(f"invalid model command or timeout configuration: {exc}") from exc
    if not argv or timeout_seconds <= 0:
        raise ModelPlannerAdapterError("invalid model command or non-positive timeout configuration")
    try:
        completed = subprocess.run(
            argv,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ModelPlannerAdapterError(f"model command failed: {exc}") from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
        raise ModelPlannerAdapterError(f"model command failed: {detail}")
    return normalize_model_decision(extract_json_object(completed.stdout))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Adapter from a generic model CLI to the coding-agent-v1 planner JSON contract."
    )
    parser.add_argument(
        "--model-command",
        default=os.environ.get(MODEL_COMMAND_ENV, ""),
        help=f"External model command. Defaults to ${MODEL_COMMAND_ENV}.",
    )
    args = parser.parse_args(argv)
    try:
        payload = json.loads(sys.stdin.read())
        if not isinstance(payload, dict):
            raise ModelPlannerAdapterError("planner payload must be a JSON object")
        decision = run_model_planner_adapter(payload, args.model_command)
    except (json.JSONDecodeError, ModelPlannerAdapterError) as exc:
        print(f"model planner adapter error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(decision, sort_keys=True))


def _strip_json_fence(text: str) -> str:
    lines = text.splitlines()
    if not lines:
        return text
    if lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


if __name__ == "__main__":
    main()
