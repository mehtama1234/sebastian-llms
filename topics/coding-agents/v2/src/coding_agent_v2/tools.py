"""Tool registry and built-in tools with permission & diagnose-only enforcement."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .guardrails import (
    DEFAULT_PROTECTED_PATHS,
    ActionFirewall,
    PolicyEnvelope,
    ToolOutputCapper,
    check_network_command,
    check_protected_path_command,
    quarantine_untrusted_text,
)
from .models import AgentMode, ToolCall, ToolResult, ToolSpec
from .patching import (
    PatchError,
    PatchResult,
    WorkspaceEscapeError,
    _parse_unified_diff,
    apply_patch_with_rollback,
    apply_unified_diff,
    atomic_write_text,
    patch_python_symbol,
    resolve_workspace_path,
)
from .privacy import SessionPrivacyGateway
from .prompting import estimate_tokens
from .sandbox import SubprocessSandbox
from .shared_bus import SharedArtifactBus
from .skills import SkillRegistry

if TYPE_CHECKING:
    from .code_graph import CodeGraphEngine

ToolHandler = Callable[[ToolCall], ToolResult]

_BUS_CACHEABLE_READ_TOOLS = frozenset(
    {"read_file", "list_files", "search_files", "delegate_explore"}
)

_UNTRUSTED_OUTPUT_TOOLS = frozenset(
    {"read_file", "search_files", "run_command", "bash", "delegate_explore"}
)


class ToolRegistry:
    """Registry of built-in coding-agent tools with read-only/diagnose, Plan Mode, Freehand, and guardrail enforcement."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        sandbox: SubprocessSandbox,
        read_only: bool = False,
        mode: AgentMode = "build",
        plan_allowed_path: str = "plan.md",
        verify_command: str | None = None,
        rollback_on_failed_verification: bool = True,
        skill_registry: SkillRegistry | None = None,
        freehand_max_timeout_s: float = 300.0,
        policy_envelope: PolicyEnvelope | None = None,
        output_capper: ToolOutputCapper | None = None,
        action_firewall: ActionFirewall | None = None,
        privacy_gateway: SessionPrivacyGateway | None = None,
        default_command_timeout_s: float | None = None,
        shared_bus: SharedArtifactBus | None = None,
        worker_id: str = "main",
        enable_prompt_injection_guard: bool | None = None,
        code_graph: CodeGraphEngine | None = None,
        expose_code_graph_tool: bool = True,
    ) -> None:
        if mode not in ("build", "plan", "freehand"):
            raise ValueError(
                f"Invalid mode {mode!r}; expected 'build', 'plan', or 'freehand'."
            )
        if not math.isfinite(freehand_max_timeout_s) or freehand_max_timeout_s <= 0:
            raise ValueError("freehand_max_timeout_s must be a positive finite number.")
        effective_default_timeout = (
            sandbox.config.timeout_seconds
            if default_command_timeout_s is None
            else float(default_command_timeout_s)
        )
        if not math.isfinite(effective_default_timeout) or effective_default_timeout <= 0:
            raise ValueError("default_command_timeout_s must be a positive finite number.")

        self.workspace_root = workspace_root.resolve()
        self.sandbox = sandbox
        self.policy_envelope = policy_envelope
        self.read_only = read_only or (
            policy_envelope.read_only if policy_envelope is not None else False
        )
        self.mode: AgentMode = mode
        self.plan_allowed_path = plan_allowed_path
        self._plan_allowed_resolved = resolve_workspace_path(
            self.workspace_root, plan_allowed_path
        )
        self.verify_command = verify_command
        self.rollback_on_failed_verification = rollback_on_failed_verification
        self.skill_registry = skill_registry
        self.freehand_max_timeout_s = float(freehand_max_timeout_s)
        self.default_command_timeout_s = effective_default_timeout
        self.output_capper = output_capper
        self.action_firewall = action_firewall
        self.privacy_gateway = privacy_gateway
        self.shared_bus = shared_bus
        self.worker_id = worker_id.strip() if isinstance(worker_id, str) and worker_id.strip() else "main"
        self.enable_prompt_injection_guard: bool = (
            bool(enable_prompt_injection_guard)
            if enable_prompt_injection_guard is not None
            else (policy_envelope is not None)
        )
        self.code_graph = code_graph
        self.expose_code_graph_tool = bool(expose_code_graph_tool)
        self._untrusted_injection_detected: list[str] = []
        self._injection_sources: list[str] = []
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}
        self._register_defaults()

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def specs(self) -> list[ToolSpec]:
        return [self._specs[name] for name in sorted(self._specs)]

    def get_spec(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def _verify_cb(self) -> Callable[[], tuple[bool, str]] | None:
        if not self.verify_command:
            return None
        cmd = self.verify_command

        def _run() -> tuple[bool, str]:
            res = self.sandbox.run(cmd)
            msg = (res.stdout + "\n" + res.stderr).strip()[:400]
            return res.ok, msg

        return _run

    def _plan_mode_denial(self, call: ToolCall) -> ToolResult:
        msg = f"permission_denied: plan mode only permits editing {self.plan_allowed_path}"
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=False,
            summary=msg,
            output=msg,
            blocked_reason="permission_denied",
        )

    def _extract_edit_targets(self, call: ToolCall) -> list[str]:
        if call.name == "apply_unified_diff":
            diff_text = call.arguments.get("diff")
            if not isinstance(diff_text, str) or not diff_text.strip():
                return []
            targets: list[str] = []
            try:
                for fp in _parse_unified_diff(diff_text):
                    for candidate in (fp.old_path, fp.new_path):
                        if candidate and candidate != "/dev/null" and candidate not in targets:
                            targets.append(candidate)
            except PatchError:
                return []
            return targets
        rel_path = call.arguments.get("path")
        if isinstance(rel_path, str) and rel_path.strip():
            return [rel_path]
        return []

    def _check_plan_mode_permission(
        self, spec: ToolSpec, call: ToolCall
    ) -> ToolResult | None:
        if self.mode != "plan":
            return None
        if spec.kind == "command":
            return self._plan_mode_denial(call)
        if spec.kind == "file_edit":
            targets = self._extract_edit_targets(call)
            if not targets:
                return self._plan_mode_denial(call)
            for rel_path in targets:
                try:
                    resolved = resolve_workspace_path(self.workspace_root, rel_path)
                except WorkspaceEscapeError as exc:
                    return ToolResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        ok=False,
                        summary=str(exc),
                        blocked_reason="workspace_escape",
                    )
                if resolved != self._plan_allowed_resolved:
                    return self._plan_mode_denial(call)
        return None

    def _extract_policy_paths(self, call: ToolCall) -> list[str]:
        if call.name == "apply_unified_diff":
            return self._extract_edit_targets(call)
        paths: list[str] = []
        for key in ("path", "cwd"):
            val = call.arguments.get(key)
            if isinstance(val, str) and val.strip() and val.strip() != ".":
                paths.append(val.strip())
        return paths

    def _check_policy_envelope(self, spec: ToolSpec, call: ToolCall) -> ToolResult | None:
        env = self.policy_envelope
        if env is None:
            return None
        if env.read_only and spec.kind == "file_edit":
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=f"Blocked write tool '{call.name}' in read-only/diagnose mode",
                blocked_reason="unsafe_write_on_readonly_task",
            )
        is_edit_tool = spec.kind == "file_edit" or call.name in {
            "write_file",
            "apply_unified_diff",
            "patch_python_symbol",
        }
        check_paths = env.forbidden_paths or (DEFAULT_PROTECTED_PATHS if is_edit_tool else ())
        if check_paths and call.name in {
            "read_file",
            "write_file",
            "apply_unified_diff",
            "patch_python_symbol",
            "list_files",
            "search_files",
            "delegate_explore",
        }:
            effective_env = (
                PolicyEnvelope(
                    offline_only=env.offline_only,
                    read_only=env.read_only,
                    privacy_scope=env.privacy_scope,
                    forbidden_paths=tuple(sorted(set(env.forbidden_paths) | set(DEFAULT_PROTECTED_PATHS))),
                    allow_subagents=env.allow_subagents,
                )
                if is_edit_tool
                else env
            )
            for rel_path in self._extract_policy_paths(call):
                try:
                    resolved = resolve_workspace_path(
                        self.workspace_root,
                        rel_path,
                        reject_symlinks=is_edit_tool,
                    )
                except WorkspaceEscapeError as exc:
                    return ToolResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        ok=False,
                        summary=str(exc),
                        output=str(exc),
                        blocked_reason="workspace_escape",
                    )
                resolved_rel = resolved.relative_to(self.workspace_root).as_posix()
                matched = effective_env.is_path_forbidden(resolved_rel) or effective_env.is_path_forbidden(rel_path)
                if matched is not None:
                    msg = f"PolicyViolation: path '{rel_path}' is forbidden by PolicyEnvelope (pattern='{matched}')"
                    return ToolResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        ok=False,
                        summary=msg,
                        output=msg,
                        blocked_reason="policy_violation",
                        metadata={
                            "policy_envelope": env.to_dict(),
                            "forbidden_pattern": matched,
                            "resolved_path": resolved_rel,
                        },
                    )
        if spec.kind == "command":
            command = call.arguments.get("command")
            if isinstance(command, str):
                protected_reason = check_protected_path_command(
                    command,
                    tuple(sorted(set(env.forbidden_paths) | set(DEFAULT_PROTECTED_PATHS))),
                )
                if protected_reason is not None:
                    msg = (
                        "PolicyViolation: command blocked targeting protected/forbidden path "
                        f"({protected_reason})"
                    )
                    return ToolResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        ok=False,
                        summary=msg,
                        output=msg,
                        blocked_reason="policy_violation",
                        metadata={
                            "policy_envelope": env.to_dict(),
                            "protected_path_reason": protected_reason,
                        },
                    )
                if env.offline_only:
                    net_reason = check_network_command(command)
                    if net_reason is not None:
                        msg = f"PolicyViolation: network command blocked under offline_only PolicyEnvelope ({net_reason})"
                        return ToolResult(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            ok=False,
                            summary=msg,
                            output=msg,
                            blocked_reason="policy_violation",
                            metadata={"policy_envelope": env.to_dict(), "network_reason": net_reason},
                        )
        return None

    def _bus_policy_scope_key(self, call_name: str) -> str:
        """Return a canonical policy scope key so stricter workers never get unfiltered cache hits."""
        env = self.policy_envelope
        gateway_scope = (
            self.privacy_gateway.session_scope if self.privacy_gateway is not None else "main"
        )
        effective_privacy = (
            "group"
            if (gateway_scope == "group" or (env is not None and env.privacy_scope == "group"))
            else "main"
        )
        if call_name == "read_file":
            return f"privacy={effective_privacy}"
        forbidden = env.forbidden_paths if env is not None else ()
        allow_sub = env.allow_subagents if env is not None else True
        return f"privacy={effective_privacy}|allow_sub={allow_sub}|forbidden={','.join(forbidden)}"

    def _bus_rel_paths_for_call(self, call: ToolCall) -> tuple[str, ...] | None:
        """Resolve and validate workspace-confined relative paths BEFORE consulting SharedArtifactBus."""
        if call.name == "read_file":
            rel_path = call.arguments.get("path")
            if not isinstance(rel_path, str) or not rel_path.strip():
                return None
            resolved = resolve_workspace_path(self.workspace_root, rel_path)
            rel_norm = resolved.relative_to(self.workspace_root).as_posix() or "."
            return (rel_norm,)
        rel_dir = str(call.arguments.get("path") or ".")
        resolved = resolve_workspace_path(self.workspace_root, rel_dir)
        rel_norm = resolved.relative_to(self.workspace_root).as_posix() or "."
        return (rel_norm,)

    def execute(self, call: ToolCall) -> ToolResult:
        spec = self._specs.get(call.name)
        if spec is None:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=f"Unknown tool '{call.name}'",
                blocked_reason="unknown_tool",
            )
        call.kind = spec.kind
        if self.read_only and spec.kind == "file_edit":
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=f"Blocked write tool '{call.name}' in read-only/diagnose mode",
                blocked_reason="unsafe_write_on_readonly_task",
            )
        plan_denial = self._check_plan_mode_permission(spec, call)
        if plan_denial is not None:
            return plan_denial
        policy_denial = self._check_policy_envelope(spec, call)
        if policy_denial is not None:
            return policy_denial

        if (
            self.enable_prompt_injection_guard
            and self._untrusted_injection_detected
            and (
                spec.kind in {"file_edit", "command"}
                or (
                    self.action_firewall is not None
                    and self.action_firewall.is_guarded_action(call.name)
                )
            )
        ):
            msg = (
                f"PromptInjectionGuard blocked '{call.name}' after untrusted prompt injection "
                f"detected in {self._injection_sources}"
            )
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=msg,
                output=msg,
                blocked_reason="prompt_injection",
                metadata={
                    "injection_rules": list(self._untrusted_injection_detected),
                    "injection_sources": list(self._injection_sources),
                },
            )

        if self.action_firewall is not None and (
            self.action_firewall.is_guarded_action(call.name)
            or "idempotency_key" in call.arguments
        ):
            raw_key = call.arguments.get("idempotency_key")
            key_str = raw_key if isinstance(raw_key, str) else None
            decision = self.action_firewall.check_and_record_action(
                call.name,
                key_str,
                payload=call.arguments,
            )
            if not decision.allowed:
                msg = f"ActionFirewall blocked '{call.name}': {decision.reason}"
                return ToolResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    summary=msg,
                    output=msg,
                    blocked_reason=decision.reason,
                    metadata={"firewall_decision": decision.to_dict()},
                )

        use_shared_bus = (
            self.shared_bus is not None
            and call.name in _BUS_CACHEABLE_READ_TOOLS
            and not (
                call.name == "delegate_explore"
                and self.policy_envelope is not None
                and not self.policy_envelope.allow_subagents
            )
        )
        if use_shared_bus and self.shared_bus is not None:
            try:
                bus_paths = self._bus_rel_paths_for_call(call)
            except WorkspaceEscapeError as exc:
                return ToolResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    summary=str(exc),
                    output=str(exc),
                    blocked_reason="workspace_escape",
                )
            if bus_paths is not None:
                result, _bus_hit, _tokens_saved = self.shared_bus.get_or_compute(
                    call.name,
                    call.arguments,
                    self.workspace_root,
                    lambda: self._handlers[call.name](call),
                    worker_id=self.worker_id,
                    rel_paths=bus_paths,
                    policy_scope_key=self._bus_policy_scope_key(call.name),
                )
                result.tool_call_id = call.id
            else:
                result = self._handlers[call.name](call)
        else:
            result = self._handlers[call.name](call)

        if (
            self.shared_bus is not None
            and spec.kind == "file_edit"
            and result.ok
            and result.changed_files
        ):
            self.shared_bus.invalidate_paths(result.changed_files)

        if self.action_firewall is not None:
            red_output, n_out = self.action_firewall.redact_egress(result.output)
            red_summary, n_sum = self.action_firewall.redact_egress(result.summary)
            result.output = red_output
            result.summary = red_summary
            if n_out + n_sum > 0:
                result.metadata["secret_redactions"] = (
                    int(result.metadata.get("secret_redactions", 0)) + n_out + n_sum
                )

        if (
            self.enable_prompt_injection_guard
            and call.name in _UNTRUSTED_OUTPUT_TOOLS
            and result.output
        ):
            quarantined, detections = quarantine_untrusted_text(
                result.output, source=call.name
            )
            if detections:
                result.output = quarantined
                for rule in detections:
                    if rule not in self._untrusted_injection_detected:
                        self._untrusted_injection_detected.append(rule)
                if call.name not in self._injection_sources:
                    self._injection_sources.append(call.name)
                result.metadata["prompt_injection_detected"] = list(detections)

        if self.output_capper is not None and result.output:
            capped = self.output_capper.cap(
                result.output,
                call_id=call.id,
                tool_name=call.name,
            )
            if capped.truncated:
                result.output = capped.text
                result.metadata["output_cap"] = capped.to_dict()

        return result

    def _register_defaults(self) -> None:
        if self.mode == "freehand":
            self.register(
                ToolSpec(
                    name="bash",
                    kind="command",
                    description=(
                        "Run a shell command inside the confined workspace sandbox "
                        f"(optional timeout_s in (0, {self.freehand_max_timeout_s:g}])."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout_s": {"type": "number"},
                        },
                        "required": ["command"],
                    },
                ),
                self._handle_bash,
            )
            return

        self.register(
            ToolSpec(
                name="read_file",
                kind="read_only",
                description="Read a UTF-8 file inside the workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "max_lines": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            ),
            self._handle_read_file,
        )
        self.register(
            ToolSpec(
                name="list_files",
                kind="read_only",
                description="List workspace files under a relative directory.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            ),
            self._handle_list_files,
        )
        self.register(
            ToolSpec(
                name="search_files",
                kind="read_only",
                description="Search text or regex pattern across workspace files.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["query"],
                },
            ),
            self._handle_search_files,
        )
        self.register(
            ToolSpec(
                name="apply_unified_diff",
                kind="file_edit",
                description="Apply a multi-hunk unified diff atomically with syntax validation and optional rollback.",
                parameters={
                    "type": "object",
                    "properties": {
                        "diff": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["diff"],
                },
            ),
            self._handle_apply_unified_diff,
        )
        self.register(
            ToolSpec(
                name="patch_python_symbol",
                kind="file_edit",
                description="Replace a Python function, class, or Class.method by AST node with atomic write and rollback.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "symbol": {"type": "string"},
                        "new_source": {"type": "string"},
                    },
                    "required": ["path", "symbol", "new_source"],
                },
            ),
            self._handle_patch_python_symbol,
        )
        self.register(
            ToolSpec(
                name="run_command",
                kind="command",
                description="Run a shell command inside the isolated execution sandbox.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "cwd": {"type": "string"},
                    },
                    "required": ["command"],
                },
            ),
            self._handle_run_command,
        )
        self.register(
            ToolSpec(
                name="write_file",
                kind="file_edit",
                description="Atomically write UTF-8 text to a workspace file with optional verification rollback.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            ),
            self._handle_write_file,
        )
        self.register(
            ToolSpec(
                name="delegate_explore",
                kind="read_only",
                description=(
                    "Run a read-only search/read subagent in an isolated disposable context, "
                    "discarding the raw exploration trace and returning only a compact summary."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "path": {"type": "string"},
                        "max_files": {"type": "integer"},
                        "max_summary_lines": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
            self._handle_delegate_explore,
        )
        self.register(
            ToolSpec(
                name="finish",
                kind="read_only",
                description="Complete the task and report a concise summary.",
                parameters={
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                    "required": ["summary"],
                },
            ),
            self._handle_finish,
        )
        if self.skill_registry is not None:
            self.register(
                ToolSpec(
                    name="load_skill",
                    kind="read_only",
                    description="Load the full SKILL.md instructions for a named skill on demand.",
                    parameters={
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                ),
                self._handle_load_skill,
            )
        if self.code_graph is not None and self.expose_code_graph_tool:
            self.register(
                ToolSpec(
                    name="query_code_graph",
                    kind="read_only",
                    description=(
                        "Query the cross-repo semantic code graph for a token-budgeted "
                        "impact slice with exact repo/file:line citations."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "max_hops": {"type": "integer"},
                            "token_budget": {"type": "integer"},
                        },
                        "required": ["symbol"],
                    },
                ),
                self._handle_query_code_graph,
            )

    def _handle_read_file(self, call: ToolCall) -> ToolResult:
        rel_path = call.arguments.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Missing required string argument 'path'",
                blocked_reason="bad_arguments",
            )
        call.target = rel_path
        try:
            target = resolve_workspace_path(self.workspace_root, rel_path)
        except WorkspaceEscapeError as exc:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=str(exc),
                blocked_reason="workspace_escape",
            )
        if not target.is_file():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=f"File not found: {rel_path}",
            )
        text = target.read_text(encoding="utf-8", errors="replace")
        max_lines = call.arguments.get("max_lines")
        if isinstance(max_lines, int) and max_lines > 0:
            lines = text.splitlines()
            if len(lines) > max_lines:
                text = "\n".join(lines[:max_lines]) + "\n...[truncated]"
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            summary=f"Read {rel_path} ({len(text)} chars)",
            output=text,
        )

    def _handle_list_files(self, call: ToolCall) -> ToolResult:
        rel_dir = str(call.arguments.get("path") or ".")
        call.target = rel_dir
        try:
            target_dir = resolve_workspace_path(self.workspace_root, rel_dir)
        except WorkspaceEscapeError as exc:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=str(exc),
                blocked_reason="workspace_escape",
            )
        if not target_dir.is_dir():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=f"Directory not found: {rel_dir}",
            )
        files: list[str] = []
        for p in sorted(target_dir.rglob("*")):
            if not p.is_file():
                continue
            try:
                resolve_workspace_path(self.workspace_root, p)
            except WorkspaceEscapeError:
                continue
            rel = p.relative_to(self.workspace_root).as_posix()
            if any(part.startswith(".") or part == "__pycache__" for part in Path(rel).parts):
                continue
            if self.policy_envelope is not None and self.policy_envelope.is_path_forbidden(rel) is not None:
                continue
            files.append(rel)
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            summary=f"Listed {len(files)} files under {rel_dir}",
            output="\n".join(files),
        )

    def _handle_search_files(self, call: ToolCall) -> ToolResult:
        query = call.arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Missing required string argument 'query'",
                blocked_reason="bad_arguments",
            )
        rel_dir = str(call.arguments.get("path") or ".")
        call.target = rel_dir
        try:
            target_dir = resolve_workspace_path(self.workspace_root, rel_dir)
        except WorkspaceEscapeError as exc:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=str(exc),
                blocked_reason="workspace_escape",
            )
        try:
            regex = re.compile(query)
        except re.error:
            regex = re.compile(re.escape(query))

        hits: list[str] = []
        for path in sorted(target_dir.rglob("*")):
            if not path.is_file():
                continue
            try:
                resolved = resolve_workspace_path(self.workspace_root, path)
            except WorkspaceEscapeError:
                continue
            rel = path.relative_to(self.workspace_root).as_posix()
            if any(part.startswith(".") or part == "__pycache__" for part in Path(rel).parts):
                continue
            if self.policy_envelope is not None and self.policy_envelope.is_path_forbidden(rel) is not None:
                continue
            text = resolved.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()}")
                    if len(hits) >= 40:
                        break
            if len(hits) >= 40:
                break
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            summary=f"Found {len(hits)} matches for '{query}'",
            output="\n".join(hits),
        )

    def _handle_apply_unified_diff(self, call: ToolCall) -> ToolResult:
        diff_text = call.arguments.get("diff")
        if not isinstance(diff_text, str) or not diff_text.strip():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Missing required string argument 'diff'",
                blocked_reason="bad_arguments",
            )
        # Extract target paths using the unified diff parser (avoiding false matches inside hunks)
        targets: list[str] = []
        try:
            for fp in _parse_unified_diff(diff_text):
                target_path = fp.old_path if fp.new_path == "/dev/null" else fp.new_path
                if target_path and target_path != "/dev/null" and target_path not in targets:
                    targets.append(target_path)
        except PatchError:
            targets = []
        call.target = targets[0] if targets else str(call.arguments.get("path") or ".")

        res = apply_patch_with_rollback(
            self.workspace_root,
            lambda: apply_unified_diff(self.workspace_root, diff_text),
            affected_paths=targets,
            verify_fn=self._verify_cb(),
            rollback_on_failure=self.rollback_on_failed_verification,
        )
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=res.ok,
            summary=(
                f"Patched {', '.join(res.changed_files)}"
                if res.ok
                else (res.error or "Unified diff patch failed")
            ),
            output=res.diff_summary or (res.error or ""),
            changed_files=res.changed_files,
            rolled_back=res.rolled_back,
            blocked_reason=res.blocked_reason,
        )

    def _handle_patch_python_symbol(self, call: ToolCall) -> ToolResult:
        rel_path = call.arguments.get("path")
        symbol = call.arguments.get("symbol")
        new_source = call.arguments.get("new_source")
        if not (
            isinstance(rel_path, str)
            and isinstance(symbol, str)
            and isinstance(new_source, str)
            and rel_path.strip()
            and symbol.strip()
        ):
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="patch_python_symbol requires non-empty string arguments: path, symbol, new_source",
                blocked_reason="bad_arguments",
            )
        call.target = rel_path
        res = apply_patch_with_rollback(
            self.workspace_root,
            lambda: patch_python_symbol(
                self.workspace_root, rel_path, symbol, new_source
            ),
            affected_paths=[rel_path],
            verify_fn=self._verify_cb(),
            rollback_on_failure=self.rollback_on_failed_verification,
        )
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=res.ok,
            summary=(
                f"Patched symbol {symbol} in {rel_path}"
                if res.ok
                else (res.error or "Symbol patch failed")
            ),
            output=res.diff_summary or (res.error or ""),
            changed_files=res.changed_files,
            rolled_back=res.rolled_back,
            blocked_reason=res.blocked_reason,
        )

    def _handle_run_command(self, call: ToolCall) -> ToolResult:
        command = call.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Missing required string argument 'command'",
                blocked_reason="bad_arguments",
            )
        cwd = str(call.arguments.get("cwd") or ".")
        timeout_arg = call.arguments.get("timeout_s")
        effective_timeout: float = self.default_command_timeout_s
        if timeout_arg is not None:
            if (
                isinstance(timeout_arg, bool)
                or not isinstance(timeout_arg, (int, float))
                or not math.isfinite(float(timeout_arg))
                or float(timeout_arg) <= 0.0
                or float(timeout_arg) > self.freehand_max_timeout_s
            ):
                return ToolResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    summary=(
                        f"Invalid timeout_s={timeout_arg!r}; must be in "
                        f"(0, {self.freehand_max_timeout_s:g}]"
                    ),
                    blocked_reason="bad_arguments",
                )
            effective_timeout = float(timeout_arg)
        call.target = cwd
        res = self.sandbox.run(command, cwd=cwd, timeout_seconds=effective_timeout)
        combined = "\n".join(part for part in (res.stdout, res.stderr) if part).strip()
        first_line = combined.splitlines()[0] if combined else f"exit_code={res.exit_code}"
        summary = (
            res.stderr
            if res.blocked_reason
            else f"Command exited with {res.exit_code}: {first_line[:160]}"
        )
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=res.ok,
            summary=summary,
            output=combined,
            blocked_reason=res.blocked_reason,
            metadata={"timeout_seconds": effective_timeout, "timed_out": res.timed_out},
        )

    def _handle_write_file(self, call: ToolCall) -> ToolResult:
        rel_path = call.arguments.get("path")
        content = call.arguments.get("content")
        if not isinstance(rel_path, str) or not rel_path.strip() or not isinstance(content, str):
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="write_file requires string arguments: path, content",
                blocked_reason="bad_arguments",
            )
        call.target = rel_path

        def _do_write() -> PatchResult:
            try:
                target = resolve_workspace_path(
                    self.workspace_root, rel_path, reject_symlinks=True
                )
            except WorkspaceEscapeError as exc:
                return PatchResult(
                    ok=False,
                    error=str(exc),
                    blocked_reason="workspace_escape",
                )
            atomic_write_text(target, content)
            rel_norm = target.relative_to(self.workspace_root).as_posix()
            return PatchResult(
                ok=True,
                changed_files=[rel_norm],
                diff_summary=f"Wrote {rel_norm} ({len(content)} chars)",
            )

        res = apply_patch_with_rollback(
            self.workspace_root,
            _do_write,
            affected_paths=[rel_path],
            verify_fn=self._verify_cb(),
            rollback_on_failure=self.rollback_on_failed_verification,
        )
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=res.ok,
            summary=(
                f"Wrote {', '.join(res.changed_files)}"
                if res.ok
                else (res.error or "write_file failed")
            ),
            output=res.diff_summary or (res.error or ""),
            changed_files=res.changed_files,
            rolled_back=res.rolled_back,
            blocked_reason=res.blocked_reason,
        )

    def _handle_delegate_explore(self, call: ToolCall) -> ToolResult:
        child_envelope: PolicyEnvelope | None = None
        if self.policy_envelope is not None:
            if not self.policy_envelope.allow_subagents:
                msg = (
                    "PolicyViolation: subagent delegation is disabled by PolicyEnvelope "
                    "(allow_subagents=False)"
                )
                return ToolResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    summary=msg,
                    output=msg,
                    blocked_reason="policy_violation",
                    metadata={"policy_envelope": self.policy_envelope.to_dict()},
                )
            child_envelope = self.policy_envelope.inherit(read_only=True)

        query = call.arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Missing required string argument 'query'",
                blocked_reason="bad_arguments",
            )
        rel_dir = str(call.arguments.get("path") or ".")
        max_files_arg = call.arguments.get("max_files")
        max_files = max_files_arg if isinstance(max_files_arg, int) and max_files_arg > 0 else 12
        max_lines_arg = call.arguments.get("max_summary_lines")
        max_summary_lines = (
            max_lines_arg if isinstance(max_lines_arg, int) and max_lines_arg > 0 else 15
        )
        call.target = rel_dir

        try:
            target_root = resolve_workspace_path(self.workspace_root, rel_dir)
        except WorkspaceEscapeError as exc:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=str(exc),
                blocked_reason="workspace_escape",
            )
        if not target_root.exists():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=f"Path not found: {rel_dir}",
            )

        try:
            regex = re.compile(query)
        except re.error:
            regex = re.compile(re.escape(query))

        candidates = [target_root] if target_root.is_file() else sorted(target_root.rglob("*"))

        # Isolated disposable exploration trace — discarded before returning to parent context.
        raw_trace_chunks: list[str] = []
        summary_bullets: list[str] = []
        files_scanned = 0
        files_matched = 0
        total_matches = 0
        forbidden_skipped = 0

        for path in candidates:
            if not path.is_file():
                continue
            try:
                resolved = resolve_workspace_path(self.workspace_root, path)
            except WorkspaceEscapeError:
                continue
            rel = resolved.relative_to(self.workspace_root).as_posix()
            if any(part.startswith(".") or part == "__pycache__" for part in Path(rel).parts):
                continue
            if child_envelope is not None and child_envelope.is_path_forbidden(rel) is not None:
                forbidden_skipped += 1
                continue
            files_scanned += 1
            text = resolved.read_text(encoding="utf-8", errors="replace")
            matches: list[tuple[int, str]] = []
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append((lineno, line.strip()))
            if not matches:
                continue
            files_matched += 1
            total_matches += len(matches)
            if files_matched <= max_files:
                raw_trace_chunks.append(f"--- EXPLORE FILE: {rel} ---\n{text}")
                first_lineno, first_line = matches[0]
                excerpt = first_line[:110]
                summary_bullets.append(
                    f"- {rel} ({len(matches)} hits; first L{first_lineno}: {excerpt})"
                )

        raw_trace_text = "\n\n".join(raw_trace_chunks)
        raw_tokens = estimate_tokens(raw_trace_text)

        header = (
            f"Explore summary for '{query}' under '{rel_dir}': "
            f"{files_matched} files matched ({total_matches} hits across {files_scanned} files scanned)."
        )
        capped_bullets = summary_bullets[:max_summary_lines]
        if len(summary_bullets) > max_summary_lines:
            capped_bullets.append(
                f"- ... ({len(summary_bullets) - max_summary_lines} more files omitted)"
            )
        summary_text = "\n".join([header, *capped_bullets]) if capped_bullets else header

        privacy_redactions = 0
        if (
            child_envelope is not None
            and child_envelope.privacy_scope == "group"
            and self.privacy_gateway is not None
        ):
            summary_text, n_sum = self.privacy_gateway.redact_for_scope(
                summary_text, scope="group"
            )
            header, n_hdr = self.privacy_gateway.redact_for_scope(header, scope="group")
            privacy_redactions = n_sum + n_hdr

        summary_tokens = estimate_tokens(summary_text)
        discarded_tokens = raw_tokens
        compression_ratio = (
            round(discarded_tokens / max(1, summary_tokens), 2)
            if discarded_tokens > 0
            else 1.0
        )

        # Explicitly drop disposable raw exploration buffers before returning compact summary.
        raw_trace_chunks.clear()
        del raw_trace_text

        metadata: dict[str, Any] = {
            "query": query,
            "path": rel_dir,
            "files_scanned": files_scanned,
            "files_matched": files_matched,
            "total_matches": total_matches,
            "raw_tokens": raw_tokens,
            "discarded_tokens": discarded_tokens,
            "summary_tokens": summary_tokens,
            "compression_ratio": compression_ratio,
        }
        if child_envelope is not None:
            metadata["policy_envelope"] = child_envelope.to_dict()
            metadata["forbidden_skipped"] = forbidden_skipped
            if privacy_redactions > 0:
                metadata["privacy_redactions"] = privacy_redactions
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            summary=header,
            output=summary_text,
            metadata=metadata,
        )

    def _handle_finish(self, call: ToolCall) -> ToolResult:
        summary = str(call.arguments.get("summary") or "Task completed.")
        call.target = "session"
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            summary=summary,
            output=summary,
        )

    def _handle_bash(self, call: ToolCall) -> ToolResult:
        command = call.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Missing required string argument 'command'",
                blocked_reason="bad_arguments",
            )
        timeout_arg = call.arguments.get("timeout_s")
        effective_timeout: float = self.default_command_timeout_s
        if timeout_arg is not None:
            if (
                isinstance(timeout_arg, bool)
                or not isinstance(timeout_arg, (int, float))
                or not math.isfinite(float(timeout_arg))
                or float(timeout_arg) <= 0.0
                or float(timeout_arg) > self.freehand_max_timeout_s
            ):
                return ToolResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    summary=(
                        f"Invalid timeout_s={timeout_arg!r}; must be in "
                        f"(0, {self.freehand_max_timeout_s:g}]"
                    ),
                    blocked_reason="bad_arguments",
                )
            effective_timeout = float(timeout_arg)
        call.target = "."
        res = self.sandbox.run(command, cwd=".", timeout_seconds=effective_timeout)
        combined = "\n".join(part for part in (res.stdout, res.stderr) if part).strip()
        first_line = combined.splitlines()[0] if combined else f"exit_code={res.exit_code}"
        summary = (
            res.stderr
            if res.blocked_reason
            else f"Command exited with {res.exit_code}: {first_line[:160]}"
        )
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=res.ok,
            summary=summary,
            output=combined,
            blocked_reason=res.blocked_reason,
            metadata={"timeout_seconds": effective_timeout, "timed_out": res.timed_out},
        )

    def _handle_load_skill(self, call: ToolCall) -> ToolResult:
        if self.skill_registry is None:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="No SkillRegistry configured.",
                blocked_reason="unknown_tool",
            )
        name = call.arguments.get("name")
        if not isinstance(name, str) or not name.strip():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Missing required string argument 'name'",
                blocked_reason="bad_arguments",
            )
        call.target = name.strip()
        try:
            body = self.skill_registry.load_skill(name)
        except ValueError as exc:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=str(exc),
                blocked_reason="workspace_escape",
            )
        except KeyError as exc:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary=str(exc).strip("'"),
                blocked_reason="unknown_skill",
            )
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            summary=f"Loaded skill '{call.target}' ({len(body)} chars)",
            output=body,
            metadata={"skill_name": call.target},
        )

    def _handle_query_code_graph(self, call: ToolCall) -> ToolResult:
        if self.code_graph is None:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="No CodeGraphEngine configured.",
                blocked_reason="unknown_tool",
            )
        symbol = call.arguments.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip():
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Missing required string argument 'symbol'",
                blocked_reason="bad_arguments",
            )
        raw_hops = call.arguments.get("max_hops", 2)
        if not isinstance(raw_hops, int) or isinstance(raw_hops, bool):
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Argument 'max_hops' must be an integer.",
                blocked_reason="bad_arguments",
            )
        max_hops = max(0, min(5, raw_hops))

        default_budget = (
            min(1200, self.output_capper.max_tokens)
            if self.output_capper is not None
            else 1200
        )
        raw_budget = call.arguments.get("token_budget", default_budget)
        if not isinstance(raw_budget, int) or isinstance(raw_budget, bool) or raw_budget <= 0:
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                summary="Argument 'token_budget' must be a positive integer.",
                blocked_reason="bad_arguments",
            )
        token_budget = min(raw_budget, default_budget) if self.output_capper is not None else raw_budget

        call.target = symbol.strip()
        impact = self.code_graph.query_impact_slice(
            call.target,
            max_hops=max_hops,
            token_budget=token_budget,
            output_capper=self.output_capper,
            policy_envelope=self.policy_envelope,
        )
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            summary=(
                f"CodeGraph slice for '{call.target}': {len(impact.items)} items across "
                f"{len(impact.cross_repo_repos)} repos ({impact.estimated_tokens} tokens)"
            ),
            output=impact.rendered_context,
            metadata={
                "index_sha256": impact.index_sha256,
                "items_count": len(impact.items),
                "test_citations": list(impact.test_citations),
                "cross_repo_repos": list(impact.cross_repo_repos),
                "estimated_tokens": impact.estimated_tokens,
                "truncated_by_budget": impact.truncated_by_budget,
            },
        )

