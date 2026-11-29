"""Tool registry and built-in tools with permission & diagnose-only enforcement."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from .models import ToolCall, ToolResult, ToolSpec
from .patching import (
    PatchError,
    WorkspaceEscapeError,
    _parse_unified_diff,
    apply_patch_with_rollback,
    apply_unified_diff,
    patch_python_symbol,
    resolve_workspace_path,
)
from .sandbox import SubprocessSandbox

ToolHandler = Callable[[ToolCall], ToolResult]


class ToolRegistry:
    """Registry of built-in coding-agent tools with read-only/diagnose safety enforcement."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        sandbox: SubprocessSandbox,
        read_only: bool = False,
        verify_command: str | None = None,
        rollback_on_failed_verification: bool = True,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.sandbox = sandbox
        self.read_only = read_only
        self.verify_command = verify_command
        self.rollback_on_failed_verification = rollback_on_failed_verification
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
        return self._handlers[call.name](call)

    def _register_defaults(self) -> None:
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
        call.target = cwd
        res = self.sandbox.run(command, cwd=cwd)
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
