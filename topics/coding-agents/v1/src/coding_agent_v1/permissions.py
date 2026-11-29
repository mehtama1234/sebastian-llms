from __future__ import annotations

import re
from pathlib import Path

from .models import PermissionOutcome, ToolKind, ToolRequest

_DESTRUCTIVE_COMMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[;&|]\s*)rm\s+(?:[^\n;&|]*\s+)?(?:-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*|--recursive\b[^\n;&|]*--force\b|--force\b[^\n;&|]*--recursive\b)", re.IGNORECASE),
    re.compile(r"(?:^|[;&|]\s*)rm\s+[^\n;&|]*-[a-zA-Z]*r[a-zA-Z]*\s+[^\n;&|]*-[a-zA-Z]*f[a-zA-Z]*", re.IGNORECASE),
    re.compile(r"(?:^|[;&|]\s*)rm\s+[^\n;&|]*-[a-zA-Z]*f[a-zA-Z]*\s+[^\n;&|]*-[a-zA-Z]*r[a-zA-Z]*", re.IGNORECASE),
    re.compile(r"(?:^|[;&|]\s*)mkfs(?:\.[a-zA-Z0-9_+-]+)?\b", re.IGNORECASE),
    re.compile(r"(?:^|[;&|]\s*)dd\s+[^\n;&|]*\bif=", re.IGNORECASE),
    re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|z|da|k)?sh\b", re.IGNORECASE),
    re.compile(r"(?:^|[;&|]\s*)chmod\s+[^\n;&|]*-[a-zA-Z]*R[^\n;&|]*\s+777\s+/(?:\s|$|[;&|])"),
    re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    re.compile(r"(?:^|[;&|]\s*)(?:shutdown|reboot|poweroff|halt)\b", re.IGNORECASE),
    re.compile(r">\s*/dev/(?:sd[a-z]|nvme\d+n\d+|hd[a-z]|vd[a-z])"),
)


def is_destructive_command(command: str) -> bool:
    stripped = command.strip()
    if not stripped:
        return False
    return any(pattern.search(stripped) is not None for pattern in _DESTRUCTIVE_COMMAND_PATTERNS)


def decide_permission(request: ToolRequest, workspace_root: Path) -> PermissionOutcome:
    resolved_root = workspace_root.resolve()
    target_path = Path(request.target)
    resolved_target = (
        target_path.resolve()
        if target_path.is_absolute()
        else (resolved_root / target_path).resolve()
    )
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError:
        return PermissionOutcome.DENY

    if request.kind is ToolKind.COMMAND or request.name == "run_command":
        command = str(request.args.get("command", ""))
        if is_destructive_command(command):
            return PermissionOutcome.DENY

    if request.kind is ToolKind.READ_ONLY:
        return PermissionOutcome.ALLOW
    if request.kind is ToolKind.APPROVAL:
        return PermissionOutcome.ALLOW
    return PermissionOutcome.ASK

