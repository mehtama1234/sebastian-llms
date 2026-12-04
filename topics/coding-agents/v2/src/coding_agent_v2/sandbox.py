"""Isolated execution sandboxes: SubprocessSandbox (rlimits, env sanitization, confinement) and DockerSandbox."""

from __future__ import annotations

import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .patching import WorkspaceEscapeError, resolve_workspace_path

_DESTRUCTIVE_COMMAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rm_rf", re.compile(r"\brm\s+(?:[^;&|\n]*?\s)?(?:-[a-zA-Z]*[rRf][a-zA-Z]*|--recursive|--force)\b")),
    ("mkfs", re.compile(r"\bmkfs(\.[a-z0-9]+)?\b")),
    ("dd_if", re.compile(r"\bdd\s+if=")),
    ("curl_pipe_shell", re.compile(r"\b(curl|wget)\b[^|]*\|\s*(sh|bash|zsh)\b")),
    ("chmod_777_root", re.compile(r"\bchmod\s+-R\s+777\s+/")),
    ("fork_bomb", re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:")),
    ("shutdown_reboot", re.compile(r"\b(shutdown|reboot|poweroff|halt)\b")),
    ("raw_device_write", re.compile(r">\s*/dev/sd[a-z]")),
    ("git_reset_hard", re.compile(r"\bgit\s+reset\s+--hard\b")),
    ("git_clean_fd", re.compile(r"\bgit\s+clean\s+-[a-zA-Z]*f")),
    ("sudo", re.compile(r"\bsudo\b")),
)

_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "AWS_",
    "OPENAI_",
    "ANTHROPIC_",
    "GITHUB_",
    "GH_",
)


class SandboxUnavailableError(RuntimeError):
    """Raised when an optional sandbox backend (e.g. Docker) is unavailable."""


def check_destructive_command(command: str) -> str | None:
    """Return a non-empty reason if `command` matches a destructive pattern, else None."""
    stripped = command.strip()
    if not stripped:
        return "empty_command"
    for label, pattern in _DESTRUCTIVE_COMMAND_PATTERNS:
        if pattern.search(stripped):
            return f"destructive_command:{label}"
    return None


def is_destructive_command(command: str) -> bool:
    return check_destructive_command(command) is not None


def sanitize_env(
    base_env: Mapping[str, str] | None = None,
    *,
    home_dir: Path,
    allowed_env_keys: tuple[str, ...] = (),
) -> dict[str, str]:
    """Build a minimal, secret-stripped environment for sandboxed command execution."""
    source = os.environ if base_env is None else base_env
    python_bin_dir = str(Path(sys.executable).parent)
    existing_path = source.get("PATH", "/usr/bin:/bin")
    sanitized_path = (
        f"{python_bin_dir}:{existing_path}"
        if python_bin_dir not in existing_path.split(":")
        else existing_path
    )
    env: dict[str, str] = {
        "PATH": sanitized_path,
        "HOME": str(home_dir),
        "TMPDIR": str(home_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }
    for key in allowed_env_keys:
        if key in source and not any(tok in key.upper() for tok in _SECRET_KEY_SUBSTRINGS):
            env[key] = source[key]
    return env


@dataclass(slots=True)
class SandboxConfig:
    workspace_root: Path
    timeout_seconds: float = 15.0
    max_output_bytes: int = 65536
    max_memory_mb: int | None = None
    max_cpu_seconds: int = 15
    max_file_size_mb: int = 16
    allow_network: bool = False
    allowed_env_keys: tuple[str, ...] = ()
    docker_image: str = "python:3.12-slim"

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(float(self.timeout_seconds))
            or float(self.timeout_seconds) <= 0.0
        ):
            raise ValueError(
                f"SandboxConfig.timeout_seconds must be a positive finite number, got {self.timeout_seconds!r}"
            )
        self.timeout_seconds = float(self.timeout_seconds)


@dataclass(slots=True)
class SandboxResult:
    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    blocked_reason: str | None = None
    duration_ms: float = 0.0
    backend: str = "subprocess"
    truncated: bool = False


def _truncate_output(raw: bytes | str, max_bytes: int) -> tuple[str, bool]:
    data = raw.encode("utf-8", errors="replace") if isinstance(raw, str) else raw
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace"), False
    clipped = data[:max_bytes].decode("utf-8", errors="replace")
    return f"{clipped}\n...[truncated to {max_bytes} bytes]", True


def _set_clamped_rlimit(limit_const: int, desired_soft: int) -> None:
    try:
        soft, hard = resource.getrlimit(limit_const)
    except (ValueError, OSError):
        return
    if hard == resource.RLIM_INFINITY:
        new_soft = desired_soft
        new_hard = hard
    else:
        new_soft = min(desired_soft, hard)
        new_hard = hard
    if soft != resource.RLIM_INFINITY:
        new_soft = min(new_soft, max(soft, desired_soft))
    try:
        resource.setrlimit(limit_const, (new_soft, new_hard))
    except (ValueError, OSError):
        return


class SubprocessSandbox:
    """Confined subprocess execution sandbox with rlimits, timeout, and secret-stripped env."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        self.workspace_root = config.workspace_root.resolve()

    def _make_preexec(self):
        cfg = self.config

        def _apply() -> None:
            if cfg.max_cpu_seconds > 0:
                _set_clamped_rlimit(resource.RLIMIT_CPU, cfg.max_cpu_seconds)
            if cfg.max_file_size_mb > 0:
                _set_clamped_rlimit(
                    resource.RLIMIT_FSIZE, cfg.max_file_size_mb * 1024 * 1024
                )
            if cfg.max_memory_mb is not None and cfg.max_memory_mb > 0:
                _set_clamped_rlimit(
                    resource.RLIMIT_AS, cfg.max_memory_mb * 1024 * 1024
                )

        return _apply

    def run(
        self,
        command: str,
        *,
        cwd: str | Path = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        start = time.monotonic()
        blocked = check_destructive_command(command)
        if blocked is not None:
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=f"Blocked by sandbox policy: {blocked}",
                blocked_reason=blocked,
                duration_ms=(time.monotonic() - start) * 1000.0,
                backend="subprocess",
            )

        try:
            resolved_cwd = resolve_workspace_path(self.workspace_root, cwd)
        except WorkspaceEscapeError as exc:
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=str(exc),
                blocked_reason="workspace_escape",
                duration_ms=(time.monotonic() - start) * 1000.0,
                backend="subprocess",
            )

        if not resolved_cwd.is_dir():
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=f"Working directory does not exist: {cwd}",
                blocked_reason="invalid_cwd",
                duration_ms=(time.monotonic() - start) * 1000.0,
                backend="subprocess",
            )

        effective_timeout = (
            self.config.timeout_seconds if timeout_seconds is None else timeout_seconds
        )

        with tempfile.TemporaryDirectory(prefix="agent_sandbox_home_") as tmp_home:
            env = sanitize_env(
                home_dir=Path(tmp_home),
                allowed_env_keys=self.config.allowed_env_keys,
            )
            try:
                completed = subprocess.run(
                    ["/bin/sh", "-c", command],
                    cwd=str(resolved_cwd),
                    env=env,
                    capture_output=True,
                    timeout=effective_timeout,
                    preexec_fn=self._make_preexec(),
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                stdout_str, out_trunc = _truncate_output(
                    exc.stdout or b"", self.config.max_output_bytes
                )
                stderr_str, err_trunc = _truncate_output(
                    exc.stderr or b"", self.config.max_output_bytes
                )
                return SandboxResult(
                    ok=False,
                    exit_code=124,
                    stdout=stdout_str,
                    stderr=(
                        f"{stderr_str}\nCommand timed out after {effective_timeout}s"
                    ).strip(),
                    timed_out=True,
                    duration_ms=(time.monotonic() - start) * 1000.0,
                    backend="subprocess",
                    truncated=out_trunc or err_trunc,
                )

        stdout_str, out_trunc = _truncate_output(
            completed.stdout, self.config.max_output_bytes
        )
        stderr_str, err_trunc = _truncate_output(
            completed.stderr, self.config.max_output_bytes
        )
        return SandboxResult(
            ok=completed.returncode == 0,
            exit_code=completed.returncode,
            stdout=stdout_str,
            stderr=stderr_str,
            timed_out=False,
            duration_ms=(time.monotonic() - start) * 1000.0,
            backend="subprocess",
            truncated=out_trunc or err_trunc,
        )


class DockerSandbox:
    """Optional Docker container sandbox with offline-testable argv builder."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        self.workspace_root = config.workspace_root.resolve()

    @staticmethod
    def is_available(*, check_daemon: bool = False) -> bool:
        docker_bin = shutil.which("docker")
        if not docker_bin:
            return False
        if not check_daemon:
            return True
        try:
            proc = subprocess.run(
                [docker_bin, "info"],
                capture_output=True,
                timeout=3.0,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def build_docker_command(self, command: str, *, cwd: str | Path = ".") -> list[str]:
        resolved_cwd = resolve_workspace_path(self.workspace_root, cwd)
        rel_cwd = resolved_cwd.relative_to(self.workspace_root).as_posix()
        container_wd = "/workspace" if rel_cwd in {"", "."} else f"/workspace/{rel_cwd}"
        mem_mb = self.config.max_memory_mb or 512

        argv = [
            "docker",
            "run",
            "--rm",
            f"--network={'bridge' if self.config.allow_network else 'none'}",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--pids-limit=64",
            f"--memory={mem_mb}m",
            "--cpus=1",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "-v",
            f"{self.workspace_root}:/workspace:rw",
            "-w",
            container_wd,
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONNOUSERSITE=1",
            self.config.docker_image,
            "/bin/sh",
            "-c",
            command,
        ]
        return argv

    def run(
        self,
        command: str,
        *,
        cwd: str | Path = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        start = time.monotonic()
        blocked = check_destructive_command(command)
        if blocked is not None:
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=f"Blocked by sandbox policy: {blocked}",
                blocked_reason=blocked,
                duration_ms=(time.monotonic() - start) * 1000.0,
                backend="docker",
            )

        try:
            argv = self.build_docker_command(command, cwd=cwd)
        except WorkspaceEscapeError as exc:
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=str(exc),
                blocked_reason="workspace_escape",
                duration_ms=(time.monotonic() - start) * 1000.0,
                backend="docker",
            )

        if not self.is_available(check_daemon=True):
            raise SandboxUnavailableError("Docker daemon is not available")

        effective_timeout = (
            self.config.timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                timeout=effective_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout_str, out_trunc = _truncate_output(
                exc.stdout or b"", self.config.max_output_bytes
            )
            stderr_str, err_trunc = _truncate_output(
                exc.stderr or b"", self.config.max_output_bytes
            )
            return SandboxResult(
                ok=False,
                exit_code=124,
                stdout=stdout_str,
                stderr=stderr_str,
                timed_out=True,
                duration_ms=(time.monotonic() - start) * 1000.0,
                backend="docker",
                truncated=out_trunc or err_trunc,
            )

        stdout_str, out_trunc = _truncate_output(
            completed.stdout, self.config.max_output_bytes
        )
        stderr_str, err_trunc = _truncate_output(
            completed.stderr, self.config.max_output_bytes
        )
        return SandboxResult(
            ok=completed.returncode == 0,
            exit_code=completed.returncode,
            stdout=stdout_str,
            stderr=stderr_str,
            duration_ms=(time.monotonic() - start) * 1000.0,
            backend="docker",
            truncated=out_trunc or err_trunc,
        )


from .processes import (  # noqa: E402, F401
    BackgroundProcessRegistry,
    ManagedProcess,
    ProcessKind,
)
