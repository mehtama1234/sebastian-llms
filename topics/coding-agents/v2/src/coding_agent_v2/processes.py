"""Background process registry distinguishing persistent daemons from ephemeral commands."""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .guardrails import check_network_command
from .patching import resolve_workspace_path
from .sandbox import check_destructive_command, sanitize_env

ProcessKind = Literal["ephemeral", "daemon"]


@dataclass(slots=True)
class ManagedProcess:
    """Metadata record for a workspace-confined background process."""

    process_id: str
    name: str
    command: str
    kind: ProcessKind
    pid: int
    started_at: float
    cwd: str
    status: str = "running"
    exit_code: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "process_id": self.process_id,
            "name": self.name,
            "command": self.command,
            "kind": self.kind,
            "pid": self.pid,
            "started_at": self.started_at,
            "cwd": self.cwd,
            "status": self.status,
            "exit_code": self.exit_code,
        }


class BackgroundProcessRegistry:
    """Tracks confined background subprocesses with daemon vs. ephemeral lifecycle isolation.

    Guarantees:
    - Always confines `cwd` to `workspace_root` via `resolve_workspace_path`.
    - Always sanitizes environment variables via `sanitize_env`.
    - Blocks destructive commands (and network commands when `allow_network=False`).
    - `teardown_ephemeral()` terminates ONLY `kind="ephemeral"` processes, leaving
      `kind="daemon"` services (e.g., `pypi-server`) alive for verification steps.
    - `shutdown_all()` terminates every managed process and cleans up temporary state.
    """

    def __init__(
        self,
        *,
        workspace_root: Path,
        allowed_env_keys: tuple[str, ...] = (),
        allow_network: bool = False,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.allowed_env_keys = allowed_env_keys
        self.allow_network = allow_network
        self._records: dict[str, ManagedProcess] = {}
        self._handles: dict[str, subprocess.Popen[bytes]] = {}
        self._temp_home: tempfile.TemporaryDirectory[str] | None = None

    def _ensure_temp_home(self) -> Path:
        if self._temp_home is None:
            self._temp_home = tempfile.TemporaryDirectory(prefix="agent_bg_home_")
        return Path(self._temp_home.name)

    def _refresh_status(self, process_id: str) -> None:
        record = self._records[process_id]
        proc = self._handles[process_id]
        code = proc.poll()
        if code is not None:
            record.exit_code = code
            if record.status == "running":
                record.status = "exited"

    def spawn(
        self,
        *,
        name: str,
        command: str,
        kind: ProcessKind = "ephemeral",
        cwd: str | Path = ".",
    ) -> ManagedProcess:
        if kind not in ("ephemeral", "daemon"):
            raise ValueError(f"Invalid process kind {kind!r}; expected 'ephemeral' or 'daemon'.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Process name must be a non-empty string.")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Command must be a non-empty string.")

        blocked = check_destructive_command(command)
        if blocked is not None:
            raise PermissionError(f"Blocked by sandbox policy: {blocked}")
        if not self.allow_network:
            net_blocked = check_network_command(command)
            if net_blocked is not None:
                raise PermissionError(f"Blocked by offline policy: {net_blocked}")

        resolved_cwd = resolve_workspace_path(self.workspace_root, cwd)
        if not resolved_cwd.is_dir():
            raise FileNotFoundError(f"Working directory does not exist: {cwd}")

        env = sanitize_env(
            home_dir=self._ensure_temp_home(),
            allowed_env_keys=self.allowed_env_keys,
        )
        proc = subprocess.Popen(
            ["/bin/sh", "-c", command],
            cwd=str(resolved_cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        process_id = f"proc-{uuid.uuid4().hex[:8]}"
        rel_cwd = resolved_cwd.relative_to(self.workspace_root).as_posix() or "."
        record = ManagedProcess(
            process_id=process_id,
            name=name.strip(),
            command=command,
            kind=kind,
            pid=proc.pid,
            started_at=time.monotonic(),
            cwd=rel_cwd,
            status="running",
            exit_code=None,
        )
        self._records[process_id] = record
        self._handles[process_id] = proc
        return record

    def register_daemon(
        self,
        *,
        name: str,
        command: str,
        cwd: str | Path = ".",
    ) -> ManagedProcess:
        """Spawn and register a persistent daemon process preserved across ephemeral teardown."""
        return self.spawn(name=name, command=command, kind="daemon", cwd=cwd)

    def get(self, process_id: str) -> ManagedProcess | None:
        if process_id not in self._records:
            return None
        self._refresh_status(process_id)
        return self._records[process_id]

    def list_processes(self, *, kind: ProcessKind | None = None) -> list[ManagedProcess]:
        if kind is not None and kind not in ("ephemeral", "daemon"):
            raise ValueError(f"Invalid process kind {kind!r}; expected 'ephemeral' or 'daemon'.")
        results: list[ManagedProcess] = []
        for pid in list(self._records):
            self._refresh_status(pid)
            rec = self._records[pid]
            if kind is None or rec.kind == kind:
                results.append(rec)
        return results

    def is_alive(self, process_id: str) -> bool:
        if process_id not in self._handles:
            return False
        self._refresh_status(process_id)
        return self._handles[process_id].poll() is None

    def stop(self, process_id: str, *, grace_seconds: float = 2.0) -> bool:
        if process_id not in self._handles:
            return False
        proc = self._handles[process_id]
        record = self._records[process_id]
        if proc.poll() is not None:
            record.exit_code = proc.returncode
            if record.status == "running":
                record.status = "exited"
            return False

        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            proc.terminate()

        try:
            proc.wait(timeout=max(0.05, grace_seconds))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                proc.kill()
            proc.wait(timeout=2.0)

        record.exit_code = proc.returncode
        record.status = "terminated"
        return True

    def teardown_ephemeral(self, *, grace_seconds: float = 2.0) -> list[str]:
        """Terminate ONLY `kind='ephemeral'` processes, leaving `kind='daemon'` alive."""
        stopped: list[str] = []
        for process_id, record in list(self._records.items()):
            if record.kind == "ephemeral":
                if self.stop(process_id, grace_seconds=grace_seconds):
                    stopped.append(process_id)
        return stopped

    def shutdown_all(self, *, grace_seconds: float = 2.0) -> list[str]:
        """Terminate all managed processes (both ephemeral and daemon) and clean up temp state."""
        stopped: list[str] = []
        for process_id in list(self._records):
            if self.stop(process_id, grace_seconds=grace_seconds):
                stopped.append(process_id)
        if self._temp_home is not None:
            self._temp_home.cleanup()
            self._temp_home = None
        return stopped

    def __enter__(self) -> BackgroundProcessRegistry:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.shutdown_all()
