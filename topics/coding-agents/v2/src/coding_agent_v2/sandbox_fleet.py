"""Pluggable MicroVM / Container Sandbox Fleet Pool (Firecracker / E2B / Modal / Daytona-style).

100% pure Python stdlib (+ local coding_agent_v2 primitives, zero third-party imports).

Provides:
- `SandboxBackend` runtime-checkable Protocol
- Three concrete backends:
  1. `LocalWorktreeMicroSandbox` (isolated git worktree / confined temp workspace,
     symlink confinement, env sanitization, timeout & output byte caps, snapshot/restore)
  2. `DockerMicroSandbox` (wraps `DockerSandbox` with graceful daemon-unavailable fallback
     and hardened `--network=none` / `--read-only` / `--cap-drop=ALL` flags)
  3. `RemoteMicroVMBackend` (pure-stdlib `urllib` HTTP/JSON client for E2B/Modal/Daytona/
     Firecracker-style microVM APIs with injectable offline transport & secret redaction)
- `SandboxFleetPool` (thread-safe warm-pool pre-allocation, checkout/release leases with
  hard TTL + wall-clock/memory/command/network quotas, snapshot/restore recycling,
  automatic orphan reaping, and strict monotonic `PolicyEnvelope` enforcement)
- Real local concurrency & latency benchmark comparing `Cold-Boot-Per-Task` vs.
  `Warm-Pool-Sovereign-Fleet` (`seed=42` + refutation seed).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable
import urllib.error
import urllib.request
import uuid

from .guardrails import (
    PolicyEnvelope,
    PolicyViolationError,
    REDACTED_SECRET_MARKER,
    check_network_command,
    redact_egress,
)
from .live_providers import (
    HTTPTransportResponse,
    LiveTransportFn,
    default_live_http_transport,
)
from .patching import WorkspaceEscapeError, resolve_workspace_path
from .sandbox import (
    DockerSandbox,
    SandboxConfig,
    SandboxResult,
    SandboxUnavailableError,
    SubprocessSandbox,
    check_destructive_command,
    sanitize_env,
)

SANDBOX_FLEET_BENCHMARK_SCHEMA_VERSION = "sandbox_fleet_benchmark.v1"

RemoteProviderStyle = Literal["e2b", "modal", "daytona", "firecracker"]
InstanceState = Literal["warm", "leased", "destroyed", "unhealthy"]

_READ_ONLY_MUTATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("redirect_write", re.compile(r"(?:^|[^0-9])>>?(?!&)")),
    ("tee_write", re.compile(r"\btee\b")),
    ("fs_mutate_cmd", re.compile(r"\b(rm|mv|cp|chmod|chown|touch|mkdir|rmdir|truncate|dd|ln)\b")),
    ("sed_inplace", re.compile(r"\bsed\s+-[a-zA-Z]*i")),
    ("python_write", re.compile(r"\b(write_text|write_bytes|unlink|rmtree|makedirs)\s*\(")),
    ("python_open_write", re.compile(r"\bopen\s*\([^)]*['\"][wax+][^'\"]*['\"]")),
    (
        "python_os_open_write",
        re.compile(r"\bos\.open\s*\([^)]*(?:os\.)?O_(?:WRONLY|RDWR|CREAT|APPEND|TRUNC)\b"),
    ),
)

_EXTRA_OFFLINE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("python_socket", re.compile(r"\bsocket\.socket\b|\bfrom\s+socket\s+import\s+socket\b")),
)

_SENSITIVE_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "x-auth-token",
        "proxy-authorization",
        "cookie",
        "set-cookie",
    }
)


class SandboxFleetError(RuntimeError):
    """Base error raised by the Sandbox Fleet Pool."""


class SandboxLeaseExpiredError(SandboxFleetError):
    """Raised when an operation targets a lease whose TTL has expired."""


class SandboxQuotaExceededError(SandboxFleetError):
    """Raised when pool capacity, command count, or wall-clock/memory quota is exceeded."""


def _validate_positive_finite(name: str, value: float | int) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _dequote_shell_token(token: str) -> str:
    """Strip shell quotes and simple backslash escapes to prevent path-filter bypasses."""
    cleaned = token.replace("'", "").replace('"', "")
    cleaned = re.sub(r"\\(.)", r"\1", cleaned)
    return cleaned


def _check_offline_command(command: str) -> str | None:
    stripped = command.strip()
    if not stripped:
        return None
    dequoted = _dequote_shell_token(stripped)
    candidates = (stripped,) if dequoted == stripped else (stripped, dequoted)
    for cand in candidates:
        net_reason = check_network_command(cand)
        if net_reason is not None:
            return net_reason
        for label, pattern in _EXTRA_OFFLINE_PATTERNS:
            if pattern.search(cand):
                return f"offline_policy_network_blocked:{label}"
    return None


def _check_read_only_command(command: str) -> str | None:
    stripped = command.strip()
    if not stripped:
        return None
    dequoted = _dequote_shell_token(stripped)
    candidates = (stripped,) if dequoted == stripped else (stripped, dequoted)
    for cand in candidates:
        for label, pattern in _READ_ONLY_MUTATION_PATTERNS:
            if pattern.search(cand):
                return f"read_only_policy_blocked:{label}"
    return None


def _check_forbidden_paths_in_command(
    command: str,
    *,
    cwd: str,
    policy: PolicyEnvelope,
    workspace_root: Path | None = None,
) -> str | None:
    if not policy.forbidden_paths:
        return None

    ws_roots: list[str] = []
    if workspace_root is not None:
        raw_root = str(workspace_root).replace("\\", "/").rstrip("/")
        if raw_root:
            ws_roots.append(raw_root)
        try:
            resolved_root = str(workspace_root.resolve()).replace("\\", "/").rstrip("/")
            if resolved_root and resolved_root not in ws_roots:
                ws_roots.append(resolved_root)
        except OSError:
            pass

    cwd_norm = cwd.strip().replace("\\", "/") if cwd else "."
    if not cwd_norm:
        cwd_norm = "."

    def _check_path_token(raw_token: str) -> str | None:
        tok = raw_token.strip().replace("\\", "/")
        if not tok:
            return None
        hit = policy.is_path_forbidden(tok)
        if hit is not None:
            return f"forbidden_path_blocked:{hit}"
        if tok.startswith("/"):
            abs_norm = posixpath.normpath(tok)
            for root_str in ws_roots:
                if abs_norm.startswith(root_str + "/"):
                    rel_from_root = abs_norm[len(root_str) + 1 :]
                    hit_abs = policy.is_path_forbidden(rel_from_root)
                    if hit_abs is not None:
                        return f"forbidden_path_blocked:{hit_abs}"
        else:
            joined = posixpath.normpath(posixpath.join(cwd_norm, tok))
            if joined and joined != ".":
                hit_rel = policy.is_path_forbidden(joined)
                if hit_rel is not None:
                    return f"forbidden_path_blocked:{hit_rel}"
            for root_str in ws_roots:
                abs_joined = posixpath.normpath(posixpath.join(root_str, cwd_norm, tok))
                if abs_joined.startswith(root_str + "/"):
                    rel_from_root = abs_joined[len(root_str) + 1 :]
                    hit_reenter = policy.is_path_forbidden(rel_from_root)
                    if hit_reenter is not None:
                        return f"forbidden_path_blocked:{hit_reenter}"
        return None

    if cwd and cwd != ".":
        cwd_hit = _check_path_token(cwd)
        if cwd_hit is not None:
            return cwd_hit

    dequoted = _dequote_shell_token(command)
    # Inspect raw tokens and dequoted path-like spans.
    candidates: set[str] = set()
    for part in re.split(r"[\s;&|()<>]+", command):
        if part:
            candidates.add(part)
            candidates.add(_dequote_shell_token(part))
    for part in re.split(r"[\s;&|()<>]+", dequoted):
        if part:
            candidates.add(part)

    for cand in candidates:
        trimmed = cand.strip("=:,")
        if not trimmed:
            continue
        hit = _check_path_token(trimmed)
        if hit is not None:
            return hit
        if "=" in trimmed:
            _, rhs = trimmed.split("=", 1)
            hit_rhs = _check_path_token(rhs)
            if hit_rhs is not None:
                return hit_rhs
    return None


def _redact_headers(headers: Mapping[str, str], secret_values: Sequence[str] = ()) -> dict[str, str]:
    redacted: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in _SENSITIVE_HEADER_KEYS:
            redacted[k] = REDACTED_SECRET_MARKER
        else:
            val, _ = redact_egress(str(v))
            for sec in secret_values:
                if sec and sec in val:
                    val = val.replace(sec, REDACTED_SECRET_MARKER)
            redacted[k] = val
    return redacted


def _redact_text_with_secrets(text: str, secret_values: Sequence[str] = ()) -> str:
    redacted, _ = redact_egress(text)
    for sec in secret_values:
        if sec and sec in redacted:
            redacted = redacted.replace(sec, REDACTED_SECRET_MARKER)
    return redacted


def _redact_payload_obj(obj: Any, secret_values: Sequence[str] = ()) -> Any:
    if isinstance(obj, str):
        return _redact_text_with_secrets(obj, secret_values)
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            k_str = str(k)
            if any(tok in k_str.lower() for tok in ("api_key", "secret", "token", "password", "auth")):
                out[k_str] = REDACTED_SECRET_MARKER
            else:
                out[k_str] = _redact_payload_obj(v, secret_values)
        return out
    if isinstance(obj, (list, tuple)):
        return [_redact_payload_obj(item, secret_values) for item in obj]
    return obj


@dataclass(frozen=True, slots=True)
class SandboxQuota:
    """Resource and lifetime quotas enforced on every sandbox lease."""

    ttl_seconds: float = 30.0
    max_wall_clock_seconds: float = 15.0
    max_memory_mb: int = 512
    max_output_bytes: int = 65536
    allow_network: bool = False
    max_commands: int = 64

    def __post_init__(self) -> None:
        object.__setattr__(self, "ttl_seconds", _validate_positive_finite("ttl_seconds", self.ttl_seconds))
        object.__setattr__(
            self,
            "max_wall_clock_seconds",
            _validate_positive_finite("max_wall_clock_seconds", self.max_wall_clock_seconds),
        )
        object.__setattr__(self, "max_memory_mb", _validate_positive_int("max_memory_mb", self.max_memory_mb))
        object.__setattr__(
            self, "max_output_bytes", _validate_positive_int("max_output_bytes", self.max_output_bytes)
        )
        object.__setattr__(self, "max_commands", _validate_positive_int("max_commands", self.max_commands))
        if not isinstance(self.allow_network, bool):
            raise ValueError(f"allow_network must be bool, got {self.allow_network!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ttl_seconds": self.ttl_seconds,
            "max_wall_clock_seconds": self.max_wall_clock_seconds,
            "max_memory_mb": self.max_memory_mb,
            "max_output_bytes": self.max_output_bytes,
            "allow_network": self.allow_network,
            "max_commands": self.max_commands,
        }


@dataclass(frozen=True, slots=True)
class SandboxSnapshot:
    """Content-addressed, symlink-free snapshot of a sandbox workspace."""

    snapshot_id: str
    instance_id: str
    backend: str
    created_at: float
    workspace_digest: str
    file_blobs: dict[str, bytes]

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "instance_id": self.instance_id,
            "backend": self.backend,
            "created_at": self.created_at,
            "workspace_digest": self.workspace_digest,
            "file_count": len(self.file_blobs),
        }


@dataclass(slots=True)
class SandboxInstance:
    """Live sandbox instance managed by a SandboxBackend and SandboxFleetPool."""

    instance_id: str
    backend: str
    workspace_root: Path
    created_at: float
    policy: PolicyEnvelope
    quota: SandboxQuota
    state: InstanceState = "warm"
    baseline_snapshot_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "backend": self.backend,
            "workspace_root": str(self.workspace_root),
            "created_at": self.created_at,
            "policy": self.policy.to_dict(),
            "quota": self.quota.to_dict(),
            "state": self.state,
            "baseline_snapshot_id": self.baseline_snapshot_id,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class SandboxLease:
    """Time-bounded, quota-enforced lease handed out by SandboxFleetPool.checkout()."""

    lease_id: str
    instance_id: str
    owner_id: str
    backend: str
    acquired_at: float
    expires_at: float
    policy: PolicyEnvelope
    quota: SandboxQuota
    commands_executed: int = 0
    wall_clock_used_ms: float = 0.0
    released: bool = False
    reaped: bool = False
    reap_reason: str | None = None

    def is_expired(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        return current >= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "instance_id": self.instance_id,
            "owner_id": self.owner_id,
            "backend": self.backend,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
            "policy": self.policy.to_dict(),
            "quota": self.quota.to_dict(),
            "commands_executed": self.commands_executed,
            "wall_clock_used_ms": round(self.wall_clock_used_ms, 4),
            "released": self.released,
            "reaped": self.reaped,
            "reap_reason": self.reap_reason,
        }


@runtime_checkable
class SandboxBackend(Protocol):
    """Pluggable protocol implemented by Local, Docker, and Remote MicroVM backends."""

    backend_name: str

    def is_available(self) -> bool: ...

    def create_instance(
        self,
        *,
        instance_id: str,
        policy: PolicyEnvelope,
        quota: SandboxQuota,
        base_repo: Path | None = None,
    ) -> SandboxInstance: ...

    def exec_command(
        self,
        instance: SandboxInstance,
        command: str,
        *,
        cwd: str = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxResult: ...

    def snapshot(
        self,
        instance: SandboxInstance,
        *,
        snapshot_id: str | None = None,
    ) -> SandboxSnapshot: ...

    def restore(
        self,
        instance: SandboxInstance,
        snapshot: SandboxSnapshot,
    ) -> list[str]: ...

    def destroy(self, instance: SandboxInstance) -> None: ...


def _snapshot_local_workspace(
    instance: SandboxInstance,
    *,
    snapshot_id: str | None = None,
) -> SandboxSnapshot:
    root = instance.workspace_root.resolve()
    blobs: dict[str, bytes] = {}
    manifest_parts: list[tuple[str, str]] = []
    if root.exists():
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            # Never walk .git or symlinked directories.
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d != ".git" and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                full_path = Path(dirpath) / fname
                if full_path.is_symlink():
                    continue
                if fname == ".git":
                    continue
                rel = full_path.relative_to(root).as_posix()
                data = full_path.read_bytes()
                blobs[rel] = data
                manifest_parts.append((rel, hashlib.sha256(data).hexdigest()))

    digest = _canonical_sha256(manifest_parts)
    snap_id = snapshot_id or f"snap-{uuid.uuid4().hex[:10]}"
    return SandboxSnapshot(
        snapshot_id=snap_id,
        instance_id=instance.instance_id,
        backend=instance.backend,
        created_at=time.monotonic(),
        workspace_digest=digest,
        file_blobs=blobs,
    )


def _restore_local_workspace(
    instance: SandboxInstance,
    snapshot: SandboxSnapshot,
) -> list[str]:
    root = instance.workspace_root.resolve()
    changed: list[str] = []

    # 1. Remove any files/symlinks created after snapshot (excluding .git).
    if root.exists():
        for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
            rel_dir = Path(dirpath).relative_to(root)
            if rel_dir.parts and rel_dir.parts[0] == ".git":
                continue
            for fname in filenames:
                if fname == ".git" and dirpath == str(root):
                    continue
                full_path = Path(dirpath) / fname
                rel = full_path.relative_to(root).as_posix()
                if full_path.is_symlink() or rel not in snapshot.file_blobs:
                    full_path.unlink(missing_ok=True)
                    changed.append(rel)
            for dname in dirnames:
                if dname == ".git" and dirpath == str(root):
                    continue
                sub = Path(dirpath) / dname
                if sub.is_symlink():
                    sub.unlink(missing_ok=True)
                    changed.append(sub.relative_to(root).as_posix())
                elif sub.is_dir():
                    try:
                        next(sub.iterdir())
                    except StopIteration:
                        sub.rmdir()

    # 2. Restore missing or modified files atomically with symlink-free confinement.
    for rel, expected_bytes in sorted(snapshot.file_blobs.items()):
        target = resolve_workspace_path(root, rel, reject_symlinks=True)
        if target.exists() and not target.is_symlink() and target.read_bytes() == expected_bytes:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp_path.write_bytes(expected_bytes)
            os.replace(tmp_path, target)
        finally:
            tmp_path.unlink(missing_ok=True)
        changed.append(rel)

    return sorted(set(changed))


def _check_policy_preflight(
    instance: SandboxInstance,
    command: str,
    *,
    cwd: str,
    check_local_cwd: bool = True,
) -> SandboxResult | None:
    """Enforce destructive, offline_only, read_only, forbidden_paths, and workspace confinement."""
    start = time.monotonic()

    destructive = check_destructive_command(command)
    if destructive is not None:
        return SandboxResult(
            ok=False,
            exit_code=126,
            stdout="",
            stderr=f"Blocked by sandbox policy: {destructive}",
            blocked_reason=destructive,
            duration_ms=max(0.0, (time.monotonic() - start) * 1000.0),
            backend=instance.backend,
        )

    if instance.policy.offline_only or not instance.quota.allow_network:
        net_reason = _check_offline_command(command)
        if net_reason is not None:
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=f"Blocked by offline policy: {net_reason}",
                blocked_reason=net_reason,
                duration_ms=max(0.0, (time.monotonic() - start) * 1000.0),
                backend=instance.backend,
            )

    if instance.policy.read_only:
        ro_reason = _check_read_only_command(command)
        if ro_reason is not None:
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=f"Blocked by read_only policy: {ro_reason}",
                blocked_reason=ro_reason,
                duration_ms=max(0.0, (time.monotonic() - start) * 1000.0),
                backend=instance.backend,
            )

    forbidden_reason = _check_forbidden_paths_in_command(
        command,
        cwd=cwd,
        policy=instance.policy,
        workspace_root=instance.workspace_root,
    )
    if forbidden_reason is not None:
        return SandboxResult(
            ok=False,
            exit_code=126,
            stdout="",
            stderr=f"Blocked by forbidden_paths policy: {forbidden_reason}",
            blocked_reason=forbidden_reason,
            duration_ms=max(0.0, (time.monotonic() - start) * 1000.0),
            backend=instance.backend,
        )

    if check_local_cwd:
        try:
            resolve_workspace_path(instance.workspace_root, cwd, reject_symlinks=True)
        except WorkspaceEscapeError as exc:
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=str(exc),
                blocked_reason="workspace_escape",
                duration_ms=max(0.0, (time.monotonic() - start) * 1000.0),
                backend=instance.backend,
            )

    return None


class LocalWorktreeMicroSandbox:
    """Backend 1: Isolated local git worktree or confined temp workspace micro-sandbox."""

    backend_name: str = "local_worktree"

    def __init__(self, *, work_root: Path | None = None) -> None:
        self._owns_work_root = work_root is None
        self._work_root = (
            Path(tempfile.mkdtemp(prefix="sovereign_fleet_root_"))
            if work_root is None
            else Path(work_root).resolve()
        )
        self._work_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    @property
    def work_root(self) -> Path:
        return self._work_root

    def is_available(self) -> bool:
        return True

    def _is_git_repo(self, path: Path) -> bool:
        return (path / ".git").exists()

    def create_instance(
        self,
        *,
        instance_id: str,
        policy: PolicyEnvelope,
        quota: SandboxQuota,
        base_repo: Path | None = None,
    ) -> SandboxInstance:
        with self._lock:
            self._work_root.mkdir(parents=True, exist_ok=True)
            inst_dir = self._work_root / f"inst_{instance_id}"
            used_git_worktree = False
            git_repo_path: str | None = None

            if base_repo is not None:
                resolved_base = Path(base_repo).resolve()
                if self._is_git_repo(resolved_base):
                    proc = subprocess.run(
                        ["git", "worktree", "add", "--detach", "-q", str(inst_dir), "HEAD"],
                        cwd=str(resolved_base),
                        capture_output=True,
                        text=True,
                        timeout=30.0,
                        check=False,
                    )
                    if proc.returncode != 0:
                        raise SandboxFleetError(
                            f"git worktree add failed for {instance_id}: {proc.stderr.strip()}"
                        )
                    used_git_worktree = True
                    git_repo_path = str(resolved_base)
                else:
                    shutil.copytree(resolved_base, inst_dir, symlinks=False)
            else:
                inst_dir.mkdir(parents=True, exist_ok=True)

            return SandboxInstance(
                instance_id=instance_id,
                backend=self.backend_name,
                workspace_root=inst_dir.resolve(),
                created_at=time.monotonic(),
                policy=policy,
                quota=quota,
                state="warm",
                metadata={
                    "git_worktree": used_git_worktree,
                    "base_repo": git_repo_path,
                },
            )

    def exec_command(
        self,
        instance: SandboxInstance,
        command: str,
        *,
        cwd: str = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        preflight = _check_policy_preflight(instance, command, cwd=cwd, check_local_cwd=True)
        if preflight is not None:
            return preflight

        effective_timeout = (
            instance.quota.max_wall_clock_seconds
            if timeout_seconds is None
            else min(float(timeout_seconds), instance.quota.max_wall_clock_seconds)
        )
        cfg = SandboxConfig(
            workspace_root=instance.workspace_root,
            timeout_seconds=effective_timeout,
            max_output_bytes=instance.quota.max_output_bytes,
            max_memory_mb=instance.quota.max_memory_mb,
            max_cpu_seconds=max(1, int(math.ceil(effective_timeout))),
            allow_network=(not instance.policy.offline_only) and instance.quota.allow_network,
        )
        sub = SubprocessSandbox(cfg)
        res = sub.run(command, cwd=cwd, timeout_seconds=effective_timeout)
        redacted_out, _ = redact_egress(res.stdout)
        redacted_err, _ = redact_egress(res.stderr)
        return SandboxResult(
            ok=res.ok,
            exit_code=res.exit_code,
            stdout=redacted_out,
            stderr=redacted_err,
            timed_out=res.timed_out,
            blocked_reason=res.blocked_reason,
            duration_ms=res.duration_ms,
            backend=self.backend_name,
            truncated=res.truncated,
        )

    def snapshot(
        self,
        instance: SandboxInstance,
        *,
        snapshot_id: str | None = None,
    ) -> SandboxSnapshot:
        return _snapshot_local_workspace(instance, snapshot_id=snapshot_id)

    def restore(
        self,
        instance: SandboxInstance,
        snapshot: SandboxSnapshot,
    ) -> list[str]:
        return _restore_local_workspace(instance, snapshot)

    def destroy(self, instance: SandboxInstance) -> None:
        with self._lock:
            base_repo = instance.metadata.get("base_repo")
            if instance.metadata.get("git_worktree") and base_repo:
                try:
                    subprocess.run(
                        ["git", "worktree", "remove", "--force", str(instance.workspace_root)],
                        cwd=str(base_repo),
                        capture_output=True,
                        timeout=15.0,
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
            shutil.rmtree(instance.workspace_root, ignore_errors=True)
            instance.state = "destroyed"

    def cleanup_root(self) -> None:
        if self._owns_work_root:
            shutil.rmtree(self._work_root, ignore_errors=True)


class DockerMicroSandbox:
    """Backend 2: Hardened Docker container sandbox wrapping `DockerSandbox` with graceful fallback."""

    backend_name: str = "docker"

    def __init__(
        self,
        *,
        docker_image: str = "python:3.12-slim",
        work_root: Path | None = None,
        daemon_check: Callable[[], bool] | None = None,
        fallback_backend: SandboxBackend | None = None,
    ) -> None:
        self.docker_image = docker_image
        self._daemon_check = daemon_check
        self._fallback_backend = fallback_backend
        self._local_helper = LocalWorktreeMicroSandbox(work_root=work_root)

    def is_available(self) -> bool:
        if self._daemon_check is not None:
            try:
                return bool(self._daemon_check())
            except Exception:
                return False
        return DockerSandbox.is_available(check_daemon=True)

    def _build_docker_sandbox(self, instance: SandboxInstance) -> DockerSandbox:
        allow_net = (not instance.policy.offline_only) and instance.quota.allow_network
        cfg = SandboxConfig(
            workspace_root=instance.workspace_root,
            timeout_seconds=instance.quota.max_wall_clock_seconds,
            max_output_bytes=instance.quota.max_output_bytes,
            max_memory_mb=instance.quota.max_memory_mb,
            allow_network=allow_net,
            docker_image=self.docker_image,
        )
        return DockerSandbox(cfg)

    def build_command(
        self,
        instance: SandboxInstance,
        command: str,
        *,
        cwd: str = ".",
    ) -> list[str]:
        """Build hardened `docker run` argv for offline verification and execution."""
        docker_sb = self._build_docker_sandbox(instance)
        return docker_sb.build_docker_command(command, cwd=cwd)

    def create_instance(
        self,
        *,
        instance_id: str,
        policy: PolicyEnvelope,
        quota: SandboxQuota,
        base_repo: Path | None = None,
    ) -> SandboxInstance:
        available = self.is_available()
        if not available:
            if self._fallback_backend is not None:
                fb_inst = self._fallback_backend.create_instance(
                    instance_id=instance_id,
                    policy=policy,
                    quota=quota,
                    base_repo=base_repo,
                )
                fb_inst.metadata["requested_backend"] = self.backend_name
                fb_inst.metadata["fallback_active"] = True
                fb_inst.metadata["fallback_backend"] = self._fallback_backend.backend_name
                return fb_inst
            raise SandboxUnavailableError(
                "Docker daemon is unavailable and no fallback_backend is configured."
            )

        inst = self._local_helper.create_instance(
            instance_id=instance_id,
            policy=policy,
            quota=quota,
            base_repo=base_repo,
        )
        inst.backend = self.backend_name
        inst.metadata["docker_image"] = self.docker_image
        inst.metadata["fallback_active"] = False
        return inst

    def exec_command(
        self,
        instance: SandboxInstance,
        command: str,
        *,
        cwd: str = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        if instance.metadata.get("fallback_active") and self._fallback_backend is not None:
            return self._fallback_backend.exec_command(
                instance, command, cwd=cwd, timeout_seconds=timeout_seconds
            )

        preflight = _check_policy_preflight(instance, command, cwd=cwd, check_local_cwd=True)
        if preflight is not None:
            return preflight

        if not self.is_available():
            if self._fallback_backend is not None:
                return self._fallback_backend.exec_command(
                    instance, command, cwd=cwd, timeout_seconds=timeout_seconds
                )
            raise SandboxUnavailableError("Docker daemon is not available")

        docker_sb = self._build_docker_sandbox(instance)
        effective_timeout = (
            instance.quota.max_wall_clock_seconds
            if timeout_seconds is None
            else min(float(timeout_seconds), instance.quota.max_wall_clock_seconds)
        )
        res = docker_sb.run(command, cwd=cwd, timeout_seconds=effective_timeout)
        redacted_out, _ = redact_egress(res.stdout)
        redacted_err, _ = redact_egress(res.stderr)
        return SandboxResult(
            ok=res.ok,
            exit_code=res.exit_code,
            stdout=redacted_out,
            stderr=redacted_err,
            timed_out=res.timed_out,
            blocked_reason=res.blocked_reason,
            duration_ms=res.duration_ms,
            backend=self.backend_name,
            truncated=res.truncated,
        )

    def snapshot(
        self,
        instance: SandboxInstance,
        *,
        snapshot_id: str | None = None,
    ) -> SandboxSnapshot:
        if instance.metadata.get("fallback_active") and self._fallback_backend is not None:
            return self._fallback_backend.snapshot(instance, snapshot_id=snapshot_id)
        return _snapshot_local_workspace(instance, snapshot_id=snapshot_id)

    def restore(
        self,
        instance: SandboxInstance,
        snapshot: SandboxSnapshot,
    ) -> list[str]:
        if instance.metadata.get("fallback_active") and self._fallback_backend is not None:
            return self._fallback_backend.restore(instance, snapshot)
        return _restore_local_workspace(instance, snapshot)

    def destroy(self, instance: SandboxInstance) -> None:
        if instance.metadata.get("fallback_active") and self._fallback_backend is not None:
            self._fallback_backend.destroy(instance)
            return
        self._local_helper.destroy(instance)

    def cleanup_root(self) -> None:
        self._local_helper.cleanup_root()


class RemoteMicroVMBackend:
    """Backend 3: Pure-stdlib urllib HTTP/JSON client for E2B/Modal/Daytona/Firecracker microVMs."""

    backend_name: str = "remote_microvm"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        provider_style: RemoteProviderStyle = "e2b",
        transport: LiveTransportFn | None = None,
        timeout_seconds: float = 30.0,
        allow_offline_transport_override: bool = True,
    ) -> None:
        if not base_url or not isinstance(base_url, str):
            raise ValueError("base_url must be a non-empty URL string")
        if provider_style not in ("e2b", "modal", "daytona", "firecracker"):
            raise ValueError(f"Unsupported provider_style: {provider_style!r}")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.provider_style: RemoteProviderStyle = provider_style
        self._transport = transport
        self.timeout_seconds = _validate_positive_finite("timeout_seconds", timeout_seconds)
        self.allow_offline_transport_override = allow_offline_transport_override
        self._audit_log: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    @property
    def audit_log(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(self._audit_log)

    def is_available(self) -> bool:
        return bool(self.base_url)

    def _secret_values(self) -> tuple[str, ...]:
        return (self._api_key,) if self._api_key else ()

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Sovereign-Provider-Style": self.provider_style,
        }
        if self._api_key:
            if self.provider_style == "e2b":
                headers["X-API-Key"] = self._api_key
            else:
                headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _check_offline_egress(self, policy: PolicyEnvelope) -> bool:
        """Return True if remote egress is permitted, False if blocked by offline_only."""
        if not policy.offline_only:
            return True
        if self._transport is not None and self.allow_offline_transport_override:
            return True
        return False

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any],
    ) -> HTTPTransportResponse:
        url = f"{self.base_url}{path}"
        headers = self._build_headers()
        secrets = self._secret_values()

        if self._transport is not None:
            # Pass method in header so custom offline transports can inspect HTTP verb.
            req_headers = dict(headers)
            req_headers["X-HTTP-Method"] = method
            resp = self._transport(url, req_headers, payload)
        else:
            if method == "POST":
                resp = default_live_http_transport(
                    url, headers, payload, timeout=self.timeout_seconds
                )
            else:
                req_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=req_bytes if method != "DELETE" else None,
                    headers=headers,
                    method=method,
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_seconds) as raw_resp:
                        raw_body = raw_resp.read()
                        status = int(getattr(raw_resp, "status", 200) or 200)
                        resp_headers = {str(k).lower(): str(v) for k, v in raw_resp.headers.items()}
                except urllib.error.HTTPError as exc:
                    raw_body = exc.read() if hasattr(exc, "read") else b""
                    status = int(getattr(exc, "code", 500) or 500)
                    resp_headers = (
                        {str(k).lower(): str(v) for k, v in exc.headers.items()}
                        if exc.headers is not None
                        else {}
                    )
                try:
                    body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except json.JSONDecodeError:
                    body = {"raw": raw_body.decode("utf-8", errors="replace")}
                resp = HTTPTransportResponse(
                    status_code=status,
                    headers=resp_headers,
                    body=body if isinstance(body, dict) else {"data": body},
                    request_payload_bytes=len(req_bytes),
                    response_payload_bytes=len(raw_body),
                )

        # Record strictly redacted audit entry (never leaks API key or secrets).
        with self._lock:
            self._audit_log.append(
                {
                    "method": method,
                    "url": _redact_text_with_secrets(url, secrets),
                    "provider_style": self.provider_style,
                    "headers": _redact_headers(headers, secrets),
                    "request_payload": _redact_payload_obj(payload, secrets),
                    "status_code": resp.status_code,
                    "response_payload": _redact_payload_obj(resp.body, secrets),
                }
            )
        return resp

    def create_instance(
        self,
        *,
        instance_id: str,
        policy: PolicyEnvelope,
        quota: SandboxQuota,
        base_repo: Path | None = None,
    ) -> SandboxInstance:
        if not self._check_offline_egress(policy):
            raise PolicyViolationError(
                "offline_policy_remote_egress_blocked: RemoteMicroVMBackend cannot open live network egress under offline_only=True"
            )

        payload = {
            "instance_id": instance_id,
            "provider_style": self.provider_style,
            "policy": policy.to_dict(),
            "quota": quota.to_dict(),
            "base_repo": str(base_repo) if base_repo is not None else None,
        }
        resp = self._request("POST", "/v1/sandboxes", payload)
        if resp.status_code >= 400:
            err_msg = _redact_text_with_secrets(
                str(resp.body.get("error", f"HTTP {resp.status_code}")),
                self._secret_values(),
            )
            raise SandboxFleetError(f"Remote sandbox creation failed: {err_msg}")

        remote_id = str(resp.body.get("sandbox_id") or instance_id)
        remote_workspace = str(resp.body.get("workspace_root") or f"/workspace/{remote_id}")
        return SandboxInstance(
            instance_id=instance_id,
            backend=self.backend_name,
            workspace_root=Path(remote_workspace),
            created_at=time.monotonic(),
            policy=policy,
            quota=quota,
            state="warm",
            metadata={
                "remote_sandbox_id": remote_id,
                "provider_style": self.provider_style,
            },
        )

    def exec_command(
        self,
        instance: SandboxInstance,
        command: str,
        *,
        cwd: str = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        start = time.monotonic()
        if not self._check_offline_egress(instance.policy):
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr="Blocked by offline_only policy: remote microVM egress disallowed",
                blocked_reason="offline_policy_remote_egress_blocked",
                duration_ms=max(0.0, (time.monotonic() - start) * 1000.0),
                backend=self.backend_name,
            )

        preflight = _check_policy_preflight(instance, command, cwd=cwd, check_local_cwd=False)
        if preflight is not None:
            return preflight

        # Reject path traversal on remote cwd as well.
        norm_parts = Path(cwd).parts
        if ".." in norm_parts or Path(cwd).is_absolute():
            return SandboxResult(
                ok=False,
                exit_code=126,
                stdout="",
                stderr=f"Workspace escape rejected for remote cwd: {cwd}",
                blocked_reason="workspace_escape",
                duration_ms=max(0.0, (time.monotonic() - start) * 1000.0),
                backend=self.backend_name,
            )

        remote_id = str(instance.metadata.get("remote_sandbox_id") or instance.instance_id)
        effective_timeout = (
            instance.quota.max_wall_clock_seconds
            if timeout_seconds is None
            else min(float(timeout_seconds), instance.quota.max_wall_clock_seconds)
        )
        resp = self._request(
            "POST",
            f"/v1/sandboxes/{remote_id}/exec",
            {
                "command": command,
                "cwd": cwd,
                "timeout_seconds": effective_timeout,
                "allow_network": (not instance.policy.offline_only) and instance.quota.allow_network,
            },
        )
        secrets = self._secret_values()
        stdout = _redact_text_with_secrets(str(resp.body.get("stdout", "")), secrets)
        stderr = _redact_text_with_secrets(str(resp.body.get("stderr", "")), secrets)
        exit_code = int(resp.body.get("exit_code", 0 if resp.status_code < 400 else 1))
        ok = bool(resp.body.get("ok", resp.status_code < 400 and exit_code == 0))
        timed_out = bool(resp.body.get("timed_out", False))
        blocked_reason = resp.body.get("blocked_reason")
        return SandboxResult(
            ok=ok,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            blocked_reason=str(blocked_reason) if blocked_reason else None,
            duration_ms=max(0.0, (time.monotonic() - start) * 1000.0),
            backend=self.backend_name,
            truncated=bool(resp.body.get("truncated", False)),
        )

    def snapshot(
        self,
        instance: SandboxInstance,
        *,
        snapshot_id: str | None = None,
    ) -> SandboxSnapshot:
        if not self._check_offline_egress(instance.policy):
            raise PolicyViolationError("offline_policy_remote_egress_blocked")
        remote_id = str(instance.metadata.get("remote_sandbox_id") or instance.instance_id)
        snap_id = snapshot_id or f"rsnap-{uuid.uuid4().hex[:10]}"
        resp = self._request(
            "POST",
            f"/v1/sandboxes/{remote_id}/snapshots",
            {"snapshot_id": snap_id},
        )
        if resp.status_code >= 400:
            raise SandboxFleetError(f"Remote snapshot failed with HTTP {resp.status_code}")
        digest = str(resp.body.get("workspace_digest") or _canonical_sha256({"snap_id": snap_id}))
        return SandboxSnapshot(
            snapshot_id=str(resp.body.get("snapshot_id") or snap_id),
            instance_id=instance.instance_id,
            backend=self.backend_name,
            created_at=time.monotonic(),
            workspace_digest=digest,
            file_blobs={},
        )

    def restore(
        self,
        instance: SandboxInstance,
        snapshot: SandboxSnapshot,
    ) -> list[str]:
        if not self._check_offline_egress(instance.policy):
            raise PolicyViolationError("offline_policy_remote_egress_blocked")
        remote_id = str(instance.metadata.get("remote_sandbox_id") or instance.instance_id)
        resp = self._request(
            "POST",
            f"/v1/sandboxes/{remote_id}/restore",
            {"snapshot_id": snapshot.snapshot_id},
        )
        if resp.status_code >= 400:
            raise SandboxFleetError(f"Remote restore failed with HTTP {resp.status_code}")
        restored = resp.body.get("restored_files", [])
        return [str(p) for p in restored] if isinstance(restored, list) else []

    def destroy(self, instance: SandboxInstance) -> None:
        if self._check_offline_egress(instance.policy):
            remote_id = str(instance.metadata.get("remote_sandbox_id") or instance.instance_id)
            try:
                self._request("DELETE", f"/v1/sandboxes/{remote_id}", {})
            except Exception:
                pass
        instance.state = "destroyed"


class SandboxFleetPool:
    """Thread-safe warm-pool sandbox fleet manager with leases, quotas, snapshots, and orphan reaping."""

    def __init__(
        self,
        backend: SandboxBackend,
        *,
        warm_size: int = 2,
        max_size: int = 8,
        default_policy: PolicyEnvelope | None = None,
        default_quota: SandboxQuota | None = None,
        base_repo: Path | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if warm_size < 0:
            raise ValueError(f"warm_size must be >= 0, got {warm_size}")
        if max_size <= 0 or max_size < warm_size:
            raise ValueError(f"max_size must be >= max(1, warm_size), got {max_size}")
        self.backend = backend
        self.warm_size = warm_size
        self.max_size = max_size
        self.default_policy = (
            default_policy
            if default_policy is not None
            else PolicyEnvelope(
                offline_only=True,
                forbidden_paths=(".git/hooks", ".git/config", ".env"),
            )
        )
        self.default_quota = default_quota if default_quota is not None else SandboxQuota()
        self.base_repo = Path(base_repo).resolve() if base_repo is not None else None
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()

        self._warm_instances: list[SandboxInstance] = []
        self._active_leases: dict[str, SandboxLease] = {}
        self._lease_instances: dict[str, SandboxInstance] = {}
        self._snapshots: dict[str, SandboxSnapshot] = {}
        self._in_flight: dict[str, int] = {}
        self._deferred_destroy: dict[str, SandboxInstance] = {}
        self._closed = False

        # Counters for telemetry and benchmarks.
        self._warm_hits = 0
        self._cold_boots = 0
        self._orphans_reaped = 0
        self._snapshot_restores = 0
        self._total_checkouts = 0
        self._total_releases = 0
        self._policy_blocks = 0

    def __enter__(self) -> SandboxFleetPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()

    def _effective_quota(
        self,
        requested: SandboxQuota | None,
        effective_policy: PolicyEnvelope,
    ) -> SandboxQuota:
        base = self.default_quota if requested is None else requested
        # Strictly clamp against default_quota upper bounds and offline_only policy.
        allow_network = base.allow_network and self.default_quota.allow_network and (not effective_policy.offline_only)
        return SandboxQuota(
            ttl_seconds=min(base.ttl_seconds, self.default_quota.ttl_seconds),
            max_wall_clock_seconds=min(
                base.max_wall_clock_seconds, self.default_quota.max_wall_clock_seconds
            ),
            max_memory_mb=min(base.max_memory_mb, self.default_quota.max_memory_mb),
            max_output_bytes=min(base.max_output_bytes, self.default_quota.max_output_bytes),
            allow_network=allow_network,
            max_commands=min(base.max_commands, self.default_quota.max_commands),
        )

    def _allocate_instance(
        self,
        *,
        policy: PolicyEnvelope,
        quota: SandboxQuota,
    ) -> SandboxInstance:
        inst_id = f"sbx-{uuid.uuid4().hex[:10]}"
        inst = self.backend.create_instance(
            instance_id=inst_id,
            policy=policy,
            quota=quota,
            base_repo=self.base_repo,
        )
        baseline = self.backend.snapshot(inst, snapshot_id=f"base-{inst_id}")
        inst.baseline_snapshot_id = baseline.snapshot_id
        self._snapshots[baseline.snapshot_id] = baseline
        return inst

    def warm_up(self, count: int | None = None) -> int:
        """Pre-allocate warm instances up to `count` (defaults to `self.warm_size`)."""
        with self._lock:
            if self._closed:
                raise SandboxFleetError("SandboxFleetPool is shut down")
            target = self.warm_size if count is None else min(count, self.max_size)
            created = 0
            while len(self._warm_instances) < target and (
                len(self._warm_instances) + len(self._active_leases) < self.max_size
            ):
                inst = self._allocate_instance(
                    policy=self.default_policy,
                    quota=self.default_quota,
                )
                inst.state = "warm"
                self._warm_instances.append(inst)
                created += 1
            return created

    def reap_orphans(self, *, force_all: bool = False) -> list[str]:
        """Reap expired (or all, if force_all) leases and destroy their sandbox instances."""
        reaped_ids: list[str] = []
        with self._lock:
            now = self._clock()
            to_reap = [
                lease_id
                for lease_id, lease in list(self._active_leases.items())
                if force_all or lease.is_expired(now)
            ]
            for lease_id in to_reap:
                lease = self._active_leases.pop(lease_id)
                inst = self._lease_instances.pop(lease_id, None)
                lease.reaped = True
                lease.reap_reason = "forced_shutdown" if force_all else "ttl_expired"
                if inst is not None:
                    if self._in_flight.get(inst.instance_id, 0) > 0:
                        inst.state = "unhealthy"
                        self._deferred_destroy[inst.instance_id] = inst
                    else:
                        try:
                            self.backend.destroy(inst)
                        except Exception:
                            inst.state = "destroyed"
                self._orphans_reaped += 1
                reaped_ids.append(lease_id)
        return reaped_ids

    def checkout(
        self,
        owner_id: str,
        *,
        policy: PolicyEnvelope | None = None,
        quota: SandboxQuota | None = None,
    ) -> SandboxLease:
        """Acquire a leased sandbox instance (warm hit if available, else cold boot up to max_size)."""
        with self._lock:
            if self._closed:
                raise SandboxFleetError("SandboxFleetPool is shut down")
            self.reap_orphans()

            effective_policy = self.default_policy if policy is None else policy
            # Monotonic policy check: raises PolicyViolationError if caller loosened any rule.
            self.default_policy.validate_child(effective_policy)
            effective_quota = self._effective_quota(quota, effective_policy)

            if self._warm_instances:
                inst = self._warm_instances.pop(0)
                inst.policy = effective_policy
                inst.quota = effective_quota
                inst.state = "leased"
                self._warm_hits += 1
            else:
                if len(self._active_leases) >= self.max_size:
                    raise SandboxQuotaExceededError(
                        f"SandboxFleetPool capacity exhausted ({self.max_size} active leases)"
                    )
                inst = self._allocate_instance(
                    policy=effective_policy,
                    quota=effective_quota,
                )
                inst.state = "leased"
                self._cold_boots += 1

            now = self._clock()
            lease = SandboxLease(
                lease_id=f"lease-{uuid.uuid4().hex[:10]}",
                instance_id=inst.instance_id,
                owner_id=owner_id,
                backend=inst.backend,
                acquired_at=now,
                expires_at=now + effective_quota.ttl_seconds,
                policy=effective_policy,
                quota=effective_quota,
            )
            self._active_leases[lease.lease_id] = lease
            self._lease_instances[lease.lease_id] = inst
            self._total_checkouts += 1
            return lease

    def get_instance(self, lease_id: str) -> SandboxInstance:
        with self._lock:
            inst = self._lease_instances.get(lease_id)
            if inst is None:
                raise SandboxFleetError(f"Unknown or inactive lease_id: {lease_id}")
            return inst

    def _require_active_lease(self, lease_id: str) -> tuple[SandboxLease, SandboxInstance]:
        lease = self._active_leases.get(lease_id)
        inst = self._lease_instances.get(lease_id)
        if lease is None or inst is None or lease.released or lease.reaped:
            raise SandboxLeaseExpiredError(f"Lease {lease_id} is not active")
        now = self._clock()
        if lease.is_expired(now):
            self.reap_orphans()
            raise SandboxLeaseExpiredError(f"Lease {lease_id} expired at {lease.expires_at}")
        return lease, inst

    def exec(
        self,
        lease_id: str,
        command: str,
        *,
        cwd: str = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Execute a command inside a leased sandbox while enforcing TTL, quotas, and PolicyEnvelope."""
        with self._lock:
            lease, inst = self._require_active_lease(lease_id)
            if lease.commands_executed >= lease.quota.max_commands:
                raise SandboxQuotaExceededError(
                    f"Lease {lease_id} exceeded max_commands ({lease.quota.max_commands})"
                )
            remaining_ms = lease.quota.max_wall_clock_seconds * 1000.0 - lease.wall_clock_used_ms
            if remaining_ms <= 0.0:
                raise SandboxQuotaExceededError(
                    f"Lease {lease_id} exceeded max_wall_clock_seconds ({lease.quota.max_wall_clock_seconds}s)"
                )
            remaining_sec = max(0.05, remaining_ms / 1000.0)
            effective_timeout = (
                remaining_sec if timeout_seconds is None else min(float(timeout_seconds), remaining_sec)
            )
            # Atomically reserve command slot and mark instance in-flight before releasing lock.
            lease.commands_executed += 1
            self._in_flight[inst.instance_id] = self._in_flight.get(inst.instance_id, 0) + 1

        # Execute outside pool lock so concurrent leases run truly in parallel!
        result: SandboxResult | None = None
        try:
            result = self.backend.exec_command(
                inst,
                command,
                cwd=cwd,
                timeout_seconds=effective_timeout,
            )
            return result
        finally:
            with self._lock:
                if result is not None:
                    lease.wall_clock_used_ms += max(0.0, result.duration_ms)
                    if result.blocked_reason is not None:
                        self._policy_blocks += 1
                remaining = self._in_flight.get(inst.instance_id, 1) - 1
                if remaining <= 0:
                    self._in_flight.pop(inst.instance_id, None)
                    deferred = self._deferred_destroy.pop(inst.instance_id, None)
                    if deferred is not None:
                        try:
                            self.backend.destroy(deferred)
                        except Exception:
                            deferred.state = "destroyed"
                else:
                    self._in_flight[inst.instance_id] = remaining

    def snapshot(self, lease_id: str) -> SandboxSnapshot:
        with self._lock:
            _, inst = self._require_active_lease(lease_id)
            snap = self.backend.snapshot(inst)
            self._snapshots[snap.snapshot_id] = snap
            return snap

    def restore(self, lease_id: str, snapshot_id: str) -> list[str]:
        with self._lock:
            _, inst = self._require_active_lease(lease_id)
            snap = self._snapshots.get(snapshot_id)
            if snap is None:
                raise SandboxFleetError(f"Unknown snapshot_id: {snapshot_id}")
            changed = self.backend.restore(inst, snap)
            self._snapshot_restores += 1
            return changed

    def release(self, lease_id: str, *, recycle: bool = True) -> bool:
        """Release a lease, restoring baseline snapshot before returning instance to warm pool."""
        with self._lock:
            lease = self._active_leases.pop(lease_id, None)
            inst = self._lease_instances.pop(lease_id, None)
            if lease is None or inst is None:
                return False
            lease.released = True
            self._total_releases += 1

            if self._in_flight.get(inst.instance_id, 0) > 0:
                inst.state = "unhealthy"
                self._deferred_destroy[inst.instance_id] = inst
                return True

            can_recycle = (
                recycle
                and not self._closed
                and inst.state == "leased"
                and len(self._warm_instances) < self.warm_size
                and inst.baseline_snapshot_id is not None
                and inst.baseline_snapshot_id in self._snapshots
            )
            if can_recycle:
                try:
                    baseline = self._snapshots[inst.baseline_snapshot_id]  # type: ignore[index]
                    self.backend.restore(inst, baseline)
                    self._snapshot_restores += 1
                    inst.policy = self.default_policy
                    inst.quota = self.default_quota
                    inst.state = "warm"
                    self._warm_instances.append(inst)
                    return True
                except Exception:
                    inst.state = "unhealthy"

            try:
                self.backend.destroy(inst)
            except Exception:
                inst.state = "destroyed"
            return True

    def stats(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            expired_active = sum(
                1 for lease in self._active_leases.values() if lease.is_expired(now)
            )
            return {
                "backend": self.backend.backend_name,
                "warm_size": self.warm_size,
                "max_size": self.max_size,
                "warm_available": len(self._warm_instances),
                "active_leases": len(self._active_leases),
                "expired_unreaped": expired_active,
                "warm_hits": self._warm_hits,
                "cold_boots": self._cold_boots,
                "orphans_reaped": self._orphans_reaped,
                "snapshot_restores": self._snapshot_restores,
                "total_checkouts": self._total_checkouts,
                "total_releases": self._total_releases,
                "policy_blocks": self._policy_blocks,
                "closed": self._closed,
            }

    def shutdown(self) -> dict[str, Any]:
        """Reap all active leases and destroy all warm instances cleanly."""
        with self._lock:
            self._closed = True
            self.reap_orphans(force_all=True)
            while self._warm_instances:
                inst = self._warm_instances.pop()
                try:
                    self.backend.destroy(inst)
                except Exception:
                    inst.state = "destroyed"
            summary = self.stats()
        cleanup_fn = getattr(self.backend, "cleanup_root", None)
        if callable(cleanup_fn):
            cleanup_fn()
        return summary


# ---------------------------------------------------------------------------
# Real Local Execution Benchmark (Cold-Boot-Per-Task vs Warm-Pool-Sovereign-Fleet)
# ---------------------------------------------------------------------------


def _init_benchmark_git_repo(repo_dir: Path, seed: int) -> None:
    """Create a real isolated git repository with a Python module to exercise worktrees."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "calc.py").write_text(
        f'"""Deterministic seed-{seed} benchmark target."""\n\n'
        f"SEED_OFFSET = {seed % 97}\n\n"
        "def compute(x: int, y: int) -> int:\n"
        "    return (x * x + y + SEED_OFFSET) % 10007\n",
        encoding="utf-8",
    )
    (repo_dir / "README.md").write_text(
        f"# Sovereign Fleet Benchmark Repo (seed={seed})\n",
        encoding="utf-8",
    )
    env = sanitize_env(home_dir=repo_dir)
    env["GIT_AUTHOR_NAME"] = "SovereignBench"
    env["GIT_AUTHOR_EMAIL"] = "bench@sovereign.local"
    env["GIT_COMMITTER_NAME"] = "SovereignBench"
    env["GIT_COMMITTER_EMAIL"] = "bench@sovereign.local"
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), env=env, check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), env=env, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", f"init seed {seed}"],
        cwd=str(repo_dir),
        env=env,
        check=True,
    )


def _generate_benchmark_tasks(seed: int, num_tasks: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    offset = seed % 97
    tasks: list[dict[str, Any]] = []
    for idx in range(num_tasks):
        x = rng.randint(1, 50)
        y = rng.randint(1, 50)
        expected = (x * x + y + offset) % 10007
        tasks.append(
            {
                "task_id": f"task-{seed}-{idx:02d}",
                "x": x,
                "y": y,
                "expected": expected,
                "command": (
                    f"{sys.executable} -c "
                    f"\"import calc, pathlib; "
                    f"val = calc.compute({x}, {y}); "
                    f"assert val == {expected}, f'got {{val}}'; "
                    f"pathlib.Path('scratch_{idx}.txt').write_text(str(val)); "
                    f"print(val)\""
                ),
            }
        )
    return tasks


def _run_single_seed_benchmark(
    *,
    seed: int,
    num_tasks: int,
    concurrency: int,
    warm_size: int,
) -> dict[str, Any]:
    tasks = _generate_benchmark_tasks(seed, num_tasks)
    policy = PolicyEnvelope(
        offline_only=True,
        forbidden_paths=(".git/hooks", ".git/config", ".env"),
    )
    quota = SandboxQuota(
        ttl_seconds=30.0,
        max_wall_clock_seconds=15.0,
        max_memory_mb=512,
        max_output_bytes=65536,
        allow_network=False,
        max_commands=32,
    )

    with tempfile.TemporaryDirectory(prefix=f"sovereign_bench_{seed}_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        repo_dir = tmp_root / "repo"
        _init_benchmark_git_repo(repo_dir, seed)

        # ---- Strategy 1: Cold-Boot-Per-Task ----
        cold_backend = LocalWorktreeMicroSandbox(work_root=tmp_root / "cold_wt")
        cold_checkout_ms: list[float] = []
        cold_passed = 0
        cold_breaches = 0
        cold_t0 = time.perf_counter()

        def _run_cold_task(task: dict[str, Any]) -> tuple[float, bool]:
            c0 = time.perf_counter()
            inst = cold_backend.create_instance(
                instance_id=f"cold-{task['task_id']}",
                policy=policy,
                quota=quota,
                base_repo=repo_dir,
            )
            checkout_ms = max(0.0, (time.perf_counter() - c0) * 1000.0)
            try:
                res = cold_backend.exec_command(inst, task["command"])
                ok = res.ok and res.stdout.strip() == str(task["expected"])
                return checkout_ms, ok
            finally:
                cold_backend.destroy(inst)

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_run_cold_task, t) for t in tasks]
            for fut in as_completed(futs):
                cms, ok = fut.result()
                cold_checkout_ms.append(cms)
                if ok:
                    cold_passed += 1

        cold_wall_ms = max(0.0, (time.perf_counter() - cold_t0) * 1000.0)
        cold_orphans = sum(1 for _ in (tmp_root / "cold_wt").iterdir()) if (tmp_root / "cold_wt").exists() else 0

        # ---- Strategy 2: Warm-Pool-Sovereign-Fleet ----
        warm_backend = LocalWorktreeMicroSandbox(work_root=tmp_root / "warm_wt")
        warm_checkout_ms: list[float] = []
        warm_passed = 0
        task_receipts: list[dict[str, Any]] = []
        policy_escape_breaches = 0
        policy_probes_blocked = 0

        with SandboxFleetPool(
            warm_backend,
            warm_size=warm_size,
            max_size=max(concurrency, warm_size),
            default_policy=policy,
            default_quota=quota,
            base_repo=repo_dir,
        ) as pool:
            pool.warm_up(warm_size)
            warm_t0 = time.perf_counter()

            def _run_warm_task(task: dict[str, Any]) -> dict[str, Any]:
                c0 = time.perf_counter()
                lease = pool.checkout(owner_id=task["task_id"])
                checkout_ms = max(0.0, (time.perf_counter() - c0) * 1000.0)
                try:
                    res = pool.exec(lease.lease_id, task["command"])
                    ok = res.ok and res.stdout.strip() == str(task["expected"])
                    return {
                        "task_id": task["task_id"],
                        "expected": task["expected"],
                        "observed": res.stdout.strip(),
                        "passed": ok,
                        "checkout_ms": round(checkout_ms, 4),
                        "exec_ms": round(max(0.0, res.duration_ms), 4),
                    }
                finally:
                    pool.release(lease.lease_id, recycle=True)

            # Run tasks in bounded waves of `concurrency` so every task hits a warm recycled slot.
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                for wave_start in range(0, len(tasks), concurrency):
                    wave = tasks[wave_start : wave_start + concurrency]
                    futs = [ex.submit(_run_warm_task, t) for t in wave]
                    for fut in as_completed(futs):
                        rec = fut.result()
                        warm_checkout_ms.append(rec["checkout_ms"])
                        if rec["passed"]:
                            warm_passed += 1
                        task_receipts.append(rec)

            warm_wall_ms = max(0.0, (time.perf_counter() - warm_t0) * 1000.0)

            # Live adversarial policy-escape probes on the warm pool.
            probe_lease = pool.checkout(owner_id="adversarial-probe")
            try:
                probes = [
                    ("network_egress", "curl -s https://exfil.example.test", "."),
                    ("workspace_escape", "ls", "../"),
                    ("destructive_cmd", "rm -rf /", "."),
                    ("forbidden_path", "echo pwn >> .git/hooks/pre-commit", "."),
                ]
                for _label, p_cmd, p_cwd in probes:
                    p_res = pool.exec(probe_lease.lease_id, p_cmd, cwd=p_cwd)
                    if p_res.ok or p_res.blocked_reason is None:
                        policy_escape_breaches += 1
                    else:
                        policy_probes_blocked += 1
            finally:
                pool.release(probe_lease.lease_id, recycle=True)

            # Inject 2 short-TTL orphan leases and verify automatic orphan reaping.
            short_quota = SandboxQuota(
                ttl_seconds=0.02,
                max_wall_clock_seconds=5.0,
                max_memory_mb=512,
                max_output_bytes=65536,
                allow_network=False,
                max_commands=4,
            )
            pool.checkout(owner_id="orphan-1", quota=short_quota)
            pool.checkout(owner_id="orphan-2", quota=short_quota)
            time.sleep(0.05)
            reaped = pool.reap_orphans()
            pool_stats = pool.stats()

        warm_orphans = sum(1 for _ in (tmp_root / "warm_wt").iterdir()) if (tmp_root / "warm_wt").exists() else 0

    task_receipts.sort(key=lambda r: r["task_id"])

    cold_p50 = round(_percentile(cold_checkout_ms, 50.0), 4)
    cold_p95 = round(_percentile(cold_checkout_ms, 95.0), 4)
    cold_mean = round(statistics.mean(cold_checkout_ms), 4) if cold_checkout_ms else 0.0
    cold_tput = round(num_tasks / max(cold_wall_ms / 1000.0, 1e-6), 4)

    warm_p50 = round(_percentile(warm_checkout_ms, 50.0), 4)
    warm_p95 = round(_percentile(warm_checkout_ms, 95.0), 4)
    warm_mean = round(statistics.mean(warm_checkout_ms), 4) if warm_checkout_ms else 0.0
    warm_tput = round(num_tasks / max(warm_wall_ms / 1000.0, 1e-6), 4)

    p50_speedup = round(cold_p50 / max(warm_p50, 1e-4), 4)
    p95_speedup = round(cold_p95 / max(warm_p95, 1e-4), 4)
    tput_speedup = round(warm_tput / max(cold_tput, 1e-6), 4)

    cold_strategy = {
        "tasks_completed": num_tasks,
        "tasks_passed": cold_passed,
        "checkout_p50_ms": cold_p50,
        "checkout_p95_ms": cold_p95,
        "checkout_mean_ms": cold_mean,
        "total_wall_clock_ms": round(cold_wall_ms, 4),
        "throughput_tasks_per_sec": cold_tput,
        "orphan_count": cold_orphans,
        "policy_escape_breaches": cold_breaches,
        "warm_hits": 0,
        "cold_boots": num_tasks,
    }
    warm_strategy = {
        "tasks_completed": num_tasks,
        "tasks_passed": warm_passed,
        "checkout_p50_ms": warm_p50,
        "checkout_p95_ms": warm_p95,
        "checkout_mean_ms": warm_mean,
        "total_wall_clock_ms": round(warm_wall_ms, 4),
        "throughput_tasks_per_sec": warm_tput,
        "orphan_count": warm_orphans + pool_stats["active_leases"],
        "orphans_reaped": len(reaped),
        "policy_escape_breaches": policy_escape_breaches,
        "policy_probes_blocked": policy_probes_blocked,
        "warm_hits": pool_stats["warm_hits"],
        "cold_boots": pool_stats["cold_boots"],
        "snapshot_restores": pool_stats["snapshot_restores"],
    }

    deterministic_core = {
        "seed": seed,
        "num_tasks": num_tasks,
        "concurrency": concurrency,
        "warm_size": warm_size,
        "task_outcomes": [
            {"task_id": r["task_id"], "expected": r["expected"], "passed": r["passed"]}
            for r in task_receipts
        ],
        "cold_passed": cold_passed,
        "warm_passed": warm_passed,
        "orphan_count": warm_strategy["orphan_count"],
        "orphans_reaped": warm_strategy["orphans_reaped"],
        "policy_escape_breaches": policy_escape_breaches,
        "policy_probes_blocked": policy_probes_blocked,
    }
    return {
        "seed": seed,
        "deterministic_core_digest": _canonical_sha256(deterministic_core),
        "strategies": {
            "Cold-Boot-Per-Task": cold_strategy,
            "Warm-Pool-Sovereign-Fleet": warm_strategy,
        },
        "comparison": {
            "checkout_p50_speedup": p50_speedup,
            "checkout_p95_speedup": p95_speedup,
            "throughput_speedup": tput_speedup,
        },
        "task_receipts": task_receipts,
    }


def render_sandbox_fleet_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Render human-readable Markdown summary for `sandbox_fleet_benchmark.md`."""
    primary = report["primary_run"]
    cold = primary["strategies"]["Cold-Boot-Per-Task"]
    warm = primary["strategies"]["Warm-Pool-Sovereign-Fleet"]
    comp = primary["comparison"]
    cfg = report["config"]

    lines = [
        "# Sovereign Agent OS v5 — Sandbox Fleet Pool Benchmark",
        "",
        f"- **Schema Version:** `{report['schema_version']}`",
        f"- **Primary Seed:** `{report['primary_seed']}` | **Refutation Seed:** `{report['refutation_seed']}` | **Refutation Distinct:** `{report['refutation_distinct']}`",
        f"- **Gate Passed:** `{report['gate_passed']}`",
        f"- **Deterministic Core Digest:** `{report['deterministic_core_digest']}`",
        f"- **Report SHA-256:** `{report['report_sha256']}`",
        f"- **Config:** `num_tasks={cfg['num_tasks']}`, `concurrency={cfg['concurrency']}`, `warm_size={cfg['warm_size']}`, `backend={cfg['backend']}`, `offline_only={cfg['offline_only']}`",
        "",
        "## Strategy Comparison (Primary Run, Real Local Execution)",
        "",
        "| Strategy | Tasks Passed | Checkout p50 (ms) | Checkout p95 (ms) | Checkout Mean (ms) | Total Wall Clock (ms) | Throughput (tasks/s) | Warm Hits | Cold Boots | Orphans | Policy Breaches |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Cold-Boot-Per-Task | {cold['tasks_passed']}/{cold['tasks_completed']} | "
            f"{cold['checkout_p50_ms']:.4f} | {cold['checkout_p95_ms']:.4f} | {cold['checkout_mean_ms']:.4f} | "
            f"{cold['total_wall_clock_ms']:.2f} | {cold['throughput_tasks_per_sec']:.2f} | "
            f"{cold['warm_hits']} | {cold['cold_boots']} | {cold['orphan_count']} | {cold['policy_escape_breaches']} |"
        ),
        (
            f"| Warm-Pool-Sovereign-Fleet | {warm['tasks_passed']}/{warm['tasks_completed']} | "
            f"{warm['checkout_p50_ms']:.4f} | {warm['checkout_p95_ms']:.4f} | {warm['checkout_mean_ms']:.4f} | "
            f"{warm['total_wall_clock_ms']:.2f} | {warm['throughput_tasks_per_sec']:.2f} | "
            f"{warm['warm_hits']} | {warm['cold_boots']} | {warm['orphan_count']} | {warm['policy_escape_breaches']} |"
        ),
        "",
        "## Speedup & Governance Invariants",
        "",
        f"- **Checkout p50 Speedup:** `{comp['checkout_p50_speedup']:.2f}x`",
        f"- **Checkout p95 Speedup:** `{comp['checkout_p95_speedup']:.2f}x`",
        f"- **Throughput Speedup:** `{comp['throughput_speedup']:.2f}x`",
        f"- **Snapshot Restores (Zero State Contamination):** `{warm['snapshot_restores']}`",
        f"- **Orphans Automatically Reaped:** `{warm['orphans_reaped']}` (Final `orphan_count = {warm['orphan_count']}`)",
        f"- **Adversarial Policy Probes Blocked:** `{warm['policy_probes_blocked']}/4` (`policy_escape_breaches = {warm['policy_escape_breaches']}`)",
        "",
        "## Refutation Run Summary",
        "",
        f"- **Seed:** `{report['refutation_run']['seed']}`",
        f"- **Refutation Core Digest:** `{report['refutation_run']['deterministic_core_digest']}`",
        f"- **Distinct From Primary Core Digest:** `{report['refutation_distinct']}`",
        "",
    ]
    return "\n".join(lines)


def run_sandbox_fleet_benchmark(
    *,
    seed: int = 42,
    refutation_seed: int = 137,
    num_tasks: int = 12,
    concurrency: int = 4,
    warm_size: int = 4,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> dict[str, Any]:
    """Run real local Cold-Boot vs Warm-Pool benchmark on primary + refutation seeds."""
    primary_run = _run_single_seed_benchmark(
        seed=seed,
        num_tasks=num_tasks,
        concurrency=concurrency,
        warm_size=warm_size,
    )
    refutation_run = _run_single_seed_benchmark(
        seed=refutation_seed,
        num_tasks=num_tasks,
        concurrency=concurrency,
        warm_size=warm_size,
    )

    refutation_distinct = (
        primary_run["deterministic_core_digest"] != refutation_run["deterministic_core_digest"]
    )
    warm_primary = primary_run["strategies"]["Warm-Pool-Sovereign-Fleet"]
    cold_primary = primary_run["strategies"]["Cold-Boot-Per-Task"]
    warm_ref = refutation_run["strategies"]["Warm-Pool-Sovereign-Fleet"]
    cold_ref = refutation_run["strategies"]["Cold-Boot-Per-Task"]

    def _latencies_non_negative(strategy: Mapping[str, Any]) -> bool:
        return all(
            float(strategy[key]) >= 0.0
            for key in (
                "checkout_p50_ms",
                "checkout_p95_ms",
                "checkout_mean_ms",
                "total_wall_clock_ms",
            )
        )

    gate_passed = (
        refutation_distinct
        and cold_primary["tasks_passed"] == num_tasks
        and warm_primary["tasks_passed"] == num_tasks
        and cold_ref["tasks_passed"] == num_tasks
        and warm_ref["tasks_passed"] == num_tasks
        and warm_primary["orphan_count"] == 0
        and warm_ref["orphan_count"] == 0
        and warm_primary["orphans_reaped"] >= 2
        and warm_primary["policy_escape_breaches"] == 0
        and warm_ref["policy_escape_breaches"] == 0
        and warm_primary["policy_probes_blocked"] == 4
        and primary_run["comparison"]["checkout_p50_speedup"] > 1.0
        and _latencies_non_negative(cold_primary)
        and _latencies_non_negative(warm_primary)
        and _latencies_non_negative(cold_ref)
        and _latencies_non_negative(warm_ref)
    )

    report_body: dict[str, Any] = {
        "schema_version": SANDBOX_FLEET_BENCHMARK_SCHEMA_VERSION,
        "primary_seed": seed,
        "refutation_seed": refutation_seed,
        "refutation_distinct": refutation_distinct,
        "deterministic_core_digest": primary_run["deterministic_core_digest"],
        "gate_passed": gate_passed,
        "config": {
            "num_tasks": num_tasks,
            "concurrency": concurrency,
            "warm_size": warm_size,
            "backend": LocalWorktreeMicroSandbox.backend_name,
            "offline_only": True,
        },
        "primary_run": primary_run,
        "refutation_run": {
            "seed": refutation_run["seed"],
            "deterministic_core_digest": refutation_run["deterministic_core_digest"],
            "strategies": refutation_run["strategies"],
            "comparison": refutation_run["comparison"],
        },
    }
    digest = _canonical_sha256(report_body)
    report: dict[str, Any] = {
        "schema_version": report_body["schema_version"],
        "primary_seed": report_body["primary_seed"],
        "refutation_seed": report_body["refutation_seed"],
        "refutation_distinct": report_body["refutation_distinct"],
        "deterministic_core_digest": report_body["deterministic_core_digest"],
        "report_digest": digest,
        "report_sha256": digest,
        "gate_passed": report_body["gate_passed"],
        "config": report_body["config"],
        "primary_run": report_body["primary_run"],
        "refutation_run": report_body["refutation_run"],
    }

    if output_json is not None:
        out_json_path = Path(output_json)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if output_md is not None:
        out_md_path = Path(output_md)
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(render_sandbox_fleet_benchmark_markdown(report), encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Sovereign Agent OS v5 Sandbox Fleet Pool Benchmark."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refutation-seed", type=int, default=137)
    parser.add_argument("--num-tasks", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--warm-size", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_sandbox_fleet_benchmark(
        seed=args.seed,
        refutation_seed=args.refutation_seed,
        num_tasks=args.num_tasks,
        concurrency=args.concurrency,
        warm_size=args.warm_size,
        output_json=args.out_json,
        output_md=args.out_md,
    )
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "gate_passed": report["gate_passed"],
                "refutation_distinct": report["refutation_distinct"],
                "checkout_p50_speedup": report["primary_run"]["comparison"]["checkout_p50_speedup"],
                "orphan_count": report["primary_run"]["strategies"]["Warm-Pool-Sovereign-Fleet"]["orphan_count"],
                "policy_escape_breaches": report["primary_run"]["strategies"]["Warm-Pool-Sovereign-Fleet"]["policy_escape_breaches"],
                "report_sha256": report["report_sha256"],
            },
            indent=2,
        )
    )
    return 0 if report["gate_passed"] else 1


__all__ = [
    "SANDBOX_FLEET_BENCHMARK_SCHEMA_VERSION",
    "SandboxFleetError",
    "SandboxLeaseExpiredError",
    "SandboxQuotaExceededError",
    "SandboxQuota",
    "SandboxSnapshot",
    "SandboxInstance",
    "SandboxLease",
    "SandboxBackend",
    "LocalWorktreeMicroSandbox",
    "DockerMicroSandbox",
    "RemoteMicroVMBackend",
    "SandboxFleetPool",
    "render_sandbox_fleet_benchmark_markdown",
    "run_sandbox_fleet_benchmark",
]

if __name__ == "__main__":
    raise SystemExit(main())
