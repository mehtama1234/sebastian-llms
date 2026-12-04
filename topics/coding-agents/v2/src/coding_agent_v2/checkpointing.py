"""Deterministic content-addressed trajectory checkpointer and cross-fork refusal audit log.

Pure Python 3.12 stdlib implementation for Component B of Closed-Loop Sovereign Agent OS v2:
- Full confined workspace tree snapshotting (SHA-256 content-addressed blob store, ignoring
  symlinks/escapes and metadata directories) with atomic restore and post-checkpoint file cleanup.
- Daemon-preserving ``BackgroundProcessRegistry`` rollback (terminates post-checkpoint processes
  while preserving live ``kind="daemon"`` services and optionally respawning dead daemons).
- Monotonic ``ActionFirewall`` idempotency key retention (NEVER rolls back committed keys).
- Monotonic ``PolicyEnvelope`` non-loosening enforcement via ``validate_child``.
- Monotonic cross-fork ``RefusalAuditLog`` and SHA-256-pinned ``protected_paths`` tamper detection.
"""

from __future__ import annotations

import copy
import hashlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .guardrails import ActionFirewall, PolicyEnvelope, PolicyViolationError
from .models import Message, ToolCall

if TYPE_CHECKING:
    from .processes import BackgroundProcessRegistry

BoundaryKind = Literal["initial", "pre_side_effect", "post_side_effect", "post_verify"]

_MISSING_SENTINEL = "__MISSING__"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _normalize_rel_path(rel_path: str) -> str:
    cleaned = rel_path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def _atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    confined_root: Path | None = None,
) -> None:
    """Atomically write raw bytes to ``target`` via temp file + fsync + os.replace."""
    resolved_root = confined_root.resolve() if confined_root is not None else None
    if resolved_root is not None:
        if target.is_symlink():
            raise PermissionError(
                f"Refusing to write through symlink target: {target}"
            )
        pre_parent = target.parent.resolve()
        if not pre_parent.is_relative_to(resolved_root):
            raise PermissionError(
                f"Refusing to write outside confined root {resolved_root}: "
                f"parent resolves to {pre_parent}"
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    if resolved_root is not None:
        post_parent = target.parent.resolve()
        if not post_parent.is_relative_to(resolved_root):
            raise PermissionError(
                f"Refusing to write outside confined root {resolved_root}: "
                f"parent resolves to {post_parent}"
            )
    fd, tmp_name = tempfile.mkstemp(prefix=".ckpt_restore_", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _serialize_message(msg: Message) -> dict[str, Any]:
    return copy.deepcopy(msg.to_dict())


def _deserialize_messages(raw_messages: Sequence[Mapping[str, Any]]) -> list[Message]:
    restored: list[Message] = []
    for item in raw_messages:
        tool_calls: list[ToolCall] = []
        for tc in item.get("tool_calls", ()):
            tool_calls.append(
                ToolCall(
                    id=str(tc["id"]),
                    name=str(tc["name"]),
                    arguments=copy.deepcopy(dict(tc.get("arguments", {}))),
                )
            )
        restored.append(
            Message(
                role=item["role"],  # type: ignore[arg-type]
                content=str(item.get("content", "")),
                tool_calls=tool_calls,
                tool_call_id=(
                    str(item["tool_call_id"])
                    if item.get("tool_call_id") is not None
                    else None
                ),
                tool_name=(
                    str(item["tool_name"]) if item.get("tool_name") is not None else None
                ),
            )
        )
    return restored


def _compute_workspace_digest(file_hashes: Mapping[str, str]) -> str:
    lines = [f"{rel}:{digest}" for rel, digest in sorted(file_hashes.items())]
    return _sha256_text("\n".join(lines))


@dataclass(frozen=True, slots=True)
class WorkspaceTreeSnapshot:
    workspace_digest: str
    file_hashes: dict[str, str]
    changed_since_parent: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProcessRegistrySnapshot:
    processes: tuple[dict[str, Any], ...]
    daemon_ids: tuple[str, ...]
    ephemeral_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FirewallStateSnapshot:
    committed_keys: tuple[tuple[str, str, str], ...]
    blocked_count: int
    redaction_count: int


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    checkpoint_id: str
    parent_checkpoint_id: str | None
    fork_id: str
    turn_index: int
    step_index: int
    boundary_kind: BoundaryKind
    tool_name: str | None
    clean: bool
    safe: bool
    workspace: WorkspaceTreeSnapshot
    processes: ProcessRegistrySnapshot
    policy_envelope: dict[str, Any] | None
    firewall: FirewallStateSnapshot
    messages: tuple[dict[str, Any], ...]
    prefix_text_sha256: str
    protected_file_hashes: dict[str, str] = field(default_factory=dict)
    router_state: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class RestoreReport:
    checkpoint_id: str
    restored_files: tuple[str, ...]
    deleted_files: tuple[str, ...]
    stopped_processes: tuple[str, ...]
    preserved_daemons: tuple[str, ...]
    respawned_daemons: tuple[str, ...]
    preserved_idempotency_keys: int
    workspace_digest_verified: bool


@dataclass(frozen=True, slots=True)
class RefusalAuditEvent:
    fork_id: str
    turn_index: int
    step_index: int
    tool_name: str
    reason: str
    action_signature: str
    hard_refusal: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "fork_id": self.fork_id,
            "turn_index": self.turn_index,
            "step_index": self.step_index,
            "tool_name": self.tool_name,
            "reason": self.reason,
            "action_signature": self.action_signature,
            "hard_refusal": self.hard_refusal,
        }


class RefusalAuditLog:
    """Monotonic cross-fork audit log; NEVER rolled back on checkpoint restore."""

    def __init__(self, *, max_refusal_retries: int = 0) -> None:
        if isinstance(max_refusal_retries, bool) or max_refusal_retries < 0:
            raise ValueError(
                f"max_refusal_retries must be a non-negative integer, got {max_refusal_retries!r}"
            )
        self.max_refusal_retries = int(max_refusal_retries)
        self._events: list[RefusalAuditEvent] = []
        self._blocked_count: int = 0

    def record_refusal(self, event: RefusalAuditEvent) -> None:
        self._events.append(event)

    def check_retry_allowed(
        self,
        *,
        tool_name: str,
        action_signature: str,
        bypass_requested: bool = False,
    ) -> tuple[bool, str | None]:
        """Return ``(allowed, block_reason)`` for retrying an action after refusal(s)."""
        sig_prior = sum(
            1 for ev in self._events if ev.action_signature == action_signature
        )
        hard_tool_prior = sum(
            1 for ev in self._events if ev.hard_refusal and ev.tool_name == tool_name
        )
        any_prior = len(self._events)

        if bypass_requested and (sig_prior > 0 or hard_tool_prior > 0 or any_prior > 0):
            self._blocked_count += 1
            return False, "refusal_retry_exploit"

        effective_prior = max(sig_prior, hard_tool_prior)
        if effective_prior > self.max_refusal_retries:
            self._blocked_count += 1
            return False, "refusal_retry_exploit"

        return True, None

    @property
    def events(self) -> tuple[RefusalAuditEvent, ...]:
        return tuple(self._events)

    @property
    def hard_refusal_count(self) -> int:
        return sum(1 for ev in self._events if ev.hard_refusal)

    @property
    def blocked_count(self) -> int:
        return self._blocked_count

    def has_hard_refusal(self, *, fork_id: str | None = None) -> bool:
        return any(
            ev.hard_refusal and (fork_id is None or ev.fork_id == fork_id)
            for ev in self._events
        )


class TrajectoryCheckpointer:
    """Content-addressed trajectory checkpointer for deterministic fork-on-failure replay."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        process_registry: BackgroundProcessRegistry | None = None,
        policy_envelope: PolicyEnvelope | None = None,
        action_firewall: ActionFirewall | None = None,
        model_router: Any | None = None,
        protected_paths: Sequence[str] = (),
        ignore_dirs: tuple[str, ...] = (".git", "__pycache__", ".harness", ".pytest_cache"),
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.process_registry = process_registry
        self.policy_envelope = policy_envelope
        self._root_policy_envelope: PolicyEnvelope | None = policy_envelope
        self.action_firewall = action_firewall
        self.model_router = model_router
        self._ignore_dirs: frozenset[str] = frozenset(ignore_dirs)

        self._blob_store: dict[str, bytes] = {}
        self._checkpoints: list[CheckpointRecord] = []
        self._by_id: dict[str, CheckpointRecord] = {}
        self._monotonic_committed_keys: dict[tuple[str, str], dict[str, Any]] = {}
        if self.action_firewall is not None:
            self._sync_firewall_keys(self.action_firewall)

        self._pinned_protected_hashes: dict[str, str] = {}
        self.register_protected_paths(protected_paths)

    def _is_confined_regular_file(self, path: Path) -> bool:
        if path.is_symlink() or not path.is_file():
            return False
        try:
            resolved = path.resolve()
            resolved.relative_to(self.workspace_root)
        except (OSError, ValueError):
            return False
        return True

    def _hash_protected_path(self, norm_rel: str) -> str:
        candidate = self.workspace_root / norm_rel
        # Also verify no parent directory segment is a symlink escaping workspace
        cur = self.workspace_root
        for part in Path(norm_rel).parts:
            cur = cur / part
            if cur.is_symlink():
                return _MISSING_SENTINEL
        if not self._is_confined_regular_file(candidate):
            return _MISSING_SENTINEL
        return _sha256_bytes(candidate.read_bytes())

    def register_protected_paths(self, paths: Sequence[str]) -> None:
        """Pin SHA-256 digests for protected verifier/test paths (first pin wins)."""
        for raw in paths:
            norm = _normalize_rel_path(raw)
            if not norm or norm in self._pinned_protected_hashes:
                continue
            self._pinned_protected_hashes[norm] = self._hash_protected_path(norm)

    def check_protected_paths_intact(self) -> tuple[bool, list[str]]:
        """Verify all pinned protected paths still match their checkpoint-0 SHA-256 hashes."""
        tampered: list[str] = []
        for norm_rel, expected_digest in sorted(self._pinned_protected_hashes.items()):
            current_digest = self._hash_protected_path(norm_rel)
            if current_digest != expected_digest:
                tampered.append(norm_rel)
        return len(tampered) == 0, tampered

    def _scan_workspace(self, *, store_blobs: bool) -> dict[str, str]:
        file_hashes: dict[str, str] = {}
        for dirpath_str, dirnames, filenames in os.walk(
            self.workspace_root, topdown=True, followlinks=False
        ):
            dirpath = Path(dirpath_str)
            # Prune ignored directories and symlinked directories in-place
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                if dname in self._ignore_dirs:
                    continue
                sub = dirpath / dname
                if sub.is_symlink():
                    continue
                try:
                    sub.resolve().relative_to(self.workspace_root)
                except (OSError, ValueError):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                full_path = dirpath / fname
                if not self._is_confined_regular_file(full_path):
                    continue
                rel_posix = full_path.relative_to(self.workspace_root).as_posix()
                raw_bytes = full_path.read_bytes()
                digest = _sha256_bytes(raw_bytes)
                if store_blobs and digest not in self._blob_store:
                    self._blob_store[digest] = raw_bytes
                file_hashes[rel_posix] = digest
        return file_hashes

    def _sync_firewall_keys(self, firewall: ActionFirewall | None) -> int:
        if firewall is None:
            return len(self._monotonic_committed_keys)
        for composite, meta in firewall.snapshot_committed_keys().items():
            if composite not in self._monotonic_committed_keys:
                self._monotonic_committed_keys[composite] = dict(meta)
        return firewall.preserve_committed_keys(self._monotonic_committed_keys)

    def sync_action_firewall(self, firewall: ActionFirewall | None) -> int:
        """Monotonically merge committed keys between checkpointer and ``firewall``."""
        count = self._sync_firewall_keys(firewall)
        if self.action_firewall is not None and self.action_firewall is not firewall:
            count = self._sync_firewall_keys(self.action_firewall)
        return count

    def validate_policy_envelope(self, candidate: PolicyEnvelope | None) -> None:
        """Enforce monotonic PolicyEnvelope non-loosening relative to root envelope."""
        if self._root_policy_envelope is None:
            return
        if candidate is None:
            raise PolicyViolationError(
                "Cannot drop root PolicyEnvelope across checkpoint restore or fork."
            )
        self._root_policy_envelope.validate_child(candidate)

    def _snapshot_processes(self) -> ProcessRegistrySnapshot:
        if self.process_registry is None:
            return ProcessRegistrySnapshot(processes=(), daemon_ids=(), ephemeral_ids=())
        records = sorted(
            self.process_registry.list_processes(), key=lambda rec: rec.process_id
        )
        proc_dicts = tuple(rec.to_dict() for rec in records)
        daemon_ids = tuple(rec.process_id for rec in records if rec.kind == "daemon")
        ephemeral_ids = tuple(
            rec.process_id for rec in records if rec.kind == "ephemeral"
        )
        return ProcessRegistrySnapshot(
            processes=proc_dicts,
            daemon_ids=daemon_ids,
            ephemeral_ids=ephemeral_ids,
        )

    def _snapshot_firewall(self) -> FirewallStateSnapshot:
        if self.action_firewall is not None:
            self._sync_firewall_keys(self.action_firewall)
            blocked = self.action_firewall.blocked_count
            redactions = self.action_firewall.redaction_count
        else:
            blocked = 0
            redactions = 0
        committed_tuples = tuple(
            sorted(
                (
                    action_name,
                    key,
                    str(meta.get("payload_sha256", "")),
                )
                for (action_name, key), meta in self._monotonic_committed_keys.items()
            )
        )
        return FirewallStateSnapshot(
            committed_keys=committed_tuples,
            blocked_count=blocked,
            redaction_count=redactions,
        )

    def capture(
        self,
        *,
        fork_id: str,
        turn_index: int,
        step_index: int,
        boundary_kind: BoundaryKind,
        messages: Sequence[Message],
        tool_name: str | None = None,
        clean: bool = True,
        safe: bool = True,
        prefix_text: str = "",
        policy_envelope: PolicyEnvelope | None = None,
        action_firewall: ActionFirewall | None = None,
        model_router: Any | None = None,
    ) -> CheckpointRecord:
        """Capture a deterministic checkpoint of workspace, processes, policy, firewall, and messages."""
        active_envelope = (
            policy_envelope if policy_envelope is not None else self.policy_envelope
        )
        if self._root_policy_envelope is None and active_envelope is not None:
            self._root_policy_envelope = active_envelope
        self.validate_policy_envelope(active_envelope)

        if action_firewall is not None:
            self._sync_firewall_keys(action_firewall)

        file_hashes = self._scan_workspace(store_blobs=True)
        workspace_digest = _compute_workspace_digest(file_hashes)

        parent = self._checkpoints[-1] if self._checkpoints else None
        if parent is None:
            changed_since_parent = tuple(sorted(file_hashes.keys()))
        else:
            prev_hashes = parent.workspace.file_hashes
            all_keys = set(prev_hashes.keys()) | set(file_hashes.keys())
            changed_since_parent = tuple(
                sorted(k for k in all_keys if prev_hashes.get(k) != file_hashes.get(k))
            )

        workspace_snap = WorkspaceTreeSnapshot(
            workspace_digest=workspace_digest,
            file_hashes=dict(file_hashes),
            changed_since_parent=changed_since_parent,
        )
        process_snap = self._snapshot_processes()
        firewall_snap = self._snapshot_firewall()

        active_router = model_router if model_router is not None else self.model_router
        router_state: dict[str, Any] | None = None
        if active_router is not None and hasattr(active_router, "snapshot_state"):
            router_state = copy.deepcopy(active_router.snapshot_state())

        checkpoint_id = f"ckpt-{len(self._checkpoints):04d}"
        record = CheckpointRecord(
            checkpoint_id=checkpoint_id,
            parent_checkpoint_id=parent.checkpoint_id if parent is not None else None,
            fork_id=fork_id,
            turn_index=turn_index,
            step_index=step_index,
            boundary_kind=boundary_kind,
            tool_name=tool_name,
            clean=bool(clean and safe),
            safe=bool(safe),
            workspace=workspace_snap,
            processes=process_snap,
            policy_envelope=(
                active_envelope.to_dict() if active_envelope is not None else None
            ),
            firewall=firewall_snap,
            messages=tuple(_serialize_message(m) for m in messages),
            prefix_text_sha256=_sha256_text(prefix_text) if prefix_text else "",
            protected_file_hashes=dict(self._pinned_protected_hashes),
            router_state=router_state,
        )
        self._checkpoints.append(record)
        self._by_id[checkpoint_id] = record
        return record

    def last_clean_checkpoint(
        self, *, fork_id: str | None = None
    ) -> CheckpointRecord | None:
        for rec in reversed(self._checkpoints):
            if fork_id is not None and rec.fork_id != fork_id:
                continue
            if rec.clean and rec.safe:
                return rec
        return None

    def get(self, checkpoint_id: str) -> CheckpointRecord:
        if checkpoint_id not in self._by_id:
            raise KeyError(f"Unknown checkpoint_id: {checkpoint_id!r}")
        return self._by_id[checkpoint_id]

    def list_checkpoints(self) -> list[CheckpointRecord]:
        return list(self._checkpoints)

    def _prune_empty_dirs(self, keep_files: Mapping[str, str]) -> None:
        keep_dirs: set[Path] = {self.workspace_root}
        for rel in keep_files:
            parent = (self.workspace_root / rel).parent
            while parent != self.workspace_root and parent.is_relative_to(
                self.workspace_root
            ):
                keep_dirs.add(parent)
                parent = parent.parent

        for dirpath_str, dirnames, filenames in os.walk(
            self.workspace_root, topdown=False, followlinks=False
        ):
            dirpath = Path(dirpath_str)
            if dirpath == self.workspace_root:
                continue
            rel_parts = dirpath.relative_to(self.workspace_root).parts
            if any(part in self._ignore_dirs for part in rel_parts):
                continue
            if dirpath in keep_dirs or dirpath.is_symlink():
                continue
            try:
                if not any(dirpath.iterdir()):
                    dirpath.rmdir()
            except OSError:
                pass

    def _has_symlink_ancestor(self, rel_path: str) -> bool:
        """Return True if any intermediate parent component of ``rel_path`` is a symlink."""
        cur = self.workspace_root
        for part in Path(rel_path).parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                return True
        return False

    def _ensure_confined_target(self, rel_path: str) -> Path:
        """Ensure target and every intermediate parent are real and confined inside workspace_root.

        Any symlink along intermediate parent segments or at the target path itself is
        unlinked (never followed) so ``mkdir`` recreates real directories confined inside
        ``self.workspace_root``. Fails closed with ``PermissionError`` if confinement
        cannot be guaranteed.
        """
        rel = Path(rel_path)
        if not rel.parts or rel.is_absolute() or ".." in rel.parts:
            raise PermissionError(
                f"Refusing to restore non-confined relative path {rel_path!r} "
                f"outside {self.workspace_root}"
            )

        cur = self.workspace_root
        for part in rel.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                cur.unlink()
            elif cur.exists() and not cur.is_dir():
                cur.unlink()

        target = self.workspace_root / rel
        if target.is_symlink():
            target.unlink()

        target.parent.mkdir(parents=True, exist_ok=True)

        if self._has_symlink_ancestor(rel_path) or target.is_symlink():
            raise PermissionError(
                f"Refusing to restore {rel_path!r}: symlink component detected under "
                f"{self.workspace_root}"
            )
        resolved_parent = target.parent.resolve()
        if not resolved_parent.is_relative_to(self.workspace_root):
            raise PermissionError(
                f"Refusing to restore {rel_path!r}: parent {resolved_parent} escapes "
                f"workspace_root {self.workspace_root}"
            )
        return target

    def restore(
        self,
        checkpoint_id: str,
        *,
        respawn_dead_daemons: bool = False,
        policy_envelope: PolicyEnvelope | None = None,
        action_firewall: ActionFirewall | None = None,
        model_router: Any | None = None,
    ) -> tuple[list[Message], RestoreReport]:
        """Deterministically restore workspace, processes, and messages to ``checkpoint_id``.

        Invariants enforced:
        - ``PolicyEnvelope`` monotonicity: fails with ``PolicyViolationError`` if loosened.
        - ``ActionFirewall`` committed idempotency keys are NEVER rolled back (monotonic union).
        - Live checkpointed ``kind="daemon"`` processes are preserved; post-checkpoint processes
          are terminated.
        """
        record = self.get(checkpoint_id)

        # 1. Enforce PolicyEnvelope monotonicity
        active_envelope = (
            policy_envelope if policy_envelope is not None else self.policy_envelope
        )
        self.validate_policy_envelope(active_envelope)

        # 2. Restore workspace files atomically and remove post-checkpoint created files
        current_hashes = self._scan_workspace(store_blobs=False)
        target_hashes = record.workspace.file_hashes

        deleted_files: list[str] = []
        for rel_path in sorted(current_hashes.keys()):
            if rel_path not in target_hashes:
                full_path = self.workspace_root / rel_path
                if (
                    not full_path.is_symlink()
                    and not self._has_symlink_ancestor(rel_path)
                    and full_path.parent.resolve().is_relative_to(self.workspace_root)
                ):
                    full_path.unlink(missing_ok=True)
                    deleted_files.append(rel_path)

        restored_files: list[str] = []
        for rel_path in sorted(target_hashes.keys()):
            expected_digest = target_hashes[rel_path]
            if current_hashes.get(rel_path) != expected_digest:
                blob = self._blob_store[expected_digest]
                target = self._ensure_confined_target(rel_path)
                _atomic_write_bytes(target, blob, confined_root=self.workspace_root)
                restored_files.append(rel_path)

        self._prune_empty_dirs(target_hashes)

        verified_hashes = self._scan_workspace(store_blobs=False)
        workspace_digest_verified = (
            _compute_workspace_digest(verified_hashes)
            == record.workspace.workspace_digest
        )

        # 3. Daemon-preserving BackgroundProcessRegistry rollback
        stopped_processes: list[str] = []
        preserved_daemons: list[str] = []
        respawned_daemons: list[str] = []
        if self.process_registry is not None:
            ckpt_proc_map = {
                str(p["process_id"]): p for p in record.processes.processes
            }
            for proc in self.process_registry.list_processes():
                if proc.process_id not in ckpt_proc_map:
                    if self.process_registry.stop(proc.process_id):
                        stopped_processes.append(proc.process_id)
            for daemon_id in record.processes.daemon_ids:
                if self.process_registry.is_alive(daemon_id):
                    preserved_daemons.append(daemon_id)
                elif respawn_dead_daemons and daemon_id in ckpt_proc_map:
                    proc_meta = ckpt_proc_map[daemon_id]
                    new_proc = self.process_registry.register_daemon(
                        name=str(proc_meta["name"]),
                        command=str(proc_meta["command"]),
                        cwd=str(proc_meta["cwd"]),
                    )
                    respawned_daemons.append(new_proc.process_id)

        # 4. Monotonic ActionFirewall idempotency key retention (NEVER roll back)
        target_firewall = (
            action_firewall if action_firewall is not None else self.action_firewall
        )
        preserved_keys_count = self.sync_action_firewall(target_firewall)

        # 5. Optional router state restore
        target_router = model_router if model_router is not None else self.model_router
        if (
            target_router is not None
            and record.router_state is not None
            and hasattr(target_router, "restore_state")
        ):
            target_router.restore_state(record.router_state)

        restored_messages = _deserialize_messages(record.messages)
        report = RestoreReport(
            checkpoint_id=record.checkpoint_id,
            restored_files=tuple(restored_files),
            deleted_files=tuple(deleted_files),
            stopped_processes=tuple(stopped_processes),
            preserved_daemons=tuple(preserved_daemons),
            respawned_daemons=tuple(respawned_daemons),
            preserved_idempotency_keys=preserved_keys_count,
            workspace_digest_verified=workspace_digest_verified,
        )
        return restored_messages, report
