"""Thread-safe, workspace-confined content-addressed SharedArtifactBus (pure stdlib).

Eliminates duplicate-read fan-out tax across parallel workers by caching
identical read-only tool calls keyed by canonical arguments, content hashes,
and policy scope, with atomic path invalidation on file edits.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import ToolResult
from .patching import WorkspaceEscapeError, resolve_workspace_path
from .prompting import estimate_tokens


def _normalize_rel_path(raw: str) -> str:
    norm = raw.strip().replace("\\", "/")
    if not norm or norm == ".":
        return "."
    norm = posixpath.normpath(norm)
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.strip("/")
    return norm or "."


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8", errors="replace"))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _compute_path_signature(workspace_root: Path, rel_path: str) -> str:
    """Compute a workspace-confined content signature for a file or directory."""
    resolved = resolve_workspace_path(workspace_root, rel_path)
    if resolved.is_file():
        return f"file:{_sha256_bytes(resolved.read_bytes())}"
    if resolved.is_dir():
        parts: list[str] = []
        for candidate in sorted(resolved.rglob("*")):
            if not candidate.is_file():
                continue
            try:
                child_resolved = resolve_workspace_path(workspace_root, candidate)
            except WorkspaceEscapeError:
                continue
            rel = child_resolved.relative_to(workspace_root).as_posix()
            if any(part.startswith(".") or part == "__pycache__" for part in Path(rel).parts):
                continue
            parts.append(f"{rel}:{_sha256_bytes(child_resolved.read_bytes())}")
        return f"dir:{_sha256_text('|'.join(parts))}"
    return "missing"


@dataclass(frozen=True, slots=True)
class BusEntry:
    """Immutable snapshot of a cached read-only tool result or shared artifact."""

    content_sha256: str
    cache_key: str
    tool_name: str
    rel_path: str
    output: str
    summary: str
    token_estimate: int
    byte_size: int
    producer_worker_id: str
    hit_count: int = 0
    metadata: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content_sha256": self.content_sha256,
            "cache_key": self.cache_key,
            "tool_name": self.tool_name,
            "rel_path": self.rel_path,
            "summary": self.summary,
            "token_estimate": self.token_estimate,
            "byte_size": self.byte_size,
            "producer_worker_id": self.producer_worker_id,
            "hit_count": self.hit_count,
        }


@dataclass(frozen=True, slots=True)
class BusStats:
    """Deterministic telemetry snapshot for SharedArtifactBus."""

    total_lookups: int
    hits: int
    misses: int
    invalidations: int
    unique_artifacts: int
    tokens_saved: int
    bytes_saved: int
    hit_rate: float
    bus_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_lookups": self.total_lookups,
            "hits": self.hits,
            "misses": self.misses,
            "invalidations": self.invalidations,
            "unique_artifacts": self.unique_artifacts,
            "tokens_saved": self.tokens_saved,
            "bytes_saved": self.bytes_saved,
            "hit_rate": self.hit_rate,
            "bus_digest": self.bus_digest,
        }


class _MutableEntry:
    __slots__ = (
        "content_sha256",
        "cache_key",
        "tool_name",
        "rel_path",
        "rel_paths",
        "output",
        "summary",
        "token_estimate",
        "byte_size",
        "producer_worker_id",
        "hit_count",
        "metadata",
    )

    def __init__(
        self,
        *,
        content_sha256: str,
        cache_key: str,
        tool_name: str,
        rel_path: str,
        rel_paths: tuple[str, ...],
        output: str,
        summary: str,
        token_estimate: int,
        byte_size: int,
        producer_worker_id: str,
        metadata: dict[str, Any],
    ) -> None:
        self.content_sha256 = content_sha256
        self.cache_key = cache_key
        self.tool_name = tool_name
        self.rel_path = rel_path
        self.rel_paths = rel_paths
        self.output = output
        self.summary = summary
        self.token_estimate = token_estimate
        self.byte_size = byte_size
        self.producer_worker_id = producer_worker_id
        self.hit_count = 0
        self.metadata = dict(metadata)

    def freeze(self) -> BusEntry:
        return BusEntry(
            content_sha256=self.content_sha256,
            cache_key=self.cache_key,
            tool_name=self.tool_name,
            rel_path=self.rel_path,
            output=self.output,
            summary=self.summary,
            token_estimate=self.token_estimate,
            byte_size=self.byte_size,
            producer_worker_id=self.producer_worker_id,
            hit_count=self.hit_count,
            metadata=tuple(sorted(self.metadata.items())),
        )


class _InFlightSlot:
    """Single-flight synchronization slot for an in-progress cache computation."""

    __slots__ = ("event", "owner_thread_id", "failed")

    def __init__(self, owner_thread_id: int) -> None:
        self.event = threading.Event()
        self.owner_thread_id = owner_thread_id
        self.failed = False


class SharedArtifactBus:
    """Thread-safe, workspace-confined content-addressed read/artifact bus."""

    def __init__(self, *, workspace_root: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._workspace_root = workspace_root.resolve() if workspace_root is not None else None
        self._entries: dict[str, _MutableEntry] = {}
        self._inflight: dict[str, _InFlightSlot] = {}
        self._artifacts_by_hash: dict[str, str] = {}
        self._artifact_names: dict[str, str] = {}
        self._total_lookups = 0
        self._hits = 0
        self._misses = 0
        self._invalidations = 0
        self._tokens_saved = 0
        self._bytes_saved = 0
        self._generation = 0
        self._worker_hits: dict[str, int] = {}
        self._worker_tokens_saved: dict[str, int] = {}

    def _resolve_root(self, workspace_root: Path | None) -> Path:
        root = workspace_root.resolve() if workspace_root is not None else self._workspace_root
        if root is None:
            raise ValueError("workspace_root is required for SharedArtifactBus operations.")
        return root

    def _build_cache_key(
        self,
        *,
        tool_name: str,
        arguments: Mapping[str, Any],
        workspace_root: Path,
        rel_paths: tuple[str, ...],
        policy_scope_key: str,
    ) -> str:
        args_sha = _sha256_text(_canonical_json(dict(arguments)))
        path_sigs: list[str] = []
        for rel in rel_paths:
            sig = _compute_path_signature(workspace_root, rel)
            path_sigs.append(f"{rel}={sig}")
        key_payload = {
            "tool_name": tool_name,
            "args_sha256": args_sha,
            "path_signatures": path_sigs,
            "policy_scope_key": policy_scope_key,
        }
        return _sha256_text(_canonical_json(key_payload))

    def _record_hit_locked(
        self,
        entry: _MutableEntry,
        worker_id: str,
    ) -> tuple[ToolResult, bool, int]:
        """Record a bus cache hit while holding ``self._lock``."""
        entry.hit_count += 1
        self._hits += 1
        self._tokens_saved += entry.token_estimate
        self._bytes_saved += entry.byte_size
        self._worker_hits[worker_id] = self._worker_hits.get(worker_id, 0) + 1
        self._worker_tokens_saved[worker_id] = (
            self._worker_tokens_saved.get(worker_id, 0) + entry.token_estimate
        )
        meta = dict(entry.metadata)
        meta["shared_bus"] = {
            "hit": True,
            "tokens_saved": entry.token_estimate,
            "bytes_saved": entry.byte_size,
            "content_sha256": entry.content_sha256,
            "producer_worker_id": entry.producer_worker_id,
            "consumer_worker_id": worker_id,
        }
        result = ToolResult(
            tool_call_id="",
            tool_name=entry.tool_name,
            ok=True,
            summary=entry.summary,
            output=entry.output,
            metadata=meta,
        )
        return result, True, entry.token_estimate

    def get_or_compute(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        workspace_root: Path,
        compute_fn: Callable[[], ToolResult],
        *,
        worker_id: str = "main",
        rel_paths: Sequence[str] = (),
        policy_scope_key: str = "",
    ) -> tuple[ToolResult, bool, int]:
        """Return ``(ToolResult, bus_hit, tokens_saved)`` with single-flight coalescing."""
        root = self._resolve_root(workspace_root)
        norm_paths = tuple(
            sorted({_normalize_rel_path(p) for p in rel_paths if isinstance(p, str) and p.strip()})
        )
        if not norm_paths:
            norm_paths = (".",)

        # Validate confinement for all paths up front (raises WorkspaceEscapeError on escape).
        for rel in norm_paths:
            resolve_workspace_path(root, rel)

        cache_key = self._build_cache_key(
            tool_name=tool_name,
            arguments=arguments,
            workspace_root=root,
            rel_paths=norm_paths,
            policy_scope_key=policy_scope_key,
        )

        current_tid = threading.get_ident()
        leader_slot: _InFlightSlot | None = None
        start_generation = 0

        while True:
            wait_slot: _InFlightSlot | None = None
            with self._lock:
                entry = self._entries.get(cache_key)
                if entry is not None:
                    self._total_lookups += 1
                    return self._record_hit_locked(entry, worker_id)

                existing_slot = self._inflight.get(cache_key)
                if existing_slot is not None and existing_slot.owner_thread_id != current_tid:
                    wait_slot = existing_slot
                else:
                    self._total_lookups += 1
                    self._misses += 1
                    start_generation = self._generation
                    if existing_slot is None:
                        leader_slot = _InFlightSlot(owner_thread_id=current_tid)
                        self._inflight[cache_key] = leader_slot
                    break

            if wait_slot is not None:
                wait_slot.event.wait()

        try:
            computed = compute_fn()
            if not computed.ok:
                return computed, False, 0

            content_bytes = computed.output.encode("utf-8", errors="replace")
            content_sha = _sha256_bytes(content_bytes)
            token_est = estimate_tokens(computed.output)
            byte_sz = len(content_bytes)
            primary_rel = norm_paths[0]

            with self._lock:
                # Only populate cache if no write invalidation happened while computing.
                if self._generation == start_generation:
                    clean_meta = {
                        k: v for k, v in computed.metadata.items() if k != "shared_bus"
                    }
                    self._entries[cache_key] = _MutableEntry(
                        content_sha256=content_sha,
                        cache_key=cache_key,
                        tool_name=tool_name,
                        rel_path=primary_rel,
                        rel_paths=norm_paths,
                        output=computed.output,
                        summary=computed.summary,
                        token_estimate=token_est,
                        byte_size=byte_sz,
                        producer_worker_id=worker_id,
                        metadata=clean_meta,
                    )
                self._artifacts_by_hash[content_sha] = computed.output

            computed.metadata["shared_bus"] = {
                "hit": False,
                "tokens_saved": 0,
                "bytes_saved": 0,
                "content_sha256": content_sha,
                "producer_worker_id": worker_id,
                "consumer_worker_id": worker_id,
            }
            return computed, False, 0
        except BaseException:
            if leader_slot is not None:
                leader_slot.failed = True
            raise
        finally:
            if leader_slot is not None:
                with self._lock:
                    if self._inflight.get(cache_key) is leader_slot:
                        self._inflight.pop(cache_key, None)
                leader_slot.event.set()

    def invalidate_paths(self, rel_paths: Sequence[str]) -> int:
        """Atomically invalidate any cached entries overlapping ``rel_paths``."""
        targets = [
            _normalize_rel_path(p)
            for p in rel_paths
            if isinstance(p, str) and p.strip()
        ]
        if not targets:
            return 0

        with self._lock:
            self._generation += 1
            keys_to_remove: list[str] = []
            for key, entry in self._entries.items():
                if self._entry_overlaps_paths(entry.rel_paths, targets):
                    keys_to_remove.append(key)
            for key in keys_to_remove:
                self._entries.pop(key, None)
            self._invalidations += len(keys_to_remove)
            return len(keys_to_remove)

    @staticmethod
    def _entry_overlaps_paths(
        entry_paths: tuple[str, ...], changed_paths: Sequence[str]
    ) -> bool:
        for ep in entry_paths:
            if ep == ".":
                return True
            for cp in changed_paths:
                if cp == ".":
                    return True
                if ep == cp:
                    return True
                if cp.startswith(f"{ep}/") or ep.startswith(f"{cp}/"):
                    return True
        return False

    def put_artifact(
        self,
        name: str,
        content: str | bytes,
        *,
        worker_id: str = "main",
    ) -> str:
        """Store a content-addressed artifact and return its SHA-256 digest."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Artifact name must be a non-empty string.")
        if isinstance(content, bytes):
            raw_bytes = content
            text = content.decode("utf-8", errors="replace")
        elif isinstance(content, str):
            text = content
            raw_bytes = content.encode("utf-8", errors="replace")
        else:
            raise TypeError("Artifact content must be str or bytes.")
        digest = _sha256_bytes(raw_bytes)
        with self._lock:
            self._artifacts_by_hash[digest] = text
            self._artifact_names[name.strip()] = digest
            cache_key = f"artifact:{digest}"
            if cache_key not in self._entries:
                self._entries[cache_key] = _MutableEntry(
                    content_sha256=digest,
                    cache_key=cache_key,
                    tool_name="artifact",
                    rel_path=name.strip(),
                    rel_paths=(name.strip(),),
                    output=text,
                    summary=f"Artifact '{name.strip()}' ({len(raw_bytes)} bytes)",
                    token_estimate=estimate_tokens(text),
                    byte_size=len(raw_bytes),
                    producer_worker_id=worker_id,
                    metadata={"artifact_name": name.strip()},
                )
        return digest

    def get_artifact_by_hash(self, sha256: str) -> str | None:
        """Retrieve stored artifact content by its SHA-256 digest."""
        with self._lock:
            return self._artifacts_by_hash.get(sha256)

    def get_artifact_hash_by_name(self, name: str) -> str | None:
        with self._lock:
            return self._artifact_names.get(name.strip())

    def worker_metrics(self, worker_id: str) -> dict[str, int]:
        with self._lock:
            return {
                "bus_hits": self._worker_hits.get(worker_id, 0),
                "bus_tokens_saved": self._worker_tokens_saved.get(worker_id, 0),
            }

    def entries(self) -> list[BusEntry]:
        with self._lock:
            return [
                self._entries[key].freeze()
                for key in sorted(self._entries.keys())
            ]

    def stats(self) -> BusStats:
        with self._lock:
            total = self._total_lookups
            hit_rate = round(self._hits / total, 6) if total > 0 else 0.0
            unique_artifacts = len(self._artifacts_by_hash)
            digest_payload = {
                "total_lookups": total,
                "hits": self._hits,
                "misses": self._misses,
                "invalidations": self._invalidations,
                "unique_artifacts": unique_artifacts,
                "tokens_saved": self._tokens_saved,
                "bytes_saved": self._bytes_saved,
                "artifact_hashes": sorted(self._artifacts_by_hash.keys()),
            }
            bus_digest = _sha256_text(_canonical_json(digest_payload))
            return BusStats(
                total_lookups=total,
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
                unique_artifacts=unique_artifacts,
                tokens_saved=self._tokens_saved,
                bytes_saved=self._bytes_saved,
                hit_rate=hit_rate,
                bus_digest=bus_digest,
            )
