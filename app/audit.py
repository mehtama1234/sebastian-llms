"""Tamper-evident, append-only SHA-256 hash-chained audit logger."""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import threading
from datetime import datetime, timezone
from typing import Any

GENESIS_HASH = "0" * 64


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _compute_entry_hash(entry_without_hash: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(entry_without_hash).encode("utf-8")).hexdigest()


class AuditLogger:
    """Thread-safe append-only SHA-256 hash-chained audit log."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        self._head_hash: str = GENESIS_HASH

    def record(
        self,
        *,
        actor: str,
        role: str,
        action: str,
        resource: str,
        outcome: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            seq = len(self._entries) + 1
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            body: dict[str, Any] = {
                "seq": seq,
                "timestamp": timestamp,
                "actor": actor,
                "role": role,
                "action": action,
                "resource": resource,
                "outcome": outcome,
                "details": copy.deepcopy(details or {}),
                "prev_hash": self._head_hash,
            }
            entry_hash = _compute_entry_hash(body)
            entry = {**body, "entry_hash": entry_hash}
            self._entries.append(entry)
            self._head_hash = entry_hash
            return copy.deepcopy(entry)

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._entries)

    def _verify_chain_unlocked(self) -> dict[str, Any]:
        expected_prev = GENESIS_HASH
        errors: list[str] = []
        for idx, entry in enumerate(self._entries, start=1):
            if entry.get("seq") != idx:
                errors.append(f"seq_mismatch_at_{idx}: got {entry.get('seq')}")
            if entry.get("prev_hash") != expected_prev:
                errors.append(f"prev_hash_mismatch_at_{idx}")
            body = {k: v for k, v in entry.items() if k != "entry_hash"}
            recomputed = _compute_entry_hash(body)
            if entry.get("entry_hash") != recomputed:
                errors.append(f"entry_hash_tampered_at_{idx}")
            expected_prev = str(entry.get("entry_hash", ""))
        return {
            "valid": len(errors) == 0,
            "count": len(self._entries),
            "genesis_hash": GENESIS_HASH,
            "head_hash": self._head_hash,
            "errors": errors,
        }

    def verify_chain(self) -> dict[str, Any]:
        with self._lock:
            return self._verify_chain_unlocked()

    def export_json(self) -> dict[str, Any]:
        with self._lock:
            verification = self._verify_chain_unlocked()
            snapshot = copy.deepcopy(self._entries)
        return {
            "schema_version": "sovereign_audit_chain.v1",
            "chain_verification": verification,
            "entries": snapshot,
        }

    def export_csv(self) -> str:
        buf = io.StringIO()
        fieldnames = [
            "seq",
            "timestamp",
            "actor",
            "role",
            "action",
            "resource",
            "outcome",
            "details_json",
            "prev_hash",
            "entry_hash",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for entry in self.entries():
            writer.writerow(
                {
                    "seq": entry["seq"],
                    "timestamp": entry["timestamp"],
                    "actor": entry["actor"],
                    "role": entry["role"],
                    "action": entry["action"],
                    "resource": entry["resource"],
                    "outcome": entry["outcome"],
                    "details_json": _canonical_json(entry.get("details", {})),
                    "prev_hash": entry["prev_hash"],
                    "entry_hash": entry["entry_hash"],
                }
            )
        return buf.getvalue()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._head_hash = GENESIS_HASH


audit_logger = AuditLogger()
