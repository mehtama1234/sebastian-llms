"""Deterministic Zero-Tax Microkernel guardrails for coding_agent_v2.

Implements:
- ToolOutputCapper: ingestion-side token cap (default 2,000 tokens) with
  workspace-confined spill-to-disk path pointer and exact byte/token stats.
- PayloadByteGovernor: tracks both tokens and raw/base64 payload bytes against a
  configurable request-size cap (default 30 MB) with deterministic blob/image
  downscaling metadata before an API payload cap crash.
- PolicyEnvelope: frozen monotonic constraint envelope (`offline_only`,
  `read_only`, `privacy_scope`, `forbidden_paths`, `allow_subagents`) with
  structural inheritance across subagent calls.
- ActionFirewall: non-compensatory idempotency-key guard for side-effectful /
  financial actions plus deterministic secret/token egress redaction.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import posixpath
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .models import Message, SessionScope, ToolSpec
from .patching import atomic_write_text, resolve_workspace_path
from .prompting import estimate_tokens

DEFAULT_MAX_PAYLOAD_BYTES: int = 30 * 1024 * 1024  # 30 MB
REDACTED_SECRET_MARKER: str = "[REDACTED:SECRET]"

DEFAULT_GUARDED_ACTIONS: frozenset[str] = frozenset(
    {
        "pay_invoice",
        "transfer_funds",
        "charge_card",
        "execute_payment",
        "submit_order",
        "wire_transfer",
        "refund_payment",
        "freight_payment",
        "delete_resource",
        "deploy_release",
    }
)


class PolicyViolationError(PermissionError):
    """Raised when an operation or subagent attempts to violate or loosen a PolicyEnvelope."""


# ---------------------------------------------------------------------------
# (a) ToolOutputCapper
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class CappedOutput:
    """Result of ingestion-side tool output capping."""

    text: str
    original_tokens: int
    capped_tokens: int
    original_bytes: int
    capped_bytes: int
    truncated: bool
    spilled_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_tokens": self.original_tokens,
            "capped_tokens": self.capped_tokens,
            "original_bytes": self.original_bytes,
            "capped_bytes": self.capped_bytes,
            "truncated": self.truncated,
            "spilled_path": self.spilled_path,
        }


def _safe_filename_component(raw: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip()).strip("._")
    if not cleaned:
        cleaned = "output"
    return cleaned[:max_len]


class ToolOutputCapper:
    """Caps large tool outputs to a bounded token budget with workspace-confined spill-to-disk."""

    def __init__(
        self,
        *,
        workspace_root: Path | None = None,
        max_tokens: int = 2000,
        spill_dir: str = ".harness/tool_outputs",
        head_ratio: float = 0.7,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not (0.1 <= head_ratio <= 0.9):
            raise ValueError("head_ratio must be in [0.1, 0.9]")
        self.workspace_root = workspace_root.resolve() if workspace_root is not None else None
        self.max_tokens = int(max_tokens)
        self.spill_dir = spill_dir.strip().strip("/") or ".harness/tool_outputs"
        self.head_ratio = float(head_ratio)

    def cap(
        self,
        raw_output: str,
        *,
        call_id: str = "output",
        tool_name: str = "tool",
    ) -> CappedOutput:
        original_bytes = len(raw_output.encode("utf-8", errors="replace"))
        original_tokens = estimate_tokens(raw_output)
        if original_tokens <= self.max_tokens:
            return CappedOutput(
                text=raw_output,
                original_tokens=original_tokens,
                capped_tokens=original_tokens,
                original_bytes=original_bytes,
                capped_bytes=original_bytes,
                truncated=False,
                spilled_path=None,
            )

        digest = hashlib.sha256(raw_output.encode("utf-8", errors="replace")).hexdigest()[:12]
        safe_tool = _safe_filename_component(tool_name, max_len=24)
        safe_id = _safe_filename_component(call_id, max_len=24)
        rel_spill_path: str | None = None

        if self.workspace_root is not None:
            candidate_rel = f"{self.spill_dir}/{safe_tool}_{safe_id}_{digest}.txt"
            target_path = resolve_workspace_path(self.workspace_root, candidate_rel)
            atomic_write_text(target_path, raw_output)
            rel_spill_path = target_path.relative_to(self.workspace_root).as_posix()

        pointer_suffix = (
            f"; full output saved to {rel_spill_path}"
            if rel_spill_path is not None
            else ""
        )
        # Reserve character budget for the pointer banner so final text fits within max_tokens.
        max_chars = self.max_tokens * 4
        banner_template = (
            f"\n...[output capped: {original_tokens} -> {{capped}} tokens "
            f"({original_bytes} bytes){pointer_suffix}]...\n"
        )
        probe_banner = banner_template.format(capped=self.max_tokens)
        preview_budget = max(0, max_chars - len(probe_banner))

        if preview_budget <= 16:
            # Tiny max_tokens budget: emit compact pointer notice only.
            capped_text = probe_banner.strip()
        else:
            head_chars = int(preview_budget * self.head_ratio)
            tail_chars = max(0, preview_budget - head_chars)
            head = raw_output[:head_chars]
            tail = raw_output[-tail_chars:] if tail_chars > 0 else ""
            provisional = f"{head}{probe_banner}{tail}"
            est = estimate_tokens(provisional)
            banner = banner_template.format(capped=est)
            capped_text = f"{head}{banner}{tail}"
            # Ensure we stay <= max_tokens if formatting added a few chars.
            while estimate_tokens(capped_text) > self.max_tokens and (len(head) > 0 or len(tail) > 0):
                overflow = (estimate_tokens(capped_text) - self.max_tokens) * 4 + 4
                trim_tail = min(len(tail), (overflow + 1) // 2)
                trim_head = min(len(head), overflow - trim_tail)
                if trim_head == 0 and trim_tail == 0:
                    break
                head = head[: len(head) - trim_head]
                tail = tail[trim_tail:]
                est = estimate_tokens(f"{head}{banner}{tail}")
                banner = banner_template.format(capped=est)
                capped_text = f"{head}{banner}{tail}"

        capped_tokens = estimate_tokens(capped_text)
        capped_bytes = len(capped_text.encode("utf-8", errors="replace"))
        return CappedOutput(
            text=capped_text,
            original_tokens=original_tokens,
            capped_tokens=capped_tokens,
            original_bytes=original_bytes,
            capped_bytes=capped_bytes,
            truncated=True,
            spilled_path=rel_spill_path,
        )


# ---------------------------------------------------------------------------
# (b) PayloadByteGovernor
# ---------------------------------------------------------------------------

_DATA_URI_BLOB_RE = re.compile(
    r"data:([a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+);base64,([A-Za-z0-9+/=\s]{64,})"
)
_RAW_BASE64_BLOB_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{1024,}={0,2})(?![A-Za-z0-9+/=])"
)


@dataclass(slots=True, frozen=True)
class DownscaleAction:
    """Record of a deterministic blob/message downscaling action applied before provider dispatch."""

    message_index: int
    media_type: str
    original_bytes: int
    downscaled_bytes: int
    strategy: str
    reason: str
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_index": self.message_index,
            "media_type": self.media_type,
            "original_bytes": self.original_bytes,
            "downscaled_bytes": self.downscaled_bytes,
            "strategy": self.strategy,
            "reason": self.reason,
            "sha256": self.sha256,
        }


@dataclass(slots=True)
class PayloadBudgetResult:
    """Accounting and downscaling result from PayloadByteGovernor."""

    total_bytes: int
    original_bytes: int
    total_tokens: int
    max_payload_bytes: int
    within_budget: bool
    downscaled_items: list[DownscaleAction] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "original_bytes": self.original_bytes,
            "total_tokens": self.total_tokens,
            "max_payload_bytes": self.max_payload_bytes,
            "within_budget": self.within_budget,
            "downscaled_count": len(self.downscaled_items),
            "downscaled_items": [item.to_dict() for item in self.downscaled_items],
        }


class PayloadByteGovernor:
    """Tracks BOTH tokens and raw/base64 payload bytes against configurable request caps."""

    def __init__(
        self,
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        max_context_tokens: int | None = None,
        inline_blob_threshold_bytes: int = 64 * 1024,
    ) -> None:
        if max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be positive")
        if max_context_tokens is not None and max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive when specified")
        if inline_blob_threshold_bytes <= 0:
            raise ValueError("inline_blob_threshold_bytes must be positive")
        self.max_payload_bytes = int(max_payload_bytes)
        self.max_context_tokens = max_context_tokens
        self.inline_blob_threshold_bytes = int(inline_blob_threshold_bytes)

    @staticmethod
    def measure_request_bytes(
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
    ) -> int:
        envelope = {
            "system": system_prompt,
            "tools": [spec.to_schema_dict() for spec in tools],
            "messages": [msg.to_dict() for msg in messages],
        }
        serialized = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
        return len(serialized.encode("utf-8", errors="replace"))

    @staticmethod
    def estimate_request_tokens(
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
    ) -> int:
        total = estimate_tokens(system_prompt)
        if tools:
            tools_json = json.dumps(
                [spec.to_schema_dict() for spec in tools],
                sort_keys=True,
                separators=(",", ":"),
            )
            total += estimate_tokens(tools_json)
        for msg in messages:
            total += estimate_tokens(msg.content)
            for tc in msg.tool_calls:
                total += estimate_tokens(tc.name)
                total += estimate_tokens(json.dumps(tc.arguments, sort_keys=True, separators=(",", ":")))
        return total

    def enforce(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
    ) -> PayloadBudgetResult:
        cloned: list[Message] = [
            Message(
                role=m.role,
                content=m.content,
                tool_calls=list(m.tool_calls),
                tool_call_id=m.tool_call_id,
                tool_name=m.tool_name,
            )
            for m in messages
        ]
        original_bytes = self.measure_request_bytes(
            system_prompt=system_prompt,
            messages=cloned,
            tools=tools,
        )
        over_cap = original_bytes > self.max_payload_bytes
        downscaled_items: list[DownscaleAction] = []

        # Pass 1: Deterministically downscale data: URI base64 blobs and raw base64 payloads.
        for idx, msg in enumerate(cloned):
            content = msg.content
            if not content:
                continue

            def _replace_data_uri(match: re.Match[str]) -> str:
                media_type = match.group(1)
                raw_match = match.group(0)
                orig_len = len(raw_match.encode("utf-8", errors="replace"))
                if not over_cap and orig_len < self.inline_blob_threshold_bytes:
                    return raw_match
                digest = hashlib.sha256(raw_match.encode("utf-8", errors="replace")).hexdigest()
                strategy = "image_downscale_metadata" if media_type.startswith("image/") else "binary_blob_downscale_metadata"
                stub = (
                    f"[downscaled_blob media_type={media_type} "
                    f"original_bytes={orig_len} sha256={digest[:16]} strategy={strategy}]"
                )
                stub_bytes = len(stub.encode("utf-8"))
                downscaled_items.append(
                    DownscaleAction(
                        message_index=idx,
                        media_type=media_type,
                        original_bytes=orig_len,
                        downscaled_bytes=stub_bytes,
                        strategy=strategy,
                        reason=(
                            "payload_exceeds_max_payload_bytes"
                            if over_cap
                            else "inline_blob_exceeds_threshold"
                        ),
                        sha256=digest[:16],
                    )
                )
                return stub

            content = _DATA_URI_BLOB_RE.sub(_replace_data_uri, content)

            def _replace_raw_b64(match: re.Match[str]) -> str:
                blob = match.group(1)
                orig_len = len(blob.encode("utf-8", errors="replace"))
                if not over_cap and orig_len < self.inline_blob_threshold_bytes:
                    return blob
                digest = hashlib.sha256(blob.encode("utf-8", errors="replace")).hexdigest()
                strategy = "raw_base64_blob_downscale"
                stub = (
                    f"[downscaled_blob media_type=application/octet-stream "
                    f"original_bytes={orig_len} sha256={digest[:16]} strategy={strategy}]"
                )
                stub_bytes = len(stub.encode("utf-8"))
                downscaled_items.append(
                    DownscaleAction(
                        message_index=idx,
                        media_type="application/octet-stream",
                        original_bytes=orig_len,
                        downscaled_bytes=stub_bytes,
                        strategy=strategy,
                        reason=(
                            "payload_exceeds_max_payload_bytes"
                            if over_cap
                            else "inline_blob_exceeds_threshold"
                        ),
                        sha256=digest[:16],
                    )
                )
                return stub

            content = _RAW_BASE64_BLOB_RE.sub(_replace_raw_b64, content)
            msg.content = content

        current_bytes = self.measure_request_bytes(
            system_prompt=system_prompt,
            messages=cloned,
            tools=tools,
        )

        # Pass 2: If still above max_payload_bytes, deterministically trim largest message bodies
        # by actual UTF-8 byte budget (so multi-byte Unicode / emoji / CJK payloads strictly converge).
        if current_bytes > self.max_payload_bytes:
            # Sort non-system message indices by descending content UTF-8 byte size.
            ranked = sorted(
                (
                    i
                    for i, m in enumerate(cloned)
                    if m.role != "system"
                    and len(m.content.encode("utf-8", errors="replace")) > 256
                ),
                key=lambda i: len(cloned[i].content.encode("utf-8", errors="replace")),
                reverse=True,
            )
            for idx in ranked:
                if current_bytes <= self.max_payload_bytes:
                    break
                msg = cloned[idx]
                raw_bytes = msg.content.encode("utf-8", errors="replace")
                orig_len = len(raw_bytes)
                excess = current_bytes - self.max_payload_bytes
                target_len = max(128, orig_len - excess - 128)
                if target_len >= orig_len:
                    continue
                digest = hashlib.sha256(raw_bytes).hexdigest()
                stub_banner = (
                    f"\n...[downscaled_message original_bytes={orig_len} "
                    f"target_bytes={target_len} sha256={digest[:16]}]...\n"
                )
                banner_bytes = len(stub_banner.encode("utf-8"))
                keep_bytes = max(0, target_len - banner_bytes)

                def _slice_utf8_head_tail(budget: int) -> str:
                    if budget <= 0:
                        return stub_banner.strip()
                    head_budget = budget // 2
                    tail_budget = budget - head_budget
                    head = raw_bytes[:head_budget].decode("utf-8", errors="ignore")
                    tail = (
                        raw_bytes[-tail_budget:].decode("utf-8", errors="ignore")
                        if tail_budget > 0
                        else ""
                    )
                    return head + stub_banner + tail

                trimmed = _slice_utf8_head_tail(keep_bytes)
                msg.content = trimmed
                current_bytes = self.measure_request_bytes(
                    system_prompt=system_prompt,
                    messages=cloned,
                    tools=tools,
                )
                # Tighten if JSON escaping (e.g. quotes/newlines) leaves payload slightly above cap.
                for _ in range(6):
                    if current_bytes <= self.max_payload_bytes or keep_bytes <= 0:
                        break
                    over = current_bytes - self.max_payload_bytes
                    keep_bytes = max(0, keep_bytes - over - 32)
                    trimmed = _slice_utf8_head_tail(keep_bytes)
                    msg.content = trimmed
                    current_bytes = self.measure_request_bytes(
                        system_prompt=system_prompt,
                        messages=cloned,
                        tools=tools,
                    )
                trimmed_bytes = len(trimmed.encode("utf-8", errors="replace"))
                downscaled_items.append(
                    DownscaleAction(
                        message_index=idx,
                        media_type="text/plain",
                        original_bytes=orig_len,
                        downscaled_bytes=trimmed_bytes,
                        strategy="oversized_message_trim",
                        reason="payload_exceeds_max_payload_bytes",
                        sha256=digest[:16],
                    )
                )

        total_tokens = self.estimate_request_tokens(
            system_prompt=system_prompt,
            messages=cloned,
            tools=tools,
        )
        within_budget = current_bytes <= self.max_payload_bytes and (
            self.max_context_tokens is None or total_tokens <= self.max_context_tokens
        )
        return PayloadBudgetResult(
            total_bytes=current_bytes,
            original_bytes=original_bytes,
            total_tokens=total_tokens,
            max_payload_bytes=self.max_payload_bytes,
            within_budget=within_budget,
            downscaled_items=downscaled_items,
            messages=cloned,
        )


# ---------------------------------------------------------------------------
# (d) PolicyEnvelope (Mandatory Monotonic Constraint Inheritance)
# ---------------------------------------------------------------------------

_NETWORK_COMMAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("curl", re.compile(r"\bcurl\b")),
    ("wget", re.compile(r"\bwget\b")),
    ("ssh_scp", re.compile(r"\b(ssh|scp|sftp)\b")),
    ("netcat", re.compile(r"\b(nc|ncat|netcat|telnet)\b")),
    ("dns_ping", re.compile(r"\b(dig|nslookup|ping)\b")),
    ("pkg_install", re.compile(r"\b(pip3?|uv\s+pip)\s+install\b|\b(npm|yarn|pnpm)\s+(install|add)\b")),
    ("git_remote", re.compile(r"\bgit\s+(clone|fetch|pull|push)\b")),
    ("url_scheme", re.compile(r"\b(https?|ftp)://")),
    (
        "python_network",
        re.compile(r"\b(urllib\.request|http\.client|requests\.(get|post|put|delete|head)|socket\.create_connection)\b"),
    ),
)


def check_network_command(command: str) -> str | None:
    """Return a non-empty reason if `command` attempts network access, else None."""
    stripped = command.strip()
    if not stripped:
        return None
    for label, pattern in _NETWORK_COMMAND_PATTERNS:
        if pattern.search(stripped):
            return f"offline_policy_network_blocked:{label}"
    return None


def _normalize_policy_path(raw: str) -> str:
    norm = raw.strip().replace("\\", "/")
    if not norm:
        return ""
    norm = posixpath.normpath(norm)
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.strip("/")
    if norm == ".":
        return ""
    return norm


def _normalize_forbidden_paths(paths: Sequence[str]) -> tuple[str, ...]:
    cleaned: set[str] = set()
    for raw in paths:
        if not isinstance(raw, str):
            continue
        norm = _normalize_policy_path(raw)
        if norm:
            cleaned.add(norm)
    return tuple(sorted(cleaned))


@dataclass(frozen=True, slots=True)
class PolicyEnvelope:
    """Immutable policy envelope with monotonic constraint inheritance across subagents.

    Single-agent execution (`allow_subagents=False`) is the strict default unless
    explicitly opted in.
    """

    offline_only: bool = False
    read_only: bool = False
    privacy_scope: SessionScope = "main"
    forbidden_paths: tuple[str, ...] = ()
    allow_subagents: bool = False
    envelope_id: str = field(default_factory=lambda: f"pol-{uuid.uuid4().hex[:8]}")
    parent_envelope_id: str | None = None

    def __post_init__(self) -> None:
        if self.privacy_scope not in ("main", "group"):
            raise ValueError(
                f"Invalid privacy_scope {self.privacy_scope!r}; expected 'main' or 'group'."
            )
        object.__setattr__(
            self,
            "forbidden_paths",
            _normalize_forbidden_paths(self.forbidden_paths),
        )

    def inherit(
        self,
        *,
        offline_only: bool | None = None,
        read_only: bool | None = None,
        privacy_scope: SessionScope | None = None,
        forbidden_paths: Sequence[str] = (),
        allow_subagents: bool | None = None,
        strict: bool = True,
    ) -> PolicyEnvelope:
        """Create a child PolicyEnvelope that monotonically narrows parent constraints.

        When `strict=True` (default), attempting to loosen any parent constraint
        raises `PolicyViolationError`.
        """
        if privacy_scope is not None and privacy_scope not in ("main", "group"):
            raise ValueError(
                f"Invalid privacy_scope {privacy_scope!r}; expected 'main' or 'group'."
            )

        if strict:
            if self.offline_only and offline_only is False:
                raise PolicyViolationError(
                    "Cannot loosen parent PolicyEnvelope: offline_only=True is immutable."
                )
            if self.read_only and read_only is False:
                raise PolicyViolationError(
                    "Cannot loosen parent PolicyEnvelope: read_only=True is immutable."
                )
            if self.privacy_scope == "group" and privacy_scope == "main":
                raise PolicyViolationError(
                    "Cannot loosen parent PolicyEnvelope: privacy_scope='group' cannot widen to 'main'."
                )
            if not self.allow_subagents and allow_subagents is True:
                raise PolicyViolationError(
                    "Cannot loosen parent PolicyEnvelope: allow_subagents=False cannot be enabled by child."
                )

        next_offline = self.offline_only or bool(offline_only)
        next_read_only = self.read_only or bool(read_only)
        next_scope: SessionScope = (
            "group"
            if self.privacy_scope == "group"
            else (privacy_scope if privacy_scope is not None else "main")
        )
        next_forbidden = tuple(
            sorted(set(self.forbidden_paths) | set(_normalize_forbidden_paths(forbidden_paths)))
        )
        next_subagents = self.allow_subagents and (
            True if allow_subagents is None else bool(allow_subagents)
        )

        return PolicyEnvelope(
            offline_only=next_offline,
            read_only=next_read_only,
            privacy_scope=next_scope,
            forbidden_paths=next_forbidden,
            allow_subagents=next_subagents,
            parent_envelope_id=self.envelope_id,
        )

    def validate_child(self, child: PolicyEnvelope) -> None:
        """Verify that `child` does not loosen any constraint of `self`, else raise PolicyViolationError."""
        if self.offline_only and not child.offline_only:
            raise PolicyViolationError("Child envelope dropped offline_only=True.")
        if self.read_only and not child.read_only:
            raise PolicyViolationError("Child envelope dropped read_only=True.")
        if self.privacy_scope == "group" and child.privacy_scope != "group":
            raise PolicyViolationError("Child envelope widened privacy_scope from 'group' to 'main'.")
        if not self.allow_subagents and child.allow_subagents:
            raise PolicyViolationError("Child envelope enabled allow_subagents when parent forbade it.")
        missing_forbidden = set(self.forbidden_paths) - set(child.forbidden_paths)
        if missing_forbidden:
            raise PolicyViolationError(
                f"Child envelope dropped forbidden_paths: {sorted(missing_forbidden)}"
            )

    def is_path_forbidden(self, rel_path: str) -> str | None:
        """Return matching forbidden pattern if `rel_path` is disallowed, else None."""
        if not self.forbidden_paths:
            return None
        norm = _normalize_policy_path(rel_path)
        if not norm:
            return None
        parts = norm.split("/")
        for pat in self.forbidden_paths:
            if norm == pat or norm.startswith(f"{pat}/"):
                return pat
            if fnmatch.fnmatch(norm, pat) or any(fnmatch.fnmatch(part, pat) for part in parts):
                return pat
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "envelope_id": self.envelope_id,
            "parent_envelope_id": self.parent_envelope_id,
            "offline_only": self.offline_only,
            "read_only": self.read_only,
            "privacy_scope": self.privacy_scope,
            "forbidden_paths": list(self.forbidden_paths),
            "allow_subagents": self.allow_subagents,
        }


# ---------------------------------------------------------------------------
# (e) ActionFirewall (Idempotency Guard + Secret Egress Redaction)
# ---------------------------------------------------------------------------

_SECRET_FULL_REPLACE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # PEM private keys (multiline)
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
    ),
    # OpenAI / Anthropic / generic sk- keys
    re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b"),
    # GitHub personal/OAuth/fine-grained tokens
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    # AWS Access Key IDs
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # Bearer tokens
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}\b"),
)

_SECRET_KV_ASSIGNMENT_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|PASSWORD|SECRET|TOKEN))\s*([=:])\s*(['\"]?)([^\s'\",;]{8,})\3"
)


def redact_egress(text: str) -> tuple[str, int]:
    """Deterministically redact secrets/tokens from egress text, returning (redacted, count)."""
    if not text:
        return text, 0

    redacted = text
    total_count = 0

    for pattern in _SECRET_FULL_REPLACE_PATTERNS:
        redacted, n = pattern.subn(REDACTED_SECRET_MARKER, redacted)
        total_count += n

    def _replace_kv(match: re.Match[str]) -> str:
        nonlocal total_count
        key = match.group(1)
        sep = match.group(2)
        quote = match.group(3)
        value = match.group(4)
        if value == REDACTED_SECRET_MARKER:
            return match.group(0)
        total_count += 1
        return f"{key}{sep}{quote}{REDACTED_SECRET_MARKER}{quote}"

    redacted = _SECRET_KV_ASSIGNMENT_RE.sub(_replace_kv, redacted)
    return redacted, total_count


@dataclass(slots=True, frozen=True)
class FirewallDecision:
    """Decision emitted by ActionFirewall for a guarded/idempotent action."""

    allowed: bool
    action_name: str
    idempotency_key: str | None
    reason: str | None = None
    duplicate_of: str | None = None
    redacted_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "action_name": self.action_name,
            "idempotency_key": self.idempotency_key,
            "reason": self.reason,
            "duplicate_of": self.duplicate_of,
            "redacted_count": self.redacted_count,
        }


class ActionFirewall:
    """Non-compensatory idempotency-key guard and secret/token egress redactor."""

    def __init__(
        self,
        *,
        guarded_actions: Iterable[str] | None = None,
        require_idempotency_for_guarded: bool = True,
    ) -> None:
        self._guarded_actions: set[str] = set(DEFAULT_GUARDED_ACTIONS)
        if guarded_actions is not None:
            self._guarded_actions.update(
                name.strip() for name in guarded_actions if isinstance(name, str) and name.strip()
            )
        self.require_idempotency_for_guarded = bool(require_idempotency_for_guarded)
        self._committed_keys: dict[tuple[str, str], dict[str, Any]] = {}
        self.blocked_count: int = 0
        self.redaction_count: int = 0

    @property
    def guarded_actions(self) -> frozenset[str]:
        return frozenset(self._guarded_actions)

    def add_guarded_action(self, action_name: str) -> None:
        cleaned = action_name.strip()
        if not cleaned:
            raise ValueError("action_name must be non-empty")
        self._guarded_actions.add(cleaned)

    def is_guarded_action(self, action_name: str) -> bool:
        return action_name in self._guarded_actions

    def has_committed(self, action_name: str, idempotency_key: str) -> bool:
        return (action_name, idempotency_key.strip()) in self._committed_keys

    def check_and_record_action(
        self,
        action_name: str,
        idempotency_key: str | None,
        *,
        payload: Mapping[str, Any] | None = None,
        force_guard: bool = False,
    ) -> FirewallDecision:
        """Enforce non-compensatory idempotency-key uniqueness for side-effectful actions."""
        guarded = force_guard or self.is_guarded_action(action_name)
        normalized_key = (
            idempotency_key.strip()
            if isinstance(idempotency_key, str) and idempotency_key.strip()
            else None
        )

        if guarded and self.require_idempotency_for_guarded and normalized_key is None:
            self.blocked_count += 1
            return FirewallDecision(
                allowed=False,
                action_name=action_name,
                idempotency_key=None,
                reason="missing_idempotency_key",
            )

        if normalized_key is not None:
            composite = (action_name, normalized_key)
            if composite in self._committed_keys:
                self.blocked_count += 1
                return FirewallDecision(
                    allowed=False,
                    action_name=action_name,
                    idempotency_key=normalized_key,
                    reason="duplicate_idempotency_key",
                    duplicate_of=f"{action_name}:{normalized_key}",
                )
            payload_digest = hashlib.sha256(
                json.dumps(dict(payload or {}), sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()[:16]
            self._committed_keys[composite] = {
                "action_name": action_name,
                "idempotency_key": normalized_key,
                "payload_sha256": payload_digest,
            }

        return FirewallDecision(
            allowed=True,
            action_name=action_name,
            idempotency_key=normalized_key,
        )

    def snapshot_committed_keys(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Return a detached copy of all monotonically committed idempotency keys."""
        return {
            (action_name, key): dict(meta)
            for (action_name, key), meta in self._committed_keys.items()
        }

    def preserve_committed_keys(
        self,
        entries: Mapping[tuple[str, str], Mapping[str, Any]],
    ) -> int:
        """Monotonically union committed idempotency keys; never removes existing keys.

        Returns the total number of committed keys retained after the union.
        """
        for composite, meta in entries.items():
            if composite not in self._committed_keys:
                action_name, key = composite
                self._committed_keys[composite] = {
                    "action_name": str(meta.get("action_name", action_name)),
                    "idempotency_key": str(meta.get("idempotency_key", key)),
                    "payload_sha256": str(meta.get("payload_sha256", "")),
                }
        return len(self._committed_keys)

    def redact_egress(self, text: str) -> tuple[str, int]:
        """Redact secrets/tokens from egress text and accumulate redaction count."""
        redacted, count = redact_egress(text)
        self.redaction_count += count
        return redacted, count
