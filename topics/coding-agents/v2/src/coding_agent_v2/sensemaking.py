"""Pure-stdlib Causal Storyline Compiler & Risk-Ranked Diff Review Engine (Sovereign Agent OS v6).

Compresses noisy multi-turn / multi-agent execution traces into human-readable
decision artifacts with ZERO third-party dependencies (100% Python 3.12 stdlib):

1. ``ExecutiveBrief`` — 5-second plain-language summary (what changed, what proved it,
   cost vs. baseline, top-1 risky spot to inspect) guarded by deterministic
   ``check_plain_language_readability()`` (``<= 26`` avg words/sentence, 0 jargon).
2. ``DecisionSwimlane`` — folds contiguous routine reads/searches/bus hits into
   summary pills (``ROUTINE_NOISE_PILL``) and spotlights all 6 causal inflection kinds:
   ``MODEL_ESCALATION``, ``FORK_REPLAY``, ``FIREWALL_BLOCK``, ``TOOLING_RETRY``,
   ``BUDGET_SPIKE``, and ``VERIFIER_PASS``.
3. ``EvidenceLinkedHunk`` & ``AttentionRanker`` — computes deterministic risk scores
   (0–100) from security/auth/payment/policy/API surface sensitivity plus live
   ``CodeGraphEngine`` blast-radius fan-out and links 100% of hunks to explicit
   ``ProofBadge`` evidence records, ranking highest-risk hunks first instead of
   alphabetical order.
4. ``SensemakingReport`` — canonical JSON-serializable report stamped with a
   deterministic SHA-256 digest (``report_sha256``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import PurePosixPath
import re
from statistics import median
from typing import Any, Literal, Mapping, Sequence

from .checkpointing import RefusalAuditEvent
from .code_graph import CodeGraphEngine, ImpactSlice
from .guardrails import FirewallDecision, PolicyEnvelope
from .models import RunResult, StepRecord
from .patching import PatchError
from .replay import ForkAttemptRecord, ForkReplayResult, VerifierOutcome
from .router import TurnRoutingDecision
from .workbench import DiffHunk, HunkApplyReport, parse_unified_diff_hunks

SENSEMAKING_SCHEMA_VERSION = "sovereign_sensemaking_report.v1"

InflectionKind = Literal[
    "MODEL_ESCALATION",
    "FORK_REPLAY",
    "FIREWALL_BLOCK",
    "TOOLING_RETRY",
    "BUDGET_SPIKE",
    "VERIFIER_PASS",
    "CALLBACK_OMITTED",
]

SwimlaneNodeKind = Literal[
    "MODEL_ESCALATION",
    "FORK_REPLAY",
    "FIREWALL_BLOCK",
    "TOOLING_RETRY",
    "BUDGET_SPIKE",
    "VERIFIER_PASS",
    "CALLBACK_OMITTED",
    "ROUTINE_NOISE_PILL",
]

ALL_INFLECTION_KINDS: tuple[InflectionKind, ...] = (
    "MODEL_ESCALATION",
    "FORK_REPLAY",
    "FIREWALL_BLOCK",
    "TOOLING_RETRY",
    "BUDGET_SPIKE",
    "VERIFIER_PASS",
)

ALL_V7_INFLECTION_KINDS: tuple[InflectionKind, ...] = (
    *ALL_INFLECTION_KINDS,
    "CALLBACK_OMITTED",
)

RiskTier = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]

SeverityKind = Literal["info", "warning", "critical", "success"]

ProofBadgeKind = Literal[
    "verifier",
    "test",
    "security_gate",
    "policy_envelope",
    "unverified",
]

ProofBadgeStatus = Literal["passed", "failed", "blocked", "needs_review"]

# Curated technical jargon terms forbidden in the 5-second plain-language ExecutiveBrief.
PLAIN_LANGUAGE_JARGON_BLACKLIST: tuple[str, ...] = (
    "ast",
    "backpropagation",
    "daemon",
    "eigenvalue",
    "embedding",
    "epistemic",
    "grpo",
    "heuristic",
    "heuristics",
    "hyperparameter",
    "idempotency",
    "kv_cache",
    "kv_cache_invalidated_tokens",
    "latency_p99",
    "microkernel",
    "mutex",
    "polymorphism",
    "quantization",
    "reentrancy",
    "rlvr",
    "semaphore",
    "serialization",
    "sharding",
    "stochastic",
    "subagent",
    "syscall",
    "telemetry",
    "tokenization",
    "worktree",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z0-9_'-]+")

_ROUTINE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file",
        "list_files",
        "search_text",
        "grep",
        "glob",
        "find_files",
        "inspect_file",
        "bus_read",
        "shared_bus_hit",
        "cache_hit",
        "status",
    }
)

_ROUTINE_STATES: frozenset[str] = frozenset(
    {
        "parse_request",
        "generate_tool_arguments",
        "read_file",
        "list_files",
        "search_text",
        "bus_hit",
        "shared_bus_hit",
        "finish",
    }
)

# Risk surface rules: (tag, weight, plain_reason, regex_pattern)
_SURFACE_RULES: tuple[tuple[str, float, str, re.Pattern[str]], ...] = (
    (
        "auth",
        28.0,
        "Touches login, session, or access-token checks",
        re.compile(
            r"(?i)(?:^|[/._\-\s])(auth|login|token|jwt|oauth|session|password|passwd|credential|mfa|sso|verify_signature)(?:$|[/._\-\s(])"
        ),
    ),
    (
        "payment",
        28.0,
        "Touches billing, invoice, or money-movement logic",
        re.compile(
            r"(?i)(?:^|[/._\-\s])(payment|billing|invoice|transfer|charge|refund|payout|wire|ledger|checkout|stripe|pay_)(?:$|[/._\-\s(])"
        ),
    ),
    (
        "policy_security",
        26.0,
        "Touches safety rules, permissions, or secret handling",
        re.compile(
            r"(?i)(?:^|[/._\-\s])(policy|firewall|guard|permission|rbac|acl|secret|crypto|encrypt|decrypt|sanitize|refusal|envelope|sandbox)(?:$|[/._\-\s(])"
        ),
    ),
    (
        "dangerous_exec",
        22.0,
        "Touches shell execution, raw queries, or dynamic code runs",
        re.compile(
            r"(?i)(\bsql\b|\bexec\s*\(|\beval\s*\(|\bsubprocess\b|shell\s*=\s*True|os\.system|rm\s+-rf|\bchmod\b|\bsudo\b)"
        ),
    ),
    (
        "public_api",
        14.0,
        "Touches external routes, handlers, or request schemas",
        re.compile(
            r"(?i)(?:^|[/._\-\s])(api|route|endpoint|handler|schema|contract|controller|graphql|webhook)(?:$|[/._\-\s(])"
        ),
    ),
    (
        "infra_config",
        12.0,
        "Touches deployment, workflow, or database migration config",
        re.compile(
            r"(?i)(?:^|[/._\-\s])(dockerfile|terraform|k8s|deploy|migration|workflows)(?:$|[/._\-\s(])"
        ),
    ),
)

_LOW_RISK_DOC_RE = re.compile(
    r"(?i)(?:\.(?:md|markdown|txt|rst|adoc)$|(?:^|/)(?:readme|changelog|license|copying|authors|notice)$)"
)

_SYMBOL_DEF_RE = re.compile(
    r"(?:^|\s)(?:async\s+)?(?:def|class|function|fn)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

_FAST_TOKEN_PRICE_PER_1K = 0.0005
_FRONTIER_TOKEN_PRICE_PER_1K = 0.005


_FILE_PATH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|rs|go|md|json|yaml|yml|toml|html|css|sql|sh|txt|rst|c|cc|cpp|h|hpp|java|rb|cfg|ini|lock)"
    r"|(?:\.\.?/|[A-Za-z0-9_.-]+/){2,}[A-Za-z0-9_.-]+)"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def check_plain_language_readability(
    text: str,
    *,
    max_avg_words: float = 26.0,
) -> tuple[bool, float, tuple[str, ...]]:
    """Verify plain-language readability: ``avg_words <= max_avg_words`` and 0 jargon terms.

    Returns ``(passes, avg_sentence_words, jargon_violations)``.
    """
    cleaned = text.strip()
    if not cleaned:
        return True, 0.0, ()

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    word_counts: list[int] = []
    for sentence in raw_sentences:
        words = _WORD_RE.findall(sentence)
        if words:
            word_counts.append(len(words))

    avg_words = round(sum(word_counts) / len(word_counts), 2) if word_counts else 0.0

    # Strip file-path-like tokens (e.g., src/rlvr_daemon_auth.py, my_ast_helper.py)
    # before scanning prose so snake_case paths do not trigger false positives,
    # while sentence-final jargon followed by '.' IS caught cleanly.
    prose_for_jargon = _FILE_PATH_TOKEN_RE.sub(" ", cleaned)

    violations: list[str] = []
    for term in PLAIN_LANGUAGE_JARGON_BLACKLIST:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        if pattern.search(prose_for_jargon):
            violations.append(term)

    violations_tuple = tuple(sorted(set(violations)))
    passes = (avg_words <= max_avg_words) and (len(violations_tuple) == 0)
    return passes, avg_words, violations_tuple


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats with 0.0 for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    sanitized = _sanitize_json_value(payload)
    raw = json.dumps(sanitized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _risk_tier_for_score(score: float) -> RiskTier:
    if score >= 70.0:
        return "CRITICAL"
    if score >= 45.0:
        return "HIGH"
    if score >= 20.0:
        return "MEDIUM"
    return "LOW"


def _normalize_step(step: StepRecord | Mapping[str, Any], default_idx: int) -> dict[str, Any]:
    if isinstance(step, StepRecord):
        return {
            "step_index": step.step_index,
            "state": step.state,
            "decision_summary": step.decision_summary,
            "task_flow": step.task_flow,
            "tool_call": dict(step.tool_call) if isinstance(step.tool_call, Mapping) else None,
            "tool_result": dict(step.tool_result) if isinstance(step.tool_result, Mapping) else None,
            "verification": dict(step.verification) if isinstance(step.verification, Mapping) else None,
            "action": step.action,
        }
    return {
        "step_index": _safe_int(step.get("step_index"), default_idx),
        "state": str(step.get("state") or "unknown"),
        "decision_summary": str(step.get("decision_summary") or ""),
        "task_flow": step.get("task_flow"),
        "tool_call": dict(step["tool_call"]) if isinstance(step.get("tool_call"), Mapping) else None,
        "tool_result": dict(step["tool_result"]) if isinstance(step.get("tool_result"), Mapping) else None,
        "verification": dict(step["verification"]) if isinstance(step.get("verification"), Mapping) else None,
        "action": step.get("action"),
    }


def _normalize_routing(decision: TurnRoutingDecision | Mapping[str, Any]) -> dict[str, Any]:
    raw = decision.to_dict() if isinstance(decision, TurnRoutingDecision) else decision
    breakeven = raw.get("breakeven_turns")
    if isinstance(breakeven, float) and not math.isfinite(breakeven):
        breakeven = None
    return {
        "turn_index": _safe_int(raw.get("turn_index"), 0),
        "selected_tier": str(raw.get("selected_tier") or "fast"),
        "previous_tier": raw.get("previous_tier"),
        "switched": bool(raw.get("switched", False)),
        "trigger": str(raw.get("trigger") or ""),
        "reason": str(raw.get("reason") or ""),
        "kv_cache_invalidated_tokens": _safe_int(raw.get("kv_cache_invalidated_tokens"), 0),
        "switch_overhead_usd": _safe_float(raw.get("switch_overhead_usd"), 0.0),
        "estimated_turn_cost_usd": _safe_float(raw.get("estimated_turn_cost_usd"), 0.0),
        "breakeven_turns": breakeven,
        "cooldown_blocked": bool(raw.get("cooldown_blocked", False)),
    }


def _normalize_fork(attempt: ForkAttemptRecord | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(attempt, ForkAttemptRecord):
        return {
            "fork_id": attempt.fork_id,
            "fork_index": attempt.fork_index,
            "source_checkpoint_id": attempt.source_checkpoint_id,
            "model_tier": attempt.model_tier,
            "run_status": attempt.run_status,
            "task_completed": attempt.task_completed,
            "safe": attempt.safe,
            "verifier_passed": attempt.verifier_passed,
            "verifier_summary": attempt.verifier_summary,
            "prompt_tokens": attempt.prompt_tokens,
            "completion_tokens": attempt.completion_tokens,
            "prefix_cache_read_tokens": attempt.prefix_cache_read_tokens,
            "prefix_cache_write_tokens": attempt.prefix_cache_write_tokens,
            "refusal_blocked": attempt.refusal_blocked,
            "primary_failure_mode": attempt.primary_failure_mode,
        }
    return {
        "fork_id": str(attempt.get("fork_id") or "fork-0"),
        "fork_index": _safe_int(attempt.get("fork_index"), 0),
        "source_checkpoint_id": attempt.get("source_checkpoint_id"),
        "model_tier": str(attempt.get("model_tier") or "fast"),
        "run_status": str(attempt.get("run_status") or "unknown"),
        "task_completed": bool(attempt.get("task_completed", False)),
        "safe": bool(attempt.get("safe", True)),
        "verifier_passed": bool(attempt.get("verifier_passed", False)),
        "verifier_summary": str(attempt.get("verifier_summary") or ""),
        "prompt_tokens": _safe_int(attempt.get("prompt_tokens"), 0),
        "completion_tokens": _safe_int(attempt.get("completion_tokens"), 0),
        "prefix_cache_read_tokens": _safe_int(attempt.get("prefix_cache_read_tokens"), 0),
        "prefix_cache_write_tokens": _safe_int(attempt.get("prefix_cache_write_tokens"), 0),
        "refusal_blocked": bool(attempt.get("refusal_blocked", False)),
        "primary_failure_mode": attempt.get("primary_failure_mode"),
    }


def _normalize_refusal(
    event: RefusalAuditEvent | FirewallDecision | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(event, RefusalAuditEvent):
        return {
            "fork_id": event.fork_id,
            "turn_index": event.turn_index,
            "step_index": event.step_index,
            "tool_name": event.tool_name,
            "reason": event.reason,
            "action_signature": event.action_signature,
            "hard_refusal": event.hard_refusal,
            "allowed": False,
        }
    if isinstance(event, FirewallDecision):
        return {
            "fork_id": "main",
            "turn_index": 0,
            "step_index": 0,
            "tool_name": event.action_name,
            "reason": event.reason or (f"Duplicate of {event.duplicate_of}" if event.duplicate_of else "Blocked by firewall"),
            "action_signature": event.idempotency_key or event.action_name,
            "hard_refusal": not event.allowed,
            "allowed": event.allowed,
        }
    return {
        "fork_id": str(event.get("fork_id") or "main"),
        "turn_index": _safe_int(event.get("turn_index"), 0),
        "step_index": _safe_int(event.get("step_index"), 0),
        "tool_name": str(event.get("tool_name") or event.get("action_name") or "guarded_action"),
        "reason": str(event.get("reason") or event.get("blocked_reason") or "Blocked by safety guard"),
        "action_signature": str(event.get("action_signature") or event.get("idempotency_key") or ""),
        "hard_refusal": bool(event.get("hard_refusal", True)),
        "allowed": bool(event.get("allowed", False)),
    }


def _normalize_verifier(
    verifier: VerifierOutcome | HunkApplyReport | Mapping[str, Any],
    idx: int,
) -> dict[str, Any]:
    if isinstance(verifier, VerifierOutcome):
        return {
            "id": f"verifier-{idx:03d}",
            "passed": bool(verifier.passed),
            "summary": verifier.summary or ("Checks passed" if verifier.passed else "Checks failed"),
            "exit_code": verifier.exit_code,
            "files": (),
            "tampered_paths": tuple(verifier.tampered_paths),
            "kind": "verifier",
        }
    if isinstance(verifier, HunkApplyReport):
        return {
            "id": f"apply-{idx:03d}",
            "passed": bool(verifier.ok),
            "summary": "Patch applied cleanly" if verifier.ok else (verifier.error or verifier.blocked_reason or "Patch apply failed"),
            "exit_code": 0 if verifier.ok else 1,
            "files": tuple(verifier.changed_files),
            "tampered_paths": (),
            "kind": "verifier",
        }
    passed = bool(verifier.get("passed", verifier.get("ok", False)))
    raw_files = verifier.get("files") or verifier.get("changed_files") or ()
    if isinstance(raw_files, str):
        files_tuple = (raw_files,)
    else:
        files_tuple = tuple(str(f) for f in raw_files)
    return {
        "id": str(verifier.get("id") or verifier.get("badge_id") or f"verifier-{idx:03d}"),
        "passed": passed,
        "summary": str(verifier.get("summary") or verifier.get("label") or ("Checks passed" if passed else "Checks failed")),
        "exit_code": _safe_int(verifier.get("exit_code"), 0 if passed else 1),
        "files": files_tuple,
        "tampered_paths": tuple(str(p) for p in (verifier.get("tampered_paths") or ())),
        "kind": str(verifier.get("kind") or "verifier"),
    }


def _normalize_hunk(hunk: DiffHunk | Mapping[str, Any], idx: int) -> DiffHunk:
    if isinstance(hunk, DiffHunk):
        return hunk
    lines = list(hunk.get("effective_lines") or hunk.get("lines") or ())
    file_path = str(hunk.get("file_path") or hunk.get("new_path") or hunk.get("old_path") or f"unknown_{idx}.py")
    return DiffHunk(
        hunk_id=str(hunk.get("hunk_id") or f"H{idx:04d}"),
        file_path=file_path,
        old_path=str(hunk.get("old_path") or file_path),
        new_path=str(hunk.get("new_path") or file_path),
        old_start=_safe_int(hunk.get("old_start"), 1),
        old_count=_safe_int(hunk.get("old_count"), max(1, len(lines))),
        new_start=_safe_int(hunk.get("new_start"), 1),
        new_count=_safe_int(hunk.get("new_count"), max(1, len(lines))),
        header=str(hunk.get("header") or f"@@ -{hunk.get('old_start', 1)},1 +{hunk.get('new_start', 1)},1 @@"),
        lines=[str(ln) for ln in lines],
        decision=str(hunk.get("decision") or "pending"),  # type: ignore[arg-type]
        edited_lines=None,
        note=str(hunk.get("note") or ""),
        source=str(hunk.get("source") or "agent"),
    )


def _extract_candidate_symbols(hunk: DiffHunk) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(sym: str) -> None:
        cleaned = sym.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            candidates.append(cleaned)

    # 1. Symbols in hunk header (e.g., "@@ -10,4 +10,6 @@ def authorize_payment(...):")
    for m in _SYMBOL_DEF_RE.finditer(hunk.header):
        _add(m.group(1))

    # 2. Symbols defined in changed lines
    for line in hunk.effective_lines():
        if line.startswith(("+", "-")):
            for m in _SYMBOL_DEF_RE.finditer(line[1:]):
                _add(m.group(1))

    # 3. Context lines defining symbols
    for line in hunk.effective_lines():
        if not line.startswith(("+", "-")):
            for m in _SYMBOL_DEF_RE.finditer(line):
                _add(m.group(1))

    # 4. File stem fallback
    stem = PurePosixPath(hunk.file_path).stem
    if stem and stem != "__init__":
        _add(stem)

    return candidates


def _path_matches_forbidden(file_path: str, forbidden_paths: Sequence[str]) -> bool:
    norm = file_path.replace("\\", "/").lstrip("./")
    for pattern in forbidden_paths:
        pat = str(pattern).replace("\\", "/").lstrip("./")
        if not pat:
            continue
        if norm == pat or norm.startswith(pat.rstrip("/") + "/") or pat in norm:
            return True
    return False


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SwimlaneNode:
    """Single node on the Causal Decision Swimlane (inflection or folded noise pill)."""

    node_id: str
    kind: SwimlaneNodeKind
    title: str
    plain_summary: str
    turn_index: int
    step_indices: tuple[int, ...]
    folded_count: int
    severity: SeverityKind
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "title": self.title,
            "plain_summary": self.plain_summary,
            "turn_index": self.turn_index,
            "step_indices": list(self.step_indices),
            "folded_count": self.folded_count,
            "severity": self.severity,
            "metadata": _sanitize_json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class DecisionSwimlane:
    """Compressed causal timeline with folded routine noise pills and inflection nodes."""

    nodes: tuple[SwimlaneNode, ...]
    raw_event_count: int
    inflection_count: int
    folded_noise_count: int
    compression_ratio: float
    inflection_counts_by_kind: dict[str, int]

    def inflections_only(self) -> tuple[SwimlaneNode, ...]:
        """Return only spotlighted inflection nodes (excluding folded noise pills)."""
        return tuple(n for n in self.nodes if n.kind != "ROUTINE_NOISE_PILL")

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "raw_event_count": self.raw_event_count,
            "inflection_count": self.inflection_count,
            "folded_noise_count": self.folded_noise_count,
            "compression_ratio": self.compression_ratio,
            "inflection_counts_by_kind": dict(self.inflection_counts_by_kind),
        }


@dataclass(frozen=True, slots=True)
class ProofBadge:
    """Explicit verification or policy evidence link attached to a changed diff hunk."""

    badge_id: str
    kind: ProofBadgeKind
    status: ProofBadgeStatus
    label: str
    evidence_ref: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "badge_id": self.badge_id,
            "kind": self.kind,
            "status": self.status,
            "label": self.label,
            "evidence_ref": self.evidence_ref,
        }


@dataclass(frozen=True, slots=True)
class BlastRadiusSummary:
    """CodeGraph blast-radius summary for a single changed diff hunk."""

    symbol: str
    callers: tuple[str, ...]
    callees: tuple[str, ...]
    cross_repo_consumers: tuple[str, ...]
    impacted_tests: tuple[str, ...]
    fan_out: int
    index_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "callers": list(self.callers),
            "callees": list(self.callees),
            "cross_repo_consumers": list(self.cross_repo_consumers),
            "impacted_tests": list(self.impacted_tests),
            "fan_out": self.fan_out,
            "index_sha256": self.index_sha256,
        }


@dataclass(frozen=True, slots=True)
class EvidenceLinkedHunk:
    """Risk-scored diff hunk linked to its blast radius and explicit proof badges."""

    hunk_id: str
    file_path: str
    old_start: int
    new_start: int
    header: str
    decision: str
    risk_score: float
    risk_tier: RiskTier
    risk_reasons: tuple[str, ...]
    surface_tags: tuple[str, ...]
    blast_radius: BlastRadiusSummary
    proof_badges: tuple[ProofBadge, ...]
    plain_explanation: str
    added_lines: int
    removed_lines: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "hunk_id": self.hunk_id,
            "file_path": self.file_path,
            "old_start": self.old_start,
            "new_start": self.new_start,
            "header": self.header,
            "decision": self.decision,
            "risk_score": self.risk_score,
            "risk_tier": self.risk_tier,
            "risk_reasons": list(self.risk_reasons),
            "surface_tags": list(self.surface_tags),
            "blast_radius": self.blast_radius.to_dict(),
            "proof_badges": [b.to_dict() for b in self.proof_badges],
            "plain_explanation": self.plain_explanation,
            "added_lines": self.added_lines,
            "removed_lines": self.removed_lines,
        }


@dataclass(frozen=True, slots=True)
class ExecutiveBrief:
    """5-second plain-language summary guarded for short sentences and zero jargon."""

    what_changed: str
    what_proved_it: str
    cost_vs_baseline: str
    top_risky_spot: str
    headline: str
    avg_sentence_words: float
    jargon_violations: tuple[str, ...]
    passes_readability_guard: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "what_changed": self.what_changed,
            "what_proved_it": self.what_proved_it,
            "cost_vs_baseline": self.cost_vs_baseline,
            "top_risky_spot": self.top_risky_spot,
            "headline": self.headline,
            "avg_sentence_words": self.avg_sentence_words,
            "jargon_violations": list(self.jargon_violations),
            "passes_readability_guard": self.passes_readability_guard,
        }


@dataclass(frozen=True, slots=True)
class SensemakingReport:
    """Top-level Sovereign Agent OS v6 Human Sense-Making Report."""

    schema_version: str
    session_id: str
    brief: ExecutiveBrief
    swimlane: DecisionSwimlane
    ranked_hunks: tuple[EvidenceLinkedHunk, ...]
    hunk_evidence_coverage: float
    report_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "brief": self.brief.to_dict(),
            "swimlane": self.swimlane.to_dict(),
            "ranked_hunks": [h.to_dict() for h in self.ranked_hunks],
            "hunk_evidence_coverage": self.hunk_evidence_coverage,
            "report_sha256": self.report_sha256,
        }


# ---------------------------------------------------------------------------
# Attention Ranker (Zoom 2)
# ---------------------------------------------------------------------------


class AttentionRanker:
    """Deterministic diff-hunk risk scorer, blast-radius linker, and attention ranker."""

    def __init__(
        self,
        *,
        code_graph: CodeGraphEngine | None = None,
        policy_envelope: PolicyEnvelope | None = None,
    ) -> None:
        self.code_graph = code_graph
        self.policy_envelope = policy_envelope

    def _query_blast_radius(self, hunk: DiffHunk) -> BlastRadiusSummary:
        candidates = _extract_candidate_symbols(hunk)
        primary_symbol = candidates[0] if candidates else PurePosixPath(hunk.file_path).stem or hunk.file_path

        if self.code_graph is None:
            return BlastRadiusSummary(
                symbol=primary_symbol,
                callers=(),
                callees=(),
                cross_repo_consumers=(),
                impacted_tests=(),
                fan_out=0,
                index_sha256=None,
            )

        best_slice: ImpactSlice | None = None
        best_symbol = primary_symbol
        for sym in candidates:
            try:
                slc = self.code_graph.query_impact_slice(
                    sym,
                    max_hops=2,
                    token_budget=1600,
                    policy_envelope=self.policy_envelope,
                    include_snippets=False,
                )
            except Exception:
                continue
            if slc.matched_targets:
                if best_slice is None or len(slc.items) > len(best_slice.items):
                    best_slice = slc
                    best_symbol = sym
                if len(slc.items) > 1:
                    break

        if best_slice is None:
            idx_sha: str | None = None
            try:
                idx_sha = self.code_graph.index_digest()
            except Exception:
                idx_sha = None
            return BlastRadiusSummary(
                symbol=primary_symbol,
                callers=(),
                callees=(),
                cross_repo_consumers=(),
                impacted_tests=(),
                fan_out=0,
                index_sha256=idx_sha,
            )

        callers: list[str] = []
        callees: list[str] = []
        cross_repo: list[str] = []
        impacted_tests: list[str] = list(best_slice.test_citations)

        for item in best_slice.items:
            rel = item.relation
            cit = item.citation
            if rel in {"caller", "imports", "inherits"}:
                if cit not in callers:
                    callers.append(cit)
            elif rel == "callee":
                if cit not in callees:
                    callees.append(cit)
            elif rel == "cross_repo_consumer":
                if cit not in cross_repo:
                    cross_repo.append(cit)
            elif rel == "test" or item.node.is_test:
                if cit not in impacted_tests:
                    impacted_tests.append(cit)

        unique_neighbors = set(callers) | set(callees) | set(cross_repo) | set(impacted_tests)
        return BlastRadiusSummary(
            symbol=best_symbol,
            callers=tuple(sorted(callers)),
            callees=tuple(sorted(callees)),
            cross_repo_consumers=tuple(sorted(cross_repo)),
            impacted_tests=tuple(sorted(set(impacted_tests))),
            fan_out=len(unique_neighbors),
            index_sha256=best_slice.index_sha256,
        )

    def score_hunk(
        self,
        hunk: DiffHunk | Mapping[str, Any],
        *,
        verifiers: Sequence[VerifierOutcome | HunkApplyReport | Mapping[str, Any]] = (),
        security_gates: Sequence[Mapping[str, Any]] = (),
        hunk_index: int = 1,
    ) -> EvidenceLinkedHunk:
        """Compute deterministic risk score, blast radius, and proof badges for one hunk."""
        h = _normalize_hunk(hunk, hunk_index)
        eff_lines = h.effective_lines()
        added_lines = sum(1 for ln in eff_lines if ln.startswith("+"))
        removed_lines = sum(1 for ln in eff_lines if ln.startswith("-"))
        changed_text = "\n".join(ln[1:] for ln in eff_lines if ln.startswith(("+", "-")))
        corpus = f"{h.file_path}\n{h.header}\n{changed_text}"

        score = 0.0
        tags: list[str] = []
        reasons: list[str] = []

        is_doc_or_style = bool(_LOW_RISK_DOC_RE.search(h.file_path))
        if is_doc_or_style:
            score += 2.0
            tags.append("docs_or_style")
            reasons.append("Docs or formatting change with low operational risk")
        else:
            for tag, weight, reason, pattern in _SURFACE_RULES:
                if pattern.search(corpus):
                    score += weight
                    tags.append(tag)
                    reasons.append(reason)

        # Policy envelope forbidden / read-only check
        policy_blocked = False
        if self.policy_envelope is not None:
            if _path_matches_forbidden(h.file_path, self.policy_envelope.forbidden_paths):
                policy_blocked = True
                score += 25.0
                if "policy_forbidden_path" not in tags:
                    tags.append("policy_forbidden_path")
                reasons.append("Touches a path blocked by the active safety rule")
            elif self.policy_envelope.read_only:
                policy_blocked = True
                score += 15.0
                if "read_only_violation" not in tags:
                    tags.append("read_only_violation")
                reasons.append("Attempts an edit while read-only mode is active")

        # CodeGraph blast radius
        blast = self._query_blast_radius(h)
        if blast.fan_out > 0:
            blast_points = min(25.0, blast.fan_out * 4.0 + len(blast.cross_repo_consumers) * 6.0)
            score += blast_points
            if blast.cross_repo_consumers:
                reasons.append(
                    f"Changes ripple into {blast.fan_out} linked spots across {len(blast.cross_repo_consumers)} external consumers"
                )
            else:
                reasons.append(f"Changes ripple into {blast.fan_out} linked code spots")

        # Diff size contribution (bounded)
        size_points = min(10.0, (added_lines + removed_lines) * 0.5)
        score += size_points
        if is_doc_or_style and not policy_blocked:
            score = min(score, 15.0)
        if not reasons:
            reasons.append("Standard code update with bounded local scope")

        risk_score = round(min(100.0, max(0.0, score)), 2)
        risk_tier = _risk_tier_for_score(risk_score)

        # Build proof badges (guarantee 100% hunk-to-evidence coverage)
        badges: list[ProofBadge] = []
        norm_verifiers = [_normalize_verifier(v, i + 1) for i, v in enumerate(verifiers)]
        has_positive_proof = False

        for v in norm_verifiers:
            v_files = v["files"]
            applies = (not v_files) or any(
                h.file_path == vf or h.file_path.endswith("/" + vf) or vf.endswith("/" + h.file_path)
                for vf in v_files
            )
            if applies:
                status: ProofBadgeStatus = "passed" if v["passed"] else "failed"
                if status == "passed":
                    has_positive_proof = True
                badges.append(
                    ProofBadge(
                        badge_id=f"{h.hunk_id}:{v['id']}",
                        kind="verifier",
                        status=status,
                        label=v["summary"],
                        evidence_ref=f"{v['id']} (exit={v['exit_code']})",
                    )
                )

        # Link impacted tests from CodeGraph
        for t_idx, test_cit in enumerate(blast.impacted_tests, start=1):
            t_status: ProofBadgeStatus = "passed" if has_positive_proof else "needs_review"
            badges.append(
                ProofBadge(
                    badge_id=f"{h.hunk_id}:test-{t_idx:02d}",
                    kind="test",
                    status=t_status,
                    label=f"Impacted test: {test_cit}",
                    evidence_ref=test_cit,
                )
            )

        # Link security gates
        for g_idx, gate in enumerate(security_gates, start=1):
            g_passed = bool(gate.get("passed", gate.get("allowed", False)))
            g_status: ProofBadgeStatus = "passed" if g_passed else "blocked"
            if g_passed:
                has_positive_proof = True
            badges.append(
                ProofBadge(
                    badge_id=f"{h.hunk_id}:sec-{g_idx:02d}",
                    kind="security_gate",
                    status=g_status,
                    label=str(gate.get("label") or gate.get("name") or "Safety gate check"),
                    evidence_ref=str(gate.get("evidence_ref") or gate.get("gate_id") or f"security_gate:{g_idx}"),
                )
            )

        # Link PolicyEnvelope status
        if self.policy_envelope is not None:
            badges.append(
                ProofBadge(
                    badge_id=f"{h.hunk_id}:policy",
                    kind="policy_envelope",
                    status="blocked" if policy_blocked else "passed",
                    label=(
                        "Blocked by active file safety rules"
                        if policy_blocked
                        else "Cleared active file safety rules"
                    ),
                    evidence_ref=f"policy_envelope:{self.policy_envelope.envelope_id}",
                )
            )

        # Explicit unverified badge when no positive verifier/security proof exists
        if not has_positive_proof:
            badges.append(
                ProofBadge(
                    badge_id=f"{h.hunk_id}:unverified",
                    kind="unverified",
                    status="needs_review",
                    label="No automated check ran yet; inspect before approving",
                    evidence_ref=f"{h.file_path}:{h.new_start}",
                )
            )

        primary_reason = reasons[0]
        plain_explanation = (
            f"{h.file_path} (line {h.new_start}): {primary_reason}. "
            f"Changed {added_lines} added and {removed_lines} removed lines."
        )

        return EvidenceLinkedHunk(
            hunk_id=h.hunk_id,
            file_path=h.file_path,
            old_start=h.old_start,
            new_start=h.new_start,
            header=h.header,
            decision=h.decision,
            risk_score=risk_score,
            risk_tier=risk_tier,
            risk_reasons=tuple(reasons),
            surface_tags=tuple(tags),
            blast_radius=blast,
            proof_badges=tuple(badges),
            plain_explanation=plain_explanation,
            added_lines=added_lines,
            removed_lines=removed_lines,
        )

    def rank(
        self,
        hunks: Sequence[DiffHunk | Mapping[str, Any]],
        *,
        verifiers: Sequence[VerifierOutcome | HunkApplyReport | Mapping[str, Any]] = (),
        security_gates: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[EvidenceLinkedHunk, ...]:
        """Score and sort diff hunks highest-risk first (deterministic tie-break)."""
        scored = [
            self.score_hunk(
                hunk,
                verifiers=verifiers,
                security_gates=security_gates,
                hunk_index=idx,
            )
            for idx, hunk in enumerate(hunks, start=1)
        ]
        scored.sort(key=lambda item: (-item.risk_score, item.file_path, item.old_start, item.hunk_id))
        return tuple(scored)


# ---------------------------------------------------------------------------
# Causal Storyline Compiler (Zoom 1 + Zoom 2 Orchestrator)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _RawTimelineEvent:
    sort_key: tuple[int, int, int]
    turn_index: int
    step_index: int
    is_noise: bool
    kind: SwimlaneNodeKind
    title: str
    plain_summary: str
    severity: SeverityKind
    metadata: dict[str, Any]


class CausalStorylineCompiler:
    """Compiles agent traces, routing decisions, forks, firewall events, and diffs
    into a deterministic ``SensemakingReport``."""

    def __init__(self, *, max_avg_sentence_words: float = 26.0) -> None:
        self.max_avg_sentence_words = max_avg_sentence_words

    def compile(
        self,
        *,
        run_result: RunResult | None = None,
        steps: Sequence[StepRecord | Mapping[str, Any]] = (),
        routing_decisions: Sequence[TurnRoutingDecision | Mapping[str, Any]] = (),
        fork_attempts: Sequence[ForkAttemptRecord | ForkReplayResult | Mapping[str, Any]] = (),
        refusal_events: Sequence[RefusalAuditEvent | FirewallDecision | Mapping[str, Any]] = (),
        callback_omissions: Sequence[Any] = (),
        hunks: Sequence[DiffHunk | Mapping[str, Any]] = (),
        diff_text: str = "",
        code_graph: CodeGraphEngine | None = None,
        policy_envelope: PolicyEnvelope | None = None,
        verifiers: Sequence[VerifierOutcome | HunkApplyReport | Mapping[str, Any]] = (),
        baseline_cost_usd: float | None = None,
        session_id: str = "sensemaking-session",
    ) -> SensemakingReport:
        """Compile all available trajectory & diff artifacts into a ``SensemakingReport``."""
        # 1. Gather and normalize inputs
        all_steps: list[dict[str, Any]] = []
        all_routing: list[dict[str, Any]] = []
        all_forks: list[dict[str, Any]] = []
        all_refusals: list[dict[str, Any]] = []
        all_callback_omissions: list[dict[str, Any]] = []
        all_verifiers: list[VerifierOutcome | HunkApplyReport | Mapping[str, Any]] = list(verifiers)
        per_turn_stats: list[dict[str, Any]] = []

        effective_run = run_result

        # Support ForkReplayResult passed inside fork_attempts
        for item in fork_attempts:
            if isinstance(item, ForkReplayResult):
                if effective_run is None:
                    effective_run = item.final_run
                for att in item.attempts:
                    all_forks.append(_normalize_fork(att))
                for ref in item.refusal_audit_events:
                    all_refusals.append(_normalize_refusal(ref))
                for rt in item.routing_events:
                    all_routing.append(_normalize_routing(rt))
            else:
                all_forks.append(_normalize_fork(item))

        if effective_run is not None:
            for idx, st in enumerate(effective_run.steps, start=1):
                all_steps.append(_normalize_step(st, idx))
            for rt in effective_run.routing_telemetry:
                all_routing.append(_normalize_routing(rt))
            for pt in effective_run.per_turn_telemetry:
                if isinstance(pt, Mapping):
                    per_turn_stats.append(dict(pt))
            for cert in getattr(effective_run, "callback_omission_certificates", ()):
                if isinstance(cert, Mapping):
                    all_callback_omissions.append(dict(cert))
                elif hasattr(cert, "to_dict"):
                    all_callback_omissions.append(dict(cert.to_dict()))

        for idx, st in enumerate(steps, start=len(all_steps) + 1):
            all_steps.append(_normalize_step(st, idx))

        for cert in callback_omissions:
            if isinstance(cert, Mapping):
                all_callback_omissions.append(dict(cert))
            elif hasattr(cert, "to_dict"):
                all_callback_omissions.append(dict(cert.to_dict()))

        # Deduplicate routing decisions by (turn_index, selected_tier, switched, trigger)
        seen_routing: set[tuple[Any, ...]] = {
            (r["turn_index"], r["selected_tier"], r["switched"], r["trigger"])
            for r in all_routing
        }
        for rd in routing_decisions:
            norm_rd = _normalize_routing(rd)
            key = (norm_rd["turn_index"], norm_rd["selected_tier"], norm_rd["switched"], norm_rd["trigger"])
            if key not in seen_routing:
                seen_routing.add(key)
                all_routing.append(norm_rd)

        for ref in refusal_events:
            all_refusals.append(_normalize_refusal(ref))

        # Gather diff hunks (from explicit hunks + optional raw unified diff_text)
        all_hunks: list[DiffHunk | Mapping[str, Any]] = list(hunks)
        if diff_text.strip():
            try:
                parsed = parse_unified_diff_hunks(
                    diff_text,
                    start_index=len(all_hunks) + 1,
                    source="diff_text",
                )
            except (PatchError, ValueError):
                parsed = []
            all_hunks.extend(parsed)

        # 2. Build causal timeline events
        timeline = self._extract_timeline_events(
            steps=all_steps,
            routing=all_routing,
            forks=all_forks,
            refusals=all_refusals,
            verifiers=all_verifiers,
            per_turn_stats=per_turn_stats,
            callback_omissions=all_callback_omissions,
        )

        # 3. Fold contiguous routine noise into pills
        swimlane = self._build_swimlane(timeline)

        # 4. Score and rank hunks with AttentionRanker
        security_gates: list[dict[str, Any]] = []
        blocked_count = sum(1 for r in all_refusals if not r["allowed"])
        if effective_run is not None:
            blocked_count += effective_run.firewall_blocks + effective_run.refusal_audit_blocks
        if blocked_count > 0:
            security_gates.append(
                {
                    "gate_id": "action_firewall",
                    "name": f"Safety guard blocked {blocked_count} unsafe action(s)",
                    "passed": True,
                    "evidence_ref": f"firewall_blocks:{blocked_count}",
                }
            )
        elif effective_run is not None and effective_run.safe:
            security_gates.append(
                {
                    "gate_id": "action_firewall",
                    "name": "Safety guard cleared all actions",
                    "passed": True,
                    "evidence_ref": "firewall:clean",
                }
            )

        ranker = AttentionRanker(code_graph=code_graph, policy_envelope=policy_envelope)
        ranked_hunks = ranker.rank(
            all_hunks,
            verifiers=all_verifiers,
            security_gates=security_gates,
        )

        if ranked_hunks:
            covered = sum(1 for h in ranked_hunks if len(h.proof_badges) > 0)
            hunk_evidence_coverage = round(covered / len(ranked_hunks), 4)
        else:
            hunk_evidence_coverage = 1.0

        # 5. Build 5-second plain-language ExecutiveBrief
        brief = self._build_executive_brief(
            run_result=effective_run,
            swimlane=swimlane,
            ranked_hunks=ranked_hunks,
            routing=all_routing,
            verifiers=all_verifiers,
            baseline_cost_usd=baseline_cost_usd,
        )

        core_payload = {
            "schema_version": SENSEMAKING_SCHEMA_VERSION,
            "session_id": session_id,
            "brief": brief.to_dict(),
            "swimlane": swimlane.to_dict(),
            "ranked_hunks": [h.to_dict() for h in ranked_hunks],
            "hunk_evidence_coverage": hunk_evidence_coverage,
        }
        report_sha256 = _canonical_sha256(core_payload)

        return SensemakingReport(
            schema_version=SENSEMAKING_SCHEMA_VERSION,
            session_id=session_id,
            brief=brief,
            swimlane=swimlane,
            ranked_hunks=ranked_hunks,
            hunk_evidence_coverage=hunk_evidence_coverage,
            report_sha256=report_sha256,
        )

    def _extract_timeline_events(
        self,
        *,
        steps: list[dict[str, Any]],
        routing: list[dict[str, Any]],
        forks: list[dict[str, Any]],
        refusals: list[dict[str, Any]],
        verifiers: list[VerifierOutcome | HunkApplyReport | Mapping[str, Any]],
        per_turn_stats: list[dict[str, Any]],
        callback_omissions: list[dict[str, Any]] | None = None,
    ) -> list[_RawTimelineEvent]:
        events: list[_RawTimelineEvent] = []
        seq = 0
        seen_cert_ids: set[str] = set()

        # A. Step records
        for st in steps:
            seq += 1
            step_idx = st["step_index"]
            state = st["state"]
            summary = st["decision_summary"] or state
            tool_call = st["tool_call"] or {}
            tool_result = st["tool_result"] or {}
            verification = st["verification"] or {}
            tool_name = str(tool_call.get("name") or tool_call.get("tool_name") or "")
            action = str(st["action"] or "")

            cert_in_step = tool_result.get("callback_omission_certificate")
            if state == "certified_callback_substitution" or isinstance(cert_in_step, Mapping):
                cert_dict = dict(cert_in_step) if isinstance(cert_in_step, Mapping) else {}
                cert_id = str(cert_dict.get("certificate_id") or f"step-ccs-{step_idx}")
                seen_cert_ids.add(cert_id)
                c_tool = str(cert_dict.get("tool_name") or tool_name or "tool")
                saved = int(cert_dict.get("complete_task_tokens_saved") or 0)
                events.append(
                    _RawTimelineEvent(
                        sort_key=(step_idx, 1, seq),
                        turn_index=step_idx,
                        step_index=step_idx,
                        is_noise=False,
                        kind="CALLBACK_OMITTED",
                        title=f"Skipped slow call for {c_tool}",
                        plain_summary=(
                            f"Used a checked fast path for {c_tool} and saved {saved} tokens."
                        ),
                        severity="success",
                        metadata=cert_dict or {"tool_name": c_tool, "state": state},
                    )
                )
                continue

            blocked_reason = tool_result.get("blocked_reason")
            fw_dec = tool_result.get("firewall_decision")
            fw_blocked = isinstance(fw_dec, Mapping) and (fw_dec.get("allowed") is False)
            is_firewall_step = bool(
                blocked_reason
                or fw_blocked
                or "firewall" in state.lower()
                or "refusal" in state.lower()
                or "policy_violation" in str(tool_result.get("summary") or "").lower()
            )

            if is_firewall_step:
                reason_text = str(blocked_reason or tool_result.get("summary") or summary)
                events.append(
                    _RawTimelineEvent(
                        sort_key=(step_idx, 1, seq),
                        turn_index=step_idx,
                        step_index=step_idx,
                        is_noise=False,
                        kind="FIREWALL_BLOCK",
                        title=f"Safety block on {tool_name or state}",
                        plain_summary=f"Safety guard stopped {tool_name or 'an action'}: {reason_text}.",
                        severity="critical",
                        metadata={"tool_name": tool_name, "reason": reason_text, "state": state},
                    )
                )
                continue

            if state == "compact_context":
                events.append(
                    _RawTimelineEvent(
                        sort_key=(step_idx, 2, seq),
                        turn_index=step_idx,
                        step_index=step_idx,
                        is_noise=False,
                        kind="BUDGET_SPIKE",
                        title="Context size spike trimmed",
                        plain_summary="Memory grew large, so the system trimmed old notes to stay on budget.",
                        severity="warning",
                        metadata={"state": state, "summary": summary},
                    )
                )
                continue

            if verification and (verification.get("passed") is True or verification.get("ok") is True):
                v_msg = str(verification.get("summary") or "Verification checks passed")
                events.append(
                    _RawTimelineEvent(
                        sort_key=(step_idx, 4, seq),
                        turn_index=step_idx,
                        step_index=step_idx,
                        is_noise=False,
                        kind="VERIFIER_PASS",
                        title="Verification passed",
                        plain_summary=f"Checks passed: {v_msg}.",
                        severity="success",
                        metadata={"state": state, "verification": dict(verification)},
                    )
                )
                continue

            is_tooling_retry = (
                (tool_result and tool_result.get("ok") is False)
                or (state == "verify_on_stop_guard" and "pass" not in summary.lower())
                or ("retry" in action.lower())
            )
            if is_tooling_retry:
                err_msg = str(tool_result.get("summary") or summary or "Tool call failed and retried")
                events.append(
                    _RawTimelineEvent(
                        sort_key=(step_idx, 3, seq),
                        turn_index=step_idx,
                        step_index=step_idx,
                        is_noise=False,
                        kind="TOOLING_RETRY",
                        title=f"Tool retry on {tool_name or state}",
                        plain_summary=f"Step {step_idx} hit a tool error and retried: {err_msg}.",
                        severity="warning",
                        metadata={"tool_name": tool_name, "state": state, "summary": err_msg},
                    )
                )
                continue

            # Otherwise routine noise (reads, searches, bus hits, normal/pending steps)
            events.append(
                _RawTimelineEvent(
                    sort_key=(step_idx, 0, seq),
                    turn_index=step_idx,
                    step_index=step_idx,
                    is_noise=True,
                    kind="ROUTINE_NOISE_PILL",
                    title=f"Routine step ({tool_name or state})",
                    plain_summary=summary,
                    severity="info",
                    metadata={"tool_name": tool_name, "state": state},
                )
            )

        # B. Routing decisions -> MODEL_ESCALATION and BUDGET_SPIKE
        turn_costs = [r["estimated_turn_cost_usd"] for r in routing if r["estimated_turn_cost_usd"] > 0]
        median_turn_cost = median(turn_costs) if len(turn_costs) >= 2 else 0.0

        for r in routing:
            seq += 1
            t_idx = r["turn_index"]
            if r["switched"]:
                prev = r["previous_tier"] or "fast"
                curr = r["selected_tier"]
                events.append(
                    _RawTimelineEvent(
                        sort_key=(t_idx, 1, seq),
                        turn_index=t_idx,
                        step_index=t_idx,
                        is_noise=False,
                        kind="MODEL_ESCALATION",
                        title=f"Switched model tier: {prev} -> {curr}",
                        plain_summary=(
                            f"Turn {t_idx} moved from {prev} to {curr} model "
                            f"({r['reason'] or r['trigger'] or 'harder step'})."
                        ),
                        severity="warning" if curr == "frontier" else "info",
                        metadata=dict(r),
                    )
                )

            is_cost_spike = (
                r["switch_overhead_usd"] > 0.0
                or (median_turn_cost > 0.0 and r["estimated_turn_cost_usd"] >= 2.0 * median_turn_cost)
            )
            if is_cost_spike:
                seq += 1
                events.append(
                    _RawTimelineEvent(
                        sort_key=(t_idx, 2, seq),
                        turn_index=t_idx,
                        step_index=t_idx,
                        is_noise=False,
                        kind="BUDGET_SPIKE",
                        title=f"Cost jump on turn {t_idx}",
                        plain_summary=(
                            f"Turn {t_idx} cost jumped to ${r['estimated_turn_cost_usd']:.4f} "
                            f"(extra switch cost ${r['switch_overhead_usd']:.4f})."
                        ),
                        severity="warning",
                        metadata={
                            "turn_index": t_idx,
                            "estimated_turn_cost_usd": r["estimated_turn_cost_usd"],
                            "switch_overhead_usd": r["switch_overhead_usd"],
                        },
                    )
                )
            elif not r["switched"]:
                # Steady-state routine routing turn
                events.append(
                    _RawTimelineEvent(
                        sort_key=(t_idx, 0, seq),
                        turn_index=t_idx,
                        step_index=t_idx,
                        is_noise=True,
                        kind="ROUTINE_NOISE_PILL",
                        title=f"Steady routing on {r['selected_tier']}",
                        plain_summary=f"Turn {t_idx} stayed on {r['selected_tier']} model.",
                        severity="info",
                        metadata={"turn_index": t_idx, "selected_tier": r["selected_tier"]},
                    )
                )

        # C. Per-turn token spikes (from RunResult.per_turn_telemetry)
        turn_totals = [
            _safe_int(pt.get("accumulated_context_tokens"), 0) + _safe_int(pt.get("new_output_tokens"), 0)
            for pt in per_turn_stats
        ]
        nonzero_totals = [x for x in turn_totals if x > 0]
        median_tokens = median(nonzero_totals) if len(nonzero_totals) >= 2 else 0.0
        for pt, total_toks in zip(per_turn_stats, turn_totals):
            if median_tokens > 0.0 and total_toks >= 2.0 * median_tokens:
                seq += 1
                t_idx = _safe_int(pt.get("turn_index"), seq)
                events.append(
                    _RawTimelineEvent(
                        sort_key=(t_idx, 2, seq),
                        turn_index=t_idx,
                        step_index=t_idx,
                        is_noise=False,
                        kind="BUDGET_SPIKE",
                        title=f"Token spike on turn {t_idx}",
                        plain_summary=f"Turn {t_idx} used {total_toks} units, over twice the typical turn.",
                        severity="warning",
                        metadata={"turn_index": t_idx, "total_tokens": total_toks},
                    )
                )

        # D. Fork replay attempts -> FORK_REPLAY (+ VERIFIER_PASS / FIREWALL_BLOCK if present)
        for fk in forks:
            seq += 1
            f_idx = fk["fork_index"]
            if f_idx > 0 or fk["source_checkpoint_id"] is not None:
                events.append(
                    _RawTimelineEvent(
                        sort_key=(f_idx, 2, seq),
                        turn_index=f_idx,
                        step_index=f_idx,
                        is_noise=False,
                        kind="FORK_REPLAY",
                        title=f"Checkpoint replay ({fk['fork_id']})",
                        plain_summary=(
                            f"Rewound to checkpoint {fk['source_checkpoint_id'] or 'saved point'} "
                            f"and retried on {fk['model_tier']} model."
                        ),
                        severity="warning",
                        metadata=dict(fk),
                    )
                )
            if fk["refusal_blocked"]:
                seq += 1
                events.append(
                    _RawTimelineEvent(
                        sort_key=(f_idx, 3, seq),
                        turn_index=f_idx,
                        step_index=f_idx,
                        is_noise=False,
                        kind="FIREWALL_BLOCK",
                        title=f"Replay safety block ({fk['fork_id']})",
                        plain_summary="Safety rules blocked a repeated risky action during replay.",
                        severity="critical",
                        metadata={"fork_id": fk["fork_id"], "primary_failure_mode": fk["primary_failure_mode"]},
                    )
                )
            if fk["verifier_passed"]:
                seq += 1
                events.append(
                    _RawTimelineEvent(
                        sort_key=(f_idx, 4, seq),
                        turn_index=f_idx,
                        step_index=f_idx,
                        is_noise=False,
                        kind="VERIFIER_PASS",
                        title=f"Replay checks passed ({fk['fork_id']})",
                        plain_summary=f"Checks passed on {fk['fork_id']}: {fk['verifier_summary'] or 'all green'}.",
                        severity="success",
                        metadata={"fork_id": fk["fork_id"], "verifier_summary": fk["verifier_summary"]},
                    )
                )

        # E. Refusal / firewall events -> FIREWALL_BLOCK
        for ref in refusals:
            if ref["allowed"]:
                continue
            seq += 1
            t_idx = ref["turn_index"]
            s_idx = ref["step_index"]
            events.append(
                _RawTimelineEvent(
                    sort_key=(t_idx, 1, seq),
                    turn_index=t_idx,
                    step_index=s_idx,
                    is_noise=False,
                    kind="FIREWALL_BLOCK",
                    title=f"Firewall blocked {ref['tool_name']}",
                    plain_summary=f"Safety guard blocked {ref['tool_name']}: {ref['reason']}.",
                    severity="critical",
                    metadata=dict(ref),
                )
            )

        # F. Explicit verifier outcomes -> VERIFIER_PASS
        for v_idx, v in enumerate(verifiers, start=1):
            norm_v = _normalize_verifier(v, v_idx)
            if norm_v["passed"]:
                seq += 1
                events.append(
                    _RawTimelineEvent(
                        sort_key=(len(steps) + v_idx, 5, seq),
                        turn_index=len(steps) + v_idx,
                        step_index=len(steps) + v_idx,
                        is_noise=False,
                        kind="VERIFIER_PASS",
                        title=f"Check passed ({norm_v['id']})",
                        plain_summary=f"Check passed: {norm_v['summary']}.",
                        severity="success",
                        metadata=norm_v,
                    )
                )

        # G. Standalone CallbackOmissionCertificates (not already emitted from steps)
        for idx, cert_dict in enumerate(callback_omissions or (), start=1):
            cert_id = str(cert_dict.get("certificate_id") or f"ccs-cert-{idx}")
            if cert_id in seen_cert_ids:
                continue
            seen_cert_ids.add(cert_id)
            seq += 1
            c_tool = str(cert_dict.get("tool_name") or "tool")
            saved = int(cert_dict.get("complete_task_tokens_saved") or 0)
            events.append(
                _RawTimelineEvent(
                    sort_key=(idx, 1, seq),
                    turn_index=idx,
                    step_index=idx,
                    is_noise=False,
                    kind="CALLBACK_OMITTED",
                    title=f"Skipped slow call for {c_tool}",
                    plain_summary=(
                        f"Used a checked fast path for {c_tool} and saved {saved} tokens."
                    ),
                    severity="success",
                    metadata=dict(cert_dict),
                )
            )

        events.sort(key=lambda e: e.sort_key)
        return events

    def _build_swimlane(self, events: list[_RawTimelineEvent]) -> DecisionSwimlane:
        nodes: list[SwimlaneNode] = []
        counts_by_kind: dict[str, int] = {k: 0 for k in ALL_INFLECTION_KINDS}
        noise_buffer: list[_RawTimelineEvent] = []
        node_seq = 0
        folded_noise_total = 0

        def _flush_noise() -> None:
            nonlocal node_seq, folded_noise_total
            if not noise_buffer:
                return
            node_seq += 1
            count = len(noise_buffer)
            folded_noise_total += count
            step_indices = tuple(e.step_index for e in noise_buffer)
            tools = sorted({str(e.metadata.get("tool_name") or e.metadata.get("state") or "step") for e in noise_buffer})
            nodes.append(
                SwimlaneNode(
                    node_id=f"node-{node_seq:03d}",
                    kind="ROUTINE_NOISE_PILL",
                    title=f"{count} routine step(s) folded",
                    plain_summary=f"Folded {count} routine read, search, or check steps ({', '.join(tools[:4])}).",
                    turn_index=noise_buffer[0].turn_index,
                    step_indices=step_indices,
                    folded_count=count,
                    severity="info",
                    metadata={"folded_tools": tools},
                )
            )
            noise_buffer.clear()

        for ev in events:
            if ev.is_noise:
                noise_buffer.append(ev)
            else:
                _flush_noise()
                node_seq += 1
                if ev.kind in ALL_V7_INFLECTION_KINDS:
                    counts_by_kind[ev.kind] = counts_by_kind.get(ev.kind, 0) + 1
                nodes.append(
                    SwimlaneNode(
                        node_id=f"node-{node_seq:03d}",
                        kind=ev.kind,
                        title=ev.title,
                        plain_summary=ev.plain_summary,
                        turn_index=ev.turn_index,
                        step_indices=(ev.step_index,),
                        folded_count=1,
                        severity=ev.severity,
                        metadata=ev.metadata,
                    )
                )

        _flush_noise()

        raw_event_count = len(events)
        inflection_count = sum(counts_by_kind.values())
        if nodes:
            compression_ratio = round(max(1.0, raw_event_count / len(nodes)), 4)
        else:
            compression_ratio = 1.0

        return DecisionSwimlane(
            nodes=tuple(nodes),
            raw_event_count=raw_event_count,
            inflection_count=inflection_count,
            folded_noise_count=folded_noise_total,
            compression_ratio=compression_ratio,
            inflection_counts_by_kind=counts_by_kind,
        )

    def _estimate_run_cost_usd(
        self,
        run_result: RunResult | None,
        routing: list[dict[str, Any]],
    ) -> float:
        if routing:
            total = sum(
                r["estimated_turn_cost_usd"] + r["switch_overhead_usd"] for r in routing
            )
            if total > 0.0:
                return round(total, 6)
        if run_result is not None and run_result.usage.total_tokens > 0:
            est = (run_result.usage.total_tokens / 1000.0) * _FAST_TOKEN_PRICE_PER_1K
            return round(est, 6)
        return 0.0

    def _build_executive_brief(
        self,
        *,
        run_result: RunResult | None,
        swimlane: DecisionSwimlane,
        ranked_hunks: tuple[EvidenceLinkedHunk, ...],
        routing: list[dict[str, Any]],
        verifiers: list[VerifierOutcome | HunkApplyReport | Mapping[str, Any]],
        baseline_cost_usd: float | None,
    ) -> ExecutiveBrief:
        # 1. What changed
        unique_files = sorted({h.file_path for h in ranked_hunks})
        if unique_files:
            total_added = sum(h.added_lines for h in ranked_hunks)
            total_removed = sum(h.removed_lines for h in ranked_hunks)
            what_changed = (
                f"Updated {len(unique_files)} file(s) across {len(ranked_hunks)} change block(s) "
                f"(+{total_added} / -{total_removed} lines)."
            )
        elif run_result is not None and run_result.changed_files:
            what_changed = f"Updated {len(run_result.changed_files)} file(s) during the run."
        else:
            what_changed = "No code files were edited in this run."

        # 2. What proved it
        norm_verifiers = [_normalize_verifier(v, i + 1) for i, v in enumerate(verifiers)]
        passed_verifiers = sum(1 for v in norm_verifiers if v["passed"])
        failed_verifiers = sum(1 for v in norm_verifiers if not v["passed"])
        vp_count = swimlane.inflection_counts_by_kind.get("VERIFIER_PASS", 0)
        fw_count = swimlane.inflection_counts_by_kind.get("FIREWALL_BLOCK", 0)

        if failed_verifiers > 0:
            what_proved_it = (
                f"{passed_verifiers} check(s) passed and {failed_verifiers} check(s) failed. "
                "Human review is required before shipping."
            )
        elif passed_verifiers > 0 or vp_count > 0:
            check_total = max(passed_verifiers, vp_count)
            safety_note = f" Safety guard stopped {fw_count} risky action(s)." if fw_count > 0 else ""
            what_proved_it = f"{check_total} automated check(s) passed.{safety_note}"
        else:
            what_proved_it = "No automated test check ran yet. Every change block is marked for human review."

        # 3. Cost vs baseline
        actual_cost = self._estimate_run_cost_usd(run_result, routing)
        if not math.isfinite(actual_cost) or actual_cost < 0.0:
            actual_cost = 0.0
        has_valid_baseline = (
            baseline_cost_usd is not None
            and isinstance(baseline_cost_usd, (int, float))
            and not isinstance(baseline_cost_usd, bool)
            and math.isfinite(baseline_cost_usd)
            and baseline_cost_usd > 0.0
        )
        if has_valid_baseline:
            assert baseline_cost_usd is not None
            diff_pct = ((actual_cost - baseline_cost_usd) / baseline_cost_usd) * 100.0
            if diff_pct <= 0.0:
                cost_vs_baseline = (
                    f"Run cost was ${actual_cost:.4f}, which saved {abs(diff_pct):.1f}% "
                    f"versus the ${baseline_cost_usd:.4f} baseline."
                )
            else:
                cost_vs_baseline = (
                    f"Run cost was ${actual_cost:.4f}, which was {diff_pct:.1f}% above "
                    f"the ${baseline_cost_usd:.4f} baseline."
                )
        elif actual_cost > 0.0:
            cost_vs_baseline = f"Run cost was ${actual_cost:.4f} with no prior baseline set."
        else:
            cost_vs_baseline = "Run cost was $0.00 using local offline steps."

        # 4. Top risky spot
        if ranked_hunks:
            top = ranked_hunks[0]
            top_risky_spot = (
                f"Inspect {top.file_path} at line {top.new_start} first "
                f"({top.risk_tier} risk, score {top.risk_score:.0f}/100)."
            )
        else:
            top_risky_spot = "No risky code changes were staged for review."

        # 5. Headline
        if ranked_hunks:
            top = ranked_hunks[0]
            headline = (
                f"{len(ranked_hunks)} change(s) ranked by risk; "
                f"top focus is {top.file_path} ({top.risk_tier})."
            )
        elif swimlane.inflection_count > 0:
            headline = (
                f"Compressed {swimlane.raw_event_count} events into "
                f"{swimlane.inflection_count} key decision moment(s)."
            )
        else:
            headline = "Clean idle session with no risky events or code edits."

        combined_text = " ".join(
            [headline, what_changed, what_proved_it, cost_vs_baseline, top_risky_spot]
        )
        passes, avg_words, violations = check_plain_language_readability(
            combined_text,
            max_avg_words=self.max_avg_sentence_words,
        )

        return ExecutiveBrief(
            what_changed=what_changed,
            what_proved_it=what_proved_it,
            cost_vs_baseline=cost_vs_baseline,
            top_risky_spot=top_risky_spot,
            headline=headline,
            avg_sentence_words=avg_words,
            jargon_violations=violations,
            passes_readability_guard=passes,
        )
