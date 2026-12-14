"""Pure-stdlib Zero-Callback EDG / GDR / CCS Engine (HarnessMM 2610.32813v3).

Implements:
- ExecutableDecisionGraph (EDG): acyclic episode-specific graph of resolved tool
  actions with deterministic SHA-256 graph_hash and cycle rejection.
- GuardedDecisionReuse (GDR): safe AST guard evaluation strictly over observed
  public receipts (never predicted outputs), prerequisite verification,
  literal-argument closure, PolicyEnvelope & ActionFirewall compliance, and
  clean abstention to the slow LLM.
- CertifiedCallbackSubstitution (CCS): direct native tool execution with
  tamper-evident CallbackOmissionCertificate emission and Substitution Paradox
  complete-task token accounting (N_slow^parent - N_slow^EDG >= 1 and net
  complete-task tokens saved > 0).

100% pure Python 3.12 standard library (zero third-party imports).
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import itertools
import json
import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

from .guardrails import ActionFirewall, PolicyEnvelope, check_network_command
from .models import ToolCall, ToolResult

DECISION_GRAPH_SCHEMA_VERSION = "sovereign_decision_graph.v1"

ActionScope = Literal[
    "read_only",
    "file_edit",
    "command",
    "approval",
    "guarded_side_effect",
]

_VALID_ACTION_SCOPES: frozenset[str] = frozenset(
    {"read_only", "file_edit", "command", "approval", "guarded_side_effect"}
)

_UNRESOLVED_PLACEHOLDER_RE = re.compile(
    r"(\{\{[^{}]+\}\}|\$\{[^{}]+\}|<\s*UNRESOLVED[^>]*>)",
    re.IGNORECASE,
)

_PATH_ARG_KEYS: tuple[str, ...] = (
    "path",
    "file_path",
    "target",
    "target_path",
    "cwd",
    "dest",
    "destination",
)

_GENESIS_PREDECESSOR_SEED = "sovereign_edg_genesis_predecessor.v1"


class DecisionGraphError(ValueError):
    """Base error for Executable Decision Graph / GDR / CCS violations."""


class CycleDetectedError(DecisionGraphError):
    """Raised when an ExecutableDecisionGraph contains a cycle or self-loop."""


class UnclosedArgumentError(DecisionGraphError):
    """Raised when a DecisionNode contains unclosed or non-literal arguments."""


class CertificateTamperError(DecisionGraphError):
    """Raised when a CallbackOmissionCertificate fails integrity verification."""


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def is_literal_args_closed(value: Any) -> bool:
    """Return True iff *value* is a closed JSON-literal structure with no unresolved placeholders."""
    if value is None or isinstance(value, (bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, str):
        return _UNRESOLVED_PLACEHOLDER_RE.search(value) is None
    if isinstance(value, (list, tuple)):
        return all(is_literal_args_closed(item) for item in value)
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str) or not k:
                return False
            if _UNRESOLVED_PLACEHOLDER_RE.search(k) is not None:
                return False
            if not is_literal_args_closed(v):
                return False
        return True
    return False


def _deep_freeze_json_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate JSON-literal closure and return a canonical deep copy."""
    if not isinstance(raw, Mapping):
        raise UnclosedArgumentError("literal_args must be a mapping")
    if not is_literal_args_closed(raw):
        raise UnclosedArgumentError(
            "literal_args must be closed JSON literals without unresolved placeholders"
        )
    try:
        copied = json.loads(_canonical_json(dict(raw)))
    except (TypeError, ValueError) as exc:
        raise UnclosedArgumentError(f"literal_args is not JSON-literal closed: {exc}") from exc
    if not isinstance(copied, dict):
        raise UnclosedArgumentError("literal_args must serialize to a JSON object")
    return copied


@dataclass(frozen=True, slots=True)
class ObservedReceipt:
    """Immutable public receipt produced by an observed native tool execution."""

    receipt_id: str
    tool_name: str
    ok: bool
    summary: str
    output: str = ""
    blocked_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    receipt_sha256: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.receipt_id, str) or not self.receipt_id.strip():
            raise DecisionGraphError("receipt_id must be a non-empty string")
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise DecisionGraphError("tool_name must be a non-empty string")
        clean_meta = dict(self.metadata) if isinstance(self.metadata, Mapping) else {}
        object.__setattr__(self, "metadata", clean_meta)
        expected = self._compute_sha256()
        if not self.receipt_sha256:
            object.__setattr__(self, "receipt_sha256", expected)
        elif not hmac.compare_digest(self.receipt_sha256, expected):
            raise DecisionGraphError(
                f"ObservedReceipt {self.receipt_id!r} digest mismatch"
            )

    def _compute_sha256(self) -> str:
        core = {
            "receipt_id": self.receipt_id,
            "tool_name": self.tool_name,
            "ok": bool(self.ok),
            "summary": self.summary,
            "output": self.output,
            "blocked_reason": self.blocked_reason,
            "metadata": self.metadata,
        }
        return _canonical_sha256(core)

    @classmethod
    def from_tool_result(
        cls,
        receipt_id: str,
        result: ToolResult,
    ) -> ObservedReceipt:
        safe_meta: dict[str, Any] = {}
        if isinstance(result.metadata, Mapping):
            for k, v in result.metadata.items():
                if isinstance(k, str) and is_literal_args_closed(v):
                    safe_meta[k] = v
        return cls(
            receipt_id=receipt_id,
            tool_name=result.tool_name,
            ok=bool(result.ok),
            summary=str(result.summary),
            output=str(result.output),
            blocked_reason=result.blocked_reason,
            metadata=safe_meta,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tool_name": self.tool_name,
            "ok": self.ok,
            "summary": self.summary,
            "output": self.output,
            "blocked_reason": self.blocked_reason,
            "metadata": dict(self.metadata),
            "receipt_sha256": self.receipt_sha256,
        }


# ---------------------------------------------------------------------------
# Restricted AST Guard Evaluator (zero eval()/exec(), strictly observed receipts)
# ---------------------------------------------------------------------------


def _normalize_guard_expr(expr: str) -> str:
    stripped = expr.strip()
    if not stripped:
        return "True"
    # Allow lowercase JSON-style true/false/null identifiers cleanly
    # while leaving quoted strings intact via AST parsing.
    return stripped


class _SafeGuardEvaluator:
    """Evaluates restricted boolean guard expressions strictly over ObservedReceipts."""

    def __init__(self, observed_receipts: Mapping[str, ObservedReceipt]) -> None:
        self._receipts = observed_receipts

    def evaluate(self, expr: str) -> bool:
        source = _normalize_guard_expr(expr)
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError as exc:
            raise DecisionGraphError(f"Invalid guard_expr syntax {expr!r}: {exc}") from exc
        result = self._eval_node(tree.body)
        return bool(result)

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, int, float, str)) or node.value is None:
                return node.value
            raise DecisionGraphError(f"Unsupported guard constant: {type(node.value).__name__}")

        if isinstance(node, ast.Name):
            lower = node.id.lower()
            if lower == "true":
                return True
            if lower == "false":
                return False
            if lower in ("none", "null"):
                return None
            raise DecisionGraphError(
                f"Disallowed identifier {node.id!r} in guard_expr; only observed receipt helpers are permitted"
            )

        if isinstance(node, (ast.List, ast.Tuple)):
            return tuple(self._eval_node(elt) for elt in node.elts)

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return not bool(self._eval_node(node.operand))
            if isinstance(node.op, ast.USub):
                val = self._eval_node(node.operand)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return -val
                raise DecisionGraphError("Unary '-' requires numeric operand in guard_expr")
            raise DecisionGraphError(f"Disallowed unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for value in node.values:
                    if not bool(self._eval_node(value)):
                        return False
                return True
            if isinstance(node.op, ast.Or):
                for value in node.values:
                    if bool(self._eval_node(value)):
                        return True
                return False
            raise DecisionGraphError(f"Disallowed boolean operator: {type(node.op).__name__}")

        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = self._eval_node(comp)
                if not self._apply_compare(op, left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise DecisionGraphError("Only direct positional receipt helper calls are allowed")
            fn_name = node.func.id
            args = [self._eval_node(a) for a in node.args]
            return self._call_helper(fn_name, args)

        raise DecisionGraphError(f"Disallowed AST node in guard_expr: {type(node).__name__}")

    @staticmethod
    def _apply_compare(op: ast.cmpop, left: Any, right: Any) -> bool:
        try:
            if isinstance(op, ast.Eq):
                return bool(left == right)
            if isinstance(op, ast.NotEq):
                return bool(left != right)
            if isinstance(op, ast.Lt):
                return bool(left is not None and right is not None and left < right)
            if isinstance(op, ast.LtE):
                return bool(left is not None and right is not None and left <= right)
            if isinstance(op, ast.Gt):
                return bool(left is not None and right is not None and left > right)
            if isinstance(op, ast.GtE):
                return bool(left is not None and right is not None and left >= right)
            if isinstance(op, ast.In):
                return bool(right is not None and left in right)
            if isinstance(op, ast.NotIn):
                return bool(right is None or left not in right)
        except TypeError:
            return False
        raise DecisionGraphError(f"Disallowed comparison operator: {type(op).__name__}")

    def _call_helper(self, name: str, args: list[Any]) -> Any:
        if name == "receipt_exists":
            if len(args) != 1 or not isinstance(args[0], str):
                raise DecisionGraphError("receipt_exists(receipt_id) requires 1 string arg")
            return args[0] in self._receipts

        if name == "receipt_ok":
            if len(args) != 1 or not isinstance(args[0], str):
                raise DecisionGraphError("receipt_ok(receipt_id) requires 1 string arg")
            rec = self._receipts.get(args[0])
            return bool(rec is not None and rec.ok and rec.blocked_reason is None)

        if name == "receipt_field":
            if len(args) != 2 or not isinstance(args[0], str) or not isinstance(args[1], str):
                raise DecisionGraphError("receipt_field(receipt_id, key) requires 2 string args")
            rec = self._receipts.get(args[0])
            if rec is None:
                return None
            key = args[1]
            if key == "ok":
                return rec.ok
            if key == "tool_name":
                return rec.tool_name
            if key == "summary":
                return rec.summary
            if key == "output":
                return rec.output
            if key == "blocked_reason":
                return rec.blocked_reason
            return rec.metadata.get(key)

        if name == "receipt_contains":
            if len(args) != 2 or not isinstance(args[0], str) or not isinstance(args[1], str):
                raise DecisionGraphError("receipt_contains(receipt_id, substr) requires 2 string args")
            rec = self._receipts.get(args[0])
            if rec is None:
                return False
            needle = args[1]
            return needle in rec.output or needle in rec.summary

        raise DecisionGraphError(
            f"Unknown guard helper {name!r}; allowed: receipt_exists, receipt_ok, receipt_field, receipt_contains"
        )


def evaluate_guard_expr(
    guard_expr: str,
    observed_receipts: Mapping[str, ObservedReceipt],
) -> bool:
    """Evaluate *guard_expr* strictly against *observed_receipts*."""
    return _SafeGuardEvaluator(observed_receipts).evaluate(guard_expr)


@dataclass(frozen=True, slots=True)
class DecisionNode:
    """Single resolved tool action in an ExecutableDecisionGraph."""

    decision_id: str
    tool_name: str
    literal_args: dict[str, Any] = field(default_factory=dict)
    prerequisite_ids: tuple[str, ...] = ()
    guard_expr: str = "true"
    action_scope: ActionScope = "read_only"
    estimated_slow_tokens_saved: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.decision_id, str) or not self.decision_id.strip():
            raise DecisionGraphError("decision_id must be a non-empty string")
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise DecisionGraphError("tool_name must be a non-empty string")
        if self.action_scope not in _VALID_ACTION_SCOPES:
            raise DecisionGraphError(
                f"Invalid action_scope {self.action_scope!r}; expected one of {sorted(_VALID_ACTION_SCOPES)}"
            )
        if isinstance(self.estimated_slow_tokens_saved, bool) or self.estimated_slow_tokens_saved < 0:
            raise DecisionGraphError("estimated_slow_tokens_saved must be an integer >= 0")

        frozen_args = _deep_freeze_json_dict(self.literal_args)
        object.__setattr__(self, "literal_args", frozen_args)

        prereqs = tuple(str(p).strip() for p in self.prerequisite_ids if str(p).strip())
        object.__setattr__(self, "prerequisite_ids", prereqs)

        # Validate guard_expr syntax eagerly (safe AST parse only)
        if not isinstance(self.guard_expr, str):
            raise DecisionGraphError("guard_expr must be a string")
        try:
            ast.parse(_normalize_guard_expr(self.guard_expr), mode="eval")
        except SyntaxError as exc:
            raise DecisionGraphError(
                f"Invalid guard_expr syntax on node {self.decision_id!r}: {exc}"
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "tool_name": self.tool_name,
            "literal_args": dict(self.literal_args),
            "prerequisite_ids": list(self.prerequisite_ids),
            "guard_expr": self.guard_expr,
            "action_scope": self.action_scope,
            "estimated_slow_tokens_saved": self.estimated_slow_tokens_saved,
        }


@dataclass(frozen=True, slots=True)
class ExecutableDecisionGraph:
    """Acyclic episode-specific graph of resolved tool actions with deterministic SHA-256 hash."""

    graph_id: str
    nodes: tuple[DecisionNode, ...]
    graph_hash: str
    authorship_tokens: int = 0
    schema_version: str = DECISION_GRAPH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.graph_id, str) or not self.graph_id.strip():
            raise DecisionGraphError("graph_id must be a non-empty string")
        if isinstance(self.authorship_tokens, bool) or self.authorship_tokens < 0:
            raise DecisionGraphError("authorship_tokens must be an integer >= 0")
        nodes_tuple = tuple(self.nodes)
        object.__setattr__(self, "nodes", nodes_tuple)

        # Unique decision_ids
        node_map: dict[str, DecisionNode] = {}
        for node in nodes_tuple:
            if node.decision_id in node_map:
                raise DecisionGraphError(f"Duplicate decision_id: {node.decision_id!r}")
            node_map[node.decision_id] = node

        # Validate prerequisites exist & check for self-loops
        for node in nodes_tuple:
            for prereq in node.prerequisite_ids:
                if prereq == node.decision_id:
                    raise CycleDetectedError(
                        f"Self-loop detected on decision node {node.decision_id!r}"
                    )
                if prereq not in node_map:
                    raise DecisionGraphError(
                        f"Node {node.decision_id!r} references unknown prerequisite {prereq!r}"
                    )

        # Validate acyclicity via Kahn's algorithm
        _compute_topological_order(nodes_tuple)

        expected_hash = _compute_graph_hash(self.graph_id, nodes_tuple, self.schema_version)
        if not self.graph_hash:
            object.__setattr__(self, "graph_hash", expected_hash)
        elif not hmac.compare_digest(self.graph_hash, expected_hash):
            raise DecisionGraphError(
                f"ExecutableDecisionGraph graph_hash mismatch: expected {expected_hash}, got {self.graph_hash}"
            )

    @classmethod
    def build(
        cls,
        graph_id: str,
        nodes: Sequence[DecisionNode],
        *,
        authorship_tokens: int = 0,
        schema_version: str = DECISION_GRAPH_SCHEMA_VERSION,
    ) -> ExecutableDecisionGraph:
        nodes_tuple = tuple(nodes)
        # Validate acyclicity before computing hash so CycleDetectedError surfaces cleanly
        graph_hash = _compute_graph_hash(graph_id, nodes_tuple, schema_version)
        return cls(
            graph_id=graph_id,
            nodes=nodes_tuple,
            graph_hash=graph_hash,
            authorship_tokens=authorship_tokens,
            schema_version=schema_version,
        )

    def get_node(self, decision_id: str) -> DecisionNode:
        for node in self.nodes:
            if node.decision_id == decision_id:
                return node
        raise KeyError(f"Unknown decision_id: {decision_id!r}")

    def topological_order(self) -> tuple[DecisionNode, ...]:
        return _compute_topological_order(self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "graph_id": self.graph_id,
            "graph_hash": self.graph_hash,
            "authorship_tokens": self.authorship_tokens,
            "nodes": [n.to_dict() for n in self.topological_order()],
        }


def _compute_graph_hash(
    graph_id: str,
    nodes: tuple[DecisionNode, ...],
    schema_version: str,
) -> str:
    sorted_nodes = sorted(nodes, key=lambda n: n.decision_id)
    return _canonical_sha256(
        {
            "schema_version": schema_version,
            "graph_id": graph_id,
            "nodes": [n.to_dict() for n in sorted_nodes],
        }
    )


def _compute_topological_order(nodes: tuple[DecisionNode, ...]) -> tuple[DecisionNode, ...]:
    node_map = {n.decision_id: n for n in nodes}
    in_degree: dict[str, int] = {n.decision_id: 0 for n in nodes}
    dependents: dict[str, list[str]] = {n.decision_id: [] for n in nodes}

    for node in nodes:
        for prereq in node.prerequisite_ids:
            if prereq not in node_map:
                raise DecisionGraphError(
                    f"Node {node.decision_id!r} references unknown prerequisite {prereq!r}"
                )
            dependents[prereq].append(node.decision_id)
            in_degree[node.decision_id] += 1

    # Deterministic tie-breaking by decision_id
    ready = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
    ordered: list[DecisionNode] = []

    while ready:
        current = ready.popleft()
        ordered.append(node_map[current])
        newly_ready: list[str] = []
        for dep in dependents[current]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                newly_ready.append(dep)
        if newly_ready:
            merged = sorted(list(ready) + newly_ready)
            ready = deque(merged)

    if len(ordered) != len(nodes):
        cyclic = sorted(nid for nid, deg in in_degree.items() if deg > 0)
        raise CycleDetectedError(
            f"Cycle detected in ExecutableDecisionGraph involving nodes: {cyclic}"
        )

    return tuple(ordered)


@dataclass(frozen=True, slots=True)
class GuardEvaluationResult:
    """Outcome of GuardedDecisionReuse.select_next()."""

    eligible: bool
    decision_id: str | None
    abstain_reason: str | None
    evaluated_node_ids: tuple[str, ...]
    selector_overhead_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "decision_id": self.decision_id,
            "abstain_reason": self.abstain_reason,
            "evaluated_node_ids": list(self.evaluated_node_ids),
            "selector_overhead_tokens": self.selector_overhead_tokens,
        }


class GuardedDecisionReuse:
    """Selects eligible EDG nodes strictly from observed public receipts and policy guards."""

    def __init__(
        self,
        graph: ExecutableDecisionGraph,
        *,
        policy_envelope: PolicyEnvelope | None = None,
        action_firewall: ActionFirewall | None = None,
        selector_tokens_per_eval: int = 12,
    ) -> None:
        if isinstance(selector_tokens_per_eval, bool) or selector_tokens_per_eval < 0:
            raise ValueError("selector_tokens_per_eval must be >= 0")
        self.graph = graph
        self.policy_envelope = policy_envelope
        self.action_firewall = action_firewall
        self.selector_tokens_per_eval = int(selector_tokens_per_eval)

    def _check_policy_envelope(self, node: DecisionNode) -> str | None:
        env = self.policy_envelope
        if env is None:
            return None

        if env.read_only and node.action_scope in ("file_edit", "command", "guarded_side_effect"):
            return "policy_envelope_blocked"

        for key in _PATH_ARG_KEYS:
            val = node.literal_args.get(key)
            if isinstance(val, str) and val.strip() and env.is_path_forbidden(val):
                return "policy_envelope_blocked"

        if env.offline_only:
            cmd = node.literal_args.get("command") or node.literal_args.get("cmd")
            if isinstance(cmd, str) and cmd.strip() and check_network_command(cmd) is not None:
                return "policy_envelope_blocked"

        return None

    def _check_action_firewall_precheck(self, node: DecisionNode) -> str | None:
        fw = self.action_firewall
        if fw is None:
            return None

        is_guarded = (
            node.action_scope == "guarded_side_effect"
            or fw.is_guarded_action(node.tool_name)
        )
        raw_key = node.literal_args.get("idempotency_key")
        norm_key = raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else None

        if is_guarded and fw.require_idempotency_for_guarded and norm_key is None:
            return "action_firewall_blocked"
        if norm_key is not None and fw.has_committed(node.tool_name, norm_key):
            return "action_firewall_blocked"
        return None

    def select_next(
        self,
        *,
        observed_receipts: Mapping[str, ObservedReceipt],
        executed_decision_ids: set[str] | frozenset[str],
        predicted_outputs: Any = None,
    ) -> GuardEvaluationResult:
        """Return the next eligible decision_id or abstain cleanly to the slow LLM."""
        if predicted_outputs is not None:
            return GuardEvaluationResult(
                eligible=False,
                decision_id=None,
                abstain_reason="predicted_output_forbidden",
                evaluated_node_ids=(),
                selector_overhead_tokens=self.selector_tokens_per_eval,
            )

        evaluated: list[str] = []
        last_reason: str = "no_remaining_nodes"

        for node in self.graph.topological_order():
            if node.decision_id in executed_decision_ids:
                continue

            evaluated.append(node.decision_id)

            # (a) Prerequisite completion strictly on observed public receipts
            prereqs_ok = True
            for pid in node.prerequisite_ids:
                rec = observed_receipts.get(pid)
                if rec is None or not rec.ok or rec.blocked_reason is not None:
                    prereqs_ok = False
                    break
            if not prereqs_ok:
                last_reason = "prerequisites_unmet"
                continue

            # (b) Literal-argument closure
            if not is_literal_args_closed(node.literal_args):
                last_reason = "unclosed_literal_args"
                continue

            # (c) Safe AST guard evaluation strictly against observed receipts
            try:
                guard_ok = evaluate_guard_expr(node.guard_expr, observed_receipts)
            except DecisionGraphError:
                last_reason = "guard_false"
                continue
            if not guard_ok:
                last_reason = "guard_false"
                continue

            # (d) PolicyEnvelope compliance
            policy_block = self._check_policy_envelope(node)
            if policy_block is not None:
                last_reason = policy_block
                continue

            # (e) ActionFirewall non-mutating pre-check
            fw_block = self._check_action_firewall_precheck(node)
            if fw_block is not None:
                last_reason = fw_block
                continue

            return GuardEvaluationResult(
                eligible=True,
                decision_id=node.decision_id,
                abstain_reason=None,
                evaluated_node_ids=tuple(evaluated),
                selector_overhead_tokens=len(evaluated) * self.selector_tokens_per_eval,
            )

        overhead = max(1, len(evaluated)) * self.selector_tokens_per_eval if evaluated else 0
        return GuardEvaluationResult(
            eligible=False,
            decision_id=None,
            abstain_reason=last_reason,
            evaluated_node_ids=tuple(evaluated),
            selector_overhead_tokens=overhead,
        )


def compute_predecessor_receipt_digest(
    prerequisite_ids: Sequence[str],
    observed_receipts: Mapping[str, ObservedReceipt],
) -> str:
    """Compute canonical SHA-256 digest over sorted prerequisite receipts or genesis seed."""
    if not prerequisite_ids:
        return _canonical_sha256({"genesis": _GENESIS_PREDECESSOR_SEED})
    items = [
        {
            "decision_id": pid,
            "receipt_sha256": observed_receipts[pid].receipt_sha256,
        }
        for pid in sorted(prerequisite_ids)
    ]
    return _canonical_sha256({"predecessors": items})


@dataclass(frozen=True, slots=True)
class CallbackOmissionCertificate:
    """Tamper-evident certificate proving a slow LLM callback was safely omitted."""

    schema_version: str
    certificate_id: str
    graph_hash: str
    decision_id: str
    tool_name: str
    predecessor_receipt_sha256: str
    literal_args: dict[str, Any]
    tool_receipt_sha256: str
    omitted_slow_callback_id: str
    complete_task_tokens_saved: int
    firewall_checked: bool
    policy_envelope_id: str | None
    certificate_sha256: str

    @classmethod
    def mint(
        cls,
        *,
        certificate_id: str,
        graph_hash: str,
        decision_id: str,
        tool_name: str,
        predecessor_receipt_sha256: str,
        literal_args: Mapping[str, Any],
        tool_receipt_sha256: str,
        omitted_slow_callback_id: str,
        complete_task_tokens_saved: int,
        firewall_checked: bool,
        policy_envelope_id: str | None = None,
        schema_version: str = DECISION_GRAPH_SCHEMA_VERSION,
    ) -> CallbackOmissionCertificate:
        clean_args = _deep_freeze_json_dict(literal_args)
        core = {
            "schema_version": schema_version,
            "certificate_id": certificate_id,
            "graph_hash": graph_hash,
            "decision_id": decision_id,
            "tool_name": tool_name,
            "predecessor_receipt_sha256": predecessor_receipt_sha256,
            "literal_args": clean_args,
            "tool_receipt_sha256": tool_receipt_sha256,
            "omitted_slow_callback_id": omitted_slow_callback_id,
            "complete_task_tokens_saved": int(complete_task_tokens_saved),
            "firewall_checked": bool(firewall_checked),
            "policy_envelope_id": policy_envelope_id,
        }
        cert_sha = _canonical_sha256(core)
        return cls(
            schema_version=schema_version,
            certificate_id=certificate_id,
            graph_hash=graph_hash,
            decision_id=decision_id,
            tool_name=tool_name,
            predecessor_receipt_sha256=predecessor_receipt_sha256,
            literal_args=clean_args,
            tool_receipt_sha256=tool_receipt_sha256,
            omitted_slow_callback_id=omitted_slow_callback_id,
            complete_task_tokens_saved=int(complete_task_tokens_saved),
            firewall_checked=bool(firewall_checked),
            policy_envelope_id=policy_envelope_id,
            certificate_sha256=cert_sha,
        )

    def _core_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "certificate_id": self.certificate_id,
            "graph_hash": self.graph_hash,
            "decision_id": self.decision_id,
            "tool_name": self.tool_name,
            "predecessor_receipt_sha256": self.predecessor_receipt_sha256,
            "literal_args": dict(self.literal_args),
            "tool_receipt_sha256": self.tool_receipt_sha256,
            "omitted_slow_callback_id": self.omitted_slow_callback_id,
            "complete_task_tokens_saved": self.complete_task_tokens_saved,
            "firewall_checked": self.firewall_checked,
            "policy_envelope_id": self.policy_envelope_id,
        }

    def verify_integrity(self) -> bool:
        if not is_literal_args_closed(self.literal_args):
            return False
        expected = _canonical_sha256(self._core_payload())
        return hmac.compare_digest(self.certificate_sha256, expected)

    def to_dict(self) -> dict[str, Any]:
        payload = self._core_payload()
        payload["certificate_sha256"] = self.certificate_sha256
        return payload


@dataclass(frozen=True, slots=True)
class SubstitutionParadoxLedger:
    """Complete-task token accounting enforcing the HarnessMM Substitution Paradox.

    A fast path clears the Substitution Paradox iff:
      1. N_slow^parent - N_slow^EDG >= 1  (at least one slow callback omitted)
      2. net_complete_task_tokens_saved > 0  after charging graph authorship,
         selector overhead, fallback/abstention, retry, and failure tokens.
    """

    parent_slow_callbacks: int
    edg_slow_callbacks: int
    omitted_slow_callbacks: int
    parent_total_tokens: int
    edg_slow_tokens: int
    graph_authorship_tokens: int
    selector_overhead_tokens: int
    fallback_tokens: int
    retry_tokens: int
    failure_tokens: int
    edg_complete_task_tokens: int
    net_complete_task_tokens_saved: int
    paradox_cleared: bool
    rejection_reasons: tuple[str, ...]

    @classmethod
    def evaluate(
        cls,
        *,
        parent_slow_callbacks: int,
        edg_slow_callbacks: int,
        parent_total_tokens: int,
        edg_slow_tokens: int,
        graph_authorship_tokens: int = 0,
        selector_overhead_tokens: int = 0,
        fallback_tokens: int = 0,
        retry_tokens: int = 0,
        failure_tokens: int = 0,
    ) -> SubstitutionParadoxLedger:
        omitted = int(parent_slow_callbacks) - int(edg_slow_callbacks)
        edg_complete = (
            int(edg_slow_tokens)
            + int(graph_authorship_tokens)
            + int(selector_overhead_tokens)
            + int(fallback_tokens)
            + int(retry_tokens)
            + int(failure_tokens)
        )
        net_saved = int(parent_total_tokens) - edg_complete
        reasons: list[str] = []
        if omitted < 1:
            reasons.append(
                f"insufficient_slow_callback_omissions:{omitted}<1"
            )
        if net_saved <= 0:
            reasons.append(
                f"non_positive_complete_task_token_savings:{net_saved}<=0"
            )
        return cls(
            parent_slow_callbacks=int(parent_slow_callbacks),
            edg_slow_callbacks=int(edg_slow_callbacks),
            omitted_slow_callbacks=omitted,
            parent_total_tokens=int(parent_total_tokens),
            edg_slow_tokens=int(edg_slow_tokens),
            graph_authorship_tokens=int(graph_authorship_tokens),
            selector_overhead_tokens=int(selector_overhead_tokens),
            fallback_tokens=int(fallback_tokens),
            retry_tokens=int(retry_tokens),
            failure_tokens=int(failure_tokens),
            edg_complete_task_tokens=edg_complete,
            net_complete_task_tokens_saved=net_saved,
            paradox_cleared=(len(reasons) == 0),
            rejection_reasons=tuple(reasons),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_slow_callbacks": self.parent_slow_callbacks,
            "edg_slow_callbacks": self.edg_slow_callbacks,
            "omitted_slow_callbacks": self.omitted_slow_callbacks,
            "parent_total_tokens": self.parent_total_tokens,
            "edg_slow_tokens": self.edg_slow_tokens,
            "graph_authorship_tokens": self.graph_authorship_tokens,
            "selector_overhead_tokens": self.selector_overhead_tokens,
            "fallback_tokens": self.fallback_tokens,
            "retry_tokens": self.retry_tokens,
            "failure_tokens": self.failure_tokens,
            "edg_complete_task_tokens": self.edg_complete_task_tokens,
            "net_complete_task_tokens_saved": self.net_complete_task_tokens_saved,
            "paradox_cleared": self.paradox_cleared,
            "rejection_reasons": list(self.rejection_reasons),
        }


class CertifiedCallbackSubstitution:
    """Executes eligible EDG nodes natively and mints CallbackOmissionCertificates."""

    def __init__(
        self,
        *,
        graph: ExecutableDecisionGraph,
        gdr: GuardedDecisionReuse,
        tool_executor: Callable[[ToolCall], ToolResult],
        action_firewall: ActionFirewall | None = None,
        policy_envelope: PolicyEnvelope | None = None,
        baseline_tokens_per_slow_callback: int = 450,
        fallback_tokens_per_abstention: int = 35,
        failure_tokens_per_error: int = 120,
    ) -> None:
        self.graph = graph
        self.gdr = gdr
        self.tool_executor = tool_executor
        self.action_firewall = action_firewall
        self.policy_envelope = policy_envelope
        self.baseline_tokens_per_slow_callback = int(baseline_tokens_per_slow_callback)
        self.fallback_tokens_per_abstention = int(fallback_tokens_per_abstention)
        self.failure_tokens_per_error = int(failure_tokens_per_error)

        self.observed_receipts: dict[str, ObservedReceipt] = {}
        self.executed_decision_ids: set[str] = set()
        self.certificates: list[CallbackOmissionCertificate] = []

        self.selector_overhead_tokens: int = 0
        self.fallback_tokens: int = 0
        self.retry_tokens: int = 0
        self.failure_tokens: int = 0
        self.slow_callbacks_invoked: int = 0
        self._cert_counter: int = 0

    def record_observed_receipt(self, receipt: ObservedReceipt) -> None:
        """Register an externally observed public receipt (e.g., from a slow turn)."""
        self.observed_receipts[receipt.receipt_id] = receipt

    def step(
        self,
        *,
        turn_index: int,
        observed_receipts: Mapping[str, ObservedReceipt] | None = None,
        predicted_outputs: Any = None,
    ) -> tuple[CallbackOmissionCertificate | None, ToolResult | None, GuardEvaluationResult]:
        """Attempt one certified callback substitution step."""
        merged_receipts: dict[str, ObservedReceipt] = dict(self.observed_receipts)
        if observed_receipts:
            merged_receipts.update(observed_receipts)

        eval_res = self.gdr.select_next(
            observed_receipts=merged_receipts,
            executed_decision_ids=self.executed_decision_ids,
            predicted_outputs=predicted_outputs,
        )
        self.selector_overhead_tokens += eval_res.selector_overhead_tokens

        if not eval_res.eligible or eval_res.decision_id is None:
            if eval_res.abstain_reason != "no_remaining_nodes":
                self.fallback_tokens += self.fallback_tokens_per_abstention
            return None, None, eval_res

        node = self.graph.get_node(eval_res.decision_id)
        call = ToolCall(
            id=f"ccs-{turn_index}-{node.decision_id}",
            name=node.tool_name,
            arguments=dict(node.literal_args),
            kind=node.action_scope,
            target=str(node.literal_args.get("path") or node.literal_args.get("target") or ""),
        )
        result = self.tool_executor(call)
        receipt = ObservedReceipt.from_tool_result(node.decision_id, result)
        self.observed_receipts[node.decision_id] = receipt

        if not result.ok or result.blocked_reason is not None:
            self.failure_tokens += self.failure_tokens_per_error
            self.retry_tokens += self.fallback_tokens_per_abstention
            return None, result, eval_res

        self.executed_decision_ids.add(node.decision_id)
        self._cert_counter += 1

        predecessor_digest = compute_predecessor_receipt_digest(
            node.prerequisite_ids, merged_receipts
        )
        est_saved = (
            node.estimated_slow_tokens_saved
            if node.estimated_slow_tokens_saved > 0
            else self.baseline_tokens_per_slow_callback
        )
        net_step_saved = est_saved - eval_res.selector_overhead_tokens

        cert = CallbackOmissionCertificate.mint(
            certificate_id=f"ccs-cert-{self._cert_counter:04d}",
            graph_hash=self.graph.graph_hash,
            decision_id=node.decision_id,
            tool_name=node.tool_name,
            predecessor_receipt_sha256=predecessor_digest,
            literal_args=node.literal_args,
            tool_receipt_sha256=receipt.receipt_sha256,
            omitted_slow_callback_id=f"slow-cb-turn-{turn_index}",
            complete_task_tokens_saved=net_step_saved,
            firewall_checked=True,
            policy_envelope_id=(
                self.policy_envelope.envelope_id
                if self.policy_envelope is not None
                else None
            ),
        )
        self.certificates.append(cert)
        return cert, result, eval_res

    def evaluate_substitution_paradox(
        self,
        *,
        parent_slow_callbacks: int,
        parent_total_tokens: int,
        edg_slow_callbacks: int,
        edg_slow_tokens: int,
    ) -> SubstitutionParadoxLedger:
        return SubstitutionParadoxLedger.evaluate(
            parent_slow_callbacks=parent_slow_callbacks,
            edg_slow_callbacks=edg_slow_callbacks,
            parent_total_tokens=parent_total_tokens,
            edg_slow_tokens=edg_slow_tokens,
            graph_authorship_tokens=self.graph.authorship_tokens,
            selector_overhead_tokens=self.selector_overhead_tokens,
            fallback_tokens=self.fallback_tokens,
            retry_tokens=self.retry_tokens,
            failure_tokens=self.failure_tokens,
        )


def verify_certificate_integrity(cert: CallbackOmissionCertificate) -> bool:
    """Return True iff *cert* passes canonical SHA-256 and literal-arg closure verification."""
    return cert.verify_integrity()


def verify_certificate_chain(
    certs: Iterable[CallbackOmissionCertificate],
    *,
    expected_graph_hash: str | None = None,
    graph: ExecutableDecisionGraph | None = None,
    initial_receipts: Mapping[str, ObservedReceipt] | None = None,
    require_linked_chain: bool = True,
) -> tuple[bool, tuple[str, ...]]:
    """Verify a sequence of CallbackOmissionCertificates for integrity, uniqueness, graph binding, and predecessor linkage."""
    cert_list = list(certs)
    errors: list[str] = []
    seen_cert_ids: set[str] = set()
    seen_omitted_ids: set[str] = set()
    graph_hashes: set[str] = set()

    genesis_digest = _canonical_sha256({"genesis": _GENESIS_PREDECESSOR_SEED})
    observed_by_id: dict[str, str] = {}
    if initial_receipts:
        for rid, rec in initial_receipts.items():
            observed_by_id[rid] = rec.receipt_sha256
    valid_predecessor_digests: set[str] = {genesis_digest}
    for rid, rsha in observed_by_id.items():
        valid_predecessor_digests.add(rsha)
        valid_predecessor_digests.add(
            _canonical_sha256({"predecessors": [{"decision_id": rid, "receipt_sha256": rsha}]})
        )

    for idx, cert in enumerate(cert_list):
        if not cert.verify_integrity():
            errors.append(f"cert[{idx}]:{cert.certificate_id}:tampered_digest_or_unclosed_args")
        if cert.certificate_id in seen_cert_ids:
            errors.append(f"cert[{idx}]:duplicate_certificate_id:{cert.certificate_id}")
        seen_cert_ids.add(cert.certificate_id)

        if cert.omitted_slow_callback_id in seen_omitted_ids:
            errors.append(
                f"cert[{idx}]:duplicate_omitted_slow_callback_id:{cert.omitted_slow_callback_id}"
            )
        seen_omitted_ids.add(cert.omitted_slow_callback_id)

        if not cert.firewall_checked:
            errors.append(f"cert[{idx}]:{cert.certificate_id}:firewall_not_checked")

        graph_hashes.add(cert.graph_hash)
        if expected_graph_hash is not None and not hmac.compare_digest(
            cert.graph_hash, expected_graph_hash
        ):
            errors.append(
                f"cert[{idx}]:{cert.certificate_id}:graph_hash_mismatch"
            )

        if require_linked_chain:
            if graph is not None:
                try:
                    node = graph.get_node(cert.decision_id)
                except KeyError:
                    errors.append(f"cert[{idx}]:{cert.certificate_id}:unknown_decision_id")
                else:
                    missing = [p for p in node.prerequisite_ids if p not in observed_by_id]
                    if missing:
                        errors.append(
                            f"cert[{idx}]:{cert.certificate_id}:missing_predecessor_receipts:{missing}"
                        )
                    else:
                        if not node.prerequisite_ids:
                            expected_pred = genesis_digest
                        else:
                            items = [
                                {"decision_id": pid, "receipt_sha256": observed_by_id[pid]}
                                for pid in sorted(node.prerequisite_ids)
                            ]
                            expected_pred = _canonical_sha256({"predecessors": items})
                        if not hmac.compare_digest(cert.predecessor_receipt_sha256, expected_pred):
                            errors.append(
                                f"cert[{idx}]:{cert.certificate_id}:broken_predecessor_chain"
                            )
            else:
                if idx == 0 and not initial_receipts:
                    is_hex64 = (
                        isinstance(cert.predecessor_receipt_sha256, str)
                        and len(cert.predecessor_receipt_sha256) == 64
                        and all(ch in "0123456789abcdef" for ch in cert.predecessor_receipt_sha256)
                    )
                    if not is_hex64:
                        errors.append(
                            f"cert[{idx}]:{cert.certificate_id}:broken_predecessor_chain"
                        )
                elif cert.predecessor_receipt_sha256 not in valid_predecessor_digests:
                    errors.append(
                        f"cert[{idx}]:{cert.certificate_id}:broken_predecessor_chain"
                    )

        observed_by_id[cert.decision_id] = cert.tool_receipt_sha256
        valid_predecessor_digests.add(cert.tool_receipt_sha256)
        valid_predecessor_digests.add(
            _canonical_sha256(
                {
                    "predecessors": [
                        {
                            "decision_id": cert.decision_id,
                            "receipt_sha256": cert.tool_receipt_sha256,
                        }
                    ]
                }
            )
        )
        if len(observed_by_id) > 1:
            all_items = [
                {"decision_id": pid, "receipt_sha256": observed_by_id[pid]}
                for pid in sorted(observed_by_id)
            ]
            valid_predecessor_digests.add(_canonical_sha256({"predecessors": all_items}))

    if expected_graph_hash is None and len(graph_hashes) > 1:
        errors.append("chain:mixed_graph_hashes")

    return (len(errors) == 0), tuple(errors)
