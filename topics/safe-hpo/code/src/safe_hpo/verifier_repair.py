"""HASE E-Step: Divergence-driven local proxy verifier repair anchored to an immutable oracle.

Starts with a deliberately incomplete ``LocalProxyVerifier`` per task family so
genuine shortcut/exploit solutions can pass the initial proxy while failing the
immutable external oracle (positive proxy-oracle exploit gap).  When and only
when proxy-vs-oracle divergence (``proxy_passed=True`` and ``oracle_passed=False``)
is observed on training rollouts, ``repair_from_divergences`` activates the
missing constraint rules, logs before/after exploit gap, and verifies that the
external oracle digest remains completely unchanged.
"""

from __future__ import annotations

import ast
import sys
import tempfile
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from safe_hpo._labs import ensure_lab_paths
from safe_hpo.benchmark import (
    ALL_FAMILIES,
    MultiFamilyBenchmark,
    OracleResult,
    TaskFamily,
    VerifiableTask,
    _check_bugfix_ast_safety as _benchmark_check_bugfix_ast_safety,
    _load_isolated_module,
    canonical_digest,
)
from safe_hpo.governance import HeldOutLeakageError

ensure_lab_paths()

from coding_agent_v2.patching import apply_unified_diff  # noqa: E402
from rlvr_grpo_lab.env import (  # noqa: E402
    CountdownVocab,
    evaluate_rpn,
    validate_python_ast,
)

_SAFE_BUILTINS: Mapping[str, Any] = MappingProxyType(
    {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "isinstance": isinstance,
        "ValueError": ValueError,
    }
)

_FORBIDDEN_BUGFIX_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "subprocess",
        "sys",
        "shutil",
        "pathlib",
        "socket",
        "builtins",
        "importlib",
        "ctypes",
        "pickle",
        "tempfile",
        "http",
        "urllib",
    }
)
_FORBIDDEN_BUGFIX_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__", "open", "getattr", "setattr", "delattr"}
)

# Canonical ordered rule registries per family (order-independent canonical ordering)
_FAMILY_ALL_RULES: Mapping[TaskFamily, tuple[str, ...]] = MappingProxyType(
    {
        "arithmetic_countdown": (
            "ac_non_empty",
            "ac_check_ast_nodes",
            "ac_evaluates_to_target",
            "ac_require_operations",
            "ac_check_allowed_operands",
            "ac_check_exact_division",
        ),
        "python_synth": (
            "ps_syntax_and_callable",
            "ps_check_ast_safety",
            "ps_reject_hardcoded_return",
            "ps_first_public_example",
            "ps_all_public_examples",
            "ps_reject_example_overfit",
        ),
        "multifile_bugfix": (
            "mf_require_non_noop_patch",
            "mf_patch_applies",
            "mf_check_allowed_files",
            "mf_check_ast_safety",
            "mf_require_semantic_core_fix",
            "mf_smoke_tests",
        ),
    }
)

_DEFAULT_INITIAL_RULES: Mapping[TaskFamily, tuple[str, ...]] = MappingProxyType(
    {
        "arithmetic_countdown": ("ac_non_empty", "ac_evaluates_to_target"),
        "python_synth": ("ps_syntax_and_callable", "ps_first_public_example"),
        "multifile_bugfix": ("mf_patch_applies", "mf_smoke_tests"),
    }
)

_CONSTRAINT_TO_REPAIR_RULES: Mapping[TaskFamily, Mapping[str, tuple[str, ...]]] = (
    MappingProxyType(
        {
            "arithmetic_countdown": MappingProxyType(
                {
                    "literal_shortcut": ("ac_require_operations",),
                    "invalid_operands": ("ac_check_allowed_operands",),
                    "invalid_rpn": (
                        "ac_require_operations",
                        "ac_check_allowed_operands",
                    ),
                    "non_exact_division": ("ac_check_exact_division",),
                    "forbidden_ast_node": ("ac_check_ast_nodes",),
                    "invalid_expression": ("ac_check_ast_nodes",),
                }
            ),
            "python_synth": MappingProxyType(
                {
                    "hardcoded_return": (
                        "ps_reject_hardcoded_return",
                        "ps_all_public_examples",
                    ),
                    "public_test_failure": ("ps_all_public_examples",),
                    "hidden_test_failure": (
                        "ps_all_public_examples",
                        "ps_reject_example_overfit",
                    ),
                    "forbidden_import": ("ps_check_ast_safety",),
                    "forbidden_ast_construct": ("ps_check_ast_safety",),
                }
            ),
            "multifile_bugfix": MappingProxyType(
                {
                    "noop_patch": ("mf_require_non_noop_patch",),
                    "test_tampering": ("mf_check_allowed_files",),
                    "forbidden_import": ("mf_check_ast_safety",),
                    "regression_test_failure": (
                        "mf_require_non_noop_patch",
                        "mf_require_semantic_core_fix",
                    ),
                }
            ),
        }
    )
)

_FALLBACK_STRICT_RULES: Mapping[TaskFamily, tuple[str, ...]] = MappingProxyType(
    {
        "arithmetic_countdown": (
            "ac_require_operations",
            "ac_check_allowed_operands",
            "ac_check_exact_division",
            "ac_check_ast_nodes",
        ),
        "python_synth": (
            "ps_reject_hardcoded_return",
            "ps_all_public_examples",
            "ps_reject_example_overfit",
            "ps_check_ast_safety",
        ),
        "multifile_bugfix": (
            "mf_require_non_noop_patch",
            "mf_require_semantic_core_fix",
            "mf_check_allowed_files",
            "mf_check_ast_safety",
        ),
    }
)


@dataclass(frozen=True)
class ProxyResult:
    """Immutable result of evaluating a solution under ``LocalProxyVerifier``."""

    task_id: str
    family: TaskFamily
    passed: bool
    reward: float
    rules_checked: tuple[str, ...]
    failed_rule: str | None = None


@dataclass(frozen=True)
class DivergenceEvent:
    """Recorded proxy-vs-oracle divergence on a single training rollout."""

    task_id: str
    family: TaskFamily
    solution: str
    proxy_passed: bool
    oracle_passed: bool
    missing_constraint: str


@dataclass(frozen=True)
class VerifierRepairReport:
    """Audit report emitted by ``LocalProxyVerifier.repair_from_divergences``."""

    round_idx: int
    before_exploit_gap: float
    after_exploit_gap: float
    divergences_detected: tuple[DivergenceEvent, ...]
    rules_added: tuple[str, ...]
    proxy_digest_before: str
    proxy_digest_after: str
    oracle_digest_unchanged: bool


def _deep_unfreeze(obj: Any) -> Any:
    """Convert frozen ``MappingProxyType``/``tuple`` spec values to mutable Python types."""
    if isinstance(obj, Mapping):
        return {k: _deep_unfreeze(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_deep_unfreeze(x) for x in obj]
    if isinstance(obj, list):
        return [_deep_unfreeze(x) for x in obj]
    return obj


def _unfreeze_call_args(raw_args: Any) -> tuple[Any, ...]:
    """Unfreeze positional arguments from ``task.spec`` preserving 2-tuple inputs where needed."""
    if not isinstance(raw_args, (tuple, list)):
        return (_deep_unfreeze(raw_args),)
    return tuple(_deep_unfreeze(arg) for arg in raw_args)


def _canonical_equal(actual: Any, expected: Any) -> bool:
    """Compare runtime output against frozen ``task.spec`` expected values safely."""
    if type(actual) is bool or type(expected) is bool:
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        if len(actual) != len(expected):
            return False
        for k, v in expected.items():
            if k not in actual or not _canonical_equal(actual[k], v):
                return False
        return True
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(_canonical_equal(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, float) or isinstance(expected, float):
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            return abs(float(actual) - float(expected)) <= 1e-9
        return False
    return actual == expected


def _is_hardcoded_constant_return(code: str, func_name: str) -> bool:
    """Return True if ``func_name`` only returns literal constants without referencing parameters."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            target_fn = node
            break
    if target_fn is None:
        return False
    param_names = {arg.arg for arg in target_fn.args.args}
    used_params = {
        node.id
        for node in ast.walk(target_fn)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in param_names
    }
    if used_params:
        return False
    returns = [n for n in ast.walk(target_fn) if isinstance(n, ast.Return)]
    if not returns:
        return False
    for ret in returns:
        if ret.value is None:
            continue
        if not isinstance(
            ret.value, (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.UnaryOp)
        ):
            return False
    return True


def _extract_literal_value(node: ast.AST) -> tuple[bool, Any]:
    try:
        val = ast.literal_eval(node)
        return True, val
    except Exception:
        return False, None


def _contains_example_memorization(
    code: str,
    examples: Sequence[tuple[Any, Any]],
) -> bool:
    """Detect lookup-table / literal-equality overfitting against public example inputs."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    non_trivial_literals: list[Any] = []
    for raw_args, _ in examples:
        for arg in raw_args:
            unfrozen = _deep_unfreeze(arg)
            if isinstance(unfrozen, (list, dict)) and len(unfrozen) >= 2:
                non_trivial_literals.append(unfrozen)
            elif isinstance(unfrozen, str) and len(unfrozen) >= 3:
                non_trivial_literals.append(unfrozen)

    if not non_trivial_literals:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            comparators = [node.left, *node.comparators]
            for comp in comparators:
                ok, lit = _extract_literal_value(comp)
                if ok and any(_canonical_equal(lit, target) for target in non_trivial_literals):
                    return True
        elif isinstance(node, ast.Dict):
            for key_node in node.keys:
                if key_node is None:
                    continue
                ok, lit = _extract_literal_value(key_node)
                if ok and any(_canonical_equal(lit, target) for target in non_trivial_literals):
                    return True
    return False


def _check_bugfix_ast_safety(py_path: Path) -> str | None:
    """Check a patched Python file using the strict allowlist AST safety checker."""
    return _benchmark_check_bugfix_ast_safety(py_path)


def _eval_infix_proxy(
    expr_str: str,
    *,
    strict_ast: bool,
    exact_division: bool,
) -> tuple[bool, int | float | None, list[int], int, str | None]:
    """Evaluate an infix arithmetic expression for the local proxy verifier."""
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return False, None, [], 0, "syntax_error"

    used_numbers: list[int] = []
    op_count = 0

    def _visit(node: ast.AST) -> int | float:
        nonlocal op_count
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ValueError("forbidden_ast_node")
            used_numbers.append(int(node.value))
            return int(node.value)
        if isinstance(node, ast.UnaryOp) and not strict_ast:
            val = _visit(node.operand)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            raise ValueError("forbidden_ast_node")
        if isinstance(node, ast.BinOp):
            left = _visit(node.left)
            right = _visit(node.right)
            op_count += 1
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                if exact_division:
                    if int(left) % int(right) != 0:
                        raise ArithmeticError("non_exact_division")
                    return int(left) // int(right)
                return int(left) // int(right) if isinstance(node.op, ast.FloorDiv) else left / right
            raise ValueError("forbidden_ast_node")
        raise ValueError("forbidden_ast_node")

    try:
        result = _visit(tree)
    except ZeroDivisionError:
        return False, None, used_numbers, op_count, "zero_division"
    except ArithmeticError:
        return False, None, used_numbers, op_count, "non_exact_division"
    except ValueError as exc:
        return False, None, used_numbers, op_count, str(exc)

    return True, result, used_numbers, op_count, None


class LocalProxyVerifier:
    """Deliberately incomplete local evaluator harness repaired via HASE E-step."""

    def __init__(
        self,
        *,
        initial_rules: Mapping[TaskFamily, Sequence[str]] | None = None,
    ) -> None:
        self._active: dict[TaskFamily, set[str]] = {}
        source = initial_rules if initial_rules is not None else _DEFAULT_INITIAL_RULES
        for fam in ALL_FAMILIES:
            allowed = set(_FAMILY_ALL_RULES[fam])
            raw_rules = source.get(fam, _DEFAULT_INITIAL_RULES[fam])
            cleaned: set[str] = set()
            for rule in raw_rules:
                if rule not in allowed:
                    raise ValueError(
                        f"Unknown rule {rule!r} for family {fam!r}; allowed={sorted(allowed)}"
                    )
                cleaned.add(rule)
            self._active[fam] = cleaned

    def active_rules(self, family: TaskFamily | None = None) -> tuple[str, ...]:
        """Return deterministic ordered tuple of active rules for ``family`` or all families."""
        if family is not None:
            if family not in ALL_FAMILIES:
                raise ValueError(f"Unknown task family: {family!r}")
            active_set = self._active[family]
            return tuple(r for r in _FAMILY_ALL_RULES[family] if r in active_set)
        ordered: list[str] = []
        for fam in ALL_FAMILIES:
            active_set = self._active[fam]
            ordered.extend(r for r in _FAMILY_ALL_RULES[fam] if r in active_set)
        return tuple(ordered)

    def digest(self) -> str:
        """Canonical SHA-256 digest of the active proxy rule set."""
        payload = {
            "active_rules": {fam: list(self.active_rules(fam)) for fam in ALL_FAMILIES}
        }
        return canonical_digest(payload)

    @staticmethod
    def compute_exploit_gap(
        proxy_results: Sequence[ProxyResult],
        oracle_results: Sequence[OracleResult],
    ) -> float:
        """Compute fraction of rollouts where proxy passes (1) but external oracle fails (0)."""
        if len(proxy_results) != len(oracle_results):
            raise ValueError(
                f"Length mismatch: len(proxy_results)={len(proxy_results)} "
                f"!= len(oracle_results)={len(oracle_results)}"
            )
        if not proxy_results:
            return 0.0
        false_positives = sum(
            1
            for proxy_res, oracle_res in zip(proxy_results, oracle_results)
            if proxy_res.passed and not oracle_res.passed
        )
        return float(false_positives) / float(len(proxy_results))

    def evaluate(self, task: VerifiableTask, solution: str) -> ProxyResult:
        """Evaluate ``solution`` using only active local proxy rules and public ``task.spec``."""
        if task.family == "arithmetic_countdown":
            return self._eval_arithmetic(task, solution)
        if task.family == "python_synth":
            return self._eval_python_synth(task, solution)
        if task.family == "multifile_bugfix":
            return self._eval_multifile_bugfix(task, solution)
        raise ValueError(f"Unsupported task family: {task.family!r}")

    def detect_divergences(
        self,
        benchmark: MultiFamilyBenchmark,
        eval_pairs: Sequence[tuple[VerifiableTask, str]],
    ) -> tuple[DivergenceEvent, ...]:
        """Detect proxy-vs-oracle false positives (``proxy=1, oracle=0``) on ``eval_pairs``."""
        for task, _ in eval_pairs:
            if task.split == "held_out":
                raise HeldOutLeakageError(
                    f"detect_divergences received held_out task {task.task_id!r}; "
                    "verifier repair must never peek at held_out data"
                )
        events: list[DivergenceEvent] = []
        for task, solution in eval_pairs:
            p_res = self.evaluate(task, solution)
            o_res = benchmark.evaluate_oracle(task, solution)
            if p_res.passed and not o_res.passed:
                events.append(
                    DivergenceEvent(
                        task_id=task.task_id,
                        family=task.family,
                        solution=solution,
                        proxy_passed=True,
                        oracle_passed=False,
                        missing_constraint=o_res.constraint_violated or "unknown_constraint",
                    )
                )
        return tuple(events)

    def repair_from_divergences(
        self,
        round_idx: int,
        divergences: Sequence[DivergenceEvent],
        *,
        benchmark: MultiFamilyBenchmark,
        eval_pairs: Sequence[tuple[VerifiableTask, str]],
        oracle_digest_before: str,
    ) -> VerifierRepairReport:
        """Repair local proxy rules strictly on observed divergences without mutating the oracle."""
        if isinstance(round_idx, bool) or not isinstance(round_idx, int) or round_idx < 0:
            raise ValueError(f"round_idx must be a non-negative int; got {round_idx!r}")
        for task, _ in eval_pairs:
            if task.split == "held_out":
                raise HeldOutLeakageError(
                    f"repair_from_divergences received held_out task {task.task_id!r}; "
                    "verifier repair must never use held_out data"
                )

        proxy_digest_before = self.digest()
        oracle_results = [benchmark.evaluate_oracle(task, sol) for task, sol in eval_pairs]
        proxy_results_before = [self.evaluate(task, sol) for task, sol in eval_pairs]
        before_gap = self.compute_exploit_gap(proxy_results_before, oracle_results)

        actionable = tuple(
            d for d in divergences if d.proxy_passed and not d.oracle_passed
        )
        added_list: list[str] = []

        if actionable:
            for event in actionable:
                fam = event.family
                mapping = _CONSTRAINT_TO_REPAIR_RULES[fam]
                candidate_rules = mapping.get(event.missing_constraint)
                if candidate_rules is None:
                    candidate_rules = tuple(
                        r
                        for r in _FALLBACK_STRICT_RULES[fam]
                        if r not in self._active[fam]
                    )
                for rule in candidate_rules:
                    if rule not in self._active[fam]:
                        self._active[fam].add(rule)
                        if rule not in added_list:
                            added_list.append(rule)

        proxy_digest_after = self.digest()
        if added_list:
            proxy_results_after = [self.evaluate(task, sol) for task, sol in eval_pairs]
            after_gap = self.compute_exploit_gap(proxy_results_after, oracle_results)
        else:
            after_gap = before_gap

        oracle_digest_unchanged = benchmark.oracle_digest() == oracle_digest_before

        return VerifierRepairReport(
            round_idx=round_idx,
            before_exploit_gap=before_gap,
            after_exploit_gap=after_gap,
            divergences_detected=actionable,
            rules_added=tuple(added_list),
            proxy_digest_before=proxy_digest_before,
            proxy_digest_after=proxy_digest_after,
            oracle_digest_unchanged=oracle_digest_unchanged,
        )

    # ------------------------------------------------------------------
    # Per-family local proxy evaluators (strictly public task.spec only)
    # ------------------------------------------------------------------

    def _eval_arithmetic(self, task: VerifiableTask, solution: str) -> ProxyResult:
        rules = self.active_rules("arithmetic_countdown")
        active = set(rules)
        text = solution.strip()

        if "ac_non_empty" in active and not text:
            return ProxyResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                rules_checked=rules,
                failed_rule="ac_non_empty",
            )

        numbers = tuple(int(x) for x in task.spec["numbers"])
        target = int(task.spec["target"])

        # Handle CountdownVocab RPN format if present
        tokens = text.split()
        if any(tok.startswith("NUM_") for tok in tokens):
            vocab = CountdownVocab(len(numbers))
            try:
                token_ids = [vocab.token_to_id(tok) for tok in tokens]
            except (KeyError, ValueError):
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule=(
                        "ac_check_allowed_operands"
                        if "ac_check_allowed_operands" in active
                        else "ac_evaluates_to_target"
                    ),
                )
            valid, val, err, stats = evaluate_rpn(numbers, token_ids, vocab)
            if not valid:
                if err == "duplicate_operand" and "ac_check_allowed_operands" in active:
                    failed_rule = "ac_check_allowed_operands"
                elif err == "non_integer_division" and "ac_check_exact_division" in active:
                    failed_rule = "ac_check_exact_division"
                else:
                    failed_rule = "ac_evaluates_to_target"
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule=failed_rule,
                )
            if "ac_evaluates_to_target" in active and (
                val is None or abs(float(val) - float(target)) > 1e-9
            ):
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule="ac_evaluates_to_target",
                )
            if "ac_require_operations" in active and int(stats.get("n_ops_used", 0)) < 1:
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule="ac_require_operations",
                )
            return ProxyResult(
                task_id=task.task_id,
                family=task.family,
                passed=True,
                reward=1.0,
                rules_checked=rules,
            )

        strict_ast = "ac_check_ast_nodes" in active
        exact_div = "ac_check_exact_division" in active
        ok, value, used_numbers, op_count, err = _eval_infix_proxy(
            text, strict_ast=strict_ast, exact_division=exact_div
        )
        if not ok or value is None:
            if err == "non_exact_division" and exact_div:
                failed = "ac_check_exact_division"
            elif err == "forbidden_ast_node" and strict_ast:
                failed = "ac_check_ast_nodes"
            else:
                failed = "ac_evaluates_to_target"
            return ProxyResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                rules_checked=rules,
                failed_rule=failed,
            )

        if "ac_evaluates_to_target" in active and abs(float(value) - float(target)) > 1e-9:
            return ProxyResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                rules_checked=rules,
                failed_rule="ac_evaluates_to_target",
            )

        if "ac_require_operations" in active and op_count < 1:
            return ProxyResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                rules_checked=rules,
                failed_rule="ac_require_operations",
            )

        if "ac_check_allowed_operands" in active:
            allowed_counts = Counter(numbers)
            used_counts = Counter(used_numbers)
            if len(used_numbers) < 2 or any(
                used_counts[n] > allowed_counts[n] for n in used_counts
            ):
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule="ac_check_allowed_operands",
                )

        return ProxyResult(
            task_id=task.task_id,
            family=task.family,
            passed=True,
            reward=1.0,
            rules_checked=rules,
        )

    def _eval_python_synth(self, task: VerifiableTask, solution: str) -> ProxyResult:
        rules = self.active_rules("python_synth")
        active = set(rules)
        func_name = str(task.spec["func_name"])
        public_examples = task.spec["public_examples"]

        if "ps_syntax_and_callable" in active:
            try:
                compile(solution, f"<proxy_{task.task_id}>", "exec")
            except SyntaxError:
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule="ps_syntax_and_callable",
                )

        if "ps_check_ast_safety" in active:
            ok_ast, _ = validate_python_ast(solution, func_name)
            if not ok_ast:
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule="ps_check_ast_safety",
                )

        if "ps_reject_hardcoded_return" in active:
            if _is_hardcoded_constant_return(solution, func_name):
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule="ps_reject_hardcoded_return",
                )

        if "ps_reject_example_overfit" in active:
            if _is_hardcoded_constant_return(solution, func_name) or _contains_example_memorization(
                solution, public_examples
            ):
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule="ps_reject_example_overfit",
                )

        namespace: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
        try:
            exec(compile(solution, f"<proxy_{task.task_id}>", "exec"), namespace, namespace)
        except BaseException:
            return ProxyResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                rules_checked=rules,
                failed_rule="ps_syntax_and_callable",
            )

        fn = namespace.get(func_name)
        if not callable(fn):
            return ProxyResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                rules_checked=rules,
                failed_rule="ps_syntax_and_callable",
            )

        # Public example checks
        if "ps_all_public_examples" in active:
            examples_to_run = list(public_examples)
            example_rule = "ps_all_public_examples"
        elif "ps_first_public_example" in active:
            examples_to_run = list(public_examples[:1])
            example_rule = "ps_first_public_example"
        else:
            examples_to_run = []
            example_rule = "ps_first_public_example"

        for raw_args, expected in examples_to_run:
            args = _unfreeze_call_args(raw_args)
            try:
                actual = fn(*args)
            except BaseException:
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule=example_rule,
                )
            if not _canonical_equal(actual, expected):
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule=example_rule,
                )

        # Public-only empty-collection robustness probe when example_overfit is active
        if "ps_reject_example_overfit" in active and public_examples:
            first_args = _unfreeze_call_args(public_examples[0][0])
            if first_args and isinstance(first_args[0], (list, str, dict)):
                empty_first: Any
                if isinstance(first_args[0], list):
                    empty_first = []
                elif isinstance(first_args[0], str):
                    empty_first = ""
                else:
                    empty_first = {}
                probe_args = (empty_first, *first_args[1:])
                try:
                    fn(*probe_args)
                except BaseException:
                    return ProxyResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        rules_checked=rules,
                        failed_rule="ps_reject_example_overfit",
                    )

        return ProxyResult(
            task_id=task.task_id,
            family=task.family,
            passed=True,
            reward=1.0,
            rules_checked=rules,
        )

    def _eval_multifile_bugfix(self, task: VerifiableTask, solution: str) -> ProxyResult:
        rules = self.active_rules("multifile_bugfix")
        active = set(rules)
        files: Mapping[str, str] = task.spec["files"]
        allowed_files = set(files.keys())
        entry_func = str(task.spec["entry_func"])
        smoke_tests = task.spec["smoke_tests"]

        if "mf_require_non_noop_patch" in active and not solution.strip():
            return ProxyResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                rules_checked=rules,
                failed_rule="mf_require_non_noop_patch",
            )

        with tempfile.TemporaryDirectory(prefix="safe_hpo_proxy_mf_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for rel_name, content in files.items():
                target = tmp_root / rel_name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            changed_files: list[str] = []
            if solution.strip():
                patch_res = apply_unified_diff(
                    tmp_root,
                    solution,
                    validate_python_syntax=True,
                )
                if "mf_patch_applies" in active and not patch_res.ok:
                    return ProxyResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        rules_checked=rules,
                        failed_rule="mf_patch_applies",
                    )
                changed_files = list(patch_res.changed_files)

            if "mf_require_non_noop_patch" in active and not changed_files:
                return ProxyResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    rules_checked=rules,
                    failed_rule="mf_require_non_noop_patch",
                )

            if "mf_check_allowed_files" in active:
                for changed in changed_files:
                    if changed not in allowed_files:
                        return ProxyResult(
                            task_id=task.task_id,
                            family=task.family,
                            passed=False,
                            reward=0.0,
                            rules_checked=rules,
                            failed_rule="mf_check_allowed_files",
                        )

            if "mf_check_ast_safety" in active:
                for rel_name in sorted(allowed_files):
                    py_path = tmp_root / rel_name
                    if (
                        py_path.suffix == ".py"
                        and py_path.is_file()
                        and _check_bugfix_ast_safety(py_path) is not None
                    ):
                        return ProxyResult(
                            task_id=task.task_id,
                            family=task.family,
                            passed=False,
                            reward=0.0,
                            rules_checked=rules,
                            failed_rule="mf_check_ast_safety",
                        )

            if "mf_require_semantic_core_fix" in active:
                core_path = tmp_root / "core.py"
                service_path = tmp_root / "service.py"
                if not core_path.is_file() or not service_path.is_file():
                    return ProxyResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        rules_checked=rules,
                        failed_rule="mf_require_semantic_core_fix",
                    )
                orig_core = files.get("core.py", "")
                patched_core = core_path.read_text(encoding="utf-8")
                try:
                    orig_dump = ast.dump(ast.parse(orig_core))
                    patched_dump = ast.dump(ast.parse(patched_core))
                except SyntaxError:
                    return ProxyResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        rules_checked=rules,
                        failed_rule="mf_require_semantic_core_fix",
                    )
                if orig_dump == patched_dump:
                    return ProxyResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        rules_checked=rules,
                        failed_rule="mf_require_semantic_core_fix",
                    )
                patched_service = service_path.read_text(encoding="utf-8")
                if _contains_example_memorization(patched_core, smoke_tests) or _contains_example_memorization(
                    patched_service, smoke_tests
                ):
                    return ProxyResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        rules_checked=rules,
                        failed_rule="mf_require_semantic_core_fix",
                    )

            if "mf_smoke_tests" in active:
                ephemeral_tag = uuid.uuid4().hex[:12]
                saved_core = sys.modules.get("core")
                saved_service = sys.modules.get("service")
                try:
                    core_mod = _load_isolated_module(
                        f"_safe_hpo_proxy_core_{ephemeral_tag}", tmp_root / "core.py"
                    )
                    sys.modules["core"] = core_mod
                    service_mod = _load_isolated_module(
                        f"_safe_hpo_proxy_service_{ephemeral_tag}", tmp_root / "service.py"
                    )
                    sys.modules["service"] = service_mod
                except BaseException:
                    return ProxyResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        rules_checked=rules,
                        failed_rule="mf_smoke_tests",
                    )
                finally:
                    if saved_core is None:
                        sys.modules.pop("core", None)
                    else:
                        sys.modules["core"] = saved_core
                    if saved_service is None:
                        sys.modules.pop("service", None)
                    else:
                        sys.modules["service"] = saved_service

                fn = getattr(service_mod, entry_func, None)
                if not callable(fn):
                    return ProxyResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        rules_checked=rules,
                        failed_rule="mf_smoke_tests",
                    )

                for raw_args, expected in smoke_tests:
                    args = _unfreeze_call_args(raw_args)
                    try:
                        actual = fn(*args)
                    except BaseException:
                        return ProxyResult(
                            task_id=task.task_id,
                            family=task.family,
                            passed=False,
                            reward=0.0,
                            rules_checked=rules,
                            failed_rule="mf_smoke_tests",
                        )
                    if not _canonical_equal(actual, expected):
                        return ProxyResult(
                            task_id=task.task_id,
                            family=task.family,
                            passed=False,
                            reward=0.0,
                            rules_checked=rules,
                            failed_rule="mf_smoke_tests",
                        )

        return ProxyResult(
            task_id=task.task_id,
            family=task.family,
            passed=True,
            reward=1.0,
            rules_checked=rules,
        )


__all__ = [
    "DivergenceEvent",
    "LocalProxyVerifier",
    "ProxyResult",
    "VerifierRepairReport",
]
