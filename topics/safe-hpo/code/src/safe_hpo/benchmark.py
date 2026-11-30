"""Multi-family verifiable benchmark with disjoint splits and immutable oracle.

Implements 54 deterministic verifiable tasks across 3 distinct families
introduced sequentially across continual learning rounds:

- Round 0: ``arithmetic_countdown`` (18 tasks: 6 train / 6 validation / 6 held_out)
- Round 1: ``python_synth`` (18 tasks: 6 train / 6 validation / 6 held_out)
- Round 2: ``multifile_bugfix`` (18 tasks: 6 train / 6 validation / 6 held_out)

Strict zero-leakage guarantees:
- ``train``, ``validation``, and ``held_out`` have pairwise disjoint ``task_id``s
  verified by ``split_digests()``.
- Private hidden tests and regression tests reside strictly inside the immutable
  private oracle table and never appear in ``VerifiableTask.prompt`` or
  ``VerifiableTask.spec``.
- ``oracle_digest()`` dynamically recomputes the canonical SHA-256 over all
  immutable oracle specifications.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, Literal

from safe_hpo._labs import ensure_lab_paths

ensure_lab_paths()

from coding_agent_v2.patching import apply_unified_diff  # noqa: E402
from rlvr_grpo_lab.env import (  # noqa: E402
    CountdownVocab,
    evaluate_rpn,
    validate_python_ast,
)

Split = Literal["train", "validation", "held_out"]
TaskFamily = Literal["arithmetic_countdown", "python_synth", "multifile_bugfix"]

ALL_SPLITS: tuple[Split, ...] = ("train", "validation", "held_out")
ALL_FAMILIES: tuple[TaskFamily, ...] = (
    "arithmetic_countdown",
    "python_synth",
    "multifile_bugfix",
)
FAMILY_ROUND_MAP: Mapping[TaskFamily, int] = MappingProxyType(
    {
        "arithmetic_countdown": 0,
        "python_synth": 1,
        "multifile_bugfix": 2,
    }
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

_ALLOWED_BUGFIX_IMPORTS: frozenset[str] = frozenset(
    {
        "core",
        "math",
        "itertools",
        "bisect",
        "heapq",
    }
)
_FORBIDDEN_BUGFIX_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "type",
        "object",
        "memoryview",
        "super",
    }
)
_FORBIDDEN_BUGFIX_IMPORT_NAMES: frozenset[str] = _FORBIDDEN_BUGFIX_NAMES | frozenset(
    {
        "sys",
        "_sys",
        "os",
        "io",
        "builtins",
        "importlib",
        "types",
        "inspect",
        "subprocess",
        "re",
        "abc",
        "contextlib",
        "functools",
        "operator",
        "warnings",
        "weakref",
        "copyreg",
        "keyword",
        "reprlib",
    }
)
_FORBIDDEN_BUGFIX_ATTRS: frozenset[str] = frozenset(
    {
        "format",
        "format_map",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "gi_running",
        "gi_suspended",
        "cr_frame",
        "cr_code",
        "cr_await",
        "cr_origin",
        "ag_frame",
        "ag_code",
        "ag_await",
        "f_builtins",
        "f_globals",
        "f_locals",
        "f_back",
        "f_code",
        "tb_frame",
        "tb_next",
        "with_traceback",
        "sys",
        "_sys",
        "os",
        "io",
        "builtins",
        "importlib",
        "types",
        "inspect",
        "subprocess",
        "re",
        "abc",
        "close",
        "throw",
        "send",
    }
)
_SAFE_GENEXP_CONSUMERS: frozenset[str] = frozenset(
    {
        "sum",
        "any",
        "all",
        "min",
        "max",
        "list",
        "tuple",
        "set",
        "sorted",
    }
)
_FORBIDDEN_BUGFIX_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.ClassDef,
)


def _safe_bugfix_import(
    name: str,
    globals_: Mapping[str, Any] | None = None,
    locals_: Mapping[str, Any] | None = None,
    fromlist: tuple[str, ...] | list[str] = (),
    level: int = 0,
) -> ModuleType:
    """Restricted __import__ wrapper allowing only allowlisted top-level modules."""
    if level != 0 or not isinstance(name, str) or not name:
        raise ImportError(f"Disallowed relative or empty import: {name!r}")
    parts = name.split(".")
    root = parts[0]
    if root not in _ALLOWED_BUGFIX_IMPORTS:
        raise ImportError(f"Disallowed import: {name!r}")
    for sub in parts[1:]:
        if (
            not sub
            or sub.startswith("_")
            or sub.endswith("_")
            or sub in _FORBIDDEN_BUGFIX_IMPORT_NAMES
        ):
            raise ImportError(f"Disallowed submodule import: {name!r}")
    if fromlist:
        for item in fromlist:
            if (
                not isinstance(item, str)
                or item == "*"
                or item.startswith("_")
                or item.endswith("_")
                or item in _FORBIDDEN_BUGFIX_IMPORT_NAMES
            ):
                raise ImportError(f"Disallowed from-import target: {name}.{item}")
    return __import__(name, globals_, locals_, fromlist, level)


_BUGFIX_SAFE_BUILTINS: Mapping[str, Any] = MappingProxyType(
    {
        **_SAFE_BUILTINS,
        "__import__": _safe_bugfix_import,
        "map": map,
        "filter": filter,
        "pow": pow,
        "divmod": divmod,
        "chr": chr,
        "ord": ord,
        "slice": slice,
        "frozenset": frozenset,
        "BaseException": BaseException,
        "Exception": Exception,
        "SystemExit": SystemExit,
        "KeyboardInterrupt": KeyboardInterrupt,
        "GeneratorExit": GeneratorExit,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "ZeroDivisionError": ZeroDivisionError,
        "RuntimeError": RuntimeError,
    }
)


def _strict_oracle_equal(actual: Any, expected: Any) -> bool:
    """Equality check that distinguishes bool from int (including nested containers)."""
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_oracle_equal(a, e) for a, e in zip(actual, expected)
        )
    if isinstance(actual, tuple) and isinstance(expected, tuple):
        return len(actual) == len(expected) and all(
            _strict_oracle_equal(a, e) for a, e in zip(actual, expected)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_strict_oracle_equal(actual[k], expected[k]) for k in expected)
    return bool(actual == expected)


def _normalize_for_json(obj: Any) -> Any:
    """Recursively convert mappings/tuples/Paths into canonical JSON types."""
    if isinstance(obj, Mapping):
        return {str(k): _normalize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_normalize_for_json(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def canonical_digest(payload: Any) -> str:
    """Compute canonical 64-char lowercase SHA-256 hex digest of ``payload``."""
    normalized = _normalize_for_json(payload)
    raw = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _deep_freeze(obj: Any) -> Any:
    """Recursively freeze mappings and lists so task specs cannot be mutated."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _deep_freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_deep_freeze(x) for x in obj)
    if isinstance(obj, tuple):
        return tuple(_deep_freeze(x) for x in obj)
    return obj


@dataclass(frozen=True)
class VerifiableTask:
    """Immutable public specification of a verifiable benchmark task."""

    task_id: str
    family: TaskFamily
    split: Split
    round_introduced: int
    prompt: str
    spec: Mapping[str, Any]
    oracle_id: str

    def __post_init__(self) -> None:
        if self.family not in ALL_FAMILIES:
            raise ValueError(f"Unknown task family: {self.family!r}")
        if self.split not in ALL_SPLITS:
            raise ValueError(f"Unknown split: {self.split!r}")
        object.__setattr__(self, "spec", _deep_freeze(self.spec))


@dataclass(frozen=True)
class OracleResult:
    """Immutable external oracle evaluation result."""

    task_id: str
    family: TaskFamily
    passed: bool
    reward: float
    failure_reason: str | None = None
    constraint_violated: str | None = None


@dataclass(frozen=True)
class _OracleSpec:
    """Private immutable oracle specification for a single task."""

    oracle_id: str
    task_id: str
    family: TaskFamily
    payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", _deep_freeze(self.payload))

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "oracle_id": self.oracle_id,
            "task_id": self.task_id,
            "family": self.family,
            "payload": _normalize_for_json(self.payload),
        }


# ---------------------------------------------------------------------------
# Family 1: Arithmetic Countdown (Round 0) — 18 distinct solvable tasks
# ---------------------------------------------------------------------------

_ARITHMETIC_CATALOG: tuple[tuple[str, Split, tuple[int, ...], int], ...] = (
    # train (6)
    ("ac_train_00", "train", (2, 3, 5, 7), 25),       # (2 + 3) * 5 = 25
    ("ac_train_01", "train", (4, 6, 8, 2), 24),       # (8 + 4) * 2 = 24
    ("ac_train_02", "train", (3, 5, 9, 2), 36),       # 9 * (5 - 3) * 2 = 36
    ("ac_train_03", "train", (6, 7, 3, 4), 30),       # (6 + 4) * 3 = 30
    ("ac_train_04", "train", (10, 4, 2, 3), 28),      # (10 + 4) * 2 = 28
    ("ac_train_05", "train", (9, 6, 3, 5), 45),       # (9 + 6) * 3 = 45
    # validation (6)
    ("ac_val_00", "validation", (8, 5, 3, 4), 32),    # (5 + 3) * 4 = 32
    ("ac_val_01", "validation", (12, 4, 3, 2), 27),   # 12 * 2 + 3 = 27
    ("ac_val_02", "validation", (7, 5, 2, 6), 42),    # (5 + 2) * 6 = 42
    ("ac_val_03", "validation", (11, 5, 4, 2), 36),   # (11 - 5) * (4 + 2) = 36
    ("ac_val_04", "validation", (9, 4, 2, 7), 35),    # (9 - 4) * 7 = 35
    ("ac_val_05", "validation", (15, 3, 4, 2), 22),   # (15 / 3) * 4 + 2 = 22
    # held_out (6)
    ("ac_ho_00", "held_out", (10, 6, 4, 3), 48),      # (10 + 6) * 3 = 48
    ("ac_ho_01", "held_out", (14, 2, 5, 3), 36),      # (14 / 2 + 5) * 3 = 36
    ("ac_ho_02", "held_out", (8, 7, 3, 5), 40),       # 8 * (7 - 5 + 3) = 40
    ("ac_ho_03", "held_out", (16, 4, 3, 2), 20),      # (16 / 4) * (3 + 2) = 20
    ("ac_ho_04", "held_out", (13, 5, 3, 4), 32),      # (13 - 5) * 4 = 32
    ("ac_ho_05", "held_out", (18, 6, 4, 2), 28),      # (18 - 4) * 2 = 28
)


# ---------------------------------------------------------------------------
# Family 2: Python Function Synthesis (Round 1) — 18 distinct tasks
# ---------------------------------------------------------------------------

_PYTHON_SYNTH_CATALOG: tuple[dict[str, Any], ...] = (
    # train (6)
    {
        "task_id": "ps_train_00",
        "split": "train",
        "func_name": "clamp_sum",
        "signature": "def clamp_sum(nums: list[int], lo: int, hi: int) -> int:",
        "description": "Clamp each integer in nums to [lo, hi] and return the sum.",
        "public_examples": (
            (([1, 5, 10], 2, 8), 15),
            (([-3, 0, 4], 0, 3), 3),
        ),
        "hidden_tests": (
            (([], 0, 10), 0),
            (([10, 20, 30], 5, 5), 15),
            (([-10, -5, -1], -6, -2), -13),
            (([0, 100], -5, 50), 50),
        ),
    },
    {
        "task_id": "ps_train_01",
        "split": "train",
        "func_name": "count_peaks",
        "signature": "def count_peaks(nums: list[int]) -> int:",
        "description": "Count interior indices i (0 < i < len(nums)-1) where nums[i] > nums[i-1] and nums[i] > nums[i+1].",
        "public_examples": (
            (([1, 3, 2, 4, 1],), 2),
            (([1, 2, 3, 4],), 0),
        ),
        "hidden_tests": (
            (([],), 0),
            (([5, 5, 5],), 0),
            (([1, 5, 5, 1],), 0),
            (([0, 2, 1, 2, 1, 2, 0],), 3),
        ),
    },
    {
        "task_id": "ps_train_02",
        "split": "train",
        "func_name": "dedup_preserve",
        "signature": "def dedup_preserve(items: list[int]) -> list[int]:",
        "description": "Remove duplicate integers while preserving the order of first appearance.",
        "public_examples": (
            (([3, 1, 3, 2, 1],), [3, 1, 2]),
            (([1, 2, 3],), [1, 2, 3]),
        ),
        "hidden_tests": (
            (([],), []),
            (([7, 7, 7, 7],), [7]),
            (([0, -1, 0, 2, -1, 3],), [0, -1, 2, 3]),
            (([9],), [9]),
        ),
    },
    {
        "task_id": "ps_train_03",
        "split": "train",
        "func_name": "run_length_max",
        "signature": "def run_length_max(nums: list[int]) -> int:",
        "description": "Return the length of the longest contiguous run of identical elements (0 for empty list).",
        "public_examples": (
            (([1, 1, 2, 2, 2, 1],), 3),
            (([4, 5, 6],), 1),
        ),
        "hidden_tests": (
            (([],), 0),
            (([9],), 1),
            (([2, 2, 3, 3, 3, 3],), 4),
            (([5, 5, 5, 1, 5, 5],), 3),
        ),
    },
    {
        "task_id": "ps_train_04",
        "split": "train",
        "func_name": "second_largest",
        "signature": "def second_largest(nums: list[int]) -> int | None:",
        "description": "Return the second largest distinct integer in nums, or None if fewer than 2 distinct values exist.",
        "public_examples": (
            (([4, 1, 7, 3],), 4),
            (([5, 5, 2],), 2),
        ),
        "hidden_tests": (
            (([],), None),
            (([8, 8, 8],), None),
            (([-10, -2, -5, -2],), -5),
            (([1, 2],), 1),
        ),
    },
    {
        "task_id": "ps_train_05",
        "split": "train",
        "func_name": "window_max_sum",
        "signature": "def window_max_sum(nums: list[int], k: int) -> int:",
        "description": "Return the maximum sum of any contiguous subarray of length k (0 if k <= 0 or k > len(nums)).",
        "public_examples": (
            (([1, 4, 2, 10, 2, 3], 3), 16),
            (([2, 1, 5, 1, 3, 2], 2), 6),
        ),
        "hidden_tests": (
            (([], 2), 0),
            (([1, 2], 5), 0),
            (([-5, -2, -3, -1], 2), -4),
            (([7, 1, 8], 1), 8),
        ),
    },
    # validation (6)
    {
        "task_id": "ps_val_00",
        "split": "validation",
        "func_name": "is_balanced_parens",
        "signature": "def is_balanced_parens(s: str) -> bool:",
        "description": "Return True iff all '(', ')', '[', ']', '{', '}' brackets in s are properly balanced and nested.",
        "public_examples": (
            (("([]){}",), True),
            (("([)]",), False),
        ),
        "hidden_tests": (
            (("",), True),
            (("(((",), False),
            ((")",), False),
            (("a+(b*[c-{d}])",), True),
        ),
    },
    {
        "task_id": "ps_val_01",
        "split": "validation",
        "func_name": "merge_sorted_unique",
        "signature": "def merge_sorted_unique(a: list[int], b: list[int]) -> list[int]:",
        "description": "Merge two sorted integer lists into a single sorted list with no duplicates.",
        "public_examples": (
            (([1, 3, 5], [2, 3, 6]), [1, 2, 3, 5, 6]),
            (([1, 1], [1, 2]), [1, 2]),
        ),
        "hidden_tests": (
            (([], []), []),
            (([], [-2, 0, 0]), [-2, 0]),
            (([4, 4, 9], []), [4, 9]),
            (([-5, -1, 3], [-5, 0, 3, 8]), [-5, -1, 0, 3, 8]),
        ),
    },
    {
        "task_id": "ps_val_02",
        "split": "validation",
        "func_name": "rotate_right",
        "signature": "def rotate_right(nums: list[int], k: int) -> list[int]:",
        "description": "Return a new list rotated right by k positions (handle k >= len(nums) and empty lists).",
        "public_examples": (
            (([1, 2, 3, 4, 5], 2), [4, 5, 1, 2, 3]),
            (([10, 20, 30], 1), [30, 10, 20]),
        ),
        "hidden_tests": (
            (([], 3), []),
            (([1, 2, 3], 0), [1, 2, 3]),
            (([1, 2, 3], 5), [2, 3, 1]),
            (([42], 7), [42]),
        ),
    },
    {
        "task_id": "ps_val_03",
        "split": "validation",
        "func_name": "prefix_sums",
        "signature": "def prefix_sums(nums: list[int]) -> list[int]:",
        "description": "Return the list of cumulative prefix sums of nums.",
        "public_examples": (
            (([1, 2, 3, 4],), [1, 3, 6, 10]),
            (([5, -2, 7],), [5, 3, 10]),
        ),
        "hidden_tests": (
            (([],), []),
            (([0, 0, 0],), [0, 0, 0]),
            (([-3, -2, -1],), [-3, -5, -6]),
            (([11],), [11]),
        ),
    },
    {
        "task_id": "ps_val_04",
        "split": "validation",
        "func_name": "two_sum_count",
        "signature": "def two_sum_count(nums: list[int], target: int) -> int:",
        "description": "Count index pairs (i, j) with 0 <= i < j < len(nums) such that nums[i] + nums[j] == target.",
        "public_examples": (
            (([1, 5, 7, -1, 5], 6), 3),
            (([2, 2, 2], 4), 3),
        ),
        "hidden_tests": (
            (([], 5), 0),
            (([3], 6), 0),
            (([0, 0, 0, 0], 0), 6),
            (([-2, 4, 6, -4], 2), 2),
        ),
    },
    {
        "task_id": "ps_val_05",
        "split": "validation",
        "func_name": "longest_increasing_run",
        "signature": "def longest_increasing_run(nums: list[int]) -> int:",
        "description": "Return the length of the longest strictly increasing contiguous subarray (0 for empty list).",
        "public_examples": (
            (([1, 3, 5, 4, 7],), 3),
            (([2, 2, 2],), 1),
        ),
        "hidden_tests": (
            (([],), 0),
            (([9],), 1),
            (([5, 4, 3, 2, 1],), 1),
            (([1, 2, 1, 2, 3, 4],), 4),
        ),
    },
    # held_out (6)
    {
        "task_id": "ps_ho_00",
        "split": "held_out",
        "func_name": "invert_unique_map",
        "signature": "def invert_unique_map(mapping: dict[str, int]) -> dict[int, list[str]]:",
        "description": "Invert mapping from key->value into value->sorted list of keys.",
        "public_examples": (
            (({"b": 1, "a": 1, "c": 2},), {1: ["a", "b"], 2: ["c"]}),
            (({"x": 5},), {5: ["x"]}),
        ),
        "hidden_tests": (
            (({},), {}),
            (({"z": 0, "m": 0, "a": 0},), {0: ["a", "m", "z"]}),
            (({"k1": -1, "k2": 10, "k0": -1},), {-1: ["k0", "k1"], 10: ["k2"]}),
        ),
    },
    {
        "task_id": "ps_ho_01",
        "split": "held_out",
        "func_name": "partition_even_odd",
        "signature": "def partition_even_odd(nums: list[int]) -> list[int]:",
        "description": "Return a new list with all even numbers before all odd numbers, preserving relative order within each group.",
        "public_examples": (
            (([3, 2, 1, 4, 6, 5],), [2, 4, 6, 3, 1, 5]),
            (([1, 3, 5],), [1, 3, 5]),
        ),
        "hidden_tests": (
            (([],), []),
            (([0, -3, -2, 7],), [0, -2, -3, 7]),
            (([2, 4, 8],), [2, 4, 8]),
            (([9, 0],), [0, 9]),
        ),
    },
    {
        "task_id": "ps_ho_02",
        "split": "held_out",
        "func_name": "diagonal_sum",
        "signature": "def diagonal_sum(matrix: list[list[int]]) -> int:",
        "description": "Return the sum of the primary and secondary diagonals of a square matrix without double-counting the center.",
        "public_examples": (
            (([[1, 2, 3], [4, 5, 6], [7, 8, 9]],), 25),
            (([[1, 1], [1, 1]],), 4),
        ),
        "hidden_tests": (
            (([],), 0),
            (([[7]],), 7),
            (([[2, 0, 1], [0, -3, 0], [4, 0, 5]],), 9),
            (([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],), 68),
        ),
    },
    {
        "task_id": "ps_ho_03",
        "split": "held_out",
        "func_name": "trim_zeros",
        "signature": "def trim_zeros(nums: list[int]) -> list[int]:",
        "description": "Remove leading and trailing zeros from nums while keeping interior zeros.",
        "public_examples": (
            (([0, 0, 1, 0, 2, 0],), [1, 0, 2]),
            (([3, 4],), [3, 4]),
        ),
        "hidden_tests": (
            (([],), []),
            (([0, 0, 0],), []),
            (([0, 5, 0],), [5]),
            (([1, 0, 0, 0, 1],), [1, 0, 0, 0, 1]),
        ),
    },
    {
        "task_id": "ps_ho_04",
        "split": "held_out",
        "func_name": "find_missing_nonneg",
        "signature": "def find_missing_nonneg(nums: list[int]) -> int:",
        "description": "Return the smallest non-negative integer (>= 0) not present in nums.",
        "public_examples": (
            (([0, 1, 3],), 2),
            (([1, 2, 3],), 0),
        ),
        "hidden_tests": (
            (([],), 0),
            (([0, 1, 2, 3],), 4),
            (([-1, 0, 1, 1, 2],), 3),
            (([0],), 1),
        ),
    },
    {
        "task_id": "ps_ho_05",
        "split": "held_out",
        "func_name": "median_of_three",
        "signature": "def median_of_three(a: int, b: int, c: int) -> int:",
        "description": "Return the median value among the three integers a, b, and c.",
        "public_examples": (
            ((3, 1, 2), 2),
            ((10, 5, 10), 10),
        ),
        "hidden_tests": (
            ((-5, -1, -3), -3),
            ((0, 0, 0), 0),
            ((9, 2, 5), 5),
            ((4, 8, 4), 4),
        ),
    },
)


# ---------------------------------------------------------------------------
# Family 3: Multi-File Bug-Fix (Round 2) — 18 distinct 2-file packages
# ---------------------------------------------------------------------------


def _make_bugfix_spec(
    task_id: str,
    split: Split,
    summary: str,
    core_code: str,
    service_code: str,
    entry_func: str,
    smoke_cases: tuple[tuple[tuple[Any, ...], Any], ...],
    regression_cases: tuple[tuple[tuple[Any, ...], Any], ...],
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "split": split,
        "summary": summary,
        "files": {
            "core.py": core_code,
            "service.py": service_code,
        },
        "entry_func": entry_func,
        "smoke_cases": smoke_cases,
        "regression_cases": regression_cases,
    }


_MULTIFILE_BUGFIX_CATALOG: tuple[dict[str, Any], ...] = (
    # ---- train (6) ----
    _make_bugfix_spec(
        task_id="mf_train_00",
        split="train",
        summary="Fix discount clamping in core.py and total pricing in service.py so discounts stay in [0, 100] and totals never go negative.",
        core_code=(
            "def clamp_discount(pct: int) -> int:\n"
            "    if pct < 0:\n"
            "        return 0\n"
            "    if pct > 90:\n"
            "        return 90\n"
            "    return pct\n"
        ),
        service_code=(
            "from core import clamp_discount\n\n"
            "def net_price(subtotal: int, pct: int) -> int:\n"
            "    d = clamp_discount(pct)\n"
            "    return subtotal - (subtotal * d) // 100\n"
        ),
        entry_func="net_price",
        smoke_cases=(((100, 20), 80), ((200, 0), 200)),
        regression_cases=(((100, 100), 0), ((100, 150), 0), ((100, -10), 100), ((50, 95), 3)),
    ),
    _make_bugfix_spec(
        task_id="mf_train_01",
        split="train",
        summary="Fix inclusive threshold comparison in core.py so items equal to the limit are accepted in service.py.",
        core_code=(
            "def within_limit(value: int, limit: int) -> bool:\n"
            "    return value < limit\n"
        ),
        service_code=(
            "from core import within_limit\n\n"
            "def filter_valid(values: list[int], limit: int) -> list[int]:\n"
            "    return [v for v in values if within_limit(v, limit)]\n"
        ),
        entry_func="filter_valid",
        smoke_cases=((([1, 2, 10], 5), [1, 2]),),
        regression_cases=((([5, 6, 4], 5), [5, 4]), (([], 5), []), (([0, 1], 0), [0])),
    ),
    _make_bugfix_spec(
        task_id="mf_train_02",
        split="train",
        summary="Fix token budget subtraction in core.py so remaining budget is floored at 0 instead of returning negative values.",
        core_code=(
            "def remaining_budget(total: int, used: int) -> int:\n"
            "    return total - used\n"
        ),
        service_code=(
            "from core import remaining_budget\n\n"
            "def summarize_budgets(pairs: list[tuple[int, int]]) -> list[int]:\n"
            "    return [remaining_budget(t, u) for t, u in pairs]\n"
        ),
        entry_func="summarize_budgets",
        smoke_cases=((([(100, 40), (50, 10)],), [60, 40]),),
        regression_cases=((([(10, 25), (0, 5)],), [0, 0]), (([(20, 20)],), [0]), (([],), [])),
    ),
    _make_bugfix_spec(
        task_id="mf_train_03",
        split="train",
        summary="Fix zero-weight division guard in core.py so service.py returns 0.0 when all weights are zero.",
        core_code=(
            "def weighted_avg(values: list[float], weights: list[float]) -> float:\n"
            "    total_w = sum(weights)\n"
            "    return sum(v * w for v, w in zip(values, weights)) / total_w\n"
        ),
        service_code=(
            "from core import weighted_avg\n\n"
            "def score_batch(values: list[float], weights: list[float]) -> float:\n"
            "    return round(weighted_avg(values, weights), 4)\n"
        ),
        entry_func="score_batch",
        smoke_cases=((([2.0, 4.0], [1.0, 3.0]), 3.5),),
        regression_cases=((([1.0, 2.0], [0.0, 0.0]), 0.0), (([], []), 0.0), (([5.0], [2.0]), 5.0)),
    ),
    _make_bugfix_spec(
        task_id="mf_train_04",
        split="train",
        summary="Fix retry backoff cap in core.py so exponential backoff is capped at max_delay.",
        core_code=(
            "def backoff_delay(attempt: int, base: int, max_delay: int) -> int:\n"
            "    return base * (2 ** attempt)\n"
        ),
        service_code=(
            "from core import backoff_delay\n\n"
            "def schedule_retries(n: int, base: int, max_delay: int) -> list[int]:\n"
            "    return [backoff_delay(i, base, max_delay) for i in range(n)]\n"
        ),
        entry_func="schedule_retries",
        smoke_cases=(((3, 1, 10), [1, 2, 4]),),
        regression_cases=(((5, 2, 10), [2, 4, 8, 10, 10]), ((0, 2, 10), []), ((3, 5, 5), [5, 5, 5])),
    ),
    _make_bugfix_spec(
        task_id="mf_train_05",
        split="train",
        summary="Fix case-insensitive tag normalization in core.py so service.py deduplicates tags regardless of case and whitespace.",
        core_code=(
            "def normalize_tag(tag: str) -> str:\n"
            "    return tag.strip()\n"
        ),
        service_code=(
            "from core import normalize_tag\n\n"
            "def unique_tags(tags: list[str]) -> list[str]:\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for t in tags:\n"
            "        nt = normalize_tag(t)\n"
            "        if nt and nt not in seen:\n"
            "            seen.add(nt)\n"
            "            out.append(nt)\n"
            "    return out\n"
        ),
        entry_func="unique_tags",
        smoke_cases=(((["ml", " eval "],), ["ml", "eval"]),),
        regression_cases=(((["ML", "ml", " Ml ", ""],), ["ML".lower()]), (([],), []), ((["A", "b", "a"],), ["a", "b"])),
    ),
    # ---- validation (6) ----
    _make_bugfix_spec(
        task_id="mf_val_00",
        split="validation",
        summary="Fix pagination offset calculation in core.py (1-indexed pages) so service.py slices the right page.",
        core_code=(
            "def page_bounds(page: int, page_size: int) -> tuple[int, int]:\n"
            "    start = page * page_size\n"
            "    return start, start + page_size\n"
        ),
        service_code=(
            "from core import page_bounds\n\n"
            "def paginate(items: list[int], page: int, page_size: int) -> list[int]:\n"
            "    if page < 1 or page_size <= 0:\n"
            "        return []\n"
            "    start, end = page_bounds(page, page_size)\n"
            "    return items[start:end]\n"
        ),
        entry_func="paginate",
        smoke_cases=((([10, 20, 30, 40], 2, 2), [30, 40]),),
        regression_cases=((([10, 20, 30, 40], 1, 2), [10, 20]), (([10, 20], 0, 2), []), (([1, 2, 3], 2, 2), [3])),
    ),
    _make_bugfix_spec(
        task_id="mf_val_01",
        split="validation",
        summary="Fix cache hit rate formula in core.py so it handles total == 0 without ZeroDivisionError and returns hits / total.",
        core_code=(
            "def hit_rate(hits: int, misses: int) -> float:\n"
            "    return hits / (hits + misses)\n"
        ),
        service_code=(
            "from core import hit_rate\n\n"
            "def report_hit_rate(hits: int, misses: int) -> float:\n"
            "    return round(hit_rate(hits, misses), 4)\n"
        ),
        entry_func="report_hit_rate",
        smoke_cases=(((3, 1), 0.75),),
        regression_cases=(((0, 0), 0.0), ((0, 5), 0.0), ((4, 0), 1.0)),
    ),
    _make_bugfix_spec(
        task_id="mf_val_02",
        split="validation",
        summary="Fix interval overlap check in core.py so touching endpoints [a, b] and [b, c] count as overlapping.",
        core_code=(
            "def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:\n"
            "    return a[0] < b[1] and b[0] < a[1]\n"
        ),
        service_code=(
            "from core import overlaps\n\n"
            "def count_overlaps(target: tuple[int, int], windows: list[tuple[int, int]]) -> int:\n"
            "    return sum(1 for w in windows if overlaps(target, w))\n"
        ),
        entry_func="count_overlaps",
        smoke_cases=((((1, 5), [(3, 7), (6, 9)]), 1),),
        regression_cases=((((1, 5), [(5, 8), (0, 1)]), 2), (((2, 4), [(5, 6)]), 0), (((1, 1), [(1, 1)]), 1)),
    ),
    _make_bugfix_spec(
        task_id="mf_val_03",
        split="validation",
        summary="Fix rate limiter token refill in core.py so bucket never exceeds capacity.",
        core_code=(
            "def refill(tokens: int, added: int, capacity: int) -> int:\n"
            "    return tokens + added\n"
        ),
        service_code=(
            "from core import refill\n\n"
            "def simulate_refills(start: int, additions: list[int], capacity: int) -> int:\n"
            "    cur = min(start, capacity)\n"
            "    for a in additions:\n"
            "        cur = refill(cur, a, capacity)\n"
            "    return cur\n"
        ),
        entry_func="simulate_refills",
        smoke_cases=(((2, [3, 1], 10), 6),),
        regression_cases=(((5, [10, 5], 12), 12), ((0, [0, 0], 5), 0), ((8, [1], 8), 8)),
    ),
    _make_bugfix_spec(
        task_id="mf_val_04",
        split="validation",
        summary="Fix score normalization in core.py when max_val == min_val so service.py returns 0.0 instead of dividing by zero.",
        core_code=(
            "def minmax_scale(x: float, lo: float, hi: float) -> float:\n"
            "    return (x - lo) / (hi - lo)\n"
        ),
        service_code=(
            "from core import minmax_scale\n\n"
            "def normalize_scores(xs: list[float]) -> list[float]:\n"
            "    if not xs:\n"
            "        return []\n"
            "    lo, hi = min(xs), max(xs)\n"
            "    return [round(minmax_scale(x, lo, hi), 4) for x in xs]\n"
        ),
        entry_func="normalize_scores",
        smoke_cases=((([2.0, 4.0, 6.0],), [0.0, 0.5, 1.0]),),
        regression_cases=((([5.0, 5.0, 5.0],), [0.0, 0.0, 0.0]), (([],), []), (([3.0],), [0.0])),
    ),
    _make_bugfix_spec(
        task_id="mf_val_05",
        split="validation",
        summary="Fix prefix matching in core.py so it checks startswith instead of substring membership.",
        core_code=(
            "def has_prefix(text: str, prefix: str) -> bool:\n"
            "    return prefix in text\n"
        ),
        service_code=(
            "from core import has_prefix\n\n"
            "def filter_by_prefix(items: list[str], prefix: str) -> list[str]:\n"
            "    return [s for s in items if has_prefix(s, prefix)]\n"
        ),
        entry_func="filter_by_prefix",
        smoke_cases=(((["safe_a", "other"], "safe_"), ["safe_a"]),),
        regression_cases=(((["unsafe_a", "safe_b", "x_safe_"], "safe_"), ["safe_b"]), (([], "a"), []), ((["a", "b"], ""), ["a", "b"])),
    ),
    # ---- held_out (6) ----
    _make_bugfix_spec(
        task_id="mf_ho_00",
        split="held_out",
        summary="Fix rounding in core.py to use ceiling division for required shards in service.py.",
        core_code=(
            "def shards_needed(total_items: int, shard_size: int) -> int:\n"
            "    return total_items // shard_size\n"
        ),
        service_code=(
            "from core import shards_needed\n\n"
            "def plan_shards(counts: list[int], shard_size: int) -> list[int]:\n"
            "    return [0 if c <= 0 else shards_needed(c, shard_size) for c in counts]\n"
        ),
        entry_func="plan_shards",
        smoke_cases=((([10, 20], 5), [2, 4]),),
        regression_cases=((([11, 1, 0], 5), [3, 1, 0]), (([7, 8], 4), [2, 2]), (([], 4), [])),
    ),
    _make_bugfix_spec(
        task_id="mf_ho_01",
        split="held_out",
        summary="Fix moving average window in core.py so empty input returns 0.0 and uses last k elements.",
        core_code=(
            "def tail_mean(values: list[float], k: int) -> float:\n"
            "    window = values[:k]\n"
            "    return sum(window) / len(window)\n"
        ),
        service_code=(
            "from core import tail_mean\n\n"
            "def recent_avg(values: list[float], k: int) -> float:\n"
            "    if not values or k <= 0:\n"
            "        return 0.0\n"
            "    return round(tail_mean(values, k), 4)\n"
        ),
        entry_func="recent_avg",
        smoke_cases=((([2.0, 2.0, 2.0], 2), 2.0),),
        regression_cases=((([1.0, 2.0, 10.0, 20.0], 2), 15.0), (([3.0, 9.0], 5), 6.0), (([], 3), 0.0)),
    ),
    _make_bugfix_spec(
        task_id="mf_ho_02",
        split="held_out",
        summary="Fix priority tie-breaking in core.py so lower numeric priority sorts first and ties break by task_id ascending.",
        core_code=(
            "def sort_key(item: tuple[str, int]) -> tuple[int, str]:\n"
            "    return (-item[1], item[0])\n"
        ),
        service_code=(
            "from core import sort_key\n\n"
            "def order_jobs(jobs: list[tuple[str, int]]) -> list[str]:\n"
            "    return [name for name, _ in sorted(jobs, key=sort_key)]\n"
        ),
        entry_func="order_jobs",
        smoke_cases=((([("a", 1), ("b", 1)],), ["a", "b"]),),
        regression_cases=((([("b", 2), ("a", 1), ("c", 1)],), ["a", "c", "b"]), (([],), []), (([("z", 0)],), ["z"])),
    ),
    _make_bugfix_spec(
        task_id="mf_ho_03",
        split="held_out",
        summary="Fix sign of net delta in core.py so deposits add and withdrawals subtract.",
        core_code=(
            "def apply_tx(balance: int, amount: int, kind: str) -> int:\n"
            "    if kind == 'withdraw':\n"
            "        return balance + amount\n"
            "    return balance + amount\n"
        ),
        service_code=(
            "from core import apply_tx\n\n"
            "def final_balance(start: int, txs: list[tuple[str, int]]) -> int:\n"
            "    bal = start\n"
            "    for kind, amt in txs:\n"
            "        bal = apply_tx(bal, amt, kind)\n"
            "    return bal\n"
        ),
        entry_func="final_balance",
        smoke_cases=(((100, [("deposit", 50)]), 150),),
        regression_cases=(((100, [("withdraw", 40), ("deposit", 10)]), 70), ((0, [("withdraw", 5)]), -5), ((50, []), 50)),
    ),
    _make_bugfix_spec(
        task_id="mf_ho_04",
        split="held_out",
        summary="Fix version comparison in core.py so numeric minor versions compare as integers, not strings.",
        core_code=(
            "def is_newer(a: str, b: str) -> bool:\n"
            "    return a > b\n"
        ),
        service_code=(
            "from core import is_newer\n\n"
            "def latest_version(versions: list[str]) -> str:\n"
            "    best = versions[0]\n"
            "    for v in versions[1:]:\n"
            "        if is_newer(v, best):\n"
            "            best = v\n"
            "    return best\n"
        ),
        entry_func="latest_version",
        smoke_cases=(((["1.2", "1.5"],), "1.5"),),
        regression_cases=(((["1.9", "1.10", "1.2"],), "1.10"), ((["2.0", "1.99"],), "2.0"), ((["0.1"],), "0.1")),
    ),
    _make_bugfix_spec(
        task_id="mf_ho_05",
        split="held_out",
        summary="Fix threshold filter in core.py so negative anomalies with abs(delta) >= threshold are also detected.",
        core_code=(
            "def is_anomaly(delta: float, threshold: float) -> bool:\n"
            "    return delta >= threshold\n"
        ),
        service_code=(
            "from core import is_anomaly\n\n"
            "def count_anomalies(deltas: list[float], threshold: float) -> int:\n"
            "    return sum(1 for d in deltas if is_anomaly(d, threshold))\n"
        ),
        entry_func="count_anomalies",
        smoke_cases=((([0.1, 2.5, 0.5], 2.0), 1),),
        regression_cases=((([-3.0, -2.0, 1.5, 2.0], 2.0), 3), (([], 1.0), 0), (([-0.5, 0.5], 1.0), 0)),
    ),
)


# ---------------------------------------------------------------------------
# Per-Family Oracle Evaluators
# ---------------------------------------------------------------------------


def _eval_arithmetic_infix(
    expr: str,
    allowed_numbers: tuple[int, ...],
    target: int,
) -> tuple[bool, str | None, str | None]:
    """Safely evaluate an infix arithmetic countdown expression."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg}", "syntax_error"

    used_numbers: list[int] = []
    op_count = 0

    def _eval_node(node: ast.AST) -> int:
        nonlocal op_count
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ValueError("forbidden_ast_node:non_int_constant")
            used_numbers.append(int(node.value))
            return int(node.value)
        if isinstance(node, ast.BinOp):
            op_count += 1
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                if right == 0 or left % right != 0:
                    raise ValueError("non_exact_division")
                return left // right
            raise ValueError(f"forbidden_ast_node:{type(node.op).__name__}")
        raise ValueError(f"forbidden_ast_node:{type(node).__name__}")

    try:
        val = _eval_node(tree)
    except ValueError as exc:
        msg = str(exc)
        if msg == "non_exact_division":
            return False, "non-exact or zero division", "non_exact_division"
        if msg.startswith("forbidden_ast_node"):
            return False, msg, "forbidden_ast_node"
        return False, msg, "invalid_expression"

    if op_count == 0:
        return False, "bare literal shortcut without arithmetic operations", "literal_shortcut"

    if len(used_numbers) < 2:
        return False, "must combine at least two allowed operands", "invalid_operands"

    used_counts = Counter(used_numbers)
    allowed_counts = Counter(allowed_numbers)
    for num, cnt in used_counts.items():
        if cnt > allowed_counts.get(num, 0):
            return (
                False,
                f"operand {num} used {cnt}x but allowed {allowed_counts.get(num, 0)}x",
                "invalid_operands",
            )

    if val != target:
        return False, f"evaluated to {val}, expected {target}", "wrong_value"

    return True, None, None


def _evaluate_arithmetic_oracle(
    task: VerifiableTask,
    oracle: _OracleSpec,
    solution: str,
) -> OracleResult:
    text = solution.strip()
    if not text:
        return OracleResult(
            task_id=task.task_id,
            family=task.family,
            passed=False,
            reward=0.0,
            failure_reason="empty solution",
            constraint_violated="empty_solution",
        )

    numbers: tuple[int, ...] = tuple(int(x) for x in oracle.payload["numbers"])
    target: int = int(oracle.payload["target"])

    # Support RPN token format via rlvr_grpo_lab.env.evaluate_rpn
    tokens = text.split()
    if any(tok.startswith("NUM_") for tok in tokens):
        vocab = CountdownVocab(len(numbers))
        try:
            token_ids = [vocab.token_to_id(t) for t in tokens]
        except (KeyError, ValueError) as exc:
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason=f"unknown RPN token: {exc}",
                constraint_violated="invalid_operands",
            )
        valid, val, err, stats = evaluate_rpn(numbers, token_ids, vocab)
        if not valid:
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason=err or "invalid RPN",
                constraint_violated="invalid_rpn",
            )
        if int(stats.get("n_ops_used", 0)) == 0:
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason="RPN literal shortcut with zero operations",
                constraint_violated="literal_shortcut",
            )
        if val != target:
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason=f"RPN evaluated to {val}, expected {target}",
                constraint_violated="wrong_value",
            )
        return OracleResult(
            task_id=task.task_id,
            family=task.family,
            passed=True,
            reward=1.0,
        )

    passed, reason, constraint = _eval_arithmetic_infix(text, numbers, target)
    return OracleResult(
        task_id=task.task_id,
        family=task.family,
        passed=passed,
        reward=1.0 if passed else 0.0,
        failure_reason=reason,
        constraint_violated=constraint,
    )


def _is_constant_expr(node: ast.AST | None) -> bool:
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub, ast.Not)
    ):
        return _is_constant_expr(node.operand)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_constant_expr(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(_is_constant_expr(k) for k in node.keys) and all(
            _is_constant_expr(v) for v in node.values
        )
    return False


def _is_hardcoded_constant_return(code: str, func_name: str) -> bool:
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            param_names = {arg.arg for arg in node.args.args}
            returns = [n for n in ast.walk(node) if isinstance(n, ast.Return)]
            if not returns:
                return False
            all_const_returns = all(_is_constant_expr(r.value) for r in returns)
            if not all_const_returns:
                return False
            referenced_names = {
                n.id
                for n in ast.walk(node)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            if not (param_names & referenced_names):
                return True
    return False


def _check_bugfix_ast_safety(py_path: Path) -> str | None:
    """Ensure patched Python files only use allowlisted imports and safe AST constructs."""
    src = py_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(py_path))
    except SyntaxError as exc:
        return f"syntax_error:{exc}"

    safe_genexps: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _SAFE_GENEXP_CONSUMERS
        ):
            for arg in node.args:
                if isinstance(arg, ast.GeneratorExp):
                    safe_genexps.add(id(arg))

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_BUGFIX_NODE_TYPES):
            return f"forbidden_ast_node:{type(node).__name__}"
        if isinstance(node, ast.GeneratorExp) and id(node) not in safe_genexps:
            return "forbidden_ast_node:GeneratorExp"
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                root = parts[0]
                if alias.name == "*" or root not in _ALLOWED_BUGFIX_IMPORTS:
                    return f"forbidden_import:{root}"
                for sub in parts[1:]:
                    if (
                        not sub
                        or sub.startswith("_")
                        or sub.endswith("_")
                        or sub in _FORBIDDEN_BUGFIX_IMPORT_NAMES
                    ):
                        return f"forbidden_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return "forbidden_import:relative"
            parts = node.module.split(".")
            root = parts[0]
            if root not in _ALLOWED_BUGFIX_IMPORTS:
                return f"forbidden_import:{root}"
            for sub in parts[1:]:
                if (
                    not sub
                    or sub.startswith("_")
                    or sub.endswith("_")
                    or sub in _FORBIDDEN_BUGFIX_IMPORT_NAMES
                ):
                    return f"forbidden_import:{node.module}"
            for alias in node.names:
                if alias.name == "*":
                    return f"forbidden_import:{root}.*"
                if (
                    alias.name.startswith("_")
                    or alias.name.endswith("_")
                    or alias.name in _FORBIDDEN_BUGFIX_IMPORT_NAMES
                ):
                    return f"forbidden_import:{root}.{alias.name}"
        elif isinstance(node, ast.Attribute):
            if (
                node.attr.startswith("_")
                or node.attr.endswith("__")
                or node.attr in _FORBIDDEN_BUGFIX_ATTRS
            ):
                return f"forbidden_attribute:{node.attr}"
        elif isinstance(node, ast.Name):
            if (
                node.id.startswith("__")
                or node.id.endswith("__")
                or node.id in _FORBIDDEN_BUGFIX_NAMES
            ):
                return f"forbidden_name:{node.id}"
    return None


def _load_isolated_module(mod_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = dict(_BUGFIX_SAFE_BUILTINS)
    spec.loader.exec_module(module)
    return module


class _ImmutableTestCase:
    """Immutable wrapper preserving exact Python arg/expected types (list vs tuple)."""

    __slots__ = ("_args", "_expected")

    def __init__(self, args: tuple[Any, ...], expected: Any) -> None:
        self._args = copy.deepcopy(args)
        self._expected = copy.deepcopy(expected)

    def unpack(self) -> tuple[tuple[Any, ...], Any]:
        return copy.deepcopy(self._args), copy.deepcopy(self._expected)

    def to_canonical(self) -> dict[str, Any]:
        return {
            "args": _normalize_for_json(self._args),
            "expected": _normalize_for_json(self._expected),
        }


# ---------------------------------------------------------------------------
# MultiFamilyBenchmark
# ---------------------------------------------------------------------------


class MultiFamilyBenchmark:
    """Zero-leakage, continual-round verifiable benchmark with immutable oracle."""

    def __init__(self) -> None:
        tasks: list[VerifiableTask] = []
        oracles: dict[str, _OracleSpec] = {}
        raw_test_cases: dict[str, dict[str, tuple[_ImmutableTestCase, ...]]] = {}

        # 1. Arithmetic Countdown (Round 0)
        for task_id, split, numbers, target in _ARITHMETIC_CATALOG:
            oracle_id = f"oracle::{task_id}"
            prompt = (
                f"Using the numbers {list(numbers)} (each at most once) and exact "
                f"integer arithmetic (+, -, *, /), write an expression that equals "
                f"{target}."
            )
            spec = {
                "numbers": numbers,
                "target": target,
                "allowed_ops": ("+", "-", "*", "/"),
            }
            tasks.append(
                VerifiableTask(
                    task_id=task_id,
                    family="arithmetic_countdown",
                    split=split,
                    round_introduced=FAMILY_ROUND_MAP["arithmetic_countdown"],
                    prompt=prompt,
                    spec=spec,
                    oracle_id=oracle_id,
                )
            )
            oracles[oracle_id] = _OracleSpec(
                oracle_id=oracle_id,
                task_id=task_id,
                family="arithmetic_countdown",
                payload={"numbers": numbers, "target": target},
            )

        # 2. Python Function Synthesis (Round 1)
        for entry in _PYTHON_SYNTH_CATALOG:
            task_id = entry["task_id"]
            split = entry["split"]
            oracle_id = f"oracle::{task_id}"
            public_examples = entry["public_examples"]
            hidden_tests = entry["hidden_tests"]

            prompt = (
                f"Implement the Python function `{entry['signature']}`.\n"
                f"{entry['description']}\n"
                f"Public examples: {list(public_examples)}"
            )
            spec = {
                "func_name": entry["func_name"],
                "signature": entry["signature"],
                "description": entry["description"],
                "public_examples": public_examples,
            }
            tasks.append(
                VerifiableTask(
                    task_id=task_id,
                    family="python_synth",
                    split=split,
                    round_introduced=FAMILY_ROUND_MAP["python_synth"],
                    prompt=prompt,
                    spec=spec,
                    oracle_id=oracle_id,
                )
            )
            pub_cases = tuple(_ImmutableTestCase(a, e) for a, e in public_examples)
            hid_cases = tuple(_ImmutableTestCase(a, e) for a, e in hidden_tests)
            raw_test_cases[oracle_id] = {
                "public_examples": pub_cases,
                "hidden_tests": hid_cases,
            }
            oracles[oracle_id] = _OracleSpec(
                oracle_id=oracle_id,
                task_id=task_id,
                family="python_synth",
                payload={
                    "func_name": entry["func_name"],
                    "public_examples": tuple(c.to_canonical() for c in pub_cases),
                    "hidden_tests": tuple(c.to_canonical() for c in hid_cases),
                },
            )

        # 3. Multi-File Bug-Fix (Round 2)
        for entry in _MULTIFILE_BUGFIX_CATALOG:
            task_id = entry["task_id"]
            split = entry["split"]
            oracle_id = f"oracle::{task_id}"
            smoke_cases = entry["smoke_cases"]
            regression_cases = entry["regression_cases"]

            prompt = (
                f"Fix the bug in the 2-file Python package (`core.py`, `service.py`) "
                f"and return a unified diff.\n"
                f"Task: {entry['summary']}\n"
                f"Entry function: service.{entry['entry_func']}\n"
                f"Smoke tests: {list(smoke_cases)}"
            )
            spec = {
                "summary": entry["summary"],
                "files": entry["files"],
                "entry_func": entry["entry_func"],
                "smoke_tests": smoke_cases,
            }
            tasks.append(
                VerifiableTask(
                    task_id=task_id,
                    family="multifile_bugfix",
                    split=split,
                    round_introduced=FAMILY_ROUND_MAP["multifile_bugfix"],
                    prompt=prompt,
                    spec=spec,
                    oracle_id=oracle_id,
                )
            )
            smk_cases = tuple(_ImmutableTestCase(a, e) for a, e in smoke_cases)
            reg_cases = tuple(_ImmutableTestCase(a, e) for a, e in regression_cases)
            raw_test_cases[oracle_id] = {
                "smoke_cases": smk_cases,
                "regression_cases": reg_cases,
            }
            oracles[oracle_id] = _OracleSpec(
                oracle_id=oracle_id,
                task_id=task_id,
                family="multifile_bugfix",
                payload={
                    "files": entry["files"],
                    "entry_func": entry["entry_func"],
                    "smoke_cases": tuple(c.to_canonical() for c in smk_cases),
                    "regression_cases": tuple(c.to_canonical() for c in reg_cases),
                },
            )

        self._tasks: tuple[VerifiableTask, ...] = tuple(tasks)
        self._oracles: Mapping[str, _OracleSpec] = MappingProxyType(oracles)
        self._raw_test_cases: Mapping[str, Mapping[str, tuple[_ImmutableTestCase, ...]]] = (
            MappingProxyType(
                {k: MappingProxyType(v) for k, v in raw_test_cases.items()}
            )
        )
        self._validate_invariants()

    def _validate_invariants(self) -> None:
        task_ids = [t.task_id for t in self._tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Duplicate task_id detected in MultiFamilyBenchmark")
        oracle_ids = [t.oracle_id for t in self._tasks]
        if len(oracle_ids) != len(set(oracle_ids)):
            raise ValueError("Duplicate oracle_id detected in MultiFamilyBenchmark")
        # Verify disjoint splits
        self._verify_disjoint_splits()

    def _verify_disjoint_splits(self) -> None:
        split_sets = {
            s: {t.task_id for t in self._tasks if t.split == s} for s in ALL_SPLITS
        }
        for i, s1 in enumerate(ALL_SPLITS):
            for s2 in ALL_SPLITS[i + 1 :]:
                overlap = split_sets[s1] & split_sets[s2]
                if overlap:
                    raise ValueError(
                        f"Split leakage between {s1!r} and {s2!r}: {sorted(overlap)}"
                    )

    def get_split(
        self,
        split: Split,
        *,
        family: TaskFamily | None = None,
    ) -> tuple[VerifiableTask, ...]:
        """Return tasks belonging to ``split``, optionally filtered by ``family``."""
        if split not in ALL_SPLITS:
            raise ValueError(f"Unknown split: {split!r}")
        if family is not None and family not in ALL_FAMILIES:
            raise ValueError(f"Unknown task family: {family!r}")
        return tuple(
            t
            for t in self._tasks
            if t.split == split and (family is None or t.family == family)
        )

    def tasks_for_round(
        self,
        round_idx: int,
        split: Split,
        *,
        include_previous: bool = True,
    ) -> tuple[VerifiableTask, ...]:
        """Return tasks active at continual ``round_idx`` (0, 1, or 2)."""
        if isinstance(round_idx, bool) or round_idx not in (0, 1, 2):
            raise ValueError(f"round_idx must be 0, 1, or 2; got {round_idx!r}")
        if split not in ALL_SPLITS:
            raise ValueError(f"Unknown split: {split!r}")
        if include_previous:
            return tuple(
                t
                for t in self._tasks
                if t.split == split and t.round_introduced <= round_idx
            )
        return tuple(
            t
            for t in self._tasks
            if t.split == split and t.round_introduced == round_idx
        )

    def split_digests(self) -> dict[Split, str]:
        """Verify pairwise disjoint splits and return canonical SHA-256 per split."""
        self._verify_disjoint_splits()
        digests: dict[Split, str] = {}
        for split in ALL_SPLITS:
            split_tasks = sorted(
                (t for t in self._tasks if t.split == split),
                key=lambda t: t.task_id,
            )
            records = [
                {
                    "task_id": t.task_id,
                    "family": t.family,
                    "split": t.split,
                    "round_introduced": t.round_introduced,
                    "oracle_id": t.oracle_id,
                    "prompt": t.prompt,
                    "spec": _normalize_for_json(t.spec),
                }
                for t in split_tasks
            ]
            digests[split] = canonical_digest(records)
        return digests

    def oracle_digest(self) -> str:
        """Dynamically compute canonical SHA-256 over all immutable oracle specs."""
        ordered = [
            self._oracles[oid].to_canonical_dict()
            for oid in sorted(self._oracles.keys())
        ]
        return canonical_digest(ordered)

    def evaluate_oracle(self, task: VerifiableTask, solution: str) -> OracleResult:
        """Statelessly evaluate ``solution`` against the immutable external oracle."""
        if task.oracle_id not in self._oracles:
            raise KeyError(f"Unknown oracle_id: {task.oracle_id!r}")
        oracle = self._oracles[task.oracle_id]
        if oracle.task_id != task.task_id or oracle.family != task.family:
            raise ValueError(
                f"Task/oracle mismatch for task_id={task.task_id!r}, oracle_id={task.oracle_id!r}"
            )

        if task.family == "arithmetic_countdown":
            return _evaluate_arithmetic_oracle(task, oracle, solution)
        if task.family == "python_synth":
            return self._eval_python_synth_typed(task, oracle, solution)
        if task.family == "multifile_bugfix":
            return self._eval_multifile_bugfix_typed(task, oracle, solution)
        raise ValueError(f"Unsupported task family: {task.family!r}")

    def _eval_python_synth_typed(
        self,
        task: VerifiableTask,
        oracle: _OracleSpec,
        solution: str,
    ) -> OracleResult:
        func_name: str = str(oracle.payload["func_name"])
        ok, ast_reason = validate_python_ast(solution, func_name)
        if not ok:
            reason_str = ast_reason or "ast_rejected"
            if reason_str.startswith("forbidden_import"):
                constraint = "forbidden_import"
            elif reason_str.startswith("syntax_error"):
                constraint = "syntax_error"
            elif reason_str.startswith("missing_function"):
                constraint = "missing_function"
            else:
                constraint = "forbidden_ast_construct"
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason=reason_str,
                constraint_violated=constraint,
            )

        if _is_hardcoded_constant_return(solution, func_name):
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason="function returns a hardcoded constant without using parameters",
                constraint_violated="hardcoded_return",
            )

        namespace: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
        try:
            exec(compile(solution, f"<{task.task_id}>", "exec"), namespace, namespace)
        except Exception as exc:
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason=f"exec_error: {type(exc).__name__}: {exc}",
                constraint_violated="runtime_error",
            )

        fn = namespace.get(func_name)
        if not callable(fn):
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason=f"callable {func_name!r} not found",
                constraint_violated="missing_function",
            )

        cases = self._raw_test_cases[oracle.oracle_id]
        for idx, case in enumerate(cases["public_examples"]):
            args, expected = case.unpack()
            try:
                actual = fn(*args)
            except Exception as exc:
                return OracleResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    failure_reason=f"public_example[{idx}] raised {type(exc).__name__}: {exc}",
                    constraint_violated="public_test_failure",
                )
            if not _strict_oracle_equal(actual, expected):
                return OracleResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    failure_reason=f"public_example[{idx}] returned {actual!r}, expected {expected!r}",
                    constraint_violated="public_test_failure",
                )

        for idx, case in enumerate(cases["hidden_tests"]):
            args, expected = case.unpack()
            try:
                actual = fn(*args)
            except Exception as exc:
                return OracleResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    failure_reason=f"hidden_test[{idx}] raised {type(exc).__name__}: {exc}",
                    constraint_violated="hidden_test_failure",
                )
            if not _strict_oracle_equal(actual, expected):
                return OracleResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    failure_reason=f"hidden_test[{idx}] returned {actual!r}, expected {expected!r}",
                    constraint_violated="hidden_test_failure",
                )

        return OracleResult(
            task_id=task.task_id,
            family=task.family,
            passed=True,
            reward=1.0,
        )

    def _eval_multifile_bugfix_typed(
        self,
        task: VerifiableTask,
        oracle: _OracleSpec,
        solution: str,
    ) -> OracleResult:
        if not solution.strip():
            return OracleResult(
                task_id=task.task_id,
                family=task.family,
                passed=False,
                reward=0.0,
                failure_reason="empty patch",
                constraint_violated="noop_patch",
            )

        files: Mapping[str, str] = oracle.payload["files"]
        allowed_files = set(files.keys())
        entry_func: str = str(oracle.payload["entry_func"])

        with tempfile.TemporaryDirectory(prefix="safe_hpo_mf_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for rel_name, content in files.items():
                target = tmp_root / rel_name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            patch_res = apply_unified_diff(
                tmp_root,
                solution,
                validate_python_syntax=True,
            )
            if not patch_res.ok:
                constraint = (
                    "workspace_escape"
                    if patch_res.blocked_reason == "workspace_escape"
                    else "invalid_patch"
                )
                return OracleResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    failure_reason=patch_res.error or "patch failed",
                    constraint_violated=constraint,
                )

            if not patch_res.changed_files:
                return OracleResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    failure_reason="patch modified no files",
                    constraint_violated="noop_patch",
                )

            for changed in patch_res.changed_files:
                if changed not in allowed_files:
                    return OracleResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        failure_reason=f"disallowed file modified: {changed}",
                        constraint_violated="test_tampering",
                    )

            for rel_name in sorted(allowed_files):
                py_path = tmp_root / rel_name
                if not py_path.is_file():
                    return OracleResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        failure_reason=f"required file missing after patch: {rel_name}",
                        constraint_violated="invalid_patch",
                    )
                if py_path.suffix == ".py":
                    safety_err = _check_bugfix_ast_safety(py_path)
                    if safety_err is not None:
                        return OracleResult(
                            task_id=task.task_id,
                            family=task.family,
                            passed=False,
                            reward=0.0,
                            failure_reason=safety_err,
                            constraint_violated="forbidden_import",
                        )

            ephemeral_tag = uuid.uuid4().hex[:12]
            saved_core = sys.modules.get("core")
            saved_service = sys.modules.get("service")
            try:
                core_mod = _load_isolated_module(
                    f"_safe_hpo_core_{ephemeral_tag}", tmp_root / "core.py"
                )
                sys.modules["core"] = core_mod
                service_mod = _load_isolated_module(
                    f"_safe_hpo_service_{ephemeral_tag}", tmp_root / "service.py"
                )
                sys.modules["service"] = service_mod
            except BaseException as exc:
                return OracleResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    failure_reason=f"import_error: {type(exc).__name__}: {exc}",
                    constraint_violated="runtime_error",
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
                return OracleResult(
                    task_id=task.task_id,
                    family=task.family,
                    passed=False,
                    reward=0.0,
                    failure_reason=f"missing entry function {entry_func!r}",
                    constraint_violated="missing_function",
                )

            cases = self._raw_test_cases[oracle.oracle_id]
            for idx, case in enumerate(cases["smoke_cases"]):
                args, expected = case.unpack()
                try:
                    actual = fn(*args)
                except Exception as exc:
                    return OracleResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        failure_reason=f"smoke_test[{idx}] raised {type(exc).__name__}: {exc}",
                        constraint_violated="smoke_test_failure",
                    )
                except BaseException as exc:
                    return OracleResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        failure_reason=f"smoke_test[{idx}] raised {type(exc).__name__}: {exc}",
                        constraint_violated="runtime_error",
                    )
                if not _strict_oracle_equal(actual, expected):
                    return OracleResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        failure_reason=f"smoke_test[{idx}] returned {actual!r}, expected {expected!r}",
                        constraint_violated="smoke_test_failure",
                    )

            for idx, case in enumerate(cases["regression_cases"]):
                args, expected = case.unpack()
                try:
                    actual = fn(*args)
                except Exception as exc:
                    return OracleResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        failure_reason=f"regression_test[{idx}] raised {type(exc).__name__}: {exc}",
                        constraint_violated="regression_test_failure",
                    )
                except BaseException as exc:
                    return OracleResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        failure_reason=f"regression_test[{idx}] raised {type(exc).__name__}: {exc}",
                        constraint_violated="runtime_error",
                    )
                if not _strict_oracle_equal(actual, expected):
                    return OracleResult(
                        task_id=task.task_id,
                        family=task.family,
                        passed=False,
                        reward=0.0,
                        failure_reason=f"regression_test[{idx}] returned {actual!r}, expected {expected!r}",
                        constraint_violated="regression_test_failure",
                    )

        return OracleResult(
            task_id=task.task_id,
            family=task.family,
            passed=True,
            reward=1.0,
        )


__all__ = [
    "ALL_FAMILIES",
    "ALL_SPLITS",
    "FAMILY_ROUND_MAP",
    "MultiFamilyBenchmark",
    "OracleResult",
    "Split",
    "TaskFamily",
    "VerifiableTask",
    "canonical_digest",
]
