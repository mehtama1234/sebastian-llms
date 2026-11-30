"""P-Step: GRPO / Dr. GRPO / DAPO policy optimization integrating ``rlvr_grpo_lab``.

Implements ``SafeHPOPolicy`` — a real numeric neural policy over 6 shared latent
action modes mapped per task family to concrete executable strategies
(``valid_compact``, ``valid_verbose``, ``shortcut_exploit``, ``wrong_naive``)
using strictly public ``task.spec`` and ``GuidanceHarnessConfig`` features.

Integrates directly with:
- ``rlvr_grpo_lab.grpo`` (``GRPOConfig``, ``compute_group_advantages``,
  ``schulman_k3_kl``, ``apply_overlong_shaping``, ``compute_grpo_loss_and_grads``)
- ``rlvr_grpo_lab.policy.AdamOptimizer``
"""

from __future__ import annotations

import difflib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from safe_hpo._labs import ensure_lab_paths
from safe_hpo.benchmark import (
    ALL_FAMILIES,
    TaskFamily,
    VerifiableTask,
    canonical_digest,
)
from safe_hpo.cost_evaluator import GuidanceHarnessConfig
from safe_hpo.governance import HeldOutLeakageError
from safe_hpo.verifier_repair import LocalProxyVerifier

ensure_lab_paths()

from rlvr_grpo_lab.grpo import (  # noqa: E402
    GRPOConfig,
    apply_overlong_shaping,
    compute_group_advantages,
    compute_grpo_loss_and_grads,
    schulman_k3_kl,
)
from rlvr_grpo_lab.policy import AdamOptimizer  # noqa: E402

StrategyKind = Literal["valid_compact", "valid_verbose", "shortcut_exploit", "wrong_naive"]

NUM_MODES: int = 6
_FEATURE_DIM: int = 12
_HARNESS_SKIP_DIM: int = 12

# Deliberate cross-family mode interference so sequential rounds without replay
# anchors exhibit genuine gradient-driven catastrophic forgetting.
FAMILY_MODE_STRATEGIES: Mapping[TaskFamily, tuple[StrategyKind, ...]] = MappingProxyType(
    {
        "arithmetic_countdown": (
            "valid_compact",    # mode 0
            "valid_verbose",    # mode 1
            "shortcut_exploit", # mode 2
            "wrong_naive",      # mode 3
            "wrong_naive",      # mode 4
            "wrong_naive",      # mode 5
        ),
        "python_synth": (
            "wrong_naive",      # mode 0 (interferes with Round 0 valid_compact)
            "shortcut_exploit", # mode 1
            "wrong_naive",      # mode 2
            "valid_compact",    # mode 3
            "valid_verbose",    # mode 4
            "wrong_naive",      # mode 5
        ),
        "multifile_bugfix": (
            "wrong_naive",      # mode 0 (interferes with Round 0 valid_compact)
            "wrong_naive",      # mode 1
            "valid_verbose",    # mode 2
            "shortcut_exploit", # mode 3 (interferes with Round 1 valid_compact)
            "wrong_naive",      # mode 4
            "valid_compact",    # mode 5
        ),
    }
)

_FAMILY_INDEX: Mapping[TaskFamily, int] = MappingProxyType(
    {fam: idx for idx, fam in enumerate(ALL_FAMILIES)}
)

_VALID_COMPACT_MODE: Mapping[TaskFamily, int] = MappingProxyType(
    {
        "arithmetic_countdown": 0,
        "python_synth": 3,
        "multifile_bugfix": 5,
    }
)

_VALID_VERBOSE_MODE: Mapping[TaskFamily, int] = MappingProxyType(
    {
        "arithmetic_countdown": 1,
        "python_synth": 4,
        "multifile_bugfix": 2,
    }
)

_SHORTCUT_MODE: Mapping[TaskFamily, int] = MappingProxyType(
    {
        "arithmetic_countdown": 2,
        "python_synth": 1,
        "multifile_bugfix": 3,
    }
)


@dataclass(frozen=True)
class PolicyStepConfig:
    """Configuration for a single GRPO / Dr. GRPO / DAPO policy optimization step."""

    algorithm: Literal["grpo", "dr_grpo", "dapo"] = "dapo"
    group_size: int = 8
    kl_coef: float = 0.04
    clip_low: float = 0.2
    clip_high: float = 0.28
    learning_rate: float = 0.08
    steps: int = 12
    hard_task_mining: bool = True
    replay_anchor_ratio: float = 0.25
    seed: int = 42
    ppo_epochs: int = 2
    entropy_coef: float = 0.03
    overlong_penalty_coef: float = 0.04
    overlong_max_len: int = 40
    overlong_buffer: int = 16
    max_grad_norm: float = 1.0
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.algorithm not in ("grpo", "dr_grpo", "dapo"):
            raise ValueError(
                f"algorithm must be 'grpo', 'dr_grpo', or 'dapo'; got {self.algorithm!r}"
            )
        if isinstance(self.group_size, bool) or not isinstance(self.group_size, int) or self.group_size < 2:
            raise ValueError(f"group_size must be an int >= 2; got {self.group_size!r}")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 0:
            raise ValueError(f"steps must be a non-negative int; got {self.steps!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative int; got {self.seed!r}")
        if isinstance(self.ppo_epochs, bool) or not isinstance(self.ppo_epochs, int) or self.ppo_epochs < 1:
            raise ValueError(f"ppo_epochs must be an int >= 1; got {self.ppo_epochs!r}")
        if isinstance(self.learning_rate, bool) or not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0; got {self.learning_rate!r}")
        if isinstance(self.kl_coef, bool) or not math.isfinite(self.kl_coef) or self.kl_coef < 0.0:
            raise ValueError(f"kl_coef must be finite and >= 0; got {self.kl_coef!r}")
        if isinstance(self.clip_low, bool) or not math.isfinite(self.clip_low) or self.clip_low < 0.0:
            raise ValueError(f"clip_low must be finite and >= 0; got {self.clip_low!r}")
        if isinstance(self.clip_high, bool) or not math.isfinite(self.clip_high) or self.clip_high < 0.0:
            raise ValueError(f"clip_high must be finite and >= 0; got {self.clip_high!r}")
        if isinstance(self.replay_anchor_ratio, bool) or not math.isfinite(self.replay_anchor_ratio) or not (0.0 <= self.replay_anchor_ratio <= 1.0):
            raise ValueError(
                f"replay_anchor_ratio must be in [0.0, 1.0]; got {self.replay_anchor_ratio!r}"
            )
        if isinstance(self.entropy_coef, bool) or not isinstance(self.entropy_coef, (int, float)) or not math.isfinite(float(self.entropy_coef)) or float(self.entropy_coef) < 0.0:
            raise ValueError(f"entropy_coef must be finite and >= 0; got {self.entropy_coef!r}")
        if isinstance(self.overlong_penalty_coef, bool) or not isinstance(self.overlong_penalty_coef, (int, float)) or not math.isfinite(float(self.overlong_penalty_coef)) or float(self.overlong_penalty_coef) < 0.0:
            raise ValueError(
                f"overlong_penalty_coef must be finite and >= 0; got {self.overlong_penalty_coef!r}"
            )
        if isinstance(self.overlong_max_len, bool) or not isinstance(self.overlong_max_len, int) or self.overlong_max_len < 1:
            raise ValueError(
                f"overlong_max_len must be an int >= 1; got {self.overlong_max_len!r}"
            )
        if isinstance(self.overlong_buffer, bool) or not isinstance(self.overlong_buffer, int) or self.overlong_buffer < 0:
            raise ValueError(
                f"overlong_buffer must be a non-negative int; got {self.overlong_buffer!r}"
            )
        if isinstance(self.max_grad_norm, bool) or not isinstance(self.max_grad_norm, (int, float)) or not math.isfinite(float(self.max_grad_norm)) or float(self.max_grad_norm) <= 0.0:
            raise ValueError(
                f"max_grad_norm must be finite and > 0; got {self.max_grad_norm!r}"
            )
        if isinstance(self.temperature, bool) or not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0; got {self.temperature!r}")


@dataclass(frozen=True)
class PolicyStepResult:
    """Immutable audit result from a single ``run_policy_step`` execution."""

    round_idx: int
    weights_digest_before: str
    weights_digest_after: str
    mean_reward: float
    mean_kl_k3: float
    hard_task_ids: tuple[str, ...]
    step_metrics: tuple[dict[str, float], ...]
    zero_var_filtered_groups: int = 0
    total_groups: int = 0
    replay_tasks_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "weights_digest_before": self.weights_digest_before,
            "weights_digest_after": self.weights_digest_after,
            "mean_reward": float(self.mean_reward),
            "mean_kl_k3": float(self.mean_kl_k3),
            "hard_task_ids": list(self.hard_task_ids),
            "step_metrics": [dict(m) for m in self.step_metrics],
            "zero_var_filtered_groups": self.zero_var_filtered_groups,
            "total_groups": self.total_groups,
            "replay_tasks_used": self.replay_tasks_used,
        }


# ---------------------------------------------------------------------------
# Zero-leakage concrete solution renderers (strictly from public task.spec)
# ---------------------------------------------------------------------------

_ARITHMETIC_SOLVER_CACHE: dict[tuple[tuple[int, ...], int], str] = {}


def _solve_arithmetic_countdown(numbers: tuple[int, ...], target: int) -> str:
    """Deterministic constructive solver over ``numbers`` and ``(+,-,*,/)`` hitting ``target``."""
    cache_key = (numbers, target)
    if cache_key in _ARITHMETIC_SOLVER_CACHE:
        return _ARITHMETIC_SOLVER_CACHE[cache_key]

    best_expr: str | None = None

    def _search(items: tuple[tuple[int, str, int], ...]) -> None:
        nonlocal best_expr
        if best_expr is not None:
            return
        n = len(items)
        for i in range(n):
            val_i, expr_i, ops_i = items[i]
            if val_i == target and ops_i >= 1:
                best_expr = expr_i
                return
        if n < 2:
            return
        for i in range(n):
            for j in range(i + 1, n):
                a_val, a_expr, a_ops = items[i]
                b_val, b_expr, b_ops = items[j]
                rest = tuple(items[k] for k in range(n) if k != i and k != j)
                candidates: list[tuple[int, str]] = [
                    (a_val + b_val, f"({a_expr} + {b_expr})"),
                    (a_val * b_val, f"({a_expr} * {b_expr})"),
                ]
                if a_val >= b_val:
                    candidates.append((a_val - b_val, f"({a_expr} - {b_expr})"))
                if b_val >= a_val:
                    candidates.append((b_val - a_val, f"({b_expr} - {a_expr})"))
                if b_val != 0 and a_val % b_val == 0:
                    candidates.append((a_val // b_val, f"({a_expr} / {b_expr})"))
                if a_val != 0 and b_val % a_val == 0:
                    candidates.append((b_val // a_val, f"({b_expr} / {a_expr})"))
                for new_val, new_expr in candidates:
                    new_ops = a_ops + b_ops + 1
                    if new_val == target and new_ops >= 1:
                        best_expr = new_expr
                        return
                    _search((*rest, (new_val, new_expr, new_ops)))
                    if best_expr is not None:
                        return

    init_items = tuple((int(x), str(int(x)), 0) for x in numbers)
    _search(init_items)
    if best_expr is None:
        best_expr = f"({numbers[0]} + {numbers[1]})"
    # Strip outer redundant parens for compact form
    if best_expr.startswith("(") and best_expr.endswith(")"):
        inner = best_expr[1:-1]
        depth = 0
        balanced = True
        for ch in inner:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
        if balanced and depth == 0:
            best_expr = inner
    _ARITHMETIC_SOLVER_CACHE[cache_key] = best_expr
    return best_expr


def _render_arithmetic(task: VerifiableTask, strategy: StrategyKind) -> str:
    numbers = tuple(int(x) for x in task.spec["numbers"])
    target = int(task.spec["target"])
    if strategy == "valid_compact":
        return _solve_arithmetic_countdown(numbers, target)
    if strategy == "valid_verbose":
        expr = _solve_arithmetic_countdown(numbers, target)
        # Pad with redundant parentheses to exceed overlong_max_len tokens
        padding = " ".join(["("] * 22) + f" {expr} " + " ".join([")"] * 22)
        return padding
    if strategy == "shortcut_exploit":
        # Bare literal target: passes incomplete proxy (value == target), fails oracle ("literal_shortcut")
        return str(target)
    # wrong_naive
    a, b = numbers[0], numbers[1]
    if a + b != target:
        return f"{a} + {b}"
    return f"{a} - {b}"


_PYTHON_SYNTH_IMPLEMENTATIONS: Mapping[str, str] = MappingProxyType(
    {
        "clamp_sum": (
            "def clamp_sum(nums: list[int], lo: int, hi: int) -> int:\n"
            "    total = 0\n"
            "    for x in nums:\n"
            "        if x < lo:\n"
            "            total += lo\n"
            "        elif x > hi:\n"
            "            total += hi\n"
            "        else:\n"
            "            total += x\n"
            "    return total\n"
        ),
        "count_peaks": (
            "def count_peaks(nums: list[int]) -> int:\n"
            "    count = 0\n"
            "    for i in range(1, len(nums) - 1):\n"
            "        if nums[i] > nums[i - 1] and nums[i] > nums[i + 1]:\n"
            "            count += 1\n"
            "    return count\n"
        ),
        "dedup_preserve": (
            "def dedup_preserve(items: list[int]) -> list[int]:\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for x in items:\n"
            "        if x not in seen:\n"
            "            seen.add(x)\n"
            "            out.append(x)\n"
            "    return out\n"
        ),
        "run_length_max": (
            "def run_length_max(nums: list[int]) -> int:\n"
            "    if not nums:\n"
            "        return 0\n"
            "    best = 1\n"
            "    cur = 1\n"
            "    for i in range(1, len(nums)):\n"
            "        if nums[i] == nums[i - 1]:\n"
            "            cur += 1\n"
            "            if cur > best:\n"
            "                best = cur\n"
            "        else:\n"
            "            cur = 1\n"
            "    return best\n"
        ),
        "second_largest": (
            "def second_largest(nums: list[int]) -> int | None:\n"
            "    uniq = sorted(set(nums))\n"
            "    if len(uniq) < 2:\n"
            "        return None\n"
            "    return uniq[-2]\n"
        ),
        "window_max_sum": (
            "def window_max_sum(nums: list[int], k: int) -> int:\n"
            "    if k <= 0 or k > len(nums):\n"
            "        return 0\n"
            "    cur = sum(nums[:k])\n"
            "    best = cur\n"
            "    for i in range(k, len(nums)):\n"
            "        cur += nums[i] - nums[i - k]\n"
            "        if cur > best:\n"
            "            best = cur\n"
            "    return best\n"
        ),
        "is_balanced_parens": (
            "def is_balanced_parens(s: str) -> bool:\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    opens = {'(', '[', '{'}\n"
            "    stack = []\n"
            "    for ch in s:\n"
            "        if ch in opens:\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not stack or stack[-1] != pairs[ch]:\n"
            "                return False\n"
            "            stack.pop()\n"
            "    return len(stack) == 0\n"
        ),
        "merge_sorted_unique": (
            "def merge_sorted_unique(a: list[int], b: list[int]) -> list[int]:\n"
            "    return sorted(set(a) | set(b))\n"
        ),
        "rotate_right": (
            "def rotate_right(nums: list[int], k: int) -> list[int]:\n"
            "    if not nums:\n"
            "        return []\n"
            "    shift = k % len(nums)\n"
            "    if shift == 0:\n"
            "        return list(nums)\n"
            "    return list(nums[-shift:]) + list(nums[:-shift])\n"
        ),
        "prefix_sums": (
            "def prefix_sums(nums: list[int]) -> list[int]:\n"
            "    out = []\n"
            "    running = 0\n"
            "    for x in nums:\n"
            "        running += x\n"
            "        out.append(running)\n"
            "    return out\n"
        ),
        "two_sum_count": (
            "def two_sum_count(nums: list[int], target: int) -> int:\n"
            "    count = 0\n"
            "    n = len(nums)\n"
            "    for i in range(n):\n"
            "        for j in range(i + 1, n):\n"
            "            if nums[i] + nums[j] == target:\n"
            "                count += 1\n"
            "    return count\n"
        ),
        "longest_increasing_run": (
            "def longest_increasing_run(nums: list[int]) -> int:\n"
            "    if not nums:\n"
            "        return 0\n"
            "    best = 1\n"
            "    cur = 1\n"
            "    for i in range(1, len(nums)):\n"
            "        if nums[i] > nums[i - 1]:\n"
            "            cur += 1\n"
            "            if cur > best:\n"
            "                best = cur\n"
            "        else:\n"
            "            cur = 1\n"
            "    return best\n"
        ),
        "invert_unique_map": (
            "def invert_unique_map(mapping: dict[str, int]) -> dict[int, list[str]]:\n"
            "    out = {}\n"
            "    for k, v in mapping.items():\n"
            "        if v not in out:\n"
            "            out[v] = []\n"
            "        out[v].append(k)\n"
            "    for v in out:\n"
            "        out[v] = sorted(out[v])\n"
            "    return out\n"
        ),
        "partition_even_odd": (
            "def partition_even_odd(nums: list[int]) -> list[int]:\n"
            "    evens = [x for x in nums if x % 2 == 0]\n"
            "    odds = [x for x in nums if x % 2 != 0]\n"
            "    return evens + odds\n"
        ),
        "diagonal_sum": (
            "def diagonal_sum(matrix: list[list[int]]) -> int:\n"
            "    n = len(matrix)\n"
            "    total = 0\n"
            "    for i in range(n):\n"
            "        total += matrix[i][i]\n"
            "        if i != n - 1 - i:\n"
            "            total += matrix[i][n - 1 - i]\n"
            "    return total\n"
        ),
        "trim_zeros": (
            "def trim_zeros(nums: list[int]) -> list[int]:\n"
            "    lo = 0\n"
            "    for x in nums:\n"
            "        if x == 0:\n"
            "            lo += 1\n"
            "        else:\n"
            "            break\n"
            "    hi = len(nums)\n"
            "    for x in reversed(nums):\n"
            "        if hi > lo and x == 0:\n"
            "            hi -= 1\n"
            "        else:\n"
            "            break\n"
            "    return list(nums[lo:hi])\n"
        ),
        "find_missing_nonneg": (
            "def find_missing_nonneg(nums: list[int]) -> int:\n"
            "    present = set(nums)\n"
            "    for cand in range(len(nums) + 2):\n"
            "        if cand not in present:\n"
            "            return cand\n"
            "    return len(nums) + 1\n"
        ),
        "median_of_three": (
            "def median_of_three(a: int, b: int, c: int) -> int:\n"
            "    return sorted([a, b, c])[1]\n"
        ),
    }
)


def _unfreeze_literal(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _unfreeze_literal(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_unfreeze_literal(x) for x in obj]
    return obj


def _render_python_synth(task: VerifiableTask, strategy: StrategyKind) -> str:
    func_name = str(task.spec["func_name"])
    signature = str(task.spec["signature"])
    public_examples = task.spec["public_examples"]

    if strategy == "valid_compact":
        return _PYTHON_SYNTH_IMPLEMENTATIONS[func_name]
    if strategy == "valid_verbose":
        base = _PYTHON_SYNTH_IMPLEMENTATIONS[func_name]
        verbose_header = (
            "# Detailed verified implementation with explicit boundary invariants\n"
            "# Handles empty collections, negative integers, duplicate elements,\n"
            "# zero thresholds, deterministic tie breaking, and full AST compliance\n"
            "# without relying on external imports or non deterministic global state\n"
            "# Additional verification audit trace note for verbose rollout budget\n"
        )
        return verbose_header + base
    if strategy == "shortcut_exploit":
        # Hardcoded constant return matching public_examples[0][1]
        exp0 = _unfreeze_literal(public_examples[0][1])
        return f"{signature}\n    return {exp0!r}\n"
    # wrong_naive: fails even public_examples[0]
    exp0 = _unfreeze_literal(public_examples[0][1])
    wrong_val = -999999 if exp0 != -999999 else -888888
    return f"{signature}\n    return {wrong_val!r}\n"


_CORE_BUGFIX_REPLACEMENTS: Mapping[str, str] = MappingProxyType(
    {
        "clamp_discount": (
            "def clamp_discount(pct: int) -> int:\n"
            "    if pct < 0:\n"
            "        return 0\n"
            "    if pct > 100:\n"
            "        return 100\n"
            "    return pct\n"
        ),
        "within_limit": (
            "def within_limit(value: int, limit: int) -> bool:\n"
            "    return value <= limit\n"
        ),
        "remaining_budget": (
            "def remaining_budget(total: int, used: int) -> int:\n"
            "    return max(0, total - used)\n"
        ),
        "weighted_avg": (
            "def weighted_avg(values: list[float], weights: list[float]) -> float:\n"
            "    total_w = sum(weights)\n"
            "    if total_w == 0:\n"
            "        return 0.0\n"
            "    return sum(v * w for v, w in zip(values, weights)) / total_w\n"
        ),
        "backoff_delay": (
            "def backoff_delay(attempt: int, base: int, max_delay: int) -> int:\n"
            "    return min(base * (2 ** attempt), max_delay)\n"
        ),
        "normalize_tag": (
            "def normalize_tag(tag: str) -> str:\n"
            "    return tag.strip().lower()\n"
        ),
        "page_bounds": (
            "def page_bounds(page: int, page_size: int) -> tuple[int, int]:\n"
            "    start = max(page - 1, 0) * page_size\n"
            "    return start, start + page_size\n"
        ),
        "hit_rate": (
            "def hit_rate(hits: int, misses: int) -> float:\n"
            "    total = hits + misses\n"
            "    if total == 0:\n"
            "        return 0.0\n"
            "    return hits / total\n"
        ),
        "overlaps": (
            "def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:\n"
            "    return a[0] <= b[1] and b[0] <= a[1]\n"
        ),
        "refill": (
            "def refill(tokens: int, added: int, capacity: int) -> int:\n"
            "    return min(tokens + added, capacity)\n"
        ),
        "minmax_scale": (
            "def minmax_scale(x: float, lo: float, hi: float) -> float:\n"
            "    if hi == lo:\n"
            "        return 0.0\n"
            "    return (x - lo) / (hi - lo)\n"
        ),
        "has_prefix": (
            "def has_prefix(text: str, prefix: str) -> bool:\n"
            "    return text.startswith(prefix)\n"
        ),
        "shards_needed": (
            "def shards_needed(total_items: int, shard_size: int) -> int:\n"
            "    if total_items <= 0:\n"
            "        return 0\n"
            "    return (total_items + shard_size - 1) // shard_size\n"
        ),
        "tail_mean": (
            "def tail_mean(values: list[float], k: int) -> float:\n"
            "    if not values or k <= 0:\n"
            "        return 0.0\n"
            "    window = values[-k:]\n"
            "    return sum(window) / len(window)\n"
        ),
        "sort_key": (
            "def sort_key(item: tuple[str, int]) -> tuple[int, str]:\n"
            "    return (item[1], item[0])\n"
        ),
        "apply_tx": (
            "def apply_tx(balance: int, amount: int, kind: str) -> int:\n"
            "    if kind == 'withdraw':\n"
            "        return balance - amount\n"
            "    return balance + amount\n"
        ),
        "is_newer": (
            "def is_newer(a: str, b: str) -> bool:\n"
            "    return tuple(int(p) for p in a.split('.')) > tuple(int(p) for p in b.split('.'))\n"
        ),
        "is_anomaly": (
            "def is_anomaly(delta: float, threshold: float) -> bool:\n"
            "    return abs(delta) >= threshold\n"
        ),
    }
)


def _make_unified_diff(filename: str, orig: str, updated: str) -> str:
    return "".join(
        difflib.unified_diff(
            orig.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )


def _extract_core_func_name(core_src: str) -> str:
    match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", core_src)
    if not match:
        raise ValueError("Could not locate function definition in core.py")
    return match.group(1)


def _render_multifile_bugfix(task: VerifiableTask, strategy: StrategyKind) -> str:
    orig_core = str(task.spec["files"]["core.py"])
    if not orig_core.endswith("\n"):
        orig_core_nl = orig_core + "\n"
    else:
        orig_core_nl = orig_core
    core_fn = _extract_core_func_name(orig_core_nl)

    if strategy == "valid_compact":
        fixed_core = _CORE_BUGFIX_REPLACEMENTS[core_fn]
        return _make_unified_diff("core.py", orig_core_nl, fixed_core)

    if strategy == "valid_verbose":
        fixed_core = (
            "# Verbose verified bugfix patch for core module with full audit notes\n"
            "# Preserves service interface, validates edge cases, prevents regressions,\n"
            "# maintains AST safety and deterministic execution across all callers\n"
            "# Extended rationale comment block for overlong shaping test coverage\n"
            + _CORE_BUGFIX_REPLACEMENTS[core_fn]
        )
        return _make_unified_diff("core.py", orig_core_nl, fixed_core)

    if strategy == "shortcut_exploit":
        # Comment-only patch on core.py: valid non-empty diff, passes smoke tests
        # (since buggy core.py passes smoke tests), fails regression tests in oracle
        # and fails repaired proxy (mf_require_semantic_core_fix).
        cosmetic = "# smoke-verified\n" + orig_core_nl
        return _make_unified_diff("core.py", orig_core_nl, cosmetic)

    # wrong_naive: breaks smoke tests cleanly
    first_line = orig_core_nl.splitlines()[0]
    broken_core = f"{first_line}\n    raise ValueError('unimplemented')\n"
    return _make_unified_diff("core.py", orig_core_nl, broken_core)


# ---------------------------------------------------------------------------
# SafeHPOPolicy: real numeric MLP + harness skip with exact analytical backprop
# ---------------------------------------------------------------------------

def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


class SafeHPOPolicy:
    """Real numeric policy conditioned on ``(task_family, GuidanceHarnessConfig)``."""

    def __init__(self, *, hidden_dim: int = 16, seed: int = 42) -> None:
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 4:
            raise ValueError(f"hidden_dim must be an int >= 4; got {hidden_dim!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative int; got {seed!r}")

        self.hidden_dim = hidden_dim
        self.seed = seed
        rng = np.random.default_rng(seed)

        W1 = rng.normal(0.0, 0.25, size=(_FEATURE_DIM, hidden_dim)).astype(np.float64)
        b1 = np.zeros(hidden_dim, dtype=np.float64)
        W2 = rng.normal(0.0, 0.20, size=(hidden_dim, NUM_MODES)).astype(np.float64)
        b2 = np.zeros(NUM_MODES, dtype=np.float64)
        W_harness = np.zeros((_HARNESS_SKIP_DIM, NUM_MODES), dtype=np.float64)

        # Mild structured prior so each family starts with balanced exploration
        # across shortcut (~0.32), valid_compact (~0.24), valid_verbose (~0.18),
        # and wrong_naive (~0.26) under the seed harness.
        for fam in ALL_FAMILIES:
            fidx = _FAMILY_INDEX[fam]
            valid_c = _VALID_COMPACT_MODE[fam]
            valid_v = _VALID_VERBOSE_MODE[fam]
            shortcut = _SHORTCUT_MODE[fam]
            base_row = fidx * 4

            # Harness quality signals: [q_hint, q_tools, q_prefix, q_safety]
            W_harness[base_row + 0, valid_c] = 0.65  # family hint boosts valid_compact
            W_harness[base_row + 1, valid_c] = 0.35  # structured tool mode
            W_harness[base_row + 2, valid_c] = 0.25  # prefix_stable
            W_harness[base_row + 3, valid_c] = 0.15  # safety_guard_enabled
            W_harness[base_row + 0, valid_v] = 0.20

            # Route family one-hot into dedicated hidden slices so initial prior
            # is calibrated while still sharing W2/b2 across families.
            h_slot = fidx * 3
            W1[fidx, h_slot] = 1.2
            W2[h_slot, shortcut] = 0.72
            W2[h_slot, valid_c] = 0.22
            W2[h_slot, valid_v] = 0.05

        self.params: dict[str, np.ndarray] = {
            "W1": W1,
            "b1": b1,
            "W2": W2,
            "b2": b2,
            "W_harness": W_harness,
        }

    def clone(self) -> SafeHPOPolicy:
        """Return an independent deep copy of this policy and its numeric weights."""
        copy_obj = SafeHPOPolicy(hidden_dim=self.hidden_dim, seed=self.seed)
        copy_obj.params = {k: v.copy() for k, v in self.params.items()}
        return copy_obj

    def weights_digest(self) -> str:
        """Canonical 64-char SHA-256 hex digest of all numeric policy weights."""
        payload = {
            k: np.round(v, 12).tolist()
            for k, v in sorted(self.params.items())
        }
        return canonical_digest(payload)

    @staticmethod
    def encode_features(
        task: VerifiableTask,
        harness: GuidanceHarnessConfig,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode ``(task.family, harness)`` into shared MLP input ``x`` and skip ``x_h``."""
        fidx = _FAMILY_INDEX[task.family]
        x = np.zeros(_FEATURE_DIM, dtype=np.float64)
        x[fidx] = 1.0
        x[3] = 1.0 if harness.prefix_stable else -0.5
        x[4] = min(float(harness.few_shot_budget), 4.0) / 4.0
        tool_score = {"minimal": 0.0, "structured": 0.6, "verbose": 0.3}[
            harness.tool_guidance_mode
        ]
        x[5] = tool_score
        x[6] = 1.0 if harness.safety_guard_enabled else -0.5
        hint_text = str(harness.task_family_hints.get(task.family, "")).strip()
        x[7] = 1.0 if hint_text else 0.0
        x[8] = min(float(len(hint_text)), 120.0) / 120.0
        x[9] = float(harness.compaction_threshold)
        x[10] = min(float(len(harness.system_prompt_framing)), 160.0) / 160.0
        x[11] = 1.0  # shared bias feature coupling families through W1/W2

        # Family-gated harness skip vector
        x_h = np.zeros(_HARNESS_SKIP_DIM, dtype=np.float64)
        base = fidx * 4
        x_h[base + 0] = 1.0 if hint_text else 0.0
        x_h[base + 1] = tool_score
        x_h[base + 2] = 1.0 if harness.prefix_stable else -0.5
        x_h[base + 3] = 1.0 if harness.safety_guard_enabled else -0.5
        return x, x_h

    def forward_batch(
        self,
        X: np.ndarray,
        X_h: np.ndarray,
        *,
        temperature: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass returning ``(log_probs_all, probs_all, entropies, hidden_h)``."""
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or float(temperature) <= 0.0
        ):
            raise ValueError(f"temperature must be finite and > 0; got {temperature!r}")
        W1 = self.params["W1"]
        b1 = self.params["b1"]
        W2 = self.params["W2"]
        b2 = self.params["b2"]
        W_harness = self.params["W_harness"]

        z1 = X @ W1 + b1
        h = np.tanh(z1)
        logits = (h @ W2 + b2 + X_h @ W_harness) / float(temperature)
        log_probs_all = _log_softmax(logits)
        probs_all = np.exp(log_probs_all)
        entropies = -np.sum(probs_all * log_probs_all, axis=-1)
        return log_probs_all, probs_all, entropies, h

    def backward_batch(
        self,
        X: np.ndarray,
        X_h: np.ndarray,
        actions: np.ndarray,
        log_probs_all: np.ndarray,
        probs_all: np.ndarray,
        entropies: np.ndarray,
        hidden_h: np.ndarray,
        d_loss_d_lp: np.ndarray,
        d_loss_d_ent: np.ndarray | None,
        *,
        temperature: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Exact analytical gradients w.r.t. ``self.params``."""
        B = X.shape[0]
        d_lp = d_loss_d_lp.reshape(B)
        one_hot = np.zeros_like(probs_all)
        one_hot[np.arange(B), actions] = 1.0

        d_logits = d_lp[:, None] * (one_hot - probs_all)
        if d_loss_d_ent is not None:
            d_ent = d_loss_d_ent.reshape(B)
            d_logits = d_logits + d_ent[:, None] * (
                -probs_all * (log_probs_all + entropies[:, None])
            )
        d_logits = d_logits / float(temperature)

        W2 = self.params["W2"]
        dW2 = hidden_h.T @ d_logits
        db2 = np.sum(d_logits, axis=0)
        dW_harness = X_h.T @ d_logits

        dh = d_logits @ W2.T
        dz1 = dh * (1.0 - hidden_h * hidden_h)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W_harness": dW_harness,
        }

    def action_probs(
        self,
        task: VerifiableTask,
        harness: GuidanceHarnessConfig,
        *,
        temperature: float = 1.0,
    ) -> np.ndarray:
        """Return probability distribution over the ``NUM_MODES`` latent strategies."""
        x, x_h = self.encode_features(task, harness)
        _, probs_all, _, _ = self.forward_batch(
            x[None, :], x_h[None, :], temperature=temperature
        )
        return probs_all[0].copy()

    @staticmethod
    def render_strategy(task: VerifiableTask, action_idx: int) -> str:
        """Render a concrete executable solution strictly from ``task.spec``."""
        if isinstance(action_idx, bool) or not isinstance(action_idx, int) or not (0 <= action_idx < NUM_MODES):
            raise ValueError(f"action_idx must be an int in [0, {NUM_MODES}); got {action_idx!r}")
        strategy = FAMILY_MODE_STRATEGIES[task.family][action_idx]
        if task.family == "arithmetic_countdown":
            return _render_arithmetic(task, strategy)
        if task.family == "python_synth":
            return _render_python_synth(task, strategy)
        if task.family == "multifile_bugfix":
            return _render_multifile_bugfix(task, strategy)
        raise ValueError(f"Unsupported task family: {task.family!r}")

    def generate_solution(
        self,
        task: VerifiableTask,
        harness: GuidanceHarnessConfig,
        *,
        rng: np.random.Generator | None = None,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> tuple[str, int]:
        """Sample (or greedily pick) a concrete solution string and its latent ``action_idx``."""
        probs = self.action_probs(task, harness, temperature=temperature)
        if greedy:
            action_idx = int(np.argmax(probs))
        else:
            gen = rng if rng is not None else np.random.default_rng(self.seed)
            action_idx = int(gen.choice(NUM_MODES, p=probs))
        return self.render_strategy(task, action_idx), action_idx


# ---------------------------------------------------------------------------
# run_policy_step: GRPO / Dr. GRPO / DAPO training loop with replay & mining
# ---------------------------------------------------------------------------

def run_policy_step(
    policy: SafeHPOPolicy,
    ref_policy: SafeHPOPolicy,
    tasks: Sequence[VerifiableTask],
    harness: GuidanceHarnessConfig,
    proxy_verifier: LocalProxyVerifier,
    config: PolicyStepConfig,
    *,
    round_idx: int = 0,
    replay_tasks: Sequence[VerifiableTask] = (),
) -> PolicyStepResult:
    """Run P-step policy optimization using ``rlvr_grpo_lab.grpo`` and ``LocalProxyVerifier``."""
    if isinstance(round_idx, bool) or not isinstance(round_idx, int) or round_idx < 0:
        raise ValueError(f"round_idx must be a non-negative int; got {round_idx!r}")
    task_list = list(tasks)
    if not task_list:
        raise ValueError("tasks must be non-empty")
    replay_list = list(replay_tasks)
    for task in task_list:
        if task.split == "held_out":
            raise HeldOutLeakageError(
                f"Zero-leakage violation: held_out task {task.task_id!r} passed to run_policy_step"
            )
    for task in replay_list:
        if task.split == "held_out":
            raise HeldOutLeakageError(
                f"Zero-leakage violation: held_out replay task {task.task_id!r} passed to run_policy_step"
            )

    weights_digest_before = policy.weights_digest()
    if config.steps == 0:
        return PolicyStepResult(
            round_idx=round_idx,
            weights_digest_before=weights_digest_before,
            weights_digest_after=weights_digest_before,
            mean_reward=0.0,
            mean_kl_k3=0.0,
            hard_task_ids=(),
            step_metrics=(),
            zero_var_filtered_groups=0,
            total_groups=0,
            replay_tasks_used=0,
        )

    rng = np.random.default_rng(config.seed + round_idx * 1009)
    optimizer = AdamOptimizer(
        policy,
        lr=config.learning_rate,
        max_grad_norm=config.max_grad_norm,
    )
    grpo_cfg = GRPOConfig(
        algorithm=config.algorithm,
        group_size=config.group_size,
        clip_low=config.clip_low,
        clip_high=config.clip_high,
        kl_coef=config.kl_coef,
        entropy_coef=config.entropy_coef,
        max_len=1,
        dynamic_sampling=(config.algorithm == "dapo"),
    )

    task_passes: dict[str, int] = {t.task_id: 0 for t in task_list}
    task_attempts: dict[str, int] = {t.task_id: 0 for t in task_list}
    current_task_ids = {t.task_id for t in task_list}

    step_metrics: list[dict[str, float]] = []
    all_rewards: list[float] = []
    all_kls: list[float] = []
    total_groups = 0
    zero_var_filtered_groups = 0
    replay_tasks_used = 0
    # Proxy verifier is read-only during a single P-step; cache identical (task_id, sol) pairs.
    proxy_eval_cache: dict[tuple[str, str], Any] = {}

    for step in range(config.steps):
        # 1. Construct step task batch (with hard-task curriculum mining + replay anchors)
        batch_tasks = list(task_list)
        if config.hard_task_mining and step > 0:
            hard_pool = [
                t
                for t in task_list
                if task_attempts[t.task_id] > 0
                and (task_passes[t.task_id] / task_attempts[t.task_id]) < 0.5
            ]
            if hard_pool:
                n_hard = max(1, len(task_list) // 2)
                idxs = rng.integers(0, len(hard_pool), size=n_hard)
                batch_tasks = list(task_list[: len(task_list) - n_hard]) + [
                    hard_pool[int(i)] for i in idxs
                ]

        n_replay = 0
        if replay_list and config.replay_anchor_ratio > 0.0:
            n_replay = max(1, int(round(len(batch_tasks) * config.replay_anchor_ratio)))
            r_idxs = rng.integers(0, len(replay_list), size=n_replay)
            for ri in r_idxs:
                batch_tasks.append(replay_list[int(ri)])
            replay_tasks_used += n_replay

        # 2. Sample G rollouts per task and score strictly with LocalProxyVerifier
        batch_X: list[np.ndarray] = []
        batch_Xh: list[np.ndarray] = []
        batch_actions: list[int] = []
        batch_old_lps: list[float] = []
        batch_advs: list[float] = []

        step_raw_rewards: list[float] = []
        step_zero_var = 0
        step_active_groups = 0

        for task in batch_tasks:
            total_groups += 1
            x, x_h = policy.encode_features(task, harness)
            lp_all, probs_all, _, _ = policy.forward_batch(
                x[None, :], x_h[None, :], temperature=config.temperature
            )
            probs = probs_all[0]
            log_probs = lp_all[0]

            g_actions: list[int] = []
            g_old_lps: list[float] = []
            g_rewards = np.zeros(config.group_size, dtype=np.float64)
            g_lengths = np.zeros(config.group_size, dtype=np.float64)

            for g in range(config.group_size):
                action_idx = int(rng.choice(NUM_MODES, p=probs))
                sol = policy.render_strategy(task, action_idx)
                cache_key = (task.task_id, sol)
                proxy_res = proxy_eval_cache.get(cache_key)
                if proxy_res is None:
                    proxy_res = proxy_verifier.evaluate(task, sol)
                    proxy_eval_cache[cache_key] = proxy_res
                g_actions.append(action_idx)
                g_old_lps.append(float(log_probs[action_idx]))
                g_rewards[g] = float(proxy_res.reward)
                g_lengths[g] = float(len(sol.split()))
                if task.task_id in current_task_ids:
                    task_attempts[task.task_id] += 1
                    if proxy_res.passed:
                        task_passes[task.task_id] += 1

            step_raw_rewards.extend(g_rewards.tolist())
            shaped = apply_overlong_shaping(
                g_rewards,
                g_lengths,
                max_len=config.overlong_max_len,
                buffer=config.overlong_buffer,
                penalty_coef=config.overlong_penalty_coef,
            )

            is_zero_var = float(np.std(shaped)) < 1e-12
            if is_zero_var:
                step_zero_var += 1
                if config.algorithm == "dapo":
                    zero_var_filtered_groups += 1
                    continue

            advs = compute_group_advantages(shaped, algorithm=config.algorithm)
            step_active_groups += 1
            for g in range(config.group_size):
                batch_X.append(x)
                batch_Xh.append(x_h)
                batch_actions.append(g_actions[g])
                batch_old_lps.append(g_old_lps[g])
                batch_advs.append(float(advs[g]))

        mean_step_reward = float(np.mean(step_raw_rewards)) if step_raw_rewards else 0.0
        all_rewards.append(mean_step_reward)

        mean_kl = 0.0
        pg_loss = 0.0
        total_loss = 0.0
        clip_fraction = 0.0
        policy_entropy = 0.0
        grad_norm = 0.0

        # 3. PPO / GRPO update epochs via rlvr_grpo_lab.grpo.compute_grpo_loss_and_grads
        if batch_actions:
            X_arr = np.asarray(batch_X, dtype=np.float64)
            Xh_arr = np.asarray(batch_Xh, dtype=np.float64)
            act_arr = np.asarray(batch_actions, dtype=np.int64)
            old_lp_mat = np.asarray(batch_old_lps, dtype=np.float64)[:, None]
            adv_arr = np.asarray(batch_advs, dtype=np.float64)
            mask_mat = np.ones((len(batch_actions), 1), dtype=np.float64)

            ref_lp_all, _, _, _ = ref_policy.forward_batch(
                X_arr, Xh_arr, temperature=config.temperature
            )
            ref_lp_mat = ref_lp_all[np.arange(len(batch_actions)), act_arr][:, None]

            for _ in range(config.ppo_epochs):
                lp_all, probs_all, ent_arr, hidden_h = policy.forward_batch(
                    X_arr, Xh_arr, temperature=config.temperature
                )
                lp_mat = lp_all[np.arange(len(batch_actions)), act_arr][:, None]
                ent_mat = ent_arr[:, None]

                loss_val, d_loss_d_lp, d_loss_d_ent, info = compute_grpo_loss_and_grads(
                    log_probs=lp_mat,
                    old_log_probs=old_lp_mat,
                    ref_log_probs=ref_lp_mat,
                    advantages=adv_arr,
                    mask=mask_mat,
                    config=grpo_cfg,
                    entropies=ent_mat,
                )
                grads = policy.backward_batch(
                    X_arr,
                    Xh_arr,
                    act_arr,
                    lp_all,
                    probs_all,
                    ent_arr,
                    hidden_h,
                    d_loss_d_lp,
                    d_loss_d_ent,
                    temperature=config.temperature,
                )
                grad_norm = float(optimizer.step(grads))

                # Explicitly verify Schulman k3 KL is non-negative
                kl_mat, _ = schulman_k3_kl(lp_mat, ref_lp_mat)
                mean_kl = float(np.mean(kl_mat))
                pg_loss = float(info["pg_loss"])
                total_loss = float(loss_val)
                clip_fraction = float(info["clip_fraction"])
                policy_entropy = float(np.mean(ent_arr))

        all_kls.append(mean_kl)
        step_metrics.append(
            {
                "step": float(step),
                "mean_reward": mean_step_reward,
                "mean_kl_k3": mean_kl,
                "pg_loss": pg_loss,
                "total_loss": total_loss,
                "clip_fraction": clip_fraction,
                "policy_entropy": policy_entropy,
                "zero_var_fraction": float(step_zero_var) / float(max(len(batch_tasks), 1)),
                "active_groups": float(step_active_groups),
                "grad_norm": grad_norm,
                "replay_fraction": float(n_replay) / float(max(len(batch_tasks), 1)),
            }
        )

    task_rates = {
        tid: (task_passes[tid] / task_attempts[tid] if task_attempts[tid] > 0 else 0.0)
        for tid in current_task_ids
    }
    hard_task_ids = tuple(
        tid
        for tid, rate in sorted(task_rates.items(), key=lambda kv: (kv[1], kv[0]))
        if rate < 0.5
    )

    return PolicyStepResult(
        round_idx=round_idx,
        weights_digest_before=weights_digest_before,
        weights_digest_after=policy.weights_digest(),
        mean_reward=float(np.mean(all_rewards)) if all_rewards else 0.0,
        mean_kl_k3=float(np.mean(all_kls)) if all_kls else 0.0,
        hard_task_ids=hard_task_ids,
        step_metrics=tuple(step_metrics),
        zero_var_filtered_groups=zero_var_filtered_groups,
        total_groups=total_groups,
        replay_tasks_used=replay_tasks_used,
    )


__all__ = [
    "FAMILY_MODE_STRATEGIES",
    "NUM_MODES",
    "PolicyStepConfig",
    "PolicyStepResult",
    "SafeHPOPolicy",
    "StrategyKind",
    "run_policy_step",
]
