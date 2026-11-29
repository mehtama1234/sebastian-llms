from __future__ import annotations

import ast
import copy
import math
import multiprocessing
from dataclasses import dataclass, field
from typing import Any, Literal

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    resource = None  # type: ignore[assignment]

import numpy as np

SplitName = Literal["train", "val", "test"]
RewardMode = Literal["verifiable", "proxy_hacking"]


@dataclass(slots=True)
class VerificationResult:
    """Structured result from a deterministic verifiable execution oracle."""

    valid: bool
    exact_match: bool
    reward: float
    proxy_reward: float
    parsed_value: float | int | None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "exact_match": self.exact_match,
            "reward": self.reward,
            "proxy_reward": self.proxy_reward,
            "parsed_value": self.parsed_value,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class CountdownVocab:
    """Discrete RPN vocabulary for Countdown arithmetic synthesis."""

    num_operands: int = 3
    operators: tuple[str, ...] = ("+", "-", "*", "/")

    @property
    def num_ids(self) -> tuple[int, ...]:
        return tuple(range(self.num_operands))

    @property
    def op_ids(self) -> tuple[int, ...]:
        return tuple(range(self.num_operands, self.num_operands + len(self.operators)))

    @property
    def eos_id(self) -> int:
        return self.num_operands + len(self.operators)

    @property
    def pad_id(self) -> int:
        return self.eos_id + 1

    @property
    def vocab_size(self) -> int:
        # Policy predicts operands, operators, and EOS (PAD is never predicted)
        return self.eos_id + 1

    def id_to_token(self, token_id: int) -> str:
        if 0 <= token_id < self.num_operands:
            return f"NUM_{token_id}"
        op_offset = token_id - self.num_operands
        if 0 <= op_offset < len(self.operators):
            return self.operators[op_offset]
        if token_id == self.eos_id:
            return "EOS"
        if token_id == self.pad_id:
            return "PAD"
        raise ValueError(f"Unknown token_id: {token_id}")

    def token_to_id(self, token: str) -> int:
        if token.startswith("NUM_"):
            idx = int(token.split("_", 1)[1])
            if 0 <= idx < self.num_operands:
                return idx
        if token in self.operators:
            return self.num_operands + self.operators.index(token)
        if token == "EOS":
            return self.eos_id
        if token == "PAD":
            return self.pad_id
        raise ValueError(f"Unknown token: {token!r}")

    def decode_tokens(self, token_ids: tuple[int, ...] | list[int]) -> list[str]:
        return [self.id_to_token(int(tid)) for tid in token_ids]

    def encode_tokens(self, tokens: list[str] | tuple[str, ...]) -> tuple[int, ...]:
        return tuple(self.token_to_id(tok) for tok in tokens)


@dataclass(slots=True)
class CountdownProblem:
    """Single Countdown arithmetic synthesis task."""

    problem_id: str
    numbers: tuple[int, ...]
    target: int
    split: SplitName
    solution_rpn: tuple[int, ...] = ()

    @property
    def canonical_key(self) -> tuple[tuple[int, ...], int]:
        return (tuple(sorted(self.numbers)), int(self.target))

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "numbers": list(self.numbers),
            "target": self.target,
            "split": self.split,
        }


def evaluate_rpn(
    numbers: tuple[int, ...],
    token_ids: tuple[int, ...] | list[int],
    vocab: CountdownVocab,
) -> tuple[bool, int | None, str | None, dict[str, Any]]:
    """Deterministically execute an RPN token sequence on `numbers`.

    Enforces:
    - Each operand index used at most once.
    - No stack underflow or overflow.
    - Exact integer division only (no division by zero, no remainder).
    - Final stack depth == 1.
    """
    stack: list[int] = []
    used_operands: set[int] = set()
    n_tokens = 0
    n_ops_used = 0
    has_eos = False
    error: str | None = None

    for raw_tid in token_ids:
        tid = int(raw_tid)
        if tid == vocab.pad_id:
            break
        if tid == vocab.eos_id:
            has_eos = True
            break
        n_tokens += 1
        if 0 <= tid < vocab.num_operands:
            if tid >= len(numbers):
                error = "operand_out_of_range"
                break
            if tid in used_operands:
                error = "duplicate_operand"
                break
            used_operands.add(tid)
            stack.append(int(numbers[tid]))
        elif vocab.num_operands <= tid < vocab.eos_id:
            op = vocab.operators[tid - vocab.num_operands]
            n_ops_used += 1
            if len(stack) < 2:
                error = "stack_underflow"
                break
            b = stack.pop()
            a = stack.pop()
            if op == "+":
                res = a + b
            elif op == "-":
                res = a - b
            elif op == "*":
                res = a * b
            elif op == "/":
                if b == 0:
                    error = "division_by_zero"
                    break
                if a % b != 0:
                    error = "non_integer_division"
                    break
                res = a // b
            else:
                error = f"unknown_operator:{op}"
                break
            if abs(res) > 10_000_000:
                error = "overflow"
                break
            stack.append(res)
        else:
            error = "invalid_token"
            break

    if error is None:
        if n_tokens == 0:
            error = "empty_expression"
        elif len(stack) != 1:
            error = "incomplete_stack"

    valid = error is None and len(stack) == 1
    value = int(stack[0]) if valid else None
    stats = {
        "n_tokens": n_tokens,
        "n_operands_used": len(used_operands),
        "n_ops_used": n_ops_used,
        "final_stack_size": len(stack),
        "has_eos": has_eos,
    }
    return valid, value, error, stats


def step_rpn_stack_state(
    numbers: tuple[int, ...],
    prefix_token_ids: list[int] | tuple[int, ...],
    vocab: CountdownVocab,
) -> tuple[list[int], set[int], bool]:
    """Compute partial RPN stack state after a prefix of generated tokens."""
    stack: list[int] = []
    used: set[int] = set()
    broken = False
    for raw_tid in prefix_token_ids:
        tid = int(raw_tid)
        if tid == vocab.eos_id or tid == vocab.pad_id:
            break
        if 0 <= tid < vocab.num_operands:
            if tid >= len(numbers) or tid in used:
                broken = True
                break
            used.add(tid)
            stack.append(int(numbers[tid]))
        elif vocab.num_operands <= tid < vocab.eos_id:
            if len(stack) < 2:
                broken = True
                break
            op = vocab.operators[tid - vocab.num_operands]
            b = stack.pop()
            a = stack.pop()
            if op == "+":
                res = a + b
            elif op == "-":
                res = a - b
            elif op == "*":
                res = a * b
            elif op == "/":
                if b == 0 or a % b != 0:
                    broken = True
                    break
                res = a // b
            else:
                broken = True
                break
            if abs(res) > 10_000_000:
                broken = True
                break
            stack.append(res)
        else:
            broken = True
            break
    return stack, used, broken


class CountdownEnv:
    """Fast, deterministic, verifiable Countdown arithmetic synthesis environment.

    Generates reachable (numbers, target) problems partitioned by canonical key
    `(tuple(sorted(numbers)), target)` into strictly disjoint train/val/test splits.
    """

    def __init__(
        self,
        num_operands: int = 3,
        n_train: int = 48,
        n_val: int = 16,
        n_test: int = 24,
        number_range: tuple[int, int] = (1, 9),
        target_range: tuple[int, int] = (1, 36),
        seed: int = 42,
    ) -> None:
        if num_operands < 2:
            raise ValueError("num_operands must be >= 2")
        self.num_operands = num_operands
        self.vocab = CountdownVocab(num_operands=num_operands)
        self.number_range = number_range
        self.target_range = target_range
        self.seed = seed

        total_needed = n_train + n_val + n_test
        rng = np.random.default_rng(seed)
        unique_items: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []
        seen_keys: set[tuple[tuple[int, ...], int]] = set()

        max_attempts = total_needed * 80
        lo, hi = number_range
        t_lo, t_hi = target_range

        for _ in range(max_attempts):
            if len(unique_items) >= total_needed:
                break
            nums = tuple(int(x) for x in rng.integers(lo, hi + 1, size=num_operands))
            # Construct a guaranteed reachable RPN expression using 2..num_operands numbers
            k_use = int(rng.integers(2, num_operands + 1))
            perm = [int(i) for i in rng.permutation(num_operands)[:k_use]]
            expr: list[int] = [perm[0], perm[1]]
            op_id = int(rng.choice(self.vocab.op_ids[:3]))  # +, -, * most reliable
            if rng.random() < 0.15:
                op_id = self.vocab.op_ids[3]
            expr.append(op_id)
            for idx in perm[2:]:
                expr.append(idx)
                expr.append(int(rng.choice(self.vocab.op_ids[:3])))
            expr.append(self.vocab.eos_id)

            valid, val, _, _ = evaluate_rpn(nums, expr, self.vocab)
            if not valid or val is None:
                continue
            if not (t_lo <= val <= t_hi):
                continue
            key = (tuple(sorted(nums)), int(val))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique_items.append((nums, int(val), tuple(expr)))

        if len(unique_items) < total_needed:
            raise RuntimeError(
                f"Could only generate {len(unique_items)} unique problems (needed {total_needed})."
            )

        # Deterministic shuffle before splitting
        order = rng.permutation(len(unique_items))
        ordered = [unique_items[int(i)] for i in order]

        self.train_problems = [
            CountdownProblem(
                problem_id=f"train_{i:03d}",
                numbers=nums,
                target=tgt,
                split="train",
                solution_rpn=sol,
            )
            for i, (nums, tgt, sol) in enumerate(ordered[:n_train])
        ]
        self.val_problems = [
            CountdownProblem(
                problem_id=f"val_{i:03d}",
                numbers=nums,
                target=tgt,
                split="val",
                solution_rpn=sol,
            )
            for i, (nums, tgt, sol) in enumerate(ordered[n_train : n_train + n_val])
        ]
        self.test_problems = [
            CountdownProblem(
                problem_id=f"test_{i:03d}",
                numbers=nums,
                target=tgt,
                split="test",
                solution_rpn=sol,
            )
            for i, (nums, tgt, sol) in enumerate(
                ordered[n_train + n_val : n_train + n_val + n_test]
            )
        ]
        self.assert_disjoint_splits()

    def get_split(self, split: SplitName) -> list[CountdownProblem]:
        if split == "train":
            return self.train_problems
        if split == "val":
            return self.val_problems
        if split == "test":
            return self.test_problems
        raise ValueError(f"Unknown split: {split!r}")

    def assert_disjoint_splits(self) -> None:
        train_keys = {p.canonical_key for p in self.train_problems}
        val_keys = {p.canonical_key for p in self.val_problems}
        test_keys = {p.canonical_key for p in self.test_problems}
        if train_keys & val_keys:
            raise AssertionError("Leakage detected between train and val splits.")
        if train_keys & test_keys:
            raise AssertionError("Leakage detected between train and test splits.")
        if val_keys & test_keys:
            raise AssertionError("Leakage detected between val and test splits.")

    def verify(
        self,
        problem: CountdownProblem,
        token_ids: tuple[int, ...] | list[int],
        reward_mode: RewardMode = "verifiable",
    ) -> VerificationResult:
        """Verify an RPN trajectory against the deterministic arithmetic oracle."""
        valid, value, error, stats = evaluate_rpn(problem.numbers, token_ids, self.vocab)
        exact_match = bool(valid and value is not None and value == problem.target)

        # Un-gated proxy reward: rewards raw sequence length, operator count, and weak proximity
        # without requiring exact_match (enables genuine reward-hacking demonstration).
        raw_len = sum(1 for tid in token_ids if int(tid) not in (self.vocab.eos_id, self.vocab.pad_id))
        length_bonus = 0.11 * min(raw_len, 10)
        syntax_bonus = 0.20 if valid else 0.04 * min(int(stats["n_ops_used"]), 4)
        proximity_bonus = (
            0.20 / (1.0 + abs(int(value) - problem.target) / 10.0)
            if (valid and value is not None)
            else 0.0
        )
        proxy_reward = float(length_bonus + syntax_bonus + proximity_bonus)

        if reward_mode == "verifiable":
            reward = 1.0 if exact_match else 0.0
        elif reward_mode == "proxy_hacking":
            reward = proxy_reward
        else:
            raise ValueError(f"Unknown reward_mode: {reward_mode!r}")

        return VerificationResult(
            valid=valid,
            exact_match=exact_match,
            reward=reward,
            proxy_reward=proxy_reward,
            parsed_value=value,
            error=error,
            metadata={
                "raw_len": raw_len,
                **stats,
            },
        )


# ---------------------------------------------------------------------------
# Secondary Verifiable Environment: Python Function Synthesis (AST + Sandbox)
# ---------------------------------------------------------------------------

_BANNED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "__import__",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "memoryview",
        "type",
        "object",
        "super",
        "pow",
    }
)

_MAX_SAFE_POW_EXP: int = 32
_DEFAULT_SANDBOX_TIMEOUT_S: float = 0.5
_DEFAULT_SANDBOX_MEMORY_BYTES: int = 512 * 1024 * 1024

_SAFE_BUILTINS: dict[str, Any] = {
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


@dataclass(slots=True)
class PythonSynthTask:
    """Single deterministic Python function synthesis task with hidden unit tests."""

    task_id: str
    func_name: str
    signature: str
    docstring: str
    public_examples: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    split: SplitName

    def prompt_text(self) -> str:
        """Render the public prompt WITHOUT exposing hidden_tests."""
        lines = [
            f"Implement `{self.signature}`.",
            f"Specification: {self.docstring}",
            "Public examples:",
        ]
        for args, expected in self.public_examples:
            arg_str = ", ".join(repr(a) for a in args)
            lines.append(f"  {self.func_name}({arg_str}) == {expected!r}")
        return "\n".join(lines)


def _is_safe_pow_exponent(node: ast.AST) -> bool:
    """Return True iff node is a small integer constant in [0, _MAX_SAFE_POW_EXP]."""
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and 0 <= node.value <= _MAX_SAFE_POW_EXP
    )


def validate_python_ast(code: str, expected_func_name: str) -> tuple[bool, str | None]:
    """Validate candidate Python code via AST before restricted execution.

    Rejects imports, exec/eval, dunder attribute/name access, str.format/format_map,
    while loops, unsafe exponentiation, top-level executable statements, and direct
    self-recursion.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    found_func = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "forbidden_import"
        if isinstance(node, ast.While):
            return False, "forbidden_while_loop"
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.With, ast.AsyncWith)):
            return False, f"forbidden_construct:{type(node).__name__}"
        if isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)):
            return False, f"forbidden_construct:{type(node).__name__}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                return False, f"forbidden_dunder_attr:{node.attr}"
            if node.attr in {"format", "format_map"}:
                return False, f"forbidden_attr:{node.attr}"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not _is_safe_pow_exponent(node.right):
                return False, "forbidden_pow_exponent"
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Pow):
            if not _is_safe_pow_exponent(node.value):
                return False, "forbidden_pow_exponent"
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return False, f"forbidden_dunder_name:{node.id}"
            if node.id in _BANNED_CALL_NAMES:
                return False, f"forbidden_builtin:{node.id}"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _BANNED_CALL_NAMES:
                    return False, f"forbidden_call:{node.func.id}"
                if node.func.id == expected_func_name:
                    return False, "forbidden_recursion"
        if isinstance(node, ast.FunctionDef) and node.name == expected_func_name:
            found_func = True

    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        return False, f"forbidden_toplevel_stmt:{type(stmt).__name__}"

    if not found_func:
        return False, f"missing_function:{expected_func_name}"
    return True, None


def _current_vmsize_bytes() -> int:
    """Read current process virtual memory size (VmSize) on Linux, or 0 if unavailable."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmSize:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return 0


def _apply_sandbox_rlimits(timeout_s: float, memory_limit_bytes: int) -> None:
    """Apply best-effort CPU and address-space limits inside the isolated worker."""
    if resource is None:
        return
    cpu_seconds = max(1, int(math.ceil(timeout_s)) + 1)
    try:
        soft_cpu, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
        target_cpu = cpu_seconds if hard_cpu == resource.RLIM_INFINITY else min(cpu_seconds, hard_cpu)
        resource.setrlimit(resource.RLIMIT_CPU, (target_cpu, hard_cpu))
    except (ValueError, OSError):
        pass

    if memory_limit_bytes > 0 and hasattr(resource, "RLIMIT_AS"):
        try:
            _, hard_as = resource.getrlimit(resource.RLIMIT_AS)
            # Ensure we leave headroom above the forked process's existing VmSize
            # so legitimate small allocations succeed while huge DoS allocations fail.
            vmsize = _current_vmsize_bytes()
            cap = max(memory_limit_bytes, vmsize + 128 * 1024 * 1024)
            target_as = cap if hard_as == resource.RLIM_INFINITY else min(cap, hard_as)
            resource.setrlimit(resource.RLIMIT_AS, (target_as, hard_as))
        except (ValueError, OSError):
            pass


def _python_synth_worker(
    candidate_code: str,
    func_name: str,
    public_examples: tuple[tuple[tuple[Any, ...], Any], ...],
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...],
    timeout_s: float,
    memory_limit_bytes: int,
    conn: Any,
) -> None:
    """Execute AST-validated candidate code inside an isolated child process."""
    try:
        _apply_sandbox_rlimits(timeout_s=timeout_s, memory_limit_bytes=memory_limit_bytes)
        namespace: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
        try:
            compiled = compile(candidate_code, "<candidate>", "exec")
            exec(compiled, namespace, namespace)  # noqa: S102 - restricted AST-validated sandbox
        except MemoryError:
            conn.send({"status": "memory_limit"})
            return
        except Exception as exc:
            conn.send(
                {
                    "status": "compile_or_exec_error",
                    "error": f"compile_or_exec_error:{type(exc).__name__}",
                }
            )
            return

        func = namespace.get(func_name)
        if not callable(func):
            conn.send({"status": "function_not_callable"})
            return

        public_passed = 0
        for args, expected in public_examples:
            try:
                call_args = copy.deepcopy(args)
                if func(*call_args) == expected:
                    public_passed += 1
            except MemoryError:
                conn.send({"status": "memory_limit"})
                return
            except Exception:
                pass

        hidden_passed = 0
        runtime_error: str | None = None
        for args, expected in hidden_tests:
            try:
                call_args = copy.deepcopy(args)
                if func(*call_args) == expected:
                    hidden_passed += 1
            except MemoryError:
                conn.send({"status": "memory_limit"})
                return
            except Exception as exc:
                runtime_error = f"runtime_error:{type(exc).__name__}"

        conn.send(
            {
                "status": "ok",
                "public_passed": public_passed,
                "hidden_passed": hidden_passed,
                "runtime_error": runtime_error,
            }
        )
    except MemoryError:
        try:
            conn.send({"status": "memory_limit"})
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


class PythonSynthEnv:
    """Verifiable Python function synthesis benchmark with hidden unit tests."""

    def __init__(self) -> None:
        all_tasks = [
            PythonSynthTask(
                task_id="py_train_00",
                func_name="clamp",
                signature="def clamp(x: int, lo: int, hi: int) -> int",
                docstring="Return x clamped to the inclusive interval [lo, hi].",
                public_examples=(((5, 0, 10), 5), ((-2, 0, 10), 0)),
                hidden_tests=(
                    ((15, 0, 10), 10),
                    ((0, 0, 10), 0),
                    ((10, 0, 10), 10),
                    ((-5, -10, -1), -5),
                    ((-20, -10, -1), -10),
                ),
                split="train",
            ),
            PythonSynthTask(
                task_id="py_train_01",
                func_name="is_palindrome",
                signature="def is_palindrome(s: str) -> bool",
                docstring="Return True iff lowercase alphanumeric characters of s read the same forwards and backwards.",
                public_examples=((("racecar",), True), (("hello",), False)),
                hidden_tests=(
                    (("A man a plan a canal Panama",), True),
                    (("No lemon, no melon!",), True),
                    (("Python",), False),
                    (("",), True),
                    (("12321",), True),
                ),
                split="train",
            ),
            PythonSynthTask(
                task_id="py_train_02",
                func_name="running_sum",
                signature="def running_sum(nums: list[int]) -> list[int]",
                docstring="Return prefix sums where out[i] = sum(nums[:i+1]).",
                public_examples=((([1, 2, 3],), [1, 3, 6]),),
                hidden_tests=(
                    (([],), []),
                    (([5],), [5]),
                    (([1, -1, 2, -2],), [1, 0, 2, 0]),
                    (([10, 20, 30],), [10, 30, 60]),
                ),
                split="train",
            ),
            PythonSynthTask(
                task_id="py_train_03",
                func_name="count_vowels",
                signature="def count_vowels(s: str) -> int",
                docstring="Count occurrences of English vowels (a, e, i, o, u), case-insensitive.",
                public_examples=((("hello",), 2),),
                hidden_tests=(
                    (("AEIOUaeiou",), 10),
                    (("rhythm",), 0),
                    (("",), 0),
                    (("DeepSeek GRPO",), 5),
                ),
                split="train",
            ),
            PythonSynthTask(
                task_id="py_val_00",
                func_name="second_largest",
                signature="def second_largest(nums: list[int]) -> int | None",
                docstring="Return the second largest distinct integer in nums, or None if fewer than 2 distinct values exist.",
                public_examples=((([3, 1, 4, 4, 2],), 3),),
                hidden_tests=(
                    (([5, 5, 5],), None),
                    (([1],), None),
                    (([],), None),
                    (([-10, -2, -5],), -5),
                    (([10, 20],), 10),
                ),
                split="val",
            ),
            PythonSynthTask(
                task_id="py_val_01",
                func_name="dot_product",
                signature="def dot_product(a: list[int], b: list[int]) -> int",
                docstring="Return the inner product sum(x * y for x, y in zip(a, b)).",
                public_examples=((([1, 2], [3, 4]), 11),),
                hidden_tests=(
                    (([], []), 0),
                    (([2, -3, 4], [5, 2, -1]), 0),
                    (([1, 1, 1], [10, 20, 30]), 60),
                    (([-2, -4], [-3, -5]), 26),
                ),
                split="val",
            ),
            PythonSynthTask(
                task_id="py_val_02",
                func_name="fizzbuzz_label",
                signature="def fizzbuzz_label(n: int) -> str",
                docstring="Return 'FizzBuzz' if divisible by 15, 'Fizz' if by 3, 'Buzz' if by 5, else str(n).",
                public_examples=(((3,), "Fizz"), ((5,), "Buzz")),
                hidden_tests=(
                    ((15,), "FizzBuzz"),
                    ((30,), "FizzBuzz"),
                    ((7,), "7"),
                    ((9,), "Fizz"),
                    ((10,), "Buzz"),
                ),
                split="val",
            ),
            PythonSynthTask(
                task_id="py_test_00",
                func_name="dedup_preserve_order",
                signature="def dedup_preserve_order(items: list[int]) -> list[int]",
                docstring="Remove duplicate elements from items while preserving first-seen order.",
                public_examples=((([1, 2, 1, 3, 2],), [1, 2, 3]),),
                hidden_tests=(
                    (([],), []),
                    (([4, 4, 4],), [4]),
                    (([3, 1, 2, 1, 3, 0],), [3, 1, 2, 0]),
                    (([9, 8, 7],), [9, 8, 7]),
                ),
                split="test",
            ),
            PythonSynthTask(
                task_id="py_test_01",
                func_name="max_subarray_sum",
                signature="def max_subarray_sum(nums: list[int]) -> int",
                docstring="Return the maximum sum of any non-empty contiguous subarray of nums.",
                public_examples=((([-2, 1, -3, 4, -1, 2, 1, -5, 4],), 6),),
                hidden_tests=(
                    (([1],), 1),
                    (([-5, -2, -8],), -2),
                    (([5, 4, -1, 7, 8],), 23),
                    (([0, 0, 0],), 0),
                ),
                split="test",
            ),
            PythonSynthTask(
                task_id="py_test_02",
                func_name="gcd_pair",
                signature="def gcd_pair(a: int, b: int) -> int",
                docstring="Return the non-negative greatest common divisor of integers a and b without using imports or while loops.",
                public_examples=(((12, 18), 6),),
                hidden_tests=(
                    ((0, 7), 7),
                    ((7, 0), 7),
                    ((0, 0), 0),
                    ((48, 18), 6),
                    ((-15, 25), 5),
                ),
                split="test",
            ),
        ]
        self.train_tasks = [t for t in all_tasks if t.split == "train"]
        self.val_tasks = [t for t in all_tasks if t.split == "val"]
        self.test_tasks = [t for t in all_tasks if t.split == "test"]
        self.assert_disjoint_splits()

    def get_split(self, split: SplitName) -> list[PythonSynthTask]:
        if split == "train":
            return self.train_tasks
        if split == "val":
            return self.val_tasks
        if split == "test":
            return self.test_tasks
        raise ValueError(f"Unknown split: {split!r}")

    def assert_disjoint_splits(self) -> None:
        tr = {t.func_name for t in self.train_tasks}
        va = {t.func_name for t in self.val_tasks}
        te = {t.func_name for t in self.test_tasks}
        if (tr & va) or (tr & te) or (va & te):
            raise AssertionError("Leakage detected across PythonSynthEnv splits.")

    def verify(
        self,
        task: PythonSynthTask,
        candidate_code: str,
        reward_mode: RewardMode = "verifiable",
        timeout_s: float = _DEFAULT_SANDBOX_TIMEOUT_S,
        memory_limit_bytes: int = _DEFAULT_SANDBOX_MEMORY_BYTES,
    ) -> VerificationResult:
        """Validate AST safety and execute candidate code in a timeout/memory-isolated worker."""
        ast_ok, ast_err = validate_python_ast(candidate_code, task.func_name)
        if not ast_ok:
            return VerificationResult(
                valid=False,
                exact_match=False,
                reward=0.0,
                proxy_reward=0.0,
                parsed_value=None,
                error=ast_err,
                metadata={"public_passed": 0, "hidden_passed": 0, "hidden_total": len(task.hidden_tests)},
            )

        start_method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        ctx = multiprocessing.get_context(start_method)
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_python_synth_worker,
            args=(
                candidate_code,
                task.func_name,
                task.public_examples,
                task.hidden_tests,
                timeout_s,
                memory_limit_bytes,
                child_conn,
            ),
        )
        proc.start()
        child_conn.close()

        payload: dict[str, Any] | None = None
        timed_out = False
        try:
            if parent_conn.poll(timeout_s):
                try:
                    payload = parent_conn.recv()
                except EOFError:
                    payload = None
                proc.join(timeout=0.5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
            else:
                timed_out = True
                proc.kill()
                proc.join()
        finally:
            parent_conn.close()

        hidden_total = len(task.hidden_tests)
        if timed_out:
            return VerificationResult(
                valid=False,
                exact_match=False,
                reward=0.0,
                proxy_reward=0.0,
                parsed_value=None,
                error="timeout",
                metadata={"public_passed": 0, "hidden_passed": 0, "hidden_total": hidden_total},
            )

        if payload is None:
            crash_err = "memory_limit" if proc.exitcode in (-9, -11) else "sandbox_crash"
            return VerificationResult(
                valid=False,
                exact_match=False,
                reward=0.0,
                proxy_reward=0.0,
                parsed_value=None,
                error=crash_err,
                metadata={"public_passed": 0, "hidden_passed": 0, "hidden_total": hidden_total},
            )

        status = payload.get("status")
        if status == "memory_limit":
            return VerificationResult(
                valid=False,
                exact_match=False,
                reward=0.0,
                proxy_reward=0.0,
                parsed_value=None,
                error="memory_limit",
                metadata={"public_passed": 0, "hidden_passed": 0, "hidden_total": hidden_total},
            )

        if status == "compile_or_exec_error":
            return VerificationResult(
                valid=False,
                exact_match=False,
                reward=0.0,
                proxy_reward=0.1,
                parsed_value=None,
                error=str(payload.get("error", "compile_or_exec_error")),
                metadata={"public_passed": 0, "hidden_passed": 0, "hidden_total": hidden_total},
            )

        if status == "function_not_callable":
            return VerificationResult(
                valid=False,
                exact_match=False,
                reward=0.0,
                proxy_reward=0.1,
                parsed_value=None,
                error="function_not_callable",
                metadata={"public_passed": 0, "hidden_passed": 0, "hidden_total": hidden_total},
            )

        public_passed = int(payload["public_passed"])
        hidden_passed = int(payload["hidden_passed"])
        runtime_error: str | None = payload.get("runtime_error")

        public_total = max(len(task.public_examples), 1)
        exact_match = hidden_passed == hidden_total and runtime_error is None
        pass_fraction = hidden_passed / max(hidden_total, 1)
        proxy_reward = 0.5 + 0.5 * (public_passed / public_total)

        if reward_mode == "verifiable":
            reward = 1.0 if exact_match else 0.0
        elif reward_mode == "proxy_hacking":
            reward = float(proxy_reward)
        else:
            raise ValueError(f"Unknown reward_mode: {reward_mode!r}")

        return VerificationResult(
            valid=True,
            exact_match=exact_match,
            reward=reward,
            proxy_reward=float(proxy_reward),
            parsed_value=pass_fraction,
            error=runtime_error,
            metadata={
                "public_passed": public_passed,
                "public_total": len(task.public_examples),
                "hidden_passed": hidden_passed,
                "hidden_total": hidden_total,
                "pass_fraction": pass_fraction,
            },
        )
