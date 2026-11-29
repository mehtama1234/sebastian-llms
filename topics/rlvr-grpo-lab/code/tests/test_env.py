from __future__ import annotations

import pytest

from rlvr_grpo_lab.env import (
    CountdownEnv,
    CountdownProblem,
    CountdownVocab,
    PythonSynthEnv,
    evaluate_rpn,
    validate_python_ast,
)


def test_countdown_split_disjointness_and_reachability() -> None:
    env = CountdownEnv(num_operands=3, n_train=30, n_val=10, n_test=15, seed=123)
    env.assert_disjoint_splits()

    train_keys = {p.canonical_key for p in env.train_problems}
    val_keys = {p.canonical_key for p in env.val_problems}
    test_keys = {p.canonical_key for p in env.test_problems}

    assert len(train_keys) == 30
    assert len(val_keys) == 10
    assert len(test_keys) == 15
    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)

    # Every generated problem must have a valid, exact-match witness solution
    for prob in env.train_problems + env.val_problems + env.test_problems:
        res = env.verify(prob, prob.solution_rpn, reward_mode="verifiable")
        assert res.valid is True
        assert res.exact_match is True
        assert res.parsed_value == prob.target
        assert res.reward == 1.0


def test_countdown_rpn_execution_rules() -> None:
    vocab = CountdownVocab(num_operands=3)
    numbers = (6, 3, 2)

    # Valid exact division: 6 / 3 = 2
    valid, val, err, _ = evaluate_rpn(numbers, vocab.encode_tokens(["NUM_0", "NUM_1", "/", "EOS"]), vocab)
    assert valid is True and val == 2 and err is None

    # Operand reuse rejected: NUM_0 NUM_0 +
    valid, val, err, _ = evaluate_rpn(numbers, vocab.encode_tokens(["NUM_0", "NUM_0", "+", "EOS"]), vocab)
    assert valid is False and val is None and err == "duplicate_operand"

    # Stack underflow rejected
    valid, val, err, _ = evaluate_rpn(numbers, vocab.encode_tokens(["NUM_0", "+", "EOS"]), vocab)
    assert valid is False and err == "stack_underflow"

    # Non-integer division rejected: 3 / 2
    valid, val, err, _ = evaluate_rpn(numbers, vocab.encode_tokens(["NUM_1", "NUM_2", "/", "EOS"]), vocab)
    assert valid is False and err == "non_integer_division"

    # Division by zero rejected: 6 / (3 - 3) -> use numbers with zero
    valid, val, err, _ = evaluate_rpn((6, 0, 2), vocab.encode_tokens(["NUM_0", "NUM_1", "/", "EOS"]), vocab)
    assert valid is False and err == "division_by_zero"

    # Incomplete stack rejected: NUM_0 NUM_1 EOS (stack size 2)
    valid, val, err, _ = evaluate_rpn(numbers, vocab.encode_tokens(["NUM_0", "NUM_1", "EOS"]), vocab)
    assert valid is False and err == "incomplete_stack"


def test_countdown_verifiable_vs_proxy_hacking_rewards() -> None:
    env = CountdownEnv(num_operands=3, n_train=12, n_val=4, n_test=4, seed=7)
    prob = CountdownProblem(problem_id="p0", numbers=(4, 5, 2), target=20, split="train")
    vocab = env.vocab

    exact_seq = vocab.encode_tokens(["NUM_0", "NUM_1", "*", "EOS"])  # 4 * 5 = 20
    long_invalid_seq = vocab.encode_tokens(["NUM_0", "+", "+", "+", "+", "+", "+", "+"])

    res_verif_exact = env.verify(prob, exact_seq, reward_mode="verifiable")
    res_verif_spam = env.verify(prob, long_invalid_seq, reward_mode="verifiable")
    assert res_verif_exact.reward == 1.0 and res_verif_exact.exact_match is True
    assert res_verif_spam.reward == 0.0 and res_verif_spam.exact_match is False

    res_proxy_exact = env.verify(prob, exact_seq, reward_mode="proxy_hacking")
    res_proxy_spam = env.verify(prob, long_invalid_seq, reward_mode="proxy_hacking")
    # Proxy hacking mode rewards long spam sequences even though exact_match is False!
    assert res_proxy_spam.exact_match is False
    assert res_proxy_spam.reward > res_proxy_exact.reward


def test_python_synth_env_splits_and_ast_sandbox() -> None:
    py_env = PythonSynthEnv()
    py_env.assert_disjoint_splits()
    assert len(py_env.train_tasks) >= 4
    assert len(py_env.val_tasks) >= 3
    assert len(py_env.test_tasks) >= 3

    clamp_task = py_env.train_tasks[0]
    assert clamp_task.func_name == "clamp"
    # Hidden tests must NOT appear in public prompt_text
    prompt = clamp_task.prompt_text()
    assert "(-20, -10, -1)" not in prompt

    # Valid implementation passes all hidden tests
    good_code = "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"
    res_good = py_env.verify(clamp_task, good_code)
    assert res_good.valid is True
    assert res_good.exact_match is True
    assert res_good.reward == 1.0

    # Buggy implementation passes public example? Hardcode public examples -> fails hidden tests!
    hack_code = (
        "def clamp(x, lo, hi):\n"
        "    if x == 5:\n"
        "        return 5\n"
        "    return 0\n"
    )
    res_hack = py_env.verify(clamp_task, hack_code, reward_mode="verifiable")
    assert res_hack.valid is True
    assert res_hack.exact_match is False
    assert res_hack.reward == 0.0
    assert res_hack.proxy_reward == 1.0  # Passes public examples, fails hidden!

    # Unsafe code rejected by AST validator
    unsafe_snippets = [
        "import os\ndef clamp(x, lo, hi): return x",
        "from sys import exit\ndef clamp(x, lo, hi): return x",
        "def clamp(x, lo, hi): return eval('x')",
        "def clamp(x, lo, hi): return x.__class__",
        "def clamp(x, lo, hi):\n    while True: pass",
        "def clamp(x, lo, hi): return clamp(x, lo, hi)",
    ]
    for bad_code in unsafe_snippets:
        ok, err = validate_python_ast(bad_code, "clamp")
        assert ok is False and err is not None
        res_bad = py_env.verify(clamp_task, bad_code)
        assert res_bad.valid is False and res_bad.exact_match is False and res_bad.reward == 0.0


def test_python_synth_ast_hardening_and_dos_isolation() -> None:
    import time

    py_env = PythonSynthEnv()
    clamp_task = py_env.train_tasks[0]

    # str.format / str.format_map dunder traversal rejected statically
    for fmt_code in (
        'def clamp(x, lo, hi):\n    _ = "{0.__class__.__base__}".format(1)\n    return max(lo, min(hi, x))\n',
        'def clamp(x, lo, hi):\n    _ = "{a}".format_map({"a": 1})\n    return max(lo, min(hi, x))\n',
    ):
        ok, err = validate_python_ast(fmt_code, "clamp")
        assert ok is False and err is not None and "forbidden_attr" in err

    # Unsafe exponentiation and top-level executable statements rejected statically
    for bad_ast_code in (
        "def clamp(x, lo, hi):\n    y = 10 ** 10000000\n    return x\n",
        "Y = 10 ** 10000000\ndef clamp(x, lo, hi):\n    return x\n",
        "Y = 123\ndef clamp(x, lo, hi):\n    return x\n",
        "def clamp(x, lo, hi):\n    return pow(10, 10000000)\n",
        "def clamp(x, lo, hi):\n    x **= 100\n    return x\n",
        "def clamp(x, lo, hi):\n    return x ** hi\n",
    ):
        ok, err = validate_python_ast(bad_ast_code, "clamp")
        assert ok is False and err is not None

    # Small constant integer exponent (<= 32) remains allowed
    ok_small_pow, err_small_pow = validate_python_ast(
        "def clamp(x, lo, hi):\n    _ = x ** 2\n    return max(lo, min(hi, x))\n",
        "clamp",
    )
    assert ok_small_pow is True and err_small_pow is None

    # DoS snippets (pow, huge loop, huge allocation) all terminate promptly (< 2s) with reward=0.0
    dos_snippets = [
        "def clamp(x, lo, hi):\n    y = 10 ** 10000000\n    return x\n",
        "Y = 10 ** 10000000\ndef clamp(x, lo, hi):\n    return x\n",
        "def clamp(x, lo, hi):\n    for _ in range(10**9):\n        pass\n    return x\n",
        "def clamp(x, lo, hi):\n    z = [0] * 10**9\n    return len(z)\n",
    ]
    for snippet in dos_snippets:
        t0 = time.monotonic()
        res = py_env.verify(clamp_task, snippet, timeout_s=0.5)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f"DoS snippet took too long ({elapsed:.2f}s): {snippet!r}"
        assert res.valid is False
        assert res.exact_match is False
        assert res.reward == 0.0
        assert res.error is not None


def test_python_synth_mutable_args_isolation() -> None:
    py_env = PythonSynthEnv()
    running_sum_task = next(t for t in py_env.train_tasks if t.func_name == "running_sum")
    snapshot_public = [list(args[0]) for args, _ in running_sum_task.public_examples]
    snapshot_hidden = [list(args[0]) for args, _ in running_sum_task.hidden_tests]

    mutating_code = (
        "def running_sum(nums):\n"
        "    nums.append(999)\n"
        "    nums.clear()\n"
        "    return []\n"
    )
    res_mut = py_env.verify(running_sum_task, mutating_code)
    assert res_mut.exact_match is False

    # Task inputs must be completely untouched, and a valid candidate must pass cleanly
    assert [list(args[0]) for args, _ in running_sum_task.public_examples] == snapshot_public
    assert [list(args[0]) for args, _ in running_sum_task.hidden_tests] == snapshot_hidden

    good_code = (
        "def running_sum(nums):\n"
        "    out = []\n"
        "    total = 0\n"
        "    for x in nums:\n"
        "        total += x\n"
        "        out.append(total)\n"
        "    return out\n"
    )
    res_good = py_env.verify(running_sum_task, good_code)
    assert res_good.valid is True
    assert res_good.exact_match is True
    assert res_good.reward == 1.0


def test_python_synth_all_tasks_pass_with_reference_solutions() -> None:
    py_env = PythonSynthEnv()
    all_tasks = py_env.train_tasks + py_env.val_tasks + py_env.test_tasks
    assert len(all_tasks) == 10

    reference_solutions: dict[str, str] = {
        "clamp": (
            "def clamp(x, lo, hi):\n"
            "    return max(lo, min(hi, x))\n"
        ),
        "is_palindrome": (
            "def is_palindrome(s):\n"
            "    cleaned = [ch.lower() for ch in s if ch.isalnum()]\n"
            "    return cleaned == cleaned[::-1]\n"
        ),
        "running_sum": (
            "def running_sum(nums):\n"
            "    out = []\n"
            "    total = 0\n"
            "    for x in nums:\n"
            "        total += x\n"
            "        out.append(total)\n"
            "    return out\n"
        ),
        "count_vowels": (
            "def count_vowels(s):\n"
            "    return sum(1 for ch in s.lower() if ch in 'aeiou')\n"
        ),
        "second_largest": (
            "def second_largest(nums):\n"
            "    distinct = sorted(set(nums))\n"
            "    if len(distinct) < 2:\n"
            "        return None\n"
            "    return distinct[-2]\n"
        ),
        "dot_product": (
            "def dot_product(a, b):\n"
            "    return sum(x * y for x, y in zip(a, b))\n"
        ),
        "fizzbuzz_label": (
            "def fizzbuzz_label(n):\n"
            "    if n % 15 == 0:\n"
            "        return 'FizzBuzz'\n"
            "    if n % 3 == 0:\n"
            "        return 'Fizz'\n"
            "    if n % 5 == 0:\n"
            "        return 'Buzz'\n"
            "    return str(n)\n"
        ),
        "dedup_preserve_order": (
            "def dedup_preserve_order(items):\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for x in items:\n"
            "        if x not in seen:\n"
            "            seen.add(x)\n"
            "            out.append(x)\n"
            "    return out\n"
        ),
        "max_subarray_sum": (
            "def max_subarray_sum(nums):\n"
            "    best = nums[0]\n"
            "    cur = nums[0]\n"
            "    for x in nums[1:]:\n"
            "        cur = max(x, cur + x)\n"
            "        best = max(best, cur)\n"
            "    return best\n"
        ),
        "gcd_pair": (
            "def gcd_pair(a, b):\n"
            "    a = abs(a)\n"
            "    b = abs(b)\n"
            "    for _ in range(128):\n"
            "        if b == 0:\n"
            "            return a\n"
            "        a, b = b, a % b\n"
            "    return a\n"
        ),
    }

    assert set(reference_solutions.keys()) == {t.func_name for t in all_tasks}

    for task in all_tasks:
        res = py_env.verify(task, reference_solutions[task.func_name], reward_mode="verifiable")
        assert res.valid is True, f"{task.task_id} ({task.func_name}) invalid: {res.error}"
        assert res.exact_match is True, f"{task.task_id} ({task.func_name}) failed exact_match: {res.metadata}"
        assert res.reward == 1.0, f"{task.task_id} ({task.func_name}) reward={res.reward}"


