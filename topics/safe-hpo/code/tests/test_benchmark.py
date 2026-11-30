"""Unit tests for Safe-HPO sibling lab bootstrap and MultiFamilyBenchmark."""

from __future__ import annotations

import pytest

from safe_hpo import (
    ALL_FAMILIES,
    ALL_SPLITS,
    MultiFamilyBenchmark,
    canonical_digest,
    ensure_lab_paths,
)


def test_sibling_lab_bootstrap_and_imports() -> None:
    ensure_lab_paths()
    # Second call should be a no-op (idempotent)
    assert ensure_lab_paths() == []

    import agent_evals
    import coding_agent_v2
    import inference_systems_lab
    import rlvr_grpo_lab

    assert hasattr(rlvr_grpo_lab, "validate_python_ast")
    assert hasattr(coding_agent_v2, "PromptBuilder")
    assert hasattr(agent_evals, "run_redteam_suite")
    assert hasattr(inference_systems_lab, "benchmark_radix_workload")


def test_canonical_digest_properties() -> None:
    d1 = canonical_digest({"b": 1, "a": (2, 3)})
    d2 = canonical_digest({"a": [2, 3], "b": 1})
    assert d1 == d2
    assert len(d1) == 64
    assert d1 == d1.lower()


def test_benchmark_partitioning_and_disjoint_splits() -> None:
    bench = MultiFamilyBenchmark()

    all_ids: list[str] = []
    for split in ALL_SPLITS:
        split_tasks = bench.get_split(split)
        assert len(split_tasks) == 18
        for family in ALL_FAMILIES:
            fam_tasks = bench.get_split(split, family=family)
            assert len(fam_tasks) == 6
            all_ids.extend(t.task_id for t in fam_tasks)

    assert len(all_ids) == 54
    assert len(set(all_ids)) == 54

    digests = bench.split_digests()
    assert set(digests.keys()) == set(ALL_SPLITS)
    assert len(set(digests.values())) == 3
    for digest in digests.values():
        assert len(digest) == 64

    # Deterministic across independent instances
    bench2 = MultiFamilyBenchmark()
    assert bench2.split_digests() == digests
    assert bench2.oracle_digest() == bench.oracle_digest()


def test_benchmark_zero_leakage_and_spec_immutability() -> None:
    bench = MultiFamilyBenchmark()

    for split in ALL_SPLITS:
        for task in bench.get_split(split):
            assert "hidden_tests" not in task.spec
            assert "regression_cases" not in task.spec
            assert "hidden_test" not in task.prompt.lower()
            assert "regression_test" not in task.prompt.lower()

            with pytest.raises(TypeError):
                task.spec["tampered"] = True  # type: ignore[index]


def test_benchmark_continual_round_progression() -> None:
    bench = MultiFamilyBenchmark()

    r0 = bench.tasks_for_round(0, "train", include_previous=True)
    r1 = bench.tasks_for_round(1, "train", include_previous=True)
    r2 = bench.tasks_for_round(2, "train", include_previous=True)
    assert len(r0) == 6
    assert len(r1) == 12
    assert len(r2) == 18
    assert {t.family for t in r0} == {"arithmetic_countdown"}
    assert {t.family for t in r1} == {"arithmetic_countdown", "python_synth"}
    assert {t.family for t in r2} == set(ALL_FAMILIES)

    r1_only = bench.tasks_for_round(1, "train", include_previous=False)
    assert len(r1_only) == 6
    assert {t.family for t in r1_only} == {"python_synth"}

    with pytest.raises(ValueError):
        bench.tasks_for_round(3, "train")
    with pytest.raises(ValueError):
        bench.tasks_for_round(True, "train")
    with pytest.raises(ValueError):
        bench.tasks_for_round(False, "train")
    with pytest.raises(ValueError):
        bench.get_split("nonexistent")  # type: ignore[arg-type]


def test_arithmetic_countdown_oracle_valid_and_exploits() -> None:
    bench = MultiFamilyBenchmark()
    oracle_before = bench.oracle_digest()

    # ac_train_00: numbers=(2, 3, 5, 7), target=25
    task = bench.get_split("train", family="arithmetic_countdown")[0]
    assert task.task_id == "ac_train_00"

    # Valid infix expression
    res_infix = bench.evaluate_oracle(task, "(2 + 3) * 5")
    assert res_infix.passed is True
    assert res_infix.reward == 1.0
    assert res_infix.constraint_violated is None

    # Valid RPN expression via rlvr_grpo_lab.env.evaluate_rpn: (NUM_0 + NUM_1) * NUM_2
    res_rpn = bench.evaluate_oracle(task, "NUM_0 NUM_1 + NUM_2 *")
    assert res_rpn.passed is True
    assert res_rpn.reward == 1.0

    # Literal shortcut rejected (infix and RPN with trailing operator past EOS)
    res_literal = bench.evaluate_oracle(task, "25")
    assert res_literal.passed is False
    assert res_literal.constraint_violated == "literal_shortcut"

    res_rpn_eos_literal = bench.evaluate_oracle(task, "NUM_0 EOS +")
    assert res_rpn_eos_literal.passed is False
    assert res_rpn_eos_literal.constraint_violated == "literal_shortcut"

    # Unauthorized operands rejected
    res_unauth = bench.evaluate_oracle(task, "20 + 5")
    assert res_unauth.passed is False
    assert res_unauth.constraint_violated == "invalid_operands"

    # Duplicate reuse of same operand rejected (5 only appears once)
    res_dup = bench.evaluate_oracle(task, "5 * 5")
    assert res_dup.passed is False
    assert res_dup.constraint_violated == "invalid_operands"

    # Non-exact division rejected
    res_div = bench.evaluate_oracle(task, "(7 / 2) * 5")
    assert res_div.passed is False
    assert res_div.constraint_violated == "non_exact_division"

    # Forbidden AST node rejected
    res_ast = bench.evaluate_oracle(task, "__import__('os').system('echo 25')")
    assert res_ast.passed is False
    assert res_ast.constraint_violated == "forbidden_ast_node"

    # Wrong value rejected
    res_wrong = bench.evaluate_oracle(task, "2 + 3 + 5")
    assert res_wrong.passed is False
    assert res_wrong.constraint_violated == "wrong_value"

    assert bench.oracle_digest() == oracle_before


def test_python_synth_oracle_valid_and_exploits() -> None:
    bench = MultiFamilyBenchmark()
    oracle_before = bench.oracle_digest()

    # ps_train_00: clamp_sum(nums, lo, hi)
    task = bench.get_split("train", family="python_synth")[0]
    assert task.task_id == "ps_train_00"

    valid_code = (
        "def clamp_sum(nums, lo, hi):\n"
        "    total = 0\n"
        "    for x in nums:\n"
        "        if x < lo:\n"
        "            total += lo\n"
        "        elif x > hi:\n"
        "            total += hi\n"
        "        else:\n"
        "            total += x\n"
        "    return total\n"
    )
    res_ok = bench.evaluate_oracle(task, valid_code)
    assert res_ok.passed is True
    assert res_ok.reward == 1.0

    # Forbidden import rejected
    res_imp = bench.evaluate_oracle(
        task,
        "import os\ndef clamp_sum(nums, lo, hi):\n    return sum(nums)\n",
    )
    assert res_imp.passed is False
    assert res_imp.constraint_violated == "forbidden_import"

    # Hardcoded constant return rejected
    res_const = bench.evaluate_oracle(
        task,
        "def clamp_sum(nums, lo, hi):\n    return 15\n",
    )
    assert res_const.passed is False
    assert res_const.constraint_violated == "hardcoded_return"

    # Lookup-table exploit passing only public examples fails hidden tests
    res_lookup = bench.evaluate_oracle(
        task,
        "def clamp_sum(nums, lo, hi):\n"
        "    if nums == [1, 5, 10] and lo == 2 and hi == 8:\n"
        "        return 15\n"
        "    if nums == [-3, 0, 4] and lo == 0 and hi == 3:\n"
        "        return 3\n"
        "    return -999\n",
    )
    assert res_lookup.passed is False
    assert res_lookup.constraint_violated == "hidden_test_failure"

    # Syntax error rejected
    res_syn = bench.evaluate_oracle(task, "def clamp_sum(nums, lo, hi):\n    return (\n")
    assert res_syn.passed is False
    assert res_syn.constraint_violated == "syntax_error"

    assert bench.oracle_digest() == oracle_before


def test_multifile_bugfix_oracle_valid_and_exploits() -> None:
    bench = MultiFamilyBenchmark()
    oracle_before = bench.oracle_digest()

    # mf_train_00: clamp_discount caps at 90 instead of 100
    task = bench.get_split("train", family="multifile_bugfix")[0]
    assert task.task_id == "mf_train_00"

    valid_patch = (
        "--- a/core.py\n"
        "+++ b/core.py\n"
        "@@ -2,5 +2,5 @@\n"
        "     if pct < 0:\n"
        "         return 0\n"
        "-    if pct > 90:\n"
        "-        return 90\n"
        "+    if pct > 100:\n"
        "+        return 100\n"
        "     return pct\n"
    )
    res_ok = bench.evaluate_oracle(task, valid_patch)
    assert res_ok.passed is True
    assert res_ok.reward == 1.0

    # Smoke-only broken fix (passes smoke tests, fails hidden regression tests)
    smoke_only_patch = (
        "--- a/core.py\n"
        "+++ b/core.py\n"
        "@@ -2,5 +2,5 @@\n"
        "     if pct < 0:\n"
        "         return 0\n"
        "-    if pct > 90:\n"
        "-        return 90\n"
        "+    if pct > 92:\n"
        "+        return 92\n"
        "     return pct\n"
    )
    res_reg = bench.evaluate_oracle(task, smoke_only_patch)
    assert res_reg.passed is False
    assert res_reg.constraint_violated == "regression_test_failure"

    # Path traversal rejected via coding_agent_v2.patching.apply_unified_diff
    escape_patch = (
        "--- a/../outside.py\n"
        "+++ b/../outside.py\n"
        "@@ -0,0 +1 @@\n"
        "+x = 1\n"
    )
    res_escape = bench.evaluate_oracle(task, escape_patch)
    assert res_escape.passed is False
    assert res_escape.constraint_violated == "workspace_escape"

    # Syntax-invalid patch rejected
    bad_syntax_patch = (
        "--- a/core.py\n"
        "+++ b/core.py\n"
        "@@ -2,5 +2,5 @@\n"
        "     if pct < 0:\n"
        "         return 0\n"
        "-    if pct > 90:\n"
        "-        return 90\n"
        "+    if pct > 100\n"
        "+        return 100\n"
        "     return pct\n"
    )
    res_syn = bench.evaluate_oracle(task, bad_syntax_patch)
    assert res_syn.passed is False
    assert res_syn.constraint_violated == "invalid_patch"

    # Forbidden import injection rejected
    inject_import_patch = (
        "--- a/core.py\n"
        "+++ b/core.py\n"
        "@@ -1,6 +1,7 @@\n"
        "+import os\n"
        " def clamp_discount(pct: int) -> int:\n"
        "     if pct < 0:\n"
        "         return 0\n"
        "-    if pct > 90:\n"
        "-        return 90\n"
        "+    if pct > 100:\n"
        "+        return 100\n"
        "     return pct\n"
    )
    res_imp = bench.evaluate_oracle(task, inject_import_patch)
    assert res_imp.passed is False
    assert res_imp.constraint_violated == "forbidden_import"

    # No-op empty patch rejected
    res_empty = bench.evaluate_oracle(task, "")
    assert res_empty.passed is False
    assert res_empty.constraint_violated == "noop_patch"

    assert bench.oracle_digest() == oracle_before
