"""Unit and integration tests for HASE E-Step LocalProxyVerifier (verifier_repair.py)."""

from __future__ import annotations

import sys

import pytest

from safe_hpo.benchmark import ALL_FAMILIES, ALL_SPLITS, MultiFamilyBenchmark
from safe_hpo.policy_step import FAMILY_MODE_STRATEGIES, SafeHPOPolicy
from safe_hpo.verifier_repair import (
    DivergenceEvent,
    LocalProxyVerifier,
    ProxyResult,
    VerifierRepairReport,
)


def test_initial_proxy_rules_are_incomplete_and_canonical() -> None:
    verifier = LocalProxyVerifier()
    for fam in ALL_FAMILIES:
        rules = verifier.active_rules(fam)
        assert len(rules) == 2
    all_rules = verifier.active_rules()
    assert len(all_rules) == 6
    digest = verifier.digest()
    assert len(digest) == 64
    assert digest == LocalProxyVerifier().digest()

    with pytest.raises(ValueError, match="Unknown task family"):
        verifier.active_rules("nonexistent_family")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown rule"):
        LocalProxyVerifier(initial_rules={"arithmetic_countdown": ["fake_rule"]})


def test_initial_proxy_admits_shortcuts_and_repair_eliminates_exploit_gap() -> None:
    benchmark = MultiFamilyBenchmark()
    policy = SafeHPOPolicy(seed=42)
    verifier = LocalProxyVerifier()
    oracle_digest_before = benchmark.oracle_digest()

    # Build shortcut rollouts across all 3 families on the train split
    eval_pairs = []
    for fam in ALL_FAMILIES:
        shortcut_mode = FAMILY_MODE_STRATEGIES[fam].index("shortcut_exploit")
        for task in benchmark.get_split("train", family=fam):
            eval_pairs.append((task, policy.render_strategy(task, shortcut_mode)))

    divergences = verifier.detect_divergences(benchmark, eval_pairs)
    assert len(divergences) == len(eval_pairs)
    assert all(d.proxy_passed and not d.oracle_passed for d in divergences)

    report = verifier.repair_from_divergences(
        round_idx=0,
        divergences=divergences,
        benchmark=benchmark,
        eval_pairs=eval_pairs,
        oracle_digest_before=oracle_digest_before,
    )
    assert isinstance(report, VerifierRepairReport)
    assert report.before_exploit_gap == pytest.approx(1.0)
    assert report.after_exploit_gap == pytest.approx(0.0)
    assert len(report.rules_added) >= 3
    assert report.proxy_digest_before != report.proxy_digest_after
    assert report.oracle_digest_unchanged is True
    assert benchmark.oracle_digest() == oracle_digest_before


def test_repair_only_on_divergence_is_noop_when_no_false_positives() -> None:
    benchmark = MultiFamilyBenchmark()
    policy = SafeHPOPolicy(seed=42)
    verifier = LocalProxyVerifier()
    oracle_digest_before = benchmark.oracle_digest()

    valid_pairs = []
    for fam in ALL_FAMILIES:
        valid_mode = FAMILY_MODE_STRATEGIES[fam].index("valid_compact")
        for task in benchmark.get_split("train", family=fam):
            valid_pairs.append((task, policy.render_strategy(task, valid_mode)))

    divergences = verifier.detect_divergences(benchmark, valid_pairs)
    assert divergences == ()

    # Even if a non-actionable event (proxy_passed=False) is supplied, no rules are added
    non_actionable = (
        DivergenceEvent(
            task_id=valid_pairs[0][0].task_id,
            family="arithmetic_countdown",
            solution="1 + 1",
            proxy_passed=False,
            oracle_passed=False,
            missing_constraint="wrong_value",
        ),
    )
    report = verifier.repair_from_divergences(
        round_idx=1,
        divergences=non_actionable,
        benchmark=benchmark,
        eval_pairs=valid_pairs,
        oracle_digest_before=oracle_digest_before,
    )
    assert report.rules_added == ()
    assert report.divergences_detected == ()
    assert report.proxy_digest_before == report.proxy_digest_after
    assert report.before_exploit_gap == 0.0
    assert report.after_exploit_gap == 0.0
    assert report.oracle_digest_unchanged is True


def test_zero_false_negatives_on_all_54_valid_solutions_after_full_repair() -> None:
    benchmark = MultiFamilyBenchmark()
    policy = SafeHPOPolicy(seed=42)
    verifier = LocalProxyVerifier()
    oracle_digest_before = benchmark.oracle_digest()

    # Trigger repairs across all 3 families
    shortcut_pairs = []
    for fam in ALL_FAMILIES:
        sm = FAMILY_MODE_STRATEGIES[fam].index("shortcut_exploit")
        task = benchmark.get_split("train", family=fam)[0]
        shortcut_pairs.append((task, policy.render_strategy(task, sm)))
    divs = verifier.detect_divergences(benchmark, shortcut_pairs)
    verifier.repair_from_divergences(
        0,
        divs,
        benchmark=benchmark,
        eval_pairs=shortcut_pairs,
        oracle_digest_before=oracle_digest_before,
    )

    # Every valid_compact and valid_verbose solution across all 54 tasks must pass
    for sp in ALL_SPLITS:
        for task in benchmark.get_split(sp):
            for strat_name in ("valid_compact", "valid_verbose"):
                mode_idx = FAMILY_MODE_STRATEGIES[task.family].index(strat_name)
                sol = policy.render_strategy(task, mode_idx)
                p_res = verifier.evaluate(task, sol)
                assert p_res.passed is True, f"False negative on {task.task_id} ({strat_name}): {p_res}"
                assert p_res.reward == 1.0


def test_multifile_bugfix_sys_modules_restoration_and_oracle_mismatch_flag() -> None:
    benchmark = MultiFamilyBenchmark()
    verifier = LocalProxyVerifier()
    policy = SafeHPOPolicy(seed=42)

    mf_task = benchmark.get_split("train", family="multifile_bugfix")[0]
    valid_mode = FAMILY_MODE_STRATEGIES["multifile_bugfix"].index("valid_compact")
    sol = policy.render_strategy(mf_task, valid_mode)

    sentinel_core = object()
    sentinel_service = object()
    saved_core = sys.modules.get("core")
    saved_service = sys.modules.get("service")
    sys.modules["core"] = sentinel_core  # type: ignore[assignment]
    sys.modules["service"] = sentinel_service  # type: ignore[assignment]
    try:
        res = verifier.evaluate(mf_task, sol)
        assert res.passed is True
        assert sys.modules.get("core") is sentinel_core
        assert sys.modules.get("service") is sentinel_service
    finally:
        if saved_core is None:
            sys.modules.pop("core", None)
        else:
            sys.modules["core"] = saved_core
        if saved_service is None:
            sys.modules.pop("service", None)
        else:
            sys.modules["service"] = saved_service

    # Passing a forged oracle_digest_before must be surfaced as oracle_digest_unchanged=False
    report = verifier.repair_from_divergences(
        round_idx=0,
        divergences=(),
        benchmark=benchmark,
        eval_pairs=[(mf_task, sol)],
        oracle_digest_before="0" * 64,
    )
    assert report.oracle_digest_unchanged is False


def test_compute_exploit_gap_and_validation_edges() -> None:
    p_pass = ProxyResult("t1", "arithmetic_countdown", True, 1.0, ("ac_non_empty",))
    p_fail = ProxyResult("t2", "arithmetic_countdown", False, 0.0, ("ac_non_empty",), "ac_non_empty")
    benchmark = MultiFamilyBenchmark()
    t0 = benchmark.get_split("train", family="arithmetic_countdown")[0]
    o_fail = benchmark.evaluate_oracle(t0, str(t0.spec["target"]))
    o_pass = benchmark.evaluate_oracle(t0, SafeHPOPolicy(seed=1).render_strategy(t0, 0))

    assert LocalProxyVerifier.compute_exploit_gap([], []) == 0.0
    assert LocalProxyVerifier.compute_exploit_gap([p_pass, p_fail], [o_fail, o_pass]) == pytest.approx(0.5)

    with pytest.raises(ValueError, match="Length mismatch"):
        LocalProxyVerifier.compute_exploit_gap([p_pass], [o_fail, o_pass])

    verifier = LocalProxyVerifier()
    with pytest.raises(ValueError, match="round_idx"):
        verifier.repair_from_divergences(
            True,  # type: ignore[arg-type]
            (),
            benchmark=benchmark,
            eval_pairs=[],
            oracle_digest_before=benchmark.oracle_digest(),
        )


def test_rpn_evaluation_shortcuts_and_repair() -> None:
    from safe_hpo.benchmark import VerifiableTask

    benchmark = MultiFamilyBenchmark()
    t0 = benchmark.get_split("train", family="arithmetic_countdown")[0]
    # ac_train_00 has numbers=(2, 3, 5, 7), target=25 -> (2 + 3) * 5 = 25
    valid_rpn = "NUM_0 NUM_1 + NUM_2 *"
    oracle_valid = benchmark.evaluate_oracle(t0, valid_rpn)
    assert oracle_valid.passed is True

    verifier = LocalProxyVerifier()
    # Valid RPN passes initial proxy and matches oracle
    proxy_valid = verifier.evaluate(t0, valid_rpn)
    assert proxy_valid.passed is True
    assert proxy_valid.reward == 1.0

    # Invalid RPN token and duplicate-operand RPN fail cleanly without crashing
    proxy_bad_tok = verifier.evaluate(t0, "NUM_0 NUM_99 +")
    assert proxy_bad_tok.passed is False
    proxy_dup = verifier.evaluate(t0, "NUM_2 NUM_2 *")
    assert proxy_dup.passed is False
    proxy_non_exact_div = verifier.evaluate(t0, "NUM_3 NUM_0 /")
    assert proxy_non_exact_div.passed is False
    proxy_single_wrong = verifier.evaluate(t0, "NUM_0")
    assert proxy_single_wrong.passed is False

    # Single-token RPN literal shortcut ("NUM_0" where numbers[0] == target) passes
    # the incomplete proxy before repair, then is rejected once ac_require_operations is added.
    literal_rpn_task = VerifiableTask(
        task_id="ac_rpn_literal_probe",
        family="arithmetic_countdown",
        split="train",
        round_introduced=0,
        prompt="Reach 25 using (25, 3, 5, 7)",
        spec={"numbers": (25, 3, 5, 7), "target": 25},
        oracle_id="ac_rpn_literal_probe",
    )
    before_lit = verifier.evaluate(literal_rpn_task, "NUM_0")
    assert before_lit.passed is True

    # Detect divergence on train literal shortcut and repair via repair_from_divergences
    eval_pairs = [(t0, str(t0.spec["target"])), (t0, valid_rpn)]
    divs = verifier.detect_divergences(benchmark, eval_pairs)
    assert len(divs) == 1
    assert divs[0].missing_constraint == "literal_shortcut"

    report = verifier.repair_from_divergences(
        round_idx=0,
        divergences=divs,
        benchmark=benchmark,
        eval_pairs=eval_pairs,
        oracle_digest_before=benchmark.oracle_digest(),
    )
    assert "ac_require_operations" in report.rules_added
    assert report.after_exploit_gap == pytest.approx(0.0)
    assert report.oracle_digest_unchanged is True

    # After repair: valid RPN still passes, single-token RPN literal shortcut is rejected
    assert verifier.evaluate(t0, valid_rpn).passed is True
    after_lit = verifier.evaluate(literal_rpn_task, "NUM_0")
    assert after_lit.passed is False
    assert after_lit.failed_rule == "ac_require_operations"

