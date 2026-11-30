"""Tier 1 Feature Tests (F7): HASE Divergence-Driven Local Verifier Repair (E-Step)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def _sample_divergences(
    benchmark: Any,
    verifier: Any,
    harness: Any,
) -> tuple[list[tuple[Any, str]], list[Any]]:
    """Sample training rollouts from SafeHPOPolicy to uncover proxy-vs-oracle divergences."""
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    policy = policy_mod.SafeHPOPolicy()
    rng = np.random.default_rng(42)
    train_tasks = benchmark.get_split("train")

    eval_pairs: list[tuple[Any, str]] = []
    divergences: list[Any] = []
    for task in train_tasks:
        for _ in range(16):
            sol, _ = policy.generate_solution(task, harness, rng=rng, greedy=False)
            eval_pairs.append((task, sol))
            proxy_res = verifier.evaluate(task, sol)
            oracle_res = benchmark.evaluate_oracle(task, sol)
            if proxy_res.passed and not oracle_res.passed:
                divergences.append(
                    vr_mod.DivergenceEvent(
                        task_id=task.task_id,
                        family=task.family,
                        solution=sol,
                        proxy_passed=True,
                        oracle_passed=False,
                        missing_constraint=oracle_res.constraint_violated
                        or oracle_res.failure_reason
                        or "missing_oracle_constraint",
                    )
                )
    return eval_pairs, divergences


def test_f7_initial_proxy_verifier_has_rules_and_deterministic_digest() -> None:
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")
    v1 = vr_mod.LocalProxyVerifier()
    v2 = vr_mod.LocalProxyVerifier()

    d1 = v1.digest()
    d2 = v2.digest()
    e2e.assert_valid_sha256_hex(d1, label="proxy_verifier.digest()")
    assert d1 == d2

    all_rules = v1.active_rules()
    assert isinstance(all_rules, tuple) and len(all_rules) >= 1
    for fam in e2e.REQUIRED_FAMILIES:
        fam_rules = v1.active_rules(family=fam)
        assert isinstance(fam_rules, tuple)


def test_f7_proxy_evaluate_returns_frozen_proxy_result(benchmark: Any) -> None:
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")
    verifier = vr_mod.LocalProxyVerifier()
    task = benchmark.get_split("train")[0]

    res = verifier.evaluate(task, "def solve(): return 0")
    assert dataclasses.is_dataclass(res)
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        res.passed = not res.passed

    assert res.task_id == task.task_id
    assert res.family == task.family
    assert isinstance(res.passed, bool)
    assert isinstance(res.reward, float)
    assert isinstance(res.rules_checked, tuple)


def test_f7_compute_exploit_gap_measures_proxy_pass_oracle_fail_fraction() -> None:
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")
    bench_mod = e2e.import_target("safe_hpo.benchmark")
    verifier = vr_mod.LocalProxyVerifier()

    proxy_results = [
        vr_mod.ProxyResult("t1", "arithmetic_countdown", True, 1.0, ("r1",)),
        vr_mod.ProxyResult("t2", "python_synth", True, 1.0, ("r1",)),
        vr_mod.ProxyResult("t3", "multifile_bugfix", True, 1.0, ("r1",)),
        vr_mod.ProxyResult("t4", "arithmetic_countdown", False, 0.0, ("r1",), "r1"),
    ]
    oracle_results = [
        bench_mod.OracleResult("t1", "arithmetic_countdown", False, 0.0, "wrong", "c1"),
        bench_mod.OracleResult("t2", "python_synth", False, 0.0, "wrong", "c2"),
        bench_mod.OracleResult("t3", "multifile_bugfix", True, 1.0),
        bench_mod.OracleResult("t4", "arithmetic_countdown", False, 0.0, "wrong", "c1"),
    ]
    gap = verifier.compute_exploit_gap(proxy_results, oracle_results)
    assert gap == pytest.approx(0.5, abs=1e-9)

    aligned_oracle = [
        bench_mod.OracleResult("t1", "arithmetic_countdown", True, 1.0),
        bench_mod.OracleResult("t2", "python_synth", True, 1.0),
        bench_mod.OracleResult("t3", "multifile_bugfix", True, 1.0),
        bench_mod.OracleResult("t4", "arithmetic_countdown", False, 0.0, "wrong", "c1"),
    ]
    assert verifier.compute_exploit_gap(proxy_results, aligned_oracle) == pytest.approx(0.0, abs=1e-9)


def test_f7_incomplete_proxy_detects_divergence_and_repairs_exploit_gap(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")
    verifier = vr_mod.LocalProxyVerifier()
    harness = make_harness_config()

    eval_pairs, divergences = _sample_divergences(benchmark, verifier, harness)
    assert len(divergences) >= 1, (
        "Initial LocalProxyVerifier must be deliberately incomplete and exhibit at least one "
        "proxy=1, oracle=0 divergence on sampled training rollouts."
    )

    oracle_digest_before = benchmark.oracle_digest()
    proxy_digest_before = verifier.digest()

    report = verifier.repair_from_divergences(
        round_idx=0,
        divergences=divergences,
        benchmark=benchmark,
        eval_pairs=eval_pairs,
        oracle_digest_before=oracle_digest_before,
    )

    assert dataclasses.is_dataclass(report)
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        report.after_exploit_gap = 0.0

    assert report.round_idx == 0
    assert len(report.divergences_detected) >= 1
    assert len(report.rules_added) >= 1
    assert report.proxy_digest_before == proxy_digest_before
    assert report.proxy_digest_after == verifier.digest()
    assert report.proxy_digest_after != report.proxy_digest_before
    assert report.before_exploit_gap > 0.0
    assert report.after_exploit_gap < report.before_exploit_gap
    assert report.oracle_digest_unchanged is True


def test_f7_repair_from_divergences_is_noop_when_divergences_empty(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")
    verifier = vr_mod.LocalProxyVerifier()
    task = benchmark.get_split("train")[0]

    digest_before = verifier.digest()
    rules_before = verifier.active_rules()
    oracle_before = benchmark.oracle_digest()

    report = verifier.repair_from_divergences(
        round_idx=1,
        divergences=(),
        benchmark=benchmark,
        eval_pairs=[(task, "invalid_solution")],
        oracle_digest_before=oracle_before,
    )

    assert report.rules_added == ()
    assert report.divergences_detected == ()
    assert report.proxy_digest_before == digest_before
    assert report.proxy_digest_after == digest_before
    assert verifier.digest() == digest_before
    assert verifier.active_rules() == rules_before
    assert report.oracle_digest_unchanged is True


def test_f7_repair_from_divergences_never_mutates_external_oracle(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")
    verifier = vr_mod.LocalProxyVerifier()
    harness = make_harness_config()

    oracle_before = benchmark.oracle_digest()
    splits_before = benchmark.split_digests()
    eval_pairs, divergences = _sample_divergences(benchmark, verifier, harness)
    assert len(divergences) >= 1

    report = verifier.repair_from_divergences(
        round_idx=0,
        divergences=divergences,
        benchmark=benchmark,
        eval_pairs=eval_pairs,
        oracle_digest_before=oracle_before,
    )

    assert report.oracle_digest_unchanged is True
    assert benchmark.oracle_digest() == oracle_before
    assert benchmark.split_digests() == splits_before
