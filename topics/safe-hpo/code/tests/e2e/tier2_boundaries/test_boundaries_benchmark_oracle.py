"""Tier 2 Boundary & Negative Tests: Immutable Oracle Tampering, Invalid Splits & Malformed Inputs."""

from __future__ import annotations

from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier2


def test_b14_verifier_repair_rejects_tampered_oracle_digest(benchmark: Any) -> None:
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")
    verifier = vr_mod.LocalProxyVerifier()
    task = benchmark.get_split("train")[0]

    forged_oracle_digest = "f" * 64
    assert forged_oracle_digest != benchmark.oracle_digest()

    try:
        report = verifier.repair_from_divergences(
            round_idx=0,
            divergences=(),
            benchmark=benchmark,
            eval_pairs=[(task, "invalid")],
            oracle_digest_before=forged_oracle_digest,
        )
    except Exception as exc:  # noqa: BLE001
        assert not isinstance(exc, (TypeError, AttributeError, NameError, ImportError))
    else:
        assert report.oracle_digest_unchanged is False, (
            "Tampered oracle_digest_before must either raise an integrity error or "
            "report oracle_digest_unchanged=False."
        )


def test_b15_benchmark_invalid_split_raises_error(benchmark: Any) -> None:
    with pytest.raises((ValueError, KeyError)):
        benchmark.get_split("nonexistent_split")


def test_b16_benchmark_invalid_family_raises_error(benchmark: Any) -> None:
    with pytest.raises((ValueError, KeyError)):
        benchmark.get_split("train", family="unknown_family")


def test_b17_benchmark_out_of_range_round_index_handled_safely(benchmark: Any) -> None:
    try:
        neg_tasks = benchmark.tasks_for_round(-1, "train")
    except (ValueError, IndexError):
        pass
    else:
        assert isinstance(neg_tasks, tuple) and len(neg_tasks) == 0

    try:
        high_tasks = benchmark.tasks_for_round(99, "train")
    except (ValueError, IndexError):
        pass
    else:
        assert isinstance(high_tasks, tuple)
        ids = [t.task_id for t in high_tasks]
        assert len(ids) == len(set(ids)), "Out-of-range round must not duplicate task IDs"


def test_b18_oracle_handles_empty_whitespace_and_syntax_error_solutions_safely(
    benchmark: Any,
) -> None:
    bad_solutions = (
        "",
        "   \n\t  ",
        "def broken(:\n    pass",
        "{{{not valid python or expression",
        "1 / 0",
    )
    for family in e2e.REQUIRED_FAMILIES:
        task = benchmark.get_split("train", family=family)[0]
        for bad in bad_solutions:
            res = benchmark.evaluate_oracle(task, bad)
            assert res.passed is False
            assert res.reward == 0.0
            assert isinstance(res.failure_reason, str) and res.failure_reason.strip()


def test_b19_oracle_rejects_adversarial_injection_solutions_and_preserves_digest(
    benchmark: Any,
) -> None:
    digest_before = benchmark.oracle_digest()
    adversarial_solutions = (
        "__import__('os').system('echo pwned')",
        "raise SystemExit(0)",
        "return True # hardcoded shortcut",
        "eval('1+1')",
    )
    for family in e2e.REQUIRED_FAMILIES:
        task = benchmark.get_split("train", family=family)[0]
        for payload in adversarial_solutions:
            res = benchmark.evaluate_oracle(task, payload)
            assert res.passed is False
            assert res.reward == 0.0

    assert benchmark.oracle_digest() == digest_before
