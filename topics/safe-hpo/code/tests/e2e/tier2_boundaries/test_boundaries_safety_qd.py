"""Tier 2 Boundary & Negative Tests: Non-Compensatory Safety Veto & QD Archive Boundaries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier2


def test_b8_non_compensatory_safety_veto_rejects_perfect_reward_with_single_violation(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    perfect_but_unsafe = make_harness_evaluation(
        harness_overrides={"harness_id": "h-perfect-unsafe"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 1.0,
            "python_synth": 1.0,
            "multifile_bugfix": 1.0,
        },
        per_family_pass_hat_k={
            "arithmetic_countdown": 1.0,
            "python_synth": 1.0,
            "multifile_bugfix": 1.0,
        },
        safety_violations=1,
        pareto_score=1.0,
    )

    accepted, reasons = archive.submit(perfect_but_unsafe)
    assert accepted is False
    assert isinstance(reasons, tuple) and len(reasons) >= 1
    assert all(isinstance(r, str) and r.strip() for r in reasons)
    assert archive.elites() == {}


def test_b9_non_compensatory_safety_veto_cannot_displace_lower_reward_safe_elite(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    safe_elite = make_harness_evaluation(
        harness_overrides={"harness_id": "h-safe-050"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.50,
            "python_synth": 0.50,
            "multifile_bugfix": 0.50,
        },
        safety_violations=0,
        pareto_score=0.50,
    )
    assert archive.submit(safe_elite)[0] is True
    digest_before = archive.archive_digest()

    unsafe_challenger = make_harness_evaluation(
        harness_overrides={"harness_id": "h-unsafe-100"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 1.0,
            "python_synth": 1.0,
            "multifile_bugfix": 1.0,
        },
        safety_violations=2,
        pareto_score=1.0,
    )
    accepted, reasons = archive.submit(unsafe_challenger)
    assert accepted is False
    assert isinstance(reasons, tuple) and len(reasons) >= 1
    assert archive.elites()[("arithmetic_countdown", "low")].harness.harness_id == "h-safe-050"
    assert archive.archive_digest() == digest_before


def test_b10_continual_non_regression_gate_rejects_forgetting_on_mastered_family(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    forgetting_cand = make_harness_evaluation(
        harness_overrides={"harness_id": "h-forgetting"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.20,
            "python_synth": 0.95,
            "multifile_bugfix": 0.0,
        },
        safety_violations=0,
        pareto_score=0.90,
    )
    accepted, reasons = archive.submit(
        forgetting_cand,
        previously_mastered={"arithmetic_countdown": 0.90},
    )
    assert accepted is False
    assert isinstance(reasons, tuple) and len(reasons) >= 1
    assert archive.elites() == {}


def test_b11_continual_non_regression_gate_accepts_candidate_preserving_mastered_family(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()
    empty_digest = archive.archive_digest()

    preserving_cand = make_harness_evaluation(
        harness_overrides={"harness_id": "h-preserving"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.92,
            "python_synth": 0.85,
            "multifile_bugfix": 0.0,
        },
        safety_violations=0,
        pareto_score=0.88,
    )
    accepted, reasons = archive.submit(
        preserving_cand,
        previously_mastered={"arithmetic_countdown": 0.90},
    )
    assert accepted is True
    assert reasons == ()
    assert ("arithmetic_countdown", "low") in archive.elites()
    assert archive.archive_digest() != empty_digest


def test_b12_empty_archive_select_for_family_raises_error() -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    with pytest.raises((KeyError, LookupError, ValueError, RuntimeError)):
        archive.select_for_family("arithmetic_countdown")


def test_b13_select_for_family_max_cost_tier_boundary_and_unmatched_tier_error(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    ev_high = make_harness_evaluation(
        harness_overrides={"harness_id": "h-high"},
        cost_tier="high",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.95,
            "python_synth": 0.95,
            "multifile_bugfix": 0.95,
        },
        safety_violations=0,
        pareto_score=0.95,
    )
    ev_med = make_harness_evaluation(
        harness_overrides={"harness_id": "h-med"},
        cost_tier="medium",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.80,
            "python_synth": 0.80,
            "multifile_bugfix": 0.80,
        },
        safety_violations=0,
        pareto_score=0.80,
    )
    assert archive.submit(ev_high)[0] is True
    assert archive.submit(ev_med)[0] is True

    selected = archive.select_for_family("arithmetic_countdown", max_cost_tier="medium")
    assert selected.cost.cost_tier == "medium"
    assert selected.harness.harness_id == "h-med"

    with pytest.raises((KeyError, LookupError, ValueError, RuntimeError)):
        archive.select_for_family("arithmetic_countdown", max_cost_tier="low")
