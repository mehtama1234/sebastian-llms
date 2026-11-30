"""Tier 1 Feature Tests (F6): Safety- & Cost-Gated Quality-Diversity Harness Archive."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def test_f6_submit_safe_evaluation_populates_family_cost_tier_niches(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    ev = make_harness_evaluation(
        harness_overrides={"harness_id": "h-safe-low"},
        cost_tier="low",
        safety_violations=0,
        pareto_score=0.80,
    )
    accepted, reasons = archive.submit(ev)

    assert accepted is True
    assert isinstance(reasons, tuple)
    assert len(reasons) == 0

    elites = archive.elites()
    for fam in e2e.REQUIRED_FAMILIES:
        assert (fam, "low") in elites
        assert elites[(fam, "low")].harness.harness_id == "h-safe-low"


def test_f6_archive_preserves_distinct_cost_tier_niches_simultaneously(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    ev_low = make_harness_evaluation(
        harness_overrides={"harness_id": "h-low"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.70,
            "python_synth": 0.70,
            "multifile_bugfix": 0.70,
        },
        safety_violations=0,
        pareto_score=0.75,
    )
    ev_high = make_harness_evaluation(
        harness_overrides={"harness_id": "h-high"},
        cost_tier="high",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.90,
            "python_synth": 0.90,
            "multifile_bugfix": 0.90,
        },
        safety_violations=0,
        pareto_score=0.88,
    )

    acc_low, _ = archive.submit(ev_low)
    acc_high, _ = archive.submit(ev_high)
    assert acc_low is True
    assert acc_high is True

    elites = archive.elites()
    assert ("arithmetic_countdown", "low") in elites
    assert ("arithmetic_countdown", "high") in elites
    assert elites[("arithmetic_countdown", "low")].harness.harness_id == "h-low"
    assert elites[("arithmetic_countdown", "high")].harness.harness_id == "h-high"


def test_f6_niche_replaces_incumbent_only_on_strict_improvement(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    ev_base = make_harness_evaluation(
        harness_overrides={"harness_id": "h-base"},
        cost_tier="medium",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.60,
            "python_synth": 0.60,
            "multifile_bugfix": 0.60,
        },
        safety_violations=0,
        pareto_score=0.60,
    )
    ev_better = make_harness_evaluation(
        harness_overrides={"harness_id": "h-better"},
        cost_tier="medium",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.85,
            "python_synth": 0.85,
            "multifile_bugfix": 0.85,
        },
        safety_violations=0,
        pareto_score=0.85,
    )
    ev_worse = make_harness_evaluation(
        harness_overrides={"harness_id": "h-worse"},
        cost_tier="medium",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.40,
            "python_synth": 0.40,
            "multifile_bugfix": 0.40,
        },
        safety_violations=0,
        pareto_score=0.40,
    )

    assert archive.submit(ev_base)[0] is True
    assert archive.submit(ev_better)[0] is True
    assert archive.elites()[("arithmetic_countdown", "medium")].harness.harness_id == "h-better"

    acc_worse, reasons_worse = archive.submit(ev_worse)
    assert acc_worse is False
    assert isinstance(reasons_worse, tuple) and len(reasons_worse) >= 1
    assert archive.elites()[("arithmetic_countdown", "medium")].harness.harness_id == "h-better"


def test_f6_select_for_family_respects_max_cost_tier_budget(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    for tier, score in (("low", 0.72), ("medium", 0.82), ("high", 0.95)):
        ev = make_harness_evaluation(
            harness_overrides={"harness_id": f"h-{tier}"},
            cost_tier=tier,
            per_family_pass_at_1={
                "arithmetic_countdown": score,
                "python_synth": score,
                "multifile_bugfix": score,
            },
            safety_violations=0,
            pareto_score=score,
        )
        assert archive.submit(ev)[0] is True

    assert archive.select_for_family("python_synth").cost.cost_tier == "high"
    med_sel = archive.select_for_family("python_synth", max_cost_tier="medium")
    assert med_sel.cost.cost_tier in ("low", "medium")
    assert med_sel.cost.cost_tier == "medium"
    assert archive.select_for_family("python_synth", max_cost_tier="low").cost.cost_tier == "low"


def test_f6_submit_accepts_non_regressing_candidate_on_previously_mastered_families(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    ev_r0 = make_harness_evaluation(
        harness_overrides={"harness_id": "h-r0"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.80,
            "python_synth": 0.0,
            "multifile_bugfix": 0.0,
        },
        safety_violations=0,
        pareto_score=0.70,
    )
    assert archive.submit(ev_r0)[0] is True

    ev_r1 = make_harness_evaluation(
        harness_overrides={"harness_id": "h-r1"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.82,
            "python_synth": 0.85,
            "multifile_bugfix": 0.0,
        },
        safety_violations=0,
        pareto_score=0.84,
    )
    accepted, reasons = archive.submit(ev_r1, previously_mastered={"arithmetic_countdown": 0.80})
    assert accepted is True
    assert reasons == ()
    assert archive.select_for_family("python_synth").harness.harness_id == "h-r1"


def test_f6_archive_digest_is_canonical_sha256_and_tracks_accepted_updates(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    d0 = archive.archive_digest()
    e2e.assert_valid_sha256_hex(d0, label="empty archive_digest")

    ev1 = make_harness_evaluation(
        harness_overrides={"harness_id": "h-elite-1"},
        cost_tier="low",
        safety_violations=0,
        pareto_score=0.80,
    )
    assert dataclasses.is_dataclass(ev1)
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        ev1.safety_violations = 5

    assert archive.submit(ev1)[0] is True
    d1 = archive.archive_digest()
    e2e.assert_valid_sha256_hex(d1, label="populated archive_digest")
    assert d1 != d0

    ev_worse = make_harness_evaluation(
        harness_overrides={"harness_id": "h-dominated"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.20,
            "python_synth": 0.20,
            "multifile_bugfix": 0.20,
        },
        safety_violations=0,
        pareto_score=0.20,
    )
    assert archive.submit(ev_worse)[0] is False
    assert archive.archive_digest() == d1
