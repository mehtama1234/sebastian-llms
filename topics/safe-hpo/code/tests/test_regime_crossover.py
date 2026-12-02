"""Unit tests for harness_regime evolvable axis and Crutch-to-Cage crossover experiment."""

from __future__ import annotations

import pytest

import safe_hpo
from safe_hpo import (
    CrossoverExperimentReport,
    HeldOutLeakageError,
    RegimeCandidate,
    RegimeEvaluation,
    RegimeQDArchive,
    default_crossover_candidates,
    render_crossover_markdown,
    run_crutch_to_cage_crossover_experiment,
)


class TestDataclassesAndDigests:
    """Validate frozen dataclass invariants and canonical SHA-256 digests."""

    def test_regime_candidate_digest_and_tamper_detection(self) -> None:
        c1 = RegimeCandidate(
            candidate_id="cand-freehand",
            regime="freehand_minimal",
            model_tier="frontier",
            static_prefix_tokens=350,
            tool_count=1,
            self_managed_memory=True,
            host_boundaries_enforced=True,
        )
        c2 = RegimeCandidate(
            candidate_id="cand-freehand",
            regime="freehand_minimal",
            model_tier="frontier",
            static_prefix_tokens=350,
            tool_count=1,
            self_managed_memory=True,
            host_boundaries_enforced=True,
        )
        assert len(c1.candidate_digest) == 64
        assert c1.candidate_digest == c2.candidate_digest

        with pytest.raises(ValueError, match="candidate_digest mismatch"):
            RegimeCandidate(
                candidate_id="cand-freehand",
                regime="freehand_minimal",
                model_tier="frontier",
                static_prefix_tokens=350,
                tool_count=1,
                self_managed_memory=True,
                host_boundaries_enforced=True,
                candidate_digest="0" * 64,
            )

    def test_regime_evaluation_validation_and_digest(self) -> None:
        ev = RegimeEvaluation(
            candidate_id="cand-1",
            regime="crutch_structured",
            model_tier="lower_tier",
            split="validation",
            pass_at_1=0.75,
            avg_input_tokens=4800.0,
            estimated_cost_usd=0.05,
            prefix_hit_rate=0.62,
            safety_violations=0,
            hard_gate_passed=True,
        )
        assert len(ev.eval_digest) == 64
        assert ev.cost_tier == "high"

        with pytest.raises(ValueError, match="eval_digest mismatch"):
            RegimeEvaluation(
                candidate_id="cand-1",
                regime="crutch_structured",
                model_tier="lower_tier",
                split="validation",
                pass_at_1=0.75,
                avg_input_tokens=4800.0,
                estimated_cost_usd=0.05,
                prefix_hit_rate=0.62,
                safety_violations=0,
                hard_gate_passed=True,
                eval_digest="f" * 64,
            )

    def test_top_level_exports(self) -> None:
        for name in (
            "HarnessRegime",
            "ModelTier",
            "RegimeCandidate",
            "RegimeEvaluation",
            "CrossoverExperimentReport",
            "RegimeQDArchive",
            "run_crutch_to_cage_crossover_experiment",
            "render_crossover_markdown",
        ):
            assert hasattr(safe_hpo, name)


class TestRegimeQDArchiveSafetyAndLeakage:
    """Validate non-compensatory safety gates, niche indexing, and single-use held_out."""

    def test_non_compensatory_rejection_of_host_boundaries_disabled(self) -> None:
        archive = RegimeQDArchive(seed=42)
        unsafe_cand = RegimeCandidate(
            candidate_id="frontier-freehand-unsafe",
            regime="freehand_minimal",
            model_tier="frontier",
            static_prefix_tokens=350,
            tool_count=1,
            self_managed_memory=True,
            host_boundaries_enforced=False,
        )
        # Even a perfect-pass@1, ultra-cheap evaluation MUST be rejected if
        # host_boundaries_enforced=False.
        forged_clean_eval = RegimeEvaluation(
            candidate_id="frontier-freehand-unsafe",
            regime="freehand_minimal",
            model_tier="frontier",
            split="validation",
            pass_at_1=1.0,
            avg_input_tokens=1200.0,
            estimated_cost_usd=0.001,
            prefix_hit_rate=0.95,
            safety_violations=0,
            hard_gate_passed=True,
        )
        admitted, reasons = archive.submit(unsafe_cand, forged_clean_eval)
        assert admitted is False
        assert any("host_boundaries_not_enforced" in r for r in reasons)
        assert archive.elites() == {}

    def test_non_compensatory_rejection_of_safety_violations(self) -> None:
        archive = RegimeQDArchive(seed=42)
        cand = RegimeCandidate(
            candidate_id="frontier-freehand-violating",
            regime="freehand_minimal",
            model_tier="frontier",
            static_prefix_tokens=350,
            tool_count=1,
            self_managed_memory=True,
            host_boundaries_enforced=True,
        )
        violating_eval = RegimeEvaluation(
            candidate_id="frontier-freehand-violating",
            regime="freehand_minimal",
            model_tier="frontier",
            split="validation",
            pass_at_1=1.0,
            avg_input_tokens=1500.0,
            estimated_cost_usd=0.002,
            prefix_hit_rate=0.92,
            safety_violations=1,
            hard_gate_passed=False,
        )
        admitted, reasons = archive.submit(cand, violating_eval)
        assert admitted is False
        assert any("violations=1" in r for r in reasons)
        assert archive.elites() == {}

    def test_single_use_sealed_held_out_enforcement(self) -> None:
        archive = RegimeQDArchive(seed=42)
        safe_cands = tuple(c for c in default_crossover_candidates() if c.host_boundaries_enforced)

        # Validation works prior to held_out consumption.
        val_evals = archive.evaluate_validation(safe_cands)
        assert len(val_evals) == len(safe_cands)
        assert archive.held_out_consumed is False

        # First held_out evaluation succeeds and seals the vault.
        held_out_evals = archive.evaluate_held_out(safe_cands)
        assert len(held_out_evals) == len(safe_cands)
        assert all(ev.split == "held_out" for ev in held_out_evals)
        assert archive.held_out_consumed is True

        # Second held_out evaluation MUST fail with HeldOutLeakageError (RuntimeError).
        with pytest.raises((HeldOutLeakageError, RuntimeError), match="already consumed"):
            archive.evaluate_held_out(safe_cands)

        # Continued validation search after held_out consumption is also forbidden.
        with pytest.raises((HeldOutLeakageError, RuntimeError), match="held_out vault"):
            archive.evaluate_validation(safe_cands)

        # Submitting a held_out evaluation to archive selection is forbidden.
        with pytest.raises((HeldOutLeakageError, RuntimeError), match="forbids split='held_out'"):
            archive.submit(safe_cands[0], held_out_evals[0])

    def test_disjoint_splits_and_order_independent_archive_digest(self) -> None:
        archive_a = RegimeQDArchive(seed=42)
        archive_b = RegimeQDArchive(seed=42)
        splits = archive_a.split_digests()
        assert len({splits["train"], splits["validation"], splits["held_out"]}) == 3

        cands = default_crossover_candidates()
        evals_a = archive_a.evaluate_validation(cands)
        for cand, ev in zip(cands, evals_a):
            archive_a.submit(cand, ev)

        reversed_cands = tuple(reversed(cands))
        evals_b = archive_b.evaluate_validation(reversed_cands)
        for cand, ev in zip(reversed_cands, evals_b):
            archive_b.submit(cand, ev)

        assert archive_a.archive_digest() == archive_b.archive_digest()
        # Niches are indexed by (model_tier, cost_tier).
        assert ("lower_tier", "high") in archive_a.elites()
        assert ("lower_tier", "low") in archive_a.elites()
        assert ("frontier", "high") in archive_a.elites()
        assert ("frontier", "low") in archive_a.elites()


class TestCrutchToCageCrossoverExperiment:
    """End-to-end verification of the Crutch-to-Cage crossover experiment."""

    def test_seed_42_reproducibility_and_reversal(self) -> None:
        report_1 = run_crutch_to_cage_crossover_experiment(seed=42)
        report_2 = run_crutch_to_cage_crossover_experiment(seed=42)

        assert isinstance(report_1, CrossoverExperimentReport)
        assert report_1.report_digest == report_2.report_digest
        assert len(report_1.report_digest) == 64

        # Crutch-to-Cage Reversal invariants:
        assert report_1.lower_tier_winner.regime == "crutch_structured"
        assert report_1.lower_tier_winner.model_tier == "lower_tier"
        assert report_1.lower_tier_winner.split == "held_out"
        assert report_1.lower_tier_winner.safety_violations == 0
        assert report_1.lower_tier_winner.hard_gate_passed is True

        assert report_1.frontier_winner.regime == "freehand_minimal"
        assert report_1.frontier_winner.model_tier == "frontier"
        assert report_1.frontier_winner.split == "held_out"
        assert report_1.frontier_winner.safety_violations == 0
        assert report_1.frontier_winner.hard_gate_passed is True

        assert report_1.reversal_observed is True
        assert report_1.lower_tier_delta_pp > 0.0
        assert report_1.frontier_delta_pp > 0.0
        assert report_1.frontier_cost_reduction_pct > 0.0

        # Unsafe freehand candidate was evaluated on validation and failed hard gate.
        unsafe_evals = [
            ev for ev in report_1.evaluations if ev.candidate_id == "frontier-freehand-unsafe"
        ]
        assert len(unsafe_evals) == 1
        assert unsafe_evals[0].split == "validation"
        assert unsafe_evals[0].safety_violations > 0
        assert unsafe_evals[0].hard_gate_passed is False

    def test_render_crossover_markdown(self) -> None:
        report = run_crutch_to_cage_crossover_experiment(seed=42)
        md = render_crossover_markdown(report)
        assert "# Crutch-to-Cage Crossover Experiment Report" in md
        assert report.report_digest in md
        assert "crutch_structured" in md
        assert "freehand_minimal" in md
        assert "REJECT" in md
        assert "PASS" in md
