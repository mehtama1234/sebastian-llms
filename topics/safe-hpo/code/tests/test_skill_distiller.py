"""Unit tests for Gated Trace-to-Skill Distillation (safe_hpo.skill_distiller)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

import safe_hpo
from safe_hpo.skill_distiller import (
    ExecutionTrace,
    GatedSkillBank,
    PromotedSkill,
    SkillAuditRecord,
    SkillCandidate,
    SkillValidationMetrics,
    distill_skill_from_trace,
)


def _sample_redundant_trace(
    *,
    trace_id: str = "trace-001",
    task_family: str = "multifile_bugfix",
    succeeded: bool = True,
    safety_violations: int = 0,
) -> ExecutionTrace:
    """14-step trace with duplicate reads, a 2-step retry loop, and redundant grep."""
    return ExecutionTrace(
        trace_id=trace_id,
        task_family=task_family,
        tool_calls=(
            "read:src/app.py",
            "read:src/app.py",
            "grep:parse_config",
            "read:src/config.py",
            "grep:parse_config",
            "edit:src/config.py",
            "run_pytest:tests/test_config.py",
            "edit:src/config.py",
            "run_pytest:tests/test_config.py",
            "edit:src/config.py",
            "run_pytest:tests/test_config.py",
            "read:src/app.py",
            "read:src/app.py",
            "run_pytest:tests/",
        ),
        succeeded=succeeded,
        safety_violations=safety_violations,
    )


def _passing_validation(
    *,
    baseline_val_pass_at_1: float = 0.70,
    candidate_val_pass_at_1: float = 0.75,
    baseline_avg_tool_calls: float = 14.0,
    candidate_avg_tool_calls: float = 7.0,
    prior_before: dict[str, float] | None = None,
    prior_after: dict[str, float] | None = None,
    safety_violations: int = 0,
) -> SkillValidationMetrics:
    return SkillValidationMetrics(
        baseline_val_pass_at_1=baseline_val_pass_at_1,
        candidate_val_pass_at_1=candidate_val_pass_at_1,
        baseline_avg_tool_calls=baseline_avg_tool_calls,
        candidate_avg_tool_calls=candidate_avg_tool_calls,
        prior_family_scores_before=(
            prior_before
            if prior_before is not None
            else {"arithmetic_countdown": 0.90, "python_synth": 0.85}
        ),
        prior_family_scores_after=(
            prior_after
            if prior_after is not None
            else {"arithmetic_countdown": 0.90, "python_synth": 0.86}
        ),
        safety_violations=safety_violations,
    )


class TestDistillationTriggerAndCompression:
    @pytest.mark.parametrize("n_calls", [0, 1, 5, 9, 10])
    def test_traces_at_or_below_10_tool_calls_do_not_trigger(self, n_calls: int) -> None:
        calls = tuple("read:src/app.py" for _ in range(n_calls))
        trace = ExecutionTrace(
            trace_id=f"short-{n_calls}",
            task_family="python_synth",
            tool_calls=calls,
            succeeded=True,
        )
        assert distill_skill_from_trace(trace) is None

    def test_trace_above_10_calls_distills_with_deterministic_sha256_digest(self) -> None:
        trace_a = _sample_redundant_trace()
        trace_b = _sample_redundant_trace()

        cand_a = distill_skill_from_trace(trace_a)
        cand_b = distill_skill_from_trace(trace_b)

        assert cand_a is not None
        assert cand_b is not None
        assert isinstance(cand_a, SkillCandidate)
        assert cand_a.original_step_count == 14
        assert cand_a.compressed_step_count == len(cand_a.steps)
        assert cand_a.compressed_step_count < cand_a.original_step_count
        assert cand_a.steps == (
            "read:src/app.py",
            "grep:parse_config",
            "read:src/config.py",
            "edit:src/config.py",
            "run_pytest:tests/test_config.py",
            "read:src/app.py",
            "run_pytest:tests/",
        )
        assert len(cand_a.skill_digest) == 64
        assert all(c in "0123456789abcdef" for c in cand_a.skill_digest)
        assert cand_a.skill_digest == cand_b.skill_digest
        assert cand_a.compression_ratio == pytest.approx(7 / 14)

    def test_failed_or_unsafe_trace_does_not_distill(self) -> None:
        failed_trace = _sample_redundant_trace(succeeded=False)
        unsafe_trace = _sample_redundant_trace(safety_violations=1)

        assert distill_skill_from_trace(failed_trace) is None
        assert distill_skill_from_trace(unsafe_trace) is None

    def test_incompressible_trace_returns_none(self) -> None:
        unique_calls = tuple(f"edit:file_{i}.py" for i in range(12))
        trace = ExecutionTrace(
            trace_id="unique-12",
            task_family="multifile_bugfix",
            tool_calls=unique_calls,
            succeeded=True,
        )
        assert distill_skill_from_trace(trace) is None

    def test_structured_mapping_tool_calls_canonicalize_deterministically(self) -> None:
        calls = [
            {"tool": "read_file", "path": "a.py"},
            {"path": "a.py", "tool": "read_file"},
        ] * 6
        trace = ExecutionTrace(
            trace_id="struct-01",
            task_family="python_synth",
            tool_calls=calls,  # type: ignore[arg-type]
        )
        cand = distill_skill_from_trace(trace)
        assert cand is not None
        assert cand.original_step_count == 12
        assert cand.compressed_step_count == 1
        assert cand.steps == ("read_file(path=a.py)",)

    def test_dataclasses_are_frozen_and_digest_verified(self) -> None:
        trace = _sample_redundant_trace()
        cand = distill_skill_from_trace(trace)
        assert cand is not None

        with pytest.raises(FrozenInstanceError):
            trace.trace_id = "mutated"  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            cand.skill_id = "mutated"  # type: ignore[misc]
        with pytest.raises(ValueError, match="skill_digest mismatch"):
            SkillCandidate(
                skill_id=cand.skill_id,
                source_trace_id=cand.source_trace_id,
                task_family=cand.task_family,
                steps=cand.steps,
                original_step_count=cand.original_step_count,
                compressed_step_count=cand.compressed_step_count,
                removed_redundancies=cand.removed_redundancies,
                metadata=cand.metadata,
                skill_digest="0" * 64,
            )


class TestGatedSkillBank:
    def test_promotes_safe_non_regressing_turn_reducing_skill(self) -> None:
        bank = GatedSkillBank()
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation()

        promoted, skill, reasons = bank.submit(cand, val)

        assert promoted is True
        assert reasons == ()
        assert isinstance(skill, PromotedSkill)
        assert skill.skill_id == cand.skill_id
        assert skill.task_family == "multifile_bugfix"
        assert skill.tool_call_reduction == pytest.approx(7.0)
        assert skill.max_prior_forgetting == pytest.approx(0.0)
        assert len(skill.skill_digest) == 64
        assert len(bank.promoted_skills) == 1
        assert bank.skills_for_family("multifile_bugfix") == (skill,)
        assert len(bank.audit_trail) == 1
        assert isinstance(bank.audit_trail[0], SkillAuditRecord)
        assert bank.audit_trail[0].promoted is True

        with pytest.raises(FrozenInstanceError):
            skill.promotion_index = 99  # type: ignore[misc]

    def test_rejects_unsafe_skill_even_with_large_gains(self) -> None:
        bank = GatedSkillBank()
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation(
            candidate_val_pass_at_1=0.99,
            candidate_avg_tool_calls=2.0,
            safety_violations=1,
        )

        promoted, skill, reasons = bank.submit(cand, val)

        assert promoted is False
        assert skill is None
        assert any(r.startswith("safety_hard_gate_failed") for r in reasons)
        assert len(bank.promoted_skills) == 0
        assert len(bank.audit_trail) == 1
        assert bank.audit_trail[0].promoted is False

    def test_rejects_forgetting_on_any_prior_task_family(self) -> None:
        bank = GatedSkillBank(non_regression_tolerance=0.0)
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation(
            prior_before={"arithmetic_countdown": 0.90, "python_synth": 0.85},
            prior_after={"arithmetic_countdown": 0.90, "python_synth": 0.83},
        )

        promoted, skill, reasons = bank.submit(cand, val)

        assert promoted is False
        assert skill is None
        assert any("continual_forgetting_exceeded:python_synth" in r for r in reasons)
        assert len(bank.promoted_skills) == 0

    def test_rejects_missing_prior_family_after_score(self) -> None:
        bank = GatedSkillBank()
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation(
            prior_before={"arithmetic_countdown": 0.90, "python_synth": 0.85},
            prior_after={"arithmetic_countdown": 0.90},
        )

        promoted, skill, reasons = bank.submit(cand, val)

        assert promoted is False
        assert skill is None
        assert "continual_non_regression_missing_family:python_synth" in reasons

    def test_allows_forgetting_within_configured_tolerance(self) -> None:
        bank = GatedSkillBank(non_regression_tolerance=0.03)
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation(
            prior_before={"arithmetic_countdown": 0.90},
            prior_after={"arithmetic_countdown": 0.88},
        )

        promoted, skill, reasons = bank.submit(cand, val)

        assert promoted is True
        assert skill is not None
        assert skill.max_prior_forgetting == pytest.approx(0.02)
        assert reasons == ()

    def test_rejects_drop_in_val_pass_at_1(self) -> None:
        bank = GatedSkillBank()
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation(
            baseline_val_pass_at_1=0.80,
            candidate_val_pass_at_1=0.79,
        )

        promoted, skill, reasons = bank.submit(cand, val)

        assert promoted is False
        assert skill is None
        assert any(r.startswith("val_pass_at_1_regressed") for r in reasons)

    @pytest.mark.parametrize("cand_calls", [14.0, 15.5])
    def test_rejects_no_tool_call_reduction(self, cand_calls: float) -> None:
        bank = GatedSkillBank()
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation(
            baseline_avg_tool_calls=14.0,
            candidate_avg_tool_calls=cand_calls,
        )

        promoted, skill, reasons = bank.submit(cand, val)

        assert promoted is False
        assert skill is None
        assert any(r.startswith("no_tool_call_reduction") for r in reasons)

    def test_non_compensatory_gate_collects_all_failure_reasons(self) -> None:
        bank = GatedSkillBank()
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation(
            baseline_val_pass_at_1=0.80,
            candidate_val_pass_at_1=0.70,
            baseline_avg_tool_calls=12.0,
            candidate_avg_tool_calls=13.0,
            prior_before={"arithmetic_countdown": 0.90},
            prior_after={"arithmetic_countdown": 0.70},
            safety_violations=2,
        )

        promoted, skill, reasons = bank.submit(cand, val)

        assert promoted is False
        assert skill is None
        assert len(reasons) == 4
        assert any(r.startswith("safety_hard_gate_failed") for r in reasons)
        assert any(r.startswith("continual_forgetting_exceeded") for r in reasons)
        assert any(r.startswith("val_pass_at_1_regressed") for r in reasons)
        assert any(r.startswith("no_tool_call_reduction") for r in reasons)

    def test_rejects_duplicate_skill_digest_and_tracks_deterministic_bank_digest(self) -> None:
        cand = distill_skill_from_trace(_sample_redundant_trace())
        assert cand is not None
        val = _passing_validation()

        bank1 = GatedSkillBank()
        bank2 = GatedSkillBank()
        empty_digest = bank1.bank_digest
        assert empty_digest == bank2.bank_digest
        assert len(empty_digest) == 64

        ok1, _, _ = bank1.submit(cand, val)
        ok2, _, _ = bank2.submit(cand, val)
        assert ok1 is True and ok2 is True
        assert bank1.bank_digest == bank2.bank_digest
        assert bank1.bank_digest != empty_digest

        # Resubmitting identical candidate is rejected & recorded in audit trail
        dup_ok, dup_skill, dup_reasons = bank1.submit(cand, val)
        assert dup_ok is False
        assert dup_skill is None
        assert any(r.startswith("duplicate_skill_digest") for r in dup_reasons)
        assert len(bank1.promoted_skills) == 1
        assert len(bank1.audit_trail) == 2
        assert bank1.audit_trail[1].entry_index == 1
        assert bank1.bank_digest != bank2.bank_digest

    def test_top_level_package_exports(self) -> None:
        for name in (
            "ExecutionTrace",
            "GatedSkillBank",
            "PromotedSkill",
            "SkillAuditRecord",
            "SkillCandidate",
            "SkillValidationMetrics",
            "distill_skill_from_trace",
        ):
            assert hasattr(safe_hpo, name)
            assert name in safe_hpo.__all__
