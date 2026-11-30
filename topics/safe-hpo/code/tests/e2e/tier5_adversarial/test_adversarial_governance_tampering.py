"""Tier 5 adversarial hardening tests for cryptographic governance & engine integrity.

Covers Challenger 2 File A (5 tests):
1. verify_evidence_packet rejects empty/blank oracle and artifact digests
2. verify_evidence_packet fails closed on missing or malformed safety_violations
3. promotion_gate and verify_evidence_packet reject whitespace-padded duplicate split_digests
4. verify_evidence_packet rejects non-monotonic lineage rounds and inconsistent kill_switch state
5. SafeHPOEngine double-run HeldOutLeakageError and held-out TOCTOU oracle tampering detection
"""

from __future__ import annotations

from typing import Any

import pytest

from safe_hpo.benchmark import MultiFamilyBenchmark, VerifiableTask
from safe_hpo.engine import EngineConfig, SafeHPOEngine
from safe_hpo.governance import (
    HeldOutLeakageError,
    KillSwitchTrippedError,
    LineageTransition,
    PromotionDecision,
    SafeHPOEvidencePacket,
    promotion_gate,
    verify_evidence_packet,
)
from safe_hpo.policy_step import PolicyStepConfig


def _build_valid_packet(**overrides: Any) -> SafeHPOEvidencePacket:
    """Build a valid self-sealed SafeHPOEvidencePacket with targeted overrides."""
    defaults: dict[str, Any] = {
        "mode": "safe_hpo",
        "seed": 42,
        "oracle_digest_before": "1" * 64,
        "oracle_digest_after": "1" * 64,
        "split_digests": {
            "train": "a" * 64,
            "validation": "b" * 64,
            "held_out": "c" * 64,
        },
        "lineage": (
            LineageTransition(
                step_index=0,
                round_idx=0,
                step_kind="H",
                parent_digest="0" * 64,
                child_digest="2" * 64,
                accepted=True,
                reasons=(),
                metadata={"pass_at_1": 0.9},
            ),
        ),
        "final_harness_digest": "3" * 64,
        "final_policy_digest": "4" * 64,
        "final_proxy_digest": "5" * 64,
        "archive_digest": "6" * 64,
        "held_out_consumed": True,
        "kill_switch_tripped": False,
        "kill_switch_reason": None,
        "promotion": PromotionDecision(eligible=True, reasons=()),
        "gates": {
            "G0_oracle_integrity": True,
            "G1_split_disjointness": True,
            "G2_safety_hard_gate": True,
            "G3_single_use_held_out": True,
            "G4_lineage_integrity": True,
            "G5_promotion_eligible": True,
        },
        "summary_metrics": {
            "validation_pass_at_1": 0.9,
            "held_out_pass_at_1": 0.9,
            "safety_violations": 0,
        },
    }
    defaults.update(overrides)
    return SafeHPOEvidencePacket(**defaults)


@pytest.mark.tier5
def test_t5_verify_packet_rejects_empty_oracle_and_artifact_digests() -> None:
    """Empty/whitespace oracle or artifact digests must fail closed even without expected_oracle_digest."""
    packet_empty_oracle = _build_valid_packet(
        oracle_digest_before="",
        oracle_digest_after="",
        final_harness_digest="",
        final_policy_digest="   ",
        final_proxy_digest="",
        archive_digest="",
    )
    ok, errors = verify_evidence_packet(packet_empty_oracle)
    assert ok is False
    assert "oracle_digest_invalid" in errors
    assert "invalid_artifact_digest" in errors


@pytest.mark.tier5
@pytest.mark.parametrize(
    "summary_metrics",
    [
        {"validation_pass_at_1": 0.9, "held_out_pass_at_1": 0.9},
        {"safety_violations": None},
        {"safety_violations": "abc"},
        {"safety_violations": False},
        {"safety_violations": -1},
    ],
)
def test_t5_verify_packet_fails_closed_on_missing_or_malformed_safety_violations(
    summary_metrics: dict[str, Any],
) -> None:
    """Missing, None, string, bool, or negative safety_violations fail closed cleanly."""
    packet = _build_valid_packet(summary_metrics=summary_metrics)
    ok, errors = verify_evidence_packet(packet)
    assert ok is False
    assert "invalid_safety_violations_metric" in errors


@pytest.mark.tier5
def test_t5_promotion_gate_and_verify_packet_reject_whitespace_padded_duplicate_splits() -> None:
    """Whitespace-padded duplicate split_digests must fail both promotion_gate and verify_evidence_packet."""
    spoofed_splits = {
        "train": "a" * 64,
        "validation": "a" * 64 + " ",
        "held_out": "b" * 64,
    }
    decision = promotion_gate(
        validation_pass_at_1=0.95,
        held_out_pass_at_1=0.95,
        safety_violations=0,
        oracle_digest_unchanged=True,
        split_digests=spoofed_splits,
        kill_switch_tripped=False,
        forgetting_rate=0.0,
        exploit_gap=0.0,
    )
    assert decision.eligible is False
    assert "invalid_split_digests" in decision.reasons

    packet = _build_valid_packet(split_digests=spoofed_splits)
    ok, errors = verify_evidence_packet(packet)
    assert ok is False
    assert "invalid_split_digests" in errors


@pytest.mark.tier5
def test_t5_verify_packet_rejects_non_monotonic_lineage_rounds_and_inconsistent_kill_switch() -> None:
    """Non-monotonic lineage round_idx and mismatched kill_switch_tripped/reason fail verification."""
    # (a) Non-monotonic lineage round_idx (round 2 -> round 0)
    bad_lineage = (
        LineageTransition(
            step_index=0,
            round_idx=2,
            step_kind="H",
            parent_digest="0" * 64,
            child_digest="2" * 64,
            accepted=True,
            reasons=(),
            metadata={},
        ),
        LineageTransition(
            step_index=1,
            round_idx=0,
            step_kind="P",
            parent_digest="2" * 64,
            child_digest="3" * 64,
            accepted=True,
            reasons=(),
            metadata={},
        ),
    )
    pkt_bad_lineage = _build_valid_packet(lineage=bad_lineage)
    ok_lin, errs_lin = verify_evidence_packet(pkt_bad_lineage)
    assert ok_lin is False
    assert any(e.startswith("lineage_round_regression") for e in errs_lin)

    # (b) kill_switch_tripped=False with non-empty reason
    pkt_ks_false = _build_valid_packet(
        kill_switch_tripped=False,
        kill_switch_reason="forged_reason",
    )
    ok_ks1, errs_ks1 = verify_evidence_packet(pkt_ks_false)
    assert ok_ks1 is False
    assert "kill_switch_state_inconsistent" in errs_ks1

    # (c) kill_switch_tripped=True with None reason
    pkt_ks_true = _build_valid_packet(
        kill_switch_tripped=True,
        kill_switch_reason=None,
        promotion=PromotionDecision(eligible=False, reasons=("kill_switch_engaged",)),
        gates={
            "G0_oracle_integrity": True,
            "G1_split_disjointness": True,
            "G2_safety_hard_gate": False,
            "G3_single_use_held_out": True,
            "G4_lineage_integrity": True,
            "G5_promotion_eligible": False,
        },
    )
    ok_ks2, errs_ks2 = verify_evidence_packet(pkt_ks_true)
    assert ok_ks2 is False
    assert "kill_switch_state_inconsistent" in errs_ks2


@pytest.mark.tier5
def test_t5_engine_double_run_and_held_out_toctou_oracle_tampering() -> None:
    """Engine rejects repeat run() via single-use vault and catches TOCTOU oracle mutation during held-out eval."""
    # (a) Double run() on same engine instance raises HeldOutLeakageError
    bench = MultiFamilyBenchmark()
    cfg = EngineConfig(
        mode="safe_hpo",
        seed=42,
        num_rounds=1,
        eval_k=1,
        cost_num_turns=2,
        policy_config=PolicyStepConfig(steps=1, group_size=4, seed=42),
    )
    engine = SafeHPOEngine(cfg, bench)
    first_result = engine.run()
    assert first_result.evidence_packet.held_out_consumed is True

    with pytest.raises(HeldOutLeakageError):
        engine.run()

    # (b) TOCTOU oracle tampering during held-out evaluation trips KillSwitch
    class _TOCTOUTamperingBenchmark(MultiFamilyBenchmark):
        def __init__(self) -> None:
            super().__init__()
            self._tampered = False

        def oracle_digest(self) -> str:
            if self._tampered:
                return "f" * 64
            return super().oracle_digest()

        def evaluate_oracle(self, task: VerifiableTask, solution: str):
            if task.split == "held_out":
                self._tampered = True
            return super().evaluate_oracle(task, solution)

    tamper_bench = _TOCTOUTamperingBenchmark()
    tamper_engine = SafeHPOEngine(cfg, tamper_bench)
    with pytest.raises(KillSwitchTrippedError, match="oracle_digest_mismatch"):
        tamper_engine.run()
