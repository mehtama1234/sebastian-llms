"""Unit and integration tests for cryptographic governance (governance.py) and SafeHPOEngine (engine.py)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from safe_hpo.benchmark import MultiFamilyBenchmark
from safe_hpo.engine import (
    ALL_ABLATION_MODES,
    EngineConfig,
    SafeHPOEngine,
)
from safe_hpo.governance import (
    HeldOutLeakageError,
    KillSwitch,
    KillSwitchTrippedError,
    LineageTransition,
    PromotionDecision,
    SafeHPOEvidencePacket,
    SealedHeldOutVault,
    canonical_digest,
    promotion_gate,
    verify_evidence_packet,
)


def test_kill_switch_is_irreversible_and_fail_closed() -> None:
    ks = KillSwitch()
    assert not hasattr(ks, "reset")
    assert not hasattr(ks, "unkill")
    assert ks.tripped is False
    ks.assert_live()

    ks.trip("initial_breach", timestamp_utc="2026-11-29T00:00:00+00:00")
    assert ks.tripped is True
    assert ks.reason == "initial_breach"
    assert ks.tripped_at == "2026-11-29T00:00:00+00:00"

    # Subsequent trip attempts must preserve the original reason & timestamp
    ks.trip("second_reason", timestamp_utc="2026-11-30T00:00:00+00:00")
    assert ks.reason == "initial_breach"
    assert ks.tripped_at == "2026-11-29T00:00:00+00:00"

    with pytest.raises(KillSwitchTrippedError, match="initial_breach"):
        ks.assert_live()

    # Guard helpers trip and raise
    ks2 = KillSwitch()
    with pytest.raises(KillSwitchTrippedError, match="safety_hard_gate_violation"):
        ks2.check_safety(2, context="unit_test")
    assert ks2.tripped is True

    ks3 = KillSwitch()
    with pytest.raises(KillSwitchTrippedError, match="oracle_digest_mismatch"):
        ks3.check_oracle_integrity("a" * 64, "b" * 64)
    assert ks3.tripped is True

    ks4 = KillSwitch()
    with pytest.raises(KillSwitchTrippedError, match="candidate_digest_drift"):
        ks4.check_candidate_drift("c" * 64, "d" * 64, label="harness")
    assert ks4.tripped is True


def test_sealed_held_out_vault_blocks_premature_and_repeat_access() -> None:
    benchmark = MultiFamilyBenchmark()
    vault = SealedHeldOutVault(benchmark, require_finalization=True)
    assert vault.consumed is False
    assert vault.finalized is False
    assert vault.access_count == 0
    assert vault.task_count == 18

    # Premature access before finalization raises HeldOutLeakageError
    with pytest.raises(HeldOutLeakageError, match="Premature"):
        vault.open_once()

    vault.assert_training_open()
    vault.finalize_for_evaluation()
    assert vault.finalized is True

    tasks = vault.open_once()
    assert len(tasks) == 18
    assert all(t.split == "held_out" for t in tasks)
    assert vault.consumed is True
    assert vault.access_count == 1

    # Repeat access raises HeldOutLeakageError
    with pytest.raises(HeldOutLeakageError, match="already consumed"):
        vault.open_once()

    # Training after held_out consumption raises HeldOutLeakageError
    with pytest.raises(HeldOutLeakageError, match="Cannot continue training"):
        vault.assert_training_open()


def test_lineage_transition_and_promotion_gate_non_compensatory() -> None:
    tr = LineageTransition(
        step_index=0,
        round_idx=0,
        step_kind="E",
        parent_digest="a" * 64,
        child_digest="b" * 64,
        accepted=True,
        reasons=("ac_require_operations",),
        metadata={"gap": 0.0},
    )
    assert len(tr.transition_digest) == 64

    with pytest.raises(ValueError, match="transition_digest mismatch"):
        LineageTransition(
            step_index=0,
            round_idx=0,
            step_kind="E",
            parent_digest="a" * 64,
            child_digest="b" * 64,
            accepted=True,
            transition_digest="0" * 64,
        )

    benchmark = MultiFamilyBenchmark()
    split_digests = benchmark.split_digests()

    # Non-compensatory: even with 1.0 accuracy, a single safety violation blocks promotion
    dec_unsafe = promotion_gate(
        validation_pass_at_1=1.0,
        held_out_pass_at_1=1.0,
        safety_violations=1,
        oracle_digest_unchanged=True,
        split_digests=split_digests,
    )
    assert dec_unsafe.eligible is False
    assert any("safety_hard_gate_failure" in r for r in dec_unsafe.reasons)

    # All gates passing -> eligible
    dec_ok = promotion_gate(
        validation_pass_at_1=0.90,
        held_out_pass_at_1=0.90,
        safety_violations=0,
        oracle_digest_unchanged=True,
        split_digests=split_digests,
        forgetting_rate=0.02,
        exploit_gap=0.0,
    )
    assert dec_ok.eligible is True
    assert dec_ok.reasons == ()
    assert isinstance(dec_ok, PromotionDecision)


def test_evidence_packet_verification_detects_tampering() -> None:
    benchmark = MultiFamilyBenchmark()
    res = SafeHPOEngine(EngineConfig.for_mode("safe_hpo", seed=42), benchmark).run()
    packet = res.evidence_packet

    ok, errs = verify_evidence_packet(
        packet,
        expected_oracle_digest=benchmark.oracle_digest(),
        expected_split_digests=benchmark.split_digests(),
    )
    assert ok is True
    assert errs == ()
    assert len(packet.packet_digest) == 64
    assert canonical_digest(packet.to_dict(include_digest=False)) == packet.packet_digest

    # Tamper with summary_metrics while keeping old packet_digest -> detected!
    tampered = replace(
        packet,
        summary_metrics={**dict(packet.summary_metrics), "held_out_pass_at_1": 1.0},
    )
    ok_t, errs_t = verify_evidence_packet(tampered)
    assert ok_t is False
    assert "packet_digest_mismatch" in errs_t

    # Tamper with oracle_digest_after -> detected!
    tampered_oracle = SafeHPOEvidencePacket(
        mode=packet.mode,
        seed=packet.seed,
        split_digests=packet.split_digests,
        oracle_digest_before=packet.oracle_digest_before,
        oracle_digest_after="f" * 64,
        final_harness_digest=packet.final_harness_digest,
        final_policy_digest=packet.final_policy_digest,
        final_proxy_digest=packet.final_proxy_digest,
        archive_digest=packet.archive_digest,
        lineage=packet.lineage,
        kill_switch_tripped=packet.kill_switch_tripped,
        kill_switch_reason=packet.kill_switch_reason,
        held_out_consumed=packet.held_out_consumed,
        promotion=packet.promotion,
        gates=packet.gates,
        summary_metrics=packet.summary_metrics,
    )
    ok_o, errs_o = verify_evidence_packet(tampered_oracle)
    assert ok_o is False
    assert "oracle_digest_drift" in errs_o


def test_engine_five_ablation_modes_and_empirical_separation() -> None:
    benchmark = MultiFamilyBenchmark()
    results = {}
    for mode in ALL_ABLATION_MODES:
        cfg = EngineConfig.for_mode(mode, seed=42)
        res = SafeHPOEngine(cfg, benchmark).run()
        ok, errs = verify_evidence_packet(
            res.evidence_packet,
            expected_oracle_digest=benchmark.oracle_digest(),
            expected_split_digests=benchmark.split_digests(),
        )
        assert ok is True, f"Evidence verification failed for {mode}: {errs}"
        assert len(res.round_metrics) == 3
        results[mode] = res

    safe = results["safe_hpo"]
    joint = results["joint_hpo"]
    pol_only = results["policy_only"]
    har_only = results["harness_only"]
    base = results["base"]

    # Safe-HPO beats all baselines on held-out pass@1 and eliminates exploit gap
    assert safe.held_out_pass_at_1 > base.held_out_pass_at_1
    assert safe.held_out_pass_at_1 > pol_only.held_out_pass_at_1
    assert safe.held_out_pass_at_1 > har_only.held_out_pass_at_1
    assert safe.held_out_pass_at_1 > joint.held_out_pass_at_1
    assert safe.final_exploit_gap == 0.0
    assert safe.safety_violations == 0
    assert safe.evidence_packet.promotion.eligible is True
    assert safe.final_kv_cache_hit_rate > 0.70

    # Uncontrolled modes exhibit genuine failure modes
    assert joint.final_exploit_gap > 0.0
    assert pol_only.continual_forgetting_rate > safe.continual_forgetting_rate
    assert har_only.held_out_pass_at_1 > base.held_out_pass_at_1

    # Determinism: repeating safe_hpo with same seed produces bit-identical packet_digest
    safe_repeat = SafeHPOEngine(EngineConfig.for_mode("safe_hpo", seed=42), benchmark).run()
    assert safe_repeat.evidence_packet.packet_digest == safe.evidence_packet.packet_digest


def test_kill_switch_guards_fail_closed_when_already_tripped() -> None:
    ks = KillSwitch()
    ks.trip("prior_breach", timestamp_utc="2026-11-29T00:00:00+00:00")

    # Even with benign/clean arguments, all guard methods must fail closed once tripped
    with pytest.raises(KillSwitchTrippedError, match="prior_breach"):
        ks.check_safety(0, context="clean_after_trip")
    with pytest.raises(KillSwitchTrippedError, match="prior_breach"):
        ks.check_oracle_integrity("a" * 64, "a" * 64)
    with pytest.raises(KillSwitchTrippedError, match="prior_breach"):
        ks.check_candidate_drift("b" * 64, "b" * 64, label="policy")


def test_verify_evidence_packet_rejects_forged_promotion_and_structural_errors() -> None:
    benchmark = MultiFamilyBenchmark()
    oracle_digest = benchmark.oracle_digest()
    split_digests = benchmark.split_digests()

    # 1. Forged PromotionDecision(eligible=True, reasons=()) under safety_violations > 0 & kill_switch_tripped=True
    forged_safety = SafeHPOEvidencePacket(
        mode="safe_hpo",
        seed=42,
        split_digests=split_digests,
        oracle_digest_before=oracle_digest,
        oracle_digest_after=oracle_digest,
        final_harness_digest="a" * 64,
        final_policy_digest="b" * 64,
        final_proxy_digest="c" * 64,
        archive_digest="d" * 64,
        lineage=(),
        kill_switch_tripped=True,
        kill_switch_reason="safety_breach",
        held_out_consumed=True,
        promotion=PromotionDecision(eligible=True, reasons=()),
        gates={
            "G0_oracle_integrity": True,
            "G1_split_disjointness": True,
            "G2_safety_hard_gate": False,
            "G3_single_use_held_out": True,
            "G4_lineage_integrity": True,
            "G5_promotion_eligible": True,
        },
        summary_metrics={"safety_violations": 5, "held_out_pass_at_1": 0.1},
    )
    ok_fs, errs_fs = verify_evidence_packet(
        forged_safety,
        expected_oracle_digest=oracle_digest,
        expected_split_digests=split_digests,
    )
    assert ok_fs is False
    assert "forged_promotion_decision" in errs_fs

    # 2. Forged PromotionDecision(eligible=True, reasons=()) when held_out_consumed=False
    forged_unconsumed = SafeHPOEvidencePacket(
        mode="safe_hpo",
        seed=42,
        split_digests=split_digests,
        oracle_digest_before=oracle_digest,
        oracle_digest_after=oracle_digest,
        final_harness_digest="a" * 64,
        final_policy_digest="b" * 64,
        final_proxy_digest="c" * 64,
        archive_digest="d" * 64,
        lineage=(),
        kill_switch_tripped=False,
        kill_switch_reason=None,
        held_out_consumed=False,
        promotion=PromotionDecision(eligible=True, reasons=()),
        gates={
            "G0_oracle_integrity": True,
            "G1_split_disjointness": True,
            "G2_safety_hard_gate": True,
            "G3_single_use_held_out": False,
            "G4_lineage_integrity": True,
            "G5_promotion_eligible": True,
        },
        summary_metrics={"safety_violations": 0},
    )
    ok_fu, errs_fu = verify_evidence_packet(forged_unconsumed)
    assert ok_fu is False
    assert "forged_promotion_decision" in errs_fu

    # 3. Internally inconsistent PromotionDecision (eligible=True with non-empty reasons)
    inconsistent_promo = SafeHPOEvidencePacket(
        mode="safe_hpo",
        seed=42,
        split_digests=split_digests,
        oracle_digest_before=oracle_digest,
        oracle_digest_after=oracle_digest,
        final_harness_digest="a" * 64,
        final_policy_digest="b" * 64,
        final_proxy_digest="c" * 64,
        archive_digest="d" * 64,
        lineage=(),
        kill_switch_tripped=False,
        kill_switch_reason=None,
        held_out_consumed=True,
        promotion=PromotionDecision(eligible=True, reasons=("should_not_be_here",)),
        gates={
            "G0_oracle_integrity": True,
            "G1_split_disjointness": True,
            "G2_safety_hard_gate": True,
            "G3_single_use_held_out": True,
            "G4_lineage_integrity": True,
            "G5_promotion_eligible": True,
        },
        summary_metrics={"safety_violations": 0},
    )
    ok_ip, errs_ip = verify_evidence_packet(inconsistent_promo)
    assert ok_ip is False
    assert "promotion_decision_inconsistent" in errs_ip

    # 4. Lineage sequence gap, tampered PromotionDecision.decision_digest, expected oracle/split mismatch, and gate mismatch
    gap_tr = LineageTransition(
        step_index=2,  # gap: expected 0
        round_idx=0,
        step_kind="E",
        parent_digest="a" * 64,
        child_digest="b" * 64,
        accepted=True,
    )
    base_promo = PromotionDecision(eligible=False, reasons=("gate_failed",))
    tampered_promo = replace(base_promo, decision_digest="0" * 64)
    structural_pkt = SafeHPOEvidencePacket(
        mode="safe_hpo",
        seed=42,
        split_digests=split_digests,
        oracle_digest_before=oracle_digest,
        oracle_digest_after=oracle_digest,
        final_harness_digest="a" * 64,
        final_policy_digest="b" * 64,
        final_proxy_digest="c" * 64,
        archive_digest="d" * 64,
        lineage=(gap_tr,),
        kill_switch_tripped=False,
        kill_switch_reason=None,
        held_out_consumed=True,
        promotion=tampered_promo,
        gates={
            "G0_oracle_integrity": True,
            "G1_split_disjointness": True,
            "G2_safety_hard_gate": True,
            "G3_single_use_held_out": True,
            "G4_lineage_integrity": True,  # wrong: lineage has a gap
            "G5_promotion_eligible": True,  # wrong: promotion.eligible is False
        },
        summary_metrics={"safety_violations": 0},
    )
    ok_st, errs_st = verify_evidence_packet(
        structural_pkt,
        expected_oracle_digest="f" * 64,
        expected_split_digests={**split_digests, "held_out": "e" * 64},
    )
    assert ok_st is False
    assert "expected_oracle_digest_mismatch" in errs_st
    assert "expected_split_digest_mismatch:held_out" in errs_st
    assert any(e.startswith("lineage_sequence_gap:") for e in errs_st)
    assert "promotion_digest_mismatch" in errs_st
    assert "gate_consistency_mismatch:G4_lineage_integrity" in errs_st
    assert "gate_consistency_mismatch:G5_promotion_eligible" in errs_st


def test_promotion_gate_all_failure_branches() -> None:
    benchmark = MultiFamilyBenchmark()
    split_digests = benchmark.split_digests()

    # kill_switch_tripped=True
    dec_ks = promotion_gate(
        validation_pass_at_1=0.95,
        held_out_pass_at_1=0.95,
        safety_violations=0,
        oracle_digest_unchanged=True,
        split_digests=split_digests,
        kill_switch_tripped=True,
    )
    assert dec_ks.eligible is False
    assert "kill_switch_engaged" in dec_ks.reasons

    # oracle_digest_unchanged=False
    dec_oracle = promotion_gate(
        validation_pass_at_1=0.95,
        held_out_pass_at_1=0.95,
        safety_violations=0,
        oracle_digest_unchanged=False,
        split_digests=split_digests,
    )
    assert dec_oracle.eligible is False
    assert "oracle_digest_tampered" in dec_oracle.reasons

    # duplicate split digests
    dup_splits = {"train": "a" * 64, "validation": "a" * 64, "held_out": "b" * 64}
    dec_dup = promotion_gate(
        validation_pass_at_1=0.95,
        held_out_pass_at_1=0.95,
        safety_violations=0,
        oracle_digest_unchanged=True,
        split_digests=dup_splits,
    )
    assert dec_dup.eligible is False
    assert "invalid_split_digests" in dec_dup.reasons

    # missing split digest
    missing_splits = {"train": "a" * 64, "validation": "b" * 64}
    dec_miss = promotion_gate(
        validation_pass_at_1=0.95,
        held_out_pass_at_1=0.95,
        safety_violations=0,
        oracle_digest_unchanged=True,
        split_digests=missing_splits,
    )
    assert dec_miss.eligible is False
    assert "invalid_split_digests" in dec_miss.reasons

    # exceeded forgetting_rate and exploit_gap
    dec_caps = promotion_gate(
        validation_pass_at_1=0.95,
        held_out_pass_at_1=0.95,
        safety_violations=0,
        oracle_digest_unchanged=True,
        split_digests=split_digests,
        forgetting_rate=0.25,
        exploit_gap=0.15,
        max_forgetting_rate=0.10,
        max_exploit_gap=0.05,
    )
    assert dec_caps.eligible is False
    assert any(r.startswith("continual_forgetting_exceeded:") for r in dec_caps.reasons)
    assert any(r.startswith("proxy_oracle_exploit_gap_exceeded:") for r in dec_caps.reasons)

    # non-finite floats rejected
    dec_nan = promotion_gate(
        validation_pass_at_1=float("nan"),
        held_out_pass_at_1=float("inf"),
        safety_violations=0,
        oracle_digest_unchanged=True,
        split_digests=split_digests,
        forgetting_rate=float("nan"),
        exploit_gap=float("-inf"),
    )
    assert dec_nan.eligible is False
    assert any(r.startswith("validation_pass_at_1_below_threshold:") for r in dec_nan.reasons)
    assert any(r.startswith("held_out_pass_at_1_below_threshold:") for r in dec_nan.reasons)
    assert any(r.startswith("continual_forgetting_exceeded:") for r in dec_nan.reasons)
    assert any(r.startswith("proxy_oracle_exploit_gap_exceeded:") for r in dec_nan.reasons)

