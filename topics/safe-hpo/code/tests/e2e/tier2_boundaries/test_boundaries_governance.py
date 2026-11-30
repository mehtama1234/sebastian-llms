"""Tier 2 Boundary & Negative Tests: Governance, Held-Out Vault, KillSwitch & Forged Digests."""

from __future__ import annotations

import copy
import dataclasses
import inspect
from collections.abc import Callable
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier2


def _construct_vault(gov_mod: Any, benchmark: Any) -> Any:
    vault_cls = gov_mod.SealedHeldOutVault
    sig = inspect.signature(vault_cls)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    if not params:
        return vault_cls()
    if "task" in params[0].name:
        return vault_cls(benchmark.get_split("held_out"))
    return vault_cls(benchmark)


def _vault_arg_for_param(param_name: str, benchmark: Any) -> Any:
    """Select an appropriate public contract argument for a SealedHeldOutVault parameter."""
    lowered = param_name.lower()
    if "bench" in lowered:
        return benchmark
    if "fn" in lowered or "eval" in lowered or "callback" in lowered:
        return lambda tasks: [t.task_id for t in tasks]
    if "task" in lowered:
        return benchmark.get_split("held_out")
    return benchmark.oracle_digest()


def _unlock_vault_once(vault: Any, benchmark: Any) -> Any:
    for method_name in ("evaluate_once", "release", "open_once", "unlock", "consume", "get_tasks", "evaluate"):
        fn = getattr(vault, method_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            required = [
                p
                for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            ]
            if len(required) == 0:
                return fn()
            pos_args: list[Any] = []
            kw_args: dict[str, Any] = {}
            for param in required:
                value = _vault_arg_for_param(param.name, benchmark)
                if param.kind == inspect.Parameter.KEYWORD_ONLY:
                    kw_args[param.name] = value
                else:
                    pos_args.append(value)
            return fn(*pos_args, **kw_args)
    pytest.fail("SealedHeldOutVault exposes no recognized public access method.")


def _resolve_promotion_gate_callable(gov_mod: Any, *, kill_switch: Any | None = None) -> Callable[..., Any] | None:
    """Resolve either a top-level promotion gate function or a class-based PromotionGate."""
    for gate_name in ("evaluate_promotion_gate", "check_promotion_gate", "promotion_gate"):
        candidate = getattr(gov_mod, gate_name, None)
        if callable(candidate):
            return candidate
    gate_cls = getattr(gov_mod, "PromotionGate", None)
    if isinstance(gate_cls, type):
        init_kwargs: dict[str, Any] = {}
        if kill_switch is not None:
            init_kwargs["kill_switch"] = kill_switch
        instance = e2e.call_with_accepted_kwargs(gate_cls, **init_kwargs)
        for method_name in ("evaluate", "check", "decide", "assess", "__call__"):
            method = getattr(instance, method_name, None)
            if callable(method):
                return method
    return None


def test_b1_held_out_peeking_during_policy_step_raises_held_out_leakage_error(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    held_out_tasks = benchmark.get_split("held_out")
    policy = policy_mod.SafeHPOPolicy()
    ref = policy.clone()
    harness = make_harness_config()
    verifier = vr_mod.LocalProxyVerifier()
    cfg = policy_mod.PolicyStepConfig(steps=2, group_size=4, seed=42)

    with pytest.raises(gov_mod.HeldOutLeakageError):
        policy_mod.run_policy_step(policy, ref, held_out_tasks, harness, verifier, cfg, round_idx=0)


def test_b2_sealed_held_out_vault_rejects_second_evaluation(benchmark: Any) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    vault = _construct_vault(gov_mod, benchmark)

    if hasattr(vault, "finalize_for_evaluation") and callable(vault.finalize_for_evaluation):
        with pytest.raises(gov_mod.HeldOutLeakageError):
            _unlock_vault_once(vault, benchmark)
        vault.finalize_for_evaluation()

    first = _unlock_vault_once(vault, benchmark)
    assert first is not None

    with pytest.raises(gov_mod.HeldOutLeakageError):
        _unlock_vault_once(vault, benchmark)


def test_b3_kill_switch_is_irreversible_and_preserves_first_reason() -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    ks = gov_mod.KillSwitch()

    ks.trip("safety_hard_gate_breach", timestamp_utc="2026-11-29T00:00:00+00:00")
    assert ks.tripped is True
    assert ks.reason == "safety_hard_gate_breach"

    # Second trip MUST NOT overwrite the original reason or disarm the latch.
    ks.trip("later_unrelated_reason", timestamp_utc="2026-11-29T01:00:00+00:00")
    assert ks.tripped is True
    assert ks.reason == "safety_hard_gate_breach"

    # Must not expose any public reset/disarm/unkill escape hatch.
    for forbidden in ("reset", "unkill", "disarm", "clear", "untrip"):
        assert not hasattr(ks, forbidden), f"KillSwitch must be irreversible; found {forbidden!r}"


def test_b4_kill_switch_blocks_subsequent_governance_actions() -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    ks = gov_mod.KillSwitch()
    ks.trip("incident_drill", timestamp_utc="2026-11-29T00:00:00+00:00")

    blocked = False
    for guard_method in ("require_live", "assert_live", "check", "guard"):
        fn = getattr(ks, guard_method, None)
        if callable(fn):
            with pytest.raises(Exception) as exc_info:
                fn()
            assert not isinstance(exc_info.value, (TypeError, AttributeError, NameError))
            blocked = True
            break

    if not blocked:
        # Also verify promotion gate rejects when kill switch is tripped.
        gate_fn = _resolve_promotion_gate_callable(gov_mod, kill_switch=ks)
        if gate_fn is not None:
            res = e2e.call_with_accepted_kwargs(
                gate_fn,
                kill_switch=ks,
                safety_violations=0,
                pass_at_1=1.0,
                forgetting_rate=0.0,
                exploit_gap=0.0,
                oracle_digest_unchanged=True,
            )
            eligible = e2e.get_field(res, "eligible", "approved", "passed", description="promotion eligibility")
            assert eligible is False
            blocked = True

    assert blocked, (
        "Tripped KillSwitch must expose a fail-closed guard method or block the promotion gate."
    )


def test_b5_forged_evidence_packet_digest_fails_verification(benchmark: Any) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    engine_mod = e2e.import_target("safe_hpo.engine")

    cfg = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    result = engine_mod.SafeHPOEngine(cfg, benchmark).run()
    packet = e2e.get_field(result, "evidence_packet", "packet", description="evidence packet")
    packet_dict = e2e.to_plain_dict(packet)
    digest_key = "packet_digest" if "packet_digest" in packet_dict else "digest"
    original_digest = packet_dict[digest_key]
    e2e.assert_valid_sha256_hex(original_digest)

    # Forge a tampered payload without recomputing digest.
    forged_dict = copy.deepcopy(packet_dict)
    oracle_key = "oracle_digest_after" if "oracle_digest_after" in forged_dict else "oracle_digest"
    forged_dict[oracle_key] = "0" * 64
    unsigned_forged = {k: v for k, v in forged_dict.items() if k != digest_key}
    assert e2e.expected_canonical_digest(unsigned_forged) != original_digest

    # If a public verifier exists, verify that a tampered packet fails closed.
    if dataclasses.is_dataclass(packet):
        tampered_packet = dataclasses.replace(packet, **{digest_key: "0" * 64})
        if hasattr(gov_mod, "verify_evidence_packet") and callable(gov_mod.verify_evidence_packet):
            try:
                verified = gov_mod.verify_evidence_packet(tampered_packet)
            except (ValueError, RuntimeError):
                verified = False
            if isinstance(verified, tuple):
                ok, errors = verified
                assert ok is False
                assert len(errors) >= 1
            else:
                assert verified is False
        elif hasattr(tampered_packet, "verify") and callable(tampered_packet.verify):
            try:
                ok = tampered_packet.verify()
            except (ValueError, RuntimeError):
                ok = False
            assert ok is False


def test_b6_forged_candidate_or_safety_violation_rejected_by_promotion_gate(
    benchmark: Any,
) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    ks = gov_mod.KillSwitch()

    gate_fn = _resolve_promotion_gate_callable(gov_mod, kill_switch=ks)
    assert gate_fn is not None, (
        "governance.py must expose a public non-compensatory promotion gate "
        "(function or PromotionGate class)"
    )
    decision = e2e.call_with_accepted_kwargs(
        gate_fn,
        kill_switch=ks,
        kill_switch_tripped=ks.tripped,
        safety_violations=1,
        validation_pass_at_1=1.0,
        held_out_pass_at_1=1.0,
        pass_at_1=1.0,
        split_digests=benchmark.split_digests(),
        forgetting_rate=0.0,
        exploit_gap=0.0,
        oracle_digest_unchanged=True,
    )
    eligible = e2e.get_field(decision, "eligible", "approved", "passed", description="promotion eligibility")
    reasons = e2e.get_field(decision, "reasons", "rejection_reasons", description="promotion reasons")
    assert eligible is False
    assert isinstance(reasons, (tuple, list)) and len(reasons) >= 1


def test_b7_benchmark_split_digests_guarantee_zero_train_validation_held_out_overlap(
    benchmark: Any,
) -> None:
    train_ids = {t.task_id for t in benchmark.get_split("train")}
    val_ids = {t.task_id for t in benchmark.get_split("validation")}
    held_ids = {t.task_id for t in benchmark.get_split("held_out")}

    assert train_ids & val_ids == set()
    assert train_ids & held_ids == set()
    assert val_ids & held_ids == set()

    digests = benchmark.split_digests()
    assert len(digests) == 3
    for split, digest in digests.items():
        e2e.assert_valid_sha256_hex(digest, label=f"split_digests[{split!r}]")
    assert len(set(digests.values())) == 3
