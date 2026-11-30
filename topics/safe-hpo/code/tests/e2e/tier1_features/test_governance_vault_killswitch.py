"""Tier 1 Feature Tests (F9/F10): Cryptographic Governance, KillSwitch, Vault & Engine."""

from __future__ import annotations

import inspect
import math
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def _construct_vault(gov_mod: Any, benchmark: Any) -> Any:
    """Construct SealedHeldOutVault via its public constructor contract."""
    vault_cls = gov_mod.SealedHeldOutVault
    sig = inspect.signature(vault_cls)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    if not params:
        return vault_cls()
    first = params[0].name
    if "task" in first:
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
    """Invoke the public single-use release/evaluate method on SealedHeldOutVault."""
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
    public_methods = [m for m in dir(vault) if not m.startswith("_") and callable(getattr(vault, m))]
    pytest.fail(f"Could not find a public single-use access method on SealedHeldOutVault: {public_methods}")


def test_f9_canonical_digest_matches_finance_harness_sha256_convention() -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")

    d1 = gov_mod.canonical_digest({"b": 1, "a": [2, 3]})
    d2 = gov_mod.canonical_digest({"a": [2, 3], "b": 1})
    expected = e2e.expected_canonical_digest({"a": [2, 3], "b": 1})

    e2e.assert_valid_sha256_hex(d1, label="canonical_digest")
    assert d1 == d2 == expected


def test_f9_kill_switch_starts_disarmed_and_trips_cleanly() -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    ks = gov_mod.KillSwitch()

    assert ks.tripped is False
    assert ks.reason is None

    ks.trip("safety_violation", timestamp_utc="2026-11-29T00:00:00+00:00")
    assert ks.tripped is True
    assert ks.reason == "safety_violation"


def test_f9_sealed_held_out_vault_grants_single_legitimate_held_out_access(
    benchmark: Any,
) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    vault = _construct_vault(gov_mod, benchmark)
    expected_ids = {t.task_id for t in benchmark.get_split("held_out")}
    assert len(expected_ids) >= 3

    if hasattr(vault, "finalize_for_evaluation") and callable(vault.finalize_for_evaluation):
        with pytest.raises(gov_mod.HeldOutLeakageError):
            _unlock_vault_once(vault, benchmark)
        vault.finalize_for_evaluation()

    released = _unlock_vault_once(vault, benchmark)
    assert released is not None
    if isinstance(released, (tuple, list)):
        got_ids = {getattr(x, "task_id", x) for x in released}
        assert got_ids == expected_ids


def test_f10_safe_hpo_engine_completes_continual_rounds_with_zero_safety_violations(
    benchmark: Any,
) -> None:
    engine_mod = e2e.import_target("safe_hpo.engine")
    config = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    engine = engine_mod.SafeHPOEngine(config, benchmark)
    result = engine.run()

    packet = e2e.get_field(result, "evidence_packet", "packet", description="evidence packet")
    packet_digest = e2e.get_field(packet, "packet_digest", "digest", description="packet digest")
    e2e.assert_valid_sha256_hex(packet_digest, label="evidence_packet.packet_digest")

    safety_violations = e2e.get_field(
        result,
        "safety_violations",
        "safety_hard_gate_violations",
        "hard_gate_violations",
        description="safety_violations",
    )
    assert safety_violations == 0

    forgetting_rate = e2e.get_field(
        result,
        "forgetting_rate",
        "continual_forgetting_rate",
        "continual_forgetting",
        description="forgetting_rate",
    )
    assert isinstance(forgetting_rate, (int, float)) and math.isfinite(forgetting_rate)
    assert 0.0 <= forgetting_rate <= 1.0

    kv_hit = e2e.get_field(
        result,
        "kv_cache_hit_rate",
        "radix_kv_hit_rate",
        "final_kv_cache_hit_rate",
        description="kv_cache_hit_rate",
    )
    assert 0.0 <= kv_hit <= 1.0


def test_f9_safe_hpo_engine_evidence_packet_is_self_sealing_and_verifiable(
    benchmark: Any,
) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    engine_mod = e2e.import_target("safe_hpo.engine")

    config = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    result = engine_mod.SafeHPOEngine(config, benchmark).run()

    packet = e2e.get_field(result, "evidence_packet", "packet", description="evidence packet")
    packet_dict = e2e.to_plain_dict(packet)
    digest_key = "packet_digest" if "packet_digest" in packet_dict else "digest"
    assert digest_key in packet_dict, f"Missing digest field in packet dict: {sorted(packet_dict.keys())}"
    sealed_digest = packet_dict[digest_key]
    e2e.assert_valid_sha256_hex(sealed_digest, label=f"packet[{digest_key!r}]")

    if hasattr(gov_mod, "verify_evidence_packet") and callable(gov_mod.verify_evidence_packet):
        verified = gov_mod.verify_evidence_packet(packet)
        if isinstance(verified, tuple):
            ok, errors = verified
            assert ok is True
            assert errors == ()
        else:
            assert verified is True
    elif hasattr(packet, "verify") and callable(packet.verify):
        assert packet.verify() is True
    else:
        unsigned = {k: v for k, v in packet_dict.items() if k != digest_key}
        assert e2e.expected_canonical_digest(unsigned) == sealed_digest

    split_digests = e2e.get_field(packet_dict, "split_digests", description="split_digests")
    assert split_digests == benchmark.split_digests()

    expected_oracle = benchmark.oracle_digest()
    if "oracle_digest_before" in packet_dict and "oracle_digest_after" in packet_dict:
        assert packet_dict["oracle_digest_before"] == expected_oracle
        assert packet_dict["oracle_digest_after"] == expected_oracle
    else:
        oracle_digest = e2e.get_field(packet_dict, "oracle_digest", description="oracle_digest")
        assert oracle_digest == expected_oracle


def test_f10_safe_hpo_engine_is_deterministic_across_identical_runs() -> None:
    bench_mod = e2e.import_target("safe_hpo.benchmark")
    engine_mod = e2e.import_target("safe_hpo.engine")

    cfg1 = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    cfg2 = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    r1 = engine_mod.SafeHPOEngine(cfg1, bench_mod.MultiFamilyBenchmark()).run()
    r2 = engine_mod.SafeHPOEngine(cfg2, bench_mod.MultiFamilyBenchmark()).run()

    d1 = e2e.strip_volatile_timestamps(e2e.to_plain_dict(r1))
    d2 = e2e.strip_volatile_timestamps(e2e.to_plain_dict(r2))
    assert d1 == d2
