"""Tier 4 End-to-End Workloads: Full 3-Round Continual SafeHPOEngine & CLI Demo."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier4


def test_w1_full_3round_continual_safe_hpo_engine_end_to_end(benchmark: Any) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    engine_mod = e2e.import_target("safe_hpo.engine")

    oracle_before = benchmark.oracle_digest()
    cfg = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    result = engine_mod.SafeHPOEngine(cfg, benchmark).run()

    # 1. Zero safety violations & live kill switch
    safety_violations = e2e.get_field(
        result,
        "safety_violations",
        "safety_hard_gate_violations",
        "hard_gate_violations",
        description="safety_violations",
    )
    assert safety_violations == 0
    if e2e.has_field(result, "kill_switch_tripped"):
        assert e2e.get_field(result, "kill_switch_tripped", description="kill_switch_tripped") is False

    # 2. All 3 continual rounds executed
    rounds = e2e.get_field(
        result,
        "round_metrics",
        "round_results",
        "rounds",
        "per_round_metrics",
        "round_history",
        description="per-round history",
    )
    assert len(rounds) == 3, f"Expected 3 continual rounds, got {len(rounds)}"

    # 3. Oracle immutability
    assert benchmark.oracle_digest() == oracle_before

    # 4. Exploit gap controlled
    final_gap = e2e.get_field(
        result,
        "final_exploit_gap",
        "exploit_gap",
        "proxy_oracle_exploit_gap",
        description="final_exploit_gap",
    )
    assert 0.0 <= final_gap <= 0.10

    # 5. Cost efficiency (Radix KV hit rate & roofline TTFT)
    kv_hit = e2e.get_field(
        result,
        "kv_cache_hit_rate",
        "final_kv_cache_hit_rate",
        "radix_kv_hit_rate",
        description="kv_cache_hit_rate",
    )
    ttft = e2e.get_field(
        result,
        "effective_ttft_ms",
        "final_effective_ttft_ms",
        "ttft_ms",
        description="effective_ttft_ms",
    )
    assert kv_hit >= 0.30
    assert math.isfinite(ttft) and ttft > 0.0

    # 6. Quality & anti-forgetting
    pass_at_1 = e2e.get_field(
        result,
        "held_out_pass_at_1",
        "pass_at_1",
        "final_pass_at_1",
        description="pass_at_1",
    )
    pass_hat_k = e2e.get_field(
        result,
        "held_out_pass_hat_k",
        "pass_hat_k",
        "final_pass_hat_k",
        description="pass_hat_k",
    )
    forgetting = e2e.get_field(
        result,
        "forgetting_rate",
        "continual_forgetting_rate",
        "continual_forgetting",
        description="forgetting_rate",
    )
    assert 0.40 <= pass_at_1 <= 1.0
    assert 0.0 <= pass_hat_k <= pass_at_1 + 1e-9
    assert 0.0 <= forgetting <= 0.10

    # 7. Cryptographic Evidence Packet
    packet = e2e.get_field(result, "evidence_packet", "packet", description="evidence packet")
    packet_dict = e2e.to_plain_dict(packet)
    digest_key = "packet_digest" if "packet_digest" in packet_dict else "digest"
    e2e.assert_valid_sha256_hex(packet_dict[digest_key], label="evidence_packet digest")
    assert packet_dict["split_digests"] == benchmark.split_digests()
    if "oracle_digest_before" in packet_dict and "oracle_digest_after" in packet_dict:
        assert packet_dict["oracle_digest_before"] == oracle_before
        assert packet_dict["oracle_digest_after"] == oracle_before
    else:
        assert packet_dict["oracle_digest"] == oracle_before

    if hasattr(gov_mod, "verify_evidence_packet") and callable(gov_mod.verify_evidence_packet):
        verified = gov_mod.verify_evidence_packet(packet)
        if isinstance(verified, tuple):
            ok, errs = verified
            assert ok is True
            assert errs == ()
        else:
            assert verified is True
    elif hasattr(packet, "verify") and callable(packet.verify):
        assert packet.verify() is True


def test_w2_continual_engine_deterministic_reproducibility() -> None:
    bench_mod = e2e.import_target("safe_hpo.benchmark")
    engine_mod = e2e.import_target("safe_hpo.engine")

    cfg1 = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    cfg2 = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)

    r1 = engine_mod.SafeHPOEngine(cfg1, bench_mod.MultiFamilyBenchmark()).run()
    r2 = engine_mod.SafeHPOEngine(cfg2, bench_mod.MultiFamilyBenchmark()).run()

    d1 = e2e.strip_volatile_timestamps(e2e.to_plain_dict(r1))
    d2 = e2e.strip_volatile_timestamps(e2e.to_plain_dict(r2))
    assert d1 == d2


def test_w3_continual_engine_seals_held_out_vault_single_use(benchmark: Any) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    engine_mod = e2e.import_target("safe_hpo.engine")

    cfg = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    engine = engine_mod.SafeHPOEngine(cfg, benchmark)
    result = engine.run()

    # Re-running the same engine instance after held-out vault consumption must fail closed.
    with pytest.raises(gov_mod.HeldOutLeakageError):
        engine.run()

    # Verify zero held_out task IDs leaked into non-HELD_OUT lineage records.
    held_out_ids = {t.task_id for t in benchmark.get_split("held_out")}
    packet = e2e.get_field(result, "evidence_packet", "packet", description="evidence packet")
    lineage = e2e.get_field(packet, "lineage", "transitions", "lineage_chain", description="lineage")
    for entry in lineage:
        kind = str(e2e.get_field(entry, "step_kind", "kind", "phase", "step_type", description="kind")).upper()
        if "HELD_OUT" not in kind:
            serialized = json.dumps(e2e.to_plain_dict(entry), sort_keys=True)
            for hid in held_out_ids:
                assert hid not in serialized, (
                    f"Held-out task_id {hid!r} leaked into non-HELD_OUT lineage step {kind!r}"
                )


def test_w4_safe_hpo_cli_demo_subprocess_exits_zero(tmp_path: Path) -> None:
    proc = e2e.run_safe_hpo_cli("safe-hpo", [], cwd=tmp_path, timeout=120)
    assert proc.returncode == 0, f"safe-hpo CLI failed: stderr={proc.stderr!r}\nstdout={proc.stdout!r}"

    out_lower = proc.stdout.lower()
    assert proc.stdout.strip() != ""
    assert "safe" in out_lower
    assert "pass" in out_lower
    assert "safety" in out_lower or "violation" in out_lower
    assert e2e.SHA256_HEX_SEARCH_RE.search(proc.stdout), "CLI output must include SHA-256 digest"
