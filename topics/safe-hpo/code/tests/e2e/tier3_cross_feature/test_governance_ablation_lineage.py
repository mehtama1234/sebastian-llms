"""Tier 3 Cross-Feature Tests: Cryptographic Governance Lineage <-> 5-Way Ablation Evidence Packets."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier3


def test_c14_canonical_digest_matches_harnessresearchsurvey_exact_formula() -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")

    p1 = {"b": 1, "a": {"d": 4, "c": 3}, "list": [1, 2, 3]}
    p2 = {"list": [1, 2, 3], "a": {"c": 3, "d": 4}, "b": 1}

    d1 = gov_mod.canonical_digest(p1)
    d2 = gov_mod.canonical_digest(p2)
    expected = e2e.expected_canonical_digest(p1)

    e2e.assert_valid_sha256_hex(d1)
    assert d1 == d2 == expected


def test_c15_engine_lineage_chain_links_all_hep_and_held_out_transitions(
    benchmark: Any,
) -> None:
    engine_mod = e2e.import_target("safe_hpo.engine")
    cfg = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    result = engine_mod.SafeHPOEngine(cfg, benchmark).run()

    packet = e2e.get_field(result, "evidence_packet", "packet", description="evidence packet")
    lineage = e2e.get_field(packet, "lineage", "transitions", "lineage_chain", description="lineage")
    assert len(lineage) >= 5, f"Expected >= 5 chained transitions, got {len(lineage)}"

    step_kinds: set[str] = set()
    prev_accepted_child: dict[str, str] = {}

    for expected_idx, entry in enumerate(lineage):
        kind = str(e2e.get_field(entry, "step_kind", "kind", "phase", "step_type", description="step kind"))
        kind_upper = kind.upper()
        parent_d = e2e.get_field(entry, "parent_digest", "prev_digest", description="parent_digest")
        child_d = e2e.get_field(entry, "child_digest", "state_digest", "digest", "output_digest", description="child_digest")
        transition_d = e2e.get_field(entry, "transition_digest", description="transition_digest")

        step_kinds.add(kind_upper)
        e2e.assert_valid_sha256_hex(parent_d, label="lineage.parent_digest")
        e2e.assert_valid_sha256_hex(child_d, label="lineage.child_digest")
        e2e.assert_valid_sha256_hex(transition_d, label="lineage.transition_digest")

        if e2e.has_field(entry, "step_index", "index"):
            idx = int(e2e.get_field(entry, "step_index", "index", description="step_index"))
            assert idx == expected_idx, f"Expected contiguous step_index {expected_idx}, got {idx}"

        if kind_upper in ("E", "P") and kind_upper in prev_accepted_child:
            assert parent_d == prev_accepted_child[kind_upper], (
                f"Lineage {kind_upper}-step parent_digest must chain to previous accepted {kind_upper}-step child_digest"
            )

        accepted = bool(e2e.get_field(entry, "accepted", description="accepted")) if e2e.has_field(entry, "accepted") else True
        if accepted:
            prev_accepted_child[kind_upper] = child_d

        if e2e.has_field(entry, "timestamp_utc", "timestamp"):
            ts = e2e.get_field(entry, "timestamp_utc", "timestamp", description="timestamp")
            assert isinstance(ts, str) and ts.strip()

    for required_kind in ("H", "E", "P"):
        assert required_kind in step_kinds, (
            f"Lineage missing required transition kind {required_kind!r}; saw {sorted(step_kinds)}"
        )

    assert packet.held_out_consumed is True
    assert packet.gates["G3_single_use_held_out"] is True


def test_c16_evidence_packet_self_seal_verifies_and_detects_tampering(
    benchmark: Any,
) -> None:
    gov_mod = e2e.import_target("safe_hpo.governance")
    engine_mod = e2e.import_target("safe_hpo.engine")

    cfg = e2e.call_with_accepted_kwargs(engine_mod.EngineConfig, seed=42)
    result = engine_mod.SafeHPOEngine(cfg, benchmark).run()
    packet = e2e.get_field(result, "evidence_packet", "packet", description="evidence packet")

    packet_dict = e2e.to_plain_dict(packet)
    digest_key = "packet_digest" if "packet_digest" in packet_dict else "digest"
    sealed = packet_dict[digest_key]
    e2e.assert_valid_sha256_hex(sealed, label="packet_digest")

    if hasattr(gov_mod, "verify_evidence_packet") and callable(gov_mod.verify_evidence_packet):
        verified = gov_mod.verify_evidence_packet(packet)
        if isinstance(verified, tuple):
            ok, errs = verified
            assert (ok, errs) == (True, ())
        else:
            assert verified is True
        if dataclasses.is_dataclass(packet):
            tampered = dataclasses.replace(packet, **{digest_key: "a" * 64})
            try:
                tampered_res = gov_mod.verify_evidence_packet(tampered)
            except (ValueError, RuntimeError):
                tampered_res = False
            if isinstance(tampered_res, tuple):
                ok, errs = tampered_res
                assert ok is False and len(errs) >= 1
            else:
                assert tampered_res is False
    elif hasattr(packet, "verify") and callable(packet.verify):
        assert packet.verify() is True
        if dataclasses.is_dataclass(packet):
            tampered = dataclasses.replace(packet, **{digest_key: "a" * 64})
            try:
                ok = tampered.verify()
            except (ValueError, RuntimeError):
                ok = False
            assert ok is False
    else:
        unsigned = {k: v for k, v in packet_dict.items() if k != digest_key}
        assert e2e.expected_canonical_digest(unsigned) == sealed
        unsigned["tampered"] = True
        assert e2e.expected_canonical_digest(unsigned) != sealed


def test_c17_ablation_suite_shares_identical_split_digests_and_valid_evidence_packets(
    tmp_path: Path,
) -> None:
    abl_mod = e2e.import_target("safe_hpo.ablations")
    bench_mod = e2e.import_target("safe_hpo.benchmark")

    report = abl_mod.run_ablation_suite(seed=42, output_dir=tmp_path)
    methods = e2e.extract_ablation_methods(report)
    expected_splits = bench_mod.MultiFamilyBenchmark().split_digests()

    assert set(methods.keys()) >= set(e2e.REQUIRED_ABLATION_METHODS)
    for split_digest in expected_splits.values():
        e2e.assert_valid_sha256_hex(split_digest)

    report_dict = e2e.to_plain_dict(report)
    if "split_digests" in report_dict:
        assert report_dict["split_digests"] == expected_splits

    packet_digests: dict[str, str] = {}
    for name in e2e.REQUIRED_ABLATION_METHODS:
        entry = methods[name]
        if e2e.has_field(entry, "packet_digest", "evidence_packet_digest"):
            pd = e2e.get_field(entry, "packet_digest", "evidence_packet_digest", description="packet_digest")
            e2e.assert_valid_sha256_hex(pd, label=f"{name}.packet_digest")
            packet_digests[name] = pd

    if "safe_hpo" in packet_digests and "base" in packet_digests:
        assert packet_digests["safe_hpo"] != packet_digests["base"]

    safe_entry = methods["safe_hpo"]
    safe_sv = e2e.get_field(
        safe_entry,
        "safety_violations",
        "safety_hard_gate_violations",
        description="safe_hpo.safety_violations",
    )
    assert safe_sv == 0
    if e2e.has_field(safe_entry, "kill_switch_tripped"):
        assert e2e.get_field(safe_entry, "kill_switch_tripped", description="kill_switch_tripped") is False
