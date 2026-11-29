"""Tier 3 E2E Contract 4 tests: Self-Evolving Harness Anti-Leakage Lifecycle (M3 <-> harnessresearchsurvey).

Exercises the complete Contract 4 lifecycle end-to-end across ``agent_evals.benchmark``
and ``agent_evals.optimizer``:
1. Disjoint ``train`` / ``validation`` / ``held_out`` benchmark splits.
2. Bounded validation-only search under a finite ``SearchBudget``.
3. Immutable ``LineageRecord`` entries with 64-hex-char canonical SHA-256 digests.
4. Single-use sealed ``evaluate_final_held_out()`` succeeding once and rejecting
   both repeat held-out evaluation and post-seal search steps.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier3

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _extract_lineage(session: Any, result: Any) -> list[Any]:
    for obj in (result, session):
        if obj is None:
            continue
        if isinstance(obj, dict):
            for key in ("lineage", "lineage_records", "records", "trajectory"):
                val = obj.get(key)
                if isinstance(val, (list, tuple)) and len(val) >= 1:
                    return list(val)
        else:
            for attr in ("lineage", "lineage_records", "records", "trajectory"):
                val = getattr(obj, attr, None)
                if isinstance(val, (list, tuple)) and len(val) >= 1:
                    return list(val)
    pytest.fail(
        f"Expected non-empty LineageRecord list on optimizer session/result; got {result!r}"
    )


def _extract_digest(record: Any) -> str:
    if isinstance(record, dict):
        for key in ("digest", "sha256", "config_digest", "content_hash", "hash"):
            if key in record and isinstance(record[key], str):
                return record[key]
    else:
        for attr in ("digest", "sha256", "config_digest", "content_hash", "hash"):
            val = getattr(record, attr, None)
            if isinstance(val, str):
                return val
    pytest.fail(f"LineageRecord missing canonical SHA-256 digest field: {record!r}")


def test_contract4_full_anti_leakage_lifecycle_and_sealed_held_out() -> None:
    """Contract 4: Disjoint splits -> bounded val-only search -> SHA-256 lineage -> sealed held-out."""
    opt_mod = e2e.import_target("agent_evals.optimizer")
    bench_mod = e2e.import_target("agent_evals.benchmark")

    # 1. Verify disjoint train / validation / held_out splits on the real benchmark.
    tasks = bench_mod.default_benchmark_tasks()
    train_ids = {t.task_id for t in tasks if t.split == "train"}
    val_ids = {t.task_id for t in tasks if t.split == "validation"}
    held_ids = {t.task_id for t in tasks if t.split == "held_out"}
    assert train_ids and val_ids and held_ids, "All 3 splits must be non-empty"
    assert train_ids.isdisjoint(val_ids), "train and validation splits must be disjoint"
    assert train_ids.isdisjoint(held_ids), "train and held_out splits must be disjoint"
    assert val_ids.isdisjoint(held_ids), "validation and held_out splits must be disjoint"

    # 2. Run bounded validation-only search within SearchBudget against real pytest oracle.
    base_cfg = bench_mod.HarnessConfig(config_id="v1-baseline", version="1.0")
    session = opt_mod.RecursiveSearchSession(
        current=base_cfg,
        tasks=tasks,
        budget=opt_mod.SearchBudget(max_evaluations=3, max_depth=2),
    )
    mutations = opt_mod.propose_mutations(base_cfg)
    assert len(mutations) >= 1
    decision = session.consider(mutations[0])
    assert decision is not None
    assert decision.selection_split == "validation"

    # 3. Verify immutable LineageRecord entries and 64-hex-char canonical SHA-256 digests.
    assert len(session.lineage) == 1
    first_rec = session.lineage[0]
    assert _SHA256_RE.match(first_rec.decision_digest), (
        f"Expected 64-hex-char canonical SHA-256 digest on LineageRecord, got {first_rec.decision_digest!r}"
    )
    assert _SHA256_RE.match(first_rec.parent_digest)
    assert _SHA256_RE.match(first_rec.child_digest)
    with pytest.raises((AttributeError, TypeError)):
        setattr(first_rec, "decision_digest", "0" * 64)

    # 4. Single-use sealed evaluate_final_held_out(): succeeds once, then seals session.
    held_out_report = session.evaluate_final_held_out()
    assert held_out_report is not None
    assert held_out_report.split == "held_out"
    assert opt_mod.verify_report_integrity(held_out_report) is True

    # Repeat held-out evaluation MUST be rejected.
    with pytest.raises((opt_mod.RecursiveSearchError, ValueError)):
        session.evaluate_final_held_out()

    # Post-seal search MUST be rejected.
    with pytest.raises((opt_mod.RecursiveSearchError, ValueError)):
        session.consider(mutations[1] if len(mutations) > 1 else mutations[0])
