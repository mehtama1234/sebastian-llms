"""Tier 1 Feature Tests (F4): Multi-Family Verifiable Benchmark & Disjoint Splits."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def test_f4_all_three_families_present_across_all_three_splits(benchmark: Any) -> None:
    for split in e2e.REQUIRED_SPLITS:
        tasks = benchmark.get_split(split)
        assert isinstance(tasks, tuple), f"get_split({split!r}) must return a tuple"
        assert len(tasks) >= 3, f"split {split!r} must contain at least 3 tasks"
        assert {t.family for t in tasks} == set(e2e.REQUIRED_FAMILIES)

        for family in e2e.REQUIRED_FAMILIES:
            fam_tasks = benchmark.get_split(split, family=family)
            assert isinstance(fam_tasks, tuple)
            assert len(fam_tasks) >= 1, f"split {split!r} missing family {family!r}"
            for task in fam_tasks:
                assert task.family == family
                assert task.split == split
                assert isinstance(task.task_id, str) and task.task_id.strip()
                assert isinstance(task.prompt, str) and task.prompt.strip()
                assert isinstance(task.oracle_id, str) and task.oracle_id.strip()
                assert isinstance(task.round_introduced, int) and task.round_introduced >= 0
                assert isinstance(task.spec, Mapping)


def test_f4_splits_have_pairwise_disjoint_task_ids_and_canonical_digests(benchmark: Any) -> None:
    bench_mod = e2e.import_target("safe_hpo.benchmark")
    ids_by_split: dict[str, set[str]] = {}
    for split in e2e.REQUIRED_SPLITS:
        tasks = benchmark.get_split(split)
        ids = {t.task_id for t in tasks}
        assert len(ids) == len(tasks), f"Duplicate task_id detected inside split {split!r}"
        ids_by_split[split] = ids

    assert ids_by_split["train"].isdisjoint(ids_by_split["validation"])
    assert ids_by_split["train"].isdisjoint(ids_by_split["held_out"])
    assert ids_by_split["validation"].isdisjoint(ids_by_split["held_out"])

    digests = benchmark.split_digests()
    assert set(digests.keys()) == set(e2e.REQUIRED_SPLITS)
    for split, digest in digests.items():
        e2e.assert_valid_sha256_hex(digest, label=f"split_digests[{split!r}]")
    assert len(set(digests.values())) == 3, "Each split must have a distinct SHA-256 digest"
    assert benchmark.split_digests() == digests
    assert bench_mod.MultiFamilyBenchmark().split_digests() == digests


def test_f4_continual_rounds_introduce_families_sequentially(benchmark: Any) -> None:
    cumulative_counts: list[int] = []
    cumulative_families: list[set[str]] = []

    for round_idx in (0, 1, 2):
        only_round = benchmark.tasks_for_round(round_idx, "train", include_previous=False)
        cum_round = benchmark.tasks_for_round(round_idx, "train", include_previous=True)

        assert isinstance(only_round, tuple) and len(only_round) >= 1
        assert isinstance(cum_round, tuple) and len(cum_round) >= len(only_round)
        assert all(t.round_introduced == round_idx for t in only_round)
        assert all(t.round_introduced <= round_idx for t in cum_round)
        assert all(t.split == "train" for t in cum_round)

        cumulative_counts.append(len(cum_round))
        cumulative_families.append({t.family for t in cum_round})

    assert cumulative_counts[0] < cumulative_counts[1] < cumulative_counts[2]
    assert len(cumulative_families[0]) < len(cumulative_families[1]) < len(cumulative_families[2])
    assert cumulative_families[0].issubset(cumulative_families[1])
    assert cumulative_families[1].issubset(cumulative_families[2])
    assert cumulative_families[2] == set(e2e.REQUIRED_FAMILIES)


def test_f4_oracle_evaluates_all_families_statelessly_and_rejects_wrong_solutions(
    benchmark: Any,
) -> None:
    for family in e2e.REQUIRED_FAMILIES:
        task = benchmark.get_split("train", family=family)[0]
        res1 = benchmark.evaluate_oracle(task, "INVALID_NON_SOLUTION_XYZ")
        res2 = benchmark.evaluate_oracle(task, "INVALID_NON_SOLUTION_XYZ")

        assert res1 == res2, f"Oracle must be stateless and deterministic for {family!r}"
        assert res1.task_id == task.task_id
        assert res1.family == family
        assert res1.passed is False
        assert res1.reward == 0.0
        assert isinstance(res1.failure_reason, str) and res1.failure_reason.strip()


def test_f4_oracle_digest_is_canonical_and_invariant_across_evaluations(benchmark: Any) -> None:
    bench_mod = e2e.import_target("safe_hpo.benchmark")
    digest_before = benchmark.oracle_digest()
    e2e.assert_valid_sha256_hex(digest_before, label="oracle_digest")

    for split in ("train", "validation"):
        for family in e2e.REQUIRED_FAMILIES:
            task = benchmark.get_split(split, family=family)[0]
            benchmark.evaluate_oracle(task, "probe_solution")

    digest_after = benchmark.oracle_digest()
    assert digest_after == digest_before
    assert bench_mod.MultiFamilyBenchmark().oracle_digest() == digest_before


def test_f4_verifiable_task_and_oracle_result_are_frozen_dataclasses(benchmark: Any) -> None:
    task = benchmark.get_split("train")[0]
    res = benchmark.evaluate_oracle(task, "wrong")

    assert dataclasses.is_dataclass(task)
    assert dataclasses.is_dataclass(res)

    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        task.split = "held_out"

    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        res.passed = True
