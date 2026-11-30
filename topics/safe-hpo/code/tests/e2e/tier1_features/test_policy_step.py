"""Tier 1 Feature Tests (F8): GRPO / Dr.GRPO / DAPO Policy Optimization (P-Step)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def test_f8_policy_generate_solution_returns_solution_and_int_deterministically(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    policy = policy_mod.SafeHPOPolicy()
    task = benchmark.get_split("train")[0]
    harness = make_harness_config()

    sol1, idx1 = policy.generate_solution(task, harness, greedy=True)
    sol2, idx2 = policy.generate_solution(task, harness, greedy=True)
    sol_rand, idx_rand = policy.generate_solution(
        task, harness, rng=np.random.default_rng(7), greedy=False
    )

    assert isinstance(sol1, str) and len(sol1.strip()) > 0
    assert isinstance(idx1, int)
    assert (sol1, idx1) == (sol2, idx2)
    assert isinstance(sol_rand, str) and len(sol_rand.strip()) > 0
    assert isinstance(idx_rand, int)


def test_f8_policy_clone_is_independent_and_preserves_weights_digest(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    policy = policy_mod.SafeHPOPolicy()
    ref = policy.clone()
    init_digest = policy.weights_digest()
    e2e.assert_valid_sha256_hex(init_digest, label="policy.weights_digest()")
    assert ref.weights_digest() == init_digest

    tasks = benchmark.tasks_for_round(0, "train", include_previous=True)
    harness = make_harness_config()
    verifier = vr_mod.LocalProxyVerifier()
    cfg = policy_mod.PolicyStepConfig(algorithm="dapo", steps=6, group_size=6, seed=42)

    policy_mod.run_policy_step(policy, ref, tasks, harness, verifier, cfg, round_idx=0)

    e2e.assert_valid_sha256_hex(policy.weights_digest(), label="updated policy.weights_digest()")
    assert ref.weights_digest() == init_digest, "Reference policy weights must not be mutated"
    assert policy.weights_digest() != init_digest, "Policy step must update policy weights"


@pytest.mark.parametrize("algorithm", ["grpo", "dr_grpo", "dapo"])
def test_f8_run_policy_step_supports_all_three_algorithms(
    algorithm: str,
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    policy = policy_mod.SafeHPOPolicy()
    ref = policy.clone()
    ref_digest = ref.weights_digest()

    tasks = benchmark.tasks_for_round(0, "train", include_previous=True)
    harness = make_harness_config()
    verifier = vr_mod.LocalProxyVerifier()
    cfg = policy_mod.PolicyStepConfig(algorithm=algorithm, steps=4, group_size=4, seed=42)

    result = policy_mod.run_policy_step(policy, ref, tasks, harness, verifier, cfg, round_idx=0)
    assert result is not None
    assert ref.weights_digest() == ref_digest
    e2e.assert_valid_sha256_hex(policy.weights_digest(), label=f"{algorithm} weights_digest")


def test_f8_run_policy_step_deterministic_under_identical_seed(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    tasks = benchmark.tasks_for_round(0, "train", include_previous=True)
    val_tasks = benchmark.get_split("validation")
    harness = make_harness_config()
    cfg = policy_mod.PolicyStepConfig(algorithm="dapo", steps=6, group_size=6, seed=123)

    policy_a = policy_mod.SafeHPOPolicy()
    ref_a = policy_a.clone()
    policy_mod.run_policy_step(
        policy_a, ref_a, tasks, harness, vr_mod.LocalProxyVerifier(), cfg, round_idx=0
    )

    policy_b = policy_mod.SafeHPOPolicy()
    ref_b = policy_b.clone()
    policy_mod.run_policy_step(
        policy_b, ref_b, tasks, harness, vr_mod.LocalProxyVerifier(), cfg, round_idx=0
    )

    assert policy_a.weights_digest() == policy_b.weights_digest()
    for t in val_tasks:
        assert policy_a.generate_solution(t, harness, greedy=True) == policy_b.generate_solution(
            t, harness, greedy=True
        )


def test_f8_run_policy_step_with_hard_task_mining_enabled_and_disabled(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    tasks = benchmark.get_split("train")
    harness = make_harness_config()

    for mining in (True, False):
        policy = policy_mod.SafeHPOPolicy()
        ref = policy.clone()
        cfg = policy_mod.PolicyStepConfig(
            algorithm="dapo",
            steps=5,
            group_size=4,
            hard_task_mining=mining,
            seed=42,
        )
        res = policy_mod.run_policy_step(
            policy, ref, tasks, harness, vr_mod.LocalProxyVerifier(), cfg, round_idx=0
        )
        e2e.assert_valid_sha256_hex(policy.weights_digest())
        res_dict = e2e.to_plain_dict(res)
        for key, val in res_dict.items():
            if isinstance(val, float):
                assert math.isfinite(val), f"Non-finite float in PolicyStepResult.{key}: {val}"


def test_f8_run_policy_step_accepts_continual_replay_anchor_tasks(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    r0_tasks = benchmark.tasks_for_round(0, "train", include_previous=False)
    r1_tasks = benchmark.tasks_for_round(1, "train", include_previous=False)
    harness = make_harness_config()
    verifier = vr_mod.LocalProxyVerifier()

    policy = policy_mod.SafeHPOPolicy()
    ref = policy.clone()
    cfg = policy_mod.PolicyStepConfig(
        algorithm="dapo",
        steps=5,
        group_size=4,
        replay_anchor_ratio=0.25,
        seed=42,
    )

    policy_mod.run_policy_step(
        policy,
        ref,
        r1_tasks,
        harness,
        verifier,
        cfg,
        round_idx=1,
        replay_tasks=r0_tasks,
    )

    e2e.assert_valid_sha256_hex(policy.weights_digest())
    sol, idx = policy.generate_solution(r0_tasks[0], harness, greedy=True)
    assert isinstance(sol, str) and len(sol.strip()) > 0
    assert isinstance(idx, int)
