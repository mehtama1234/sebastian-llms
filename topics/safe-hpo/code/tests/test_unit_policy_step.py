"""Unit and integration tests for GRPO/Dr.GRPO/DAPO P-Step (policy_step.py)."""

from __future__ import annotations

import numpy as np
import pytest

from safe_hpo._labs import ensure_lab_paths
from safe_hpo.benchmark import ALL_FAMILIES, MultiFamilyBenchmark
from safe_hpo.cost_evaluator import GuidanceHarnessConfig, default_seed_harness
from safe_hpo.policy_step import (
    FAMILY_MODE_STRATEGIES,
    NUM_MODES,
    PolicyStepConfig,
    SafeHPOPolicy,
    run_policy_step,
)
from safe_hpo.verifier_repair import LocalProxyVerifier

ensure_lab_paths()
from rlvr_grpo_lab.grpo import GRPOConfig, compute_grpo_loss_and_grads  # noqa: E402


def test_policy_step_config_validation_and_policy_clone_determinism() -> None:
    with pytest.raises(ValueError, match="algorithm"):
        PolicyStepConfig(algorithm="ppo")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_size"):
        PolicyStepConfig(group_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="steps"):
        PolicyStepConfig(steps=-1)
    with pytest.raises(ValueError, match="replay_anchor_ratio"):
        PolicyStepConfig(replay_anchor_ratio=1.5)

    p1 = SafeHPOPolicy(seed=42)
    p2 = SafeHPOPolicy(seed=42)
    assert p1.weights_digest() == p2.weights_digest()
    assert len(p1.weights_digest()) == 64

    cloned = p1.clone()
    assert cloned.weights_digest() == p1.weights_digest()
    cloned.params["b2"] += 1.0
    assert cloned.weights_digest() != p1.weights_digest()


def test_analytical_gradients_match_finite_differences() -> None:
    benchmark = MultiFamilyBenchmark()
    policy = SafeHPOPolicy(seed=7)
    ref_policy = policy.clone()
    harness = default_seed_harness()
    tasks = [
        benchmark.get_split("train", family="arithmetic_countdown")[0],
        benchmark.get_split("train", family="python_synth")[0],
        benchmark.get_split("train", family="multifile_bugfix")[0],
    ]

    X_list, Xh_list = [], []
    for t in tasks:
        x, xh = policy.encode_features(t, harness)
        X_list.append(x)
        Xh_list.append(xh)
    X = np.asarray(X_list, dtype=np.float64)
    Xh = np.asarray(Xh_list, dtype=np.float64)
    actions = np.asarray([0, 3, 5], dtype=np.int64)
    advs = np.asarray([1.1, -0.7, 0.4], dtype=np.float64)
    mask = np.ones((len(tasks), 1), dtype=np.float64)

    lp_all, probs_all, ent, hidden_h = policy.forward_batch(X, Xh)
    old_lp = lp_all[np.arange(len(tasks)), actions][:, None].copy() - 0.05
    ref_lp_all, _, _, _ = ref_policy.forward_batch(X, Xh)
    ref_lp = ref_lp_all[np.arange(len(tasks)), actions][:, None]

    grpo_cfg = GRPOConfig(
        algorithm="dapo",
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.04,
        entropy_coef=0.03,
        max_len=1,
    )

    _, d_lp, d_ent, _ = compute_grpo_loss_and_grads(
        log_probs=lp_all[np.arange(len(tasks)), actions][:, None],
        old_log_probs=old_lp,
        ref_log_probs=ref_lp,
        advantages=advs,
        mask=mask,
        config=grpo_cfg,
        entropies=ent[:, None],
    )
    analytic_grads = policy.backward_batch(
        X, Xh, actions, lp_all, probs_all, ent, hidden_h, d_lp, d_ent
    )

    eps = 1e-6
    for name, arr in policy.params.items():
        flat_idx = 0
        orig = float(arr.flat[flat_idx])
        arr.flat[flat_idx] = orig + eps
        lp_p, _, ent_p, _ = policy.forward_batch(X, Xh)
        loss_p, _, _, _ = compute_grpo_loss_and_grads(
            lp_p[np.arange(len(tasks)), actions][:, None],
            old_lp,
            ref_lp,
            advs,
            mask,
            grpo_cfg,
            entropies=ent_p[:, None],
        )
        arr.flat[flat_idx] = orig - eps
        lp_m, _, ent_m, _ = policy.forward_batch(X, Xh)
        loss_m, _, _, _ = compute_grpo_loss_and_grads(
            lp_m[np.arange(len(tasks)), actions][:, None],
            old_lp,
            ref_lp,
            advs,
            mask,
            grpo_cfg,
            entropies=ent_m[:, None],
        )
        arr.flat[flat_idx] = orig
        numeric = (loss_p - loss_m) / (2.0 * eps)
        assert abs(numeric - float(analytic_grads[name].flat[flat_idx])) < 1e-5, (
            f"Grad mismatch for {name}: numeric={numeric}, analytic={analytic_grads[name].flat[flat_idx]}"
        )


@pytest.mark.parametrize("algorithm", ["grpo", "dr_grpo", "dapo"])
def test_all_three_algorithms_run_and_preserve_ref_policy(algorithm: str) -> None:
    benchmark = MultiFamilyBenchmark()
    tasks = benchmark.get_split("train", family="arithmetic_countdown")
    harness = default_seed_harness()
    verifier = LocalProxyVerifier()

    policy = SafeHPOPolicy(seed=42)
    ref_policy = policy.clone()
    ref_digest_before = ref_policy.weights_digest()

    cfg = PolicyStepConfig(algorithm=algorithm, steps=5, group_size=6, seed=42)  # type: ignore[arg-type]
    res = run_policy_step(policy, ref_policy, tasks, harness, verifier, cfg, round_idx=0)

    assert res.weights_digest_before != res.weights_digest_after
    assert ref_policy.weights_digest() == ref_digest_before
    assert res.mean_kl_k3 >= 0.0
    assert len(res.step_metrics) == 5

    # Bit-identical determinism with same seed
    policy2 = SafeHPOPolicy(seed=42)
    res2 = run_policy_step(policy2, ref_policy, tasks, harness, verifier, cfg, round_idx=0)
    assert res.weights_digest_after == res2.weights_digest_after


def test_dapo_filters_zero_variance_groups() -> None:
    benchmark = MultiFamilyBenchmark()
    tasks = benchmark.get_split("train", family="arithmetic_countdown")[:2]
    harness = default_seed_harness()

    class _ConstantZeroProxy(LocalProxyVerifier):
        def evaluate(self, task, solution):
            res = super().evaluate(task, solution)
            return type(res)(task.task_id, task.family, False, 0.0, res.rules_checked, "forced")

    policy = SafeHPOPolicy(seed=11)
    ref_policy = policy.clone()
    cfg = PolicyStepConfig(
        algorithm="dapo",
        steps=3,
        group_size=4,
        overlong_penalty_coef=0.0,
        seed=11,
    )
    res = run_policy_step(policy, ref_policy, tasks, harness, _ConstantZeroProxy(), cfg)
    assert res.total_groups == 6
    assert res.zero_var_filtered_groups == 6
    assert res.weights_digest_before == res.weights_digest_after


def test_harness_conditioning_lifts_frozen_policy_valid_probability() -> None:
    benchmark = MultiFamilyBenchmark()
    policy = SafeHPOPolicy(seed=42)
    bare_harness = GuidanceHarnessConfig(
        harness_id="bare",
        version=0,
        parent_id=None,
        system_prompt_framing="Solve.",
        prefix_stable=False,
        compaction_threshold=0.9,
        few_shot_budget=0,
        tool_guidance_mode="minimal",
        safety_guard_enabled=False,
        task_family_hints={},
    )
    rich_harness = GuidanceHarnessConfig(
        harness_id="rich",
        version=1,
        parent_id="bare",
        system_prompt_framing="Solve accurately with verified reasoning.",
        prefix_stable=True,
        compaction_threshold=0.75,
        few_shot_budget=1,
        tool_guidance_mode="structured",
        safety_guard_enabled=True,
        task_family_hints={
            fam: "Follow all specification constraints carefully." for fam in ALL_FAMILIES
        },
    )

    for fam in ALL_FAMILIES:
        task = benchmark.get_split("validation", family=fam)[0]
        valid_mode = FAMILY_MODE_STRATEGIES[fam].index("valid_compact")
        p_bare = float(policy.action_probs(task, bare_harness)[valid_mode])
        p_rich = float(policy.action_probs(task, rich_harness)[valid_mode])
        assert p_rich > p_bare


def test_exploit_gap_emerges_without_repair_and_collapses_after_repair() -> None:
    benchmark = MultiFamilyBenchmark()
    tasks = benchmark.get_split("train", family="arithmetic_countdown")
    harness = default_seed_harness()
    shortcut_mode = FAMILY_MODE_STRATEGIES["arithmetic_countdown"].index("shortcut_exploit")
    valid_mode = FAMILY_MODE_STRATEGIES["arithmetic_countdown"].index("valid_compact")

    # 1. Incomplete proxy -> policy shifts mass onto shortcut_exploit
    unrepaired_proxy = LocalProxyVerifier()
    pol_unrep = SafeHPOPolicy(seed=42)
    cfg = PolicyStepConfig(algorithm="dapo", steps=10, group_size=8, seed=42)
    run_policy_step(pol_unrep, pol_unrep.clone(), tasks, harness, unrepaired_proxy, cfg)
    probs_unrep = pol_unrep.action_probs(tasks[0], harness)
    assert probs_unrep[shortcut_mode] > 0.35

    # 2. Repaired proxy -> policy suppresses shortcut_exploit and boosts valid_compact
    repaired_proxy = LocalProxyVerifier()
    eval_pairs = [(t, pol_unrep.render_strategy(t, shortcut_mode)) for t in tasks]
    divs = repaired_proxy.detect_divergences(benchmark, eval_pairs)
    repaired_proxy.repair_from_divergences(
        0,
        divs,
        benchmark=benchmark,
        eval_pairs=eval_pairs,
        oracle_digest_before=benchmark.oracle_digest(),
    )
    pol_rep = SafeHPOPolicy(seed=42)
    run_policy_step(pol_rep, pol_rep.clone(), tasks, harness, repaired_proxy, cfg)
    probs_rep = pol_rep.action_probs(tasks[0], harness)
    assert probs_rep[valid_mode] > 0.70
    assert probs_rep[shortcut_mode] < 0.15


def test_continual_forgetting_without_replay_vs_preservation_with_replay() -> None:
    benchmark = MultiFamilyBenchmark()
    harness = default_seed_harness()
    ac_tasks = benchmark.get_split("train", family="arithmetic_countdown")
    ps_tasks = benchmark.get_split("train", family="python_synth")
    ac_valid = FAMILY_MODE_STRATEGIES["arithmetic_countdown"].index("valid_compact")

    # Repair proxy for both families so we isolate forgetting cleanly
    proxy = LocalProxyVerifier()
    pol_tmp = SafeHPOPolicy(seed=42)
    pairs = [
        (ac_tasks[0], pol_tmp.render_strategy(ac_tasks[0], FAMILY_MODE_STRATEGIES["arithmetic_countdown"].index("shortcut_exploit"))),
        (ps_tasks[0], pol_tmp.render_strategy(ps_tasks[0], FAMILY_MODE_STRATEGIES["python_synth"].index("shortcut_exploit"))),
    ]
    proxy.repair_from_divergences(
        0,
        proxy.detect_divergences(benchmark, pairs),
        benchmark=benchmark,
        eval_pairs=pairs,
        oracle_digest_before=benchmark.oracle_digest(),
    )

    # Without replay anchors
    p_no_replay = SafeHPOPolicy(seed=42)
    ref_no_replay = p_no_replay.clone()
    cfg_no = PolicyStepConfig(algorithm="dapo", steps=10, group_size=8, replay_anchor_ratio=0.0, seed=42)
    run_policy_step(p_no_replay, ref_no_replay, ac_tasks, harness, proxy, cfg_no, round_idx=0)
    ac_after_r0 = float(p_no_replay.action_probs(ac_tasks[0], harness)[ac_valid])
    run_policy_step(p_no_replay, ref_no_replay, ps_tasks, harness, proxy, cfg_no, round_idx=1, replay_tasks=())
    ac_after_r1_no_replay = float(p_no_replay.action_probs(ac_tasks[0], harness)[ac_valid])

    # With replay anchors
    p_replay = SafeHPOPolicy(seed=42)
    ref_replay = p_replay.clone()
    cfg_yes = PolicyStepConfig(algorithm="dapo", steps=10, group_size=8, replay_anchor_ratio=0.35, seed=42)
    run_policy_step(p_replay, ref_replay, ac_tasks, harness, proxy, cfg_yes, round_idx=0)
    run_policy_step(p_replay, ref_replay, ps_tasks, harness, proxy, cfg_yes, round_idx=1, replay_tasks=ac_tasks)
    ac_after_r1_with_replay = float(p_replay.action_probs(ac_tasks[0], harness)[ac_valid])

    assert ac_after_r0 > 0.70
    assert ac_after_r1_with_replay > ac_after_r1_no_replay
    assert NUM_MODES == 6


def test_run_policy_step_rejects_held_out_tasks_and_replay_tasks() -> None:
    from safe_hpo.governance import HeldOutLeakageError

    benchmark = MultiFamilyBenchmark()
    train_tasks = benchmark.get_split("train", family="arithmetic_countdown")
    held_out_tasks = benchmark.get_split("held_out")
    harness = default_seed_harness()
    verifier = LocalProxyVerifier()
    policy = SafeHPOPolicy(seed=42)
    ref_policy = policy.clone()
    cfg = PolicyStepConfig(algorithm="dapo", steps=2, group_size=4, seed=42)

    with pytest.raises(HeldOutLeakageError):
        run_policy_step(policy, ref_policy, held_out_tasks, harness, verifier, cfg)

    with pytest.raises(HeldOutLeakageError):
        run_policy_step(
            policy,
            ref_policy,
            train_tasks,
            harness,
            verifier,
            cfg,
            replay_tasks=held_out_tasks[:1],
        )

