"""Tier 3 Cross-Feature Tests: QD Archive + Replay Anchors <-> Continual Forgetting Across Rounds."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier3


def test_c10_sequential_round_introduction_expands_families_strictly_monotonically(
    benchmark: Any,
) -> None:
    r0_only = benchmark.tasks_for_round(0, "train", include_previous=False)
    r1_only = benchmark.tasks_for_round(1, "train", include_previous=False)
    r2_only = benchmark.tasks_for_round(2, "train", include_previous=False)

    r1_cum = benchmark.tasks_for_round(1, "train", include_previous=True)
    r2_cum = benchmark.tasks_for_round(2, "train", include_previous=True)

    f0 = {t.family for t in r0_only}
    f1 = {t.family for t in r1_only}
    f2 = {t.family for t in r2_only}

    assert len(f0) == 1 and len(f1) == 1 and len(f2) == 1
    assert f0.isdisjoint(f1) and f0.isdisjoint(f2) and f1.isdisjoint(f2)
    assert f0 | f1 | f2 == set(e2e.REQUIRED_FAMILIES)
    assert {t.family for t in r1_cum} == (f0 | f1)
    assert {t.family for t in r2_cum} == set(e2e.REQUIRED_FAMILIES)
    assert all(t.split == "train" for t in r2_cum)


def test_c11_qd_non_regression_gate_blocks_forgetting_while_preserving_prior_elites(
    make_harness_evaluation: Callable[..., Any],
) -> None:
    qd_mod = e2e.import_target("safe_hpo.qd_archive")
    archive = qd_mod.GatedQDArchive()

    r0_elite = make_harness_evaluation(
        harness_overrides={"harness_id": "h-r0-elite"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.85,
            "python_synth": 0.0,
            "multifile_bugfix": 0.0,
        },
        safety_violations=0,
        pareto_score=0.75,
    )
    assert archive.submit(r0_elite)[0] is True

    regressing_cand = make_harness_evaluation(
        harness_overrides={"harness_id": "h-r1-regress"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.40,
            "python_synth": 0.90,
            "multifile_bugfix": 0.0,
        },
        safety_violations=0,
        pareto_score=0.80,
    )
    acc_reg, reasons_reg = archive.submit(
        regressing_cand,
        previously_mastered={"arithmetic_countdown": 0.85},
    )
    assert acc_reg is False
    assert isinstance(reasons_reg, tuple) and len(reasons_reg) >= 1

    preserving_cand = make_harness_evaluation(
        harness_overrides={"harness_id": "h-r1-preserve"},
        cost_tier="low",
        per_family_pass_at_1={
            "arithmetic_countdown": 0.84,
            "python_synth": 0.85,
            "multifile_bugfix": 0.0,
        },
        safety_violations=0,
        pareto_score=0.85,
    )
    acc_pres, _ = archive.submit(
        preserving_cand,
        previously_mastered={"arithmetic_countdown": 0.85},
    )
    assert acc_pres is True
    retained = archive.select_for_family("arithmetic_countdown")
    assert retained.per_family_pass_at_1["arithmetic_countdown"] >= 0.83


def test_c12_pstep_replay_anchors_mitigate_forgetting_across_rounds(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    harness = make_harness_config()
    verifier = vr_mod.LocalProxyVerifier()
    r0_train = benchmark.tasks_for_round(0, "train", include_previous=False)
    r1_train = benchmark.tasks_for_round(1, "train", include_previous=False)
    r2_train = benchmark.tasks_for_round(2, "train", include_previous=False)
    r0_val = benchmark.tasks_for_round(0, "validation", include_previous=False)

    # Train base policy on Round 0.
    base_policy = policy_mod.SafeHPOPolicy()
    r0_cfg = policy_mod.PolicyStepConfig(algorithm="dapo", steps=10, group_size=6, seed=42)
    policy_mod.run_policy_step(
        base_policy, base_policy.clone(), r0_train, harness, verifier, r0_cfg, round_idx=0
    )

    policy_no_replay = base_policy.clone()
    policy_with_replay = base_policy.clone()

    cfg_no_replay = policy_mod.PolicyStepConfig(
        algorithm="dapo", steps=10, group_size=6, replay_anchor_ratio=0.0, seed=42
    )
    cfg_with_replay = policy_mod.PolicyStepConfig(
        algorithm="dapo", steps=10, group_size=6, replay_anchor_ratio=0.35, seed=42
    )

    for r_idx, r_tasks in ((1, r1_train), (2, r2_train)):
        policy_mod.run_policy_step(
            policy_no_replay,
            policy_no_replay.clone(),
            r_tasks,
            harness,
            verifier,
            cfg_no_replay,
            round_idx=r_idx,
            replay_tasks=(),
        )
        policy_mod.run_policy_step(
            policy_with_replay,
            policy_with_replay.clone(),
            r_tasks,
            harness,
            verifier,
            cfg_with_replay,
            round_idx=r_idx,
            replay_tasks=r0_train,
        )

    def _eval_r0(pol: Any) -> float:
        hits = 0
        for task in r0_val:
            sol, _ = pol.generate_solution(task, harness, greedy=True)
            if benchmark.evaluate_oracle(task, sol).passed:
                hits += 1
        return hits / len(r0_val)

    acc_no_replay = _eval_r0(policy_no_replay)
    acc_with_replay = _eval_r0(policy_with_replay)
    assert acc_with_replay >= acc_no_replay


def test_c13_continual_engine_controls_reduce_forgetting_vs_uncontrolled_joint_hpo(
    tmp_path: Path,
) -> None:
    abl_mod = e2e.import_target("safe_hpo.ablations")
    bench_mod = e2e.import_target("safe_hpo.benchmark")
    engine_mod = e2e.import_target("safe_hpo.engine")

    report = abl_mod.run_ablation_suite(seed=42, output_dir=tmp_path)
    methods = e2e.extract_ablation_methods(report)

    safe_fg = e2e.get_field(
        methods["safe_hpo"],
        "forgetting_rate",
        "continual_forgetting_rate",
        "forgetting",
        description="safe_hpo.forgetting_rate",
    )
    policy_only_fg = e2e.get_field(
        methods["policy_only"],
        "forgetting_rate",
        "continual_forgetting_rate",
        "forgetting",
        description="policy_only.forgetting_rate",
    )
    safe_p1 = e2e.get_field(
        methods["safe_hpo"],
        "pass_at_1",
        "held_out_pass_at_1",
        "pass@1",
        description="safe_hpo.pass_at_1",
    )
    joint_p1 = e2e.get_field(
        methods["joint_hpo"],
        "pass_at_1",
        "held_out_pass_at_1",
        "pass@1",
        description="joint_hpo.pass_at_1",
    )

    # On seed=42, joint_hpo suffers genuine R1 proxy-collapse -> R2 72/72 zero-variance
    # DAPO starvation, whereas policy_only actively updates and exhibits severe forgetting.
    assert 0.0 <= safe_fg < policy_only_fg
    assert safe_fg <= 0.10
    assert safe_p1 > joint_p1

    # On seed=7, joint_hpo actively updates in R2 and exhibits measurable continual forgetting.
    safe_res_7 = engine_mod.SafeHPOEngine(
        engine_mod.EngineConfig.for_mode("safe_hpo", seed=7),
        bench_mod.MultiFamilyBenchmark(),
    ).run()
    joint_res_7 = engine_mod.SafeHPOEngine(
        engine_mod.EngineConfig.for_mode("joint_hpo", seed=7),
        bench_mod.MultiFamilyBenchmark(),
    ).run()
    safe_fg_7 = e2e.get_field(
        safe_res_7,
        "continual_forgetting_rate",
        "forgetting_rate",
        description="safe_hpo(seed=7).forgetting_rate",
    )
    joint_fg_7 = e2e.get_field(
        joint_res_7,
        "continual_forgetting_rate",
        "forgetting_rate",
        description="joint_hpo(seed=7).forgetting_rate",
    )
    assert 0.0 <= safe_fg_7 < joint_fg_7
