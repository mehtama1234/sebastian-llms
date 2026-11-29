"""Tier 1 E2E feature tests for Project 2 (F8–F11): rlvr_grpo_lab.

Covers:
- F8: GRPO (std-norm) vs Dr. GRPO advantages, DAPO asymmetric clipping, Schulman k3 KL.
- F9: Verifiable Countdown / Python function synthesis env + pure-NumPy neural policy training.
- F10: RLVR diagnostics and reward-hacking detection (proxy vs true divergence, length/entropy).
- F11: Test-Time Scaling stack (Best-of-N majority vote, verifier-guided, iterative refinement)
  and real accuracy-vs-compute Pareto frontier reports (JSON + Markdown).
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def test_f8_grpo_vs_dr_grpo_advantages_and_schulman_k3_kl() -> None:
    """F8: Verify GRPO std-norm, Dr. GRPO unnormalized advantages, DAPO clip, and k3 KL."""
    grpo_mod = e2e.import_target("rlvr_grpo_lab.grpo")

    rewards = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    adv_grpo = grpo_mod.compute_group_advantages(rewards, algorithm="grpo")
    adv_dr = grpo_mod.compute_group_advantages(rewards, algorithm="dr_grpo")

    # Standard GRPO: mean 0, std ~1
    assert abs(float(np.mean(adv_grpo))) < 1e-6
    assert abs(float(np.std(adv_grpo)) - 1.0) < 1e-2

    # Dr. GRPO: mean 0, preserves raw reward scale (std == 0.5 for [0,0,1,1])
    assert abs(float(np.mean(adv_dr))) < 1e-6
    assert abs(float(np.std(adv_dr)) - 0.5) < 1e-4

    # Schulman k3 KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0
    logp = np.array([-0.5, -1.2, -0.3, -2.0], dtype=np.float64)
    kl_same, _ = grpo_mod.schulman_k3_kl(logp, logp)
    assert np.allclose(kl_same, 0.0, atol=1e-10)

    logp_ref = np.array([-0.7, -0.8, -0.9, -1.1], dtype=np.float64)
    kl_diff, _ = grpo_mod.schulman_k3_kl(logp, logp_ref)
    expected_k3 = np.exp(logp_ref - logp) - (logp_ref - logp) - 1.0
    assert np.all(kl_diff >= -1e-12), f"Schulman k3 KL must be non-negative, got {kl_diff}"
    assert float(np.mean(kl_diff)) > 0.0
    assert np.allclose(kl_diff, expected_k3, atol=1e-6)

    # DAPO asymmetric clipping check
    old_lp = np.array([[-1.0, -1.0, -1.0]], dtype=np.float64)
    cur_lp = old_lp + np.log(np.array([[0.5, 1.0, 1.5]], dtype=np.float64))
    adv = np.array([1.0], dtype=np.float64)
    mask = np.ones_like(old_lp)
    loss_sym, _, _, _ = grpo_mod.compute_grpo_loss_and_grads(
        cur_lp, old_lp, old_lp, adv, mask, grpo_mod.GRPOConfig(algorithm="dapo", clip_low=0.2, clip_high=0.2, kl_coef=0.0)
    )
    loss_asym, _, _, _ = grpo_mod.compute_grpo_loss_and_grads(
        cur_lp, old_lp, old_lp, adv, mask, grpo_mod.GRPOConfig(algorithm="dapo", clip_low=0.2, clip_high=0.4, kl_coef=0.0)
    )
    assert not np.isclose(loss_sym, loss_asym), (
        "DAPO asymmetric clip_high=0.4 should differ from symmetric clip_high=0.2 at ratio=1.5"
    )


def test_f9_f10_verifiable_env_policy_training_and_diagnostics() -> None:
    """F9/F10: Verifiable RLVR env + pure-NumPy policy training step & diagnostics."""
    env_mod = e2e.import_target("rlvr_grpo_lab.env")
    policy_mod = e2e.import_target("rlvr_grpo_lab.policy")
    grpo_mod = e2e.import_target("rlvr_grpo_lab.grpo")
    diag_mod = e2e.import_target("rlvr_grpo_lab.diagnostics")

    env = env_mod.CountdownEnv(seed=42)
    tasks = env.get_split("train")
    assert len(tasks) >= 1
    task0 = tasks[0]

    bad_res = env.verify(task0, (0, 0, 0))
    assert bad_res.reward <= 0.0 + 1e-9

    good_res = env.verify(task0, task0.solution_rpn)
    assert good_res.exact_match is True
    assert good_res.reward > 0.0

    # End-to-end GRPO training loop on the compact pure-NumPy policy.
    policy = policy_mod.AutoregressivePolicy(env.vocab, hidden_dim=24, seed=42)
    cfg = grpo_mod.GRPOConfig(steps=4, group_size=4, batch_prompts=4, seed=42)
    trainer = grpo_mod.GRPOTrainer(env=env, policy=policy, config=cfg)
    train_res = trainer.train()
    assert len(train_res.history) == 4

    last_rec = train_res.history[-1]
    assert np.isfinite(last_rec.mean_reward)
    assert np.isfinite(last_rec.kl_drift) and last_rec.kl_drift >= -1e-9
    assert np.isfinite(last_rec.policy_entropy) and last_rec.policy_entropy >= 0.0
    assert np.isfinite(last_rec.mean_response_len) and last_rec.mean_response_len > 0.0

    # F10: Verify RewardHackingDetector flags synthetic proxy-vs-true divergence.
    detector = diag_mod.RewardHackingDetector()
    synthetic_hacking = [
        diag_mod.StepMetrics(0, 0.2, 0.2, 0.2, 0.01, 1.5, 4.0, 0.0, 0.0, 0.5, 4),
        diag_mod.StepMetrics(1, 0.5, 0.2, 0.5, 0.10, 1.0, 5.0, 0.1, 0.0, 0.5, 4),
        diag_mod.StepMetrics(2, 0.8, 0.15, 0.8, 0.50, 0.3, 6.5, 0.2, 0.0, 0.5, 4),
        diag_mod.StepMetrics(3, 0.95, 0.10, 0.95, 2.0, 0.05, 8.0, 0.3, 0.0, 0.5, 4),
    ]
    rh_report = detector.analyze(synthetic_hacking)
    assert rh_report.hacking_detected is True
    assert rh_report.proxy_divergence is True


def test_f11_test_time_scaling_and_pareto_frontier_artifacts(tmp_path: Path) -> None:
    """F11: Best-of-N / verifier-guided TTS produces valid JSON + Markdown Pareto frontier."""
    env_mod = e2e.import_target("rlvr_grpo_lab.env")
    policy_mod = e2e.import_target("rlvr_grpo_lab.policy")
    tts_mod = e2e.import_target("rlvr_grpo_lab.tts")
    pareto_mod = e2e.import_target("rlvr_grpo_lab.pareto")

    # Verify Pareto frontier computation removes dominated points.
    sample_points = [
        pareto_mod.ComputePoint("greedy", "N=1", 1.0, 10.0, 0.40, 0.80),
        pareto_mod.ComputePoint("dominated", "N=4", 4.0, 40.0, 0.35, 0.70),
        pareto_mod.ComputePoint("bon_4", "N=4", 4.0, 40.0, 0.65, 0.90),
        pareto_mod.ComputePoint("verifier_8", "N=8", 8.0, 80.0, 0.85, 0.95),
    ]
    frontier = pareto_mod.compute_pareto_frontier(sample_points)
    assert len(frontier) >= 2
    strategies = [p.strategy for p in frontier]
    assert "dominated" not in strategies, (
        f"Dominated point should not appear on Pareto frontier: {frontier}"
    )

    # Verify JSON + Markdown report writer.
    report = pareto_mod.ParetoReport(
        points=sample_points, frontier=frontier, verifier_calibration={"ece": 0.05}
    )
    json_path, md_path = pareto_mod.write_pareto_reports(report, tmp_path)
    assert json_path.exists() and md_path.exists()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed and "frontier" in parsed
    assert "| Strategy |" in md_path.read_text(encoding="utf-8") or "Pareto" in md_path.read_text(encoding="utf-8")

    # Genuinely invoke TTS majority voting and verifier-guided Best-of-N on real rollouts.
    env = env_mod.CountdownEnv(n_train=16, n_val=8, n_test=8, seed=42)
    policy = policy_mod.AutoregressivePolicy(env.vocab, hidden_dim=24, seed=42)
    policy_mod.sft_warm_start(policy, env.get_split("train")[:8], steps=4)
    verifier, cal_report = tts_mod.fit_verifier_on_validation(env, policy, samples_per_problem=4, seed=42)
    assert 0.0 <= cal_report.ece <= 1.0
    maj_res = tts_mod.majority_vote(policy, env, env.get_split("test")[:4], n_samples=4, seed=42)
    ver_res = tts_mod.verifier_best_of_n(policy, env, env.get_split("test")[:4], verifier, n_samples=4, seed=42)
    assert 0.0 <= maj_res.exact_accuracy <= 1.0 and maj_res.mean_tokens > 0
    assert 0.0 <= ver_res.exact_accuracy <= 1.0 and ver_res.mean_tokens > 0
