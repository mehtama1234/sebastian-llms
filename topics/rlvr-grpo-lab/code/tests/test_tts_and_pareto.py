from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rlvr_grpo_lab.cli import main as cli_main
from rlvr_grpo_lab.env import CountdownEnv, CountdownProblem
from rlvr_grpo_lab.grpo import GRPOConfig, GRPOTrainer
from rlvr_grpo_lab.pareto import (
    ComputePoint,
    compute_pareto_frontier,
    render_pareto_json,
    render_pareto_markdown,
    run_tts_pareto_sweep,
    write_pareto_reports,
)
from rlvr_grpo_lab.policy import AutoregressivePolicy, Rollout
from rlvr_grpo_lab.tts import (
    CalibratedVerifier,
    MetaVerifier,
    budget_forcing_refine,
    compute_brier_score,
    compute_ece,
    extract_candidate_features,
    fit_verifier_on_validation,
    greedy_decode,
    majority_vote,
    meta_verifier_guided,
    verifier_best_of_n,
)


def test_verifier_zero_oracle_leakage_invariant() -> None:
    env = CountdownEnv(num_operands=3, n_train=12, n_val=8, n_test=8, seed=55)
    policy = AutoregressivePolicy(env.vocab, hidden_dim=24, seed=55)
    verifier, cal = fit_verifier_on_validation(env, policy, samples_per_problem=6, seed=55)

    assert 0.0 <= cal.ece <= 1.0
    assert 0.0 <= cal.brier_score <= 1.0

    prob_a = CountdownProblem(problem_id="leak_a", numbers=(3, 4, 5), target=12, split="test")
    prob_b = CountdownProblem(problem_id="leak_b", numbers=(3, 4, 5), target=999, split="test")

    rollout = policy.sample_rollout(prob_a, max_len=6, greedy=True)
    feat_a = extract_candidate_features(prob_a, rollout, env.vocab)
    feat_b = extract_candidate_features(prob_b, rollout, env.vocab)

    # Changing target MUST NOT alter features or verifier probability (zero oracle leakage)
    assert np.array_equal(feat_a, feat_b)
    assert verifier.score_rollout(prob_a, rollout, env.vocab) == verifier.score_rollout(
        prob_b, rollout, env.vocab
    )


def test_calibration_metrics_and_meta_verifier_flags_overconfident_invalid() -> None:
    probs = np.array([0.9, 0.9, 0.1, 0.1], dtype=np.float64)
    labels = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    assert np.isclose(compute_ece(probs, labels, n_bins=10), 0.1, atol=1e-12)
    assert np.isclose(compute_brier_score(probs, labels), 0.01, atol=1e-12)

    env = CountdownEnv(num_operands=3, n_train=6, n_val=4, n_test=4, seed=9)
    prob = env.test_problems[0]
    mv = MetaVerifier()

    # Invalid RPN (duplicate operand) with overconfident verifier score 0.85
    bad_tokens = env.vocab.encode_tokens(["NUM_0", "NUM_0", "+", "EOS"])
    bad_rollout = Rollout(
        problem=prob,
        token_ids=bad_tokens,
        old_log_probs=(-0.5, -0.5, -0.5, -0.5),
        entropies=(0.4, 0.4, 0.4, 0.4),
        features=np.zeros((4, 1), dtype=np.float64),
        length=4,
    )
    audit = mv.audit(prob, bad_rollout, env.vocab, verifier_prob=0.85, consensus_fraction=0.5, group_size=4)
    assert audit.flagged is True
    assert audit.recommend_more_rollouts is True
    assert audit.audited_prob < 0.2
    assert any("overconfident_invalid_syntax" in r for r in audit.audit_reasons)


def test_pareto_frontier_exact_dominance() -> None:
    points = [
        ComputePoint("s1", "b1", 1.0, 5.0, 0.30, 0.8),
        ComputePoint("s2", "b2", 2.0, 10.0, 0.25, 0.8),  # dominated by s1
        ComputePoint("s3", "b3", 4.0, 20.0, 0.55, 0.9),
        ComputePoint("s4", "b4", 8.0, 40.0, 0.50, 0.9),  # dominated by s3
        ComputePoint("s5", "b5", 8.0, 40.0, 0.70, 0.95),
    ]
    frontier = compute_pareto_frontier(points)
    names = [p.strategy for p in frontier]
    assert names == ["s1", "s3", "s5"]
    # Frontier must be strictly non-decreasing in both tokens and accuracy
    for a, b in zip(frontier, frontier[1:]):
        assert a.mean_tokens <= b.mean_tokens
        assert a.exact_accuracy < b.exact_accuracy


def test_real_tts_strategies_and_pareto_report_generation(tmp_path: Path) -> None:
    env = CountdownEnv(num_operands=3, n_train=20, n_val=8, n_test=10, seed=42)
    policy = AutoregressivePolicy(env.vocab, hidden_dim=24, seed=42)
    cfg = GRPOConfig(algorithm="dapo", group_size=6, steps=10, batch_prompts=6, max_len=6, seed=42)
    GRPOTrainer(env=env, policy=policy, config=cfg).train()

    verifier, cal = fit_verifier_on_validation(env, policy, samples_per_problem=6, max_len=6, seed=42)
    mv = MetaVerifier()

    r_greedy = greedy_decode(policy, env, env.test_problems, max_len=6)
    r_maj = majority_vote(policy, env, env.test_problems, n_samples=4, max_len=6, seed=1)
    r_ver = verifier_best_of_n(policy, env, env.test_problems, verifier=verifier, n_samples=4, max_len=6, seed=2)
    r_meta = meta_verifier_guided(policy, env, env.test_problems, verifier=verifier, meta_verifier=mv, n_samples=4, max_len=6, seed=3)
    r_ref = budget_forcing_refine(policy, env, env.test_problems, verifier=verifier, meta_verifier=mv, token_budget=24, max_rounds=3, max_len=6, seed=4)

    for res in (r_greedy, r_maj, r_ver, r_meta, r_ref):
        assert 0.0 <= res.exact_accuracy <= 1.0
        assert 0.0 <= res.valid_rate <= 1.0
        assert res.mean_tokens > 0.0

    report = run_tts_pareto_sweep(
        policy=policy,
        env=env,
        verifier=verifier,
        calibration_report=cal,
        meta_verifier=mv,
        budgets=(2, 4),
        refine_budgets=((20, 2),),
        max_len=6,
        seed=42,
    )
    assert len(report.points) >= 8
    assert len(report.frontier) >= 1

    json_path, md_path = write_pareto_reports(report, tmp_path)
    assert json_path.exists() and md_path.exists()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert "frontier" in parsed and "verifier_calibration" in parsed
    md_text = md_path.read_text(encoding="utf-8")
    assert "# Test-Time Scaling Accuracy vs. Compute Pareto Report" in md_text
    assert "| Strategy |" in md_text


def test_cli_smoke_demo_train_and_tts(tmp_path: Path) -> None:
    assert cli_main(["train", "--steps", "3", "--group-size", "4", "--n-train", "12", "--n-val", "4", "--n-test", "4"]) == 0
    assert cli_main(["tts", "--train-steps", "3", "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "pareto_report.json").exists()
    assert (tmp_path / "pareto_report.md").exists()
    assert cli_main(["demo", "--steps", "3"]) == 0
