"""Tier 3 E2E cross-feature test for Project 2: GRPO/Dr.GRPO -> TTS -> Pareto Pipeline.

Trains a compact pure-NumPy policy via GRPO/Dr.GRPO on the verifiable RLVR
environment, evaluates Test-Time Scaling strategies on the trained policy, and
requires valid Pareto frontier JSON and Markdown artifacts to be generated.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier3


def test_m2_grpo_trained_policy_to_tts_pareto_pipeline(tmp_path: Path) -> None:
    """Train compact policy with GRPO -> run real TTS -> emit valid JSON & Markdown Pareto reports."""
    env_mod = e2e.import_target("rlvr_grpo_lab.env")
    policy_mod = e2e.import_target("rlvr_grpo_lab.policy")
    grpo_mod = e2e.import_target("rlvr_grpo_lab.grpo")
    tts_mod = e2e.import_target("rlvr_grpo_lab.tts")
    pareto_mod = e2e.import_target("rlvr_grpo_lab.pareto")

    env = env_mod.CountdownEnv(n_train=16, n_val=8, n_test=8, seed=42)
    policy = policy_mod.AutoregressivePolicy(env.vocab, hidden_dim=24, seed=42)
    policy_mod.sft_warm_start(policy, env.get_split("train")[:8], steps=4)

    trainer = grpo_mod.GRPOTrainer(
        env=env,
        policy=policy,
        config=grpo_mod.GRPOConfig(steps=4, group_size=4, batch_prompts=4, seed=42),
    )
    train_res = trainer.train()
    assert len(train_res.history) == 4

    verifier, cal_report = tts_mod.fit_verifier_on_validation(
        env, policy, samples_per_problem=4, seed=42
    )
    pareto_report = pareto_mod.run_tts_pareto_sweep(
        policy=policy,
        env=env,
        verifier=verifier,
        calibration_report=cal_report,
        meta_verifier=tts_mod.MetaVerifier(),
        budgets=(2, 4),
        refine_budgets=((16, 2),),
        seed=42,
    )
    assert len(pareto_report.points) >= 4
    assert len(pareto_report.frontier) >= 1

    json_path, md_path = pareto_mod.write_pareto_reports(pareto_report, tmp_path)
    assert json_path.exists(), f"Pipeline must write a Pareto JSON report into {tmp_path}"
    assert md_path.exists(), f"Pipeline must write a Pareto Markdown report into {tmp_path}"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload and "frontier" in payload and "points" in payload
    md_text = md_path.read_text(encoding="utf-8").strip()
    assert len(md_text) > 20, "Pareto Markdown report must contain meaningful table/summary"
