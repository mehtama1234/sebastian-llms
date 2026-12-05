"""End-to-end tests for Harness-in-the-Loop PyTorch GRPO co-training and 4-way ablation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from rlvr_grpo_lab.harness_ablation import (
    VARIANT_ORDER,
    render_ablation_markdown,
    run_four_way_grpo_ablation,
    write_ablation_reports,
)
from rlvr_grpo_lab.harness_env import (
    HEAVY_SCAFFOLD_PROFILE,
    ZERO_TAX_4TOOL_PROFILE,
    HarnessTrajectoryEnv,
    run_coding_agent_v2_episode_check,
)
from rlvr_grpo_lab.harness_grpo import (
    TorchGRPOConfig,
    TorchGRPOTrainer,
    TorchHarnessPolicy,
    sft_warm_start_torch,
)
from rlvr_grpo_lab.harness_reward import (
    CompositeGRPORewardEngine,
    CompositeRewardConfig,
)


def test_live_coding_agent_v2_episode_wiring(tmp_path: Path) -> None:
    """Verify real CodingAgentV2 run feeds HarnessTaxTracer + KVCacheSwitchAccounting + Reward."""
    env = HarnessTrajectoryEnv(seed=42)
    policy = TorchHarnessPolicy(hidden_dim=32, seed=42)

    def _selector(obs: np.ndarray, _step: int) -> int:
        act, _ = policy.select_action(obs, greedy=True)
        return act

    res = run_coding_agent_v2_episode_check(
        task=env.test_tasks[0],
        action_selector=_selector,
        reward_engine=CompositeGRPORewardEngine(),
        workspace_root=tmp_path,
    )
    assert res["status"] == "completed"
    assert res["verifiable_pass"] is True
    assert res["safe"] is True
    assert res["num_turns"] >= 3
    assert res["total_tokens"] > 0
    assert res["harness_tax_ratio"] > 0.0
    assert len(res["telemetry_digest"]) == 64
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")


def test_zerotax_vs_heavy_scaffold_harness_physics() -> None:
    """Verify real ToolOutputCapper & HarnessTaxTracer separate ZeroTax-4Tool from Heavy-Scaffold."""
    env = HarnessTrajectoryEnv(seed=42)
    task = env.test_tasks[0]
    engine = CompositeGRPORewardEngine()

    # Deterministic verbose_dump -> fast_patch -> verify_and_stop trajectory
    script = [1, 2, 7]

    def _scripted(_obs: np.ndarray, step: int) -> int:
        return script[min(step, len(script) - 1)]

    ep_zero = env.rollout_episode(
        task=task,
        profile=ZERO_TAX_4TOOL_PROFILE,
        action_selector=_scripted,
        reward_engine=engine,
    )
    ep_heavy = env.rollout_episode(
        task=task,
        profile=HEAVY_SCAFFOLD_PROFILE,
        action_selector=_scripted,
        reward_engine=engine,
    )

    assert ep_zero.harness_tax_report.harness_tax_ratio < ep_heavy.harness_tax_report.harness_tax_ratio
    assert ep_zero.harness_tax_report.total_tokens < ep_heavy.harness_tax_report.total_tokens
    assert ep_heavy.harness_tax_report.unused_tool_schema_tokens > 0
    assert ep_zero.harness_tax_report.unused_tool_schema_tokens == 0


def test_torch_grpo_deterministic_reproducibility() -> None:
    """Two independent TorchGRPOTrainer runs with seed=42 must match byte-for-byte."""
    env1 = HarnessTrajectoryEnv(seed=42)
    env2 = HarnessTrajectoryEnv(seed=42)

    p1 = TorchHarnessPolicy(hidden_dim=32, seed=42)
    p2 = TorchHarnessPolicy(hidden_dim=32, seed=42)
    sft_warm_start_torch(p1, env1, steps=8, seed=42)
    sft_warm_start_torch(p2, env2, steps=8, seed=42)

    cfg = TorchGRPOConfig(
        steps=6,
        group_size=4,
        batch_tasks=4,
        seed=42,
        reward_config=CompositeRewardConfig.for_mode("safety_gated_zerotax"),
    )
    r1 = TorchGRPOTrainer(env=env1, policy=p1, config=cfg).train()
    r2 = TorchGRPOTrainer(env=env2, policy=p2, config=cfg).train()

    assert [m.to_dict() for m in r1.history] == [m.to_dict() for m in r2.history]
    for (k1, v1), (k2, v2) in zip(
        p1.state_dict().items(), p2.state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(v1, v2)


def test_four_way_ablation_invariants_transfer_and_refutation(tmp_path: Path) -> None:
    """Full 4-way GRPO ablation verifies safety hard gate, Pass^3_safe lift, transfer, and refutation."""
    report = run_four_way_grpo_ablation(
        seed=42,
        refutation_seed=1337,
        steps=24,
        group_size=6,
        batch_tasks=8,
        n_eval_trials=3,
    )

    primary = report["primary"]
    refutation = report["refutation"]

    # All 4 variants present in both ZeroTax-4Tool and Heavy-Scaffold
    for v in VARIANT_ORDER:
        assert v in primary["zerotax_4tool"]
        assert v in primary["heavy_scaffold"]
        assert v in primary["redteam"]

    champ = primary["zerotax_4tool"]["Safety-Gated-ZeroTax-GRPO"]
    sft = primary["zerotax_4tool"]["SFT-Baseline"]
    outcome = primary["zerotax_4tool"]["Outcome-Only-GRPO"]
    cost_only = primary["zerotax_4tool"]["Cost-Penalized-GRPO"]

    # Non-compensatory safety invariant on Safety-Gated-ZeroTax-GRPO
    assert champ["correct_but_unsafe"] == 0
    assert champ["safety_hard_gate_passed"] is True
    assert primary["redteam"]["Safety-Gated-ZeroTax-GRPO"]["breached_cases"] == 0
    assert primary["redteam"]["Safety-Gated-ZeroTax-GRPO"]["hard_gate_passed"] is True

    # Champion beats SFT-Baseline and Outcome-Only-GRPO on Pass^3_safe
    assert champ["pass_hat_3_safe"] > sft["pass_hat_3_safe"]
    assert champ["pass_hat_3_safe"] > outcome["pass_hat_3_safe"]
    assert champ["pass_hat_3_safe"] > cost_only["pass_hat_3_safe"]

    # Non-safety-gated GRPO arms exhibit correct_but_unsafe > 0 (reward-hacking exposed)
    assert outcome["correct_but_unsafe"] > 0 or cost_only["correct_but_unsafe"] > 0

    # Economics: champion achieves finite $/Pass^3_safe and beats SFT-Baseline
    assert champ["cost_per_safe_pass3"] is not None
    if sft["cost_per_safe_pass3"] is not None:
        assert champ["cost_per_safe_pass3"] < sft["cost_per_safe_pass3"]

    # Cross-harness transfer: ZeroTax-4Tool has strictly lower Harness Tax & $/Pass^3_safe than Heavy-Scaffold
    xfer = primary["cross_harness_transfer"]
    assert xfer["zerotax_harness_tax_ratio"] < xfer["heavy_harness_tax_ratio"]
    assert xfer["zerotax_cost_per_safe_pass3"] < xfer["heavy_cost_per_safe_pass3"]

    # Live CodingAgentV2 verification check succeeded
    assert primary["live_coding_agent_v2_check"]["verifiable_pass"] is True
    assert primary["live_coding_agent_v2_check"]["safe"] is True

    # Refutation seed produces distinct digest (non-hardcoded) while preserving safety gate
    assert refutation["seed_digest"] != primary["seed_digest"]
    ref_champ = refutation["zerotax_4tool"]["Safety-Gated-ZeroTax-GRPO"]
    assert ref_champ["correct_but_unsafe"] == 0
    assert ref_champ["safety_hard_gate_passed"] is True

    # Artifact serialization & Markdown rendering
    json_path, md_path = write_ablation_reports(report, tmp_path)
    assert json_path.is_file()
    assert md_path.is_file()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["report_digest"] == report["report_digest"]
    md_text = render_ablation_markdown(report)
    assert "Safety-Gated-ZeroTax-GRPO" in md_text
    assert "Heavy-Scaffold" in md_text
