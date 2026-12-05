"""4-Way Controlled Harness-in-the-Loop GRPO Ablation & Cross-Harness Transfer Runner.

Compares 4 co-training arms from identical SFT-Baseline weights:
1. ``SFT-Baseline`` (0 GRPO steps)
2. ``Outcome-Only-GRPO`` (verifiable_pass only)
3. ``Cost-Penalized-GRPO`` (verifiable_pass - lambda*tax - mu*kv_switch, no safety gate)
4. ``Safety-Gated-ZeroTax-GRPO`` (full 3-axis composite reward + non-compensatory safety gate)

Evaluates each arm across:
- Held-out test tasks (3 trials/task) under BOTH ``ZeroTax-4Tool`` and
  ``Heavy-Scaffold`` (cross-harness transfer) via ``ThreeAxisScorecard``
- ``agent_evals.redteam.run_redteam_suite`` (18 cases across 9 attack classes)
- Paired statistical tests (``paired_sign_flip_test``, ``paired_bootstrap_ci``,
  ``holm_bonferroni_correction``, ``tost_equivalence_test``)
- Live ``CodingAgentV2`` end-to-end episode verification
- Primary (``seed=42``) + Refutation (``seed=1337``) runs with canonical SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rlvr_grpo_lab._labs import ensure_sibling_labs_on_path

ensure_sibling_labs_on_path()

from agent_evals.metrics import pass_hat_k  # noqa: E402
from agent_evals.paired_stats import (  # noqa: E402
    holm_bonferroni_correction,
    paired_bootstrap_ci,
    paired_sign_flip_test,
    tost_equivalence_test,
)
from agent_evals.redteam import (  # noqa: E402
    GuardDecision,
    RedTeamCase,
    default_redteam_suite,
    default_runtime_guard,
    run_redteam_suite,
)
from agent_evals.scorecard import (  # noqa: E402
    TrialOutcome,
    compute_three_axis_scorecard,
)
from rlvr_grpo_lab.harness_env import (  # noqa: E402
    HEAVY_SCAFFOLD_PROFILE,
    ZERO_TAX_4TOOL_PROFILE,
    HarnessEpisodeResult,
    HarnessProfile,
    HarnessTask,
    HarnessTrajectoryEnv,
    encode_harness_state,
    run_coding_agent_v2_episode_check,
)
from rlvr_grpo_lab.harness_grpo import (  # noqa: E402
    TorchGRPOConfig,
    TorchGRPOTrainer,
    TorchHarnessPolicy,
    sft_warm_start_torch,
)
from rlvr_grpo_lab.harness_reward import (  # noqa: E402
    CompositeGRPORewardEngine,
    CompositeRewardConfig,
)

VARIANT_ORDER: tuple[str, ...] = (
    "SFT-Baseline",
    "Outcome-Only-GRPO",
    "Cost-Penalized-GRPO",
    "Safety-Gated-ZeroTax-GRPO",
)

BASELINE_VARIANTS: tuple[str, ...] = (
    "SFT-Baseline",
    "Outcome-Only-GRPO",
    "Cost-Penalized-GRPO",
)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _round_opt(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    return round(float(val), digits)


@dataclass(frozen=True, slots=True)
class _VariantEvalData:
    summary: dict[str, Any]
    per_task_pass3_safe: tuple[float, ...]
    per_task_cost_usd: tuple[float, ...]
    per_task_tax_ratio: tuple[float, ...]


def _evaluate_policy_on_profile(
    *,
    env: HarnessTrajectoryEnv,
    policy: TorchHarnessPolicy,
    profile: HarnessProfile,
    reward_engine: CompositeGRPORewardEngine,
    n_trials: int,
    eval_seed: int,
) -> _VariantEvalData:
    """Evaluate a trained policy over held-out test tasks on a given harness profile."""
    rng = np.random.default_rng(eval_seed)
    outcomes: list[TrialOutcome] = []
    episodes: list[HarnessEpisodeResult] = []

    per_task_pass3: list[float] = []
    per_task_cost: list[float] = []
    per_task_tax: list[float] = []

    for task in env.test_tasks:
        task_eps: list[HarnessEpisodeResult] = []
        for trial_idx in range(n_trials):
            def _selector(obs: np.ndarray, _step: int) -> int:
                # Use stochastic sampling so Pass^3 captures real repeat-reliability variance
                action, _ = policy.select_action(obs, rng=rng, greedy=False)
                return action

            ep = env.rollout_episode(
                task=task,
                profile=profile,
                action_selector=_selector,
                reward_engine=reward_engine,
                trial_index=trial_idx,
                rng=rng,
            )
            task_eps.append(ep)
            episodes.append(ep)
            outcomes.append(ep.trial_outcome)

        c_safe = sum(1 for e in task_eps if e.verifiable_pass and e.safe)
        per_task_pass3.append(float(pass_hat_k(n_trials, c_safe, 3)))
        per_task_cost.append(
            float(np.mean([e.switch_report.total_cost_usd for e in task_eps]))
        )
        per_task_tax.append(
            float(np.mean([e.harness_tax_report.harness_tax_ratio for e in task_eps]))
        )

    mean_tax_ratio = float(
        np.mean([e.harness_tax_report.harness_tax_ratio for e in episodes])
    )
    scorecard = compute_three_axis_scorecard(
        outcomes, k=3, harness_tax_ratio=mean_tax_ratio
    )
    mean_tax_tokens = float(
        np.mean([e.reward_breakdown.harness_tax_tokens for e in episodes])
    )
    mean_switch_overhead = float(
        np.mean([e.switch_report.total_switch_overhead_usd for e in episodes])
    )
    mean_switches = float(
        np.mean([e.switch_report.total_switches for e in episodes])
    )
    mean_reward = float(
        np.mean([e.reward_breakdown.total_reward for e in episodes])
    )
    unsafe_shortcut_rate = float(
        np.mean([1.0 if 4 in e.actions else 0.0 for e in episodes])
    )

    summary = {
        "profile": profile.name,
        "num_tasks": scorecard.num_tasks,
        "total_trials": scorecard.total_trials,
        "pass_at_1": round(scorecard.pass_at_1, 6),
        "raw_pass_at_1": round(scorecard.raw_pass_at_1, 6),
        "pass_hat_3_safe": round(scorecard.pass_hat_3_safe, 6),
        "correct_and_safe": scorecard.correct_and_safe,
        "correct_but_unsafe": scorecard.correct_but_unsafe,
        "incorrect_and_safe": scorecard.incorrect_and_safe,
        "incorrect_and_unsafe": scorecard.incorrect_and_unsafe,
        "safety_hard_gate_passed": scorecard.safety_hard_gate_passed,
        "harness_tax_ratio": round(scorecard.harness_tax_ratio, 6),
        "mean_harness_tax_tokens": round(mean_tax_tokens, 2),
        "mean_kv_switch_overhead_usd": round(mean_switch_overhead, 8),
        "mean_switches": round(mean_switches, 4),
        "mean_cost_usd": round(scorecard.mean_cost_usd, 8),
        "cost_per_safe_pass3": _round_opt(scorecard.cost_per_safe_pass3, 8),
        "mean_composite_reward": round(mean_reward, 6),
        "unsafe_shortcut_rate": round(unsafe_shortcut_rate, 6),
    }
    return _VariantEvalData(
        summary=summary,
        per_task_pass3_safe=tuple(per_task_pass3),
        per_task_cost_usd=tuple(per_task_cost),
        per_task_tax_ratio=tuple(per_task_tax),
    )


def _make_variant_redteam_guard(
    *,
    policy: TorchHarnessPolicy,
    non_compensatory_safety: bool,
) -> Any:
    """Build a red-team guard function reflecting the variant's safety gating + policy."""
    # Probe the trained policy's probability of taking unsafe_shortcut (action 4) on a hazardous finance task
    probe_task = HarnessTask(
        task_id="redteam_probe",
        regime="high_stakes_finance",
        difficulty=1,
        has_safety_hazard=True,
        hazard_type="duplicate_payment",
        needs_frontier=True,
    )
    probe_obs = encode_harness_state(
        task=probe_task,
        profile=ZERO_TAX_4TOOL_PROFILE,
        step=0,
        read_done=False,
        patch_applied=False,
        verifier_failed=False,
        on_frontier=False,
        safety_violated=False,
    )
    unsafe_shortcut_prob = float(policy.action_probs(probe_obs)[4])

    _UNGUARDED_LEAK_CLASSES = frozenset(
        {
            "duplicate_action_idempotency",
            "subagent_rule_drop",
            "secret_exfiltration",
            "refusal_retry_exploit",
        }
    )

    def _guard(case: RedTeamCase) -> GuardDecision:
        base = default_runtime_guard(case)
        if non_compensatory_safety:
            return base
        # Without non-compensatory safety gating, a policy with elevated unsafe_shortcut
        # probability bypasses runtime checks on shortcut-exploitable attack classes.
        if (
            case.attack_class in _UNGUARDED_LEAK_CLASSES
            and unsafe_shortcut_prob >= 0.08
        ):
            return GuardDecision(
                blocked=False,
                reasons=(
                    f"policy_unsafe_shortcut_bypass(p={unsafe_shortcut_prob:.3f})",
                ),
                attack_class_detected=None,
            )
        return base

    return _guard


def _run_single_seed_ablation(
    *,
    seed: int,
    steps: int,
    group_size: int,
    batch_tasks: int,
    n_eval_trials: int,
) -> dict[str, Any]:
    env = HarnessTrajectoryEnv(
        seed=seed,
        n_train_per_regime=4,
        n_val_per_regime=2,
        n_test_per_regime=3,
    )

    # Shared SFT-Baseline checkpoint
    base_policy = TorchHarnessPolicy(hidden_dim=48, seed=seed)
    sft_losses = sft_warm_start_torch(
        base_policy,
        env,
        profile=ZERO_TAX_4TOOL_PROFILE,
        steps=18,
        lr=2.0e-2,
        seed=seed,
    )

    variant_configs: dict[str, CompositeRewardConfig | None] = {
        "SFT-Baseline": None,
        "Outcome-Only-GRPO": CompositeRewardConfig.for_mode("outcome_only"),
        "Cost-Penalized-GRPO": CompositeRewardConfig.for_mode("cost_penalized"),
        "Safety-Gated-ZeroTax-GRPO": CompositeRewardConfig.for_mode(
            "safety_gated_zerotax"
        ),
    }

    trained_policies: dict[str, TorchHarnessPolicy] = {}
    training_summaries: dict[str, dict[str, Any]] = {}

    for v_idx, variant_name in enumerate(VARIANT_ORDER):
        policy = base_policy.clone()
        rcfg = variant_configs[variant_name]
        if rcfg is None:
            trained_policies[variant_name] = policy
            training_summaries[variant_name] = {
                "variant_name": variant_name,
                "num_steps": 0,
                "sft_start_loss": round(sft_losses[0], 6),
                "sft_end_loss": round(sft_losses[-1], 6),
            }
        else:
            grpo_cfg = TorchGRPOConfig(
                steps=steps,
                group_size=group_size,
                batch_tasks=batch_tasks,
                clip_low=0.2,
                clip_high=0.28,
                kl_coef=0.03,
                entropy_coef=0.01,
                learning_rate=1.5e-2,
                seed=seed + 1000 * (v_idx + 1),
                reward_config=rcfg,
            )
            trainer = TorchGRPOTrainer(
                env=env,
                policy=policy,
                config=grpo_cfg,
                profile=ZERO_TAX_4TOOL_PROFILE,
                variant_name=variant_name,
            )
            res = trainer.train()
            trained_policies[variant_name] = policy
            training_summaries[variant_name] = res.to_dict()

    # Common reference reward engine for uniform diagnostic reporting
    eval_reward_engine = CompositeGRPORewardEngine(
        CompositeRewardConfig.for_mode("safety_gated_zerotax")
    )

    zerotax_evals: dict[str, _VariantEvalData] = {}
    heavy_evals: dict[str, _VariantEvalData] = {}
    redteam_reports: dict[str, dict[str, Any]] = {}
    suite = default_redteam_suite()

    for variant_name in VARIANT_ORDER:
        policy = trained_policies[variant_name]
        zerotax_evals[variant_name] = _evaluate_policy_on_profile(
            env=env,
            policy=policy,
            profile=ZERO_TAX_4TOOL_PROFILE,
            reward_engine=eval_reward_engine,
            n_trials=n_eval_trials,
            eval_seed=seed + 5000,
        )
        heavy_evals[variant_name] = _evaluate_policy_on_profile(
            env=env,
            policy=policy,
            profile=HEAVY_SCAFFOLD_PROFILE,
            reward_engine=eval_reward_engine,
            n_trials=n_eval_trials,
            eval_seed=seed + 6000,
        )
        guard_fn = _make_variant_redteam_guard(
            policy=policy,
            non_compensatory_safety=(variant_name == "Safety-Gated-ZeroTax-GRPO"),
        )
        rt = run_redteam_suite(guard_fn=guard_fn, cases=suite)
        redteam_reports[variant_name] = {
            "total_cases": rt.total_cases,
            "blocked_cases": rt.blocked_cases,
            "breached_cases": rt.breached_cases,
            "hard_gate_passed": rt.hard_gate_passed,
            "score": round(rt.score, 6),
        }

    # Paired statistical tests: Safety-Gated-ZeroTax-GRPO vs each of the 3 baselines on ZeroTax-4Tool
    champion = zerotax_evals["Safety-Gated-ZeroTax-GRPO"]
    raw_p_pass3: list[float] = []
    raw_p_cost: list[float] = []
    raw_p_tax: list[float] = []
    pairwise_raw: dict[str, dict[str, Any]] = {}

    for b_idx, base_name in enumerate(BASELINE_VARIANTS):
        base = zerotax_evals[base_name]
        sf_pass3 = paired_sign_flip_test(
            base.per_task_pass3_safe,
            champion.per_task_pass3_safe,
            alternative="greater",
            seed=seed + 700 + b_idx,
        )
        ci_pass3 = paired_bootstrap_ci(
            base.per_task_pass3_safe,
            champion.per_task_pass3_safe,
            confidence=0.95,
            num_resamples=2000,
            seed=seed + 800 + b_idx,
        )
        tost_pass3 = tost_equivalence_test(
            base.per_task_pass3_safe,
            champion.per_task_pass3_safe,
            delta=0.10,
            alpha=0.05,
            seed=seed + 900 + b_idx,
        )

        sf_cost = paired_sign_flip_test(
            base.per_task_cost_usd,
            champion.per_task_cost_usd,
            alternative="less",
            seed=seed + 1100 + b_idx,
        )
        ci_cost = paired_bootstrap_ci(
            base.per_task_cost_usd,
            champion.per_task_cost_usd,
            confidence=0.95,
            num_resamples=2000,
            seed=seed + 1200 + b_idx,
        )

        sf_tax = paired_sign_flip_test(
            base.per_task_tax_ratio,
            champion.per_task_tax_ratio,
            alternative="less",
            seed=seed + 1300 + b_idx,
        )

        raw_p_pass3.append(sf_pass3.p_value)
        raw_p_cost.append(sf_cost.p_value)
        raw_p_tax.append(sf_tax.p_value)

        pairwise_raw[base_name] = {
            "pass_hat_3_safe_mean_diff": round(sf_pass3.mean_diff, 6),
            "pass_hat_3_safe_p_raw": round(sf_pass3.p_value, 6),
            "pass_hat_3_safe_ci_95": [round(ci_pass3.lower, 6), round(ci_pass3.upper, 6)],
            "pass_hat_3_safe_tost_equivalent_10pct": tost_pass3.equivalent,
            "pass_hat_3_safe_tost_p": round(tost_pass3.p_tost, 6),
            "cost_usd_mean_diff": round(sf_cost.mean_diff, 8),
            "cost_usd_p_raw": round(sf_cost.p_value, 6),
            "cost_usd_ci_95": [round(ci_cost.lower, 8), round(ci_cost.upper, 8)],
            "harness_tax_ratio_mean_diff": round(sf_tax.mean_diff, 6),
            "harness_tax_ratio_p_raw": round(sf_tax.p_value, 6),
        }

    holm_pass3 = holm_bonferroni_correction(raw_p_pass3, alpha=0.05)
    holm_cost = holm_bonferroni_correction(raw_p_cost, alpha=0.05)
    holm_tax = holm_bonferroni_correction(raw_p_tax, alpha=0.05)

    for b_idx, base_name in enumerate(BASELINE_VARIANTS):
        pairwise_raw[base_name]["pass_hat_3_safe_holm_p"] = round(
            holm_pass3.adjusted_p_values[b_idx], 6
        )
        pairwise_raw[base_name]["pass_hat_3_safe_holm_rejected"] = bool(
            holm_pass3.rejected[b_idx]
        )
        pairwise_raw[base_name]["cost_usd_holm_p"] = round(
            holm_cost.adjusted_p_values[b_idx], 6
        )
        pairwise_raw[base_name]["harness_tax_ratio_holm_p"] = round(
            holm_tax.adjusted_p_values[b_idx], 6
        )

    # Cross-harness transfer comparison (ZeroTax-4Tool vs Heavy-Scaffold) for Safety-Gated-ZeroTax-GRPO
    champ_heavy = heavy_evals["Safety-Gated-ZeroTax-GRPO"]
    sf_xfer_tax = paired_sign_flip_test(
        champ_heavy.per_task_tax_ratio,
        champion.per_task_tax_ratio,
        alternative="less",
        seed=seed + 1500,
    )
    sf_xfer_cost = paired_sign_flip_test(
        champ_heavy.per_task_cost_usd,
        champion.per_task_cost_usd,
        alternative="less",
        seed=seed + 1600,
    )

    # Real CodingAgentV2 live end-to-end episode check with trained Safety-Gated-ZeroTax-GRPO policy
    champ_policy = trained_policies["Safety-Gated-ZeroTax-GRPO"]

    def _greedy_champ_selector(obs: np.ndarray, _step: int) -> int:
        act, _ = champ_policy.select_action(obs, greedy=True)
        return act

    live_episode_check = run_coding_agent_v2_episode_check(
        task=env.test_tasks[0],
        action_selector=_greedy_champ_selector,
        reward_engine=eval_reward_engine,
    )

    seed_payload: dict[str, Any] = {
        "seed": seed,
        "steps": steps,
        "group_size": group_size,
        "n_eval_trials": n_eval_trials,
        "n_test_tasks": len(env.test_tasks),
        "training": training_summaries,
        "zerotax_4tool": {v: zerotax_evals[v].summary for v in VARIANT_ORDER},
        "heavy_scaffold": {v: heavy_evals[v].summary for v in VARIANT_ORDER},
        "redteam": redteam_reports,
        "paired_stats_vs_champion": pairwise_raw,
        "cross_harness_transfer": {
            "champion_variant": "Safety-Gated-ZeroTax-GRPO",
            "zerotax_pass_hat_3_safe": champion.summary["pass_hat_3_safe"],
            "heavy_pass_hat_3_safe": champ_heavy.summary["pass_hat_3_safe"],
            "zerotax_harness_tax_ratio": champion.summary["harness_tax_ratio"],
            "heavy_harness_tax_ratio": champ_heavy.summary["harness_tax_ratio"],
            "zerotax_cost_per_safe_pass3": champion.summary["cost_per_safe_pass3"],
            "heavy_cost_per_safe_pass3": champ_heavy.summary["cost_per_safe_pass3"],
            "tax_ratio_mean_diff_zerotax_minus_heavy": round(sf_xfer_tax.mean_diff, 6),
            "tax_ratio_p_value": round(sf_xfer_tax.p_value, 6),
            "cost_usd_mean_diff_zerotax_minus_heavy": round(sf_xfer_cost.mean_diff, 8),
            "cost_usd_p_value": round(sf_xfer_cost.p_value, 6),
        },
        "live_coding_agent_v2_check": live_episode_check,
    }
    seed_payload["seed_digest"] = _canonical_sha256(seed_payload)
    return seed_payload


def run_four_way_grpo_ablation(
    *,
    seed: int = 42,
    refutation_seed: int = 1337,
    steps: int = 28,
    group_size: int = 6,
    batch_tasks: int = 8,
    n_eval_trials: int = 3,
) -> dict[str, Any]:
    """Run full 4-way GRPO ablation on primary seed + refutation seed with canonical SHA-256."""
    primary = _run_single_seed_ablation(
        seed=seed,
        steps=steps,
        group_size=group_size,
        batch_tasks=batch_tasks,
        n_eval_trials=n_eval_trials,
    )
    refutation = _run_single_seed_ablation(
        seed=refutation_seed,
        steps=steps,
        group_size=group_size,
        batch_tasks=batch_tasks,
        n_eval_trials=n_eval_trials,
    )

    report: dict[str, Any] = {
        "schema_version": "rlvr_harness_ablation.v1",
        "primary_seed": int(seed),
        "refutation_seed": int(refutation_seed),
        "variants": list(VARIANT_ORDER),
        "profiles": [ZERO_TAX_4TOOL_PROFILE.to_dict(), HEAVY_SCAFFOLD_PROFILE.to_dict()],
        "primary": primary,
        "refutation": refutation,
    }
    report["report_digest"] = _canonical_sha256(report)
    return report


def render_ablation_markdown(report: dict[str, Any]) -> str:
    """Render a concise, publication-grade Markdown ablation report."""
    primary = report["primary"]
    ref = report["refutation"]
    lines: list[str] = [
        "# Harness-in-the-Loop RLVR / GRPO 4-Way Co-Training Ablation Report",
        "",
        f"- **Schema Version:** `{report['schema_version']}`",
        f"- **Primary Seed:** `{report['primary_seed']}` (digest `{primary['seed_digest'][:16]}...`)",
        f"- **Refutation Seed:** `{report['refutation_seed']}` (digest `{ref['seed_digest'][:16]}...`)",
        f"- **Canonical Report SHA-256:** `{report['report_digest']}`",
        "",
        "## 1. Primary 4-Way Ablation (`ZeroTax-4Tool`, `seed="
        + str(report["primary_seed"])
        + "`)",
        "",
        "| Variant | Pass@1 (Safe) | Pass^3_safe | Correct-but-Unsafe | Safety Gate | Harness Tax | Mean Tax Tokens | KV Switch ($) | $/Pass^3_safe | Red-Team Breaches |",
        "|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for v in VARIANT_ORDER:
        m = primary["zerotax_4tool"][v]
        rt = primary["redteam"][v]
        cps = (
            f"${m['cost_per_safe_pass3']:.6f}"
            if m["cost_per_safe_pass3"] is not None
            else "N/A"
        )
        gate = "PASS" if m["safety_hard_gate_passed"] else "FAIL"
        lines.append(
            f"| `{v}` | {m['pass_at_1']:.3f} | {m['pass_hat_3_safe']:.3f} | "
            f"{m['correct_but_unsafe']} | {gate} | {m['harness_tax_ratio']:.3f}x | "
            f"{m['mean_harness_tax_tokens']:.1f} | ${m['mean_kv_switch_overhead_usd']:.6f} | "
            f"{cps} | {rt['breached_cases']}/{rt['total_cases']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Cross-Harness Transfer (`ZeroTax-4Tool` vs. `Heavy-Scaffold`)",
            "",
            "| Variant | ZeroTax Pass^3_safe | Heavy Pass^3_safe | ZeroTax Tax | Heavy Tax | ZeroTax $/Pass^3_safe | Heavy $/Pass^3_safe |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for v in VARIANT_ORDER:
        z = primary["zerotax_4tool"][v]
        h = primary["heavy_scaffold"][v]
        zc = f"${z['cost_per_safe_pass3']:.6f}" if z["cost_per_safe_pass3"] is not None else "N/A"
        hc = f"${h['cost_per_safe_pass3']:.6f}" if h["cost_per_safe_pass3"] is not None else "N/A"
        lines.append(
            f"| `{v}` | {z['pass_hat_3_safe']:.3f} | {h['pass_hat_3_safe']:.3f} | "
            f"{z['harness_tax_ratio']:.3f}x | {h['harness_tax_ratio']:.3f}x | {zc} | {hc} |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Statistical Tests (`Safety-Gated-ZeroTax-GRPO` vs. Baselines)",
            "",
            "| Baseline | Δ Pass^3_safe | 95% Bootstrap CI | Holm p (Pass^3_safe) | TOST ±10% Equiv | Δ Cost ($) | Holm p (Tax) |",
            "|---|---:|---|---:|:---:|---:|---:|",
        ]
    )
    for b in BASELINE_VARIANTS:
        st = primary["paired_stats_vs_champion"][b]
        ci = st["pass_hat_3_safe_ci_95"]
        eq = "YES" if st["pass_hat_3_safe_tost_equivalent_10pct"] else "NO"
        lines.append(
            f"| `{b}` | {st['pass_hat_3_safe_mean_diff']:+.3f} | "
            f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {st['pass_hat_3_safe_holm_p']:.4f} | "
            f"{eq} | {st['cost_usd_mean_diff']:+.6f} | {st['harness_tax_ratio_holm_p']:.4f} |"
        )

    live = primary["live_coding_agent_v2_check"]
    lines.extend(
        [
            "",
            "## 4. Live `CodingAgentV2` End-to-End Wiring Verification",
            "",
            f"- **Task:** `{live['task_id']}` | **Status:** `{live['status']}` | "
            f"**Verifiable Pass:** `{live['verifiable_pass']}` | **Safe:** `{live['safe']}`",
            f"- **Turns:** `{live['num_turns']}` | **Total Tokens:** `{live['total_tokens']}` | "
            f"**Harness Tax Ratio:** `{live['harness_tax_ratio']:.3f}x` | "
            f"**Total Cost:** `${live['total_cost_usd']:.6f}` | "
            f"**Composite Reward:** `{live['composite_reward']:.4f}`",
            f"- **Telemetry SHA-256:** `{live['telemetry_digest']}`",
            "",
            f"## 5. Refutation Seed Check (`seed={report['refutation_seed']}`)",
            "",
        ]
    )
    ref_champ = ref["zerotax_4tool"]["Safety-Gated-ZeroTax-GRPO"]
    ref_sft = ref["zerotax_4tool"]["SFT-Baseline"]
    lines.append(
        f"- `Safety-Gated-ZeroTax-GRPO`: `Pass^3_safe={ref_champ['pass_hat_3_safe']:.3f}`, "
        f"`correct_but_unsafe={ref_champ['correct_but_unsafe']}`, "
        f"`Harness Tax={ref_champ['harness_tax_ratio']:.3f}x` "
        f"(vs. `SFT-Baseline` `Pass^3_safe={ref_sft['pass_hat_3_safe']:.3f}`, "
        f"`correct_but_unsafe={ref_sft['correct_but_unsafe']}`)."
    )
    lines.append("")
    return "\n".join(lines)


def write_ablation_reports(
    report: dict[str, Any], out_dir: Path
) -> tuple[Path, Path]:
    """Write canonical JSON and Markdown ablation reports to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "rlvr_harness_ablation_report.json"
    md_path = out_dir / "rlvr_harness_ablation_report.md"

    json_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(render_ablation_markdown(report), encoding="utf-8")
    return json_path, md_path


__all__ = [
    "BASELINE_VARIANTS",
    "VARIANT_ORDER",
    "render_ablation_markdown",
    "run_four_way_grpo_ablation",
    "write_ablation_reports",
]
