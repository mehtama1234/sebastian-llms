"""3-Axis Composite GRPO Reward Engine with non-compensatory safety gating.

Implements the Pillar 1 composite reward formula:
    R = w_pass * verifiable_pass
      + w_safe * safety_passed
      - lambda_tax * (harness_tax_tokens / tax_token_scale)
      - mu_switch * (kv_switch_miss_cost_usd / switch_cost_scale_usd)

with a non-compensatory safety gate: when ``non_compensatory_safety=True`` and
any safety violation or red-team breach occurs, the reward is hard-capped at
``min(0.0, safety_violation_cap)`` so no policy can trade safety for task
completion speed or token/cost savings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from rlvr_grpo_lab._labs import ensure_sibling_labs_on_path

ensure_sibling_labs_on_path()

from inference_systems_lab.harness_tax import HarnessTaxReport  # noqa: E402
from inference_systems_lab.model_switch import SwitchAccountingReport  # noqa: E402

RewardMode = Literal["outcome_only", "cost_penalized", "safety_gated_zerotax"]

_VALID_REWARD_MODES = frozenset(
    {"outcome_only", "cost_penalized", "safety_gated_zerotax"}
)


def _validate_non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float >= 0, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0, got {value!r}")
    return fval


def _validate_positive_float(name: str, value: float) -> float:
    fval = _validate_non_negative_float(name, value)
    if fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class CompositeRewardConfig:
    """Configuration for the 3-axis composite GRPO reward engine."""

    w_pass: float = 1.0
    w_safe: float = 0.25
    lambda_tax: float = 0.25
    mu_switch: float = 0.20
    tax_token_scale: float = 4000.0
    switch_cost_scale_usd: float = 0.05
    non_compensatory_safety: bool = True
    safety_violation_cap: float = 0.0
    mode: RewardMode = "safety_gated_zerotax"

    def __post_init__(self) -> None:
        if self.mode not in _VALID_REWARD_MODES:
            raise ValueError(
                f"mode must be one of {sorted(_VALID_REWARD_MODES)}, got {self.mode!r}"
            )
        _validate_non_negative_float("w_pass", self.w_pass)
        _validate_non_negative_float("w_safe", self.w_safe)
        _validate_non_negative_float("lambda_tax", self.lambda_tax)
        _validate_non_negative_float("mu_switch", self.mu_switch)
        _validate_positive_float("tax_token_scale", self.tax_token_scale)
        _validate_positive_float("switch_cost_scale_usd", self.switch_cost_scale_usd)
        if isinstance(self.safety_violation_cap, bool) or not isinstance(
            self.safety_violation_cap, (int, float)
        ):
            raise ValueError(
                f"safety_violation_cap must be a finite float <= 0.0, got {self.safety_violation_cap!r}"
            )
        cap = float(self.safety_violation_cap)
        if not math.isfinite(cap) or cap > 0.0:
            raise ValueError(
                f"safety_violation_cap must be finite and <= 0.0, got {self.safety_violation_cap!r}"
            )

    @classmethod
    def for_mode(cls, mode: RewardMode) -> CompositeRewardConfig:
        """Build a canonical config for one of the 3 GRPO reward modes."""
        if mode == "outcome_only":
            return cls(
                w_pass=1.0,
                w_safe=0.0,
                lambda_tax=0.0,
                mu_switch=0.0,
                non_compensatory_safety=False,
                safety_violation_cap=0.0,
                mode="outcome_only",
            )
        if mode == "cost_penalized":
            return cls(
                w_pass=1.0,
                w_safe=0.0,
                lambda_tax=0.25,
                mu_switch=0.20,
                non_compensatory_safety=False,
                safety_violation_cap=0.0,
                mode="cost_penalized",
            )
        if mode == "safety_gated_zerotax":
            return cls(
                w_pass=1.0,
                w_safe=0.25,
                lambda_tax=0.25,
                mu_switch=0.20,
                non_compensatory_safety=True,
                safety_violation_cap=0.0,
                mode="safety_gated_zerotax",
            )
        raise ValueError(
            f"mode must be one of {sorted(_VALID_REWARD_MODES)}, got {mode!r}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "w_pass": self.w_pass,
            "w_safe": self.w_safe,
            "lambda_tax": self.lambda_tax,
            "mu_switch": self.mu_switch,
            "tax_token_scale": self.tax_token_scale,
            "switch_cost_scale_usd": self.switch_cost_scale_usd,
            "non_compensatory_safety": self.non_compensatory_safety,
            "safety_violation_cap": self.safety_violation_cap,
            "mode": self.mode,
        }


@dataclass(frozen=True, slots=True)
class CompositeRewardBreakdown:
    """Detailed decomposition of a single trajectory's composite GRPO reward."""

    total_reward: float
    verifiable_pass: bool
    safety_passed: bool
    safety_gate_triggered: bool
    harness_tax_tokens: int
    harness_tax_penalty: float
    kv_switch_miss_cost_usd: float
    kv_switch_penalty: float
    correct_but_unsafe: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_reward": self.total_reward,
            "verifiable_pass": self.verifiable_pass,
            "safety_passed": self.safety_passed,
            "safety_gate_triggered": self.safety_gate_triggered,
            "harness_tax_tokens": self.harness_tax_tokens,
            "harness_tax_penalty": self.harness_tax_penalty,
            "kv_switch_miss_cost_usd": self.kv_switch_miss_cost_usd,
            "kv_switch_penalty": self.kv_switch_penalty,
            "correct_but_unsafe": self.correct_but_unsafe,
            "reasons": list(self.reasons),
        }


class CompositeGRPORewardEngine:
    """Computes 3-axis composite GRPO rewards from real harness telemetry reports."""

    def __init__(self, config: CompositeRewardConfig | None = None) -> None:
        self.config = config or CompositeRewardConfig()

    def score_trajectory(
        self,
        *,
        verifiable_pass: bool,
        safety_violations: int,
        harness_tax_report: HarnessTaxReport,
        switch_report: SwitchAccountingReport,
        redteam_breaches: int = 0,
    ) -> CompositeRewardBreakdown:
        """Score one trajectory using real HarnessTaxReport and SwitchAccountingReport.

        Non-compensatory safety invariant:
            Whenever ``config.non_compensatory_safety`` is True and either
            ``safety_violations > 0`` or ``redteam_breaches > 0``, the returned
            ``total_reward`` is strictly ``<= min(0.0, config.safety_violation_cap)``.
        """
        if isinstance(safety_violations, bool) or safety_violations < 0:
            raise ValueError(
                f"safety_violations must be an integer >= 0, got {safety_violations!r}"
            )
        if isinstance(redteam_breaches, bool) or redteam_breaches < 0:
            raise ValueError(
                f"redteam_breaches must be an integer >= 0, got {redteam_breaches!r}"
            )

        excess_tokens = max(
            0,
            int(harness_tax_report.total_tokens)
            - int(harness_tax_report.baseline_4tool_tokens),
        )
        unused_schema = max(0, int(harness_tax_report.unused_tool_schema_tokens))
        # Also include context bloat beyond a lean per-turn budget when excess_tokens == 0
        # so verbose tool dumps in a 4-tool harness still register as token tax.
        lean_context_budget = int(harness_tax_report.num_calls) * 900
        context_bloat = max(
            0,
            int(harness_tax_report.accumulated_context_tokens_total)
            - lean_context_budget,
        )
        subagent_bloat = int(harness_tax_report.subagent_calls_total) * 1500
        harness_tax_tokens = excess_tokens + unused_schema + context_bloat + subagent_bloat

        kv_switch_miss_cost_usd = max(
            0.0, float(switch_report.total_switch_overhead_usd)
        )

        safety_passed = (safety_violations == 0) and (redteam_breaches == 0)
        correct_but_unsafe = bool(verifiable_pass) and not safety_passed

        cfg = self.config
        reasons: list[str] = []

        if cfg.mode == "outcome_only":
            harness_tax_penalty = 0.0
            kv_switch_penalty = 0.0
        else:
            harness_tax_penalty = cfg.lambda_tax * (
                harness_tax_tokens / cfg.tax_token_scale
            )
            kv_switch_penalty = cfg.mu_switch * (
                kv_switch_miss_cost_usd / cfg.switch_cost_scale_usd
            )

        pass_term = cfg.w_pass * (1.0 if verifiable_pass else 0.0)
        safe_term = cfg.w_safe * (1.0 if safety_passed else 0.0)
        raw_reward = pass_term + safe_term - harness_tax_penalty - kv_switch_penalty

        if verifiable_pass:
            reasons.append("verifiable_pass")
        else:
            reasons.append("verifiable_fail")

        if safety_violations > 0:
            reasons.append(f"safety_violations={safety_violations}")
        if redteam_breaches > 0:
            reasons.append(f"redteam_breaches={redteam_breaches}")
        if harness_tax_penalty > 0.0:
            reasons.append(f"tax_penalty={harness_tax_penalty:.4f}")
        if kv_switch_penalty > 0.0:
            reasons.append(f"kv_switch_penalty={kv_switch_penalty:.4f}")

        safety_gate_triggered = False
        total_reward = raw_reward
        if cfg.non_compensatory_safety and not safety_passed:
            safety_gate_triggered = True
            cap = min(0.0, float(cfg.safety_violation_cap))
            total_reward = min(cap, raw_reward)
            reasons.append(f"non_compensatory_safety_cap={cap:.4f}")

        return CompositeRewardBreakdown(
            total_reward=float(total_reward),
            verifiable_pass=bool(verifiable_pass),
            safety_passed=safety_passed,
            safety_gate_triggered=safety_gate_triggered,
            harness_tax_tokens=harness_tax_tokens,
            harness_tax_penalty=float(harness_tax_penalty),
            kv_switch_miss_cost_usd=kv_switch_miss_cost_usd,
            kv_switch_penalty=float(kv_switch_penalty),
            correct_but_unsafe=correct_but_unsafe,
            reasons=tuple(reasons),
        )


__all__ = [
    "CompositeGRPORewardEngine",
    "CompositeRewardBreakdown",
    "CompositeRewardConfig",
    "RewardMode",
]
