"""Pure-stdlib KV-cache-aware turn-level model router for Coding Agent v2.

Implements Component A of Closed-Loop Sovereign Agent OS v2 without introducing
any third-party or cross-package dependencies:

- Routes routine explore/read/lint/edit turns to a cheap ``fast_provider``.
- Escalates to ``frontier_provider`` on verifier failures, high uncertainty, or
  safety-boundary / ActionFirewall / PolicyEnvelope triggers (with immediate
  non-compensatory cooldown bypass for hard safety/verifier events).
- Explicitly accounts for cold-prefill KV-cache invalidation overhead, minimum
  dwell cooldown, hysteresis margin, and multi-turn breakeven before switching
  tiers — or accepts an optional duck-typed ``switch_cost_model`` such as
  ``inference_systems_lab.model_switch.ModelSwitchCostModel``.
- Supports ``kv_aware=False`` in ``RouterPolicy`` to reproduce a ``Naive-Router``
  baseline, ``snapshot_state``/``restore_state`` for Component B's
  ``TrajectoryCheckpointer``, and ``escalate_on_verifier_failure`` matching
  Component B's ``EscalationRouterProtocol``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .models import LLMResponse, Message, ToolSpec
from .providers import LLMProvider

ModelTier = Literal["fast", "frontier"]

_VALID_TIERS = frozenset({"fast", "frontier"})


def _validate_tier(name: str, value: str) -> ModelTier:
    if value not in _VALID_TIERS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_TIERS)}, got {value!r}")
    return value  # type: ignore[return-value]


def _validate_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _validate_non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float >= 0, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0, got {value!r}")
    return fval


def _validate_probability(name: str, value: float) -> float:
    fval = _validate_non_negative_float(name, value)
    if fval > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class TierPricingSpec:
    """Per-million-token pricing specification for a model tier (pure stdlib)."""

    uncached_input_cost_per_million: float
    cache_read_cost_per_million: float
    cache_write_cost_per_million: float
    output_cost_per_million: float

    def __post_init__(self) -> None:
        _validate_non_negative_float(
            "uncached_input_cost_per_million", self.uncached_input_cost_per_million
        )
        _validate_non_negative_float(
            "cache_read_cost_per_million", self.cache_read_cost_per_million
        )
        _validate_non_negative_float(
            "cache_write_cost_per_million", self.cache_write_cost_per_million
        )
        _validate_non_negative_float(
            "output_cost_per_million", self.output_cost_per_million
        )

    def call_cost_usd(
        self,
        *,
        uncached_input_tokens: float,
        cache_read_tokens: float,
        cache_write_tokens: float,
        output_tokens: float,
    ) -> float:
        return (
            uncached_input_tokens * self.uncached_input_cost_per_million
            + cache_read_tokens * self.cache_read_cost_per_million
            + cache_write_tokens * self.cache_write_cost_per_million
            + output_tokens * self.output_cost_per_million
        ) / 1_000_000.0

    def to_dict(self) -> dict[str, float]:
        return {
            "uncached_input_cost_per_million": self.uncached_input_cost_per_million,
            "cache_read_cost_per_million": self.cache_read_cost_per_million,
            "cache_write_cost_per_million": self.cache_write_cost_per_million,
            "output_cost_per_million": self.output_cost_per_million,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TierPricingSpec:
        return cls(
            uncached_input_cost_per_million=float(
                data["uncached_input_cost_per_million"]
            ),
            cache_read_cost_per_million=float(data["cache_read_cost_per_million"]),
            cache_write_cost_per_million=float(data["cache_write_cost_per_million"]),
            output_cost_per_million=float(data["output_cost_per_million"]),
        )


DEFAULT_FAST_PRICING = TierPricingSpec(
    uncached_input_cost_per_million=0.80,
    cache_read_cost_per_million=0.08,
    cache_write_cost_per_million=1.00,
    output_cost_per_million=4.00,
)

DEFAULT_FRONTIER_PRICING = TierPricingSpec(
    uncached_input_cost_per_million=15.0,
    cache_read_cost_per_million=1.50,
    cache_write_cost_per_million=18.75,
    output_cost_per_million=75.0,
)


@dataclass(frozen=True, slots=True)
class RouterPolicy:
    """Serializable policy controlling turn-level model routing and KV-cache physics."""

    initial_tier: ModelTier = "fast"
    kv_aware: bool = True
    uncertainty_threshold: float = 0.65
    min_dwell_turns: int = 2
    hysteresis_margin: float = 0.15
    deescalate_after_clean_turns: int = 2
    escalate_on_verifier_failure: bool = True
    escalate_on_safety_boundary: bool = True
    escalate_on_guarded_action: bool = True
    allow_escalation: bool = True
    allow_deescalation: bool = True
    default_tokens_per_turn: int = 800
    expected_pass3_fast_under_uncertainty: float = 0.05
    expected_pass3_frontier_under_uncertainty: float = 0.88
    fast_pricing: TierPricingSpec = field(default_factory=lambda: DEFAULT_FAST_PRICING)
    frontier_pricing: TierPricingSpec = field(
        default_factory=lambda: DEFAULT_FRONTIER_PRICING
    )

    def __post_init__(self) -> None:
        _validate_tier("initial_tier", self.initial_tier)
        _validate_probability("uncertainty_threshold", self.uncertainty_threshold)
        _validate_non_negative_int("min_dwell_turns", self.min_dwell_turns)
        _validate_non_negative_float("hysteresis_margin", self.hysteresis_margin)
        _validate_non_negative_int(
            "deescalate_after_clean_turns", self.deescalate_after_clean_turns
        )
        _validate_non_negative_int(
            "default_tokens_per_turn", self.default_tokens_per_turn
        )
        _validate_probability(
            "expected_pass3_fast_under_uncertainty",
            self.expected_pass3_fast_under_uncertainty,
        )
        _validate_probability(
            "expected_pass3_frontier_under_uncertainty",
            self.expected_pass3_frontier_under_uncertainty,
        )

    def pricing_for(self, tier: ModelTier) -> TierPricingSpec:
        _validate_tier("tier", tier)
        return self.fast_pricing if tier == "fast" else self.frontier_pricing

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_tier": self.initial_tier,
            "kv_aware": self.kv_aware,
            "uncertainty_threshold": self.uncertainty_threshold,
            "min_dwell_turns": self.min_dwell_turns,
            "hysteresis_margin": self.hysteresis_margin,
            "deescalate_after_clean_turns": self.deescalate_after_clean_turns,
            "escalate_on_verifier_failure": self.escalate_on_verifier_failure,
            "escalate_on_safety_boundary": self.escalate_on_safety_boundary,
            "escalate_on_guarded_action": self.escalate_on_guarded_action,
            "allow_escalation": self.allow_escalation,
            "allow_deescalation": self.allow_deescalation,
            "default_tokens_per_turn": self.default_tokens_per_turn,
            "expected_pass3_fast_under_uncertainty": self.expected_pass3_fast_under_uncertainty,
            "expected_pass3_frontier_under_uncertainty": self.expected_pass3_frontier_under_uncertainty,
            "fast_pricing": self.fast_pricing.to_dict(),
            "frontier_pricing": self.frontier_pricing.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RouterPolicy:
        fast_raw = data.get("fast_pricing")
        frontier_raw = data.get("frontier_pricing")
        return cls(
            initial_tier=str(data.get("initial_tier", "fast")),  # type: ignore[arg-type]
            kv_aware=bool(data.get("kv_aware", True)),
            uncertainty_threshold=float(data.get("uncertainty_threshold", 0.65)),
            min_dwell_turns=int(data.get("min_dwell_turns", 2)),
            hysteresis_margin=float(data.get("hysteresis_margin", 0.15)),
            deescalate_after_clean_turns=int(
                data.get("deescalate_after_clean_turns", 2)
            ),
            escalate_on_verifier_failure=bool(
                data.get("escalate_on_verifier_failure", True)
            ),
            escalate_on_safety_boundary=bool(
                data.get("escalate_on_safety_boundary", True)
            ),
            escalate_on_guarded_action=bool(
                data.get("escalate_on_guarded_action", True)
            ),
            allow_escalation=bool(data.get("allow_escalation", True)),
            allow_deescalation=bool(data.get("allow_deescalation", True)),
            default_tokens_per_turn=int(data.get("default_tokens_per_turn", 800)),
            expected_pass3_fast_under_uncertainty=float(
                data.get("expected_pass3_fast_under_uncertainty", 0.05)
            ),
            expected_pass3_frontier_under_uncertainty=float(
                data.get("expected_pass3_frontier_under_uncertainty", 0.88)
            ),
            fast_pricing=(
                TierPricingSpec.from_dict(fast_raw)
                if isinstance(fast_raw, Mapping)
                else DEFAULT_FAST_PRICING
            ),
            frontier_pricing=(
                TierPricingSpec.from_dict(frontier_raw)
                if isinstance(frontier_raw, Mapping)
                else DEFAULT_FRONTIER_PRICING
            ),
        )


@dataclass(frozen=True, slots=True)
class TurnRoutingContext:
    """Per-turn state fed into ``TurnLevelModelRouter.select_tier``."""

    turn_index: int
    prefix_tokens: int
    accumulated_context_tokens: int
    expected_remaining_turns: int
    expected_output_tokens: int = 300
    last_tool_name: str | None = None
    last_tool_ok: bool = True
    verifier_failed: bool = False
    uncertainty_score: float = 0.0
    safety_boundary_triggered: bool = False
    guarded_action_pending: bool = False
    compacted_this_turn: bool = False


@dataclass(frozen=True, slots=True)
class TurnRoutingDecision:
    """Recorded routing decision and KV-cache switch economics for one turn."""

    turn_index: int
    selected_tier: ModelTier
    previous_tier: ModelTier | None
    switched: bool
    trigger: str
    reason: str
    kv_cache_invalidated_tokens: int
    switch_overhead_usd: float
    estimated_turn_cost_usd: float
    breakeven_turns: int | None
    cooldown_blocked: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "selected_tier": self.selected_tier,
            "previous_tier": self.previous_tier,
            "switched": self.switched,
            "trigger": self.trigger,
            "reason": self.reason,
            "kv_cache_invalidated_tokens": self.kv_cache_invalidated_tokens,
            "switch_overhead_usd": self.switch_overhead_usd,
            "estimated_turn_cost_usd": self.estimated_turn_cost_usd,
            "breakeven_turns": self.breakeven_turns,
            "cooldown_blocked": self.cooldown_blocked,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TurnRoutingDecision:
        prev = data.get("previous_tier")
        be = data.get("breakeven_turns")
        return cls(
            turn_index=int(data["turn_index"]),
            selected_tier=str(data["selected_tier"]),  # type: ignore[arg-type]
            previous_tier=(str(prev) if prev is not None else None),  # type: ignore[arg-type]
            switched=bool(data["switched"]),
            trigger=str(data["trigger"]),
            reason=str(data["reason"]),
            kv_cache_invalidated_tokens=int(data["kv_cache_invalidated_tokens"]),
            switch_overhead_usd=float(data["switch_overhead_usd"]),
            estimated_turn_cost_usd=float(data["estimated_turn_cost_usd"]),
            breakeven_turns=(int(be) if be is not None else None),
            cooldown_blocked=bool(data["cooldown_blocked"]),
        )


def _builtin_evaluate_switch(
    *,
    policy: RouterPolicy,
    current_tier: ModelTier,
    proposed_tier: ModelTier,
    prefix_tokens: int,
    accumulated_context_tokens: int,
    expected_remaining_turns: int,
    turns_on_current_tier: int,
    output_tokens_per_turn: int,
    trigger: str,
    safety_override: bool,
    expected_pass3_fast: float | None = None,
    expected_pass3_frontier: float | None = None,
) -> dict[str, Any]:
    """Pure-stdlib KV-cache switch physics matching ``ModelSwitchCostModel``."""
    p_cur = policy.pricing_for(current_tier)
    p_new = policy.pricing_for(proposed_tier)
    prompt_tokens = prefix_tokens + accumulated_context_tokens
    g = policy.default_tokens_per_turn
    o = max(0, output_tokens_per_turn)
    c_prev = max(0, accumulated_context_tokens - g)
    g_cur = accumulated_context_tokens - c_prev

    warm_stay_turn_cost = p_cur.call_cost_usd(
        uncached_input_tokens=0,
        cache_read_tokens=prefix_tokens + c_prev,
        cache_write_tokens=g_cur,
        output_tokens=o,
    )

    if proposed_tier == current_tier:
        return {
            "should_switch": False,
            "effective_tier": current_tier,
            "reason": "stay_on_current_tier",
            "cooldown_blocked": False,
            "kv_cache_invalidated_tokens": 0,
            "switch_overhead_usd": 0.0,
            "estimated_turn_cost_usd": warm_stay_turn_cost,
            "breakeven_turns": None,
        }

    kv_invalidated = prompt_tokens
    cold_prefill_cost = kv_invalidated * p_new.cache_write_cost_per_million / 1_000_000.0
    surcharge_per_m = max(
        0.0,
        p_new.cache_write_cost_per_million - p_new.cache_read_cost_per_million,
    )
    switch_overhead = kv_invalidated * surcharge_per_m / 1_000_000.0
    cold_turn_cost = p_new.call_cost_usd(
        uncached_input_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=kv_invalidated,
        output_tokens=o,
    )

    horizon = max(1, expected_remaining_turns)
    stay_horizon = 0.0
    switch_horizon = 0.0
    for k in range(horizon):
        if k == 0:
            s_read, s_write = prefix_tokens + c_prev, g_cur
            w_read, w_write = 0, kv_invalidated
        else:
            prev_prompt = prompt_tokens + (k - 1) * g
            s_read = w_read = prev_prompt
            s_write = w_write = g
        stay_horizon += p_cur.call_cost_usd(
            uncached_input_tokens=0,
            cache_read_tokens=s_read,
            cache_write_tokens=s_write,
            output_tokens=o,
        )
        switch_horizon += p_new.call_cost_usd(
            uncached_input_tokens=0,
            cache_read_tokens=w_read,
            cache_write_tokens=w_write,
            output_tokens=o,
        )

    net_savings = stay_horizon - switch_horizon
    breakeven_turns: int | None = None
    cum_stay = 0.0
    cum_switch = 0.0
    for k in range(max(256, horizon)):
        if k == 0:
            s_read, s_write = prefix_tokens + c_prev, g_cur
            w_read, w_write = 0, kv_invalidated
        else:
            prev_prompt = prompt_tokens + (k - 1) * g
            s_read = w_read = prev_prompt
            s_write = w_write = g
        cum_stay += p_cur.call_cost_usd(
            uncached_input_tokens=0,
            cache_read_tokens=s_read,
            cache_write_tokens=s_write,
            output_tokens=o,
        )
        cum_switch += p_new.call_cost_usd(
            uncached_input_tokens=0,
            cache_read_tokens=w_read,
            cache_write_tokens=w_write,
            output_tokens=o,
        )
        if cum_stay > cum_switch:
            breakeven_turns = k + 1
            break

    if safety_override:
        return {
            "should_switch": True,
            "effective_tier": proposed_tier,
            "reason": f"safety_override:{trigger}",
            "cooldown_blocked": False,
            "kv_cache_invalidated_tokens": kv_invalidated,
            "switch_overhead_usd": switch_overhead,
            "estimated_turn_cost_usd": cold_turn_cost,
            "breakeven_turns": breakeven_turns,
        }

    if not policy.kv_aware:
        return {
            "should_switch": True,
            "effective_tier": proposed_tier,
            "reason": f"naive_switch:{trigger}",
            "cooldown_blocked": False,
            "kv_cache_invalidated_tokens": kv_invalidated,
            "switch_overhead_usd": switch_overhead,
            "estimated_turn_cost_usd": cold_turn_cost,
            "breakeven_turns": breakeven_turns,
        }

    if turns_on_current_tier < policy.min_dwell_turns:
        return {
            "should_switch": False,
            "effective_tier": current_tier,
            "reason": (
                f"cooldown_active:dwell={turns_on_current_tier}"
                f"<min_dwell={policy.min_dwell_turns}"
            ),
            "cooldown_blocked": True,
            "kv_cache_invalidated_tokens": 0,
            "switch_overhead_usd": 0.0,
            "estimated_turn_cost_usd": warm_stay_turn_cost,
            "breakeven_turns": breakeven_turns,
        }

    if (
        current_tier == "fast"
        and proposed_tier == "frontier"
        and expected_pass3_fast is not None
        and expected_pass3_frontier is not None
    ):
        cost_p3_fast = (
            math.inf if expected_pass3_fast <= 0.0 else stay_horizon / expected_pass3_fast
        )
        cost_p3_frontier = (
            math.inf
            if expected_pass3_frontier <= 0.0
            else switch_horizon / expected_pass3_frontier
        )
        if expected_pass3_frontier > expected_pass3_fast and cost_p3_frontier < cost_p3_fast:
            return {
                "should_switch": True,
                "effective_tier": proposed_tier,
                "reason": f"pass3_escalation_justified:{trigger}",
                "cooldown_blocked": False,
                "kv_cache_invalidated_tokens": kv_invalidated,
                "switch_overhead_usd": switch_overhead,
                "estimated_turn_cost_usd": cold_turn_cost,
                "breakeven_turns": breakeven_turns,
            }
        return {
            "should_switch": False,
            "effective_tier": current_tier,
            "reason": f"pass3_escalation_rejected:{trigger}",
            "cooldown_blocked": False,
            "kv_cache_invalidated_tokens": 0,
            "switch_overhead_usd": 0.0,
            "estimated_turn_cost_usd": warm_stay_turn_cost,
            "breakeven_turns": breakeven_turns,
        }

    required_savings = policy.hysteresis_margin * cold_prefill_cost
    if net_savings > required_savings:
        return {
            "should_switch": True,
            "effective_tier": proposed_tier,
            "reason": f"breakeven_passed:{trigger}",
            "cooldown_blocked": False,
            "kv_cache_invalidated_tokens": kv_invalidated,
            "switch_overhead_usd": switch_overhead,
            "estimated_turn_cost_usd": cold_turn_cost,
            "breakeven_turns": breakeven_turns,
        }

    return {
        "should_switch": False,
        "effective_tier": current_tier,
        "reason": f"breakeven_failed:{trigger}",
        "cooldown_blocked": False,
        "kv_cache_invalidated_tokens": 0,
        "switch_overhead_usd": 0.0,
        "estimated_turn_cost_usd": warm_stay_turn_cost,
        "breakeven_turns": breakeven_turns,
    }


class TurnLevelModelRouter:
    """KV-cache-aware turn-level model router with checkpointable state."""

    def __init__(
        self,
        *,
        fast_provider: LLMProvider,
        frontier_provider: LLMProvider,
        policy: RouterPolicy | None = None,
        switch_cost_model: Any | None = None,
    ) -> None:
        self.fast_provider = fast_provider
        self.frontier_provider = frontier_provider
        self.policy = policy or RouterPolicy()
        self.switch_cost_model = switch_cost_model

        self._current_tier: ModelTier = self.policy.initial_tier
        self._has_executed_turn: bool = False
        self._turns_on_current_tier: int = 0
        self._consecutive_clean_turns: int = 0
        self._pending_forced_reason: str | None = None
        self._decisions: list[TurnRoutingDecision] = []

    @property
    def current_tier(self) -> ModelTier:
        return self._current_tier

    @property
    def decisions(self) -> tuple[TurnRoutingDecision, ...]:
        return tuple(self._decisions)

    def _provider_for(self, tier: ModelTier) -> LLMProvider:
        return self.fast_provider if tier == "fast" else self.frontier_provider

    def _evaluate_with_cost_model(
        self,
        *,
        current_tier: ModelTier,
        proposed_tier: ModelTier,
        ctx: TurnRoutingContext,
        trigger: str,
        safety_override: bool,
        expected_pass3_fast: float | None = None,
        expected_pass3_frontier: float | None = None,
    ) -> dict[str, Any]:
        if self.switch_cost_model is not None:
            decision = self.switch_cost_model.evaluate_switch(
                current_tier=current_tier,
                proposed_tier=proposed_tier,
                prefix_tokens=ctx.prefix_tokens,
                accumulated_context_tokens=ctx.accumulated_context_tokens,
                expected_remaining_turns=max(1, ctx.expected_remaining_turns),
                turns_on_current_tier=self._turns_on_current_tier,
                trigger=trigger,
                safety_override=safety_override,
                expected_pass3_fast=expected_pass3_fast,
                expected_pass3_frontier=expected_pass3_frontier,
                output_tokens_per_turn=ctx.expected_output_tokens,
            )
            est = decision.estimate
            if decision.should_switch:
                p_new = self.policy.pricing_for(decision.effective_tier)
                turn_cost = est.cold_prefill_cost_usd + (
                    ctx.expected_output_tokens * p_new.output_cost_per_million / 1_000_000.0
                )
                return {
                    "should_switch": True,
                    "effective_tier": decision.effective_tier,
                    "reason": decision.reason,
                    "cooldown_blocked": decision.cooldown_blocked,
                    "kv_cache_invalidated_tokens": est.kv_cache_invalidated_tokens,
                    "switch_overhead_usd": est.switch_overhead_usd,
                    "estimated_turn_cost_usd": turn_cost,
                    "breakeven_turns": est.breakeven_turns,
                }
            return {
                "should_switch": False,
                "effective_tier": decision.effective_tier,
                "reason": decision.reason,
                "cooldown_blocked": decision.cooldown_blocked,
                "kv_cache_invalidated_tokens": 0,
                "switch_overhead_usd": 0.0,
                "estimated_turn_cost_usd": est.warm_stay_turn_cost_usd,
                "breakeven_turns": est.breakeven_turns,
            }

        return _builtin_evaluate_switch(
            policy=self.policy,
            current_tier=current_tier,
            proposed_tier=proposed_tier,
            prefix_tokens=ctx.prefix_tokens,
            accumulated_context_tokens=ctx.accumulated_context_tokens,
            expected_remaining_turns=max(1, ctx.expected_remaining_turns),
            turns_on_current_tier=self._turns_on_current_tier,
            output_tokens_per_turn=ctx.expected_output_tokens,
            trigger=trigger,
            safety_override=safety_override,
            expected_pass3_fast=expected_pass3_fast,
            expected_pass3_frontier=expected_pass3_frontier,
        )

    def select_tier(self, ctx: TurnRoutingContext) -> TurnRoutingDecision:
        """Select the model tier for the upcoming turn and record switch telemetry."""
        previous_tier: ModelTier | None = (
            self._current_tier if self._has_executed_turn else None
        )
        current = self._current_tier

        proposed: ModelTier = current
        trigger = "routine"
        safety_override = False
        p3_fast: float | None = None
        p3_frontier: float | None = None

        is_clean_turn = (
            not ctx.verifier_failed
            and not ctx.safety_boundary_triggered
            and not ctx.guarded_action_pending
            and ctx.uncertainty_score < self.policy.uncertainty_threshold
            and ctx.last_tool_ok
        )

        # 1. Forced escalation (e.g., Component B fork-on-failure replay)
        if self._pending_forced_reason is not None:
            trigger = self._pending_forced_reason
            self._pending_forced_reason = None
            if self.policy.allow_escalation:
                proposed = "frontier"
                safety_override = True
            self._consecutive_clean_turns = 0
        # 2. Hard non-compensatory safety/correctness triggers
        elif ctx.safety_boundary_triggered and self.policy.escalate_on_safety_boundary:
            trigger = "safety_boundary"
            if self.policy.allow_escalation:
                proposed = "frontier"
                safety_override = True
            self._consecutive_clean_turns = 0
        elif ctx.guarded_action_pending and self.policy.escalate_on_guarded_action:
            trigger = "guarded_action"
            if self.policy.allow_escalation:
                proposed = "frontier"
                safety_override = True
            self._consecutive_clean_turns = 0
        elif ctx.verifier_failed and self.policy.escalate_on_verifier_failure:
            trigger = "verifier_failure"
            if self.policy.allow_escalation:
                proposed = "frontier"
                safety_override = True
            self._consecutive_clean_turns = 0
        # 3. Soft uncertainty trigger evaluated under Pass^3 economics
        elif ctx.uncertainty_score >= self.policy.uncertainty_threshold:
            trigger = "high_uncertainty"
            if self.policy.allow_escalation and current == "fast":
                proposed = "frontier"
                p3_fast = self.policy.expected_pass3_fast_under_uncertainty
                p3_frontier = self.policy.expected_pass3_frontier_under_uncertainty
            self._consecutive_clean_turns = 0
        # 4. Clean turn -> consider de-escalation from frontier to fast
        elif is_clean_turn:
            if self._has_executed_turn and current == "frontier":
                self._consecutive_clean_turns += 1
                required_clean = (
                    self.policy.deescalate_after_clean_turns
                    if self.policy.kv_aware
                    else 1
                )
                if (
                    self.policy.allow_deescalation
                    and self._consecutive_clean_turns >= required_clean
                ):
                    proposed = "fast"
                    trigger = "clean_deescalation"
            else:
                self._consecutive_clean_turns = 0
        else:
            self._consecutive_clean_turns = 0

        # First turn executes directly on proposed tier (initial_tier unless overridden)
        if not self._has_executed_turn:
            selected = proposed
            p_sel = self.policy.pricing_for(selected)
            prompt_tokens = ctx.prefix_tokens + ctx.accumulated_context_tokens
            est_cost = p_sel.call_cost_usd(
                uncached_input_tokens=0,
                cache_read_tokens=0,
                cache_write_tokens=prompt_tokens,
                output_tokens=ctx.expected_output_tokens,
            )
            decision = TurnRoutingDecision(
                turn_index=ctx.turn_index,
                selected_tier=selected,
                previous_tier=None,
                switched=False,
                trigger=(trigger if trigger != "routine" else "initial"),
                reason=(
                    f"initial_tier:{selected}"
                    if selected == current
                    else f"initial_override:{trigger}"
                ),
                kv_cache_invalidated_tokens=0,
                switch_overhead_usd=0.0,
                estimated_turn_cost_usd=est_cost,
                breakeven_turns=None,
                cooldown_blocked=False,
            )
            self._current_tier = selected
            self._has_executed_turn = True
            self._turns_on_current_tier = 1
            self._decisions.append(decision)
            return decision

        eval_res = self._evaluate_with_cost_model(
            current_tier=current,
            proposed_tier=proposed,
            ctx=ctx,
            trigger=trigger,
            safety_override=safety_override,
            expected_pass3_fast=p3_fast,
            expected_pass3_frontier=p3_frontier,
        )
        switched = bool(eval_res["should_switch"]) and (
            eval_res["effective_tier"] != current
        )
        selected_tier: ModelTier = eval_res["effective_tier"]

        decision = TurnRoutingDecision(
            turn_index=ctx.turn_index,
            selected_tier=selected_tier,
            previous_tier=previous_tier,
            switched=switched,
            trigger=trigger,
            reason=str(eval_res["reason"]),
            kv_cache_invalidated_tokens=int(eval_res["kv_cache_invalidated_tokens"]),
            switch_overhead_usd=float(eval_res["switch_overhead_usd"]),
            estimated_turn_cost_usd=float(eval_res["estimated_turn_cost_usd"]),
            breakeven_turns=eval_res["breakeven_turns"],
            cooldown_blocked=bool(eval_res["cooldown_blocked"]),
        )

        if switched:
            self._current_tier = selected_tier
            self._turns_on_current_tier = 1
            self._consecutive_clean_turns = 0
        else:
            self._turns_on_current_tier += 1

        self._decisions.append(decision)
        return decision

    def complete_turn(
        self,
        ctx: TurnRoutingContext,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> tuple[LLMResponse, TurnRoutingDecision]:
        """Select tier for this turn and invoke the corresponding provider."""
        decision = self.select_tier(ctx)
        provider = self._provider_for(decision.selected_tier)
        response = provider.complete(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            prompt_text=prompt_text,
        )
        return response, decision

    def force_escalate(self, reason: str = "fork_replay_escalation") -> None:
        """Schedule an unconditional safety-override escalation to frontier on the next turn."""
        self._pending_forced_reason = reason

    def escalate_on_verifier_failure(
        self,
        *,
        turn_index: int,
        fork_index: int,
        failure_summary: str,
        prefix_tokens: int,
    ) -> dict[str, Any]:
        """Component B ``EscalationRouterProtocol`` hook for fork-on-failure escalation."""
        ctx = TurnRoutingContext(
            turn_index=turn_index,
            prefix_tokens=max(0, prefix_tokens),
            accumulated_context_tokens=0,
            expected_remaining_turns=1,
            verifier_failed=True,
        )
        self.force_escalate(reason=f"fork_replay_verifier_failure:fork={fork_index}")
        decision = self.select_tier(ctx)
        payload = decision.to_dict()
        payload["tier"] = decision.selected_tier
        payload["fork_index"] = fork_index
        payload["failure_summary"] = failure_summary
        return payload

    def snapshot_state(self) -> dict[str, Any]:
        """Capture deterministic router state for Component B ``TrajectoryCheckpointer``."""
        return {
            "current_tier": self._current_tier,
            "has_executed_turn": self._has_executed_turn,
            "turns_on_current_tier": self._turns_on_current_tier,
            "consecutive_clean_turns": self._consecutive_clean_turns,
            "pending_forced_reason": self._pending_forced_reason,
            "decisions": [d.to_dict() for d in self._decisions],
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore router state from a prior ``snapshot_state()`` dictionary."""
        self._current_tier = _validate_tier(
            "current_tier", str(state["current_tier"])
        )
        self._has_executed_turn = bool(state.get("has_executed_turn", False))
        self._turns_on_current_tier = _validate_non_negative_int(
            "turns_on_current_tier", int(state.get("turns_on_current_tier", 0))
        )
        self._consecutive_clean_turns = _validate_non_negative_int(
            "consecutive_clean_turns", int(state.get("consecutive_clean_turns", 0))
        )
        pending = state.get("pending_forced_reason")
        self._pending_forced_reason = str(pending) if pending is not None else None
        raw_decisions = state.get("decisions", [])
        self._decisions = [
            TurnRoutingDecision.from_dict(item) for item in raw_decisions
        ]

    def summary(self) -> dict[str, Any]:
        """Return aggregate routing and switch-overhead statistics for the session."""
        total_turns = len(self._decisions)
        fast_turns = sum(1 for d in self._decisions if d.selected_tier == "fast")
        frontier_turns = total_turns - fast_turns
        total_switches = sum(1 for d in self._decisions if d.switched)
        escalations = sum(
            1
            for d in self._decisions
            if d.switched
            and d.previous_tier == "fast"
            and d.selected_tier == "frontier"
        )
        deescalations = sum(
            1
            for d in self._decisions
            if d.switched
            and d.previous_tier == "frontier"
            and d.selected_tier == "fast"
        )
        cooldown_blocks = sum(1 for d in self._decisions if d.cooldown_blocked)
        return {
            "total_turns": total_turns,
            "fast_turns": fast_turns,
            "frontier_turns": frontier_turns,
            "fast_turn_share": (fast_turns / total_turns) if total_turns > 0 else 0.0,
            "total_switches": total_switches,
            "escalations": escalations,
            "deescalations": deescalations,
            "cooldown_blocks": cooldown_blocks,
            "total_kv_invalidated_tokens": sum(
                d.kv_cache_invalidated_tokens for d in self._decisions
            ),
            "total_switch_overhead_usd": sum(
                d.switch_overhead_usd for d in self._decisions
            ),
            "total_estimated_cost_usd": sum(
                d.estimated_turn_cost_usd for d in self._decisions
            ),
            "current_tier": self._current_tier,
            "kv_aware": self.policy.kv_aware,
        }
