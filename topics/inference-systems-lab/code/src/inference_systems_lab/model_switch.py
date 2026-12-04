"""KV-cache-aware model-tier switching cost physics and multi-tier session accounting.

Implements Component A (Layer 2 extension) of Closed-Loop Sovereign Agent OS v2:

1. ``ModelSwitchCostModel``:
   Models exact KV-cache invalidation / cold-prefill cost when switching between
   a fast tier (Sol/Luna/Haiku-class) and a frontier tier (Astra/Opus-class),
   incorporating dwell-time cooldown (``min_dwell_turns``), hysteresis margin
   (``hysteresis_margin``), multi-turn breakeven horizon, non-compensatory
   ``safety_override`` cooldown bypass, ``Pass^3`` escalation economics, and a
   ``kv_aware=False`` toggle to reproduce a naive (KV-unaware) router baseline.

2. ``KVCacheSwitchAccounting``:
   Tracks turn-by-turn multi-tier execution, cold-prefill invalidation tokens,
   per-switch USD overhead, and exact session savings against static-frontier
   and static-fast equivalents. Ingests either direct ``record_turn(...)`` calls
   or ``RunResult.routing_telemetry`` + ``RunResult.per_turn_telemetry`` from
   ``coding_agent_v2``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from inference_systems_lab.harness_tax import (
    PricingModel,
    _validate_non_negative_float,
    _validate_non_negative_int,
)

ModelTier = Literal["fast", "frontier"]

_VALID_TIERS = frozenset({"fast", "frontier"})

FAST_TIER_PRICING = PricingModel(
    uncached_input_cost_per_million=0.80,
    cache_read_cost_per_million=0.08,
    cache_write_cost_per_million=1.00,
    output_cost_per_million=4.00,
)  # Sol/Luna/Haiku-class

FRONTIER_TIER_PRICING = PricingModel(
    uncached_input_cost_per_million=15.0,
    cache_read_cost_per_million=1.50,
    cache_write_cost_per_million=18.75,
    output_cost_per_million=75.0,
)  # Astra/Opus-class


def _validate_tier(name: str, value: str) -> ModelTier:
    if value not in _VALID_TIERS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_TIERS)}, got {value!r}")
    return value  # type: ignore[return-value]


def _validate_probability(name: str, value: float) -> float:
    fval = _validate_non_negative_float(name, value)
    if fval > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class ModelTierProfile:
    """Metadata and pricing profile for a single inference model tier."""

    tier: ModelTier
    model_name: str
    pricing: PricingModel
    base_turn_success_prob: float = 0.85
    cache_ttl_turns: int = 10

    def __post_init__(self) -> None:
        _validate_tier("tier", self.tier)
        if not self.model_name or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        _validate_probability("base_turn_success_prob", self.base_turn_success_prob)
        _validate_non_negative_int("cache_ttl_turns", self.cache_ttl_turns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "model_name": self.model_name,
            "pricing": self.pricing.to_dict(),
            "base_turn_success_prob": self.base_turn_success_prob,
            "cache_ttl_turns": self.cache_ttl_turns,
        }


@dataclass(frozen=True, slots=True)
class SwitchCostEstimate:
    """Exact KV-cache invalidation and multi-turn horizon cost estimate for a tier switch."""

    from_tier: ModelTier
    to_tier: ModelTier
    prompt_tokens: int
    warm_prefix_tokens_on_target: int
    kv_cache_invalidated_tokens: int
    cold_prefill_cost_usd: float
    warm_stay_turn_cost_usd: float
    switch_overhead_usd: float
    stay_horizon_cost_usd: float
    switch_horizon_cost_usd: float
    net_savings_usd: float
    breakeven_turns: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_tier": self.from_tier,
            "to_tier": self.to_tier,
            "prompt_tokens": self.prompt_tokens,
            "warm_prefix_tokens_on_target": self.warm_prefix_tokens_on_target,
            "kv_cache_invalidated_tokens": self.kv_cache_invalidated_tokens,
            "cold_prefill_cost_usd": self.cold_prefill_cost_usd,
            "warm_stay_turn_cost_usd": self.warm_stay_turn_cost_usd,
            "switch_overhead_usd": self.switch_overhead_usd,
            "stay_horizon_cost_usd": self.stay_horizon_cost_usd,
            "switch_horizon_cost_usd": self.switch_horizon_cost_usd,
            "net_savings_usd": self.net_savings_usd,
            "breakeven_turns": self.breakeven_turns,
        }


@dataclass(frozen=True, slots=True)
class SwitchDecision:
    """Result of evaluating a proposed tier switch under KV-cache & safety rules."""

    should_switch: bool
    from_tier: ModelTier
    target_tier: ModelTier
    effective_tier: ModelTier
    reason: str
    cooldown_blocked: bool
    breakeven_passed: bool
    safety_override: bool
    estimate: SwitchCostEstimate

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_switch": self.should_switch,
            "from_tier": self.from_tier,
            "target_tier": self.target_tier,
            "effective_tier": self.effective_tier,
            "reason": self.reason,
            "cooldown_blocked": self.cooldown_blocked,
            "breakeven_passed": self.breakeven_passed,
            "safety_override": self.safety_override,
            "estimate": self.estimate.to_dict(),
        }


class ModelSwitchCostModel:
    """Exact KV-cache switch-cost, hysteresis/cooldown, and Pass^3 breakeven model."""

    def __init__(
        self,
        *,
        fast_pricing: PricingModel = FAST_TIER_PRICING,
        frontier_pricing: PricingModel = FRONTIER_TIER_PRICING,
        min_dwell_turns: int = 2,
        hysteresis_margin: float = 0.15,
        default_tokens_per_turn: int = 800,
        default_output_tokens_per_turn: int = 300,
        kv_aware: bool = True,
    ) -> None:
        _validate_non_negative_int("min_dwell_turns", min_dwell_turns)
        _validate_non_negative_float("hysteresis_margin", hysteresis_margin)
        _validate_non_negative_int("default_tokens_per_turn", default_tokens_per_turn)
        _validate_non_negative_int(
            "default_output_tokens_per_turn", default_output_tokens_per_turn
        )
        self.fast_pricing = fast_pricing
        self.frontier_pricing = frontier_pricing
        self.min_dwell_turns = min_dwell_turns
        self.hysteresis_margin = float(hysteresis_margin)
        self.default_tokens_per_turn = default_tokens_per_turn
        self.default_output_tokens_per_turn = default_output_tokens_per_turn
        self.kv_aware = bool(kv_aware)

    def pricing_for(self, tier: ModelTier) -> PricingModel:
        """Return the ``PricingModel`` for the requested tier."""
        _validate_tier("tier", tier)
        return self.fast_pricing if tier == "fast" else self.frontier_pricing

    def _horizon_costs(
        self,
        *,
        p_cur: PricingModel,
        p_new: PricingModel,
        prefix_tokens: int,
        accumulated_context_tokens: int,
        horizon_turns: int,
        tokens_per_turn: int,
        output_tokens_per_turn: int,
        warm_target: int,
        same_tier: bool,
    ) -> tuple[float, float]:
        """Compute exact cumulative USD cost over ``horizon_turns`` for stay vs. switch."""
        prompt_tokens = prefix_tokens + accumulated_context_tokens
        c_prev = max(0, accumulated_context_tokens - tokens_per_turn)
        g_cur = accumulated_context_tokens - c_prev
        inv_tokens = 0 if same_tier else max(0, prompt_tokens - warm_target)

        stay_total = 0.0
        switch_total = 0.0
        for k in range(horizon_turns):
            if k == 0:
                stay_read = prefix_tokens + c_prev
                stay_write = g_cur
                if same_tier:
                    sw_read = stay_read
                    sw_write = stay_write
                else:
                    sw_read = warm_target
                    sw_write = inv_tokens
            else:
                prev_prompt = prompt_tokens + (k - 1) * tokens_per_turn
                stay_read = prev_prompt
                stay_write = tokens_per_turn
                sw_read = prev_prompt
                sw_write = tokens_per_turn

            stay_total += p_cur.call_cost_breakdown(
                uncached_input_tokens=0,
                cache_read_tokens=stay_read,
                cache_write_tokens=stay_write,
                output_tokens=output_tokens_per_turn,
            )["total_usd"]
            switch_total += p_new.call_cost_breakdown(
                uncached_input_tokens=0,
                cache_read_tokens=sw_read,
                cache_write_tokens=sw_write,
                output_tokens=output_tokens_per_turn,
            )["total_usd"]

        return stay_total, switch_total

    def estimate_switch_cost(
        self,
        *,
        from_tier: ModelTier,
        to_tier: ModelTier,
        prefix_tokens: int,
        accumulated_context_tokens: int,
        expected_remaining_turns: int,
        tokens_per_turn: int | None = None,
        output_tokens_per_turn: int | None = None,
        target_warm_prefix_tokens: int = 0,
    ) -> SwitchCostEstimate:
        """Compute exact cold-prefill KV-cache invalidation and horizon savings."""
        _validate_tier("from_tier", from_tier)
        _validate_tier("to_tier", to_tier)
        _validate_non_negative_int("prefix_tokens", prefix_tokens)
        _validate_non_negative_int(
            "accumulated_context_tokens", accumulated_context_tokens
        )
        _validate_non_negative_int(
            "expected_remaining_turns", expected_remaining_turns
        )
        _validate_non_negative_int(
            "target_warm_prefix_tokens", target_warm_prefix_tokens
        )

        g = (
            self.default_tokens_per_turn
            if tokens_per_turn is None
            else _validate_non_negative_int("tokens_per_turn", tokens_per_turn)
        )
        o = (
            self.default_output_tokens_per_turn
            if output_tokens_per_turn is None
            else _validate_non_negative_int(
                "output_tokens_per_turn", output_tokens_per_turn
            )
        )

        p_cur = self.pricing_for(from_tier)
        p_new = self.pricing_for(to_tier)
        prompt_tokens = prefix_tokens + accumulated_context_tokens
        same_tier = from_tier == to_tier

        warm_target = (
            prompt_tokens if same_tier else min(target_warm_prefix_tokens, prompt_tokens)
        )
        kv_invalidated = 0 if same_tier else max(0, prompt_tokens - warm_target)

        c_prev = max(0, accumulated_context_tokens - g)
        g_cur = accumulated_context_tokens - c_prev
        warm_stay_turn_cost_usd = p_cur.call_cost_breakdown(
            uncached_input_tokens=0,
            cache_read_tokens=prefix_tokens + c_prev,
            cache_write_tokens=g_cur,
            output_tokens=o,
        )["total_usd"]

        if same_tier:
            cold_prefill_cost_usd = 0.0
            switch_overhead_usd = 0.0
        else:
            cold_prefill_cost_usd = (
                kv_invalidated * p_new.cache_write_cost_per_million
                + warm_target * p_new.cache_read_cost_per_million
            ) / 1_000_000.0
            # Exact KV-cache invalidation surcharge on target tier vs. already-warm target
            surcharge_per_m = max(
                0.0,
                p_new.cache_write_cost_per_million - p_new.cache_read_cost_per_million,
            )
            switch_overhead_usd = kv_invalidated * surcharge_per_m / 1_000_000.0

        horizon = max(1, expected_remaining_turns)
        stay_horizon_cost_usd, switch_horizon_cost_usd = self._horizon_costs(
            p_cur=p_cur,
            p_new=p_new,
            prefix_tokens=prefix_tokens,
            accumulated_context_tokens=accumulated_context_tokens,
            horizon_turns=horizon,
            tokens_per_turn=g,
            output_tokens_per_turn=o,
            warm_target=warm_target,
            same_tier=same_tier,
        )
        net_savings_usd = stay_horizon_cost_usd - switch_horizon_cost_usd

        breakeven_turns: int | None = None
        if not same_tier:
            max_search = max(256, horizon)
            cum_stay = 0.0
            cum_switch = 0.0
            for k in range(max_search):
                if k == 0:
                    stay_read = prefix_tokens + c_prev
                    stay_write = g_cur
                    sw_read = warm_target
                    sw_write = kv_invalidated
                else:
                    prev_prompt = prompt_tokens + (k - 1) * g
                    stay_read = prev_prompt
                    stay_write = g
                    sw_read = prev_prompt
                    sw_write = g
                cum_stay += p_cur.call_cost_breakdown(
                    uncached_input_tokens=0,
                    cache_read_tokens=stay_read,
                    cache_write_tokens=stay_write,
                    output_tokens=o,
                )["total_usd"]
                cum_switch += p_new.call_cost_breakdown(
                    uncached_input_tokens=0,
                    cache_read_tokens=sw_read,
                    cache_write_tokens=sw_write,
                    output_tokens=o,
                )["total_usd"]
                if cum_stay > cum_switch:
                    breakeven_turns = k + 1
                    break

        return SwitchCostEstimate(
            from_tier=from_tier,
            to_tier=to_tier,
            prompt_tokens=prompt_tokens,
            warm_prefix_tokens_on_target=warm_target,
            kv_cache_invalidated_tokens=kv_invalidated,
            cold_prefill_cost_usd=cold_prefill_cost_usd,
            warm_stay_turn_cost_usd=warm_stay_turn_cost_usd,
            switch_overhead_usd=switch_overhead_usd,
            stay_horizon_cost_usd=stay_horizon_cost_usd,
            switch_horizon_cost_usd=switch_horizon_cost_usd,
            net_savings_usd=net_savings_usd,
            breakeven_turns=breakeven_turns,
        )

    def evaluate_switch(
        self,
        *,
        current_tier: ModelTier,
        proposed_tier: ModelTier,
        prefix_tokens: int,
        accumulated_context_tokens: int,
        expected_remaining_turns: int,
        turns_on_current_tier: int,
        trigger: str = "routine",
        safety_override: bool = False,
        expected_pass3_fast: float | None = None,
        expected_pass3_frontier: float | None = None,
        tokens_per_turn: int | None = None,
        output_tokens_per_turn: int | None = None,
        target_warm_prefix_tokens: int = 0,
    ) -> SwitchDecision:
        """Decide whether to switch tiers under KV-cache physics, hysteresis, and safety."""
        _validate_tier("current_tier", current_tier)
        _validate_tier("proposed_tier", proposed_tier)
        _validate_non_negative_int("turns_on_current_tier", turns_on_current_tier)

        estimate = self.estimate_switch_cost(
            from_tier=current_tier,
            to_tier=proposed_tier,
            prefix_tokens=prefix_tokens,
            accumulated_context_tokens=accumulated_context_tokens,
            expected_remaining_turns=expected_remaining_turns,
            tokens_per_turn=tokens_per_turn,
            output_tokens_per_turn=output_tokens_per_turn,
            target_warm_prefix_tokens=target_warm_prefix_tokens,
        )

        if proposed_tier == current_tier:
            return SwitchDecision(
                should_switch=False,
                from_tier=current_tier,
                target_tier=proposed_tier,
                effective_tier=current_tier,
                reason="already_on_target_tier",
                cooldown_blocked=False,
                breakeven_passed=True,
                safety_override=safety_override,
                estimate=estimate,
            )

        # Non-compensatory safety/verifier override always bypasses cooldown & cost gate.
        if safety_override:
            return SwitchDecision(
                should_switch=True,
                from_tier=current_tier,
                target_tier=proposed_tier,
                effective_tier=proposed_tier,
                reason=f"safety_override:{trigger}",
                cooldown_blocked=False,
                breakeven_passed=True,
                safety_override=True,
                estimate=estimate,
            )

        # Naive-Router mode: ignores KV-cache cold-prefill overhead and dwell cooldown.
        if not self.kv_aware:
            return SwitchDecision(
                should_switch=True,
                from_tier=current_tier,
                target_tier=proposed_tier,
                effective_tier=proposed_tier,
                reason=f"naive_switch:{trigger}",
                cooldown_blocked=False,
                breakeven_passed=True,
                safety_override=False,
                estimate=estimate,
            )

        # Cooldown / minimum dwell hysteresis gate.
        if turns_on_current_tier < self.min_dwell_turns:
            return SwitchDecision(
                should_switch=False,
                from_tier=current_tier,
                target_tier=proposed_tier,
                effective_tier=current_tier,
                reason=(
                    f"cooldown_active:dwell={turns_on_current_tier}"
                    f"<min_dwell={self.min_dwell_turns}"
                ),
                cooldown_blocked=True,
                breakeven_passed=False,
                safety_override=False,
                estimate=estimate,
            )

        # Escalation (fast -> frontier) evaluated via $/Pass^3 reliability economics.
        if current_tier == "fast" and proposed_tier == "frontier":
            if expected_pass3_fast is not None and expected_pass3_frontier is not None:
                p3_fast = _validate_probability(
                    "expected_pass3_fast", expected_pass3_fast
                )
                p3_frontier = _validate_probability(
                    "expected_pass3_frontier", expected_pass3_frontier
                )
                cost_per_p3_fast = (
                    math.inf
                    if p3_fast <= 0.0
                    else estimate.stay_horizon_cost_usd / p3_fast
                )
                cost_per_p3_frontier = (
                    math.inf
                    if p3_frontier <= 0.0
                    else estimate.switch_horizon_cost_usd / p3_frontier
                )
                if p3_frontier > p3_fast and cost_per_p3_frontier < cost_per_p3_fast:
                    return SwitchDecision(
                        should_switch=True,
                        from_tier=current_tier,
                        target_tier=proposed_tier,
                        effective_tier=proposed_tier,
                        reason=(
                            f"pass3_escalation_justified:{trigger}"
                            f"(fast=${cost_per_p3_fast:.5f}>frontier=${cost_per_p3_frontier:.5f})"
                        ),
                        cooldown_blocked=False,
                        breakeven_passed=True,
                        safety_override=False,
                        estimate=estimate,
                    )
                return SwitchDecision(
                    should_switch=False,
                    from_tier=current_tier,
                    target_tier=proposed_tier,
                    effective_tier=current_tier,
                    reason=(
                        f"pass3_escalation_rejected:{trigger}"
                        f"(fast=${cost_per_p3_fast:.5f}<=frontier=${cost_per_p3_frontier:.5f})"
                    ),
                    cooldown_blocked=False,
                    breakeven_passed=False,
                    safety_override=False,
                    estimate=estimate,
                )

        # Cost breakeven + hysteresis margin check (primarily frontier -> fast de-escalation).
        required_savings = self.hysteresis_margin * estimate.cold_prefill_cost_usd
        if estimate.net_savings_usd > required_savings:
            return SwitchDecision(
                should_switch=True,
                from_tier=current_tier,
                target_tier=proposed_tier,
                effective_tier=proposed_tier,
                reason=f"breakeven_passed:{trigger}",
                cooldown_blocked=False,
                breakeven_passed=True,
                safety_override=False,
                estimate=estimate,
            )

        return SwitchDecision(
            should_switch=False,
            from_tier=current_tier,
            target_tier=proposed_tier,
            effective_tier=current_tier,
            reason=(
                f"breakeven_failed:{trigger}"
                f"(net_savings=${estimate.net_savings_usd:.6f}"
                f"<=margin=${required_savings:.6f})"
            ),
            cooldown_blocked=False,
            breakeven_passed=False,
            safety_override=False,
            estimate=estimate,
        )


@dataclass(frozen=True, slots=True)
class SwitchAccountingRecord:
    """Single-turn multi-tier KV-cache and USD cost accounting record."""

    turn_index: int
    tier: ModelTier
    previous_tier: ModelTier | None
    switched: bool
    trigger: str
    prefix_tokens: int
    accumulated_context_tokens: int
    new_output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    kv_cache_invalidated_tokens: int
    turn_cost_usd: float
    switch_overhead_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "tier": self.tier,
            "previous_tier": self.previous_tier,
            "switched": self.switched,
            "trigger": self.trigger,
            "prefix_tokens": self.prefix_tokens,
            "accumulated_context_tokens": self.accumulated_context_tokens,
            "new_output_tokens": self.new_output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "kv_cache_invalidated_tokens": self.kv_cache_invalidated_tokens,
            "turn_cost_usd": self.turn_cost_usd,
            "switch_overhead_usd": self.switch_overhead_usd,
        }


@dataclass(frozen=True, slots=True)
class SwitchAccountingReport:
    """Session-level multi-tier routing, KV-cache invalidation, and savings report."""

    num_turns: int
    total_switches: int
    escalations: int
    deescalations: int
    fast_turns: int
    frontier_turns: int
    fast_turn_share: float
    total_cost_usd: float
    total_switch_overhead_usd: float
    kv_cache_invalidated_tokens_total: int
    static_frontier_equivalent_cost_usd: float
    static_fast_equivalent_cost_usd: float
    savings_vs_static_frontier_usd: float
    savings_vs_static_frontier_pct: float
    per_turn_records: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_turns": self.num_turns,
            "total_switches": self.total_switches,
            "escalations": self.escalations,
            "deescalations": self.deescalations,
            "fast_turns": self.fast_turns,
            "frontier_turns": self.frontier_turns,
            "fast_turn_share": self.fast_turn_share,
            "total_cost_usd": self.total_cost_usd,
            "total_switch_overhead_usd": self.total_switch_overhead_usd,
            "kv_cache_invalidated_tokens_total": self.kv_cache_invalidated_tokens_total,
            "static_frontier_equivalent_cost_usd": self.static_frontier_equivalent_cost_usd,
            "static_fast_equivalent_cost_usd": self.static_fast_equivalent_cost_usd,
            "savings_vs_static_frontier_usd": self.savings_vs_static_frontier_usd,
            "savings_vs_static_frontier_pct": self.savings_vs_static_frontier_pct,
            "per_turn_records": list(self.per_turn_records),
        }


class KVCacheSwitchAccounting:
    """Turn-by-turn multi-tier KV-cache and cost accounting ledger."""

    def __init__(self, *, cost_model: ModelSwitchCostModel | None = None) -> None:
        self.cost_model = cost_model or ModelSwitchCostModel()
        self._records: list[SwitchAccountingRecord] = []
        self._prev_tier: ModelTier | None = None
        self._prev_total_prompt: int = 0
        self._static_frontier_cost: float = 0.0
        self._static_fast_cost: float = 0.0
        self._static_prev_prompt: int = 0

    @property
    def records(self) -> tuple[SwitchAccountingRecord, ...]:
        return tuple(self._records)

    def record_turn(
        self,
        *,
        turn_index: int,
        tier: ModelTier,
        prefix_tokens: int,
        accumulated_context_tokens: int,
        new_output_tokens: int,
        trigger: str = "routine",
        cache_read_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        compacted: bool = False,
    ) -> SwitchAccountingRecord:
        """Record one executed turn and update static-tier counterfactual baselines."""
        _validate_non_negative_int("turn_index", turn_index)
        _validate_tier("tier", tier)
        _validate_non_negative_int("prefix_tokens", prefix_tokens)
        _validate_non_negative_int(
            "accumulated_context_tokens", accumulated_context_tokens
        )
        _validate_non_negative_int("new_output_tokens", new_output_tokens)

        total_input = prefix_tokens + accumulated_context_tokens
        previous_tier = self._prev_tier
        switched = previous_tier is not None and tier != previous_tier

        if cache_read_tokens is None and cache_write_tokens is None:
            if previous_tier is None or switched or compacted:
                eff_read = 0
                eff_write = total_input
            else:
                eff_read = min(self._prev_total_prompt, total_input)
                eff_write = max(0, total_input - eff_read)
        else:
            eff_read = (
                0
                if cache_read_tokens is None
                else _validate_non_negative_int("cache_read_tokens", cache_read_tokens)
            )
            eff_write = (
                0
                if cache_write_tokens is None
                else _validate_non_negative_int("cache_write_tokens", cache_write_tokens)
            )
            if eff_read + eff_write > total_input:
                raise ValueError(
                    "cache_read_tokens + cache_write_tokens cannot exceed total input tokens "
                    f"({eff_read} + {eff_write} > {total_input})"
                )

        uncached = max(0, total_input - eff_read - eff_write)
        pricing = self.cost_model.pricing_for(tier)
        turn_cost_usd = pricing.call_cost_breakdown(
            uncached_input_tokens=uncached,
            cache_read_tokens=eff_read,
            cache_write_tokens=eff_write,
            output_tokens=new_output_tokens,
        )["total_usd"]

        if switched:
            kv_invalidated = max(0, total_input - eff_read)
            surcharge_per_m = max(
                0.0,
                pricing.cache_write_cost_per_million
                - pricing.cache_read_cost_per_million,
            )
            switch_overhead_usd = kv_invalidated * surcharge_per_m / 1_000_000.0
        else:
            kv_invalidated = 0
            switch_overhead_usd = 0.0

        # Static single-tier counterfactuals (cold only on turn 0 or compaction).
        if not self._records or compacted:
            static_read = 0
            static_write = total_input
        else:
            static_read = min(self._static_prev_prompt, total_input)
            static_write = max(0, total_input - static_read)
        static_uncached = max(0, total_input - static_read - static_write)

        self._static_frontier_cost += self.cost_model.frontier_pricing.call_cost_breakdown(
            uncached_input_tokens=static_uncached,
            cache_read_tokens=static_read,
            cache_write_tokens=static_write,
            output_tokens=new_output_tokens,
        )["total_usd"]
        self._static_fast_cost += self.cost_model.fast_pricing.call_cost_breakdown(
            uncached_input_tokens=static_uncached,
            cache_read_tokens=static_read,
            cache_write_tokens=static_write,
            output_tokens=new_output_tokens,
        )["total_usd"]
        self._static_prev_prompt = total_input

        record = SwitchAccountingRecord(
            turn_index=turn_index,
            tier=tier,
            previous_tier=previous_tier,
            switched=switched,
            trigger=trigger,
            prefix_tokens=prefix_tokens,
            accumulated_context_tokens=accumulated_context_tokens,
            new_output_tokens=new_output_tokens,
            cache_read_tokens=eff_read,
            cache_write_tokens=eff_write,
            kv_cache_invalidated_tokens=kv_invalidated,
            turn_cost_usd=turn_cost_usd,
            switch_overhead_usd=switch_overhead_usd,
        )
        self._records.append(record)
        self._prev_tier = tier
        self._prev_total_prompt = total_input
        return record

    def report(self) -> SwitchAccountingReport:
        """Compute aggregate session-level switch, KV-invalidation, and savings report."""
        num_turns = len(self._records)
        total_switches = sum(1 for r in self._records if r.switched)
        escalations = sum(
            1
            for r in self._records
            if r.switched and r.previous_tier == "fast" and r.tier == "frontier"
        )
        deescalations = sum(
            1
            for r in self._records
            if r.switched and r.previous_tier == "frontier" and r.tier == "fast"
        )
        fast_turns = sum(1 for r in self._records if r.tier == "fast")
        frontier_turns = num_turns - fast_turns
        fast_turn_share = (fast_turns / num_turns) if num_turns > 0 else 0.0
        total_cost_usd = sum(r.turn_cost_usd for r in self._records)
        total_switch_overhead_usd = sum(r.switch_overhead_usd for r in self._records)
        kv_invalidated_total = sum(r.kv_cache_invalidated_tokens for r in self._records)

        savings_usd = self._static_frontier_cost - total_cost_usd
        savings_pct = (
            (savings_usd / self._static_frontier_cost) * 100.0
            if self._static_frontier_cost > 0.0
            else 0.0
        )

        return SwitchAccountingReport(
            num_turns=num_turns,
            total_switches=total_switches,
            escalations=escalations,
            deescalations=deescalations,
            fast_turns=fast_turns,
            frontier_turns=frontier_turns,
            fast_turn_share=fast_turn_share,
            total_cost_usd=total_cost_usd,
            total_switch_overhead_usd=total_switch_overhead_usd,
            kv_cache_invalidated_tokens_total=kv_invalidated_total,
            static_frontier_equivalent_cost_usd=self._static_frontier_cost,
            static_fast_equivalent_cost_usd=self._static_fast_cost,
            savings_vs_static_frontier_usd=savings_usd,
            savings_vs_static_frontier_pct=savings_pct,
            per_turn_records=tuple(r.to_dict() for r in self._records),
        )

    @classmethod
    def from_routing_telemetry(
        cls,
        routing_telemetry: Sequence[Mapping[str, Any]],
        per_turn_telemetry: Sequence[Mapping[str, Any]],
        *,
        cost_model: ModelSwitchCostModel | None = None,
    ) -> KVCacheSwitchAccounting:
        """Build an accounting ledger from ``RunResult.routing_telemetry`` + ``per_turn_telemetry``."""
        if len(routing_telemetry) != len(per_turn_telemetry):
            raise ValueError(
                "routing_telemetry and per_turn_telemetry must have the same length: "
                f"{len(routing_telemetry)} != {len(per_turn_telemetry)}"
            )
        ledger = cls(cost_model=cost_model)
        for idx, (r_rec, t_rec) in enumerate(zip(routing_telemetry, per_turn_telemetry)):
            tier = str(r_rec.get("selected_tier", r_rec.get("tier", "fast")))
            ledger.record_turn(
                turn_index=int(t_rec.get("turn_index", idx)),
                tier=tier,  # type: ignore[arg-type]
                prefix_tokens=int(t_rec.get("prefix_tokens", 0)),
                accumulated_context_tokens=int(
                    t_rec.get("accumulated_context_tokens", 0)
                ),
                new_output_tokens=int(t_rec.get("new_output_tokens", 0)),
                trigger=str(r_rec.get("trigger", "routine")),
                cache_read_tokens=int(t_rec.get("cache_read_tokens", 0)),
                cache_write_tokens=int(t_rec.get("cache_write_tokens", 0)),
            )
        return ledger
