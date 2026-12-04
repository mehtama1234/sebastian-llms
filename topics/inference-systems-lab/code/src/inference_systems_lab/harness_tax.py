"""Per-call harness-tax accounting, prefix-to-context crossover, and compaction breakeven physics.

Implements Layer 2 of the Zero-Tax Sovereign Harness OS:

1. ``HarnessTaxTracer`` & ``CallAccountingRecord``:
   Decomposes every LLM call into exact token, KV-cache, and byte primitives
   (``prefix_tokens``, ``unused_tool_schema_tokens``, ``accumulated_context_tokens``,
   ``new_output_tokens``, ``subagent_calls``, ``cache_read_tokens``,
   ``cache_write_tokens``, ``payload_bytes``) and computes the exact
   ``harness_tax_ratio`` against a minimal 4-tool ``BaselineProfile``.
   Ingests either direct ``record_call(...)`` invocations, Layer 1
   ``RunResult.per_turn_telemetry`` dicts, or Contract 2 ``AgentTurnTrace``
   records replayed through ``RadixTreeKVCache``.

2. ``PrefixToContextCrossover``:
   Analytical and turn-by-turn calculator computing the exact turn ``N*`` where
   cumulative accumulated context overtakes cumulative static prefix
   (``sum_{t=1}^{N*} C(t) >= N* * P``) and per-turn crossover ``t_cross`` where
   ``C(t) >= P``. Quantifies exact token and USD savings of a 2,000-token
   ``ToolOutputCapper`` vs. uncapped verbose tool outputs.

3. ``CompactionBreakevenController``:
   Models KV-cache invalidation write surcharge (``cache_write_multiplier``),
   re-discovery / context-loss extra turns (``compaction_extra_turns``), and
   compacted residual context ratio to decide whether compaction saves or
   increases total cost, and explicitly quantifies the early-compaction penalty
   regime.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from inference_systems_lab.radix_cache import (
    AgentTurnTrace,
    RadixTreeKVCache,
    tokenize_text,
)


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


@dataclass(frozen=True, slots=True)
class PricingModel:
    """Per-million-token API pricing model including prompt-cache read/write rates."""

    uncached_input_cost_per_million: float = 3.0
    cache_read_cost_per_million: float = 0.30
    cache_write_cost_per_million: float = 3.75
    output_cost_per_million: float = 15.0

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

    @property
    def cache_write_multiplier(self) -> float:
        """Ratio of cache-write token price to uncached input token price."""
        if self.uncached_input_cost_per_million == 0.0:
            return 1.0
        return self.cache_write_cost_per_million / self.uncached_input_cost_per_million

    def call_cost_breakdown(
        self,
        *,
        uncached_input_tokens: float,
        cache_read_tokens: float,
        cache_write_tokens: float,
        output_tokens: float,
    ) -> dict[str, float]:
        """Compute exact USD cost breakdown for one call or aggregate token counts."""
        uncached_usd = (
            uncached_input_tokens * self.uncached_input_cost_per_million / 1_000_000.0
        )
        cache_read_usd = (
            cache_read_tokens * self.cache_read_cost_per_million / 1_000_000.0
        )
        cache_write_usd = (
            cache_write_tokens * self.cache_write_cost_per_million / 1_000_000.0
        )
        output_usd = output_tokens * self.output_cost_per_million / 1_000_000.0
        total_usd = uncached_usd + cache_read_usd + cache_write_usd + output_usd
        return {
            "uncached_input_usd": uncached_usd,
            "cache_read_usd": cache_read_usd,
            "cache_write_usd": cache_write_usd,
            "output_usd": output_usd,
            "total_usd": total_usd,
        }

    def to_dict(self) -> dict[str, float]:
        return {
            "uncached_input_cost_per_million": self.uncached_input_cost_per_million,
            "cache_read_cost_per_million": self.cache_read_cost_per_million,
            "cache_write_cost_per_million": self.cache_write_cost_per_million,
            "output_cost_per_million": self.output_cost_per_million,
            "cache_write_multiplier": self.cache_write_multiplier,
        }


@dataclass(frozen=True, slots=True)
class BaselineProfile:
    """Reference minimal 4-tool baseline harness profile for harness-tax ratio."""

    num_tools: int = 4
    tokens_per_tool_schema: int = 250
    system_prompt_tokens: int = 1000

    def __post_init__(self) -> None:
        _validate_non_negative_int("num_tools", self.num_tools)
        _validate_non_negative_int(
            "tokens_per_tool_schema", self.tokens_per_tool_schema
        )
        _validate_non_negative_int("system_prompt_tokens", self.system_prompt_tokens)

    @property
    def baseline_prefix_tokens(self) -> int:
        """Total static prefix tokens for the reference 4-tool baseline."""
        return self.system_prompt_tokens + self.num_tools * self.tokens_per_tool_schema

    def to_dict(self) -> dict[str, int]:
        return {
            "num_tools": self.num_tools,
            "tokens_per_tool_schema": self.tokens_per_tool_schema,
            "system_prompt_tokens": self.system_prompt_tokens,
            "baseline_prefix_tokens": self.baseline_prefix_tokens,
        }


@dataclass(frozen=True, slots=True)
class CallAccountingRecord:
    """Exact per-call token, KV-cache, subagent, and payload-byte accounting record."""

    turn_index: int
    prefix_tokens: int
    unused_tool_schema_tokens: int
    accumulated_context_tokens: int
    new_output_tokens: int
    subagent_calls: int
    cache_read_tokens: int
    cache_write_tokens: int
    payload_bytes: int

    def __post_init__(self) -> None:
        _validate_non_negative_int("turn_index", self.turn_index)
        _validate_non_negative_int("prefix_tokens", self.prefix_tokens)
        _validate_non_negative_int(
            "unused_tool_schema_tokens", self.unused_tool_schema_tokens
        )
        _validate_non_negative_int(
            "accumulated_context_tokens", self.accumulated_context_tokens
        )
        _validate_non_negative_int("new_output_tokens", self.new_output_tokens)
        _validate_non_negative_int("subagent_calls", self.subagent_calls)
        _validate_non_negative_int("cache_read_tokens", self.cache_read_tokens)
        _validate_non_negative_int("cache_write_tokens", self.cache_write_tokens)
        _validate_non_negative_int("payload_bytes", self.payload_bytes)

        if self.unused_tool_schema_tokens > self.prefix_tokens:
            raise ValueError(
                "unused_tool_schema_tokens cannot exceed prefix_tokens: "
                f"{self.unused_tool_schema_tokens} > {self.prefix_tokens}"
            )
        total_in = self.prefix_tokens + self.accumulated_context_tokens
        if self.cache_read_tokens + self.cache_write_tokens > total_in:
            raise ValueError(
                "cache_read_tokens + cache_write_tokens cannot exceed total input tokens "
                f"({self.cache_read_tokens} + {self.cache_write_tokens} > {total_in})"
            )

    @property
    def total_input_tokens(self) -> int:
        return self.prefix_tokens + self.accumulated_context_tokens

    @property
    def uncached_input_tokens(self) -> int:
        return (
            self.total_input_tokens
            - self.cache_read_tokens
            - self.cache_write_tokens
        )

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.new_output_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "turn_index": self.turn_index,
            "prefix_tokens": self.prefix_tokens,
            "unused_tool_schema_tokens": self.unused_tool_schema_tokens,
            "accumulated_context_tokens": self.accumulated_context_tokens,
            "new_output_tokens": self.new_output_tokens,
            "subagent_calls": self.subagent_calls,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "payload_bytes": self.payload_bytes,
            "uncached_input_tokens": self.uncached_input_tokens,
            "total_input_tokens": self.total_input_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, default_turn_index: int = 0
    ) -> CallAccountingRecord:
        return cls(
            turn_index=int(data.get("turn_index", default_turn_index)),
            prefix_tokens=int(data.get("prefix_tokens", 0)),
            unused_tool_schema_tokens=int(data.get("unused_tool_schema_tokens", 0)),
            accumulated_context_tokens=int(data.get("accumulated_context_tokens", 0)),
            new_output_tokens=int(data.get("new_output_tokens", 0)),
            subagent_calls=int(data.get("subagent_calls", 0)),
            cache_read_tokens=int(data.get("cache_read_tokens", 0)),
            cache_write_tokens=int(data.get("cache_write_tokens", 0)),
            payload_bytes=int(data.get("payload_bytes", 0)),
        )


@dataclass(frozen=True, slots=True)
class HarnessTaxReport:
    """Aggregate per-run harness-tax, token, KV-cache, and cost report."""

    num_calls: int
    total_cost_usd: float
    baseline_4tool_cost_usd: float
    harness_tax_ratio: float
    token_tax_ratio: float
    uncached_input_cost_usd: float
    cache_read_cost_usd: float
    cache_write_cost_usd: float
    output_cost_usd: float
    prefix_tokens_total: int
    unused_tool_schema_tokens: int
    accumulated_context_tokens_total: int
    new_output_tokens_total: int
    uncached_input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    total_input_tokens: int
    total_tokens: int
    baseline_4tool_tokens: int
    unused_schema_share: float
    cache_hit_rate: float
    payload_bytes_total: int
    subagent_calls_total: int
    per_call_breakdown: tuple[dict[str, Any], ...]
    pricing: PricingModel
    baseline: BaselineProfile

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_calls": self.num_calls,
            "total_cost_usd": self.total_cost_usd,
            "baseline_4tool_cost_usd": self.baseline_4tool_cost_usd,
            "harness_tax_ratio": self.harness_tax_ratio,
            "token_tax_ratio": self.token_tax_ratio,
            "uncached_input_cost_usd": self.uncached_input_cost_usd,
            "cache_read_cost_usd": self.cache_read_cost_usd,
            "cache_write_cost_usd": self.cache_write_cost_usd,
            "output_cost_usd": self.output_cost_usd,
            "prefix_tokens_total": self.prefix_tokens_total,
            "unused_tool_schema_tokens": self.unused_tool_schema_tokens,
            "accumulated_context_tokens_total": self.accumulated_context_tokens_total,
            "new_output_tokens_total": self.new_output_tokens_total,
            "uncached_input_tokens": self.uncached_input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "total_input_tokens": self.total_input_tokens,
            "total_tokens": self.total_tokens,
            "baseline_4tool_tokens": self.baseline_4tool_tokens,
            "unused_schema_share": self.unused_schema_share,
            "cache_hit_rate": self.cache_hit_rate,
            "payload_bytes_total": self.payload_bytes_total,
            "subagent_calls_total": self.subagent_calls_total,
            "per_call_breakdown": [dict(item) for item in self.per_call_breakdown],
            "pricing": self.pricing.to_dict(),
            "baseline": self.baseline.to_dict(),
        }


class HarnessTaxTracer:
    """Per-call cost and token tracer computing exact harness_tax_ratio vs. 4-tool baseline."""

    def __init__(
        self,
        *,
        pricing: PricingModel | None = None,
        baseline: BaselineProfile | None = None,
    ) -> None:
        self.pricing = pricing if pricing is not None else PricingModel()
        self.baseline = baseline if baseline is not None else BaselineProfile()
        self._records: list[CallAccountingRecord] = []

    @property
    def records(self) -> tuple[CallAccountingRecord, ...]:
        return tuple(self._records)

    def record_call(
        self,
        *,
        turn_index: int | None = None,
        prefix_tokens: int,
        unused_tool_schema_tokens: int = 0,
        accumulated_context_tokens: int = 0,
        new_output_tokens: int = 0,
        subagent_calls: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        payload_bytes: int = 0,
    ) -> CallAccountingRecord:
        """Record one LLM API call and return the validated ``CallAccountingRecord``."""
        idx = len(self._records) if turn_index is None else turn_index
        rec = CallAccountingRecord(
            turn_index=idx,
            prefix_tokens=prefix_tokens,
            unused_tool_schema_tokens=unused_tool_schema_tokens,
            accumulated_context_tokens=accumulated_context_tokens,
            new_output_tokens=new_output_tokens,
            subagent_calls=subagent_calls,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            payload_bytes=payload_bytes,
        )
        self._records.append(rec)
        return rec

    @classmethod
    def from_telemetry(
        cls,
        records: Sequence[Mapping[str, Any] | CallAccountingRecord],
        *,
        pricing: PricingModel | None = None,
        baseline: BaselineProfile | None = None,
    ) -> HarnessTaxTracer:
        """Construct a tracer directly from Layer 1 ``RunResult.per_turn_telemetry`` dicts."""
        tracer = cls(pricing=pricing, baseline=baseline)
        for i, item in enumerate(records):
            if isinstance(item, CallAccountingRecord):
                tracer._records.append(item)
            else:
                tracer._records.append(
                    CallAccountingRecord.from_dict(item, default_turn_index=i)
                )
        return tracer

    @classmethod
    def from_prompt_traces(
        cls,
        traces: Sequence[AgentTurnTrace | Mapping[str, Any]],
        *,
        pricing: PricingModel | None = None,
        baseline: BaselineProfile | None = None,
        unused_tool_schema_tokens_per_turn: int = 0,
        new_output_tokens_per_turn: int = 256,
        cache_capacity_tokens: int = 262_144,
    ) -> HarnessTaxTracer:
        """Replay Contract 2 ``AgentTurnTrace`` records through ``RadixTreeKVCache``."""
        _validate_non_negative_int(
            "unused_tool_schema_tokens_per_turn", unused_tool_schema_tokens_per_turn
        )
        _validate_non_negative_int(
            "new_output_tokens_per_turn", new_output_tokens_per_turn
        )
        tracer = cls(pricing=pricing, baseline=baseline)
        cache = RadixTreeKVCache(capacity_tokens=cache_capacity_tokens)

        for idx, raw in enumerate(traces):
            trace = raw if isinstance(raw, AgentTurnTrace) else AgentTurnTrace.from_dict(raw)
            full_tokens = tokenize_text(trace.full_prompt_text)
            prefix_toks = tokenize_text(trace.prefix_text)
            total_in = len(full_tokens)
            prefix_len = min(len(prefix_toks), total_in)
            accumulated_len = total_in - prefix_len

            match = cache.match_prefix(full_tokens)
            cache_read = min(match.matched_tokens, total_in)
            cache_write = total_in - cache_read
            cache.insert(full_tokens)

            unused_schema = min(unused_tool_schema_tokens_per_turn, prefix_len)
            tracer.record_call(
                turn_index=trace.turn_index if trace.turn_index >= 0 else idx,
                prefix_tokens=prefix_len,
                unused_tool_schema_tokens=unused_schema,
                accumulated_context_tokens=accumulated_len,
                new_output_tokens=new_output_tokens_per_turn,
                subagent_calls=0,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                payload_bytes=len(trace.full_prompt_text.encode("utf-8")),
            )
        return tracer

    def report(self) -> HarnessTaxReport:
        """Compute exact cumulative cost, token decomposition, and ``harness_tax_ratio``."""
        base_prefix_ref = self.baseline.baseline_prefix_tokens

        total_cost_usd = 0.0
        baseline_cost_usd = 0.0
        uncached_input_cost_usd = 0.0
        cache_read_cost_usd = 0.0
        cache_write_cost_usd = 0.0
        output_cost_usd = 0.0

        prefix_tokens_total = 0
        unused_tool_schema_tokens = 0
        accumulated_context_tokens_total = 0
        new_output_tokens_total = 0
        uncached_input_tokens = 0
        cache_read_tokens = 0
        cache_write_tokens = 0
        total_input_tokens = 0
        total_tokens = 0
        baseline_4tool_tokens = 0
        payload_bytes_total = 0
        subagent_calls_total = 0

        per_call: list[dict[str, Any]] = []

        for rec in self._records:
            actual_bd = self.pricing.call_cost_breakdown(
                uncached_input_tokens=rec.uncached_input_tokens,
                cache_read_tokens=rec.cache_read_tokens,
                cache_write_tokens=rec.cache_write_tokens,
                output_tokens=rec.new_output_tokens,
            )

            # Baseline 4-tool equivalent for this call: replaces actual static prefix
            # (which may include unused tool schemas or extra system prompt bloat)
            # with the reference 4-tool baseline prefix while preserving the call's
            # cache-read / cache-write / uncached split proportions.
            base_input = base_prefix_ref + rec.accumulated_context_tokens
            actual_input = rec.total_input_tokens

            if actual_input == base_input:
                base_cache_read = float(rec.cache_read_tokens)
                base_cache_write = float(rec.cache_write_tokens)
                base_uncached = float(rec.uncached_input_tokens)
            elif actual_input > 0:
                scale = base_input / actual_input
                base_cache_read = rec.cache_read_tokens * scale
                base_cache_write = rec.cache_write_tokens * scale
                base_uncached = rec.uncached_input_tokens * scale
            else:
                base_cache_read = 0.0
                base_cache_write = 0.0
                base_uncached = float(base_input)

            base_bd = self.pricing.call_cost_breakdown(
                uncached_input_tokens=base_uncached,
                cache_read_tokens=base_cache_read,
                cache_write_tokens=base_cache_write,
                output_tokens=rec.new_output_tokens,
            )

            total_cost_usd += actual_bd["total_usd"]
            baseline_cost_usd += base_bd["total_usd"]
            uncached_input_cost_usd += actual_bd["uncached_input_usd"]
            cache_read_cost_usd += actual_bd["cache_read_usd"]
            cache_write_cost_usd += actual_bd["cache_write_usd"]
            output_cost_usd += actual_bd["output_usd"]

            prefix_tokens_total += rec.prefix_tokens
            unused_tool_schema_tokens += rec.unused_tool_schema_tokens
            accumulated_context_tokens_total += rec.accumulated_context_tokens
            new_output_tokens_total += rec.new_output_tokens
            uncached_input_tokens += rec.uncached_input_tokens
            cache_read_tokens += rec.cache_read_tokens
            cache_write_tokens += rec.cache_write_tokens
            total_input_tokens += rec.total_input_tokens
            total_tokens += rec.total_tokens
            baseline_4tool_tokens += base_input + rec.new_output_tokens
            payload_bytes_total += rec.payload_bytes
            subagent_calls_total += rec.subagent_calls

            call_entry = dict(rec.to_dict())
            call_entry["cost_usd"] = actual_bd["total_usd"]
            call_entry["baseline_4tool_cost_usd"] = base_bd["total_usd"]
            call_entry["uncached_input_cost_usd"] = actual_bd["uncached_input_usd"]
            call_entry["cache_read_cost_usd"] = actual_bd["cache_read_usd"]
            call_entry["cache_write_cost_usd"] = actual_bd["cache_write_usd"]
            call_entry["output_cost_usd"] = actual_bd["output_usd"]
            per_call.append(call_entry)

        if baseline_cost_usd > 0.0:
            harness_tax_ratio = total_cost_usd / baseline_cost_usd
        else:
            harness_tax_ratio = 1.0 if total_cost_usd == 0.0 else float("inf")

        if baseline_4tool_tokens > 0:
            token_tax_ratio = total_tokens / baseline_4tool_tokens
        else:
            token_tax_ratio = 1.0 if total_tokens == 0 else float("inf")

        unused_schema_share = (
            unused_tool_schema_tokens / total_input_tokens
            if total_input_tokens > 0
            else 0.0
        )
        cache_hit_rate = (
            cache_read_tokens / total_input_tokens if total_input_tokens > 0 else 0.0
        )

        return HarnessTaxReport(
            num_calls=len(self._records),
            total_cost_usd=total_cost_usd,
            baseline_4tool_cost_usd=baseline_cost_usd,
            harness_tax_ratio=harness_tax_ratio,
            token_tax_ratio=token_tax_ratio,
            uncached_input_cost_usd=uncached_input_cost_usd,
            cache_read_cost_usd=cache_read_cost_usd,
            cache_write_cost_usd=cache_write_cost_usd,
            output_cost_usd=output_cost_usd,
            prefix_tokens_total=prefix_tokens_total,
            unused_tool_schema_tokens=unused_tool_schema_tokens,
            accumulated_context_tokens_total=accumulated_context_tokens_total,
            new_output_tokens_total=new_output_tokens_total,
            uncached_input_tokens=uncached_input_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            total_input_tokens=total_input_tokens,
            total_tokens=total_tokens,
            baseline_4tool_tokens=baseline_4tool_tokens,
            unused_schema_share=unused_schema_share,
            cache_hit_rate=cache_hit_rate,
            payload_bytes_total=payload_bytes_total,
            subagent_calls_total=subagent_calls_total,
            per_call_breakdown=tuple(per_call),
            pricing=self.pricing,
            baseline=self.baseline,
        )


# ---------------------------------------------------------------------------
# Prefix-to-Context Crossover & ToolOutputCapper Savings Physics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CrossoverReport:
    """Analytical and turn-by-turn prefix-to-context crossover & 2K-cap savings report."""

    prefix_tokens: int
    initial_context_tokens: int
    horizon_turns: int
    tool_output_cap_tokens: int
    t_cross_uncapped: int | None
    t_cross_capped: int | None
    n_star_uncapped: int | None
    n_star_capped: int | None
    uncapped_cumulative_input_tokens: int
    capped_cumulative_input_tokens: int
    total_tokens_saved: int
    uncapped_cost_usd: float
    capped_cost_usd: float
    cost_savings_usd: float
    savings_pct: float
    token_savings_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix_tokens": self.prefix_tokens,
            "initial_context_tokens": self.initial_context_tokens,
            "horizon_turns": self.horizon_turns,
            "tool_output_cap_tokens": self.tool_output_cap_tokens,
            "t_cross_uncapped": self.t_cross_uncapped,
            "t_cross_capped": self.t_cross_capped,
            "n_star_uncapped": self.n_star_uncapped,
            "n_star_capped": self.n_star_capped,
            "uncapped_cumulative_input_tokens": self.uncapped_cumulative_input_tokens,
            "capped_cumulative_input_tokens": self.capped_cumulative_input_tokens,
            "total_tokens_saved": self.total_tokens_saved,
            "uncapped_cost_usd": self.uncapped_cost_usd,
            "capped_cost_usd": self.capped_cost_usd,
            "cost_savings_usd": self.cost_savings_usd,
            "savings_pct": self.savings_pct,
            "token_savings_pct": self.token_savings_pct,
        }


class PrefixToContextCrossover:
    """Computes exact N* cumulative crossover, t_cross, and ToolOutputCapper savings."""

    def __init__(self, *, pricing: PricingModel | None = None) -> None:
        self.pricing = pricing if pricing is not None else PricingModel()

    @staticmethod
    def analytical_crossover(
        *,
        prefix_tokens: int,
        tokens_per_turn: int,
        initial_context_tokens: int = 0,
    ) -> tuple[int | None, int | None]:
        """Closed-form ``(t_cross, N*)`` for constant per-turn context growth ``g``.

        - ``t_cross``: smallest integer ``t >= 1`` where ``C(t) >= P``.
        - ``N*``: smallest integer ``N >= 1`` where ``sum_{t=1}^{N} C(t) >= N * P``.
        """
        _validate_non_negative_int("prefix_tokens", prefix_tokens)
        _validate_non_negative_int("tokens_per_turn", tokens_per_turn)
        _validate_non_negative_int("initial_context_tokens", initial_context_tokens)

        if initial_context_tokens >= prefix_tokens:
            return (1, 1)
        if tokens_per_turn == 0:
            return (None, None)

        gap = prefix_tokens - initial_context_tokens
        t_cross = 1 + math.ceil(gap / tokens_per_turn)
        n_star = 1 + math.ceil((2 * gap) / tokens_per_turn)
        return (t_cross, n_star)

    def _simulate_trajectory(
        self,
        *,
        prefix_tokens: int,
        initial_context_tokens: int,
        per_turn_growth: Sequence[int],
        assistant_tokens_per_turn: int,
    ) -> tuple[int | None, int | None, int, float]:
        """Run exact turn-by-turn KV-cached simulation for a growth sequence."""
        horizon = len(per_turn_growth)
        context = initial_context_tokens
        cumulative_context = 0
        cumulative_input_tokens = 0
        total_cost_usd = 0.0
        t_cross: int | None = None
        n_star: int | None = None

        for idx in range(horizon):
            turn_num = idx + 1
            prompt_tokens = prefix_tokens + context
            cumulative_context += context
            cumulative_input_tokens += prompt_tokens

            if t_cross is None and context >= prefix_tokens:
                t_cross = turn_num
            if n_star is None and cumulative_context >= turn_num * prefix_tokens:
                n_star = turn_num

            if turn_num == 1:
                cache_read = 0
                cache_write = prompt_tokens
            else:
                prev_growth = per_turn_growth[idx - 1]
                cache_read = prompt_tokens - prev_growth
                cache_write = prev_growth

            bd = self.pricing.call_cost_breakdown(
                uncached_input_tokens=0,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                output_tokens=assistant_tokens_per_turn,
            )
            total_cost_usd += bd["total_usd"]
            context += per_turn_growth[idx]

        return t_cross, n_star, cumulative_input_tokens, total_cost_usd

    def evaluate(
        self,
        *,
        prefix_tokens: int,
        horizon_turns: int,
        uncapped_tool_output_tokens: int | Sequence[int] = 8000,
        tool_output_cap_tokens: int = 2000,
        assistant_tokens_per_turn: int = 400,
        initial_context_tokens: int = 0,
    ) -> CrossoverReport:
        """Compare uncapped verbose tool outputs vs. a bounded ``ToolOutputCapper``."""
        _validate_non_negative_int("prefix_tokens", prefix_tokens)
        if isinstance(horizon_turns, bool) or not isinstance(horizon_turns, int) or horizon_turns <= 0:
            raise ValueError(f"horizon_turns must be > 0, got {horizon_turns!r}")
        _validate_non_negative_int("tool_output_cap_tokens", tool_output_cap_tokens)
        _validate_non_negative_int(
            "assistant_tokens_per_turn", assistant_tokens_per_turn
        )
        _validate_non_negative_int("initial_context_tokens", initial_context_tokens)

        if isinstance(uncapped_tool_output_tokens, int):
            _validate_non_negative_int(
                "uncapped_tool_output_tokens", uncapped_tool_output_tokens
            )
            raw_tool_seq = [uncapped_tool_output_tokens] * horizon_turns
            constant_growth = True
        else:
            raw_tool_seq = [
                _validate_non_negative_int("uncapped_tool_output_tokens[i]", int(x))
                for x in uncapped_tool_output_tokens
            ]
            if len(raw_tool_seq) != horizon_turns:
                raise ValueError(
                    "len(uncapped_tool_output_tokens) must equal horizon_turns "
                    f"({len(raw_tool_seq)} != {horizon_turns})"
                )
            constant_growth = len(set(raw_tool_seq)) <= 1

        uncapped_growth = [assistant_tokens_per_turn + t for t in raw_tool_seq]
        capped_growth = [
            assistant_tokens_per_turn + min(t, tool_output_cap_tokens)
            for t in raw_tool_seq
        ]

        t_unc, n_unc, tok_unc, cost_unc = self._simulate_trajectory(
            prefix_tokens=prefix_tokens,
            initial_context_tokens=initial_context_tokens,
            per_turn_growth=uncapped_growth,
            assistant_tokens_per_turn=assistant_tokens_per_turn,
        )
        t_cap, n_cap, tok_cap, cost_cap = self._simulate_trajectory(
            prefix_tokens=prefix_tokens,
            initial_context_tokens=initial_context_tokens,
            per_turn_growth=capped_growth,
            assistant_tokens_per_turn=assistant_tokens_per_turn,
        )

        # If crossover happens past horizon_turns under constant growth, report exact
        # analytical crossover so callers always see exact N* even for short horizons.
        if constant_growth and raw_tool_seq:
            ana_t_unc, ana_n_unc = self.analytical_crossover(
                prefix_tokens=prefix_tokens,
                tokens_per_turn=uncapped_growth[0],
                initial_context_tokens=initial_context_tokens,
            )
            ana_t_cap, ana_n_cap = self.analytical_crossover(
                prefix_tokens=prefix_tokens,
                tokens_per_turn=capped_growth[0],
                initial_context_tokens=initial_context_tokens,
            )
            if t_unc is None:
                t_unc = ana_t_unc
            if n_unc is None:
                n_unc = ana_n_unc
            if t_cap is None:
                t_cap = ana_t_cap
            if n_cap is None:
                n_cap = ana_n_cap

        total_tokens_saved = tok_unc - tok_cap
        cost_savings_usd = cost_unc - cost_cap
        savings_pct = (cost_savings_usd / cost_unc * 100.0) if cost_unc > 0.0 else 0.0
        token_savings_pct = (
            (total_tokens_saved / tok_unc * 100.0) if tok_unc > 0 else 0.0
        )

        return CrossoverReport(
            prefix_tokens=prefix_tokens,
            initial_context_tokens=initial_context_tokens,
            horizon_turns=horizon_turns,
            tool_output_cap_tokens=tool_output_cap_tokens,
            t_cross_uncapped=t_unc,
            t_cross_capped=t_cap,
            n_star_uncapped=n_unc,
            n_star_capped=n_cap,
            uncapped_cumulative_input_tokens=tok_unc,
            capped_cumulative_input_tokens=tok_cap,
            total_tokens_saved=total_tokens_saved,
            uncapped_cost_usd=cost_unc,
            capped_cost_usd=cost_cap,
            cost_savings_usd=cost_savings_usd,
            savings_pct=savings_pct,
            token_savings_pct=token_savings_pct,
        )


# ---------------------------------------------------------------------------
# Compaction Breakeven Controller & Early-Compaction Penalty Physics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CompactionDecision:
    """Decision returned by ``CompactionBreakevenController.should_compact``."""

    should_compact: bool
    net_cost_delta_usd: float
    breakeven_remaining_turns: int | None
    reason: str
    monotonic_remaining_cost_usd: float
    compacted_remaining_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_compact": self.should_compact,
            "net_cost_delta_usd": self.net_cost_delta_usd,
            "breakeven_remaining_turns": self.breakeven_remaining_turns,
            "reason": self.reason,
            "monotonic_remaining_cost_usd": self.monotonic_remaining_cost_usd,
            "compacted_remaining_cost_usd": self.compacted_remaining_cost_usd,
        }


@dataclass(frozen=True, slots=True)
class EarlyCompactionPenaltyReport:
    """Quantifies total cost across monotonic append, early compaction, and breakeven compaction."""

    total_turns: int
    early_compact_turn: int
    monotonic_cost_usd: float
    early_compaction_cost_usd: float
    breakeven_compaction_cost_usd: float
    early_vs_monotonic_penalty_usd: float
    early_vs_breakeven_penalty_usd: float
    early_compaction_increases_cost: bool
    breakeven_compacted_at_turn: int | None
    monotonic_cache_write_tokens: int
    early_compaction_cache_write_tokens: int
    early_compaction_total_turns: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_turns": self.total_turns,
            "early_compact_turn": self.early_compact_turn,
            "monotonic_cost_usd": self.monotonic_cost_usd,
            "early_compaction_cost_usd": self.early_compaction_cost_usd,
            "breakeven_compaction_cost_usd": self.breakeven_compaction_cost_usd,
            "early_vs_monotonic_penalty_usd": self.early_vs_monotonic_penalty_usd,
            "early_vs_breakeven_penalty_usd": self.early_vs_breakeven_penalty_usd,
            "early_compaction_increases_cost": self.early_compaction_increases_cost,
            "breakeven_compacted_at_turn": self.breakeven_compacted_at_turn,
            "monotonic_cache_write_tokens": self.monotonic_cache_write_tokens,
            "early_compaction_cache_write_tokens": self.early_compaction_cache_write_tokens,
            "early_compaction_total_turns": self.early_compaction_total_turns,
        }


class CompactionBreakevenController:
    """Cost-aware compaction controller modeling cache-write invalidation + extra turns."""

    def __init__(
        self,
        *,
        pricing: PricingModel | None = None,
        cache_write_multiplier: float | None = None,
        compaction_extra_turns: int = 2,
        residual_context_ratio: float = 0.20,
        summary_generation_output_tokens: int = 400,
        prefix_preserved_on_compaction: bool = True,
    ) -> None:
        base_pricing = pricing if pricing is not None else PricingModel()
        if cache_write_multiplier is not None:
            mult = _validate_non_negative_float(
                "cache_write_multiplier", cache_write_multiplier
            )
            self.pricing = PricingModel(
                uncached_input_cost_per_million=base_pricing.uncached_input_cost_per_million,
                cache_read_cost_per_million=base_pricing.cache_read_cost_per_million,
                cache_write_cost_per_million=(
                    base_pricing.uncached_input_cost_per_million * mult
                ),
                output_cost_per_million=base_pricing.output_cost_per_million,
            )
        else:
            self.pricing = base_pricing

        _validate_non_negative_int("compaction_extra_turns", compaction_extra_turns)
        if not math.isfinite(residual_context_ratio) or not (
            0.0 <= residual_context_ratio < 1.0
        ):
            raise ValueError(
                "residual_context_ratio must be in [0.0, 1.0), "
                f"got {residual_context_ratio!r}"
            )
        _validate_non_negative_int(
            "summary_generation_output_tokens", summary_generation_output_tokens
        )

        self.compaction_extra_turns = compaction_extra_turns
        self.residual_context_ratio = residual_context_ratio
        self.summary_generation_output_tokens = summary_generation_output_tokens
        self.prefix_preserved_on_compaction = prefix_preserved_on_compaction

    def _remaining_costs(
        self,
        *,
        current_context_tokens: int,
        remaining_turns: int,
        prefix_tokens: int,
        tokens_per_turn: int,
        output_tokens_per_turn: int,
    ) -> tuple[float, float]:
        """Return ``(monotonic_cost_usd, compacted_cost_usd)`` for ``remaining_turns``."""
        if remaining_turns == 0:
            return (0.0, 0.0)

        r = remaining_turns
        p = prefix_tokens
        c = current_context_tokens
        g = tokens_per_turn
        o = output_tokens_per_turn

        # Branch A: Monotonic append for r remaining turns (j = 0 .. r - 1)
        # Turn j prompt length is p + c + j*g.
        # Turn 0 reads p + max(0, c - g) from cache and writes min(c, g);
        # turns j = 1..r-1 read p + c + (j-1)*g and write g.
        first_mono_write = min(c, g)
        first_mono_read = p + c - first_mono_write
        sub_mono_turns = r - 1
        sub_mono_read = (
            sub_mono_turns * (p + c) + g * (sub_mono_turns * (sub_mono_turns - 1) // 2)
        )
        sub_mono_write = sub_mono_turns * g

        mono_cache_read = first_mono_read + sub_mono_read
        mono_cache_write = first_mono_write + sub_mono_write
        mono_output = r * o
        mono_cost = self.pricing.call_cost_breakdown(
            uncached_input_tokens=0,
            cache_read_tokens=mono_cache_read,
            cache_write_tokens=mono_cache_write,
            output_tokens=mono_output,
        )["total_usd"]

        # Branch B: Compact now -> residual context c_comp, plus compaction_extra_turns
        c_comp = int(math.floor(c * self.residual_context_ratio))
        r_prime = r + self.compaction_extra_turns

        # Summary generation call reads current prefix + context from cache
        summary_cost = 0.0
        if self.summary_generation_output_tokens > 0:
            summary_cost = self.pricing.call_cost_breakdown(
                uncached_input_tokens=0,
                cache_read_tokens=p + c,
                cache_write_tokens=0,
                output_tokens=self.summary_generation_output_tokens,
            )["total_usd"]

        # Post-compaction turn 0 prompt length is p + c_comp.
        # Incurs KV-cache invalidation write on c_comp (and p if not preserved).
        if self.prefix_preserved_on_compaction:
            first_cache_read = p
            first_cache_write = c_comp
        else:
            first_cache_read = 0
            first_cache_write = p + c_comp

        # Subsequent turns j = 1 .. r_prime - 1 have prompt length p + c_comp + j*g,
        # reading p + c_comp + (j-1)*g and writing g.
        subsequent_turns = r_prime - 1
        sub_cache_read = (
            subsequent_turns * (p + c_comp)
            + g * (subsequent_turns * (subsequent_turns - 1) // 2)
        )
        sub_cache_write = subsequent_turns * g

        comp_cost = summary_cost + self.pricing.call_cost_breakdown(
            uncached_input_tokens=0,
            cache_read_tokens=first_cache_read + sub_cache_read,
            cache_write_tokens=first_cache_write + sub_cache_write,
            output_tokens=r_prime * o,
        )["total_usd"]

        return (mono_cost, comp_cost)

    def should_compact(
        self,
        current_context_tokens: int,
        remaining_expected_turns: int,
        prefix_tokens: int,
        *,
        tokens_per_turn: int = 1000,
        output_tokens_per_turn: int = 300,
        max_breakeven_search_turns: int = 500,
    ) -> CompactionDecision:
        """Decide whether compacting now reduces expected remaining USD cost."""
        _validate_non_negative_int("current_context_tokens", current_context_tokens)
        _validate_non_negative_int(
            "remaining_expected_turns", remaining_expected_turns
        )
        _validate_non_negative_int("prefix_tokens", prefix_tokens)
        _validate_non_negative_int("tokens_per_turn", tokens_per_turn)
        _validate_non_negative_int("output_tokens_per_turn", output_tokens_per_turn)

        mono_cost, comp_cost = self._remaining_costs(
            current_context_tokens=current_context_tokens,
            remaining_turns=remaining_expected_turns,
            prefix_tokens=prefix_tokens,
            tokens_per_turn=tokens_per_turn,
            output_tokens_per_turn=output_tokens_per_turn,
        )
        net_delta = comp_cost - mono_cost

        # Compute exact breakeven_remaining_turns analytically (linear in r):
        # delta(r) = fixed_overhead + r * slope
        c_comp = int(math.floor(current_context_tokens * self.residual_context_ratio))
        saved_context = current_context_tokens - c_comp
        extra_drift_per_turn = self.compaction_extra_turns * tokens_per_turn
        net_tokens_saved_per_turn = saved_context - extra_drift_per_turn

        breakeven_turns: int | None = None
        if net_tokens_saved_per_turn > 0 and self.pricing.cache_read_cost_per_million > 0.0:
            # Verify via exact _remaining_costs at r=1 and slope to avoid any rounding error
            mono_1, comp_1 = self._remaining_costs(
                current_context_tokens=current_context_tokens,
                remaining_turns=1,
                prefix_tokens=prefix_tokens,
                tokens_per_turn=tokens_per_turn,
                output_tokens_per_turn=output_tokens_per_turn,
            )
            delta_1 = comp_1 - mono_1
            if delta_1 < 0.0:
                breakeven_turns = 1
            else:
                slope = (
                    -net_tokens_saved_per_turn
                    * self.pricing.cache_read_cost_per_million
                    / 1_000_000.0
                )
                # delta(r) = delta_1 + (r - 1) * slope < 0  =>  r > 1 + delta_1 / (-slope)
                est_r = 1 + int(math.floor(delta_1 / (-slope))) + 1
                if est_r <= max_breakeven_search_turns:
                    # Fine-tune around est_r using exact _remaining_costs
                    cand = max(1, est_r - 1)
                    while cand <= max_breakeven_search_turns:
                        m_c, c_c = self._remaining_costs(
                            current_context_tokens=current_context_tokens,
                            remaining_turns=cand,
                            prefix_tokens=prefix_tokens,
                            tokens_per_turn=tokens_per_turn,
                            output_tokens_per_turn=output_tokens_per_turn,
                        )
                        if c_c < m_c:
                            breakeven_turns = cand
                            break
                        cand += 1

        if remaining_expected_turns == 0:
            return CompactionDecision(
                should_compact=False,
                net_cost_delta_usd=0.0,
                breakeven_remaining_turns=breakeven_turns,
                reason="no_remaining_turns",
                monotonic_remaining_cost_usd=0.0,
                compacted_remaining_cost_usd=0.0,
            )

        if net_delta < 0.0:
            return CompactionDecision(
                should_compact=True,
                net_cost_delta_usd=net_delta,
                breakeven_remaining_turns=breakeven_turns,
                reason=(
                    f"saves_${-net_delta:.6f}_usd_over_{remaining_expected_turns}_turns"
                ),
                monotonic_remaining_cost_usd=mono_cost,
                compacted_remaining_cost_usd=comp_cost,
            )

        if breakeven_turns is None:
            reason = (
                "early_compaction_never_breaks_even: "
                "extra_turn_drift_exceeds_context_savings"
            )
        else:
            reason = (
                f"remaining_turns_{remaining_expected_turns}_below_breakeven_"
                f"{breakeven_turns}: cache_write_and_extra_turn_penalty_dominates"
            )

        return CompactionDecision(
            should_compact=False,
            net_cost_delta_usd=net_delta,
            breakeven_remaining_turns=breakeven_turns,
            reason=reason,
            monotonic_remaining_cost_usd=mono_cost,
            compacted_remaining_cost_usd=comp_cost,
        )

    def _simulate_full_session(
        self,
        *,
        total_turns: int,
        prefix_tokens: int,
        tokens_per_turn: int,
        output_tokens_per_turn: int,
        compact_at_turn: int | None,
    ) -> tuple[float, int, int]:
        """Simulate a full session with optional single compaction at ``compact_at_turn``."""
        context = 0
        total_cost = 0.0
        total_cache_write = 0
        effective_turns = total_turns + (
            self.compaction_extra_turns if compact_at_turn is not None else 0
        )
        just_compacted = False
        turns_executed = 0

        for step in range(1, effective_turns + 1):
            # Trigger compaction right before step == compact_at_turn
            if compact_at_turn is not None and step == compact_at_turn:
                if self.summary_generation_output_tokens > 0:
                    total_cost += self.pricing.call_cost_breakdown(
                        uncached_input_tokens=0,
                        cache_read_tokens=prefix_tokens + context,
                        cache_write_tokens=0,
                        output_tokens=self.summary_generation_output_tokens,
                    )["total_usd"]
                context = int(math.floor(context * self.residual_context_ratio))
                just_compacted = True

            if step == 1:
                cache_read = 0
                cache_write = prefix_tokens + context
            elif just_compacted:
                if self.prefix_preserved_on_compaction:
                    cache_read = prefix_tokens
                    cache_write = context
                else:
                    cache_read = 0
                    cache_write = prefix_tokens + context
                just_compacted = False
            else:
                cache_write = min(context, tokens_per_turn)
                cache_read = prefix_tokens + context - cache_write

            total_cache_write += cache_write
            total_cost += self.pricing.call_cost_breakdown(
                uncached_input_tokens=0,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                output_tokens=output_tokens_per_turn,
            )["total_usd"]
            context += tokens_per_turn
            turns_executed += 1

        return total_cost, total_cache_write, turns_executed

    def evaluate_early_compaction_penalty(
        self,
        *,
        total_turns: int = 20,
        early_compact_turn: int = 5,
        prefix_tokens: int = 2000,
        tokens_per_turn: int = 1000,
        output_tokens_per_turn: int = 300,
    ) -> EarlyCompactionPenaltyReport:
        """Compare monotonic append, early compaction, and breakeven-triggered compaction."""
        if isinstance(total_turns, bool) or not isinstance(total_turns, int) or total_turns < 2:
            raise ValueError(f"total_turns must be >= 2, got {total_turns!r}")
        if (
            isinstance(early_compact_turn, bool)
            or not isinstance(early_compact_turn, int)
            or not (2 <= early_compact_turn <= total_turns)
        ):
            raise ValueError(
                f"early_compact_turn must be in [2, {total_turns}], got {early_compact_turn!r}"
            )
        _validate_non_negative_int("prefix_tokens", prefix_tokens)
        _validate_non_negative_int("tokens_per_turn", tokens_per_turn)
        _validate_non_negative_int("output_tokens_per_turn", output_tokens_per_turn)

        mono_cost, mono_writes, _ = self._simulate_full_session(
            total_turns=total_turns,
            prefix_tokens=prefix_tokens,
            tokens_per_turn=tokens_per_turn,
            output_tokens_per_turn=output_tokens_per_turn,
            compact_at_turn=None,
        )
        early_cost, early_writes, early_turns = self._simulate_full_session(
            total_turns=total_turns,
            prefix_tokens=prefix_tokens,
            tokens_per_turn=tokens_per_turn,
            output_tokens_per_turn=output_tokens_per_turn,
            compact_at_turn=early_compact_turn,
        )

        # Find first turn where breakeven controller approves compaction (if any)
        breakeven_compact_turn: int | None = None
        for turn in range(2, total_turns + 1):
            ctx_at_turn = (turn - 1) * tokens_per_turn
            remaining = total_turns - turn + 1
            decision = self.should_compact(
                current_context_tokens=ctx_at_turn,
                remaining_expected_turns=remaining,
                prefix_tokens=prefix_tokens,
                tokens_per_turn=tokens_per_turn,
                output_tokens_per_turn=output_tokens_per_turn,
            )
            if decision.should_compact:
                breakeven_compact_turn = turn
                break

        breakeven_cost, _, _ = self._simulate_full_session(
            total_turns=total_turns,
            prefix_tokens=prefix_tokens,
            tokens_per_turn=tokens_per_turn,
            output_tokens_per_turn=output_tokens_per_turn,
            compact_at_turn=breakeven_compact_turn,
        )

        return EarlyCompactionPenaltyReport(
            total_turns=total_turns,
            early_compact_turn=early_compact_turn,
            monotonic_cost_usd=mono_cost,
            early_compaction_cost_usd=early_cost,
            breakeven_compaction_cost_usd=breakeven_cost,
            early_vs_monotonic_penalty_usd=early_cost - mono_cost,
            early_vs_breakeven_penalty_usd=early_cost - breakeven_cost,
            early_compaction_increases_cost=early_cost > mono_cost,
            breakeven_compacted_at_turn=breakeven_compact_turn,
            monotonic_cache_write_tokens=mono_writes,
            early_compaction_cache_write_tokens=early_writes,
            early_compaction_total_turns=early_turns,
        )
