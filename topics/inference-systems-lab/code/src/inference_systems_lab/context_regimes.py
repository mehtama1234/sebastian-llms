"""Long-horizon coding-agent context regime benchmarks and KV-cache breakeven analysis.

Models and compares three multi-turn coding-agent context management regimes using the
real compressed ``RadixTreeKVCache`` and analytical ``roofline.analyze_prefill`` engine:

1. ``monotonic_append``: Append-only conversation history. Maximizes prefix-cache hit
   rate, but incurs quadratic O(N^2) cumulative input tokens and unbounded peak context.
2. ``threshold_compaction``: Append-only until ``compaction_threshold_tokens`` (e.g.
   80-90% of the context window), then summarize older turns while keeping a verbatim
   recent tail, causing a prefix-cache rebuild at each compaction boundary.
3. ``freehand_sawtooth``: Model-initiated subtask-boundary ``transcript.json`` resets
   every ``subtask_turns`` turns (modeling Freehand, arXiv:2612.02442v1 Figure 6b).
   Incurs periodic prefix-cache misses at reset turns, but caps peak context and reduces
   cumulative input tokens from O(N^2) to O(N), yielding strictly lower total cost past
   a finite breakeven turn horizon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from inference_systems_lab.radix_cache import RadixTreeKVCache
from inference_systems_lab.roofline import (
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    ArchitectureSpec,
    HardwareSpec,
    analyze_prefill,
)

RegimeName = Literal["monotonic_append", "threshold_compaction", "freehand_sawtooth"]
ALL_REGIMES: tuple[RegimeName, ...] = (
    "monotonic_append",
    "threshold_compaction",
    "freehand_sawtooth",
)

# Disjoint integer token-ID namespaces so RadixTreeKVCache prefix matches are exact
# and free of accidental collisions across system prompts, turns, and summaries.
_SYSTEM_TOKEN_BASE: int = 1
_TURN_TOKEN_BASE: int = 10_000_000
_COMPACTION_SUMMARY_BASE: int = 1_000_000_000
_HANDOFF_SUMMARY_BASE: int = 2_000_000_000


@dataclass(slots=True)
class ContextRegimeConfig:
    """Configuration for long-horizon coding-agent context regime simulation."""

    num_turns: int = 48
    system_prompt_tokens: int = 2000
    tokens_per_turn: int = 1000
    context_window_tokens: int = 32_000
    compaction_threshold_tokens: int = 25_600
    compaction_summary_tokens: int = 1200
    compaction_tail_turns: int = 2
    subtask_turns: int = 8
    handoff_summary_tokens: int = 1200
    cache_capacity_tokens: int = 262_144
    uncached_input_cost_per_million: float = 3.0
    cached_input_cost_per_million: float = 0.30
    model_key: str = "llama3_8b_gqa"
    hw_key: str = "h100_sxm"

    def __post_init__(self) -> None:
        if self.num_turns <= 0:
            raise ValueError(f"num_turns must be > 0, got {self.num_turns}")
        if self.system_prompt_tokens < 0:
            raise ValueError(
                f"system_prompt_tokens must be >= 0, got {self.system_prompt_tokens}"
            )
        if self.tokens_per_turn <= 0:
            raise ValueError(f"tokens_per_turn must be > 0, got {self.tokens_per_turn}")
        if self.context_window_tokens <= 0:
            raise ValueError(
                f"context_window_tokens must be > 0, got {self.context_window_tokens}"
            )
        if self.compaction_threshold_tokens <= 0:
            raise ValueError(
                f"compaction_threshold_tokens must be > 0, got {self.compaction_threshold_tokens}"
            )
        if self.compaction_summary_tokens < 0:
            raise ValueError(
                f"compaction_summary_tokens must be >= 0, got {self.compaction_summary_tokens}"
            )
        if self.compaction_tail_turns < 0:
            raise ValueError(
                f"compaction_tail_turns must be >= 0, got {self.compaction_tail_turns}"
            )
        if self.subtask_turns <= 0:
            raise ValueError(f"subtask_turns must be > 0, got {self.subtask_turns}")
        if self.handoff_summary_tokens < 0:
            raise ValueError(
                f"handoff_summary_tokens must be >= 0, got {self.handoff_summary_tokens}"
            )
        if self.cache_capacity_tokens <= 0:
            raise ValueError(
                f"cache_capacity_tokens must be > 0, got {self.cache_capacity_tokens}"
            )
        if (
            not math.isfinite(self.uncached_input_cost_per_million)
            or self.uncached_input_cost_per_million < 0.0
        ):
            raise ValueError(
                "uncached_input_cost_per_million must be finite and >= 0, "
                f"got {self.uncached_input_cost_per_million}"
            )
        if (
            not math.isfinite(self.cached_input_cost_per_million)
            or self.cached_input_cost_per_million < 0.0
        ):
            raise ValueError(
                "cached_input_cost_per_million must be finite and >= 0, "
                f"got {self.cached_input_cost_per_million}"
            )
        if self.model_key not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown model_key {self.model_key!r}; expected one of {sorted(MODEL_PRESETS)}"
            )
        if self.hw_key not in HARDWARE_PRESETS:
            raise ValueError(
                f"Unknown hw_key {self.hw_key!r}; expected one of {sorted(HARDWARE_PRESETS)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_turns": self.num_turns,
            "system_prompt_tokens": self.system_prompt_tokens,
            "tokens_per_turn": self.tokens_per_turn,
            "context_window_tokens": self.context_window_tokens,
            "compaction_threshold_tokens": self.compaction_threshold_tokens,
            "compaction_summary_tokens": self.compaction_summary_tokens,
            "compaction_tail_turns": self.compaction_tail_turns,
            "subtask_turns": self.subtask_turns,
            "handoff_summary_tokens": self.handoff_summary_tokens,
            "cache_capacity_tokens": self.cache_capacity_tokens,
            "uncached_input_cost_per_million": self.uncached_input_cost_per_million,
            "cached_input_cost_per_million": self.cached_input_cost_per_million,
            "model_key": self.model_key,
            "hw_key": self.hw_key,
        }


@dataclass(slots=True)
class RegimeBenchmarkResult:
    """Aggregate KV-cache, roofline TTFT, and input-cost metrics for one context regime."""

    regime: RegimeName
    num_turns: int
    peak_context_tokens: int
    mean_context_tokens: float
    cumulative_input_tokens: int
    cached_tokens: int
    uncached_prefill_tokens: int
    prefix_hit_rate: float
    prefix_resets: int
    effective_ttft_ms: float
    mean_ttft_ms: float
    estimated_cost_usd: float
    evicted_tokens: int
    per_turn_context_tokens: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "num_turns": self.num_turns,
            "peak_context_tokens": self.peak_context_tokens,
            "mean_context_tokens": self.mean_context_tokens,
            "cumulative_input_tokens": self.cumulative_input_tokens,
            "cached_tokens": self.cached_tokens,
            "uncached_prefill_tokens": self.uncached_prefill_tokens,
            "prefix_hit_rate": self.prefix_hit_rate,
            "prefix_resets": self.prefix_resets,
            "effective_ttft_ms": self.effective_ttft_ms,
            "mean_ttft_ms": self.mean_ttft_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
            "evicted_tokens": self.evicted_tokens,
            "per_turn_context_tokens": list(self.per_turn_context_tokens),
        }


@dataclass(slots=True)
class BreakevenReport:
    """Cross-regime comparison and sawtooth vs. monotonic KV-cache breakeven report."""

    config: ContextRegimeConfig
    model_name: str
    hardware_name: str
    results: dict[str, RegimeBenchmarkResult]
    breakeven_turn: int | None
    max_turns_swept: int
    sawtooth_vs_monotonic_cost_ratio: float
    sawtooth_vs_monotonic_peak_ratio: float
    sawtooth_vs_monotonic_tokens_ratio: float
    sawtooth_vs_compaction_cost_ratio: float
    horizon_sweep: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "model_name": self.model_name,
            "hardware_name": self.hardware_name,
            "results": {k: v.to_dict() for k, v in self.results.items()},
            "breakeven_turn": self.breakeven_turn,
            "max_turns_swept": self.max_turns_swept,
            "sawtooth_vs_monotonic_cost_ratio": self.sawtooth_vs_monotonic_cost_ratio,
            "sawtooth_vs_monotonic_peak_ratio": self.sawtooth_vs_monotonic_peak_ratio,
            "sawtooth_vs_monotonic_tokens_ratio": self.sawtooth_vs_monotonic_tokens_ratio,
            "sawtooth_vs_compaction_cost_ratio": self.sawtooth_vs_compaction_cost_ratio,
            "horizon_sweep": list(self.horizon_sweep),
        }


def _make_block(base: int, length: int) -> tuple[int, ...]:
    """Create a deterministic contiguous integer token-ID block of exact length."""
    if length <= 0:
        return ()
    return tuple(range(base, base + length))


def _estimate_input_cost_usd(
    cached_tokens: int,
    uncached_tokens: int,
    config: ContextRegimeConfig,
) -> float:
    return (
        cached_tokens * config.cached_input_cost_per_million
        + uncached_tokens * config.uncached_input_cost_per_million
    ) / 1_000_000.0


def _run_regime_trace(
    regime: RegimeName,
    config: ContextRegimeConfig,
    total_turns: int,
    model: ArchitectureSpec,
    hw: HardwareSpec,
) -> tuple[RegimeBenchmarkResult, list[dict[str, Any]]]:
    """Replay a single context regime through RadixTreeKVCache + Roofline prefill.

    Returns both the final ``RegimeBenchmarkResult`` at ``total_turns`` and per-turn
    cumulative snapshots so horizon breakeven sweeps reuse one exact O(N^2) pass.
    """
    if regime not in ALL_REGIMES:
        raise ValueError(f"regime must be one of {ALL_REGIMES}, got {regime!r}")

    cache = RadixTreeKVCache(capacity_tokens=config.cache_capacity_tokens)
    static_prefix = _make_block(_SYSTEM_TOKEN_BASE, config.system_prompt_tokens)
    turn_stride = max(config.tokens_per_turn + 1, 1)
    compaction_stride = max(config.compaction_summary_tokens + 1, 1)
    handoff_stride = max(config.handoff_summary_tokens + 1, 1)

    summary_block: tuple[int, ...] = ()
    active_turns: list[tuple[int, ...]] = []
    prefix_resets = 0

    peak_context = 0
    cumulative_input = 0
    cached_total = 0
    uncached_total = 0
    effective_ttft_ms = 0.0
    per_turn_contexts: list[int] = []
    snapshots: list[dict[str, Any]] = []

    for turn_idx in range(total_turns):
        turn_tokens = _make_block(
            _TURN_TOKEN_BASE + turn_idx * turn_stride,
            config.tokens_per_turn,
        )

        if regime == "monotonic_append":
            active_turns.append(turn_tokens)

        elif regime == "threshold_compaction":
            prospective_len = (
                len(static_prefix)
                + len(summary_block)
                + sum(len(blk) for blk in active_turns)
                + len(turn_tokens)
            )
            if prospective_len > config.compaction_threshold_tokens and len(active_turns) > 0:
                prefix_resets += 1
                summary_block = _make_block(
                    _COMPACTION_SUMMARY_BASE + prefix_resets * compaction_stride,
                    config.compaction_summary_tokens,
                )
                if config.compaction_tail_turns > 0:
                    active_turns = active_turns[-config.compaction_tail_turns :]
                else:
                    active_turns = []
            active_turns.append(turn_tokens)

        elif regime == "freehand_sawtooth":
            if turn_idx > 0 and (turn_idx % config.subtask_turns == 0):
                prefix_resets += 1
                summary_block = _make_block(
                    _HANDOFF_SUMMARY_BASE + prefix_resets * handoff_stride,
                    config.handoff_summary_tokens,
                )
                active_turns = []
            active_turns.append(turn_tokens)

        prompt_parts: list[tuple[int, ...]] = [static_prefix]
        if summary_block:
            prompt_parts.append(summary_block)
        prompt_parts.extend(active_turns)
        prompt_tokens: list[int] = []
        for part in prompt_parts:
            prompt_tokens.extend(part)

        seq_len = len(prompt_tokens)
        ins = cache.insert(prompt_tokens, pin=False)
        cached_len = ins.cached_prefix_len
        uncached_len = seq_len - cached_len

        prefill = analyze_prefill(
            model=model,
            hw=hw,
            batch_size=1,
            seq_len=seq_len,
            cached_prefix_len=cached_len,
        )

        peak_context = max(peak_context, seq_len)
        cumulative_input += seq_len
        cached_total += cached_len
        uncached_total += uncached_len
        effective_ttft_ms += prefill.latency_s * 1e3
        per_turn_contexts.append(seq_len)

        cost_so_far = _estimate_input_cost_usd(cached_total, uncached_total, config)
        snapshots.append(
            {
                "turn": turn_idx + 1,
                "context_tokens": seq_len,
                "peak_context_tokens": peak_context,
                "cumulative_input_tokens": cumulative_input,
                "cached_tokens": cached_total,
                "uncached_prefill_tokens": uncached_total,
                "prefix_hit_rate": (
                    cached_total / cumulative_input if cumulative_input > 0 else 0.0
                ),
                "prefix_resets": prefix_resets,
                "effective_ttft_ms": effective_ttft_ms,
                "estimated_cost_usd": cost_so_far,
            }
        )

    cache.validate_invariants()
    hit_rate = cached_total / cumulative_input if cumulative_input > 0 else 0.0
    total_cost = _estimate_input_cost_usd(cached_total, uncached_total, config)

    result = RegimeBenchmarkResult(
        regime=regime,
        num_turns=total_turns,
        peak_context_tokens=peak_context,
        mean_context_tokens=cumulative_input / total_turns if total_turns > 0 else 0.0,
        cumulative_input_tokens=cumulative_input,
        cached_tokens=cached_total,
        uncached_prefill_tokens=uncached_total,
        prefix_hit_rate=hit_rate,
        prefix_resets=prefix_resets,
        effective_ttft_ms=effective_ttft_ms,
        mean_ttft_ms=effective_ttft_ms / total_turns if total_turns > 0 else 0.0,
        estimated_cost_usd=total_cost,
        evicted_tokens=cache.evicted_tokens_total,
        per_turn_context_tokens=tuple(per_turn_contexts),
    )
    return result, snapshots


def simulate_context_regime(
    regime: RegimeName,
    config: ContextRegimeConfig | None = None,
    *,
    model: ArchitectureSpec | None = None,
    hw: HardwareSpec | None = None,
) -> RegimeBenchmarkResult:
    """Simulate a single coding-agent context regime across ``config.num_turns`` turns."""
    cfg = config or ContextRegimeConfig()
    resolved_model = model or MODEL_PRESETS[cfg.model_key]
    resolved_hw = hw or HARDWARE_PRESETS[cfg.hw_key]
    result, _ = _run_regime_trace(
        regime=regime,
        config=cfg,
        total_turns=cfg.num_turns,
        model=resolved_model,
        hw=resolved_hw,
    )
    return result


def find_sawtooth_breakeven_horizon(
    config: ContextRegimeConfig | None = None,
    *,
    max_turns: int | None = None,
    model: ArchitectureSpec | None = None,
    hw: HardwareSpec | None = None,
) -> BreakevenReport:
    """Sweep turn horizons to find the exact turn where freehand_sawtooth beats monotonic_append.

    Evaluates all three regimes at ``config.num_turns`` and sweeps ``1..sweep_max``
    to locate the first turn horizon ``breakeven_turn`` where ``freehand_sawtooth``
    achieves strictly lower ``estimated_cost_usd`` than ``monotonic_append`` despite
    periodic subtask-boundary prefix-cache resets.
    """
    cfg = config or ContextRegimeConfig()
    resolved_model = model or MODEL_PRESETS[cfg.model_key]
    resolved_hw = hw or HARDWARE_PRESETS[cfg.hw_key]

    sweep_max = max_turns if max_turns is not None else max(cfg.num_turns, cfg.subtask_turns * 10)
    if sweep_max <= 0:
        raise ValueError(f"max_turns must be > 0, got {sweep_max}")

    # Run monotonic_append and freehand_sawtooth up to max(cfg.num_turns, sweep_max) in one pass
    eval_max = max(cfg.num_turns, sweep_max)
    _, mono_snaps = _run_regime_trace(
        regime="monotonic_append",
        config=cfg,
        total_turns=eval_max,
        model=resolved_model,
        hw=resolved_hw,
    )
    _, saw_snaps = _run_regime_trace(
        regime="freehand_sawtooth",
        config=cfg,
        total_turns=eval_max,
        model=resolved_model,
        hw=resolved_hw,
    )

    breakeven_turn: int | None = None
    horizon_sweep: list[dict[str, Any]] = []
    for idx in range(sweep_max):
        m = mono_snaps[idx]
        s = saw_snaps[idx]
        turn_num = idx + 1
        delta_cost = s["estimated_cost_usd"] - m["estimated_cost_usd"]
        if breakeven_turn is None and s["estimated_cost_usd"] < m["estimated_cost_usd"]:
            breakeven_turn = turn_num
        horizon_sweep.append(
            {
                "turn": turn_num,
                "monotonic_cost_usd": m["estimated_cost_usd"],
                "sawtooth_cost_usd": s["estimated_cost_usd"],
                "cost_delta_usd": delta_cost,
                "monotonic_cumulative_tokens": m["cumulative_input_tokens"],
                "sawtooth_cumulative_tokens": s["cumulative_input_tokens"],
                "monotonic_peak_tokens": m["peak_context_tokens"],
                "sawtooth_peak_tokens": s["peak_context_tokens"],
            }
        )

    results: dict[str, RegimeBenchmarkResult] = {}
    for reg in ALL_REGIMES:
        results[reg] = simulate_context_regime(
            regime=reg,
            config=cfg,
            model=resolved_model,
            hw=resolved_hw,
        )

    mono_res = results["monotonic_append"]
    comp_res = results["threshold_compaction"]
    saw_res = results["freehand_sawtooth"]

    cost_ratio_mono = (
        saw_res.estimated_cost_usd / mono_res.estimated_cost_usd
        if mono_res.estimated_cost_usd > 0.0
        else 1.0
    )
    peak_ratio_mono = (
        saw_res.peak_context_tokens / mono_res.peak_context_tokens
        if mono_res.peak_context_tokens > 0
        else 1.0
    )
    tokens_ratio_mono = (
        saw_res.cumulative_input_tokens / mono_res.cumulative_input_tokens
        if mono_res.cumulative_input_tokens > 0
        else 1.0
    )
    cost_ratio_comp = (
        saw_res.estimated_cost_usd / comp_res.estimated_cost_usd
        if comp_res.estimated_cost_usd > 0.0
        else 1.0
    )

    return BreakevenReport(
        config=cfg,
        model_name=resolved_model.name,
        hardware_name=resolved_hw.name,
        results=results,
        breakeven_turn=breakeven_turn,
        max_turns_swept=sweep_max,
        sawtooth_vs_monotonic_cost_ratio=cost_ratio_mono,
        sawtooth_vs_monotonic_peak_ratio=peak_ratio_mono,
        sawtooth_vs_monotonic_tokens_ratio=tokens_ratio_mono,
        sawtooth_vs_compaction_cost_ratio=cost_ratio_comp,
        horizon_sweep=horizon_sweep,
    )


def compare_context_regimes(
    config: ContextRegimeConfig | None = None,
    *,
    model: ArchitectureSpec | None = None,
    hw: HardwareSpec | None = None,
    max_breakeven_turns: int | None = None,
) -> BreakevenReport:
    """Compare monotonic_append, threshold_compaction, and freehand_sawtooth side-by-side."""
    return find_sawtooth_breakeven_horizon(
        config=config,
        max_turns=max_breakeven_turns,
        model=model,
        hw=hw,
    )


def render_context_regimes_markdown(report: BreakevenReport) -> str:
    """Render a Markdown comparison and breakeven report for the three context regimes."""
    cfg = report.config
    lines = [
        f"## Context Regimes & Sawtooth KV-Cache Breakeven ({report.model_name} on {report.hardware_name})",
        "",
        (
            f"- **Horizon**: `{cfg.num_turns}` turns | **System prefix**: `{cfg.system_prompt_tokens}` tok | "
            f"**Tokens/turn**: `{cfg.tokens_per_turn}` | **Subtask reset cadence**: every `{cfg.subtask_turns}` turns "
            f"(`handoff={cfg.handoff_summary_tokens}` tok)"
        ),
        (
            f"- **Compaction threshold**: `{cfg.compaction_threshold_tokens}` / `{cfg.context_window_tokens}` tok "
            f"(`summary={cfg.compaction_summary_tokens}` tok, `tail={cfg.compaction_tail_turns}` turns) | "
            f"**Pricing**: `${cfg.uncached_input_cost_per_million:.2f}`/M uncached vs. "
            f"`${cfg.cached_input_cost_per_million:.2f}`/M cached"
        ),
        "",
        (
            "| Regime | Peak Context | Cumulative Input | Cached Tokens | Uncached Prefill | "
            "Prefix Hit Rate | Prefix Resets | Effective TTFT (ms) | Est. Cost (USD) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for reg_name in ALL_REGIMES:
        res = report.results[reg_name]
        lines.append(
            f"| `{res.regime}` | {res.peak_context_tokens:,} | {res.cumulative_input_tokens:,} "
            f"| {res.cached_tokens:,} | {res.uncached_prefill_tokens:,} "
            f"| {res.prefix_hit_rate * 100:.1f}% | {res.prefix_resets} "
            f"| {res.effective_ttft_ms:.2f} | ${res.estimated_cost_usd:.4f} |"
        )

    lines.append("")
    if report.breakeven_turn is not None:
        lines.append(
            f"- **Sawtooth Breakeven Horizon**: `turn {report.breakeven_turn}` "
            f"(swept `1..{report.max_turns_swept}` turns) — past this turn, "
            f"`freehand_sawtooth` is strictly cheaper than `monotonic_append` despite periodic prefix-cache resets."
        )
    else:
        lines.append(
            f"- **Sawtooth Breakeven Horizon**: not reached within `1..{report.max_turns_swept}` turns."
        )

    lines.append(
        f"- **At {cfg.num_turns} turns (`freehand_sawtooth` vs. `monotonic_append`)**: "
        f"`{report.sawtooth_vs_monotonic_peak_ratio:.2f}x` peak context, "
        f"`{report.sawtooth_vs_monotonic_tokens_ratio:.2f}x` cumulative input tokens, "
        f"`{report.sawtooth_vs_monotonic_cost_ratio:.2f}x` input cost "
        f"(`{report.sawtooth_vs_compaction_cost_ratio:.2f}x` vs. `threshold_compaction`)."
    )
    return "\n".join(lines)
