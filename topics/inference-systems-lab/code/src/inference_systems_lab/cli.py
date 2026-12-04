"""CLI entrypoint for Inference & Serving Systems Lab.

Subcommands:
- roofline: KV-cache footprint comparison, prefill/decode roofline, B*, B_max, GEMV/GEMM knee
- radix: SGLang-style Radix Tree KV-cache prefix-stable vs prefix-breaking workload benchmark
- speculative: Exact Leviathan / DeepSeek-V3 MTP lossless verification & speedup sweep
- demo: End-to-end fast CPU demonstration of all three modules
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from inference_systems_lab.harness_tax import (
    BaselineProfile,
    CompactionBreakevenController,
    HarnessTaxTracer,
    PrefixToContextCrossover,
    PricingModel,
)
from inference_systems_lab.model_switch import (
    KVCacheSwitchAccounting,
    ModelSwitchCostModel,
)
from inference_systems_lab.radix_cache import (
    benchmark_radix_workload,
    compare_prompt_layouts,
    load_prompt_traces,
)
from inference_systems_lab.roofline import (
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    analyze_decode,
    analyze_prefill,
    batch_size_crossover,
    benchmark_gemv_vs_gemm,
    compare_kv_footprints,
    max_vram_batch_size,
)
from inference_systems_lab.speculative import (
    make_mtp_draft_model,
    make_target_and_draft_models,
    sweep_speculative_speedup,
    verify_distribution_equivalence,
)


def _write_outputs(
    payload: dict[str, Any],
    markdown_text: str,
    json_out: str | None,
    md_out: str | None,
) -> None:
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if md_out:
        out_path = Path(md_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown_text + "\n", encoding="utf-8")


def run_roofline(
    hw_key: str = "h100_sxm",
    seq_len: int = 4096,
    batch_size: int = 1,
    gemm_dim: int = 512,
    repeats: int = 3,
) -> tuple[dict[str, Any], str]:
    hw = HARDWARE_PRESETS[hw_key]
    models = [
        MODEL_PRESETS["mha_7b"],
        MODEL_PRESETS["llama3_8b_gqa"],
        MODEL_PRESETS["deepseek_v3_mla"],
        MODEL_PRESETS["hybrid_deltanet_3to1"],
    ]
    kv_rows = compare_kv_footprints(models, seq_lengths=(1024, 4096, 32768), batch_size=1)

    phase_rows: list[dict[str, Any]] = []
    for m in models:
        prefill = analyze_prefill(m, hw, batch_size=batch_size, seq_len=seq_len)
        decode = analyze_decode(m, hw, batch_size=batch_size, seq_len=seq_len)
        b_star = batch_size_crossover(m, hw, seq_len=seq_len)
        b_max = max_vram_batch_size(m, hw, seq_len=seq_len)
        phase_rows.append(
            {
                "model": m.name,
                "attention_type": m.attention_type,
                "prefill": prefill.to_dict(),
                "decode": decode.to_dict(),
                "batch_crossover_b_star": None if math.isinf(b_star) else b_star,
                "max_vram_batch_size": b_max,
            }
        )

    gemm_points = benchmark_gemv_vs_gemm(
        in_dim=gemm_dim,
        out_dim=gemm_dim,
        batch_sizes=(1, 4, 16, 64),
        repeats=repeats,
        seed=0,
    )

    payload: dict[str, Any] = {
        "hardware": hw.to_dict(),
        "seq_len": seq_len,
        "batch_size": batch_size,
        "kv_footprints": kv_rows,
        "roofline_models": phase_rows,
        "gemv_vs_gemm": [p.to_dict() for p in gemm_points],
    }

    lines = [
        f"## Roofline & KV-Cache Analysis ({hw.name}, ridge={hw.ridge_point:.1f} FLOP/B, S={seq_len}, B={batch_size})",
        "",
        "| Model | Attn | Prefill AI | Prefill Regime | Decode AI | Decode Regime | B* | B_max(S) |",
        "|---|---|---:|---|---:|---|---:|---:|",
    ]
    for row in phase_rows:
        b_star_val = row["batch_crossover_b_star"]
        b_star_str = "inf" if b_star_val is None else f"{b_star_val:.1f}"
        lines.append(
            f"| {row['model']} | {row['attention_type']} "
            f"| {row['prefill']['arithmetic_intensity']:.1f} | {row['prefill']['regime']} "
            f"| {row['decode']['arithmetic_intensity']:.2f} | {row['decode']['regime']} "
            f"| {b_star_str} | {row['max_vram_batch_size']} |"
        )
    lines.extend(
        [
            "",
            "### KV-Cache / Recurrent-State Footprint (MiB, B=1)",
            "",
            "| Model | Attn | S=1024 (MiB) | S=4096 (MiB) | S=32768 (MiB) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for m in models:
        vals = {r["seq_len"]: r["kv_mib"] for r in kv_rows if r["model"] == m.name}
        lines.append(
            f"| {m.name} | {m.attention_type} "
            f"| {vals[1024]:.2f} | {vals[4096]:.2f} | {vals[32768]:.2f} |"
        )
    lines.extend(
        [
            "",
            f"### Empirical NumPy GEMV vs GEMM Knee ({gemm_dim}x{gemm_dim}, FP32)",
            "",
            "| Batch B | AI (FLOP/B) | Achieved GFLOP/s | Effective GB/s |",
            "|---:|---:|---:|---:|",
        ]
    )
    for p in gemm_points:
        lines.append(
            f"| {p.batch_size} | {p.arithmetic_intensity:.2f} "
            f"| {p.achieved_gflops:.2f} | {p.achieved_gb_per_s:.2f} |"
        )

    return payload, "\n".join(lines)


def run_radix(
    hw_key: str = "h100_sxm",
    model_key: str = "llama3_8b_gqa",
    num_sessions: int = 4,
    turns_per_session: int = 8,
    capacity_tokens: int = 8192,
    trace_file: str | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], str]:
    hw = HARDWARE_PRESETS[hw_key]
    model = MODEL_PRESETS[model_key]

    if trace_file is not None:
        traces = load_prompt_traces(trace_file)
        rep = benchmark_radix_workload(traces, capacity_tokens=capacity_tokens, model=model, hw=hw)
        payload = {"trace_file": trace_file, "report": rep.to_dict()}
        md = "\n".join(
            [
                f"## Radix Tree KV-Cache Replay ({trace_file})",
                "",
                f"- Layout: `{rep.layout_mode}` | Turns: `{rep.num_turns}` | Capacity: `{rep.capacity_tokens}` tokens",
                f"- Prefix Hit Rate: `{rep.prefix_hit_rate * 100:.2f}%` ({rep.total_cached_tokens}/{rep.total_prompt_tokens} tokens)",
                f"- TTFT Savings: `{rep.ttft_savings_pct:.2f}%` (speedup `{rep.ttft_speedup:.2f}x`)",
                f"- Evictions: `{rep.eviction_events}` events (`{rep.evicted_tokens}` tokens)",
            ]
        )
        return payload, md

    comp = compare_prompt_layouts(
        num_sessions=num_sessions,
        turns_per_session=turns_per_session,
        capacity_tokens=capacity_tokens,
        model=model,
        hw=hw,
        seed=seed,
    )
    payload = comp.to_dict()
    lines = [
        f"## SGLang-Style Radix Tree KV Cache ({model.name} on {hw.name}, capacity={capacity_tokens} tokens)",
        "",
        "| Layout | Turns | Prefix Hit Rate | Baseline TTFT (ms) | Cached TTFT (ms) | TTFT Savings | Speedup | Evicted Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in (comp.prefix_stable, comp.prefix_breaking):
        lines.append(
            f"| {rep.layout_mode} | {rep.num_turns} | {rep.prefix_hit_rate * 100:.1f}% "
            f"| {rep.baseline_ttft_s * 1e3:.2f} | {rep.cached_ttft_s * 1e3:.2f} "
            f"| {rep.ttft_savings_pct:.1f}% | {rep.ttft_speedup:.2f}x | {rep.evicted_tokens} |"
        )
    lines.append("")
    lines.append(
        f"- **Prefix-stable advantage**: `+{comp.hit_rate_gain * 100:.1f} pp` hit rate, "
        f"`{comp.ttft_speedup_ratio:.2f}x` faster TTFT vs prefix-breaking layout."
    )
    return payload, "\n".join(lines)


def run_speculative(
    vocab_size: int = 6,
    quality: float = 0.8,
    k: int = 3,
    n_samples: int = 6000,
    seed: int = 42,
) -> tuple[dict[str, Any], str]:
    target, draft = make_target_and_draft_models(vocab_size=vocab_size, quality=quality, seed=seed)
    mtp_draft = make_mtp_draft_model(target, num_heads=k, base_quality=0.88, seed=seed + 1)

    std_report = verify_distribution_equivalence(
        target_model=target,
        draft_model=draft,
        prefix=(0,),
        seq_len=2,
        k=k,
        n_samples=n_samples,
        seed=seed,
    )
    mtp_report = verify_distribution_equivalence(
        target_model=target,
        draft_model=mtp_draft,
        prefix=(0,),
        seq_len=2,
        k=k,
        n_samples=n_samples,
        seed=seed + 7,
    )
    sweep = sweep_speculative_speedup(
        betas=(0.5, 0.7, 0.85, 0.92),
        ks=(1, 2, 4, 6),
        draft_cost_ratios=(0.05, 0.15),
    )

    payload: dict[str, Any] = {
        "standard_draft_equivalence": std_report.to_dict(),
        "mtp_draft_equivalence": mtp_report.to_dict(),
        "speedup_sweep": [p.to_dict() for p in sweep],
    }

    lines = [
        f"## Lossless Speculative Decoding & DeepSeek-V3 MTP (V={vocab_size}, K={k}, N={n_samples})",
        "",
        "| Mode | Max Exact Marginal Err | Empirical TV | Chi2 p-value | Pass (alpha=0.001) | Emp Beta | Emp Tok/Step |",
        "|---|---:|---:|---:|---|---:|---:|",
        (
            f"| Standard Draft | {std_report.max_single_step_marginal_error:.2e} "
            f"| {std_report.empirical_tv_distance:.4f} | {std_report.chi_squared.p_value:.4f} "
            f"| {std_report.chi_squared.passed_alpha_001} "
            f"| {std_report.empirical_acceptance_rate:.3f} | {std_report.empirical_tokens_per_step:.2f} |"
        ),
        (
            f"| DeepSeek-V3 MTP | {mtp_report.max_single_step_marginal_error:.2e} "
            f"| {mtp_report.empirical_tv_distance:.4f} | {mtp_report.chi_squared.p_value:.4f} "
            f"| {mtp_report.chi_squared.passed_alpha_001} "
            f"| {mtp_report.empirical_acceptance_rate:.3f} | {mtp_report.empirical_tokens_per_step:.2f} |"
        ),
        "",
        "### Analytical Speedup Highlights (MTP c=0.05 vs Standalone Draft c=0.15)",
        "",
        "| Draft Cost c | Beta | K=2 Speedup | K=4 Speedup | Optimal K* | Max Speedup |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for c in (0.05, 0.15):
        for beta in (0.7, 0.85, 0.92):
            pts = {p.k: p for p in sweep if p.draft_cost_ratio == c and p.beta == beta}
            p2 = pts[2]
            p4 = pts[4]
            lines.append(
                f"| {c:.2f} | {beta:.2f} | {p2.expected_speedup:.2f}x | {p4.expected_speedup:.2f}x "
                f"| {p2.optimal_k} | {p2.optimal_speedup:.2f}x |"
            )

    return payload, "\n".join(lines)


def run_harness_tax(
    *,
    turns: int = 20,
    prefix_tokens: int = 4500,
    unused_schema_tokens: int = 2500,
    uncapped_tool_tokens: int = 8000,
    cap_tokens: int = 2000,
    early_compact_turn: int = 5,
) -> tuple[dict[str, Any], str]:
    pricing = PricingModel()
    baseline = BaselineProfile()
    tracer = HarnessTaxTracer(pricing=pricing, baseline=baseline)

    context = 0
    for t in range(turns):
        prompt_tokens = prefix_tokens + context
        if t == 0:
            cache_read = 0
            cache_write = prompt_tokens
        else:
            cache_write = min(context, cap_tokens + 400)
            cache_read = prompt_tokens - cache_write
        tracer.record_call(
            turn_index=t,
            prefix_tokens=prefix_tokens,
            unused_tool_schema_tokens=min(unused_schema_tokens, prefix_tokens),
            accumulated_context_tokens=context,
            new_output_tokens=400,
            subagent_calls=0,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            payload_bytes=prompt_tokens * 4,
        )
        context += cap_tokens + 400

    tax_report = tracer.report()
    crossover = PrefixToContextCrossover(pricing=pricing).evaluate(
        prefix_tokens=prefix_tokens,
        horizon_turns=turns,
        uncapped_tool_output_tokens=uncapped_tool_tokens,
        tool_output_cap_tokens=cap_tokens,
    )
    compaction = CompactionBreakevenController(pricing=pricing).evaluate_early_compaction_penalty(
        total_turns=turns,
        early_compact_turn=early_compact_turn,
        prefix_tokens=prefix_tokens,
    )

    payload: dict[str, Any] = {
        "harness_tax": tax_report.to_dict(),
        "prefix_to_context_crossover": crossover.to_dict(),
        "compaction_breakeven": compaction.to_dict(),
    }

    lines = [
        f"## Harness-Tax & KV-Cache Cost Physics ({turns} turns)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Harness Tax Ratio (vs. 4-tool baseline) | {tax_report.harness_tax_ratio:.3f}x |",
        f"| Token Tax Ratio | {tax_report.token_tax_ratio:.3f}x |",
        f"| Total Cost (USD) | ${tax_report.total_cost_usd:.5f} |",
        f"| Baseline 4-Tool Cost (USD) | ${tax_report.baseline_4tool_cost_usd:.5f} |",
        f"| Crossover N* (Uncapped -> Capped) | {crossover.n_star_uncapped} -> {crossover.n_star_capped} |",
        f"| Output Cap Savings | {crossover.total_tokens_saved:,} tokens (${crossover.cost_savings_usd:.5f}, {crossover.savings_pct:.1f}%) |",
        f"| Early Compaction Penalty vs. Monotonic | ${compaction.early_vs_monotonic_penalty_usd:+.5f} (increases_cost={compaction.early_compaction_increases_cost}) |",
    ]
    return payload, "\n".join(lines)


def run_model_switch(
    *,
    turns: int = 12,
    prefix_tokens: int = 4000,
    tokens_per_turn: int = 800,
    output_tokens: int = 300,
    escalate_turn: int = 4,
    min_dwell_turns: int = 2,
    hysteresis_margin: float = 0.15,
) -> tuple[dict[str, Any], str]:
    kv_model = ModelSwitchCostModel(
        min_dwell_turns=min_dwell_turns,
        hysteresis_margin=hysteresis_margin,
        default_tokens_per_turn=tokens_per_turn,
        default_output_tokens_per_turn=output_tokens,
        kv_aware=True,
    )
    naive_model = ModelSwitchCostModel(
        min_dwell_turns=0,
        hysteresis_margin=0.0,
        default_tokens_per_turn=tokens_per_turn,
        default_output_tokens_per_turn=output_tokens,
        kv_aware=False,
    )

    def _simulate(model: ModelSwitchCostModel) -> dict[str, Any]:
        ledger = KVCacheSwitchAccounting(cost_model=model)
        current: str = "fast"
        dwell = 0
        context = 0
        for t in range(turns):
            remaining = max(1, turns - t)
            if t == escalate_turn:
                dec = model.evaluate_switch(
                    current_tier=current,  # type: ignore[arg-type]
                    proposed_tier="frontier",
                    prefix_tokens=prefix_tokens,
                    accumulated_context_tokens=context,
                    expected_remaining_turns=remaining,
                    turns_on_current_tier=dwell,
                    trigger="verifier_failure",
                    safety_override=True,
                )
            elif current == "frontier" and t > escalate_turn:
                dec = model.evaluate_switch(
                    current_tier=current,  # type: ignore[arg-type]
                    proposed_tier="fast",
                    prefix_tokens=prefix_tokens,
                    accumulated_context_tokens=context,
                    expected_remaining_turns=remaining,
                    turns_on_current_tier=dwell,
                    trigger="clean_deescalation",
                )
            else:
                dec = model.evaluate_switch(
                    current_tier=current,  # type: ignore[arg-type]
                    proposed_tier=current,  # type: ignore[arg-type]
                    prefix_tokens=prefix_tokens,
                    accumulated_context_tokens=context,
                    expected_remaining_turns=remaining,
                    turns_on_current_tier=dwell,
                    trigger="routine",
                )
            if dec.should_switch:
                current = dec.effective_tier
                dwell = 1
            else:
                dwell += 1
            ledger.record_turn(
                turn_index=t,
                tier=current,  # type: ignore[arg-type]
                prefix_tokens=prefix_tokens,
                accumulated_context_tokens=context,
                new_output_tokens=output_tokens,
                trigger=dec.reason,
            )
            context += tokens_per_turn
        return ledger.report().to_dict()

    kv_report = _simulate(kv_model)
    naive_report = _simulate(naive_model)
    sample_estimate = kv_model.estimate_switch_cost(
        from_tier="frontier",
        to_tier="fast",
        prefix_tokens=prefix_tokens,
        accumulated_context_tokens=escalate_turn * tokens_per_turn,
        expected_remaining_turns=max(1, turns - escalate_turn),
    ).to_dict()

    payload: dict[str, Any] = {
        "kv_aware": kv_report,
        "naive_router": naive_report,
        "sample_deescalation_estimate": sample_estimate,
    }
    lines = [
        f"## KV-Cache-Aware Model Switch Physics ({turns} turns)",
        "",
        "| Policy | Total Cost (USD) | Switch Overhead (USD) | Switches | Savings vs. Static Frontier |",
        "|---|---:|---:|---:|---:|",
        (
            f"| KV-Aware Router | ${kv_report['total_cost_usd']:.5f} | "
            f"${kv_report['total_switch_overhead_usd']:.5f} | "
            f"{kv_report['total_switches']} | "
            f"{kv_report['savings_vs_static_frontier_pct']:.1f}% |"
        ),
        (
            f"| Naive Router | ${naive_report['total_cost_usd']:.5f} | "
            f"${naive_report['total_switch_overhead_usd']:.5f} | "
            f"{naive_report['total_switches']} | "
            f"{naive_report['savings_vs_static_frontier_pct']:.1f}% |"
        ),
    ]
    return payload, "\n".join(lines)


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON report path.")
    parser.add_argument("--md-out", type=str, default=None, help="Optional Markdown report path.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inference-systems-lab",
        description="Roofline & KV-cache modeling, Radix Tree KV cache, and Speculative Decoding / MTP lab.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_roof = subparsers.add_parser("roofline", help="Run Roofline & KV-cache analysis + GEMV/GEMM probe.")
    p_roof.add_argument("--hw", choices=sorted(HARDWARE_PRESETS), default="h100_sxm")
    p_roof.add_argument("--seq-len", type=int, default=4096)
    p_roof.add_argument("--batch-size", type=int, default=1)
    p_roof.add_argument("--gemm-dim", type=int, default=512)
    p_roof.add_argument("--repeats", type=int, default=3)
    _add_output_args(p_roof)

    p_radix = subparsers.add_parser("radix", help="Run SGLang-style Radix Tree KV-cache benchmark.")
    p_radix.add_argument("--hw", choices=sorted(HARDWARE_PRESETS), default="h100_sxm")
    p_radix.add_argument("--model", choices=sorted(MODEL_PRESETS), default="llama3_8b_gqa")
    p_radix.add_argument("--sessions", type=int, default=4)
    p_radix.add_argument("--turns", type=int, default=8)
    p_radix.add_argument("--capacity", type=int, default=8192)
    p_radix.add_argument("--trace-file", type=str, default=None)
    p_radix.add_argument("--seed", type=int, default=42)
    _add_output_args(p_radix)

    p_spec = subparsers.add_parser("speculative", help="Run Speculative Decoding & MTP lossless verification.")
    p_spec.add_argument("--vocab-size", type=int, default=6)
    p_spec.add_argument("--quality", type=float, default=0.8)
    p_spec.add_argument("--k", type=int, default=3)
    p_spec.add_argument("--samples", type=int, default=6000)
    p_spec.add_argument("--seed", type=int, default=42)
    _add_output_args(p_spec)

    p_tax = subparsers.add_parser(
        "harness-tax",
        help="Run Harness-Tax accounting, Prefix-to-Context crossover, and Compaction Breakeven analysis.",
    )
    p_tax.add_argument("--turns", type=int, default=20)
    p_tax.add_argument("--prefix-tokens", type=int, default=4500)
    p_tax.add_argument("--unused-schema-tokens", type=int, default=2500)
    p_tax.add_argument("--uncapped-tool-tokens", type=int, default=8000)
    p_tax.add_argument("--cap-tokens", type=int, default=2000)
    p_tax.add_argument("--early-compact-turn", type=int, default=5)
    _add_output_args(p_tax)

    p_switch = subparsers.add_parser(
        "model-switch",
        help="Run KV-cache-aware model-tier switch cost physics and session savings analysis.",
    )
    p_switch.add_argument("--turns", type=int, default=12)
    p_switch.add_argument("--prefix-tokens", type=int, default=4000)
    p_switch.add_argument("--tokens-per-turn", type=int, default=800)
    p_switch.add_argument("--output-tokens", type=int, default=300)
    p_switch.add_argument("--escalate-turn", type=int, default=4)
    p_switch.add_argument("--min-dwell-turns", type=int, default=2)
    p_switch.add_argument("--hysteresis-margin", type=float, default=0.15)
    _add_output_args(p_switch)

    p_demo = subparsers.add_parser("demo", help="Run fast end-to-end demo of all three lab modules.")
    p_demo.add_argument("--seed", type=int, default=42)
    _add_output_args(p_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "roofline":
        payload, md = run_roofline(
            hw_key=args.hw,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            gemm_dim=args.gemm_dim,
            repeats=args.repeats,
        )
    elif args.command == "radix":
        payload, md = run_radix(
            hw_key=args.hw,
            model_key=args.model,
            num_sessions=args.sessions,
            turns_per_session=args.turns,
            capacity_tokens=args.capacity,
            trace_file=args.trace_file,
            seed=args.seed,
        )
    elif args.command == "speculative":
        payload, md = run_speculative(
            vocab_size=args.vocab_size,
            quality=args.quality,
            k=args.k,
            n_samples=args.samples,
            seed=args.seed,
        )
    elif args.command == "harness-tax":
        payload, md = run_harness_tax(
            turns=args.turns,
            prefix_tokens=args.prefix_tokens,
            unused_schema_tokens=args.unused_schema_tokens,
            uncapped_tool_tokens=args.uncapped_tool_tokens,
            cap_tokens=args.cap_tokens,
            early_compact_turn=args.early_compact_turn,
        )
    elif args.command == "model-switch":
        payload, md = run_model_switch(
            turns=args.turns,
            prefix_tokens=args.prefix_tokens,
            tokens_per_turn=args.tokens_per_turn,
            output_tokens=args.output_tokens,
            escalate_turn=args.escalate_turn,
            min_dwell_turns=args.min_dwell_turns,
            hysteresis_margin=args.hysteresis_margin,
        )
    elif args.command == "demo":
        roof_payload, roof_md = run_roofline(gemm_dim=512, repeats=3)
        radix_payload, radix_md = run_radix(seed=args.seed)
        spec_payload, spec_md = run_speculative(n_samples=5000, seed=args.seed)
        payload = {
            "roofline": roof_payload,
            "radix": radix_payload,
            "speculative": spec_payload,
        }
        md = "\n\n".join(
            [
                "# Inference & Serving Systems Lab — End-to-End Demo",
                roof_md,
                radix_md,
                spec_md,
            ]
        )
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(md)
    _write_outputs(payload, md, args.json_out, args.md_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
