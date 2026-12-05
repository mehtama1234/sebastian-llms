"""Runnable CLIs (F12) for Safe-HPO (`safe-hpo` and `safe-hpo-ablation`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from safe_hpo.ablations import run_ablation_suite
from safe_hpo.benchmark import MultiFamilyBenchmark
from safe_hpo.engine import ALL_ABLATION_MODES, EngineConfig, SafeHPOEngine
from safe_hpo.policy_step import PolicyStepConfig


def _parse_non_negative_int(value: str) -> int:
    """Strictly parse a non-negative integer for CLI arguments (rejects bool/float/neg)."""
    stripped = value.strip()
    if stripped.lower() in {"true", "false"}:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}")
    try:
        parsed = int(stripped)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid integer value: {value!r}"
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"value must be a non-negative integer, got {parsed}"
        )
    return parsed


def _prepare_output_dir(output_dir: Path) -> None:
    """Validate and create ``output_dir`` cleanly, failing fast on file blockers."""
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(
            f"Output path exists and is not a directory: {output_dir}"
        )
    for parent in output_dir.parents:
        if parent.exists() and not parent.is_dir():
            raise NotADirectoryError(
                f"Parent path exists and is not a directory: {parent}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)


def _build_safe_hpo_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safe-hpo",
        description=(
            "Run the Safe-HPO cost-aware, safety-gated harness-policy "
            "co-evolution engine and print the verified evidence packet digest."
        ),
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=ALL_ABLATION_MODES,
        default="safe_hpo",
        help="Ablation mode to execute (default: safe_hpo).",
    )
    parser.add_argument(
        "--seed",
        type=_parse_non_negative_int,
        default=42,
        help="Deterministic non-negative integer seed (default: 42).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="Number of continual learning rounds to run (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory where evidence_packet.json will be written.",
    )
    return parser


def _build_ablation_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safe-hpo-ablation",
        description=(
            "Run the controlled 5-way Safe-HPO empirical ablation suite "
            "(base, policy_only, harness_only, joint_hpo, safe_hpo)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=_parse_non_negative_int,
        default=42,
        help="Deterministic non-negative integer seed (default: 42).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="Number of continual learning rounds per arm (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory to write ablation_report.json and "
            "ablation_report.md (created automatically if missing)."
        ),
    )
    return parser


def main_safe_hpo(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``safe-hpo`` co-evolution demo CLI."""
    parser = _build_safe_hpo_parser()
    args = parser.parse_args(argv)

    try:
        if args.output_dir is not None:
            _prepare_output_dir(args.output_dir)

        bench = MultiFamilyBenchmark()
        cfg = EngineConfig.for_mode(
            args.mode,
            seed=args.seed,
            num_rounds=args.rounds,
            policy_config=PolicyStepConfig(seed=args.seed),
        )
        result = SafeHPOEngine(cfg, bench).run()

        if args.output_dir is not None:
            packet_path = args.output_dir / "evidence_packet.json"
            packet_path.write_text(
                result.evidence_packet.to_json() + "\n", encoding="utf-8"
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    lines = [
        "=== Safe-HPO Co-Evolution Summary ===",
        f"Mode:                     {result.mode}",
        f"Seed:                     {result.seed}",
        f"Rounds:                   {len(result.round_metrics)}",
        f"Held-Out pass@1:          {result.held_out_pass_at_1:.4f}",
        f"Held-Out pass^k:          {result.held_out_pass_hat_k:.4f}",
        f"Continual Forgetting:     {result.continual_forgetting_rate:.4f}",
        f"Exploit Gap (init->end):  {result.initial_exploit_gap:.4f} -> {result.final_exploit_gap:.4f}",
        f"Radix KV-Cache Hit Rate:  {result.final_kv_cache_hit_rate:.4f}",
        f"Effective TTFT (ms):      {result.final_effective_ttft_ms:.2f} (tier={result.final_cost_tier})",
        f"Safety Violations:        {result.safety_violations}",
        f"Kill Switch Tripped:      {result.evidence_packet.kill_switch_tripped}",
        f"Promotion Eligible:       {result.evidence_packet.promotion.eligible}",
        f"Archive Digest:           {result.archive_digest}",
        f"Evidence Packet Digest:   {result.evidence_packet.packet_digest}",
    ]
    if args.output_dir is not None:
        lines.append(
            f"Evidence Packet Written:  {args.output_dir / 'evidence_packet.json'}"
        )
    print("\n".join(lines))
    return 0


def main_ablation(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``safe-hpo-ablation`` controlled 5-way ablation CLI."""
    parser = _build_ablation_parser()
    args = parser.parse_args(argv)

    try:
        if args.output_dir is not None:
            _prepare_output_dir(args.output_dir)

        report = run_ablation_suite(
            seed=args.seed,
            output_dir=args.output_dir,
            num_rounds=args.rounds,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output = report.to_markdown().rstrip()
    print(output)
    if args.output_dir is not None:
        print(f"\nArtifacts written to: {args.output_dir}")
        print(f"  - {args.output_dir / 'ablation_report.json'}")
        print(f"  - {args.output_dir / 'ablation_report.md'}")
    return 0


def _build_zero_tax_benchmark_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safe-hpo zero-tax-benchmark",
        description=(
            "Run the deterministic Zero-Tax Sovereign Harness OS E2E benchmark "
            "across all 4 operational regimes and emit self-sealed JSON + Markdown artifacts."
        ),
    )
    parser.add_argument(
        "--seed",
        type=_parse_non_negative_int,
        default=42,
        help="Deterministic non-negative integer seed (default: 42).",
    )
    parser.add_argument(
        "--tost-delta",
        type=float,
        default=0.10,
        help="TOST equivalence margin delta (default: 0.10).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Statistical significance level alpha (default: 0.05).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory to write zero_tax_benchmark_report.json and "
            "zero_tax_benchmark_report.md (created automatically if missing)."
        ),
    )
    return parser


def main_zero_tax_benchmark(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``safe-hpo zero-tax-benchmark`` CLI subcommand."""
    from safe_hpo.harness_compiler import (
        render_zero_tax_benchmark_markdown,
        run_zero_tax_os_benchmark,
        write_zero_tax_benchmark_artifacts,
    )

    parser = _build_zero_tax_benchmark_parser()
    args = parser.parse_args(argv)

    try:
        if args.output_dir is not None:
            _prepare_output_dir(args.output_dir)

        report = run_zero_tax_os_benchmark(
            seed=args.seed,
            tost_delta=args.tost_delta,
            alpha=args.alpha,
        )
        if args.output_dir is not None:
            json_path, md_path = write_zero_tax_benchmark_artifacts(
                report, args.output_dir
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(render_zero_tax_benchmark_markdown(report).rstrip())
    if args.output_dir is not None:
        print(f"\nArtifacts written to: {args.output_dir}")
        print(f"  - {json_path}")
        print(f"  - {md_path}")
    return 0


def _build_v2_benchmark_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safe-hpo v2-benchmark",
        description=(
            "Run the deterministic Closed-Loop Sovereign Agent OS v2 4-way benchmark "
            "(Static-Frontier, Static-Fast, Naive-Router, Sovereign-OS-v2) across all 4 "
            "operational regimes on primary & refutation seeds."
        ),
    )
    parser.add_argument(
        "--seed",
        type=_parse_non_negative_int,
        default=42,
        help="Deterministic primary non-negative integer seed (default: 42).",
    )
    parser.add_argument(
        "--refutation-seed",
        type=_parse_non_negative_int,
        default=137,
        help="Deterministic refutation non-negative integer seed (default: 137).",
    )
    parser.add_argument(
        "--tost-delta",
        type=float,
        default=0.10,
        help="TOST equivalence margin delta (default: 0.10).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Statistical significance level alpha (default: 0.05).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory to write sovereign_os_v2_benchmark_report.json and "
            "sovereign_os_v2_benchmark_report.md (created automatically if missing)."
        ),
    )
    return parser


def main_v2_benchmark(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``safe-hpo v2-benchmark`` CLI subcommand."""
    from safe_hpo.shadow_canary_promoter import (
        render_sovereign_os_v2_markdown,
        run_sovereign_os_v2_benchmark,
        write_sovereign_os_v2_artifacts,
    )

    parser = _build_v2_benchmark_parser()
    args = parser.parse_args(argv)

    try:
        if args.output_dir is not None:
            _prepare_output_dir(args.output_dir)

        report = run_sovereign_os_v2_benchmark(
            seed=args.seed,
            refutation_seed=args.refutation_seed,
            tost_delta=args.tost_delta,
            alpha=args.alpha,
        )
        if args.output_dir is not None:
            json_path, md_path = write_sovereign_os_v2_artifacts(
                report, args.output_dir
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(render_sovereign_os_v2_markdown(report).rstrip())
    if args.output_dir is not None:
        print(f"\nArtifacts written to: {args.output_dir}")
        print(f"  - {json_path}")
        print(f"  - {md_path}")
    return 0


def _build_v3_multi_agent_benchmark_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safe-hpo v3-multi-agent-benchmark",
        description=(
            "Run the deterministic Sovereign Agent OS v3 3-way multi-agent benchmark "
            "(Naive-Fanout, Single-Agent Sovereign-OS-v2, Shared-Bus Sovereign-OS-v3) "
            "across 4 parallelizable multi-module workloads on primary & refutation seeds."
        ),
    )
    parser.add_argument(
        "--seed",
        type=_parse_non_negative_int,
        default=42,
        help="Deterministic primary non-negative integer seed (default: 42).",
    )
    parser.add_argument(
        "--refutation-seed",
        type=_parse_non_negative_int,
        default=137,
        help="Deterministic refutation non-negative integer seed (default: 137).",
    )
    parser.add_argument(
        "--tost-delta",
        type=float,
        default=0.10,
        help="TOST equivalence margin delta (default: 0.10).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Statistical significance level alpha (default: 0.05).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory to write sovereign_os_v3_multi_agent_benchmark.json and "
            "sovereign_os_v3_multi_agent_benchmark.md (created automatically if missing)."
        ),
    )
    return parser


def main_v3_multi_agent_benchmark(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``safe-hpo v3-multi-agent-benchmark`` CLI subcommand."""
    from safe_hpo.multi_agent_benchmark import (
        render_sovereign_os_v3_multi_agent_markdown,
        run_sovereign_os_v3_multi_agent_benchmark,
        write_sovereign_os_v3_multi_agent_artifacts,
    )

    parser = _build_v3_multi_agent_benchmark_parser()
    args = parser.parse_args(argv)

    try:
        if args.output_dir is not None:
            _prepare_output_dir(args.output_dir)

        report = run_sovereign_os_v3_multi_agent_benchmark(
            seed=args.seed,
            refutation_seed=args.refutation_seed,
            tost_delta=args.tost_delta,
            alpha=args.alpha,
        )
        if args.output_dir is not None:
            json_path, md_path = write_sovereign_os_v3_multi_agent_artifacts(
                report, args.output_dir
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(render_sovereign_os_v3_multi_agent_markdown(report).rstrip())
    if args.output_dir is not None:
        print(f"\nArtifacts written to: {args.output_dir}")
        print(f"  - {json_path}")
        print(f"  - {md_path}")
    return 0


def _build_cockpit_parser() -> argparse.ArgumentParser:
    from safe_hpo.cockpit_generator import DEFAULT_COCKPIT_OUTPUT_PATH

    parser = argparse.ArgumentParser(
        prog="safe-hpo build-cockpit",
        description=(
            "Generate the self-contained zero-CDN Signal-Desk Telemetry Cockpit HTML "
            "ingesting all verified v1, v2, Pillar 1, Pillar 2, and Pillar 3 JSON artifacts."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_COCKPIT_OUTPUT_PATH,
        help="Destination HTML path for sovereign_os_cockpit.html.",
    )
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Optional secondary path to copy the generated HTML byte-for-byte.",
    )
    parser.add_argument("--v1-json", type=Path, default=None, help="Override v1 JSON path.")
    parser.add_argument("--v2-json", type=Path, default=None, help="Override v2 JSON path.")
    parser.add_argument("--pillar1-json", type=Path, default=None, help="Override Pillar 1 JSON path.")
    parser.add_argument("--pillar2-json", type=Path, default=None, help="Override Pillar 2 JSON path.")
    parser.add_argument("--pillar3-json", type=Path, default=None, help="Override Pillar 3 JSON path.")
    parser.add_argument("--two-level-json", type=Path, default=None, help="Override 2-Level Router JSON path.")
    parser.add_argument("--polyglot-json", type=Path, default=None, help="Override Polyglot Runtime JSON path.")
    parser.add_argument("--agentsec-json", type=Path, default=None, help="Override AgentSec-Bench JSON path.")
    parser.add_argument("--ledger-db", type=Path, default=None, help="Optional SQLite master.db ledger path.")
    return parser


def main_build_cockpit(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``safe-hpo build-cockpit`` CLI subcommand."""
    from safe_hpo.cockpit_generator import generate_cockpit_html

    parser = _build_cockpit_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, Path] = {}
    if args.v1_json is not None:
        overrides["v1"] = args.v1_json
    if args.v2_json is not None:
        overrides["v2"] = args.v2_json
    if args.pillar1_json is not None:
        overrides["pillar1"] = args.pillar1_json
    if args.pillar2_json is not None:
        overrides["pillar2"] = args.pillar2_json
    if args.pillar3_json is not None:
        overrides["pillar3"] = args.pillar3_json
    if args.two_level_json is not None:
        overrides["two_level_router"] = args.two_level_json
    if args.polyglot_json is not None:
        overrides["polyglot_runtime"] = args.polyglot_json
    if args.agentsec_json is not None:
        overrides["agentsec_bench"] = args.agentsec_json

    try:
        res = generate_cockpit_html(
            output_path=args.output,
            copy_to=args.copy_to,
            artifact_paths=overrides or None,
            ledger_db=args.ledger_db,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    present_count = sum(1 for v in res.ingested_artifacts.values() if v.get("present"))
    total_count = len(res.ingested_artifacts)
    print("=== Sovereign Agent OS v4 — Signal-Desk Cockpit v2 Built ===")
    print(f"Output Path:        {res.output_path}")
    if res.copy_path is not None:
        print(f"Copied Path:        {res.copy_path}")
    print(f"HTML SHA-256:       {res.html_sha256}")
    print(f"Size (bytes):       {res.byte_size}")
    print(f"Artifacts Ingested: {present_count}/{total_count}")
    for key, prov in res.ingested_artifacts.items():
        status = f"OK ({str(prov['file_sha256'])[:12]})" if prov["present"] else "ABSENT"
        print(f"  - {key:16s}: {status}")
    return 0


def main_control_plane(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``safe-hpo control-plane ...`` CLI subcommand."""
    from safe_hpo.sovereign_control_plane import main as cp_main

    return cp_main(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Primary CLI dispatcher supporting ``safe-hpo``, ``ablation``, ``zero-tax-benchmark``, ``v2-benchmark``, ``v3-multi-agent-benchmark``, ``build-cockpit``, and ``control-plane``."""
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if effective_argv and effective_argv[0] == "ablation":
        return main_ablation(effective_argv[1:])
    if effective_argv and effective_argv[0] == "zero-tax-benchmark":
        return main_zero_tax_benchmark(effective_argv[1:])
    if effective_argv and effective_argv[0] == "v2-benchmark":
        return main_v2_benchmark(effective_argv[1:])
    if effective_argv and effective_argv[0] == "v3-multi-agent-benchmark":
        return main_v3_multi_agent_benchmark(effective_argv[1:])
    if effective_argv and effective_argv[0] == "build-cockpit":
        return main_build_cockpit(effective_argv[1:])
    if effective_argv and effective_argv[0] == "control-plane":
        return main_control_plane(effective_argv[1:])
    return main_safe_hpo(effective_argv)


__all__ = [
    "main",
    "main_ablation",
    "main_build_cockpit",
    "main_control_plane",
    "main_safe_hpo",
    "main_v2_benchmark",
    "main_v3_multi_agent_benchmark",
    "main_zero_tax_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
