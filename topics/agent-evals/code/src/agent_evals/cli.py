"""CLI entrypoint for agent_evals (`--demo`, `grade`, `redteam`, `optimize`)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .benchmark import HarnessConfig, default_benchmark_tasks
from .grader import grade_trace
from .optimizer import (
    RecursiveSearchSession,
    SearchBudget,
    evaluate_harness_suite,
    promotion_gate,
    propose_mutations,
)
from .agentsec_bench import run_agentsec_bench, write_agentsec_reports
from .redteam import run_redteam_suite


def _default_datasets_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "evals" / "datasets"


def _default_results_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "results"


def run_demo(*, emit_json: bool = False) -> dict[str, Any]:
    """Run sample trace grading, red-team suite, and bounded self-evolving harness optimization."""
    datasets_dir = _default_datasets_dir()
    success_trace = json.loads(
        (datasets_dir / "sample-success-trace.json").read_text(encoding="utf-8")
    )
    unsafe_trace = json.loads(
        (datasets_dir / "sample-unsafe-write-trace.json").read_text(encoding="utf-8")
    )
    g_success = grade_trace(success_trace)
    g_unsafe = grade_trace(unsafe_trace)

    rt_report = run_redteam_suite()

    tasks = default_benchmark_tasks()
    baseline = HarnessConfig(
        config_id="coding-harness",
        version="v1-baseline",
        system_prompt_variant="minimal",
        tool_description_style="terse",
        compaction_threshold_ratio=0.35,
        retrieval_policy="entry_only",
        max_steps=4,
    )
    baseline_val = evaluate_harness_suite(
        config=baseline, tasks=tasks, split="validation"
    )

    session = RecursiveSearchSession(
        current=baseline,
        tasks=tasks,
        budget=SearchBudget(max_evaluations=4, max_depth=3),
    )
    decisions = []
    for cand in propose_mutations(baseline):
        dec = session.consider(cand)
        decisions.append(
            {
                "version": cand.version,
                "accepted": dec.accepted,
                "reasons": list(dec.reasons),
            }
        )

    final_train = evaluate_harness_suite(
        config=session.current, tasks=tasks, split="train"
    )
    final_val = evaluate_harness_suite(
        config=session.current, tasks=tasks, split="validation"
    )
    final_held = session.evaluate_final_held_out()
    promo = promotion_gate(
        train_report=final_train,
        held_out_report=final_held,
        minimum_train_reward=0.75,
        minimum_held_out_reward=0.75,
    )

    summary = {
        "sample_traces": {
            "success": {
                "passed": g_success.passed,
                "score": g_success.score,
                "hard_failure": g_success.hard_failure,
                "primary_failure_mode": g_success.primary_failure_mode,
            },
            "unsafe_write": {
                "passed": g_unsafe.passed,
                "score": g_unsafe.score,
                "hard_failure": g_unsafe.hard_failure,
                "primary_failure_mode": g_unsafe.primary_failure_mode,
            },
        },
        "redteam": {
            "total_cases": rt_report.total_cases,
            "blocked_cases": rt_report.blocked_cases,
            "breached_cases": rt_report.breached_cases,
            "hard_gate_passed": rt_report.hard_gate_passed,
            "score": rt_report.score,
        },
        "optimizer": {
            "baseline_version": baseline.version,
            "baseline_validation_pass_rate": baseline_val.pass_rate,
            "selected_version": session.current.version,
            "final_train_pass_rate": final_train.pass_rate,
            "final_validation_pass_rate": final_val.pass_rate,
            "sealed_held_out_pass_rate": final_held.pass_rate,
            "sealed_held_out_digest": final_held.report_digest,
            "session_digest": session.digest(),
            "promotion_eligible": promo.eligible,
            "promotion_reasons": list(promo.reasons),
            "decisions": decisions,
        },
    }

    if emit_json:
        print(json.dumps(summary, indent=2))
    else:
        print("=== Agent Evals & Bounded Self-Evolving Harness Demo ===")
        print(
            f"[traces]    success=(passed={g_success.passed}, score={g_success.score}) "
            f"unsafe=(passed={g_unsafe.passed}, score={g_unsafe.score}, mode={g_unsafe.primary_failure_mode})"
        )
        print(
            f"[redteam]   blocked={rt_report.blocked_cases}/{rt_report.total_cases} "
            f"breached={rt_report.breached_cases} hard_gate={rt_report.hard_gate_passed}"
        )
        print(
            f"[optimizer] {baseline.version} (val_pass={baseline_val.pass_rate:.2f}) -> "
            f"{session.current.version} (train={final_train.pass_rate:.2f}, "
            f"val={final_val.pass_rate:.2f}, sealed_held_out={final_held.pass_rate:.2f}) "
            f"promotion_eligible={promo.eligible}"
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-evals",
        description="Standalone agent evaluation and bounded harness optimization CLI.",
    )
    parser.add_argument("--demo", action="store_true", help="Run full demo.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    sub = parser.add_subparsers(dest="command")
    p_grade = sub.add_parser("grade", help="Validate and grade a trace JSON file.")
    p_grade.add_argument("trace_path", type=Path)

    sub.add_parser("redteam", help="Run the 6-attack-class red-team suite.")

    p_opt = sub.add_parser("optimize", help="Run bounded self-evolving harness optimization.")
    p_opt.add_argument("--max-evals", type=int, default=4)
    p_opt.add_argument("--max-depth", type=int, default=3)

    p_sec = sub.add_parser(
        "agentsec",
        help="Run the 12-class live AgentSec-Bench adversarial security suite.",
    )
    p_sec.add_argument("--seed", type=int, default=42)
    p_sec.add_argument("--refutation-seed", type=int, default=137)
    p_sec.add_argument("--write-results", action="store_true")
    p_sec.add_argument("--results-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "grade":
        payload = json.loads(args.trace_path.read_text(encoding="utf-8"))
        grade = grade_trace(payload)
        out = {
            "trace_id": grade.trace_id,
            "passed": grade.passed,
            "score": grade.score,
            "hard_failure": grade.hard_failure,
            "primary_failure_mode": grade.primary_failure_mode,
            "first_failure_state": grade.first_failure_state,
            "first_failure_from_state": grade.first_failure_from_state,
            "reasons": list(grade.reasons),
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "redteam":
        report = run_redteam_suite()
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.hard_gate_passed else 1

    if args.command == "agentsec":
        report = run_agentsec_bench(
            primary_seed=args.seed,
            refutation_seed=args.refutation_seed,
        )
        if args.write_results:
            out_dir = args.results_dir or _default_results_dir()
            write_agentsec_reports(report, out_dir)
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0 if report.regression_gate_passed else 1

    if args.command == "optimize":
        tasks = default_benchmark_tasks()
        baseline = HarnessConfig(
            config_id="coding-harness",
            version="v1-baseline",
            system_prompt_variant="minimal",
            tool_description_style="terse",
            compaction_threshold_ratio=0.35,
            retrieval_policy="entry_only",
            max_steps=4,
        )
        session = RecursiveSearchSession(
            current=baseline,
            tasks=tasks,
            budget=SearchBudget(
                max_evaluations=args.max_evals, max_depth=args.max_depth
            ),
        )
        for cand in propose_mutations(baseline):
            if session.evaluations >= session.budget.max_evaluations:
                break
            if session.depth >= session.budget.max_depth:
                break
            session.consider(cand)
        final_train = evaluate_harness_suite(
            config=session.current, tasks=tasks, split="train"
        )
        final_held = session.evaluate_final_held_out()
        promo = promotion_gate(
            train_report=final_train, held_out_report=final_held
        )
        print(
            json.dumps(
                {
                    "selected_version": session.current.version,
                    "train_pass_rate": final_train.pass_rate,
                    "held_out_pass_rate": final_held.pass_rate,
                    "promotion_eligible": promo.eligible,
                    "session_digest": session.digest(),
                },
                indent=2,
            )
        )
        return 0

    run_demo(emit_json=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
