from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rlvr_grpo_lab.env import CountdownEnv
from rlvr_grpo_lab.policy import AutoregressivePolicy
from rlvr_grpo_lab.tts import (
    CalibratedVerifier,
    CalibrationReport,
    MetaVerifier,
    TTSRunResult,
    budget_forcing_refine,
    greedy_decode,
    majority_vote,
    meta_verifier_guided,
    verifier_best_of_n,
)


@dataclass(slots=True)
class ComputePoint:
    """Single accuracy-vs-compute measurement point for Pareto frontier analysis."""

    strategy: str
    budget_label: str
    mean_rollouts: float
    mean_tokens: float
    exact_accuracy: float
    valid_rate: float
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_tts_result(cls, res: TTSRunResult) -> ComputePoint:
        return cls(
            strategy=res.strategy,
            budget_label=res.budget_label,
            mean_rollouts=res.mean_rollouts,
            mean_tokens=res.mean_tokens,
            exact_accuracy=res.exact_accuracy,
            valid_rate=res.valid_rate,
            extra=dict(res.extra),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "budget_label": self.budget_label,
            "mean_rollouts": self.mean_rollouts,
            "mean_tokens": self.mean_tokens,
            "exact_accuracy": self.exact_accuracy,
            "valid_rate": self.valid_rate,
            "extra": dict(self.extra),
        }


@dataclass(slots=True)
class ParetoReport:
    """Complete Pareto sweep report across test-time scaling strategies."""

    points: list[ComputePoint]
    frontier: list[ComputePoint]
    verifier_calibration: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": [p.to_dict() for p in self.points],
            "frontier": [p.to_dict() for p in self.frontier],
            "verifier_calibration": dict(self.verifier_calibration),
            "metadata": dict(self.metadata),
        }


def compute_pareto_frontier(points: list[ComputePoint]) -> list[ComputePoint]:
    """Compute exact non-dominated Pareto frontier minimizing `mean_tokens` and maximizing `exact_accuracy`."""
    if not points:
        return []

    non_dominated: list[ComputePoint] = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            if (
                q.mean_tokens <= p.mean_tokens + 1e-12
                and q.exact_accuracy >= p.exact_accuracy - 1e-12
                and (
                    q.mean_tokens < p.mean_tokens - 1e-12
                    or q.exact_accuracy > p.exact_accuracy + 1e-12
                )
            ):
                dominated = True
                break
        if not dominated:
            non_dominated.append(p)

    # Sort by mean_tokens ascending, breaking ties by highest exact_accuracy
    non_dominated.sort(key=lambda pt: (pt.mean_tokens, -pt.exact_accuracy, pt.strategy))
    return non_dominated


def run_tts_pareto_sweep(
    policy: AutoregressivePolicy,
    env: CountdownEnv,
    verifier: CalibratedVerifier,
    calibration_report: CalibrationReport,
    meta_verifier: MetaVerifier | None = None,
    budgets: tuple[int, ...] = (2, 4, 8, 16),
    refine_budgets: tuple[tuple[int, int], ...] = ((24, 2), (48, 4)),
    max_len: int = 8,
    seed: int = 77,
) -> ParetoReport:
    """Run real test-time scaling sweep on held-out `env.test_problems`."""
    mv = meta_verifier if meta_verifier is not None else MetaVerifier()
    problems = env.test_problems
    points: list[ComputePoint] = []

    points.append(
        ComputePoint.from_tts_result(greedy_decode(policy, env, problems, max_len=max_len))
    )

    for idx, n_samples in enumerate(budgets):
        points.append(
            ComputePoint.from_tts_result(
                majority_vote(
                    policy,
                    env,
                    problems,
                    n_samples=n_samples,
                    max_len=max_len,
                    seed=seed + idx * 10 + 1,
                )
            )
        )
        points.append(
            ComputePoint.from_tts_result(
                verifier_best_of_n(
                    policy,
                    env,
                    problems,
                    verifier=verifier,
                    n_samples=n_samples,
                    max_len=max_len,
                    seed=seed + idx * 10 + 2,
                )
            )
        )
        points.append(
            ComputePoint.from_tts_result(
                meta_verifier_guided(
                    policy,
                    env,
                    problems,
                    verifier=verifier,
                    meta_verifier=mv,
                    n_samples=n_samples,
                    extra_rollouts_on_flag=max(2, n_samples // 2),
                    max_len=max_len,
                    seed=seed + idx * 10 + 3,
                )
            )
        )

    for r_idx, (tok_budget, max_rounds) in enumerate(refine_budgets):
        points.append(
            ComputePoint.from_tts_result(
                budget_forcing_refine(
                    policy,
                    env,
                    problems,
                    verifier=verifier,
                    meta_verifier=mv,
                    token_budget=tok_budget,
                    max_rounds=max_rounds,
                    max_len=max_len,
                    seed=seed + 200 + r_idx,
                )
            )
        )

    frontier = compute_pareto_frontier(points)
    return ParetoReport(
        points=points,
        frontier=frontier,
        verifier_calibration=calibration_report.to_dict(),
        metadata={
            "n_test_problems": len(problems),
            "budgets": list(budgets),
            "max_len": max_len,
            "seed": seed,
        },
    )


def render_pareto_json(report: ParetoReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=False)


def render_pareto_markdown(report: ParetoReport) -> str:
    cal = report.verifier_calibration
    lines = [
        "# Test-Time Scaling Accuracy vs. Compute Pareto Report",
        "",
        "## Verifier Calibration (Held-Out Validation)",
        f"- **ECE**: `{cal.get('ece', 0.0):.4f}`",
        f"- **Brier Score**: `{cal.get('brier_score', 0.0):.4f}`",
        f"- **Temperature**: `{cal.get('temperature', 1.0):.3f}`",
        f"- **Validation Samples**: `{cal.get('n_samples', 0)}`",
        "",
        "## Pareto-Optimal Frontier",
        "| Strategy | Budget | Mean Rollouts | Mean Tokens | Exact Accuracy | Valid Rate |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for pt in report.frontier:
        lines.append(
            f"| `{pt.strategy}` | `{pt.budget_label}` | {pt.mean_rollouts:.2f} | "
            f"{pt.mean_tokens:.2f} | {pt.exact_accuracy:.3f} | {pt.valid_rate:.3f} |"
        )

    lines.extend(
        [
            "",
            "## All Evaluated Compute Points",
            "| Strategy | Budget | Mean Rollouts | Mean Tokens | Exact Accuracy | Valid Rate |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for pt in sorted(report.points, key=lambda p: (p.mean_tokens, -p.exact_accuracy)):
        lines.append(
            f"| `{pt.strategy}` | `{pt.budget_label}` | {pt.mean_rollouts:.2f} | "
            f"{pt.mean_tokens:.2f} | {pt.exact_accuracy:.3f} | {pt.valid_rate:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_pareto_reports(report: ParetoReport, out_dir: Path | str) -> tuple[Path, Path]:
    """Write Pareto report as both JSON and Markdown files in `out_dir`."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "pareto_report.json"
    md_path = target / "pareto_report.md"
    json_path.write_text(render_pareto_json(report), encoding="utf-8")
    md_path.write_text(render_pareto_markdown(report), encoding="utf-8")
    return json_path, md_path
