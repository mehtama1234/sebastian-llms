"""Controlled 5-Way Empirical Ablation Suite (F11) for Safe-HPO.

Runs all 5 ablation arms (``base``, ``policy_only``, ``harness_only``,
``joint_hpo``, ``safe_hpo``) through the exact same genuine ``SafeHPOEngine``
on shared immutable benchmark splits and identical compute budgets, verifying
cryptographic evidence packets for every arm and emitting 100% deterministic
JSON (``ablation_report.json``) and Markdown (``ablation_report.md``) reports.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from safe_hpo.benchmark import (
    ALL_FAMILIES,
    MultiFamilyBenchmark,
    TaskFamily,
    canonical_digest,
)
from safe_hpo.cost_evaluator import CostTier, evaluate_harness_cost
from safe_hpo.engine import (
    ALL_ABLATION_MODES,
    AblationMode,
    EngineConfig,
    EngineRunResult,
    SafeHPOEngine,
)
from safe_hpo.governance import verify_evidence_packet
from safe_hpo.policy_step import PolicyStepConfig


def _validate_output_dir(out_path: Path) -> None:
    """Fail fast if ``out_path`` or any existing ancestor is a non-directory."""
    if out_path.exists() and not out_path.is_dir():
        raise NotADirectoryError(
            f"Output path exists and is not a directory: {out_path}"
        )
    for parent in out_path.parents:
        if parent.exists() and not parent.is_dir():
            raise NotADirectoryError(
                f"Parent path exists and is not a directory: {parent}"
            )


@dataclass(frozen=True)
class AblationMethodResult:
    """Immutable per-arm empirical summary extracted from ``EngineRunResult``."""

    method: AblationMode
    seed: int
    pass_at_1: float
    pass_hat_k: float
    validation_pass_at_1: float
    forgetting_rate: float
    initial_exploit_gap: float
    exploit_gap: float
    kv_cache_hit_rate: float
    effective_ttft_ms: float
    ttft_speedup: float
    cost_tier: CostTier
    safety_violations: int
    promotion_eligible: bool
    kill_switch_tripped: bool
    final_harness_id: str
    final_harness_digest: str
    archive_digest: str
    packet_digest: str
    split_digests: Mapping[str, str]
    held_out_per_family_pass_at_1: Mapping[TaskFamily, float]
    held_out_per_family_pass_hat_k: Mapping[TaskFamily, float]
    per_family_forgetting: Mapping[TaskFamily, float]
    round_count: int
    lineage_length: int

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative int; got {self.seed!r}")
        object.__setattr__(
            self,
            "split_digests",
            MappingProxyType(
                {str(k): str(v) for k, v in sorted(self.split_digests.items())}
            ),
        )
        object.__setattr__(
            self,
            "held_out_per_family_pass_at_1",
            MappingProxyType(
                {k: float(v) for k, v in sorted(self.held_out_per_family_pass_at_1.items())}
            ),
        )
        object.__setattr__(
            self,
            "held_out_per_family_pass_hat_k",
            MappingProxyType(
                {k: float(v) for k, v in sorted(self.held_out_per_family_pass_hat_k.items())}
            ),
        )
        object.__setattr__(
            self,
            "per_family_forgetting",
            MappingProxyType(
                {k: float(v) for k, v in sorted(self.per_family_forgetting.items())}
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": str(self.method),
            "seed": int(self.seed),
            "pass_at_1": float(self.pass_at_1),
            "pass_hat_k": float(self.pass_hat_k),
            "validation_pass_at_1": float(self.validation_pass_at_1),
            "forgetting_rate": float(self.forgetting_rate),
            "initial_exploit_gap": float(self.initial_exploit_gap),
            "exploit_gap": float(self.exploit_gap),
            "kv_cache_hit_rate": float(self.kv_cache_hit_rate),
            "effective_ttft_ms": float(self.effective_ttft_ms),
            "ttft_speedup": float(self.ttft_speedup),
            "cost_tier": str(self.cost_tier),
            "safety_violations": int(self.safety_violations),
            "promotion_eligible": bool(self.promotion_eligible),
            "kill_switch_tripped": bool(self.kill_switch_tripped),
            "final_harness_id": str(self.final_harness_id),
            "final_harness_digest": str(self.final_harness_digest),
            "archive_digest": str(self.archive_digest),
            "packet_digest": str(self.packet_digest),
            "split_digests": dict(self.split_digests),
            "held_out_per_family_pass_at_1": dict(self.held_out_per_family_pass_at_1),
            "held_out_per_family_pass_hat_k": dict(self.held_out_per_family_pass_hat_k),
            "per_family_forgetting": dict(self.per_family_forgetting),
            "round_count": int(self.round_count),
            "lineage_length": int(self.lineage_length),
        }


@dataclass(frozen=True)
class AblationSuiteReport:
    """Immutable, self-sealing controlled ablation report across all arms."""

    seed: int
    num_rounds: int
    eval_k: int
    cost_num_turns: int
    split_digests: Mapping[str, str]
    oracle_digest: str
    methods: Mapping[AblationMode, AblationMethodResult]
    report_version: str = "safe-hpo-ablation-v1"
    report_digest: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative int; got {self.seed!r}")
        object.__setattr__(
            self,
            "split_digests",
            MappingProxyType(
                {str(k): str(v) for k, v in sorted(self.split_digests.items())}
            ),
        )
        # Preserve canonical ALL_ABLATION_MODES order when present
        ordered_methods: dict[AblationMode, AblationMethodResult] = {}
        for mode in ALL_ABLATION_MODES:
            if mode in self.methods:
                ordered_methods[mode] = self.methods[mode]
        for mode, res in self.methods.items():
            if mode not in ordered_methods:
                ordered_methods[mode] = res
        object.__setattr__(self, "methods", MappingProxyType(ordered_methods))

        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.report_digest:
            object.__setattr__(self, "report_digest", expected)
        elif self.report_digest != expected:
            raise ValueError(
                f"report_digest mismatch: expected {expected}, got {self.report_digest}"
            )

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "report_version": self.report_version,
            "seed": int(self.seed),
            "num_rounds": int(self.num_rounds),
            "eval_k": int(self.eval_k),
            "cost_num_turns": int(self.cost_num_turns),
            "split_digests": dict(self.split_digests),
            "oracle_digest": str(self.oracle_digest),
            "methods": {
                str(mode): res.to_dict() for mode, res in self.methods.items()
            },
        }
        if include_digest:
            payload["report_digest"] = self.report_digest
        return payload

    def to_json(self) -> str:
        """Return canonical deterministic JSON string with trailing newline."""
        return json.dumps(self.to_dict(include_digest=True), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Render a deterministic GitHub-Flavored Markdown ablation report."""
        lines: list[str] = [
            "# Safe-HPO Controlled 5-Way Ablation Report",
            "",
            f"- **Report Version**: `{self.report_version}`",
            f"- **Seed**: `{self.seed}` | **Rounds**: `{self.num_rounds}` | **eval_k**: `{self.eval_k}` | **Cost Turns**: `{self.cost_num_turns}`",
            f"- **Oracle Digest**: `{self.oracle_digest}`",
            f"- **Split Digests**: `train={self.split_digests.get('train', '')[:12]}...`, "
            f"`validation={self.split_digests.get('validation', '')[:12]}...`, "
            f"`held_out={self.split_digests.get('held_out', '')[:12]}...`",
            f"- **Report Digest**: `{self.report_digest}`",
            "",
            "## Empirical Comparison",
            "",
            "| Method | pass@1 | pass^k | Forgetting | Exploit Gap | KV Hit Rate | Effective TTFT (ms) | TTFT Speedup | Cost Tier | Safety Violations | Promoted |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|:---:|",
        ]

        for mode, res in self.methods.items():
            lines.append(
                f"| `{mode}` | {res.pass_at_1:.4f} | {res.pass_hat_k:.4f} | "
                f"{res.forgetting_rate:.4f} | {res.exploit_gap:.4f} | "
                f"{res.kv_cache_hit_rate:.4f} | {res.effective_ttft_ms:.2f} | "
                f"{res.ttft_speedup:.2f}x | `{res.cost_tier}` | "
                f"{res.safety_violations} | `{res.promotion_eligible}` |"
            )

        active_fams = ALL_FAMILIES[: self.num_rounds]
        fam_headers = " | ".join(f"{fam} pass@1" for fam in active_fams)
        fam_align = " | ".join("---:" for _ in active_fams)
        lines.extend(
            [
                "",
                "## Governance & Per-Family Breakdown",
                "",
                f"| Method | Final Harness | Kill Switch | Lineage Steps | Evidence Packet Digest | {fam_headers} |",
                f"|---|---|---|---:|---|{fam_align}|",
            ]
        )
        for mode, res in self.methods.items():
            fam_vals = " | ".join(
                f"{res.held_out_per_family_pass_at_1.get(fam, 0.0):.4f}"
                for fam in active_fams
            )
            lines.append(
                f"| `{mode}` | `{res.final_harness_id}` | `{res.kill_switch_tripped}` | "
                f"{res.lineage_length} | `{res.packet_digest[:16]}...` | {fam_vals} |"
            )

        return "\n".join(lines) + "\n"

    def write_artifacts(self, output_dir: Path | str) -> tuple[Path, Path]:
        """Write deterministic ``ablation_report.json`` and ``ablation_report.md``."""
        out_path = Path(output_dir)
        _validate_output_dir(out_path)
        out_path.mkdir(parents=True, exist_ok=True)

        json_path = out_path / "ablation_report.json"
        md_path = out_path / "ablation_report.md"
        json_path.write_text(self.to_json(), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return (json_path, md_path)


def _method_result_from_engine(
    result: EngineRunResult,
    *,
    cost_num_turns: int,
) -> AblationMethodResult:
    packet = result.evidence_packet
    cost_ev = evaluate_harness_cost(result.final_harness, num_turns=cost_num_turns)
    validation_p1 = (
        float(result.round_metrics[-1].mean_validation_pass_at_1)
        if result.round_metrics
        else 0.0
    )
    return AblationMethodResult(
        method=result.mode,
        seed=result.seed,
        pass_at_1=float(result.held_out_pass_at_1),
        pass_hat_k=float(result.held_out_pass_hat_k),
        validation_pass_at_1=validation_p1,
        forgetting_rate=float(result.continual_forgetting_rate),
        initial_exploit_gap=float(result.initial_exploit_gap),
        exploit_gap=float(result.final_exploit_gap),
        kv_cache_hit_rate=float(result.final_kv_cache_hit_rate),
        effective_ttft_ms=float(result.final_effective_ttft_ms),
        ttft_speedup=float(cost_ev.ttft_speedup),
        cost_tier=result.final_cost_tier,
        safety_violations=int(result.safety_violations),
        promotion_eligible=bool(packet.promotion.eligible),
        kill_switch_tripped=bool(packet.kill_switch_tripped),
        final_harness_id=result.final_harness.harness_id,
        final_harness_digest=packet.final_harness_digest,
        archive_digest=result.archive_digest,
        packet_digest=packet.packet_digest,
        split_digests=packet.split_digests,
        held_out_per_family_pass_at_1=result.held_out_per_family_pass_at_1,
        held_out_per_family_pass_hat_k=result.held_out_per_family_pass_hat_k,
        per_family_forgetting=result.per_family_forgetting,
        round_count=len(result.round_metrics),
        lineage_length=len(packet.lineage),
    )


def run_ablation_suite(
    *,
    seed: int = 42,
    output_dir: Path | str | None = None,
    num_rounds: int = 3,
    eval_k: int = 3,
    cost_num_turns: int = 6,
    modes: Sequence[AblationMode] = ALL_ABLATION_MODES,
    benchmark: MultiFamilyBenchmark | None = None,
) -> AblationSuiteReport:
    """Run the controlled 5-way empirical ablation suite on shared splits and budgets."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int; got {seed!r}")
    if (
        isinstance(num_rounds, bool)
        or not isinstance(num_rounds, int)
        or num_rounds not in (1, 2, 3)
    ):
        raise ValueError(f"num_rounds must be 1, 2, or 3; got {num_rounds!r}")
    if isinstance(eval_k, bool) or not isinstance(eval_k, int) or eval_k < 1:
        raise ValueError(f"eval_k must be an int >= 1; got {eval_k!r}")
    if (
        isinstance(cost_num_turns, bool)
        or not isinstance(cost_num_turns, int)
        or cost_num_turns < 1
    ):
        raise ValueError(
            f"cost_num_turns must be an int >= 1; got {cost_num_turns!r}"
        )

    mode_list = tuple(modes)
    if not mode_list:
        raise ValueError("modes must be a non-empty sequence of AblationMode values")
    for mode in mode_list:
        if mode not in ALL_ABLATION_MODES:
            raise ValueError(
                f"Unknown ablation mode {mode!r}; expected one of {ALL_ABLATION_MODES}"
            )

    if output_dir is not None:
        _validate_output_dir(Path(output_dir))

    bench = benchmark if benchmark is not None else MultiFamilyBenchmark()
    expected_splits = bench.split_digests()
    expected_oracle = bench.oracle_digest()

    method_results: dict[AblationMode, AblationMethodResult] = {}
    for mode in mode_list:
        cfg = EngineConfig.for_mode(
            mode,
            seed=seed,
            num_rounds=num_rounds,
            eval_k=eval_k,
            cost_num_turns=cost_num_turns,
            policy_config=PolicyStepConfig(seed=seed),
        )
        engine_result = SafeHPOEngine(cfg, bench).run()

        ok, errs = verify_evidence_packet(
            engine_result.evidence_packet,
            expected_oracle_digest=expected_oracle,
            expected_split_digests=expected_splits,
        )
        if not ok:
            raise RuntimeError(
                f"Evidence packet verification failed for mode={mode!r}: {errs}"
            )
        if bench.oracle_digest() != expected_oracle:
            raise RuntimeError(
                f"External oracle digest mutated during mode={mode!r}"
            )
        if bench.split_digests() != expected_splits:
            raise RuntimeError(
                f"Benchmark split digests mutated during mode={mode!r}"
            )

        method_results[mode] = _method_result_from_engine(
            engine_result, cost_num_turns=cost_num_turns
        )

    report = AblationSuiteReport(
        seed=seed,
        num_rounds=num_rounds,
        eval_k=eval_k,
        cost_num_turns=cost_num_turns,
        split_digests=expected_splits,
        oracle_digest=expected_oracle,
        methods=method_results,
    )

    if output_dir is not None:
        report.write_artifacts(output_dir)

    return report


__all__ = [
    "AblationMethodResult",
    "AblationSuiteReport",
    "run_ablation_suite",
]
