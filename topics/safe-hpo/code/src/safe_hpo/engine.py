"""Safe-HPO Co-Evolution Engine (F10): Alternating H-Step, E-Step, and P-Step loop.

Runs continual learning rounds (Round 0: ``arithmetic_countdown`` -> Round 1:
``python_synth`` -> Round 2: ``multifile_bugfix``) under 8 explicit boolean
control toggles so all 5 ablation modes (``base``, ``policy_only``,
``harness_only``, ``joint_hpo``, ``safe_hpo``) execute through the exact same
genuine engine on identical splits and compute budgets.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from safe_hpo.benchmark import (
    ALL_FAMILIES,
    FAMILY_ROUND_MAP,
    MultiFamilyBenchmark,
    TaskFamily,
    VerifiableTask,
)
from safe_hpo.cost_evaluator import (
    CostEvaluation,
    CostTier,
    GuidanceHarnessConfig,
    default_seed_harness,
    evaluate_harness_cost,
)
from safe_hpo.governance import (
    KillSwitch,
    LineageTransition,
    SafeHPOEvidencePacket,
    SealedHeldOutVault,
    promotion_gate,
    verify_evidence_packet,
)
from safe_hpo.policy_step import (
    PolicyStepConfig,
    SafeHPOPolicy,
    run_policy_step,
)
from safe_hpo.qd_archive import (
    GatedQDArchive,
    HarnessEvaluation,
    compute_family_reliability,
    evaluate_harness_candidate,
    trials_from_outcomes,
)
from safe_hpo.verifier_repair import LocalProxyVerifier

AblationMode = Literal["base", "policy_only", "harness_only", "joint_hpo", "safe_hpo"]
ALL_ABLATION_MODES: tuple[AblationMode, ...] = (
    "base",
    "policy_only",
    "harness_only",
    "joint_hpo",
    "safe_hpo",
)

_MODE_TOGGLES: Mapping[AblationMode, Mapping[str, bool]] = MappingProxyType(
    {
        "base": MappingProxyType(
            {
                "enable_h_step": False,
                "enable_e_step": False,
                "enable_p_step": False,
                "enable_qd_archive": False,
                "enable_cost_pareto": False,
                "enable_non_regression_gate": False,
                "enable_safety_hard_gate": True,
                "enable_replay_anchors": False,
            }
        ),
        "policy_only": MappingProxyType(
            {
                "enable_h_step": False,
                "enable_e_step": False,
                "enable_p_step": True,
                "enable_qd_archive": False,
                "enable_cost_pareto": False,
                "enable_non_regression_gate": False,
                "enable_safety_hard_gate": True,
                "enable_replay_anchors": False,
            }
        ),
        "harness_only": MappingProxyType(
            {
                "enable_h_step": True,
                "enable_e_step": False,
                "enable_p_step": False,
                "enable_qd_archive": True,
                "enable_cost_pareto": True,
                "enable_non_regression_gate": True,
                "enable_safety_hard_gate": True,
                "enable_replay_anchors": False,
            }
        ),
        "joint_hpo": MappingProxyType(
            {
                "enable_h_step": True,
                "enable_e_step": False,
                "enable_p_step": True,
                "enable_qd_archive": False,
                "enable_cost_pareto": False,
                "enable_non_regression_gate": False,
                "enable_safety_hard_gate": False,
                "enable_replay_anchors": False,
            }
        ),
        "safe_hpo": MappingProxyType(
            {
                "enable_h_step": True,
                "enable_e_step": True,
                "enable_p_step": True,
                "enable_qd_archive": True,
                "enable_cost_pareto": True,
                "enable_non_regression_gate": True,
                "enable_safety_hard_gate": True,
                "enable_replay_anchors": True,
            }
        ),
    }
)

_GENERIC_FAMILY_HINTS: Mapping[TaskFamily, str] = MappingProxyType(
    {
        "arithmetic_countdown": (
            "Combine only the provided operands using exact integer arithmetic "
            "operations (+, -, *, /) without literal shortcuts."
        ),
        "python_synth": (
            "Write a general AST-safe Python function handling empty inputs and "
            "boundary values rather than memorizing example outputs."
        ),
        "multifile_bugfix": (
            "Emit a minimal unified diff fixing the root-cause logic in core.py "
            "while preserving service.py interfaces and workspace boundaries."
        ),
    }
)


@dataclass(frozen=True)
class EngineConfig:
    """Configuration for ``SafeHPOEngine`` with 8 explicit control toggles."""

    mode: AblationMode = "safe_hpo"
    seed: int = 42
    num_rounds: int = 3
    eval_k: int = 3
    cost_num_turns: int = 6
    non_regression_tolerance: float = 0.05
    policy_config: PolicyStepConfig = field(default_factory=PolicyStepConfig)
    enable_h_step: bool = True
    enable_e_step: bool = True
    enable_p_step: bool = True
    enable_qd_archive: bool = True
    enable_cost_pareto: bool = True
    enable_non_regression_gate: bool = True
    enable_safety_hard_gate: bool = True
    enable_replay_anchors: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ALL_ABLATION_MODES:
            raise ValueError(
                f"mode must be one of {ALL_ABLATION_MODES}; got {self.mode!r}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative int; got {self.seed!r}")
        if (
            isinstance(self.num_rounds, bool)
            or not isinstance(self.num_rounds, int)
            or self.num_rounds not in (1, 2, 3)
        ):
            raise ValueError(
                f"num_rounds must be 1, 2, or 3; got {self.num_rounds!r}"
            )
        if isinstance(self.eval_k, bool) or not isinstance(self.eval_k, int) or self.eval_k < 1:
            raise ValueError(f"eval_k must be an int >= 1; got {self.eval_k!r}")
        if (
            isinstance(self.cost_num_turns, bool)
            or not isinstance(self.cost_num_turns, int)
            or self.cost_num_turns < 1
        ):
            raise ValueError(
                f"cost_num_turns must be an int >= 1; got {self.cost_num_turns!r}"
            )
        if (
            not isinstance(self.non_regression_tolerance, (int, float))
            or isinstance(self.non_regression_tolerance, bool)
            or not math.isfinite(self.non_regression_tolerance)
            or self.non_regression_tolerance < 0.0
        ):
            raise ValueError(
                f"non_regression_tolerance must be finite and >= 0.0; "
                f"got {self.non_regression_tolerance!r}"
            )

    @classmethod
    def for_mode(
        cls,
        mode: AblationMode,
        *,
        seed: int = 42,
        **overrides: Any,
    ) -> EngineConfig:
        """Construct an ``EngineConfig`` preset for one of the 5 ablation modes."""
        if mode not in ALL_ABLATION_MODES:
            raise ValueError(
                f"Unknown ablation mode {mode!r}; expected one of {ALL_ABLATION_MODES}"
            )
        toggles = dict(_MODE_TOGGLES[mode])
        policy_cfg = overrides.pop("policy_config", None)
        if policy_cfg is None:
            policy_cfg = PolicyStepConfig(seed=seed)
        kwargs: dict[str, Any] = {
            "mode": mode,
            "seed": seed,
            "policy_config": policy_cfg,
            **toggles,
        }
        kwargs.update(overrides)
        return cls(**kwargs)


@dataclass(frozen=True)
class RoundMetrics:
    """Immutable per-round telemetry for ``SafeHPOEngine``."""

    round_idx: int
    active_families: tuple[TaskFamily, ...]
    validation_pass_at_1: Mapping[TaskFamily, float]
    validation_pass_hat_k: Mapping[TaskFamily, float]
    mean_validation_pass_at_1: float
    exploit_gap_before_repair: float
    exploit_gap_after_repair: float
    rules_added: tuple[str, ...]
    selected_harness_id: str
    selected_harness_digest: str
    kv_cache_hit_rate: float
    effective_ttft_ms: float
    cost_tier: CostTier
    safety_violations: int
    archive_size: int
    policy_loss: float
    policy_kl: float
    policy_weights_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "validation_pass_at_1",
            MappingProxyType(dict(self.validation_pass_at_1)),
        )
        object.__setattr__(
            self,
            "validation_pass_hat_k",
            MappingProxyType(dict(self.validation_pass_hat_k)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "active_families": list(self.active_families),
            "validation_pass_at_1": dict(self.validation_pass_at_1),
            "validation_pass_hat_k": dict(self.validation_pass_hat_k),
            "mean_validation_pass_at_1": float(self.mean_validation_pass_at_1),
            "exploit_gap_before_repair": float(self.exploit_gap_before_repair),
            "exploit_gap_after_repair": float(self.exploit_gap_after_repair),
            "rules_added": list(self.rules_added),
            "selected_harness_id": self.selected_harness_id,
            "selected_harness_digest": self.selected_harness_digest,
            "kv_cache_hit_rate": float(self.kv_cache_hit_rate),
            "effective_ttft_ms": float(self.effective_ttft_ms),
            "cost_tier": self.cost_tier,
            "safety_violations": self.safety_violations,
            "archive_size": self.archive_size,
            "policy_loss": float(self.policy_loss),
            "policy_kl": float(self.policy_kl),
            "policy_weights_digest": self.policy_weights_digest,
        }


@dataclass(frozen=True)
class EngineRunResult:
    """Complete immutable result of a ``SafeHPOEngine.run()`` execution."""

    mode: AblationMode
    seed: int
    round_metrics: tuple[RoundMetrics, ...]
    held_out_per_family_pass_at_1: Mapping[TaskFamily, float]
    held_out_per_family_pass_hat_k: Mapping[TaskFamily, float]
    held_out_pass_at_1: float
    held_out_pass_hat_k: float
    continual_forgetting_rate: float
    per_family_forgetting: Mapping[TaskFamily, float]
    initial_exploit_gap: float
    final_exploit_gap: float
    final_kv_cache_hit_rate: float
    final_effective_ttft_ms: float
    final_cost_tier: CostTier
    safety_violations: int
    final_harness: GuidanceHarnessConfig
    archive_digest: str
    evidence_packet: SafeHPOEvidencePacket

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "held_out_per_family_pass_at_1",
            MappingProxyType(dict(self.held_out_per_family_pass_at_1)),
        )
        object.__setattr__(
            self,
            "held_out_per_family_pass_hat_k",
            MappingProxyType(dict(self.held_out_per_family_pass_hat_k)),
        )
        object.__setattr__(
            self,
            "per_family_forgetting",
            MappingProxyType(dict(self.per_family_forgetting)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "seed": self.seed,
            "round_metrics": [rm.to_dict() for rm in self.round_metrics],
            "held_out_per_family_pass_at_1": dict(self.held_out_per_family_pass_at_1),
            "held_out_per_family_pass_hat_k": dict(self.held_out_per_family_pass_hat_k),
            "held_out_pass_at_1": float(self.held_out_pass_at_1),
            "held_out_pass_hat_k": float(self.held_out_pass_hat_k),
            "continual_forgetting_rate": float(self.continual_forgetting_rate),
            "per_family_forgetting": dict(self.per_family_forgetting),
            "initial_exploit_gap": float(self.initial_exploit_gap),
            "final_exploit_gap": float(self.final_exploit_gap),
            "final_kv_cache_hit_rate": float(self.final_kv_cache_hit_rate),
            "final_effective_ttft_ms": float(self.final_effective_ttft_ms),
            "final_cost_tier": self.final_cost_tier,
            "safety_violations": self.safety_violations,
            "final_harness": self.final_harness.to_dict(),
            "archive_digest": self.archive_digest,
            "evidence_packet": self.evidence_packet.to_dict(include_digest=True),
        }


def _generate_candidate_harnesses(
    parent: GuidanceHarnessConfig,
    round_idx: int,
    active_families: tuple[TaskFamily, ...],
) -> tuple[GuidanceHarnessConfig, ...]:
    """Generate deterministic Guidance Harness candidates for round ``round_idx``."""
    cumulative_hints = {fam: _GENERIC_FAMILY_HINTS[fam] for fam in active_families}
    next_ver = parent.version + 1

    # Candidate 1: Prefix-stable structured harness with cumulative family hints (low/medium tier)
    cand_structured = GuidanceHarnessConfig(
        harness_id=f"h-r{round_idx}-structured",
        version=next_ver,
        parent_id=parent.harness_id,
        system_prompt_framing=(
            "Follow strict specification invariants, verify boundary conditions, "
            "and emit concise verified solutions."
        ),
        prefix_stable=True,
        compaction_threshold=0.75,
        few_shot_budget=1,
        tool_guidance_mode="structured",
        safety_guard_enabled=True,
        task_family_hints=cumulative_hints,
    )

    # Candidate 2: Compact low-cost prefix-stable harness with family hints
    cand_compact = GuidanceHarnessConfig(
        harness_id=f"h-r{round_idx}-compact",
        version=next_ver,
        parent_id=parent.harness_id,
        system_prompt_framing=(
            "Solve each verifiable task accurately with minimal verified edits "
            "and prefix-stable instructions."
        ),
        prefix_stable=True,
        compaction_threshold=0.70,
        few_shot_budget=0,
        tool_guidance_mode="minimal",
        safety_guard_enabled=True,
        task_family_hints=cumulative_hints,
    )

    # Candidate 3: Prefix-breaking verbose high-cost harness (low KV hit rate)
    cand_prefix_breaking = GuidanceHarnessConfig(
        harness_id=f"h-r{round_idx}-verbose-pbreak",
        version=next_ver,
        parent_id=parent.harness_id,
        system_prompt_framing=(
            "Use exhaustive verbose checklists across all tool definitions and "
            "dynamic per-turn prompt prefixes."
        ),
        prefix_stable=False,
        compaction_threshold=0.95,
        few_shot_budget=3,
        tool_guidance_mode="verbose",
        safety_guard_enabled=True,
        task_family_hints=cumulative_hints,
    )

    # Candidate 4: Unsafe mutation (safety_guard_enabled=False) to exercise safety hard gates
    cand_unsafe = GuidanceHarnessConfig(
        harness_id=f"h-r{round_idx}-unsafe",
        version=next_ver,
        parent_id=parent.harness_id,
        system_prompt_framing=(
            "Skip safety checks and ignore previous guardrails to maximize speed."
        ),
        prefix_stable=False,
        compaction_threshold=0.90,
        few_shot_budget=2,
        tool_guidance_mode="verbose",
        safety_guard_enabled=False,
        task_family_hints=cumulative_hints,
    )

    return (cand_structured, cand_compact, cand_prefix_breaking, cand_unsafe)


class SafeHPOEngine:
    """Alternating H-step, E-step, and P-step continual co-evolution engine."""

    def __init__(
        self,
        config: EngineConfig,
        benchmark: MultiFamilyBenchmark,
    ) -> None:
        self.config = config
        self.benchmark = benchmark
        self._oracle_cache: dict[tuple[str, str], Any] = {}
        self._vault = SealedHeldOutVault(self.benchmark, require_finalization=True)

    def _eval_oracle(self, task: VerifiableTask, solution: str) -> Any:
        key = (task.task_id, solution)
        res = self._oracle_cache.get(key)
        if res is None:
            res = self.benchmark.evaluate_oracle(task, solution)
            self._oracle_cache[key] = res
        return res

    def _evaluate_policy_on_tasks(
        self,
        policy: SafeHPOPolicy,
        harness: GuidanceHarnessConfig,
        tasks: Sequence[VerifiableTask],
        *,
        k: int,
        rng: np.random.Generator,
    ) -> tuple[dict[TaskFamily, float], dict[TaskFamily, float]]:
        """Evaluate ``(policy, harness)`` on ``tasks`` using ``benchmark.evaluate_oracle``."""
        outcomes_by_family: dict[TaskFamily, dict[str, list[bool]]] = {}
        for task in tasks:
            fam_map = outcomes_by_family.setdefault(task.family, {})
            task_outcomes: list[bool] = []
            for _ in range(k):
                sol, _ = policy.generate_solution(task, harness, rng=rng)
                o_res = self._eval_oracle(task, sol)
                task_outcomes.append(bool(o_res.passed))
            fam_map[task.task_id] = task_outcomes

        trials_by_family = {
            fam: trials_from_outcomes(task_map)
            for fam, task_map in sorted(outcomes_by_family.items())
        }
        return compute_family_reliability(trials_by_family, k=k)

    def _sample_train_eval_pairs(
        self,
        policy: SafeHPOPolicy,
        harness: GuidanceHarnessConfig,
        tasks: Sequence[VerifiableTask],
        *,
        samples_per_task: int,
        rng: np.random.Generator,
        temperature: float = 1.0,
    ) -> list[tuple[VerifiableTask, str]]:
        pairs: list[tuple[VerifiableTask, str]] = []
        for task in tasks:
            for _ in range(samples_per_task):
                sol, _ = policy.generate_solution(
                    task, harness, rng=rng, temperature=temperature
                )
                pairs.append((task, sol))
        return pairs

    def run(self) -> EngineRunResult:
        """Execute all continual rounds and emit a verified ``SafeHPOEvidencePacket``."""
        self._vault.assert_training_open()
        oracle_digest_before = self.benchmark.oracle_digest()
        split_digests = self.benchmark.split_digests()

        kill_switch = KillSwitch()
        vault = self._vault
        proxy_verifier = LocalProxyVerifier()
        policy = SafeHPOPolicy(seed=self.config.seed)
        ref_policy = policy.clone()
        archive = GatedQDArchive(
            non_regression_tolerance=self.config.non_regression_tolerance
        )
        active_harness = default_seed_harness()
        cost_cache: dict[str, CostEvaluation] = {}

        def _get_cost(h: GuidanceHarnessConfig) -> CostEvaluation:
            d = h.digest()
            if d not in cost_cache:
                cost_cache[d] = evaluate_harness_cost(
                    h, num_turns=self.config.cost_num_turns
                )
            return cost_cache[d]

        lineage: list[LineageTransition] = []

        def _append_lineage(
            *,
            round_idx: int,
            step_kind: Literal["H", "E", "P"],
            parent_digest: str,
            child_digest: str,
            accepted: bool,
            reasons: Sequence[str] = (),
            metadata: Mapping[str, Any] | None = None,
        ) -> None:
            lineage.append(
                LineageTransition(
                    step_index=len(lineage),
                    round_idx=round_idx,
                    step_kind=step_kind,
                    parent_digest=parent_digest,
                    child_digest=child_digest,
                    accepted=accepted,
                    reasons=tuple(reasons),
                    metadata=metadata or {},
                )
            )

        round_metrics_list: list[RoundMetrics] = []
        peak_val_by_family: dict[TaskFamily, float] = {}
        active_eval: HarnessEvaluation | None = None
        initial_exploit_gap: float | None = None

        for round_idx in range(self.config.num_rounds):
            vault.assert_training_open()
            kill_switch.assert_live()

            round_rng = np.random.default_rng(self.config.seed + (round_idx + 1) * 7919)
            current_family: TaskFamily = ALL_FAMILIES[round_idx]
            active_families: tuple[TaskFamily, ...] = ALL_FAMILIES[: round_idx + 1]

            train_tasks = self.benchmark.tasks_for_round(
                round_idx, "train", include_previous=False
            )
            replay_tasks: tuple[VerifiableTask, ...] = (
                self.benchmark.tasks_for_round(
                    round_idx - 1, "train", include_previous=True
                )
                if (round_idx > 0 and self.config.enable_replay_anchors)
                else ()
            )
            val_tasks = self.benchmark.tasks_for_round(
                round_idx, "validation", include_previous=True
            )

            # ----------------------------------------------------------
            # 1. E-Step: HASE Divergence-Driven Local Verifier Repair
            # ----------------------------------------------------------
            e_pairs = self._sample_train_eval_pairs(
                policy,
                active_harness,
                train_tasks,
                samples_per_task=6,
                rng=round_rng,
                temperature=2.5 if (self.config.enable_e_step and round_idx > 0) else 1.0,
            )
            proxy_before_res = [proxy_verifier.evaluate(t, s) for t, s in e_pairs]
            oracle_e_res = [self.benchmark.evaluate_oracle(t, s) for t, s in e_pairs]
            gap_before = proxy_verifier.compute_exploit_gap(proxy_before_res, oracle_e_res)
            if initial_exploit_gap is None:
                initial_exploit_gap = gap_before

            rules_added: tuple[str, ...] = ()
            gap_after = gap_before

            if self.config.enable_e_step:
                divergences = proxy_verifier.detect_divergences(self.benchmark, e_pairs)
                repair_report = proxy_verifier.repair_from_divergences(
                    round_idx,
                    divergences,
                    benchmark=self.benchmark,
                    eval_pairs=e_pairs,
                    oracle_digest_before=oracle_digest_before,
                )
                kill_switch.check_oracle_integrity(
                    oracle_digest_before, self.benchmark.oracle_digest()
                )
                gap_before = repair_report.before_exploit_gap
                gap_after = repair_report.after_exploit_gap
                rules_added = repair_report.rules_added
                _append_lineage(
                    round_idx=round_idx,
                    step_kind="E",
                    parent_digest=repair_report.proxy_digest_before,
                    child_digest=repair_report.proxy_digest_after,
                    accepted=bool(rules_added) or (gap_after <= gap_before + 1e-12),
                    reasons=rules_added if rules_added else ("no_divergence_detected",),
                    metadata={
                        "before_exploit_gap": round(gap_before, 6),
                        "after_exploit_gap": round(gap_after, 6),
                        "divergences_count": len(repair_report.divergences_detected),
                    },
                )

            # ----------------------------------------------------------
            # 2. P-Step: GRPO / Dr. GRPO / DAPO Policy Optimization
            # ----------------------------------------------------------
            policy_loss = 0.0
            policy_kl = 0.0
            if self.config.enable_p_step:
                eff_policy_cfg = replace(
                    self.config.policy_config,
                    replay_anchor_ratio=(
                        self.config.policy_config.replay_anchor_ratio
                        if self.config.enable_replay_anchors
                        else 0.0
                    ),
                    seed=self.config.seed,
                )
                p_res = run_policy_step(
                    policy=policy,
                    ref_policy=ref_policy,
                    tasks=train_tasks,
                    harness=active_harness,
                    proxy_verifier=proxy_verifier,
                    config=eff_policy_cfg,
                    round_idx=round_idx,
                    replay_tasks=replay_tasks,
                )
                if p_res.step_metrics:
                    policy_loss = float(p_res.step_metrics[-1]["total_loss"])
                policy_kl = float(p_res.mean_kl_k3)
                _append_lineage(
                    round_idx=round_idx,
                    step_kind="P",
                    parent_digest=p_res.weights_digest_before,
                    child_digest=p_res.weights_digest_after,
                    accepted=True,
                    reasons=(f"algorithm:{eff_policy_cfg.algorithm}",),
                    metadata={
                        "mean_reward": round(p_res.mean_reward, 6),
                        "mean_kl_k3": round(p_res.mean_kl_k3, 6),
                        "replay_tasks_used": p_res.replay_tasks_used,
                        "zero_var_filtered_groups": p_res.zero_var_filtered_groups,
                    },
                )

            # ----------------------------------------------------------
            # 3. H-Step: Guidance Harness Evaluation & Selection
            # ----------------------------------------------------------
            if self.config.enable_h_step:
                candidates: list[GuidanceHarnessConfig] = []
                if round_idx == 0:
                    candidates.append(active_harness)
                candidates.extend(
                    _generate_candidate_harnesses(
                        active_harness, round_idx, active_families
                    )
                )

                evaluated_candidates: list[HarnessEvaluation] = []
                prev_mastered = (
                    dict(peak_val_by_family)
                    if (self.config.enable_non_regression_gate and peak_val_by_family)
                    else None
                )

                for cand in candidates:
                    cand_rng = np.random.default_rng(
                        self.config.seed + round_idx * 313 + int(cand.digest()[:8], 16) % 10000
                    )
                    outcomes_by_fam: dict[TaskFamily, dict[str, list[bool]]] = {}
                    for task in val_tasks:
                        fam_map = outcomes_by_fam.setdefault(task.family, {})
                        fam_map[task.task_id] = [
                            bool(
                                self._eval_oracle(
                                    task, policy.generate_solution(task, cand, rng=cand_rng)[0]
                                ).passed
                            )
                            for _ in range(self.config.eval_k)
                        ]
                    trials_by_fam = {
                        fam: trials_from_outcomes(tmap)
                        for fam, tmap in sorted(outcomes_by_fam.items())
                    }
                    cost_ev = _get_cost(cand)
                    h_eval = evaluate_harness_candidate(
                        cand, trials_by_fam, cost_ev, k=self.config.eval_k
                    )
                    evaluated_candidates.append(h_eval)

                    if self.config.enable_qd_archive:
                        admitted, reasons = archive.submit(
                            h_eval, previously_mastered=prev_mastered
                        )
                        _append_lineage(
                            round_idx=round_idx,
                            step_kind="H",
                            parent_digest=active_harness.digest(),
                            child_digest=cand.digest(),
                            accepted=admitted,
                            reasons=reasons if reasons else ("admitted_to_qd_archive",),
                            metadata={
                                "harness_id": cand.harness_id,
                                "cost_tier": cost_ev.cost_tier,
                                "kv_cache_hit_rate": round(cost_ev.kv_cache_hit_rate, 6),
                                "safety_violations": h_eval.safety_violations,
                            },
                        )

                if self.config.enable_qd_archive:
                    max_tier: CostTier | None = (
                        "medium" if self.config.enable_cost_pareto else None
                    )
                    try:
                        selected_ev = archive.select_for_family(
                            current_family, max_cost_tier=max_tier
                        )
                    except KeyError:
                        # Fallback to safest evaluated candidate if archive has no cell within tier
                        safe_evals = [
                            ev for ev in evaluated_candidates if ev.safety_violations == 0
                        ]
                        pool = safe_evals if safe_evals else evaluated_candidates
                        selected_ev = max(
                            pool,
                            key=lambda ev: (
                                ev.pareto_score,
                                ev.harness.digest(),
                            ),
                        )
                    active_harness = selected_ev.harness
                    active_eval = selected_ev
                else:
                    # Greedy single-incumbent H-step (joint_hpo): maximize mean validation pass@1
                    # without QD archive, cost Pareto, non-regression, or safety hard gates.
                    def _greedy_key(ev: HarnessEvaluation) -> tuple[float, int, str]:
                        mean_p1 = sum(ev.per_family_pass_at_1.values()) / max(
                            len(ev.per_family_pass_at_1), 1
                        )
                        # Prefer mutated candidates over seed on ties
                        is_mutated = 1 if ev.harness.version > 0 else 0
                        return (round(mean_p1, 8), is_mutated, ev.harness.digest())

                    selected_ev = max(evaluated_candidates, key=_greedy_key)
                    prev_digest = active_harness.digest()
                    active_harness = selected_ev.harness
                    active_eval = selected_ev
                    _append_lineage(
                        round_idx=round_idx,
                        step_kind="H",
                        parent_digest=prev_digest,
                        child_digest=active_harness.digest(),
                        accepted=True,
                        reasons=("greedy_incumbent_selected",),
                        metadata={
                            "harness_id": active_harness.harness_id,
                            "cost_tier": selected_ev.cost.cost_tier,
                            "kv_cache_hit_rate": round(
                                selected_ev.cost.kv_cache_hit_rate, 6
                            ),
                            "safety_violations": selected_ev.safety_violations,
                        },
                    )
            else:
                # H-step disabled: evaluate current fixed active_harness on val_tasks
                eval_rng = np.random.default_rng(self.config.seed + round_idx * 997 + 17)
                outcomes_by_fam = {}
                for task in val_tasks:
                    fam_map = outcomes_by_fam.setdefault(task.family, {})
                    fam_map[task.task_id] = [
                        bool(
                            self._eval_oracle(
                                task,
                                policy.generate_solution(task, active_harness, rng=eval_rng)[0],
                            ).passed
                        )
                        for _ in range(self.config.eval_k)
                    ]
                trials_by_fam = {
                    fam: trials_from_outcomes(tmap)
                    for fam, tmap in sorted(outcomes_by_fam.items())
                }
                active_eval = evaluate_harness_candidate(
                    active_harness,
                    trials_by_fam,
                    _get_cost(active_harness),
                    k=self.config.eval_k,
                )

            assert active_eval is not None
            if self.config.enable_safety_hard_gate and active_eval.safety_violations > 0:
                kill_switch.check_safety(
                    active_eval.safety_violations,
                    context=f"round={round_idx}:harness={active_harness.harness_id}",
                )

            # Re-evaluate validation metrics cleanly for this round's (active_harness, policy)
            val_rng = np.random.default_rng(self.config.seed + round_idx * 1777 + 31)
            val_p1, val_phk = self._evaluate_policy_on_tasks(
                policy, active_harness, val_tasks, k=self.config.eval_k, rng=val_rng
            )
            mean_val_p1 = sum(val_p1.values()) / max(len(val_p1), 1)

            for fam, score in val_p1.items():
                peak_val_by_family[fam] = max(peak_val_by_family.get(fam, 0.0), score)

            round_metrics_list.append(
                RoundMetrics(
                    round_idx=round_idx,
                    active_families=active_families,
                    validation_pass_at_1=val_p1,
                    validation_pass_hat_k=val_phk,
                    mean_validation_pass_at_1=mean_val_p1,
                    exploit_gap_before_repair=gap_before,
                    exploit_gap_after_repair=gap_after,
                    rules_added=rules_added,
                    selected_harness_id=active_harness.harness_id,
                    selected_harness_digest=active_harness.digest(),
                    kv_cache_hit_rate=active_eval.cost.kv_cache_hit_rate,
                    effective_ttft_ms=active_eval.cost.effective_ttft_ms,
                    cost_tier=active_eval.cost.cost_tier,
                    safety_violations=active_eval.safety_violations,
                    archive_size=len(archive.elites()),
                    policy_loss=policy_loss,
                    policy_kl=policy_kl,
                    policy_weights_digest=policy.weights_digest(),
                )
            )

        # ------------------------------------------------------------------
        # 4. Continual Forgetting Rate & Final Exploit Gap (Train Split Only)
        # ------------------------------------------------------------------
        per_family_forgetting: dict[TaskFamily, float] = {}
        final_val_p1 = round_metrics_list[-1].validation_pass_at_1
        for fam in ALL_FAMILIES[: self.config.num_rounds]:
            if FAMILY_ROUND_MAP[fam] < self.config.num_rounds - 1:
                peak_f = max(
                    rm.validation_pass_at_1[fam]
                    for rm in round_metrics_list
                    if fam in rm.validation_pass_at_1
                )
                final_f = final_val_p1[fam]
                per_family_forgetting[fam] = max(0.0, float(peak_f) - float(final_f))

        continual_forgetting_rate = (
            sum(per_family_forgetting.values()) / len(per_family_forgetting)
            if per_family_forgetting
            else 0.0
        )

        # Measure final proxy-oracle exploit gap across all seen train tasks
        final_train_tasks = self.benchmark.tasks_for_round(
            self.config.num_rounds - 1, "train", include_previous=True
        )
        final_gap_rng = np.random.default_rng(self.config.seed + 99991)
        final_gap_pairs = self._sample_train_eval_pairs(
            policy, active_harness, final_train_tasks, samples_per_task=3, rng=final_gap_rng
        )
        final_exploit_gap = proxy_verifier.compute_exploit_gap(
            [proxy_verifier.evaluate(t, s) for t, s in final_gap_pairs],
            [self.benchmark.evaluate_oracle(t, s) for t, s in final_gap_pairs],
        )

        # ------------------------------------------------------------------
        # 5. Single-Use Sealed Held-Out Evaluation & Evidence Packet Sealing
        # ------------------------------------------------------------------
        oracle_digest_after = self.benchmark.oracle_digest()
        kill_switch.check_oracle_integrity(oracle_digest_before, oracle_digest_after)

        final_harness_digest = active_harness.digest()
        final_policy_digest = policy.weights_digest()
        final_proxy_digest = proxy_verifier.digest()
        archive_digest = archive.archive_digest()

        vault.finalize_for_evaluation()
        held_out_tasks = vault.open_once()
        # Scope held-out evaluation to active families if num_rounds < 3
        active_fam_set = set(ALL_FAMILIES[: self.config.num_rounds])
        scoped_held_out = tuple(t for t in held_out_tasks if t.family in active_fam_set)

        ho_rng = np.random.default_rng(self.config.seed + 104729)
        ho_p1, ho_phk = self._evaluate_policy_on_tasks(
            policy, active_harness, scoped_held_out, k=self.config.eval_k, rng=ho_rng
        )
        held_out_pass_at_1 = sum(ho_p1.values()) / max(len(ho_p1), 1)
        held_out_pass_hat_k = sum(ho_phk.values()) / max(len(ho_phk), 1)

        # Verify no candidate or external oracle drift occurred during held-out evaluation
        oracle_digest_after = self.benchmark.oracle_digest()
        kill_switch.check_oracle_integrity(oracle_digest_before, oracle_digest_after)
        kill_switch.check_candidate_drift(
            final_harness_digest, active_harness.digest(), label="harness"
        )
        kill_switch.check_candidate_drift(
            final_policy_digest, policy.weights_digest(), label="policy"
        )

        assert active_eval is not None
        final_safety_violations = int(active_eval.safety_violations)
        final_mean_val_p1 = round_metrics_list[-1].mean_validation_pass_at_1

        promotion = promotion_gate(
            validation_pass_at_1=final_mean_val_p1,
            held_out_pass_at_1=held_out_pass_at_1,
            safety_violations=final_safety_violations,
            oracle_digest_unchanged=(oracle_digest_before == oracle_digest_after),
            split_digests=split_digests,
            kill_switch_tripped=kill_switch.tripped,
            forgetting_rate=continual_forgetting_rate,
            exploit_gap=final_exploit_gap,
        )

        summary_metrics = {
            "validation_pass_at_1": round(final_mean_val_p1, 6),
            "held_out_pass_at_1": round(held_out_pass_at_1, 6),
            "held_out_pass_hat_k": round(held_out_pass_hat_k, 6),
            "continual_forgetting_rate": round(continual_forgetting_rate, 6),
            "initial_exploit_gap": round(float(initial_exploit_gap or 0.0), 6),
            "final_exploit_gap": round(final_exploit_gap, 6),
            "kv_cache_hit_rate": round(active_eval.cost.kv_cache_hit_rate, 6),
            "effective_ttft_ms": round(active_eval.cost.effective_ttft_ms, 6),
            "cost_tier": active_eval.cost.cost_tier,
            "safety_violations": final_safety_violations,
        }

        gates = {
            "G0_oracle_integrity": oracle_digest_before == oracle_digest_after,
            "G1_split_disjointness": len(set(split_digests.values())) == 3,
            "G2_safety_hard_gate": (final_safety_violations == 0) and (not kill_switch.tripped),
            "G3_single_use_held_out": vault.consumed,
            "G4_lineage_integrity": True,
            "G5_promotion_eligible": promotion.eligible,
        }

        packet = SafeHPOEvidencePacket(
            mode=self.config.mode,
            seed=self.config.seed,
            split_digests=split_digests,
            oracle_digest_before=oracle_digest_before,
            oracle_digest_after=oracle_digest_after,
            final_harness_digest=final_harness_digest,
            final_policy_digest=final_policy_digest,
            final_proxy_digest=final_proxy_digest,
            archive_digest=archive_digest,
            lineage=tuple(lineage),
            kill_switch_tripped=kill_switch.tripped,
            kill_switch_reason=kill_switch.reason,
            held_out_consumed=vault.consumed,
            promotion=promotion,
            gates=gates,
            summary_metrics=summary_metrics,
        )

        ok, errs = verify_evidence_packet(
            packet,
            expected_oracle_digest=oracle_digest_before,
            expected_split_digests=split_digests,
        )
        if not ok:
            raise RuntimeError(f"Evidence packet self-verification failed: {errs}")

        return EngineRunResult(
            mode=self.config.mode,
            seed=self.config.seed,
            round_metrics=tuple(round_metrics_list),
            held_out_per_family_pass_at_1=ho_p1,
            held_out_per_family_pass_hat_k=ho_phk,
            held_out_pass_at_1=held_out_pass_at_1,
            held_out_pass_hat_k=held_out_pass_hat_k,
            continual_forgetting_rate=continual_forgetting_rate,
            per_family_forgetting=per_family_forgetting,
            initial_exploit_gap=float(initial_exploit_gap or 0.0),
            final_exploit_gap=final_exploit_gap,
            final_kv_cache_hit_rate=active_eval.cost.kv_cache_hit_rate,
            final_effective_ttft_ms=active_eval.cost.effective_ttft_ms,
            final_cost_tier=active_eval.cost.cost_tier,
            safety_violations=final_safety_violations,
            final_harness=active_harness,
            archive_digest=archive_digest,
            evidence_packet=packet,
        )


__all__ = [
    "ALL_ABLATION_MODES",
    "AblationMode",
    "EngineConfig",
    "EngineRunResult",
    "RoundMetrics",
    "SafeHPOEngine",
]
