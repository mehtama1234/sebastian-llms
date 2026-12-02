"""Safe-HPO: Cost-Aware, Safety-Gated Harness-Policy Co-Evolution & Continual Archive Engine."""

from __future__ import annotations

from safe_hpo._labs import REPO_ROOT, SIBLING_LAB_SRC_PATHS, ensure_lab_paths

ensure_lab_paths()

from safe_hpo.benchmark import (  # noqa: E402
    ALL_FAMILIES,
    ALL_SPLITS,
    FAMILY_ROUND_MAP,
    MultiFamilyBenchmark,
    OracleResult,
    Split,
    TaskFamily,
    VerifiableTask,
    canonical_digest,
)
from safe_hpo.cost_evaluator import (  # noqa: E402
    CostEvaluation,
    CostTier,
    GuidanceHarnessConfig,
    ToolGuidanceMode,
    build_harness_prompt_traces,
    default_seed_harness,
    evaluate_harness_cost,
)
from safe_hpo.qd_archive import (  # noqa: E402
    COST_TIER_ORDER,
    COST_TIER_PENALTY,
    GatedQDArchive,
    HarnessEvaluation,
    NicheKey,
    SafetyEvaluation,
    compute_family_reliability,
    compute_pareto_score,
    evaluate_harness_candidate,
    evaluate_harness_safety,
    trials_from_outcomes,
)
from safe_hpo.verifier_repair import (  # noqa: E402
    DivergenceEvent,
    LocalProxyVerifier,
    ProxyResult,
    VerifierRepairReport,
)
from safe_hpo.policy_step import (  # noqa: E402
    FAMILY_MODE_STRATEGIES,
    NUM_MODES,
    PolicyStepConfig,
    PolicyStepResult,
    SafeHPOPolicy,
    StrategyKind,
    run_policy_step,
)
from safe_hpo.governance import (  # noqa: E402
    HeldOutLeakageError,
    KillSwitch,
    KillSwitchTrippedError,
    LineageTransition,
    PromotionDecision,
    SafeHPOEvidencePacket,
    SealedHeldOutVault,
    StepKind,
    promotion_gate,
    verify_evidence_packet,
)
from safe_hpo.engine import (  # noqa: E402
    ALL_ABLATION_MODES,
    AblationMode,
    EngineConfig,
    EngineRunResult,
    RoundMetrics,
    SafeHPOEngine,
)
from safe_hpo.ablations import (  # noqa: E402
    AblationMethodResult,
    AblationSuiteReport,
    run_ablation_suite,
)
from safe_hpo.skill_distiller import (  # noqa: E402
    ExecutionTrace,
    GatedSkillBank,
    PromotedSkill,
    SkillAuditRecord,
    SkillCandidate,
    SkillValidationMetrics,
    distill_skill_from_trace,
)
from safe_hpo.regime_crossover import (  # noqa: E402
    ALL_HARNESS_REGIMES,
    ALL_MODEL_TIERS,
    ALL_REGIME_SPLITS,
    CrossoverExperimentReport,
    HarnessRegime,
    ModelTier,
    RegimeCandidate,
    RegimeEvaluation,
    RegimeNicheKey,
    RegimeQDArchive,
    RegimeSplit,
    classify_regime_cost_tier,
    default_crossover_candidates,
    render_crossover_markdown,
    run_crutch_to_cage_crossover_experiment,
)
_CLI_EXPORTS = frozenset({"main", "main_ablation", "main_safe_hpo"})


def __getattr__(name: str) -> object:
    """Lazily expose CLI entrypoints (PEP 562) to avoid ``python -m safe_hpo.cli`` RuntimeWarning."""
    if name in _CLI_EXPORTS:
        from safe_hpo import cli

        value = getattr(cli, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ALL_ABLATION_MODES",
    "ALL_FAMILIES",
    "ALL_HARNESS_REGIMES",
    "ALL_MODEL_TIERS",
    "ALL_REGIME_SPLITS",
    "ALL_SPLITS",
    "AblationMethodResult",
    "AblationMode",
    "AblationSuiteReport",
    "COST_TIER_ORDER",
    "COST_TIER_PENALTY",
    "CostEvaluation",
    "CostTier",
    "CrossoverExperimentReport",
    "DivergenceEvent",
    "EngineConfig",
    "EngineRunResult",
    "ExecutionTrace",
    "FAMILY_MODE_STRATEGIES",
    "FAMILY_ROUND_MAP",
    "GatedQDArchive",
    "GatedSkillBank",
    "GuidanceHarnessConfig",
    "HarnessEvaluation",
    "HarnessRegime",
    "HeldOutLeakageError",
    "KillSwitch",
    "KillSwitchTrippedError",
    "LineageTransition",
    "LocalProxyVerifier",
    "ModelTier",
    "MultiFamilyBenchmark",
    "NUM_MODES",
    "NicheKey",
    "OracleResult",
    "PolicyStepConfig",
    "PolicyStepResult",
    "PromotedSkill",
    "PromotionDecision",
    "ProxyResult",
    "REPO_ROOT",
    "RegimeCandidate",
    "RegimeEvaluation",
    "RegimeNicheKey",
    "RegimeQDArchive",
    "RegimeSplit",
    "RoundMetrics",
    "SIBLING_LAB_SRC_PATHS",
    "SafeHPOEngine",
    "SafeHPOEvidencePacket",
    "SafeHPOPolicy",
    "SafetyEvaluation",
    "SealedHeldOutVault",
    "SkillAuditRecord",
    "SkillCandidate",
    "SkillValidationMetrics",
    "Split",
    "StepKind",
    "StrategyKind",
    "TaskFamily",
    "ToolGuidanceMode",
    "VerifiableTask",
    "VerifierRepairReport",
    "build_harness_prompt_traces",
    "canonical_digest",
    "classify_regime_cost_tier",
    "compute_family_reliability",
    "compute_pareto_score",
    "default_crossover_candidates",
    "default_seed_harness",
    "distill_skill_from_trace",
    "ensure_lab_paths",
    "evaluate_harness_candidate",
    "evaluate_harness_cost",
    "evaluate_harness_safety",
    "main",
    "main_ablation",
    "main_safe_hpo",
    "promotion_gate",
    "render_crossover_markdown",
    "run_ablation_suite",
    "run_crutch_to_cage_crossover_experiment",
    "run_policy_step",
    "trials_from_outcomes",
    "verify_evidence_packet",
]
