"""From-scratch RLVR / GRPO / Dr. GRPO / DAPO and Real Test-Time Scaling Lab."""

from __future__ import annotations

from rlvr_grpo_lab.diagnostics import (
    RewardHackingDetector,
    RewardHackingReport,
    StepMetrics,
)
from rlvr_grpo_lab.env import (
    CountdownEnv,
    CountdownProblem,
    CountdownVocab,
    PythonSynthEnv,
    PythonSynthTask,
    VerificationResult,
    evaluate_rpn,
    validate_python_ast,
)
from rlvr_grpo_lab.grpo import (
    GRPOConfig,
    GRPOTrainer,
    TrainingResult,
    apply_overlong_shaping,
    compute_group_advantages,
    compute_grpo_loss_and_grads,
    schulman_k3_kl,
)
from rlvr_grpo_lab.pareto import (
    ComputePoint,
    ParetoReport,
    compute_pareto_frontier,
    render_pareto_json,
    render_pareto_markdown,
    run_tts_pareto_sweep,
    write_pareto_reports,
)
from rlvr_grpo_lab.policy import (
    AdamOptimizer,
    AutoregressivePolicy,
    ForwardCache,
    Rollout,
    encode_step_features,
    sft_warm_start,
)
from rlvr_grpo_lab.tts import (
    CalibratedVerifier,
    CalibrationReport,
    MetaAuditResult,
    MetaVerifier,
    TTSRunResult,
    budget_forcing_refine,
    compute_brier_score,
    compute_ece,
    extract_candidate_features,
    fit_verifier_on_validation,
    greedy_decode,
    majority_vote,
    meta_verifier_guided,
    verifier_best_of_n,
)

__all__ = [
    "AdamOptimizer",
    "AutoregressivePolicy",
    "CalibratedVerifier",
    "CalibrationReport",
    "ComputePoint",
    "CountdownEnv",
    "CountdownProblem",
    "CountdownVocab",
    "ForwardCache",
    "GRPOConfig",
    "GRPOTrainer",
    "MetaAuditResult",
    "MetaVerifier",
    "ParetoReport",
    "PythonSynthEnv",
    "PythonSynthTask",
    "RewardHackingDetector",
    "RewardHackingReport",
    "Rollout",
    "StepMetrics",
    "TTSRunResult",
    "TrainingResult",
    "VerificationResult",
    "apply_overlong_shaping",
    "budget_forcing_refine",
    "compute_brier_score",
    "compute_ece",
    "compute_group_advantages",
    "compute_grpo_loss_and_grads",
    "compute_pareto_frontier",
    "encode_step_features",
    "evaluate_rpn",
    "extract_candidate_features",
    "fit_verifier_on_validation",
    "greedy_decode",
    "majority_vote",
    "meta_verifier_guided",
    "render_pareto_json",
    "render_pareto_markdown",
    "run_tts_pareto_sweep",
    "schulman_k3_kl",
    "sft_warm_start",
    "validate_python_ast",
    "verifier_best_of_n",
    "write_pareto_reports",
]

try:
    from rlvr_grpo_lab.harness_ablation import (
        render_ablation_markdown,
        run_four_way_grpo_ablation,
        write_ablation_reports,
    )
    from rlvr_grpo_lab.harness_env import (
        HEAVY_SCAFFOLD_PROFILE,
        ZERO_TAX_4TOOL_PROFILE,
        HarnessEpisodeResult,
        HarnessProfile,
        HarnessTask,
        HarnessTrajectoryEnv,
        run_coding_agent_v2_episode_check,
    )
    from rlvr_grpo_lab.harness_grpo import (
        TorchGRPOConfig,
        TorchGRPOStepMetrics,
        TorchGRPOTrainer,
        TorchGRPOTrainingResult,
        TorchHarnessPolicy,
        sft_warm_start_torch,
    )
    from rlvr_grpo_lab.harness_reward import (
        CompositeGRPORewardEngine,
        CompositeRewardBreakdown,
        CompositeRewardConfig,
    )

    __all__ += [
        "CompositeGRPORewardEngine",
        "CompositeRewardBreakdown",
        "CompositeRewardConfig",
        "HEAVY_SCAFFOLD_PROFILE",
        "HarnessEpisodeResult",
        "HarnessProfile",
        "HarnessTask",
        "HarnessTrajectoryEnv",
        "TorchGRPOConfig",
        "TorchGRPOStepMetrics",
        "TorchGRPOTrainer",
        "TorchGRPOTrainingResult",
        "TorchHarnessPolicy",
        "ZERO_TAX_4TOOL_PROFILE",
        "render_ablation_markdown",
        "run_coding_agent_v2_episode_check",
        "run_four_way_grpo_ablation",
        "sft_warm_start_torch",
        "write_ablation_reports",
    ]
except ImportError:
    pass

