from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from rlvr_grpo_lab.diagnostics import RewardHackingDetector, RewardHackingReport, StepMetrics
from rlvr_grpo_lab.env import CountdownEnv, RewardMode
from rlvr_grpo_lab.policy import AdamOptimizer, AutoregressivePolicy, Rollout

AlgorithmName = Literal["grpo", "dr_grpo", "dapo"]


@dataclass(slots=True)
class GRPOConfig:
    """Hyperparameters for GRPO, Dr. GRPO, and DAPO training."""

    algorithm: AlgorithmName = "grpo"
    group_size: int = 8
    clip_low: float = 0.2
    clip_high: float = 0.2
    kl_coef: float = 0.04
    entropy_coef: float = 0.01
    ppo_epochs: int = 2
    learning_rate: float = 5e-3
    max_grad_norm: float = 1.0
    dynamic_sampling: bool = False
    overlong_penalty_coef: float = 0.0
    overlong_buffer: int = 2
    reward_mode: RewardMode = "verifiable"
    max_len: int = 8
    temperature: float = 1.0
    top_p: float = 1.0
    batch_prompts: int = 8
    steps: int = 30
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "group_size": self.group_size,
            "clip_low": self.clip_low,
            "clip_high": self.clip_high,
            "kl_coef": self.kl_coef,
            "entropy_coef": self.entropy_coef,
            "ppo_epochs": self.ppo_epochs,
            "learning_rate": self.learning_rate,
            "max_grad_norm": self.max_grad_norm,
            "dynamic_sampling": self.dynamic_sampling,
            "overlong_penalty_coef": self.overlong_penalty_coef,
            "overlong_buffer": self.overlong_buffer,
            "reward_mode": self.reward_mode,
            "max_len": self.max_len,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "batch_prompts": self.batch_prompts,
            "steps": self.steps,
            "seed": self.seed,
        }


def compute_group_advantages(
    rewards: np.ndarray,
    algorithm: AlgorithmName = "grpo",
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute group-relative advantages for a single prompt's G rollouts.

    - grpo: (r - mean(r)) / (std(r) + eps), or zeros if all rewards are identical.
    - dr_grpo: r - mean(r) (removes difficulty std-division bias).
    - dapo: (r - mean(r)) / (std(r) + eps) (paired with dynamic sampling in trainer).
    """
    r = np.asarray(rewards, dtype=np.float64)
    centered = r - float(np.mean(r))
    if algorithm == "dr_grpo":
        return centered
    if algorithm in ("grpo", "dapo"):
        std = float(np.std(r))
        if std < 1e-12:
            return np.zeros_like(r)
        return centered / (std + eps)
    raise ValueError(f"Unknown algorithm: {algorithm!r}")


def schulman_k3_kl(
    log_prob: np.ndarray,
    ref_log_prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Schulman k3 unbiased, strictly non-negative KL estimator and exact gradient.

    kl = exp(delta) - delta - 1 >= 0, where delta = ref_log_prob - log_prob.
    d(kl) / d(log_prob) = 1 - exp(delta) = -expm1(delta).
    """
    delta = np.clip(
        np.asarray(ref_log_prob, dtype=np.float64) - np.asarray(log_prob, dtype=np.float64),
        -20.0,
        20.0,
    )
    expm1_delta = np.expm1(delta)
    kl = np.maximum(expm1_delta - delta, 0.0)
    d_kl_d_log_prob = -expm1_delta
    return kl, d_kl_d_log_prob


def apply_overlong_shaping(
    rewards: np.ndarray,
    lengths: np.ndarray,
    max_len: int,
    buffer: int,
    penalty_coef: float,
) -> np.ndarray:
    """DAPO-style soft overlong length penalty for responses approaching `max_len`."""
    r = np.asarray(rewards, dtype=np.float64).copy()
    if penalty_coef <= 0.0 or buffer <= 0:
        return r
    lens = np.asarray(lengths, dtype=np.float64)
    threshold = max(max_len - buffer, 0)
    excess = np.maximum(0.0, lens - threshold) / float(buffer)
    penalty = penalty_coef * np.minimum(1.0, excess)
    return r - penalty


def compute_grpo_loss_and_grads(
    log_probs: np.ndarray,
    old_log_probs: np.ndarray,
    ref_log_probs: np.ndarray,
    advantages: np.ndarray,
    mask: np.ndarray,
    config: GRPOConfig,
    entropies: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray | None, dict[str, float]]:
    """Compute exact GRPO / Dr. GRPO / DAPO loss and analytical per-token gradients.

    Supports:
    - Asymmetric PPO/DAPO clipping: [1 - clip_low, 1 + clip_high]
    - Normalization modes:
      - grpo: per-sequence mean (1 / |y_i|), averaged over active sequences
      - dr_grpo: constant length denominator (1 / max_len), averaged over active sequences
      - dapo: token-level mean (1 / sum_i |y_i|) over all active tokens
    - Schulman k3 KL penalty with exact analytical derivative
    - Optional entropy bonus (-entropy_coef * H)
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    old_lp = np.asarray(old_log_probs, dtype=np.float64)
    ref_lp = np.asarray(ref_log_probs, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)

    adv = np.asarray(advantages, dtype=np.float64)
    if adv.ndim == 1:
        adv = adv[:, None]
    adv = np.broadcast_to(adv, lp.shape)

    seq_lens = np.sum(m, axis=1, keepdims=True)
    n_active_seqs = max(int(np.sum(seq_lens > 0.0)), 1)
    total_tokens = max(float(np.sum(m)), 1.0)

    if config.algorithm == "grpo":
        weights = m / (np.maximum(seq_lens, 1.0) * float(n_active_seqs))
    elif config.algorithm == "dr_grpo":
        weights = m / (float(max(config.max_len, 1)) * float(n_active_seqs))
    elif config.algorithm == "dapo":
        weights = m / total_tokens
    else:
        raise ValueError(f"Unknown algorithm: {config.algorithm!r}")

    log_ratio = np.clip(lp - old_lp, -20.0, 20.0)
    rho = np.exp(log_ratio)
    clipped_rho = np.clip(rho, 1.0 - config.clip_low, 1.0 + config.clip_high)

    surr1 = rho * adv
    surr2 = clipped_rho * adv
    # When surr1 <= surr2, min selects unclipped surr1; otherwise clipped surr2 (zero grad)
    use_unclipped = surr1 <= surr2

    pg_loss_tok = -np.minimum(surr1, surr2)
    d_pg_d_lp = np.where(use_unclipped, -rho * adv, 0.0)

    kl_tok, d_kl_d_lp = schulman_k3_kl(lp, ref_lp)

    total_tok_loss = pg_loss_tok + config.kl_coef * kl_tok
    d_loss_d_lp = weights * (d_pg_d_lp + config.kl_coef * d_kl_d_lp)

    if entropies is not None and config.entropy_coef != 0.0:
        ent = np.asarray(entropies, dtype=np.float64)
        total_loss = float(np.sum(weights * (total_tok_loss - config.entropy_coef * ent)))
        d_loss_d_ent: np.ndarray | None = -config.entropy_coef * weights
    else:
        total_loss = float(np.sum(weights * total_tok_loss))
        d_loss_d_ent = None

    clipped_mask = (~use_unclipped) & (m > 0.0)
    clip_fraction = float(np.sum(clipped_mask) / total_tokens)
    mean_kl = float(np.sum(kl_tok * m) / total_tokens)
    mean_pg_loss = float(np.sum(weights * pg_loss_tok))

    info = {
        "total_loss": total_loss,
        "pg_loss": mean_pg_loss,
        "mean_kl": mean_kl,
        "clip_fraction": clip_fraction,
    }
    return total_loss, d_loss_d_lp, d_loss_d_ent, info


@dataclass(slots=True)
class TrainingResult:
    """Complete output of an end-to-end GRPO / Dr. GRPO / DAPO training run."""

    config: GRPOConfig
    history: list[StepMetrics]
    val_exact_accuracy: float
    val_valid_rate: float
    hacking_report: RewardHackingReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "history": [m.to_dict() for m in self.history],
            "val_exact_accuracy": self.val_exact_accuracy,
            "val_valid_rate": self.val_valid_rate,
            "hacking_report": self.hacking_report.to_dict(),
        }


class GRPOTrainer:
    """End-to-end pure-NumPy GRPO / Dr. GRPO / DAPO trainer on CountdownEnv."""

    def __init__(
        self,
        env: CountdownEnv,
        policy: AutoregressivePolicy,
        config: GRPOConfig,
        detector: RewardHackingDetector | None = None,
    ) -> None:
        self.env = env
        self.policy = policy
        self.config = config
        self.ref_policy = policy.clone()
        self.optimizer = AdamOptimizer(
            policy=policy,
            lr=config.learning_rate,
            max_grad_norm=config.max_grad_norm,
        )
        self.detector = detector if detector is not None else RewardHackingDetector()
        self.rng = np.random.default_rng(config.seed)

    def evaluate_split(self, split: Literal["train", "val", "test"] = "val") -> tuple[float, float]:
        """Greedy evaluation on a dataset split returning (exact_accuracy, valid_rate)."""
        problems = self.env.get_split(split)
        if not problems:
            return 0.0, 0.0
        exact = 0
        valid = 0
        for prob in problems:
            rollout = self.policy.sample_rollout(
                problem=prob,
                max_len=self.config.max_len,
                greedy=True,
                rng=self.rng,
            )
            res = self.env.verify(prob, rollout.token_ids, reward_mode="verifiable")
            exact += int(res.exact_match)
            valid += int(res.valid)
        n = float(len(problems))
        return exact / n, valid / n

    def train(self) -> TrainingResult:
        """Run the full RLVR training loop and return diagnostics + validation score."""
        history: list[StepMetrics] = []
        train_problems = self.env.train_problems
        n_train = len(train_problems)

        for step in range(self.config.steps):
            chosen_idx = self.rng.integers(0, n_train, size=self.config.batch_prompts)
            batch_problems = [train_problems[int(i)] for i in chosen_idx]

            active_rollouts: list[Rollout] = []
            active_advantages: list[float] = []

            all_rewards: list[float] = []
            all_true_acc: list[float] = []
            all_proxy: list[float] = []
            all_lengths: list[int] = []
            all_entropies: list[float] = []
            zero_var_groups = 0
            active_groups = 0

            for prob in batch_problems:
                group = self.policy.sample_group(
                    problem=prob,
                    group_size=self.config.group_size,
                    max_len=self.config.max_len,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    rng=self.rng,
                )
                verifications = [
                    self.env.verify(prob, r.token_ids, reward_mode=self.config.reward_mode)
                    for r in group
                ]
                raw_rewards = np.array([v.reward for v in verifications], dtype=np.float64)
                lengths = np.array([r.length for r in group], dtype=np.float64)
                shaped_rewards = apply_overlong_shaping(
                    raw_rewards,
                    lengths,
                    max_len=self.config.max_len,
                    buffer=self.config.overlong_buffer,
                    penalty_coef=self.config.overlong_penalty_coef,
                )

                all_rewards.extend(float(x) for x in shaped_rewards)
                all_true_acc.extend(1.0 if v.exact_match else 0.0 for v in verifications)
                all_proxy.extend(float(v.proxy_reward) for v in verifications)
                all_lengths.extend(r.length for r in group)
                all_entropies.extend(e for r in group for e in r.entropies)

                is_zero_var = float(np.std(shaped_rewards)) < 1e-12
                if is_zero_var:
                    zero_var_groups += 1
                    if self.config.dynamic_sampling:
                        continue

                advs = compute_group_advantages(shaped_rewards, algorithm=self.config.algorithm)
                active_rollouts.extend(group)
                active_advantages.extend(float(a) for a in advs)
                active_groups += 1

            zero_var_frac = zero_var_groups / max(float(len(batch_problems)), 1.0)

            mean_kl = 0.0
            mean_entropy = 0.0
            clip_frac = 0.0
            grad_norm = 0.0

            if active_rollouts:
                b_size = len(active_rollouts)
                t_max = self.config.max_len
                old_lp_mat = np.zeros((b_size, t_max), dtype=np.float64)
                for b, r in enumerate(active_rollouts):
                    lim = min(r.length, t_max)
                    if lim > 0:
                        old_lp_mat[b, :lim] = r.old_log_probs[:lim]

                ref_lp_mat, _, _, _ = self.ref_policy.evaluate_rollouts(
                    active_rollouts, max_len=t_max
                )
                adv_arr = np.array(active_advantages, dtype=np.float64)

                epoch_kls: list[float] = []
                epoch_clips: list[float] = []
                epoch_ents: list[float] = []
                epoch_gnorms: list[float] = []

                for _ in range(self.config.ppo_epochs):
                    lp_mat, ent_mat, mask_mat, cache = self.policy.evaluate_rollouts(
                        active_rollouts, max_len=t_max
                    )
                    _, d_lp, d_ent, info = compute_grpo_loss_and_grads(
                        log_probs=lp_mat,
                        old_log_probs=old_lp_mat,
                        ref_log_probs=ref_lp_mat,
                        advantages=adv_arr,
                        mask=mask_mat,
                        config=self.config,
                        entropies=ent_mat,
                    )
                    grads = self.policy.backward_from_token_grads(cache, d_lp, d_ent)
                    gnorm = self.optimizer.step(grads)

                    tok_count = max(float(np.sum(mask_mat)), 1.0)
                    epoch_kls.append(info["mean_kl"])
                    epoch_clips.append(info["clip_fraction"])
                    epoch_ents.append(float(np.sum(ent_mat * mask_mat) / tok_count))
                    epoch_gnorms.append(gnorm)

                mean_kl = float(np.mean(epoch_kls))
                clip_frac = float(np.mean(epoch_clips))
                mean_entropy = float(np.mean(epoch_ents))
                grad_norm = float(np.mean(epoch_gnorms))
            else:
                # Even if all groups skipped (dynamic sampling), log policy entropy cleanly
                mean_entropy = float(np.mean(all_entropies)) if all_entropies else 0.0

            history.append(
                StepMetrics(
                    step=step,
                    mean_reward=float(np.mean(all_rewards)) if all_rewards else 0.0,
                    mean_true_accuracy=float(np.mean(all_true_acc)) if all_true_acc else 0.0,
                    mean_proxy_reward=float(np.mean(all_proxy)) if all_proxy else 0.0,
                    kl_drift=mean_kl,
                    policy_entropy=mean_entropy,
                    mean_response_len=float(np.mean(all_lengths)) if all_lengths else 0.0,
                    clip_fraction=clip_frac,
                    zero_var_group_fraction=zero_var_frac,
                    grad_norm=grad_norm,
                    active_groups=active_groups,
                )
            )

        val_acc, val_valid = self.evaluate_split("val")
        report = self.detector.analyze(history)
        return TrainingResult(
            config=self.config,
            history=history,
            val_exact_accuracy=val_acc,
            val_valid_rate=val_valid,
            hacking_report=report,
        )
