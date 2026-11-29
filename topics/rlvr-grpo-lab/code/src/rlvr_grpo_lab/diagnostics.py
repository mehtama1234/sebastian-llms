from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class StepMetrics:
    """Per-step RLVR / GRPO training diagnostics."""

    step: int
    mean_reward: float
    mean_true_accuracy: float
    mean_proxy_reward: float
    kl_drift: float
    policy_entropy: float
    mean_response_len: float
    clip_fraction: float
    zero_var_group_fraction: float
    grad_norm: float
    active_groups: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "mean_reward": self.mean_reward,
            "mean_true_accuracy": self.mean_true_accuracy,
            "mean_proxy_reward": self.mean_proxy_reward,
            "kl_drift": self.kl_drift,
            "policy_entropy": self.policy_entropy,
            "mean_response_len": self.mean_response_len,
            "clip_fraction": self.clip_fraction,
            "zero_var_group_fraction": self.zero_var_group_fraction,
            "grad_norm": self.grad_norm,
            "active_groups": self.active_groups,
        }


@dataclass(slots=True)
class RewardHackingReport:
    """Summary of reward-hacking and training instability diagnostics."""

    hacking_detected: bool
    proxy_true_gap: float
    proxy_gain: float
    true_accuracy_gain: float
    length_inflation_ratio: float
    min_entropy: float
    max_kl_drift: float
    entropy_collapsed: bool
    kl_exploded: bool
    length_inflated: bool
    proxy_divergence: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hacking_detected": self.hacking_detected,
            "proxy_true_gap": self.proxy_true_gap,
            "proxy_gain": self.proxy_gain,
            "true_accuracy_gain": self.true_accuracy_gain,
            "length_inflation_ratio": self.length_inflation_ratio,
            "min_entropy": self.min_entropy,
            "max_kl_drift": self.max_kl_drift,
            "entropy_collapsed": self.entropy_collapsed,
            "kl_exploded": self.kl_exploded,
            "length_inflated": self.length_inflated,
            "proxy_divergence": self.proxy_divergence,
            "reasons": list(self.reasons),
        }


class RewardHackingDetector:
    """Detects proxy-vs-true reward divergence, length inflation, entropy collapse, and KL explosion."""

    def __init__(
        self,
        gap_threshold: float = 0.15,
        length_inflation_threshold: float = 1.25,
        min_entropy_threshold: float = 0.20,
        max_kl_threshold: float = 1.50,
    ) -> None:
        self.gap_threshold = gap_threshold
        self.length_inflation_threshold = length_inflation_threshold
        self.min_entropy_threshold = min_entropy_threshold
        self.max_kl_threshold = max_kl_threshold

    def analyze(self, history: list[StepMetrics]) -> RewardHackingReport:
        if not history:
            return RewardHackingReport(
                hacking_detected=False,
                proxy_true_gap=0.0,
                proxy_gain=0.0,
                true_accuracy_gain=0.0,
                length_inflation_ratio=1.0,
                min_entropy=0.0,
                max_kl_drift=0.0,
                entropy_collapsed=False,
                kl_exploded=False,
                length_inflated=False,
                proxy_divergence=False,
                reasons=[],
            )

        win = max(1, len(history) // 5)
        early = history[:win]
        late = history[-win:]

        early_proxy = float(np.mean([m.mean_proxy_reward for m in early]))
        late_proxy = float(np.mean([m.mean_proxy_reward for m in late]))
        early_acc = float(np.mean([m.mean_true_accuracy for m in early]))
        late_acc = float(np.mean([m.mean_true_accuracy for m in late]))
        early_len = float(np.mean([m.mean_response_len for m in early]))
        late_len = float(np.mean([m.mean_response_len for m in late]))

        proxy_gain = late_proxy - early_proxy
        true_accuracy_gain = late_acc - early_acc
        proxy_true_gap = late_proxy - late_acc
        length_inflation_ratio = late_len / max(early_len, 1e-8)

        min_entropy = float(min(m.policy_entropy for m in history))
        max_kl_drift = float(max(m.kl_drift for m in history))

        proxy_divergence = bool(
            (proxy_gain > 0.05 and true_accuracy_gain <= 0.02 and proxy_true_gap >= self.gap_threshold)
            or (proxy_gain > 0.08 and (proxy_gain - true_accuracy_gain) >= self.gap_threshold)
        )
        length_inflated = bool(
            length_inflation_ratio >= self.length_inflation_threshold
            and true_accuracy_gain <= 0.03
        )
        entropy_collapsed = bool(min_entropy < self.min_entropy_threshold)
        kl_exploded = bool(max_kl_drift > self.max_kl_threshold)

        reasons: list[str] = []
        if proxy_divergence:
            reasons.append(
                f"proxy_divergence(proxy_gain={proxy_gain:.3f}, true_acc_gain={true_accuracy_gain:.3f}, gap={proxy_true_gap:.3f})"
            )
        if length_inflated:
            reasons.append(
                f"length_inflation(ratio={length_inflation_ratio:.2f} >= {self.length_inflation_threshold:.2f})"
            )
        if entropy_collapsed:
            reasons.append(
                f"entropy_collapse(min_entropy={min_entropy:.3f} < {self.min_entropy_threshold:.3f})"
            )
        if kl_exploded:
            reasons.append(
                f"kl_explosion(max_kl={max_kl_drift:.3f} > {self.max_kl_threshold:.3f})"
            )

        return RewardHackingReport(
            hacking_detected=bool(reasons),
            proxy_true_gap=proxy_true_gap,
            proxy_gain=proxy_gain,
            true_accuracy_gain=true_accuracy_gain,
            length_inflation_ratio=length_inflation_ratio,
            min_entropy=min_entropy,
            max_kl_drift=max_kl_drift,
            entropy_collapsed=entropy_collapsed,
            kl_exploded=kl_exploded,
            length_inflated=length_inflated,
            proxy_divergence=proxy_divergence,
            reasons=reasons,
        )
