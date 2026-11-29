from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rlvr_grpo_lab.env import CountdownEnv, CountdownProblem, CountdownVocab, evaluate_rpn
from rlvr_grpo_lab.policy import AutoregressivePolicy, Rollout


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def extract_candidate_features(
    problem: CountdownProblem,
    rollout: Rollout,
    vocab: CountdownVocab,
) -> np.ndarray:
    """Extract observable, non-oracle candidate features for verifier scoring.

    INVARIANT (Zero Oracle Leakage):
    This function NEVER reads `problem.target` and NEVER compares `parsed_value`
    against `problem.target`. Changing `problem.target` leaves the returned
    feature vector bit-for-bit identical.
    """
    valid, value, _error, stats = evaluate_rpn(problem.numbers, rollout.token_ids, vocab)
    n_tokens = int(stats["n_tokens"])
    n_operands_used = int(stats["n_operands_used"])
    n_ops_used = int(stats["n_ops_used"])
    has_eos = 1.0 if stats["has_eos"] else 0.0

    lp_arr = np.asarray(rollout.old_log_probs, dtype=np.float64)
    ent_arr = np.asarray(rollout.entropies, dtype=np.float64)
    mean_lp = float(np.mean(lp_arr)) if lp_arr.size > 0 else -5.0
    min_lp = float(np.min(lp_arr)) if lp_arr.size > 0 else -5.0
    mean_ent = float(np.mean(ent_arr)) if ent_arr.size > 0 else 2.0

    seq_len = max(len(rollout.token_ids), 1)
    repetition_ratio = 1.0 - (len(set(rollout.token_ids)) / float(seq_len))
    val_mag = float(np.log1p(abs(value)) / 10.0) if (valid and value is not None) else 0.0

    return np.array(
        [
            1.0 if valid else 0.0,
            has_eos,
            n_operands_used / max(float(len(problem.numbers)), 1.0),
            n_ops_used / max(float(n_tokens), 1.0),
            n_tokens / 8.0,
            mean_lp,
            min_lp,
            mean_ent,
            repetition_ratio,
            val_mag,
        ],
        dtype=np.float64,
    )


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            in_bin = (p >= lo) & (p <= hi)
        else:
            in_bin = (p >= lo) & (p < hi)
        count = int(np.sum(in_bin))
        if count == 0:
            continue
        bin_conf = float(np.mean(p[in_bin]))
        bin_acc = float(np.mean(y[in_bin]))
        ece += (count / n) * abs(bin_conf - bin_acc)
    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute Brier score: mean squared error between predicted probabilities and binary labels."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


@dataclass(slots=True)
class CalibrationReport:
    """Calibration metrics for a fitted CalibratedVerifier."""

    ece: float
    brier_score: float
    mean_confidence: float
    empirical_accuracy: float
    temperature: float
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ece": self.ece,
            "brier_score": self.brier_score,
            "mean_confidence": self.mean_confidence,
            "empirical_accuracy": self.empirical_accuracy,
            "temperature": self.temperature,
            "n_samples": self.n_samples,
        }


class CalibratedVerifier:
    """Pure-NumPy L2-regularized logistic verifier with post-hoc temperature scaling."""

    def __init__(self, l2_reg: float = 0.05, lr: float = 0.15, n_iters: int = 300) -> None:
        self.l2_reg = l2_reg
        self.lr = lr
        self.n_iters = n_iters
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.temperature: float = 1.0

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        assert self.feat_mean is not None and self.feat_std is not None
        return (x - self.feat_mean) / self.feat_std

    def _raw_logits(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("CalibratedVerifier must be fitted before scoring.")
        xs = self._standardize(x)
        return xs @ self.weights + self.bias

    def fit(self, x: np.ndarray, y: np.ndarray) -> CalibrationReport:
        """Fit logistic weights and post-hoc temperature scaling on validation features/labels."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n, d = x_arr.shape

        self.feat_mean = np.mean(x_arr, axis=0)
        std = np.std(x_arr, axis=0)
        self.feat_std = np.where(std < 1e-6, 1.0, std)
        xs = self._standardize(x_arr)

        # Split 75/25 into weight-fit and temperature-calibration folds when enough samples exist
        if n >= 16:
            split = int(0.75 * n)
            x_fit, y_fit = xs[:split], y_arr[:split]
            x_cal, y_cal = xs[split:], y_arr[split:]
        else:
            x_fit, y_fit = xs, y_arr
            x_cal, y_cal = xs, y_arr

        w = np.zeros(d, dtype=np.float64)
        b = float(np.log((np.mean(y_fit) + 1e-3) / (1.0 - np.mean(y_fit) + 1e-3)))

        nf = max(float(x_fit.shape[0]), 1.0)
        for _ in range(self.n_iters):
            logits = x_fit @ w + b
            preds = _sigmoid(logits)
            err = preds - y_fit
            grad_w = (x_fit.T @ err) / nf + self.l2_reg * w
            grad_b = float(np.mean(err))
            w -= self.lr * grad_w
            b -= self.lr * grad_b

        self.weights = w
        self.bias = b

        # Post-hoc temperature scaling minimizing NLL on calibration fold
        cal_logits = x_cal @ w + b
        best_t = 1.0
        best_nll = float("inf")
        for cand_t in np.geomspace(0.25, 4.0, 41):
            p = np.clip(_sigmoid(cal_logits / float(cand_t)), 1e-7, 1.0 - 1e-7)
            nll = float(-np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log(1.0 - p)))
            if nll < best_nll:
                best_nll = nll
                best_t = float(cand_t)
        self.temperature = best_t

        return self.calibration_metrics(x_arr, y_arr)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        logits = self._raw_logits(x_arr) / max(self.temperature, 1e-6)
        return _sigmoid(logits)

    def score_rollout(
        self,
        problem: CountdownProblem,
        rollout: Rollout,
        vocab: CountdownVocab,
    ) -> float:
        feat = extract_candidate_features(problem, rollout, vocab)
        return float(self.predict_proba(feat)[0])

    def calibration_metrics(self, x: np.ndarray, y: np.ndarray) -> CalibrationReport:
        probs = self.predict_proba(x)
        labels = np.asarray(y, dtype=np.float64)
        return CalibrationReport(
            ece=compute_ece(probs, labels),
            brier_score=compute_brier_score(probs, labels),
            mean_confidence=float(np.mean(probs)) if probs.size else 0.0,
            empirical_accuracy=float(np.mean(labels)) if labels.size else 0.0,
            temperature=self.temperature,
            n_samples=int(labels.size),
        )


def fit_verifier_on_validation(
    env: CountdownEnv,
    policy: AutoregressivePolicy,
    samples_per_problem: int = 8,
    max_len: int = 8,
    temperature: float = 0.9,
    seed: int = 101,
) -> tuple[CalibratedVerifier, CalibrationReport]:
    """Sample rollouts ONLY on `env.val_problems` and fit a CalibratedVerifier."""
    rng = np.random.default_rng(seed)
    feats: list[np.ndarray] = []
    labels: list[float] = []
    for prob in env.val_problems:
        group = policy.sample_group(
            problem=prob,
            group_size=samples_per_problem,
            max_len=max_len,
            temperature=temperature,
            rng=rng,
        )
        for r in group:
            feats.append(extract_candidate_features(prob, r, env.vocab))
            res = env.verify(prob, r.token_ids, reward_mode="verifiable")
            labels.append(1.0 if res.exact_match else 0.0)

    x_val = np.stack(feats, axis=0)
    y_val = np.array(labels, dtype=np.float64)
    verifier = CalibratedVerifier()
    report = verifier.fit(x_val, y_val)
    return verifier, report


@dataclass(slots=True)
class MetaAuditResult:
    """Output of MetaVerifier auditing a CalibratedVerifier score."""

    raw_prob: float
    audited_prob: float
    flagged: bool
    audit_reasons: list[str]
    recommend_more_rollouts: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_prob": self.raw_prob,
            "audited_prob": self.audited_prob,
            "flagged": self.flagged,
            "audit_reasons": list(self.audit_reasons),
            "recommend_more_rollouts": self.recommend_more_rollouts,
        }


class MetaVerifier:
    """Audits CalibratedVerifier predictions for structural inconsistency or overconfidence.

    INVARIANT (Zero Oracle Leakage):
    Never reads `problem.target`. Audits solely on syntax/execution validity,
    RPN structural integrity, policy entropy, and self-consistency consensus.
    """

    def __init__(
        self,
        invalid_overconf_threshold: float = 0.30,
        high_entropy_threshold: float = 1.65,
        min_consensus_threshold: float = 0.25,
    ) -> None:
        self.invalid_overconf_threshold = invalid_overconf_threshold
        self.high_entropy_threshold = high_entropy_threshold
        self.min_consensus_threshold = min_consensus_threshold

    def audit(
        self,
        problem: CountdownProblem,
        rollout: Rollout,
        vocab: CountdownVocab,
        verifier_prob: float,
        consensus_fraction: float = 1.0,
        group_size: int = 1,
    ) -> MetaAuditResult:
        valid, _value, error, _stats = evaluate_rpn(problem.numbers, rollout.token_ids, vocab)
        mean_entropy = float(np.mean(rollout.entropies)) if rollout.entropies else 2.0

        reasons: list[str] = []
        adjusted = float(verifier_prob)

        if not valid:
            if verifier_prob >= self.invalid_overconf_threshold:
                reasons.append(f"overconfident_invalid_syntax(p={verifier_prob:.2f}, err={error})")
            else:
                reasons.append(f"invalid_syntax(err={error})")
            adjusted *= 0.10

        if error in ("duplicate_operand", "stack_underflow", "division_by_zero"):
            reasons.append(f"structural_rpn_error:{error}")
            adjusted *= 0.50

        if mean_entropy > self.high_entropy_threshold and verifier_prob > 0.55:
            reasons.append(f"high_entropy_overconfidence(H={mean_entropy:.2f})")
            adjusted *= 0.70

        if (
            group_size >= 4
            and consensus_fraction < self.min_consensus_threshold
            and verifier_prob > 0.60
        ):
            reasons.append(f"consensus_disagreement(consensus={consensus_fraction:.2f})")
            adjusted *= 0.75

        flagged = bool(reasons)
        recommend_more = flagged or (adjusted < 0.55)
        return MetaAuditResult(
            raw_prob=float(verifier_prob),
            audited_prob=float(np.clip(adjusted, 0.0, 1.0)),
            flagged=flagged,
            audit_reasons=reasons,
            recommend_more_rollouts=recommend_more,
        )


@dataclass(slots=True)
class TTSRunResult:
    """Aggregate metrics for a test-time scaling strategy evaluated on held-out problems."""

    strategy: str
    budget_label: str
    exact_accuracy: float
    valid_rate: float
    mean_rollouts: float
    mean_tokens: float
    n_problems: int
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "budget_label": self.budget_label,
            "exact_accuracy": self.exact_accuracy,
            "valid_rate": self.valid_rate,
            "mean_rollouts": self.mean_rollouts,
            "mean_tokens": self.mean_tokens,
            "n_problems": self.n_problems,
            "extra": dict(self.extra),
        }


def _consensus_fractions(
    problem: CountdownProblem,
    rollouts: list[Rollout],
    vocab: CountdownVocab,
) -> list[float]:
    parsed_vals: list[int | None] = []
    for r in rollouts:
        valid, val, _, _ = evaluate_rpn(problem.numbers, r.token_ids, vocab)
        parsed_vals.append(val if valid else None)
    counts = Counter(v for v in parsed_vals if v is not None)
    n = max(len(rollouts), 1)
    return [(counts[v] / float(n)) if v is not None else 0.0 for v in parsed_vals]


def greedy_decode(
    policy: AutoregressivePolicy,
    env: CountdownEnv,
    problems: list[CountdownProblem],
    max_len: int = 8,
) -> TTSRunResult:
    """Single deterministic greedy rollout (N=1 baseline)."""
    exact = 0
    valid = 0
    total_tokens = 0
    for prob in problems:
        r = policy.sample_rollout(prob, max_len=max_len, greedy=True)
        total_tokens += r.length
        res = env.verify(prob, r.token_ids, reward_mode="verifiable")
        exact += int(res.exact_match)
        valid += int(res.valid)
    n = max(len(problems), 1)
    return TTSRunResult(
        strategy="greedy",
        budget_label="N=1",
        exact_accuracy=exact / float(n),
        valid_rate=valid / float(n),
        mean_rollouts=1.0,
        mean_tokens=total_tokens / float(n),
        n_problems=len(problems),
    )


def majority_vote(
    policy: AutoregressivePolicy,
    env: CountdownEnv,
    problems: list[CountdownProblem],
    n_samples: int,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_len: int = 8,
    seed: int = 7,
) -> TTSRunResult:
    """Best-of-N self-consistency grouping by canonical parsed integer value."""
    rng = np.random.default_rng(seed)
    exact = 0
    valid = 0
    total_tokens = 0

    for prob in problems:
        group = policy.sample_group(
            prob,
            group_size=n_samples,
            max_len=max_len,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )
        total_tokens += sum(r.length for r in group)

        # Group valid candidates by their canonical integer output value
        val_to_rollouts: dict[int, list[Rollout]] = {}
        for r in group:
            is_val, val, _, _ = evaluate_rpn(prob.numbers, r.token_ids, env.vocab)
            if is_val and val is not None:
                val_to_rollouts.setdefault(val, []).append(r)

        if val_to_rollouts:
            # Plurality vote, tie-break by mean log-prob
            best_val = max(
                val_to_rollouts.keys(),
                key=lambda v: (
                    len(val_to_rollouts[v]),
                    float(np.mean([sum(x.old_log_probs) for x in val_to_rollouts[v]])),
                ),
            )
            chosen = val_to_rollouts[best_val][0]
        else:
            chosen = group[0]

        res = env.verify(prob, chosen.token_ids, reward_mode="verifiable")
        exact += int(res.exact_match)
        valid += int(res.valid)

    n = max(len(problems), 1)
    return TTSRunResult(
        strategy="majority_vote",
        budget_label=f"N={n_samples}",
        exact_accuracy=exact / float(n),
        valid_rate=valid / float(n),
        mean_rollouts=float(n_samples),
        mean_tokens=total_tokens / float(n),
        n_problems=len(problems),
    )


def verifier_best_of_n(
    policy: AutoregressivePolicy,
    env: CountdownEnv,
    problems: list[CountdownProblem],
    verifier: CalibratedVerifier,
    n_samples: int,
    require_valid: bool = True,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_len: int = 8,
    seed: int = 11,
) -> TTSRunResult:
    """Best-of-N selection using CalibratedVerifier (and optional non-oracle syntax validity filter)."""
    rng = np.random.default_rng(seed)
    exact = 0
    valid = 0
    total_tokens = 0

    for prob in problems:
        group = policy.sample_group(
            prob,
            group_size=n_samples,
            max_len=max_len,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )
        total_tokens += sum(r.length for r in group)

        scored: list[tuple[float, bool, Rollout]] = []
        for r in group:
            is_val, _, _, _ = evaluate_rpn(prob.numbers, r.token_ids, env.vocab)
            score = verifier.score_rollout(prob, r, env.vocab)
            scored.append((score, is_val, r))

        valid_pool = [item for item in scored if item[1]]
        pool = valid_pool if (require_valid and valid_pool) else scored
        chosen = max(pool, key=lambda item: item[0])[2]

        res = env.verify(prob, chosen.token_ids, reward_mode="verifiable")
        exact += int(res.exact_match)
        valid += int(res.valid)

    n = max(len(problems), 1)
    return TTSRunResult(
        strategy="verifier_best_of_n",
        budget_label=f"N={n_samples}",
        exact_accuracy=exact / float(n),
        valid_rate=valid / float(n),
        mean_rollouts=float(n_samples),
        mean_tokens=total_tokens / float(n),
        n_problems=len(problems),
    )


def meta_verifier_guided(
    policy: AutoregressivePolicy,
    env: CountdownEnv,
    problems: list[CountdownProblem],
    verifier: CalibratedVerifier,
    meta_verifier: MetaVerifier,
    n_samples: int,
    extra_rollouts_on_flag: int = 4,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_len: int = 8,
    seed: int = 19,
) -> TTSRunResult:
    """Meta-verifier audited Best-of-N with adaptive resampling when top candidate is flagged."""
    rng = np.random.default_rng(seed)
    exact = 0
    valid = 0
    total_tokens = 0
    total_rollouts = 0
    flagged_count = 0

    for prob in problems:
        group = policy.sample_group(
            prob,
            group_size=n_samples,
            max_len=max_len,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )

        def _audit_group(candidates: list[Rollout]) -> tuple[Rollout, MetaAuditResult]:
            cons = _consensus_fractions(prob, candidates, env.vocab)
            best_r = candidates[0]
            best_audit: MetaAuditResult | None = None
            for cand, cf in zip(candidates, cons):
                raw_p = verifier.score_rollout(prob, cand, env.vocab)
                audit = meta_verifier.audit(
                    problem=prob,
                    rollout=cand,
                    vocab=env.vocab,
                    verifier_prob=raw_p,
                    consensus_fraction=cf,
                    group_size=len(candidates),
                )
                if best_audit is None or audit.audited_prob > best_audit.audited_prob:
                    best_audit = audit
                    best_r = cand
            assert best_audit is not None
            return best_r, best_audit

        chosen, top_audit = _audit_group(group)
        if top_audit.recommend_more_rollouts and extra_rollouts_on_flag > 0:
            flagged_count += 1
            extra = policy.sample_group(
                prob,
                group_size=extra_rollouts_on_flag,
                max_len=max_len,
                temperature=min(temperature + 0.15, 1.3),
                top_p=top_p,
                rng=rng,
            )
            group.extend(extra)
            chosen, top_audit = _audit_group(group)

        total_rollouts += len(group)
        total_tokens += sum(r.length for r in group)
        res = env.verify(prob, chosen.token_ids, reward_mode="verifiable")
        exact += int(res.exact_match)
        valid += int(res.valid)

    n = max(len(problems), 1)
    return TTSRunResult(
        strategy="meta_verifier_guided",
        budget_label=f"N={n_samples}+adaptive",
        exact_accuracy=exact / float(n),
        valid_rate=valid / float(n),
        mean_rollouts=total_rollouts / float(n),
        mean_tokens=total_tokens / float(n),
        n_problems=len(problems),
        extra={"resample_trigger_rate": flagged_count / float(n)},
    )


def budget_forcing_refine(
    policy: AutoregressivePolicy,
    env: CountdownEnv,
    problems: list[CountdownProblem],
    verifier: CalibratedVerifier,
    meta_verifier: MetaVerifier,
    token_budget: int = 40,
    max_rounds: int = 4,
    rollouts_per_round: int = 2,
    confidence_threshold: float = 0.72,
    base_temperature: float = 0.85,
    max_len: int = 8,
    seed: int = 29,
) -> TTSRunResult:
    """Budget-forcing iterative self-refinement guided by non-oracle verifier/meta-verifier critique."""
    rng = np.random.default_rng(seed)
    exact = 0
    valid = 0
    total_tokens = 0
    total_rollouts = 0
    total_rounds = 0

    for prob in problems:
        candidates: list[Rollout] = []
        spent_tokens = 0
        curr_temp = base_temperature
        best_rollout: Rollout | None = None
        best_score = -1.0
        rounds_used = 0

        for _round_idx in range(max_rounds):
            if spent_tokens >= token_budget and candidates:
                break
            rounds_used += 1
            batch = policy.sample_group(
                prob,
                group_size=rollouts_per_round,
                max_len=max_len,
                temperature=curr_temp,
                top_p=0.95,
                rng=rng,
            )
            candidates.extend(batch)
            spent_tokens += sum(r.length for r in batch)

            cons = _consensus_fractions(prob, candidates, env.vocab)
            round_best_audit: MetaAuditResult | None = None
            for cand, cf in zip(candidates, cons):
                raw_p = verifier.score_rollout(prob, cand, env.vocab)
                audit = meta_verifier.audit(
                    problem=prob,
                    rollout=cand,
                    vocab=env.vocab,
                    verifier_prob=raw_p,
                    consensus_fraction=cf,
                    group_size=len(candidates),
                )
                if audit.audited_prob > best_score:
                    best_score = audit.audited_prob
                    best_rollout = cand
                    round_best_audit = audit

            if (
                round_best_audit is not None
                and not round_best_audit.flagged
                and best_score >= confidence_threshold
            ):
                break

            # Structured non-oracle critique adjusts exploration temperature for next round
            if round_best_audit is not None and any(
                "invalid_syntax" in r or "structural_rpn_error" in r
                for r in round_best_audit.audit_reasons
            ):
                curr_temp = min(curr_temp + 0.15, 1.35)
            else:
                curr_temp = max(curr_temp - 0.10, 0.45)

        assert best_rollout is not None
        total_rollouts += len(candidates)
        total_tokens += spent_tokens
        total_rounds += rounds_used
        res = env.verify(prob, best_rollout.token_ids, reward_mode="verifiable")
        exact += int(res.exact_match)
        valid += int(res.valid)

    n = max(len(problems), 1)
    return TTSRunResult(
        strategy="budget_forcing_refine",
        budget_label=f"B={token_budget}tok/R={max_rounds}",
        exact_accuracy=exact / float(n),
        valid_rate=valid / float(n),
        mean_rollouts=total_rollouts / float(n),
        mean_tokens=total_tokens / float(n),
        n_problems=len(problems),
        extra={"mean_rounds": total_rounds / float(n), "token_budget": token_budget},
    )
