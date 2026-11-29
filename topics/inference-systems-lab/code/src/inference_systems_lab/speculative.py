"""Exact lossless Speculative Decoding & Multi-Token Prediction (MTP) lab.

Implements:
- Exact Leviathan et al. (2023) / DeepSeek-V3 MTP draft-verify rejection sampling
  with residual distribution p'_res(x) = max(0, p(x) - q(x)) / sum(max(0, p - q)).
- Exact analytical marginal verification P_spec(x) == p(x) (including disjoint/partial
  supports where q(x) = 0 and p(x) > 0).
- MarkovLanguageModel (target & autoregressive draft) and MTPDraftModel (DeepSeek-V3
  position-dependent multi-head drafts sharing backbone features with low cost ratio c).
- Analytical expected tokens/step, wall-clock speedup, and optimal speculation depth K*.
- Pure-Python/NumPy exact chi-squared goodness-of-fit test (via regularized upper
  incomplete gamma Q(a, x), zero scipy dependency) and multi-step Monte Carlo
  distribution equivalence verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np


def _validate_distribution(dist: np.ndarray, name: str = "dist") -> np.ndarray:
    arr = np.asarray(dist, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {arr.shape}")
    if np.any(arr < -1e-12):
        raise ValueError(f"{name} contains negative probabilities: min={arr.min()}")
    total = float(arr.sum())
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"{name} must sum to 1.0, got {total}")
    arr = np.maximum(arr, 0.0)
    return arr / float(arr.sum())


def residual_distribution(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute exact Leviathan residual distribution p'_res(x) = max(0, p(x) - q(x)) / Z."""
    p_arr = _validate_distribution(p, "p")
    q_arr = _validate_distribution(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: p={p_arr.shape}, q={q_arr.shape}")
    diff = np.maximum(0.0, p_arr - q_arr)
    total = float(diff.sum())
    if total <= 1e-15:
        return p_arr.copy()
    return diff / total


def theoretical_acceptance_rate(p: np.ndarray, q: np.ndarray) -> float:
    """Exact single-step acceptance rate beta = sum_x min(p(x), q(x)) = 1 - TV(p, q)."""
    p_arr = _validate_distribution(p, "p")
    q_arr = _validate_distribution(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: p={p_arr.shape}, q={q_arr.shape}")
    return float(np.minimum(p_arr, q_arr).sum())


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance TV(p, q) = 0.5 * sum_x |p(x) - q(x)|."""
    p_arr = _validate_distribution(p, "p")
    q_arr = _validate_distribution(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: p={p_arr.shape}, q={q_arr.shape}")
    return 0.5 * float(np.abs(p_arr - q_arr).sum())


def exact_speculative_marginal(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute exact analytical single-step marginal output distribution P_spec(x).

    P_spec(x) = q(x) * min(1, p(x) / q(x)) + (1 - beta) * p'_res(x)
              = min(p(x), q(x)) + max(0, p(x) - q(x)) = p(x).
    """
    p_arr = _validate_distribution(p, "p")
    q_arr = _validate_distribution(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: p={p_arr.shape}, q={q_arr.shape}")
    need_ratio = (q_arr > 0.0) & (p_arr < q_arr)
    safe_q = np.where(need_ratio, q_arr, 1.0)
    accept_prob = np.where(q_arr > 0.0, np.where(p_arr >= q_arr, 1.0, p_arr / safe_q), 0.0)
    accepted_mass = q_arr * accept_prob
    reject_prob = max(0.0, 1.0 - float(accepted_mass.sum()))
    res = residual_distribution(p_arr, q_arr)
    return accepted_mass + reject_prob * res


# ---------------------------------------------------------------------------
# Language Models (Target, Standard Draft, and DeepSeek-V3 MTP Multi-Head Draft)
# ---------------------------------------------------------------------------


class MarkovLanguageModel:
    """Order-1 Markov language model over a finite vocabulary."""

    def __init__(
        self,
        transition_matrix: np.ndarray,
        init_probs: np.ndarray | None = None,
    ) -> None:
        mat = np.asarray(transition_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
            raise ValueError(f"transition_matrix must be square non-empty, got {mat.shape}")
        self.vocab_size: int = int(mat.shape[0])
        self.transition_matrix: np.ndarray = np.vstack(
            [_validate_distribution(mat[i], f"row_{i}") for i in range(self.vocab_size)]
        )
        if init_probs is None:
            self.init_probs = np.full(self.vocab_size, 1.0 / self.vocab_size, dtype=np.float64)
        else:
            self.init_probs = _validate_distribution(init_probs, "init_probs")
            if self.init_probs.shape != (self.vocab_size,):
                raise ValueError("init_probs length must match vocab_size")

    def next_distribution(self, context: Sequence[int], head_index: int = 0) -> np.ndarray:
        """Return next-token probability distribution given token context."""
        _ = head_index
        if not context:
            return self.init_probs.copy()
        last_tok = int(context[-1])
        if not (0 <= last_tok < self.vocab_size):
            raise ValueError(f"Token {last_tok} out of range [0, {self.vocab_size})")
        return self.transition_matrix[last_tok].copy()

    def sample_sequence(
        self,
        length: int,
        prefix: Sequence[int],
        rng: np.random.Generator,
    ) -> list[int]:
        """Autoregressively sample `length` tokens from the model."""
        ctx = list(prefix)
        out: list[int] = []
        for _ in range(length):
            probs = self.next_distribution(ctx)
            tok = int(rng.choice(self.vocab_size, p=probs))
            ctx.append(tok)
            out.append(tok)
        return out

    def exact_sequence_distribution(
        self,
        prefix: Sequence[int],
        length: int,
    ) -> dict[tuple[int, ...], float]:
        """Compute exact probability of every length-L continuation from prefix."""
        if length <= 0:
            return {(): 1.0}
        dist: dict[tuple[int, ...], float] = {(): 1.0}
        base = tuple(prefix)
        for _ in range(length):
            next_dist: dict[tuple[int, ...], float] = {}
            for seq, prob in dist.items():
                if prob <= 0.0:
                    continue
                p_next = self.next_distribution(base + seq)
                for tok in range(self.vocab_size):
                    pt = float(p_next[tok])
                    if pt > 0.0:
                        next_dist[seq + (tok,)] = prob * pt
            dist = next_dist
        return dist


class MTPDraftModel:
    """DeepSeek-V3 style Multi-Token Prediction draft model with K position-dependent heads."""

    def __init__(
        self,
        head_transitions: Sequence[np.ndarray],
        init_probs: np.ndarray | None = None,
    ) -> None:
        if not head_transitions:
            raise ValueError("head_transitions must be non-empty")
        self.heads: list[MarkovLanguageModel] = [
            MarkovLanguageModel(mat, init_probs=init_probs) for mat in head_transitions
        ]
        self.vocab_size: int = self.heads[0].vocab_size
        for h in self.heads[1:]:
            if h.vocab_size != self.vocab_size:
                raise ValueError("All MTP heads must share the same vocab_size")

    @property
    def num_heads(self) -> int:
        return len(self.heads)

    def next_distribution(self, context: Sequence[int], head_index: int = 0) -> np.ndarray:
        idx = min(head_index, len(self.heads) - 1)
        return self.heads[idx].next_distribution(context)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def make_target_and_draft_models(
    vocab_size: int = 8,
    quality: float = 0.8,
    seed: int = 42,
) -> tuple[MarkovLanguageModel, MarkovLanguageModel]:
    """Construct a target Markov model and a draft model with controlled alignment `quality` in [0, 1]."""
    if not (0.0 <= quality <= 1.0):
        raise ValueError(f"quality must be in [0, 1], got {quality}")
    rng = np.random.default_rng(seed)
    target_logits = rng.normal(0.0, 1.5, size=(vocab_size, vocab_size))
    target_mat = _softmax(target_logits)

    noise_logits = rng.normal(0.0, 1.5, size=(vocab_size, vocab_size))
    noise_mat = _softmax(noise_logits)
    draft_mat = quality * target_mat + (1.0 - quality) * noise_mat
    draft_mat = draft_mat / draft_mat.sum(axis=-1, keepdims=True)

    init_probs = _softmax(rng.normal(0.0, 1.0, size=(vocab_size,)))
    return MarkovLanguageModel(target_mat, init_probs), MarkovLanguageModel(draft_mat, init_probs)


def make_mtp_draft_model(
    target: MarkovLanguageModel,
    num_heads: int = 4,
    base_quality: float = 0.88,
    quality_decay: float = 0.06,
    seed: int = 123,
) -> MTPDraftModel:
    """Build a DeepSeek-V3 style MTP draft model whose heads decay slightly with lookahead depth."""
    rng = np.random.default_rng(seed)
    v = target.vocab_size
    head_mats: list[np.ndarray] = []
    for k in range(num_heads):
        q_k = max(0.1, min(1.0, base_quality - k * quality_decay))
        noise = _softmax(rng.normal(0.0, 1.5, size=(v, v)))
        mat = q_k * target.transition_matrix + (1.0 - q_k) * noise
        mat = mat / mat.sum(axis=-1, keepdims=True)
        head_mats.append(mat)
    return MTPDraftModel(head_mats, init_probs=target.init_probs)


# ---------------------------------------------------------------------------
# Exact Lossless Speculative Decoding Step & Multi-Token Decoder
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SpeculativeStepResult:
    """Result of one draft-verify speculative decoding step."""

    emitted_tokens: list[int]
    draft_tokens: list[int]
    num_accepted: int
    all_accepted: bool
    draft_steps: int
    target_forward_passes: int = 1

    @property
    def num_verified(self) -> int:
        """Number of draft positions actually evaluated by the acceptance test."""
        return min(self.num_accepted + 1, self.draft_steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "emitted_tokens": list(self.emitted_tokens),
            "draft_tokens": list(self.draft_tokens),
            "num_accepted": self.num_accepted,
            "num_verified": self.num_verified,
            "all_accepted": self.all_accepted,
            "draft_steps": self.draft_steps,
            "target_forward_passes": self.target_forward_passes,
        }


def speculative_step(
    target_dist_fn: Callable[[Sequence[int]], np.ndarray],
    draft_dist_fn: Callable[[Sequence[int], int], np.ndarray],
    prefix: Sequence[int],
    k: int,
    rng: np.random.Generator,
) -> SpeculativeStepResult:
    """Execute one exact Leviathan et al. (2023) / DeepSeek-V3 MTP draft-verify step.

    1. Draft k tokens sequentially from q_i(· | prefix + draft[:i]).
    2. Verify all k positions + 1 bonus position in one target pass: p_0, ..., p_k.
    3. Accept draft[i] with prob min(1, p_i[x_i] / q_i[x_i]); on first rejection,
       draw a corrected token from residual_distribution(p_i, q_i) and stop.
    4. If all k tokens are accepted, draw a bonus token from p_k (yielding k + 1 tokens).
    """
    if k <= 0:
        raise ValueError(f"Speculation depth k must be >= 1, got {k}")

    cur_ctx = list(prefix)
    draft_tokens: list[int] = []
    draft_dists: list[np.ndarray] = []

    for i in range(k):
        q_i = _validate_distribution(draft_dist_fn(cur_ctx, i), f"q_{i}")
        x_i = int(rng.choice(q_i.size, p=q_i))
        draft_dists.append(q_i)
        draft_tokens.append(x_i)
        cur_ctx.append(x_i)

    # Single parallel target forward pass producing p_0, ..., p_k
    base_len = len(prefix)
    target_dists: list[np.ndarray] = [
        _validate_distribution(target_dist_fn(cur_ctx[: base_len + i]), f"p_{i}")
        for i in range(k + 1)
    ]

    emitted: list[int] = []
    num_accepted = 0
    for i in range(k):
        x_i = draft_tokens[i]
        p_i = target_dists[i]
        q_i = draft_dists[i]
        accept_prob = min(1.0, float(p_i[x_i]) / float(q_i[x_i]))
        if float(rng.random()) < accept_prob:
            emitted.append(x_i)
            num_accepted += 1
        else:
            res = residual_distribution(p_i, q_i)
            corr = int(rng.choice(res.size, p=res))
            emitted.append(corr)
            return SpeculativeStepResult(
                emitted_tokens=emitted,
                draft_tokens=draft_tokens,
                num_accepted=num_accepted,
                all_accepted=False,
                draft_steps=k,
                target_forward_passes=1,
            )

    # All k draft tokens accepted -> sample bonus token from p_k
    p_bonus = target_dists[k]
    bonus = int(rng.choice(p_bonus.size, p=p_bonus))
    emitted.append(bonus)
    return SpeculativeStepResult(
        emitted_tokens=emitted,
        draft_tokens=draft_tokens,
        num_accepted=num_accepted,
        all_accepted=True,
        draft_steps=k,
        target_forward_passes=1,
    )


@dataclass(slots=True)
class SpeculativeGenerationResult:
    """Result of multi-step speculative decoding generation."""

    tokens: list[int]
    total_steps: int
    total_draft_tokens: int
    total_accepted_tokens: int
    empirical_acceptance_rate: float
    empirical_tokens_per_step: float
    total_verified_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": list(self.tokens),
            "total_steps": self.total_steps,
            "total_draft_tokens": self.total_draft_tokens,
            "total_verified_tokens": self.total_verified_tokens,
            "total_accepted_tokens": self.total_accepted_tokens,
            "empirical_acceptance_rate": self.empirical_acceptance_rate,
            "empirical_tokens_per_step": self.empirical_tokens_per_step,
        }


class SpeculativeDecoder:
    """Multi-token speculative decoder supporting standard draft models and MTP heads."""

    def __init__(
        self,
        target_model: MarkovLanguageModel,
        draft_model: MarkovLanguageModel | MTPDraftModel,
    ) -> None:
        self.target_model = target_model
        self.draft_model = draft_model

    def generate(
        self,
        prefix: Sequence[int],
        max_new_tokens: int,
        k: int = 4,
        rng: np.random.Generator | None = None,
    ) -> SpeculativeGenerationResult:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be > 0")
        if k <= 0:
            raise ValueError("k must be > 0")
        rng = rng if rng is not None else np.random.default_rng(0)

        ctx = list(prefix)
        generated: list[int] = []
        total_steps = 0
        total_draft = 0
        total_verified = 0
        total_accepted = 0
        total_emitted_raw = 0

        while len(generated) < max_new_tokens:
            step_res = speculative_step(
                target_dist_fn=self.target_model.next_distribution,
                draft_dist_fn=self.draft_model.next_distribution,
                prefix=ctx,
                k=k,
                rng=rng,
            )
            total_steps += 1
            total_draft += step_res.draft_steps
            total_verified += step_res.num_verified
            total_accepted += step_res.num_accepted
            total_emitted_raw += len(step_res.emitted_tokens)

            needed = max_new_tokens - len(generated)
            emitted_slice = step_res.emitted_tokens[:needed]
            generated.extend(emitted_slice)
            ctx.extend(emitted_slice)

        acc_rate = total_accepted / total_verified if total_verified > 0 else 0.0
        toks_per_step = total_emitted_raw / total_steps if total_steps > 0 else 0.0
        return SpeculativeGenerationResult(
            tokens=generated,
            total_steps=total_steps,
            total_draft_tokens=total_draft,
            total_accepted_tokens=total_accepted,
            empirical_acceptance_rate=acc_rate,
            empirical_tokens_per_step=toks_per_step,
            total_verified_tokens=total_verified,
        )


# ---------------------------------------------------------------------------
# Analytical Speedup Formulas
# ---------------------------------------------------------------------------


def expected_tokens_per_step(beta: float, k: int) -> float:
    """Analytical expected tokens per verification step: (1 - beta^(k+1)) / (1 - beta)."""
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if abs(1.0 - beta) < 1e-12:
        return float(k + 1)
    return (1.0 - beta ** (k + 1)) / (1.0 - beta)


def expected_speedup(beta: float, k: int, draft_cost_ratio: float) -> float:
    """Analytical wall-clock speedup accounting for draft cost ratio c = T_draft / T_target."""
    if draft_cost_ratio < 0.0:
        raise ValueError(f"draft_cost_ratio must be >= 0, got {draft_cost_ratio}")
    return expected_tokens_per_step(beta, k) / (draft_cost_ratio * k + 1.0)


def optimal_speculation_depth(
    beta: float,
    draft_cost_ratio: float,
    max_k: int = 16,
) -> tuple[int, float]:
    """Find optimal speculation depth K* in [0, max_k] maximizing expected wall-clock speedup."""
    if max_k < 0:
        raise ValueError(f"max_k must be >= 0, got {max_k}")
    best_k = 0
    best_speedup = 1.0
    for k in range(1, max_k + 1):
        sp = expected_speedup(beta, k, draft_cost_ratio)
        if sp > best_speedup:
            best_speedup = sp
            best_k = k
    return best_k, best_speedup


# ---------------------------------------------------------------------------
# Pure-Python/NumPy Exact Chi-Squared Test & Empirical Equivalence Verification
# ---------------------------------------------------------------------------


def _regularized_upper_gamma(a: float, x: float) -> float:
    """Compute exact regularized upper incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a).

    Uses series expansion for x < a + 1 and Lentz's continued fraction for x >= a + 1.
    """
    if a <= 0.0:
        raise ValueError(f"a must be > 0, got {a}")
    if x < 0.0:
        raise ValueError(f"x must be >= 0, got {x}")
    if x == 0.0:
        return 1.0

    gln = math.lgamma(a)
    eps = 1e-14
    fpmin = 1e-300

    if x < a + 1.0:
        # Series representation for P(a, x), then Q = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        p_val = total * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - p_val))

    # Lentz's continued fraction for Q(a, x)
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    q_val = math.exp(-x + a * math.log(x) - gln) * h
    return max(0.0, min(1.0, q_val))


@dataclass(slots=True)
class ChiSquaredResult:
    """Chi-squared goodness-of-fit test result."""

    statistic: float
    df: int
    p_value: float
    n_samples: int
    passed_alpha_001: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "statistic": self.statistic,
            "df": self.df,
            "p_value": self.p_value,
            "n_samples": self.n_samples,
            "passed_alpha_001": self.passed_alpha_001,
        }


def chi_squared_goodness_of_fit(
    observed_counts: np.ndarray,
    expected_probs: np.ndarray,
) -> ChiSquaredResult:
    """Exact Pearson chi-squared goodness-of-fit test against expected discrete probabilities."""
    obs = np.asarray(observed_counts, dtype=np.float64)
    probs = _validate_distribution(expected_probs, "expected_probs")
    if obs.shape != probs.shape:
        raise ValueError(f"Shape mismatch: obs={obs.shape}, probs={probs.shape}")
    if np.any(obs < 0):
        raise ValueError("observed_counts must be non-negative")
    n_samples = int(round(float(obs.sum())))
    if n_samples <= 0:
        raise ValueError("observed_counts must have positive total count")

    mask = probs > 0.0
    if np.any(obs[~mask] > 0.0):
        # Observed events with zero target probability -> infinite chi2, p = 0
        return ChiSquaredResult(
            statistic=math.inf,
            df=max(1, int(mask.sum()) - 1),
            p_value=0.0,
            n_samples=n_samples,
            passed_alpha_001=False,
        )

    expected = n_samples * probs[mask]
    observed = obs[mask]
    stat = float(np.sum(((observed - expected) ** 2) / expected))
    df = max(1, int(mask.sum()) - 1)
    p_val = _regularized_upper_gamma(df / 2.0, stat / 2.0)
    return ChiSquaredResult(
        statistic=stat,
        df=df,
        p_value=p_val,
        n_samples=n_samples,
        passed_alpha_001=p_val > 0.001,
    )


@dataclass(slots=True)
class DistributionEquivalenceReport:
    """Mathematical and Monte Carlo equivalence verification for speculative decoding."""

    vocab_size: int
    seq_len: int
    speculation_k: int
    n_samples: int
    max_single_step_marginal_error: float
    empirical_tv_distance: float
    chi_squared: ChiSquaredResult
    analytical_single_step_beta: float
    empirical_acceptance_rate: float
    empirical_tokens_per_step: float
    analytical_tokens_per_step: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "seq_len": self.seq_len,
            "speculation_k": self.speculation_k,
            "n_samples": self.n_samples,
            "max_single_step_marginal_error": self.max_single_step_marginal_error,
            "empirical_tv_distance": self.empirical_tv_distance,
            "chi_squared": self.chi_squared.to_dict(),
            "analytical_single_step_beta": self.analytical_single_step_beta,
            "empirical_acceptance_rate": self.empirical_acceptance_rate,
            "empirical_tokens_per_step": self.empirical_tokens_per_step,
            "analytical_tokens_per_step": self.analytical_tokens_per_step,
        }


def verify_distribution_equivalence(
    target_model: MarkovLanguageModel,
    draft_model: MarkovLanguageModel | MTPDraftModel,
    prefix: Sequence[int] = (0,),
    seq_len: int = 2,
    k: int = 2,
    n_samples: int = 20_000,
    seed: int = 42,
) -> DistributionEquivalenceReport:
    """Verify exact single-step marginal equality and multi-step Monte Carlo equivalence."""
    rng = np.random.default_rng(seed)
    v = target_model.vocab_size

    # 1. Exact analytical single-step marginal error across all states
    max_err = 0.0
    for state in range(v):
        p = target_model.next_distribution([state])
        q = draft_model.next_distribution([state], head_index=0)
        marg = exact_speculative_marginal(p, q)
        max_err = max(max_err, float(np.max(np.abs(marg - p))))

    # 2. Exact target distribution over length-seq_len continuations
    exact_dist_map = target_model.exact_sequence_distribution(prefix, seq_len)
    ordered_seqs = sorted(exact_dist_map.keys())
    seq_to_idx = {seq: idx for idx, seq in enumerate(ordered_seqs)}
    target_probs = np.array([exact_dist_map[seq] for seq in ordered_seqs], dtype=np.float64)

    # 3. Monte Carlo sampling with SpeculativeDecoder
    decoder = SpeculativeDecoder(target_model, draft_model)
    counts = np.zeros(len(ordered_seqs), dtype=np.int64)
    total_draft = 0
    total_verified = 0
    total_accepted = 0
    total_steps = 0
    total_emitted_raw = 0

    for _ in range(n_samples):
        res = decoder.generate(prefix=prefix, max_new_tokens=seq_len, k=k, rng=rng)
        key = tuple(res.tokens)
        counts[seq_to_idx[key]] += 1
        total_draft += res.total_draft_tokens
        total_verified += res.total_verified_tokens
        total_accepted += res.total_accepted_tokens
        total_steps += res.total_steps
        total_emitted_raw += int(round(res.empirical_tokens_per_step * res.total_steps))

    empirical_probs = counts / float(n_samples)
    tv = total_variation_distance(empirical_probs, target_probs)
    chi2 = chi_squared_goodness_of_fit(counts, target_probs)

    p0 = target_model.next_distribution(prefix)
    q0 = draft_model.next_distribution(prefix, head_index=0)
    beta0 = theoretical_acceptance_rate(p0, q0)
    emp_beta = total_accepted / total_verified if total_verified > 0 else 0.0
    emp_tps = total_emitted_raw / total_steps if total_steps > 0 else 0.0
    ana_tps = expected_tokens_per_step(emp_beta, k)

    return DistributionEquivalenceReport(
        vocab_size=v,
        seq_len=seq_len,
        speculation_k=k,
        n_samples=n_samples,
        max_single_step_marginal_error=max_err,
        empirical_tv_distance=tv,
        chi_squared=chi2,
        analytical_single_step_beta=beta0,
        empirical_acceptance_rate=emp_beta,
        empirical_tokens_per_step=emp_tps,
        analytical_tokens_per_step=ana_tps,
    )


@dataclass(slots=True)
class SpeedupSweepPoint:
    """Analytical speedup sweep point over (beta, k, draft_cost_ratio)."""

    beta: float
    k: int
    draft_cost_ratio: float
    expected_tokens_per_step: float
    expected_speedup: float
    optimal_k: int
    optimal_speedup: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "beta": self.beta,
            "k": self.k,
            "draft_cost_ratio": self.draft_cost_ratio,
            "expected_tokens_per_step": self.expected_tokens_per_step,
            "expected_speedup": self.expected_speedup,
            "optimal_k": self.optimal_k,
            "optimal_speedup": self.optimal_speedup,
        }


def sweep_speculative_speedup(
    betas: Sequence[float] = (0.5, 0.7, 0.85, 0.92),
    ks: Sequence[int] = (1, 2, 4, 6, 8),
    draft_cost_ratios: Sequence[float] = (0.05, 0.1, 0.25),
) -> list[SpeedupSweepPoint]:
    """Sweep analytical speedup across acceptance rates, speculation depths, and draft costs.

    Includes DeepSeek-V3 MTP regime (draft_cost_ratio=0.05) alongside standalone small draft models.
    """
    points: list[SpeedupSweepPoint] = []
    max_k = max(ks) if ks else 8
    for c in draft_cost_ratios:
        for beta in betas:
            opt_k, opt_sp = optimal_speculation_depth(beta, c, max_k=max(max_k, 16))
            for k in ks:
                points.append(
                    SpeedupSweepPoint(
                        beta=beta,
                        k=k,
                        draft_cost_ratio=c,
                        expected_tokens_per_step=expected_tokens_per_step(beta, k),
                        expected_speedup=expected_speedup(beta, k, c),
                        optimal_k=opt_k,
                        optimal_speedup=opt_sp,
                    )
                )
    return points
