from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rlvr_grpo_lab.env import CountdownProblem, CountdownVocab, step_rpn_stack_state


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def encode_step_features(
    problem: CountdownProblem,
    prefix_tokens: list[int] | tuple[int, ...],
    vocab: CountdownVocab,
    max_len: int,
) -> np.ndarray:
    """Encode problem prompt + partial RPN scratchpad state into a fixed-size feature vector."""
    k = vocab.num_operands
    stack, used, broken = step_rpn_stack_state(problem.numbers, prefix_tokens, vocab)

    nums_feat = np.array([problem.numbers[i] / 10.0 for i in range(k)], dtype=np.float64)
    target_feat = np.array([problem.target / 20.0], dtype=np.float64)

    top1 = float(np.clip(stack[-1] / 20.0, -5.0, 5.0)) if len(stack) >= 1 else 0.0
    top2 = float(np.clip(stack[-2] / 20.0, -5.0, 5.0)) if len(stack) >= 2 else 0.0
    diff_top = (
        float(np.clip((stack[-1] - problem.target) / 20.0, -5.0, 5.0))
        if len(stack) >= 1
        else 0.0
    )
    depth_norm = min(len(stack), 4) / 4.0
    has_one = 1.0 if len(stack) == 1 else 0.0
    has_two_plus = 1.0 if len(stack) >= 2 else 0.0
    exact_on_stack = 1.0 if (len(stack) == 1 and stack[0] == problem.target) else 0.0
    broken_flag = 1.0 if broken else 0.0
    step_norm = len(prefix_tokens) / max(float(max_len), 1.0)

    stack_feats = np.array(
        [
            top1,
            top2,
            diff_top,
            depth_norm,
            has_one,
            has_two_plus,
            exact_on_stack,
            broken_flag,
            step_norm,
        ],
        dtype=np.float64,
    )
    used_feats = np.array([1.0 if i in used else 0.0 for i in range(k)], dtype=np.float64)

    prev_onehot = np.zeros(vocab.vocab_size, dtype=np.float64)
    if prefix_tokens:
        last_tid = int(prefix_tokens[-1])
        if 0 <= last_tid < vocab.vocab_size:
            prev_onehot[last_tid] = 1.0

    return np.concatenate([nums_feat, target_feat, stack_feats, used_feats, prev_onehot])


@dataclass(slots=True)
class Rollout:
    """Single autoregressive trajectory sampled from a policy."""

    problem: CountdownProblem
    token_ids: tuple[int, ...]
    old_log_probs: tuple[float, ...]
    entropies: tuple[float, ...]
    features: np.ndarray  # shape (L, d_in)
    length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem.problem_id,
            "token_ids": list(self.token_ids),
            "old_log_probs": list(self.old_log_probs),
            "entropies": list(self.entropies),
            "length": self.length,
        }


@dataclass(slots=True)
class ForwardCache:
    """Cached forward activations for exact analytical backpropagation."""

    x: np.ndarray  # (N_tok, d_in)
    h1: np.ndarray  # (N_tok, d_hidden)
    h2: np.ndarray  # (N_tok, d_hidden)
    probs_all: np.ndarray  # (N_tok, V)
    log_probs_all: np.ndarray  # (N_tok, V)
    entropies_flat: np.ndarray  # (N_tok,)
    actions: np.ndarray  # (N_tok,) int64
    batch_indices: np.ndarray  # (N_tok,) int64
    time_indices: np.ndarray  # (N_tok,) int64
    batch_size: int
    max_len: int


class AutoregressivePolicy:
    """Compact pure-NumPy 2-layer tanh MLP autoregressive policy with exact backprop."""

    def __init__(
        self,
        vocab: CountdownVocab,
        hidden_dim: int = 48,
        seed: int = 42,
    ) -> None:
        self.vocab = vocab
        self.hidden_dim = hidden_dim
        self.input_dim = 2 * vocab.num_operands + vocab.vocab_size + 10
        self.vocab_size = vocab.vocab_size

        rng = np.random.default_rng(seed)
        # Xavier/Glorot uniform initialization for tanh layers
        lim1 = np.sqrt(6.0 / (self.input_dim + hidden_dim))
        lim2 = np.sqrt(6.0 / (hidden_dim + hidden_dim))
        lim3 = np.sqrt(6.0 / (hidden_dim + self.vocab_size))

        self.params: dict[str, np.ndarray] = {
            "W1": rng.uniform(-lim1, lim1, size=(self.input_dim, hidden_dim)).astype(np.float64),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": rng.uniform(-lim2, lim2, size=(hidden_dim, hidden_dim)).astype(np.float64),
            "b2": np.zeros(hidden_dim, dtype=np.float64),
            "W3": rng.uniform(-lim3, lim3, size=(hidden_dim, self.vocab_size)).astype(np.float64),
            "b3": np.zeros(self.vocab_size, dtype=np.float64),
        }

    def clone(self) -> AutoregressivePolicy:
        """Deep-copy policy parameters for frozen reference/old policy snapshots."""
        copy = AutoregressivePolicy(vocab=self.vocab, hidden_dim=self.hidden_dim, seed=0)
        copy.params = {k: v.copy() for k, v in self.params.items()}
        return copy

    def forward_features(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass on batched features `x` of shape (N, input_dim)."""
        h1 = np.tanh(x @ self.params["W1"] + self.params["b1"])
        h2 = np.tanh(h1 @ self.params["W2"] + self.params["b2"])
        logits = h2 @ self.params["W3"] + self.params["b3"]
        return logits, h1, h2

    def forward_step(self, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single-step forward returning (logits, log_probs, probs) each of shape (V,)."""
        logits, _, _ = self.forward_features(feat[None, :])
        logits_1d = logits[0]
        log_probs = _log_softmax(logits_1d)
        probs = np.exp(log_probs)
        return logits_1d, log_probs, probs

    def sample_rollout(
        self,
        problem: CountdownProblem,
        max_len: int = 8,
        temperature: float = 1.0,
        top_p: float = 1.0,
        greedy: bool = False,
        rng: np.random.Generator | None = None,
    ) -> Rollout:
        """Autoregressively sample (or greedily decode) a single RPN rollout."""
        if rng is None:
            rng = np.random.default_rng()

        tokens: list[int] = []
        old_log_probs: list[float] = []
        entropies: list[float] = []
        feats: list[np.ndarray] = []

        for _ in range(max_len):
            feat = encode_step_features(problem, tokens, self.vocab, max_len)
            logits, base_log_probs, base_probs = self.forward_step(feat)
            entropy = float(-np.sum(base_probs * base_log_probs))

            if greedy or temperature <= 0.0:
                action = int(np.argmax(logits))
            else:
                scaled_lp = _log_softmax(logits / max(temperature, 1e-6))
                sample_probs = np.exp(scaled_lp)
                if top_p < 1.0:
                    order = np.argsort(sample_probs)[::-1]
                    sorted_p = sample_probs[order]
                    cumsum = np.cumsum(sorted_p)
                    cutoff = int(np.searchsorted(cumsum, top_p, side="left")) + 1
                    keep = order[: max(1, min(cutoff, len(order)))]
                    filtered = np.zeros_like(sample_probs)
                    filtered[keep] = sample_probs[keep]
                    sample_probs = filtered / np.sum(filtered)
                action = int(rng.choice(self.vocab_size, p=sample_probs))

            feats.append(feat)
            tokens.append(action)
            old_log_probs.append(float(base_log_probs[action]))
            entropies.append(entropy)

            if action == self.vocab.eos_id:
                break

        return Rollout(
            problem=problem,
            token_ids=tuple(tokens),
            old_log_probs=tuple(old_log_probs),
            entropies=tuple(entropies),
            features=np.stack(feats, axis=0) if feats else np.zeros((0, self.input_dim), dtype=np.float64),
            length=len(tokens),
        )

    def sample_group(
        self,
        problem: CountdownProblem,
        group_size: int,
        max_len: int = 8,
        temperature: float = 1.0,
        top_p: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> list[Rollout]:
        """Sample a group of G independent rollouts for one problem."""
        if rng is None:
            rng = np.random.default_rng()
        return [
            self.sample_rollout(
                problem=problem,
                max_len=max_len,
                temperature=temperature,
                top_p=top_p,
                greedy=False,
                rng=rng,
            )
            for _ in range(group_size)
        ]

    def evaluate_rollouts(
        self,
        rollouts: list[Rollout],
        max_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ForwardCache]:
        """Vectorized forward pass over a batch of rollouts.

        Returns:
            log_probs: (B, T) float64
            entropies: (B, T) float64
            mask: (B, T) float64 (1.0 for active tokens, 0.0 for pad)
            cache: ForwardCache for exact analytical backpropagation
        """
        batch_size = len(rollouts)
        t_max = max_len if max_len is not None else max((r.length for r in rollouts), default=1)
        t_max = max(t_max, 1)

        feat_rows: list[np.ndarray] = []
        actions_list: list[int] = []
        b_idx_list: list[int] = []
        t_idx_list: list[int] = []

        for b, r in enumerate(rollouts):
            lim = min(r.length, t_max)
            if lim > 0:
                feat_rows.append(r.features[:lim])
                for t in range(lim):
                    actions_list.append(int(r.token_ids[t]))
                    b_idx_list.append(b)
                    t_idx_list.append(t)

        log_probs_out = np.zeros((batch_size, t_max), dtype=np.float64)
        entropies_out = np.zeros((batch_size, t_max), dtype=np.float64)
        mask_out = np.zeros((batch_size, t_max), dtype=np.float64)

        if not feat_rows:
            empty_x = np.zeros((0, self.input_dim), dtype=np.float64)
            empty_h = np.zeros((0, self.hidden_dim), dtype=np.float64)
            empty_v = np.zeros((0, self.vocab_size), dtype=np.float64)
            empty_i = np.zeros((0,), dtype=np.int64)
            cache = ForwardCache(
                x=empty_x,
                h1=empty_h,
                h2=empty_h,
                probs_all=empty_v,
                log_probs_all=empty_v,
                entropies_flat=np.zeros((0,), dtype=np.float64),
                actions=empty_i,
                batch_indices=empty_i,
                time_indices=empty_i,
                batch_size=batch_size,
                max_len=t_max,
            )
            return log_probs_out, entropies_out, mask_out, cache

        x = np.concatenate(feat_rows, axis=0)
        actions = np.array(actions_list, dtype=np.int64)
        b_indices = np.array(b_idx_list, dtype=np.int64)
        t_indices = np.array(t_idx_list, dtype=np.int64)

        logits, h1, h2 = self.forward_features(x)
        log_probs_all = _log_softmax(logits)
        probs_all = np.exp(log_probs_all)

        n_tok = x.shape[0]
        selected_lp = log_probs_all[np.arange(n_tok), actions]
        entropies_flat = -np.sum(probs_all * log_probs_all, axis=-1)

        log_probs_out[b_indices, t_indices] = selected_lp
        entropies_out[b_indices, t_indices] = entropies_flat
        mask_out[b_indices, t_indices] = 1.0

        cache = ForwardCache(
            x=x,
            h1=h1,
            h2=h2,
            probs_all=probs_all,
            log_probs_all=log_probs_all,
            entropies_flat=entropies_flat,
            actions=actions,
            batch_indices=b_indices,
            time_indices=t_indices,
            batch_size=batch_size,
            max_len=t_max,
        )
        return log_probs_out, entropies_out, mask_out, cache

    def backward_from_token_grads(
        self,
        cache: ForwardCache,
        d_log_probs: np.ndarray,
        d_entropies: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute exact analytical parameter gradients from per-token dL/d(log_p) and dL/d(H)."""
        n_tok = cache.x.shape[0]
        if n_tok == 0:
            return {k: np.zeros_like(v) for k, v in self.params.items()}

        g_lp = d_log_probs[cache.batch_indices, cache.time_indices]  # (N_tok,)
        # d(log p_a) / d(logits_k) = 1[k == a] - p_k
        d_logits = -g_lp[:, None] * cache.probs_all
        d_logits[np.arange(n_tok), cache.actions] += g_lp

        if d_entropies is not None:
            g_ent = d_entropies[cache.batch_indices, cache.time_indices]  # (N_tok,)
            # dH / d(logits_k) = -p_k * (log p_k + H)
            d_ent_d_logits = -cache.probs_all * (
                cache.log_probs_all + cache.entropies_flat[:, None]
            )
            d_logits = d_logits + g_ent[:, None] * d_ent_d_logits

        dW3 = cache.h2.T @ d_logits
        db3 = np.sum(d_logits, axis=0)

        dh2 = d_logits @ self.params["W3"].T
        dz2 = dh2 * (1.0 - cache.h2 * cache.h2)
        dW2 = cache.h1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.params["W2"].T
        dz1 = dh1 * (1.0 - cache.h1 * cache.h1)
        dW1 = cache.x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3,
        }


class AdamOptimizer:
    """Pure-NumPy Adam optimizer with global L2 gradient norm clipping."""

    def __init__(
        self,
        policy: AutoregressivePolicy,
        lr: float = 5e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.policy = policy
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.max_grad_norm = max_grad_norm
        self.t = 0
        self.m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in policy.params.items()}
        self.v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in policy.params.items()}

    def step(self, grads: dict[str, np.ndarray]) -> float:
        """Apply one Adam update and return pre-clip global L2 gradient norm."""
        sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
        grad_norm = float(np.sqrt(sq_norm))

        scale = 1.0
        if self.max_grad_norm > 0.0 and grad_norm > self.max_grad_norm:
            scale = self.max_grad_norm / (grad_norm + 1e-12)

        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t

        for name, param in self.policy.params.items():
            g = grads[name] * scale
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[name] / bc1
            v_hat = self.v[name] / bc2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        return grad_norm


def sft_warm_start(
    policy: AutoregressivePolicy,
    problems: list[CountdownProblem],
    max_len: int = 8,
    steps: int = 8,
    lr: float = 1.5e-2,
    max_grad_norm: float = 1.0,
) -> list[float]:
    """Brief cold-start supervised NLL warm-start on training demonstrations.

    Mirrors the DeepSeek-R1 cold-start SFT -> RLVR pipeline so the policy acquires
    basic RPN syntax before pure binary {0, 1} exact-match RLVR optimization.
    """
    gold_rollouts: list[Rollout] = []
    for prob in problems:
        if not prob.solution_rpn:
            continue
        feats: list[np.ndarray] = []
        prefix: list[int] = []
        for tid in prob.solution_rpn[:max_len]:
            feats.append(encode_step_features(prob, prefix, policy.vocab, max_len))
            prefix.append(int(tid))
        if not feats:
            continue
        gold_rollouts.append(
            Rollout(
                problem=prob,
                token_ids=tuple(prefix),
                old_log_probs=tuple(0.0 for _ in prefix),
                entropies=tuple(0.0 for _ in prefix),
                features=np.stack(feats, axis=0),
                length=len(prefix),
            )
        )

    if not gold_rollouts:
        return []

    opt = AdamOptimizer(policy, lr=lr, max_grad_norm=max_grad_norm)
    losses: list[float] = []
    for _ in range(steps):
        lp, _, mask, cache = policy.evaluate_rollouts(gold_rollouts, max_len=max_len)
        denom = max(float(np.sum(mask)), 1.0)
        nll = float(-np.sum(lp * mask) / denom)
        d_lp = -mask / denom
        grads = policy.backward_from_token_grads(cache, d_lp)
        opt.step(grads)
        losses.append(nll)
    return losses

