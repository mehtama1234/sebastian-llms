from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np


@dataclass(slots=True)
class LightningIndexerConfig:
    """Configuration for the MQA-style DSA Lightning Indexer."""

    d_model: int = 32
    n_indexer_heads: int = 4
    d_indexer_head: int = 16
    top_k: int = 8
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_indexer_heads <= 0 or self.d_indexer_head <= 0:
            raise ValueError("d_model, n_indexer_heads, and d_indexer_head must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")


def _causal_mask(seq_len: int) -> np.ndarray:
    """Boolean lower-triangular causal mask of shape (seq_len, seq_len)."""
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def _causal_softmax(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over causal positions (last axis)."""
    masked = np.where(mask, scores, -1e30)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    exp = np.where(mask, np.exp(shifted), 0.0)
    denom = np.sum(exp, axis=-1, keepdims=True)
    return exp / np.maximum(denom, 1e-30)


def select_topk_causal(scores: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Select top-min(top_k, t + 1) causal keys per query position t.

    Args:
        scores: Indexer scores of shape (batch, seq_len, seq_len) with future keys masked.
        top_k: Maximum number of keys to select per query token.

    Returns:
        (selected_mask, selected_indices):
            selected_mask: bool array of shape (batch, seq_len, seq_len).
            selected_indices: int64 array of shape (batch, seq_len, k_eff), padded with -1
                when t + 1 < k_eff.
    """
    if scores.ndim != 3 or scores.shape[1] != scores.shape[2]:
        raise ValueError(f"scores must have shape (batch, seq_len, seq_len), got {scores.shape}")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    batch, seq_len, _ = scores.shape
    k_eff = min(top_k, seq_len)
    selected_mask = np.zeros((batch, seq_len, seq_len), dtype=bool)
    selected_indices = np.full((batch, seq_len, k_eff), -1, dtype=np.int64)

    for b in range(batch):
        for t in range(seq_len):
            valid_count = t + 1
            k_t = min(k_eff, valid_count)
            row = scores[b, t, :valid_count]
            # Descending sort of valid causal keys
            order = np.argsort(-row, kind="mergesort")[:k_t]
            selected_mask[b, t, order] = True
            selected_indices[b, t, :k_t] = order

    return selected_mask, selected_indices


class LightningIndexer:
    """MQA-style DeepSeek Sparse Attention (DSA) Lightning Indexer.

    Projects per-head queries q^I_{t,j}, shared single-head keys k^I_s, and scalar
    head weights w^I_{t,j} from hidden states h, scoring:
        I_{t,s} = sum_{j=1}^{H^I} w^I_{t,j} * ReLU(q^I_{t,j} . k^I_s)
    with strict causal masking (s <= t).
    """

    def __init__(self, config: LightningIndexerConfig, *, seed: int = 11) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(config.d_model)
        self.w_q = rng.standard_normal(
            (config.d_model, config.n_indexer_heads, config.d_indexer_head)
        ) * scale
        self.w_k = rng.standard_normal((config.d_model, config.d_indexer_head)) * scale
        self.w_w = rng.standard_normal((config.d_model, config.n_indexer_heads)) * (0.25 * scale)
        # Small positive bias so initial ReLU pathways are active for clean gradient flow
        self.b_w = np.full((config.n_indexer_heads,), 0.5, dtype=np.float64)

    def forward_with_cache(self, h: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Compute causal indexer scores and return intermediates for analytical backprop."""
        h = np.asarray(h, dtype=np.float64)
        if h.ndim != 3:
            raise ValueError(f"Expected 3D hidden state (batch, seq_len, d_model), got {h.shape}")
        _, seq_len, _ = h.shape

        q = np.einsum("btd,dhk->bthk", h, self.w_q)  # (B, T, H^I, d^I)
        k = np.einsum("bsd,dk->bsk", h, self.w_k)  # (B, S, d^I)
        w = np.einsum("btd,dh->bth", h, self.w_w) + self.b_w  # (B, T, H^I)

        dot = np.einsum("bthk,bsk->bths", q, k)  # (B, T, H^I, S)
        relu_dot = np.maximum(dot, 0.0)
        raw_scores = np.einsum("bth,bths->bts", w, relu_dot)  # (B, T, S)

        mask = _causal_mask(seq_len)[np.newaxis, :, :]
        scores = np.where(mask, raw_scores, -np.inf)
        cache = {
            "h": h,
            "q": q,
            "k": k,
            "w": w,
            "dot": dot,
            "relu_dot": relu_dot,
            "mask": mask,
        }
        return scores, cache

    def forward(self, h: np.ndarray) -> np.ndarray:
        """Compute causal indexer scores I_{t,s} of shape (batch, seq_len, seq_len)."""
        scores, _ = self.forward_with_cache(h)
        return scores

    def kl_loss_and_grads(
        self, h: np.ndarray, target_p: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray], np.ndarray]:
        """Compute D_KL(target_p || softmax(I)) and exact analytical parameter gradients."""
        scores, cache = self.forward_with_cache(h)
        mask = cache["mask"]
        q_dist = _causal_softmax(scores, mask)

        eps = self.config.eps
        safe_p = np.where(mask, np.maximum(target_p, 0.0), 0.0)
        safe_q = np.where(mask, np.maximum(q_dist, eps), 1.0)
        # D_KL(p || q) = sum_{s <= t} p * (log(p) - log(q))
        kl_terms = np.where(
            mask & (safe_p > eps),
            safe_p * (np.log(np.maximum(safe_p, eps)) - np.log(safe_q)),
            0.0,
        )
        batch, seq_len, _ = scores.shape
        denom = float(batch * seq_len)
        kl_loss = float(np.sum(kl_terms) / denom)

        # dL/dI_{b,t,s} = (q_{b,t,s} - p_{b,t,s}) / (B * T) for s <= t, else 0
        grad_scores = np.where(mask, (q_dist - safe_p) / denom, 0.0)  # (B, T, S)

        # Backprop through I_{b,t,s} = sum_h w_{b,t,h} * relu_dot_{b,t,h,s}
        grad_w = np.einsum("bts,bths->bth", grad_scores, cache["relu_dot"])
        grad_relu = np.einsum("bts,bth->bths", grad_scores, cache["w"])
        grad_dot = np.where(cache["dot"] > 0.0, grad_relu, 0.0)

        # Backprop through dot_{b,t,h,s} = sum_k q_{b,t,h,k} * k_{b,s,k}
        grad_q = np.einsum("bths,bsk->bthk", grad_dot, cache["k"])
        grad_k = np.einsum("bths,bthk->bsk", grad_dot, cache["q"])

        h_arr = cache["h"]
        grads = {
            "w_q": np.einsum("btd,bthk->dhk", h_arr, grad_q),
            "w_k": np.einsum("bsd,bsk->dk", h_arr, grad_k),
            "w_w": np.einsum("btd,bth->dh", h_arr, grad_w),
            "b_w": np.sum(grad_w, axis=(0, 1)),
        }
        return kl_loss, grads, scores


class FrozenDenseAttention:
    """Frozen multi-head causal attention teacher used for detached DSA distillation."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        *,
        temperature: float = 0.35,
        seed: int = 101,
    ) -> None:
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / (math.sqrt(self.head_dim) * temperature)

        rng = np.random.default_rng(seed)
        std = 1.0 / math.sqrt(d_model)
        self.w_q = rng.standard_normal((d_model, n_heads, self.head_dim)) * std
        self.w_k = rng.standard_normal((d_model, n_heads, self.head_dim)) * std
        self.w_v = rng.standard_normal((d_model, n_heads, self.head_dim)) * std
        self.w_o = rng.standard_normal((n_heads, self.head_dim, d_model)) * std

    def parameter_snapshot(self) -> dict[str, np.ndarray]:
        return {
            "w_q": self.w_q.copy(),
            "w_k": self.w_k.copy(),
            "w_v": self.w_v.copy(),
            "w_o": self.w_o.copy(),
        }

    def matches_snapshot(self, snapshot: dict[str, np.ndarray]) -> bool:
        return (
            np.array_equal(self.w_q, snapshot["w_q"])
            and np.array_equal(self.w_k, snapshot["w_k"])
            and np.array_equal(self.w_v, snapshot["w_v"])
            and np.array_equal(self.w_o, snapshot["w_o"])
        )

    def _qkv(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.asarray(h, dtype=np.float64)
        q = np.einsum("btd,dhk->bhtk", h, self.w_q)
        k = np.einsum("bsd,dhk->bhsk", h, self.w_k)
        v = np.einsum("bsd,dhk->bhsk", h, self.w_v)
        return q, k, v

    def forward_dense(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run full causal dense attention; returns (output, attn_weights)."""
        q, k, v = self._qkv(h)
        seq_len = h.shape[1]
        scores = np.einsum("bhtk,bhsk->bhts", q, k) * self.scale
        mask = _causal_mask(seq_len)[np.newaxis, np.newaxis, :, :]
        attn_weights = _causal_softmax(scores, mask)
        head_out = np.einsum("bhts,bhsk->bhtk", attn_weights, v)
        output = np.einsum("bhtk,hkd->btd", head_out, self.w_o)
        return output, attn_weights

    @staticmethod
    def target_distribution(attn_weights: np.ndarray) -> np.ndarray:
        """Detached L1-normalized sum of dense attention weights across heads."""
        summed = np.sum(attn_weights, axis=1)  # (B, T, S)
        denom = np.sum(summed, axis=-1, keepdims=True)
        return (summed / np.maximum(denom, 1e-30)).copy()

    def forward_sparse(
        self, h: np.ndarray, selected_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stage 2 sparse attention attending ONLY to indexer-selected top-k causal keys."""
        q, k, v = self._qkv(h)
        seq_len = h.shape[1]
        causal = _causal_mask(seq_len)[np.newaxis, :, :]
        effective_mask = (selected_mask & causal)[:, np.newaxis, :, :]
        scores = np.einsum("bhtk,bhsk->bhts", q, k) * self.scale
        attn_weights = _causal_softmax(scores, effective_mask)
        head_out = np.einsum("bhts,bhsk->bhtk", attn_weights, v)
        output = np.einsum("bhtk,hkd->btd", head_out, self.w_o)
        return output, attn_weights


def compute_topk_metrics(
    target_p: np.ndarray, indexer_scores: np.ndarray, top_k: int
) -> tuple[float, float]:
    """Compute (attention_mass_recall, key_set_recall) for queries with t + 1 > top_k."""
    batch, seq_len, _ = target_p.shape
    pred_mask, _ = select_topk_causal(indexer_scores, top_k)
    true_mask, _ = select_topk_causal(
        np.where(_causal_mask(seq_len)[np.newaxis, :, :], target_p, -np.inf), top_k
    )

    mass_recalls: list[float] = []
    key_recalls: list[float] = []
    for b in range(batch):
        for t in range(seq_len):
            if t + 1 <= top_k:
                continue
            captured_mass = float(np.sum(target_p[b, t, pred_mask[b, t]]))
            oracle_mass = float(np.sum(target_p[b, t, true_mask[b, t]]))
            mass_recalls.append(captured_mass / max(oracle_mass, 1e-12))

            overlap = int(np.sum(pred_mask[b, t] & true_mask[b, t]))
            key_recalls.append(overlap / float(top_k))

    if not mass_recalls:
        return 1.0, 1.0
    return float(np.mean(mass_recalls)), float(np.mean(key_recalls))


@dataclass(slots=True)
class DSADistillationResult:
    initial_kl: float
    final_kl: float
    kl_history: list[float]
    initial_mass_recall: float
    final_mass_recall: float
    initial_key_recall: float
    final_key_recall: float
    sparse_vs_dense_mse: float
    sparse_vs_dense_cosine: float
    main_attention_frozen_verified: bool
    top_k: int
    seq_len: int


def distill_lightning_indexer(
    *,
    config: LightningIndexerConfig | None = None,
    batch_size: int = 2,
    seq_len: int = 24,
    n_attn_heads: int = 4,
    steps: int = 120,
    lr: float = 0.01,
    seed: int = 17,
) -> tuple[LightningIndexer, FrozenDenseAttention, DSADistillationResult]:
    """Run the 2-stage DSA pipeline:
    Stage 1 (Dense Warm-up): Frozen dense attention generates detached target p_t;
        train ONLY the Lightning Indexer to minimize D_KL(p_t || softmax(I_t)).
    Stage 2 (Sparse Stage): Main attention attends ONLY to the trained indexer's
        top-k causal keys and measures fidelity against dense attention.
    """
    cfg = config or LightningIndexerConfig()
    indexer = LightningIndexer(cfg, seed=seed)
    teacher = FrozenDenseAttention(cfg.d_model, n_heads=n_attn_heads, seed=seed + 10)
    teacher_snapshot = teacher.parameter_snapshot()

    rng = np.random.default_rng(seed + 20)
    # Structured hidden states (low-rank topic clusters + token noise) so attention is non-uniform
    n_clusters = 4
    centroids = rng.standard_normal((n_clusters, cfg.d_model)) * 1.4
    cluster_ids = rng.integers(0, n_clusters, size=(batch_size, seq_len))
    h = centroids[cluster_ids] + 0.35 * rng.standard_normal((batch_size, seq_len, cfg.d_model))

    dense_out, dense_attn = teacher.forward_dense(h)
    target_p = teacher.target_distribution(dense_attn)

    # Initial metrics before distillation
    init_scores = indexer.forward(h)
    init_mass_recall, init_key_recall = compute_topk_metrics(target_p, init_scores, cfg.top_k)

    # Adam optimizer state (pure NumPy)
    param_names = ("w_q", "w_k", "w_w", "b_w")
    m_state = {name: np.zeros_like(getattr(indexer, name)) for name in param_names}
    v_state = {name: np.zeros_like(getattr(indexer, name)) for name in param_names}
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    kl_history: list[float] = []
    for step in range(1, steps + 1):
        kl_loss, grads, _ = indexer.kl_loss_and_grads(h, target_p)
        kl_history.append(kl_loss)
        for name in param_names:
            g = grads[name]
            m_state[name] = beta1 * m_state[name] + (1.0 - beta1) * g
            v_state[name] = beta2 * v_state[name] + (1.0 - beta2) * (g * g)
            m_hat = m_state[name] / (1.0 - beta1**step)
            v_hat = v_state[name] / (1.0 - beta2**step)
            updated = getattr(indexer, name) - lr * m_hat / (np.sqrt(v_hat) + adam_eps)
            setattr(indexer, name, updated)

    # Final Stage 1 metrics
    final_kl, _, final_scores = indexer.kl_loss_and_grads(h, target_p)
    kl_history.append(final_kl)
    final_mass_recall, final_key_recall = compute_topk_metrics(target_p, final_scores, cfg.top_k)

    # Stage 2: Sparse attention using ONLY top-k causal keys from trained indexer
    selected_mask, _ = select_topk_causal(final_scores, cfg.top_k)
    sparse_out, _ = teacher.forward_sparse(h, selected_mask)

    mse = float(np.mean((sparse_out - dense_out) ** 2))
    flat_s = sparse_out.reshape(-1)
    flat_d = dense_out.reshape(-1)
    cosine = float(
        np.dot(flat_s, flat_d)
        / max(float(np.linalg.norm(flat_s) * np.linalg.norm(flat_d)), 1e-12)
    )
    frozen_ok = teacher.matches_snapshot(teacher_snapshot)

    result = DSADistillationResult(
        initial_kl=kl_history[0],
        final_kl=final_kl,
        kl_history=kl_history,
        initial_mass_recall=init_mass_recall,
        final_mass_recall=final_mass_recall,
        initial_key_recall=init_key_recall,
        final_key_recall=final_key_recall,
        sparse_vs_dense_mse=mse,
        sparse_vs_dense_cosine=cosine,
        main_attention_frozen_verified=frozen_ok,
        top_k=cfg.top_k,
        seq_len=seq_len,
    )
    return indexer, teacher, result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DeepSeek Sparse Attention (DSA) Lightning Indexer detached KL distillation demo."
    )
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    cfg = LightningIndexerConfig(top_k=args.top_k)
    _, _, res = distill_lightning_indexer(config=cfg, seq_len=args.seq_len, steps=args.steps)

    if args.json:
        payload: dict[str, Any] = {
            "initial_kl": res.initial_kl,
            "final_kl": res.final_kl,
            "initial_mass_recall": res.initial_mass_recall,
            "final_mass_recall": res.final_mass_recall,
            "initial_key_recall": res.initial_key_recall,
            "final_key_recall": res.final_key_recall,
            "sparse_vs_dense_mse": res.sparse_vs_dense_mse,
            "sparse_vs_dense_cosine": res.sparse_vs_dense_cosine,
            "main_attention_frozen_verified": res.main_attention_frozen_verified,
            "top_k": res.top_k,
            "seq_len": res.seq_len,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("=== DSA Lightning Indexer Detached KL Distillation ===")
    print(f"Sequence length / top-k      : {res.seq_len} / {res.top_k}")
    print(f"KL divergence (start -> end) : {res.initial_kl:.4f} -> {res.final_kl:.4f}")
    print(f"Top-k mass recall            : {res.initial_mass_recall:.3f} -> {res.final_mass_recall:.3f}")
    print(f"Top-k key recall             : {res.initial_key_recall:.3f} -> {res.final_key_recall:.3f}")
    print(f"Stage-2 sparse vs dense MSE  : {res.sparse_vs_dense_mse:.6f}")
    print(f"Stage-2 sparse vs dense cos  : {res.sparse_vs_dense_cosine:.6f}")
    print(f"Main attention frozen check  : {res.main_attention_frozen_verified}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
