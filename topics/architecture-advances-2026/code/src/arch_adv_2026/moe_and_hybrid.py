from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from typing import Any, Callable

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


# ---------------------------------------------------------------------------
# Part 1: DeepSeekMoE with Auxiliary-Loss-Free Bias Load Balancing
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DeepSeekMoEConfig:
    """Configuration for DeepSeekMoE with shared + fine-grained routed experts."""

    d_model: int = 32
    d_ff_routed: int = 32
    d_ff_shared: int = 64
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    top_k: int = 2
    bias_update_speed: float = 0.05
    scoring_func: str = "sigmoid"

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.d_ff_routed <= 0 or self.d_ff_shared <= 0:
            raise ValueError("Model and FFN dimensions must be positive")
        if self.n_routed_experts <= 0 or self.top_k <= 0 or self.top_k > self.n_routed_experts:
            raise ValueError("top_k must satisfy 1 <= top_k <= n_routed_experts")
        if self.n_shared_experts < 0:
            raise ValueError("n_shared_experts must be non-negative")
        if self.scoring_func not in ("sigmoid", "softmax"):
            raise ValueError("scoring_func must be 'sigmoid' or 'softmax'")


@dataclass(slots=True)
class LoadBalanceMetrics:
    expert_counts: np.ndarray
    max_to_mean_ratio: float
    cv: float
    normalized_entropy: float


def compute_load_balance_metrics(counts: np.ndarray) -> LoadBalanceMetrics:
    """Compute routing load-balance diagnostics across routed experts."""
    c = np.asarray(counts, dtype=np.float64)
    n_experts = c.shape[0]
    total = float(np.sum(c))
    mean = total / max(n_experts, 1)
    max_to_mean = float(np.max(c) / mean) if mean > 0.0 else 1.0
    cv = float(np.std(c) / mean) if mean > 0.0 else 0.0
    if total > 0.0 and n_experts > 1:
        p = c / total
        nonzero = p > 0.0
        entropy = float(-np.sum(p[nonzero] * np.log(p[nonzero])))
        norm_entropy = entropy / math.log(n_experts)
    else:
        norm_entropy = 1.0
    return LoadBalanceMetrics(
        expert_counts=c.copy(),
        max_to_mean_ratio=max_to_mean,
        cv=cv,
        normalized_entropy=norm_entropy,
    )


class _SwiGLUExpert:
    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator) -> None:
        s_in = 1.0 / math.sqrt(d_model)
        s_out = 1.0 / math.sqrt(d_ff)
        self.w_gate = rng.standard_normal((d_model, d_ff)) * s_in
        self.w_up = rng.standard_normal((d_model, d_ff)) * s_in
        self.w_down = rng.standard_normal((d_ff, d_model)) * s_out

    def forward(self, x: np.ndarray) -> np.ndarray:
        return (_silu(x @ self.w_gate) * (x @ self.w_up)) @ self.w_down


class DeepSeekMoELayer:
    """DeepSeek-V3 style MoE with shared experts + auxiliary-loss-free bias balancing.

    Routing uses biased scores ``s'_i = s_i + b_i`` ONLY for top-k selection, while
    combining expert outputs with **unbiased** normalized affinities ``s_i``.
    Bias update ``b_i <- b_i - gamma * sign(c_i - mean(c))`` balances load without
    adding any auxiliary loss term or interfering with router gradients.
    """

    def __init__(self, config: DeepSeekMoEConfig, *, seed: int = 23) -> None:
        self.config = config
        rng = np.random.default_rng(seed)

        self.shared_experts = [
            _SwiGLUExpert(config.d_model, config.d_ff_shared, rng)
            for _ in range(config.n_shared_experts)
        ]
        self.routed_experts = [
            _SwiGLUExpert(config.d_model, config.d_ff_routed, rng)
            for _ in range(config.n_routed_experts)
        ]
        self.w_router = rng.standard_normal((config.d_model, config.n_routed_experts)) * (
            1.0 / math.sqrt(config.d_model)
        )
        self.router_bias = np.zeros((config.n_routed_experts,), dtype=np.float64)

    def router_affinities(self, x: np.ndarray) -> np.ndarray:
        logits = x @ self.w_router
        if self.config.scoring_func == "sigmoid":
            return _sigmoid(logits)
        return _softmax(logits, axis=-1)

    def forward(
        self,
        x: np.ndarray,
        *,
        update_bias: bool = False,
    ) -> tuple[np.ndarray, LoadBalanceMetrics]:
        """Forward pass through shared + top-k routed experts.

        Args:
            x: Input hidden states of shape (batch, seq_len, d_model).
            update_bias: If True, apply DeepSeek-V3 auxiliary-loss-free bias update
                using this batch's observed expert load counts.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch, seq_len, d_model), got {x.shape}")
        batch, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)
        n_tokens = x_flat.shape[0]

        # Shared experts (always active)
        shared_out = np.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_out = shared_out + expert.forward(x_flat)

        # Router affinities (unbiased) and biased selection scores
        affinities = self.router_affinities(x_flat)  # (N_tok, N_r)
        biased_scores = affinities + self.router_bias[np.newaxis, :]

        # Top-k selection using biased scores
        top_k = self.config.top_k
        topk_idx = np.argsort(-biased_scores, axis=-1, kind="mergesort")[:, :top_k]

        # Gating weights use UNBIASED affinities normalized over selected top-k
        row_idx = np.arange(n_tokens)[:, np.newaxis]
        selected_unbiased = affinities[row_idx, topk_idx]
        gates = selected_unbiased / np.maximum(
            np.sum(selected_unbiased, axis=-1, keepdims=True), 1e-12
        )

        # Dispatch to routed experts
        routed_out = np.zeros_like(x_flat)
        counts = np.zeros((self.config.n_routed_experts,), dtype=np.float64)
        for e_idx, expert in enumerate(self.routed_experts):
            tok_pos, slot_pos = np.where(topk_idx == e_idx)
            if tok_pos.size == 0:
                continue
            counts[e_idx] = float(tok_pos.size)
            e_out = expert.forward(x_flat[tok_pos])
            routed_out[tok_pos] += gates[tok_pos, slot_pos, np.newaxis] * e_out

        metrics = compute_load_balance_metrics(counts)
        if update_bias:
            self.update_load_balance_bias(counts)

        out = (shared_out + routed_out).reshape(batch, seq_len, d_model)
        return out, metrics

    def update_load_balance_bias(self, counts: np.ndarray) -> None:
        """DeepSeek-V3 auxiliary-loss-free bias update: b_i <- b_i - gamma * sign(c_i - c_bar)."""
        c = np.asarray(counts, dtype=np.float64)
        mean_c = float(np.mean(c))
        error = c - mean_c
        self.router_bias = self.router_bias - self.config.bias_update_speed * np.sign(error)


@dataclass(slots=True)
class MoELoadBalanceSimResult:
    initial_max_to_mean: float
    final_max_to_mean: float
    initial_cv: float
    final_cv: float
    initial_entropy: float
    final_entropy: float
    router_weights_unchanged: bool
    history_max_to_mean: list[float]


def run_load_balancing_simulation(
    *,
    config: DeepSeekMoEConfig | None = None,
    steps: int = 60,
    batch_size: int = 8,
    seq_len: int = 32,
    seed: int = 31,
) -> tuple[DeepSeekMoELayer, MoELoadBalanceSimResult]:
    """Simulate skewed routing and verify aux-loss-free bias updates improve load balance."""
    cfg = config or DeepSeekMoEConfig()
    layer = DeepSeekMoELayer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # Induce realistic routing skew (e.g., 2 hot experts initially favored)
    layer.w_router[:, 0] += 0.9
    layer.w_router[:, 1] += 0.7
    layer.w_router[:, -1] -= 0.7
    w_router_before = layer.w_router.copy()

    # Fixed evaluation batch to measure apples-to-apples load balance
    x_eval = rng.standard_normal((batch_size, seq_len, cfg.d_model)) + 0.4

    _, init_m = layer.forward(x_eval, update_bias=False)
    history = [init_m.max_to_mean_ratio]

    for _ in range(steps):
        x_step = rng.standard_normal((batch_size, seq_len, cfg.d_model)) + 0.4
        _, step_m = layer.forward(x_step, update_bias=True)
        history.append(step_m.max_to_mean_ratio)

    _, final_m = layer.forward(x_eval, update_bias=False)
    res = MoELoadBalanceSimResult(
        initial_max_to_mean=init_m.max_to_mean_ratio,
        final_max_to_mean=final_m.max_to_mean_ratio,
        initial_cv=init_m.cv,
        final_cv=final_m.cv,
        initial_entropy=init_m.normalized_entropy,
        final_entropy=final_m.normalized_entropy,
        router_weights_unchanged=bool(np.array_equal(layer.w_router, w_router_before)),
        history_max_to_mean=history,
    )
    return layer, res


# ---------------------------------------------------------------------------
# Part 2: Gated DeltaNet (Recurrent + Exact Chunkwise/Parallel WY Form)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GatedDeltaNetConfig:
    """Configuration for a multi-head Gated DeltaNet linear-attention layer."""

    d_model: int = 32
    n_heads: int = 4
    d_k: int = 8
    d_v: int = 8
    chunk_size: int = 8
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_k <= 0 or self.d_v <= 0:
            raise ValueError("All dimensions must be positive")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")


@dataclass(slots=True)
class GatedDeltaNetState:
    """Constant-size O(1) recurrent state S_t of shape (batch, n_heads, d_k, d_v)."""

    state: np.ndarray
    tokens_seen: int = 0

    @property
    def nbytes(self) -> int:
        return int(self.state.nbytes)


class GatedDeltaNetLayer:
    """Gated DeltaNet with exact recurrent and chunkwise/parallel WY implementations.

    State recurrence per head h:
        S_t = alpha_t * (I - beta_t * k_t k_t^T) S_{t-1} + beta_t * k_t v_t^T
        o_t = S_t^T q_t
    where k_t is L2-normalized, alpha_t in (0, 1) is the decay gate, and
    beta_t in (0, 1) is the delta update gate.
    """

    def __init__(self, config: GatedDeltaNetConfig, *, seed: int = 43) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(config.d_model)

        self.w_q = rng.standard_normal((config.d_model, config.n_heads, config.d_k)) * scale
        self.w_k = rng.standard_normal((config.d_model, config.n_heads, config.d_k)) * scale
        self.w_v = rng.standard_normal((config.d_model, config.n_heads, config.d_v)) * scale
        self.w_alpha = rng.standard_normal((config.d_model, config.n_heads)) * scale
        self.b_alpha = np.full((config.n_heads,), 1.5, dtype=np.float64)  # bias toward retention
        self.w_beta = rng.standard_normal((config.d_model, config.n_heads)) * scale
        self.b_beta = np.zeros((config.n_heads,), dtype=np.float64)
        self.w_o = rng.standard_normal(
            (config.n_heads, config.d_v, config.d_model)
        ) * (1.0 / math.sqrt(config.n_heads * config.d_v))

    def init_state(self, batch_size: int) -> GatedDeltaNetState:
        s = np.zeros(
            (batch_size, self.config.n_heads, self.config.d_k, self.config.d_v),
            dtype=np.float64,
        )
        return GatedDeltaNetState(state=s, tokens_seen=0)

    def _project_inputs(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch, seq_len, d_model), got {x.shape}")
        q = np.einsum("btd,dhk->bhtk", x, self.w_q)
        k_raw = np.einsum("btd,dhk->bhtk", x, self.w_k)
        k_norm = np.linalg.norm(k_raw, axis=-1, keepdims=True)
        k = k_raw / np.maximum(k_norm, self.config.eps)
        v = np.einsum("btd,dhv->bhtv", x, self.w_v)
        alpha = _sigmoid(np.einsum("btd,dh->bht", x, self.w_alpha) + self.b_alpha[None, :, None])
        beta = _sigmoid(np.einsum("btd,dh->bht", x, self.w_beta) + self.b_beta[None, :, None])
        return q, k, v, alpha, beta

    def forward_recurrent(
        self,
        x: np.ndarray,
        *,
        state: GatedDeltaNetState | None = None,
    ) -> tuple[np.ndarray, GatedDeltaNetState]:
        """Step-by-step O(1)-state recurrent forward pass."""
        q, k, v, alpha, beta = self._project_inputs(x)
        batch, n_heads, seq_len, _ = q.shape

        if state is None:
            s = np.zeros((batch, n_heads, self.config.d_k, self.config.d_v), dtype=np.float64)
            tokens_seen = 0
        else:
            s = state.state.copy()
            tokens_seen = state.tokens_seen

        head_outs = np.zeros((batch, n_heads, seq_len, self.config.d_v), dtype=np.float64)
        for t in range(seq_len):
            q_t = q[:, :, t, :]  # (B, H, d_k)
            k_t = k[:, :, t, :]  # (B, H, d_k)
            v_t = v[:, :, t, :]  # (B, H, d_v)
            a_t = alpha[:, :, t, None, None]  # (B, H, 1, 1)
            b_t = beta[:, :, t, None]  # (B, H, 1)

            # S_t = alpha_t * S_{t-1} + k_t (beta_t * (v_t - alpha_t * S_{t-1}^T k_t))^T
            s_decayed = a_t * s
            k_proj = np.einsum("bhk,bhkv->bhv", k_t, s_decayed)
            delta = b_t * (v_t - k_proj)
            s = s_decayed + np.einsum("bhk,bhv->bhkv", k_t, delta)
            head_outs[:, :, t, :] = np.einsum("bhk,bhkv->bhv", q_t, s)

        out = np.einsum("bhtv,hvd->btd", head_outs, self.w_o)
        return out, GatedDeltaNetState(state=s, tokens_seen=tokens_seen + seq_len)

    def decode_step(
        self, x_step: np.ndarray, state: GatedDeltaNetState
    ) -> tuple[np.ndarray, GatedDeltaNetState]:
        """Single-token (or short-chunk) incremental decode with constant-size state."""
        return self.forward_recurrent(x_step, state=state)

    def forward_chunkwise(
        self,
        x: np.ndarray,
        *,
        chunk_size: int | None = None,
        state: GatedDeltaNetState | None = None,
    ) -> tuple[np.ndarray, GatedDeltaNetState]:
        """Exact chunkwise / parallel WY formulation of Gated DeltaNet.

        Within each chunk of length C:
            (I + M) U = diag(beta) V - diag(beta * gamma) K S_prev
            O_chunk   = diag(gamma) Q S_prev + ((Q K^T) * Gamma_tril) U
            S_next    = gamma_{C-1} S_prev + K^T (diag(Gamma_{C-1, :}) U)
        where M_{i,j} = beta_i * Gamma_{i,j} * (k_i . k_j) for i > j (strictly lower triangular).
        """
        q, k, v, alpha, beta = self._project_inputs(x)
        batch, n_heads, seq_len, _ = q.shape
        c_size = self.config.chunk_size if chunk_size is None else chunk_size
        if c_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {c_size}")

        if state is None:
            s = np.zeros((batch, n_heads, self.config.d_k, self.config.d_v), dtype=np.float64)
            tokens_seen = 0
        else:
            s = state.state.copy()
            tokens_seen = state.tokens_seen

        head_outs = np.zeros((batch, n_heads, seq_len, self.config.d_v), dtype=np.float64)

        for start in range(0, seq_len, c_size):
            end = min(start + c_size, seq_len)
            c_len = end - start

            q_c = q[:, :, start:end, :]  # (B, H, C, d_k)
            k_c = k[:, :, start:end, :]  # (B, H, C, d_k)
            v_c = v[:, :, start:end, :]  # (B, H, C, d_v)
            a_c = alpha[:, :, start:end]  # (B, H, C)
            b_c = beta[:, :, start:end]  # (B, H, C)

            # Log-domain cumulative decay gamma_i = prod_{r=0..i} alpha_r
            log_a = np.log(np.maximum(a_c, 1e-12))
            log_gamma = np.cumsum(log_a, axis=-1)  # (B, H, C)
            gamma = np.exp(log_gamma)  # (B, H, C)

            # Pairwise intra-chunk decay Gamma_{i,j} = gamma_i / gamma_j for i >= j
            tril_mask = np.tril(np.ones((c_len, c_len), dtype=bool))
            strict_tril = np.tril(np.ones((c_len, c_len), dtype=bool), k=-1)
            log_diff = log_gamma[:, :, :, None] - log_gamma[:, :, None, :]
            gamma_mat = np.where(
                tril_mask[None, None, :, :], np.exp(np.clip(log_diff, -60.0, 60.0)), 0.0
            )

            # Strictly lower-triangular WY matrix M_{i,j} = beta_i * Gamma_{i,j} * (k_i . k_j)
            kk = np.einsum("bhik,bhjk->bhij", k_c, k_c)
            m_mat = np.where(
                strict_tril[None, None, :, :],
                b_c[:, :, :, None] * gamma_mat * kk,
                0.0,
            )
            eye = np.eye(c_len, dtype=np.float64)[None, None, :, :]
            # Solve (I + M) U = diag(beta) V - diag(beta * gamma) K S_prev
            rhs = (
                b_c[:, :, :, None] * v_c
                - (b_c * gamma)[:, :, :, None] * np.einsum("bhik,bhkv->bhiv", k_c, s)
            )
            u_c = np.linalg.solve(eye + m_mat, rhs)  # (B, H, C, d_v)

            # Parallel intra-chunk + inter-chunk outputs
            qk = np.einsum("bhik,bhjk->bhij", q_c, k_c) * gamma_mat
            o_c = (
                gamma[:, :, :, None] * np.einsum("bhik,bhkv->bhiv", q_c, s)
                + np.einsum("bhij,bhjv->bhiv", qk, u_c)
            )
            head_outs[:, :, start:end, :] = o_c

            # Inter-chunk state update S_next = gamma_{C-1} S_prev + K^T (diag(Gamma_{C-1,:}) U)
            gamma_last = gamma[:, :, -1]  # (B, H)
            tail_decay = gamma_mat[:, :, -1, :]  # (B, H, C)
            s = gamma_last[:, :, None, None] * s + np.einsum(
                "bhik,bhi,bhiv->bhkv", k_c, tail_decay, u_c
            )

        out = np.einsum("bhtv,hvd->btd", head_outs, self.w_o)
        return out, GatedDeltaNetState(state=s, tokens_seen=tokens_seen + seq_len)

    def forward_parallel(
        self,
        x: np.ndarray,
        *,
        state: GatedDeltaNetState | None = None,
    ) -> tuple[np.ndarray, GatedDeltaNetState]:
        """Full-sequence parallel WY form (single chunk of length seq_len)."""
        seq_len = int(np.asarray(x).shape[1])
        return self.forward_chunkwise(x, chunk_size=seq_len, state=state)


def hybrid_memory_bytes(
    *,
    n_linear_layers: int,
    n_linear_heads: int,
    d_k: int,
    d_v: int,
    n_attn_layers: int,
    kv_attn_bytes_per_layer: Callable[[int, int], int],
    seq_len: int,
    batch_size: int = 1,
    state_dtype_bytes: int = 4,
) -> int:
    """Contract 1: Hybrid linear-attention + full-attention memory accounting in bytes."""
    linear_state_bytes = (
        n_linear_layers * n_linear_heads * d_k * d_v * batch_size * state_dtype_bytes
    )
    attn_kv_bytes = n_attn_layers * kv_attn_bytes_per_layer(seq_len, batch_size)
    return int(linear_state_bytes + attn_kv_bytes)


@dataclass(slots=True)
class DeltaNetEquivalenceResult:
    max_abs_diff_chunkwise: float
    max_abs_diff_parallel: float
    max_abs_diff_state: float
    state_bytes_short: int
    state_bytes_long: int
    constant_state_verified: bool


def verify_deltanet_equivalence(
    config: GatedDeltaNetConfig | None = None,
    *,
    batch_size: int = 2,
    seq_len: int = 24,
    seed: int = 51,
) -> DeltaNetEquivalenceResult:
    """Verify exact equivalence between recurrent, chunkwise, and parallel Gated DeltaNet
    plus O(1) state size across different sequence lengths.
    """
    cfg = config or GatedDeltaNetConfig()
    layer = GatedDeltaNetLayer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x = rng.standard_normal((batch_size, seq_len, cfg.d_model))

    out_rec, state_rec = layer.forward_recurrent(x)
    out_chk, state_chk = layer.forward_chunkwise(x, chunk_size=cfg.chunk_size)
    out_par, state_par = layer.forward_parallel(x)

    x_long = rng.standard_normal((batch_size, seq_len * 4, cfg.d_model))
    _, state_long = layer.forward_chunkwise(x_long, chunk_size=cfg.chunk_size)

    return DeltaNetEquivalenceResult(
        max_abs_diff_chunkwise=float(np.max(np.abs(out_rec - out_chk))),
        max_abs_diff_parallel=float(np.max(np.abs(out_rec - out_par))),
        max_abs_diff_state=float(
            max(
                np.max(np.abs(state_rec.state - state_chk.state)),
                np.max(np.abs(state_rec.state - state_par.state)),
            )
        ),
        state_bytes_short=state_rec.nbytes,
        state_bytes_long=state_long.nbytes,
        constant_state_verified=(state_rec.nbytes == state_long.nbytes),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DeepSeekMoE aux-loss-free balancing & Gated DeltaNet equivalence demo."
    )
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    _, moe_res = run_load_balancing_simulation(steps=args.steps)
    dn_res = verify_deltanet_equivalence(seq_len=args.seq_len)

    # Hybrid 3:1 (24 linear + 8 GQA attention layers) memory comparison at 4K vs 64K
    gqa_per_layer = lambda seq, bs: 2 * 8 * 128 * seq * bs * 2
    hyb_4k = hybrid_memory_bytes(
        n_linear_layers=24,
        n_linear_heads=16,
        d_k=128,
        d_v=128,
        n_attn_layers=8,
        kv_attn_bytes_per_layer=gqa_per_layer,
        seq_len=4096,
        batch_size=1,
        state_dtype_bytes=4,
    )
    hyb_64k = hybrid_memory_bytes(
        n_linear_layers=24,
        n_linear_heads=16,
        d_k=128,
        d_v=128,
        n_attn_layers=8,
        kv_attn_bytes_per_layer=gqa_per_layer,
        seq_len=65536,
        batch_size=1,
        state_dtype_bytes=4,
    )

    if args.json:
        payload: dict[str, Any] = {
            "moe": {
                "initial_max_to_mean": moe_res.initial_max_to_mean,
                "final_max_to_mean": moe_res.final_max_to_mean,
                "initial_cv": moe_res.initial_cv,
                "final_cv": moe_res.final_cv,
                "initial_entropy": moe_res.initial_entropy,
                "final_entropy": moe_res.final_entropy,
                "router_weights_unchanged": moe_res.router_weights_unchanged,
            },
            "gated_deltanet": {
                "max_abs_diff_chunkwise": dn_res.max_abs_diff_chunkwise,
                "max_abs_diff_parallel": dn_res.max_abs_diff_parallel,
                "max_abs_diff_state": dn_res.max_abs_diff_state,
                "state_bytes_short": dn_res.state_bytes_short,
                "state_bytes_long": dn_res.state_bytes_long,
                "constant_state_verified": dn_res.constant_state_verified,
            },
            "hybrid_memory_bytes": {"seq_4096": hyb_4k, "seq_65536": hyb_64k},
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("=== DeepSeekMoE Auxiliary-Loss-Free Load Balancing ===")
    print(f"Max/mean load ratio  : {moe_res.initial_max_to_mean:.3f} -> {moe_res.final_max_to_mean:.3f}")
    print(f"Load CV              : {moe_res.initial_cv:.3f} -> {moe_res.final_cv:.3f}")
    print(f"Normalized entropy   : {moe_res.initial_entropy:.3f} -> {moe_res.final_entropy:.3f}")
    print(f"Router weights frozen: {moe_res.router_weights_unchanged}")
    print()
    print("=== Gated DeltaNet Recurrent vs Chunkwise/Parallel Equivalence ===")
    print(f"Recurrent vs chunkwise max diff : {dn_res.max_abs_diff_chunkwise:.3e}")
    print(f"Recurrent vs parallel max diff  : {dn_res.max_abs_diff_parallel:.3e}")
    print(f"Final state max diff            : {dn_res.max_abs_diff_state:.3e}")
    print(
        f"O(1) state bytes (T={args.seq_len} vs {args.seq_len * 4}): "
        f"{dn_res.state_bytes_short} vs {dn_res.state_bytes_long} "
        f"(constant={dn_res.constant_state_verified})"
    )
    print(
        f"Hybrid 3:1 memory (24 linear + 8 GQA): "
        f"4K={hyb_4k / (1024**2):.2f} MiB, 64K={hyb_64k / (1024**2):.2f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
