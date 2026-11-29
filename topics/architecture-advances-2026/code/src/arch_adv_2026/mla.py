from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np


BF16_BYTES = 2


@dataclass(slots=True)
class MLAConfig:
    """Configuration for Multi-Head Latent Attention (DeepSeek-V2 / V3 MLA)."""

    d_model: int = 64
    n_heads: int = 4
    d_nope: int = 16
    d_rope: int = 8
    d_v: int = 16
    d_c: int = 16
    d_q: int | None = 24
    rope_theta: float = 10000.0
    max_seq_len: int = 4096
    dtype: str = "float64"

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if self.d_nope <= 0 or self.d_v <= 0 or self.d_c <= 0:
            raise ValueError("d_nope, d_v, and d_c must be positive")
        if self.d_rope <= 0 or self.d_rope % 2 != 0:
            raise ValueError(f"d_rope must be a positive even integer, got {self.d_rope}")
        if self.d_q is not None and self.d_q <= 0:
            raise ValueError(f"d_q must be positive or None, got {self.d_q}")
        if self.dtype not in ("float32", "float64"):
            raise ValueError(f"Unsupported dtype {self.dtype!r}; use 'float32' or 'float64'")

    @property
    def np_dtype(self) -> np.dtype[Any]:
        return np.dtype(self.dtype)

    @property
    def qk_head_dim(self) -> int:
        return self.d_nope + self.d_rope


@dataclass(slots=True)
class MLAKVCache:
    """Compressed MLA KV cache storing ONLY (c_kv, k_rope) per token position.

    Shapes:
        c_kv:   (batch, cached_len, d_c)
        k_rope: (batch, cached_len, d_rope)
    """

    c_kv: np.ndarray | None = None
    k_rope: np.ndarray | None = None

    @property
    def seq_len(self) -> int:
        if self.c_kv is None:
            return 0
        return int(self.c_kv.shape[1])

    @property
    def nbytes(self) -> int:
        total = 0
        if self.c_kv is not None:
            total += int(self.c_kv.nbytes)
        if self.k_rope is not None:
            total += int(self.k_rope.nbytes)
        return total

    def update(self, c_kv_new: np.ndarray, k_rope_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if c_kv_new.ndim != 3 or k_rope_new.ndim != 3:
            raise ValueError("c_kv_new and k_rope_new must be 3D tensors (batch, seq, dim)")
        if c_kv_new.shape[:2] != k_rope_new.shape[:2]:
            raise ValueError("c_kv_new and k_rope_new must share (batch, seq) dimensions")
        if self.c_kv is None or self.k_rope is None:
            self.c_kv = c_kv_new.copy()
            self.k_rope = k_rope_new.copy()
        else:
            self.c_kv = np.concatenate([self.c_kv, c_kv_new], axis=1)
            self.k_rope = np.concatenate([self.k_rope, k_rope_new], axis=1)
        return self.c_kv, self.k_rope

    def reset(self) -> None:
        self.c_kv = None
        self.k_rope = None


def _build_rope_tables(
    dim: int, max_seq_len: int, rope_theta: float, dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    positions = np.arange(max_seq_len, dtype=np.float64)
    freqs = np.outer(positions, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(dtype), np.sin(emb).astype(dtype)


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope(
    x: np.ndarray,
    cos_table: np.ndarray,
    sin_table: np.ndarray,
    *,
    offset: int = 0,
) -> np.ndarray:
    """Apply rotary position embeddings to the second-to-last (sequence) axis."""
    seq_len = x.shape[-2]
    if offset < 0 or offset + seq_len > cos_table.shape[0]:
        raise ValueError(
            f"RoPE range [{offset}, {offset + seq_len}) exceeds table length {cos_table.shape[0]}"
        )
    cos = cos_table[offset : offset + seq_len]
    sin = sin_table[offset : offset + seq_len]
    while cos.ndim < x.ndim:
        cos = cos[np.newaxis, ...]
        sin = sin[np.newaxis, ...]
    return (x * cos) + (_rotate_half(x) * sin)


def _stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _build_causal_mask(q_len: int, total_k_len: int, past_len: int) -> np.ndarray:
    q_pos = np.arange(q_len)[:, np.newaxis] + past_len
    k_pos = np.arange(total_k_len)[np.newaxis, :]
    return k_pos <= q_pos


class MultiHeadLatentAttention:
    """Genuine DeepSeek MLA with Decoupled RoPE and Decode-Time Weight Absorption.

    Supports both:
    - ``forward_materialized``: standard prefill path that up-projects ``k^C`` and ``v^C``.
    - ``forward_absorbed`` / ``decode_step_absorbed``: decode path that absorbs ``W^{UK}``
      into ``W^{UQ}`` and ``W^{UV}`` into ``W^O`` so ``k^C`` and ``v^C`` are NEVER materialized.
    """

    def __init__(self, config: MLAConfig, *, seed: int = 42) -> None:
        self.config = config
        self.dtype = config.np_dtype
        rng = np.random.default_rng(seed)

        def init_weight(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
            scale = 1.0 / math.sqrt(fan_in)
            return (rng.standard_normal(shape) * scale).astype(self.dtype)

        # KV compression & up-projections
        self.w_dkv = init_weight((config.d_model, config.d_c), config.d_model)
        self.w_uk = init_weight((config.n_heads, config.d_c, config.d_nope), config.d_c)
        self.w_uv = init_weight((config.n_heads, config.d_c, config.d_v), config.d_c)

        # Shared single-head decoupled RoPE key projection
        self.w_kr = init_weight((config.d_model, config.d_rope), config.d_model)

        # Query compression (optional) and per-head content + RoPE projections
        if config.d_q is not None:
            self.w_dq: np.ndarray | None = init_weight((config.d_model, config.d_q), config.d_model)
            q_in_dim = config.d_q
        else:
            self.w_dq = None
            q_in_dim = config.d_model

        self.w_uq = init_weight((config.n_heads, q_in_dim, config.d_nope), q_in_dim)
        self.w_qr = init_weight((config.n_heads, q_in_dim, config.d_rope), q_in_dim)

        # Output projection decomposed per head: (n_heads, d_v, d_model)
        self.w_o = init_weight(
            (config.n_heads, config.d_v, config.d_model), config.n_heads * config.d_v
        )

        # Pre-absorbed decode weights:
        #   W^{UQ_UK}_h = W^{UQ}_h @ (W^{UK}_h)^T  -> (n_heads, q_in_dim, d_c)
        #   W^{UV_O}_h  = W^{UV}_h @ W^{O}_h       -> (n_heads, d_c, d_model)
        self.w_uq_uk = np.einsum("hid,hcd->hic", self.w_uq, self.w_uk)
        self.w_uv_o = np.einsum("hcv,hvm->hcm", self.w_uv, self.w_o)

        self.scale = 1.0 / math.sqrt(config.d_nope + config.d_rope)
        self.cos_table, self.sin_table = _build_rope_tables(
            config.d_rope, config.max_seq_len, config.rope_theta, self.dtype
        )

    def _query_base(self, x: np.ndarray) -> np.ndarray:
        if self.w_dq is not None:
            return x @ self.w_dq
        return x

    def _project_kv_latent_and_rope(
        self, x: np.ndarray, *, offset: int
    ) -> tuple[np.ndarray, np.ndarray]:
        c_kv = x @ self.w_dkv  # (B, T, d_c)
        k_rope_raw = x @ self.w_kr  # (B, T, d_rope)
        k_rope = apply_rope(k_rope_raw, self.cos_table, self.sin_table, offset=offset)
        return c_kv, k_rope

    def forward_materialized(
        self,
        x: np.ndarray,
        *,
        offset: int | None = None,
        kv_cache: MLAKVCache | None = None,
    ) -> np.ndarray:
        """Standard materialized prefill/decode path (up-projects k^C and v^C)."""
        x = np.asarray(x, dtype=self.dtype)
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch, seq_len, d_model), got {x.shape}")
        batch, q_len, _ = x.shape

        past_len = kv_cache.seq_len if kv_cache is not None else 0
        pos_offset = past_len if offset is None else offset

        q_base = self._query_base(x)  # (B, T, q_in_dim)
        q_nope = np.einsum("bti,hid->bhtd", q_base, self.w_uq)  # (B, H, T, d_nope)
        q_rope_raw = np.einsum("bti,hir->bhtr", q_base, self.w_qr)  # (B, H, T, d_rope)
        q_rope = apply_rope(q_rope_raw, self.cos_table, self.sin_table, offset=pos_offset)

        c_kv_new, k_rope_new = self._project_kv_latent_and_rope(x, offset=pos_offset)
        if kv_cache is not None:
            c_kv_all, k_rope_all = kv_cache.update(c_kv_new, k_rope_new)
        else:
            c_kv_all, k_rope_all = c_kv_new, k_rope_new

        total_k_len = c_kv_all.shape[1]

        # Materialize per-head k^C and v^C from compressed latent c^{KV}
        k_nope = np.einsum("bsc,hcd->bhsd", c_kv_all, self.w_uk)  # (B, H, S, d_nope)
        v_c = np.einsum("bsc,hcv->bhsv", c_kv_all, self.w_uv)  # (B, H, S, d_v)

        # Broadcast shared k^R across all heads
        k_rope_b = np.broadcast_to(
            k_rope_all[:, np.newaxis, :, :],
            (batch, self.config.n_heads, total_k_len, self.config.d_rope),
        )

        # Concatenate decoupled content + RoPE components
        q_full = np.concatenate([q_nope, q_rope], axis=-1)  # (B, H, T, d_nope + d_rope)
        k_full = np.concatenate([k_nope, k_rope_b], axis=-1)  # (B, H, S, d_nope + d_rope)

        scores = np.einsum("bhtd,bhsd->bhts", q_full, k_full) * self.scale
        causal_mask = _build_causal_mask(q_len, total_k_len, past_len)
        scores = np.where(causal_mask[np.newaxis, np.newaxis, :, :], scores, -1e30)
        attn_weights = _stable_softmax(scores, axis=-1)

        head_out = np.einsum("bhts,bhsv->bhtv", attn_weights, v_c)  # (B, H, T, d_v)
        return np.einsum("bhtv,hvm->btm", head_out, self.w_o)

    def forward_absorbed(
        self,
        x: np.ndarray,
        *,
        offset: int | None = None,
        kv_cache: MLAKVCache | None = None,
    ) -> np.ndarray:
        """Weight-absorbed path: NEVER materializes k^C or v^C.

        Computes:
            q_abs_h = q_base @ W^{UQ_UK}_h   (in latent space R^{d_c})
            scores  = (q_abs @ c_kv^T + q_rope @ k_rope^T) / sqrt(d_nope + d_rope)
            o_lat_h = attn_h @ c_kv          (in latent space R^{d_c})
            out     = sum_h o_lat_h @ W^{UV_O}_h
        """
        x = np.asarray(x, dtype=self.dtype)
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch, seq_len, d_model), got {x.shape}")
        _, q_len, _ = x.shape

        past_len = kv_cache.seq_len if kv_cache is not None else 0
        pos_offset = past_len if offset is None else offset

        q_base = self._query_base(x)  # (B, T, q_in_dim)
        # Absorbed content query directly in compressed KV latent space R^{d_c}
        q_abs = np.einsum("bti,hic->bhtc", q_base, self.w_uq_uk)  # (B, H, T, d_c)
        q_rope_raw = np.einsum("bti,hir->bhtr", q_base, self.w_qr)  # (B, H, T, d_rope)
        q_rope = apply_rope(q_rope_raw, self.cos_table, self.sin_table, offset=pos_offset)

        c_kv_new, k_rope_new = self._project_kv_latent_and_rope(x, offset=pos_offset)
        if kv_cache is not None:
            c_kv_all, k_rope_all = kv_cache.update(c_kv_new, k_rope_new)
        else:
            c_kv_all, k_rope_all = c_kv_new, k_rope_new

        total_k_len = c_kv_all.shape[1]

        # Scores directly against compressed latent c^{KV} and shared k^R
        content_scores = np.einsum("bhtc,bsc->bhts", q_abs, c_kv_all)
        rope_scores = np.einsum("bhtr,bsr->bhts", q_rope, k_rope_all)
        scores = (content_scores + rope_scores) * self.scale

        causal_mask = _build_causal_mask(q_len, total_k_len, past_len)
        scores = np.where(causal_mask[np.newaxis, np.newaxis, :, :], scores, -1e30)
        attn_weights = _stable_softmax(scores, axis=-1)

        # Latent-space weighted sum, then absorbed output projection W^{UV_O}
        o_latent = np.einsum("bhts,bsc->bhtc", attn_weights, c_kv_all)  # (B, H, T, d_c)
        return np.einsum("bhtc,hcm->btm", o_latent, self.w_uv_o)

    def decode_step_absorbed(self, x_step: np.ndarray, kv_cache: MLAKVCache) -> np.ndarray:
        """Single-token (or chunk) incremental decode using weight absorption."""
        return self.forward_absorbed(x_step, kv_cache=kv_cache)


@dataclass(slots=True)
class MLAEquivalenceResult:
    max_abs_diff_full: float
    max_abs_diff_decode: float
    allclose_full: bool
    allclose_decode: bool
    cache_nbytes: int
    expected_cache_nbytes: int


def verify_absorption_equivalence(
    config: MLAConfig | None = None,
    *,
    batch_size: int = 2,
    prefill_len: int = 8,
    decode_steps: int = 4,
    seed: int = 7,
    atol: float = 1e-10,
) -> MLAEquivalenceResult:
    """Verify numerical equivalence between materialized prefill and weight-absorbed decode."""
    cfg = config or MLAConfig()
    mla = MultiHeadLatentAttention(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    total_len = prefill_len + decode_steps
    x_full = rng.standard_normal((batch_size, total_len, cfg.d_model)).astype(cfg.np_dtype)

    out_mat_full = mla.forward_materialized(x_full)
    out_abs_full = mla.forward_absorbed(x_full)
    max_abs_diff_full = float(np.max(np.abs(out_mat_full - out_abs_full)))

    # Prefill with materialized path + populate cache, then decode token-by-token absorbed
    cache = MLAKVCache()
    prefill_out = mla.forward_materialized(x_full[:, :prefill_len, :], kv_cache=cache)
    decode_outs = [prefill_out]
    for step in range(decode_steps):
        token_x = x_full[:, prefill_len + step : prefill_len + step + 1, :]
        decode_outs.append(mla.decode_step_absorbed(token_x, kv_cache=cache))
    out_incremental = np.concatenate(decode_outs, axis=1)
    max_abs_diff_decode = float(np.max(np.abs(out_mat_full - out_incremental)))

    expected_bytes = kv_cache_bytes_mla(
        n_layers=1,
        d_c=cfg.d_c,
        d_rope=cfg.d_rope,
        seq_len=total_len,
        batch_size=batch_size,
        dtype_bytes=cfg.np_dtype.itemsize,
    )
    tol = atol if cfg.dtype == "float64" else max(atol, 1e-5)
    return MLAEquivalenceResult(
        max_abs_diff_full=max_abs_diff_full,
        max_abs_diff_decode=max_abs_diff_decode,
        allclose_full=bool(np.allclose(out_mat_full, out_abs_full, atol=tol, rtol=1e-6)),
        allclose_decode=bool(np.allclose(out_mat_full, out_incremental, atol=tol, rtol=1e-6)),
        cache_nbytes=cache.nbytes,
        expected_cache_nbytes=expected_bytes,
    )


def kv_cache_bytes_mha(
    n_layers: int,
    n_query_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = BF16_BYTES,
) -> int:
    """Contract 1: MHA KV cache footprint in bytes."""
    return 2 * n_layers * n_query_heads * head_dim * seq_len * batch_size * dtype_bytes


def kv_cache_bytes_gqa(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = BF16_BYTES,
) -> int:
    """Contract 1: GQA KV cache footprint in bytes."""
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * dtype_bytes


def kv_cache_bytes_mla(
    n_layers: int,
    d_c: int,
    d_rope: int,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = BF16_BYTES,
) -> int:
    """Contract 1: MLA KV cache footprint in bytes (compressed latent + shared RoPE key)."""
    return n_layers * (d_c + d_rope) * seq_len * batch_size * dtype_bytes


@dataclass(slots=True)
class KVFootprintRow:
    seq_len: int
    mha_bytes: int
    gqa_bytes: int
    mla_bytes: int
    mla_vs_mha_compression: float
    mla_vs_gqa_compression: float


def benchmark_kv_cache_footprint(
    *,
    seq_lens: tuple[int, ...] = (1024, 4096, 16384, 65536, 131072),
    n_layers: int = 61,
    n_query_heads: int = 128,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    d_c: int = 512,
    d_rope: int = 64,
    batch_size: int = 1,
    dtype_bytes: int = BF16_BYTES,
) -> list[KVFootprintRow]:
    """Benchmark KV-cache byte footprint for MHA vs GQA vs MLA (DeepSeek-V3 defaults)."""
    rows: list[KVFootprintRow] = []
    for seq_len in seq_lens:
        mha_b = kv_cache_bytes_mha(
            n_layers, n_query_heads, head_dim, seq_len, batch_size, dtype_bytes
        )
        gqa_b = kv_cache_bytes_gqa(
            n_layers, n_kv_heads, head_dim, seq_len, batch_size, dtype_bytes
        )
        mla_b = kv_cache_bytes_mla(n_layers, d_c, d_rope, seq_len, batch_size, dtype_bytes)
        rows.append(
            KVFootprintRow(
                seq_len=seq_len,
                mha_bytes=mha_b,
                gqa_bytes=gqa_b,
                mla_bytes=mla_b,
                mla_vs_mha_compression=mha_b / mla_b,
                mla_vs_gqa_compression=gqa_b / mla_b,
            )
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DeepSeek Multi-Head Latent Attention (MLA) equivalence & KV-cache benchmark."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[1024, 4096, 32768, 131072])
    args = parser.parse_args(argv)

    eq = verify_absorption_equivalence()
    rows = benchmark_kv_cache_footprint(seq_lens=tuple(args.seq_lens))

    if args.json:
        payload = {
            "equivalence": {
                "max_abs_diff_full": eq.max_abs_diff_full,
                "max_abs_diff_decode": eq.max_abs_diff_decode,
                "allclose_full": eq.allclose_full,
                "allclose_decode": eq.allclose_decode,
                "cache_nbytes": eq.cache_nbytes,
                "expected_cache_nbytes": eq.expected_cache_nbytes,
            },
            "kv_footprint": [
                {
                    "seq_len": r.seq_len,
                    "mha_mb": round(r.mha_bytes / (1024**2), 2),
                    "gqa_mb": round(r.gqa_bytes / (1024**2), 2),
                    "mla_mb": round(r.mla_bytes / (1024**2), 2),
                    "mla_vs_mha_compression": round(r.mla_vs_mha_compression, 2),
                    "mla_vs_gqa_compression": round(r.mla_vs_gqa_compression, 2),
                }
                for r in rows
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("=== DeepSeek MLA Equivalence Check ===")
    print(f"Full prefill vs absorbed max abs diff : {eq.max_abs_diff_full:.3e} (ok={eq.allclose_full})")
    print(f"Incremental decode absorbed max diff  : {eq.max_abs_diff_decode:.3e} (ok={eq.allclose_decode})")
    print(f"Live MLAKVCache bytes                 : {eq.cache_nbytes} (expected {eq.expected_cache_nbytes})")
    print()
    print("=== KV Cache Footprint (61L, 128Q/8KV heads, d_h=128, d_c=512, d_rope=64, BF16) ===")
    print(f"{'SeqLen':>8} | {'MHA (MiB)':>10} | {'GQA (MiB)':>10} | {'MLA (MiB)':>10} | {'vs MHA':>8} | {'vs GQA':>8}")
    print("-" * 68)
    for r in rows:
        print(
            f"{r.seq_len:8d} | {r.mha_bytes / (1024**2):10.2f} | {r.gqa_bytes / (1024**2):10.2f} | "
            f"{r.mla_bytes / (1024**2):10.2f} | {r.mla_vs_mha_compression:7.2f}x | {r.mla_vs_gqa_compression:7.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
