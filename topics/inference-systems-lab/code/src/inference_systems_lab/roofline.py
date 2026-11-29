"""Analytical and empirical roofline & KV-cache memory modeling for LLM serving.

Implements exact Contract 1 KV-cache / recurrent-state byte accounting across:
- MHA (Multi-Head Attention)
- GQA (Grouped-Query Attention)
- MLA (DeepSeek-V2/V3 Multi-Head Latent Attention with decoupled RoPE)
- Hybrid Gated DeltaNet + Full Attention (O(1)-in-S recurrent state + linear-in-S KV)

Also provides prefill vs. decode roofline analysis, exact batch-size crossover B*,
VRAM capacity max batch size B_max(S), and a genuine pure-NumPy GEMV vs. GEMM
micro-benchmark demonstrating the memory-bound to compute-bound knee.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

BF16_BYTES: int = 2
AttentionType = Literal["mha", "gqa", "mla", "hybrid_deltanet"]


@dataclass(slots=True)
class HardwareSpec:
    """Accelerator compute, memory bandwidth, and VRAM profile."""

    name: str
    peak_flops: float
    memory_bandwidth_bytes_per_s: float
    vram_bytes: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.peak_flops) or self.peak_flops <= 0.0:
            raise ValueError(f"peak_flops must be finite and > 0, got {self.peak_flops}")
        if (
            not math.isfinite(self.memory_bandwidth_bytes_per_s)
            or self.memory_bandwidth_bytes_per_s <= 0.0
        ):
            raise ValueError(
                "memory_bandwidth_bytes_per_s must be finite and > 0, "
                f"got {self.memory_bandwidth_bytes_per_s}"
            )
        if self.vram_bytes <= 0:
            raise ValueError(f"vram_bytes must be > 0, got {self.vram_bytes}")

    @property
    def ridge_point(self) -> float:
        """Critical arithmetic intensity (FLOPs / byte) separating memory- and compute-bound."""
        return self.peak_flops / self.memory_bandwidth_bytes_per_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "peak_flops": self.peak_flops,
            "memory_bandwidth_bytes_per_s": self.memory_bandwidth_bytes_per_s,
            "vram_bytes": self.vram_bytes,
            "ridge_point": self.ridge_point,
        }


H100_SXM = HardwareSpec(
    name="H100 SXM",
    peak_flops=989e12,
    memory_bandwidth_bytes_per_s=3.35e12,
    vram_bytes=80 * (1024**3),
)

A100_80GB = HardwareSpec(
    name="A100 80GB",
    peak_flops=312e12,
    memory_bandwidth_bytes_per_s=2.0e12,
    vram_bytes=80 * (1024**3),
)

RTX_4090 = HardwareSpec(
    name="RTX 4090",
    peak_flops=165e12,
    memory_bandwidth_bytes_per_s=1.008e12,
    vram_bytes=24 * (1024**3),
)

HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    "h100_sxm": H100_SXM,
    "a100_80gb": A100_80GB,
    "rtx_4090": RTX_4090,
}


@dataclass(slots=True)
class ArchitectureSpec:
    """LLM architecture specification for KV-cache and roofline analysis."""

    name: str
    attention_type: AttentionType
    n_layers: int
    d_model: int
    n_query_heads: int
    head_dim: int
    n_kv_heads: int
    total_params: int
    active_params: int
    weight_dtype_bytes: int = BF16_BYTES
    kv_dtype_bytes: int = BF16_BYTES
    d_c: int = 0
    d_rope: int = 0
    n_linear_layers: int = 0
    n_linear_heads: int = 0
    d_k: int = 0
    d_v: int = 0
    state_dtype_bytes: int = BF16_BYTES

    def __post_init__(self) -> None:
        valid_types = ("mha", "gqa", "mla", "hybrid_deltanet")
        if self.attention_type not in valid_types:
            raise ValueError(
                f"attention_type must be one of {valid_types}, got {self.attention_type!r}"
            )
        if self.n_layers <= 0 or self.d_model <= 0 or self.n_query_heads <= 0 or self.head_dim <= 0:
            raise ValueError("n_layers, d_model, n_query_heads, and head_dim must be > 0")
        if self.n_kv_heads <= 0:
            raise ValueError("n_kv_heads must be > 0")
        if self.total_params <= 0 or self.active_params <= 0:
            raise ValueError("total_params and active_params must be > 0")
        if self.active_params > self.total_params:
            raise ValueError("active_params cannot exceed total_params")
        if self.weight_dtype_bytes <= 0 or self.kv_dtype_bytes <= 0 or self.state_dtype_bytes <= 0:
            raise ValueError("dtype byte widths must be > 0")
        if self.attention_type == "mla":
            if self.d_c <= 0 or self.d_rope < 0:
                raise ValueError("MLA requires d_c > 0 and d_rope >= 0")
        if self.attention_type == "hybrid_deltanet":
            if self.n_linear_layers <= 0 or self.n_linear_layers > self.n_layers:
                raise ValueError("hybrid_deltanet requires 0 < n_linear_layers <= n_layers")
            if self.n_linear_heads <= 0 or self.d_k <= 0 or self.d_v <= 0:
                raise ValueError("hybrid_deltanet requires n_linear_heads > 0, d_k > 0, d_v > 0")

    @property
    def n_attn_layers(self) -> int:
        if self.attention_type == "hybrid_deltanet":
            return self.n_layers - self.n_linear_layers
        return self.n_layers

    @property
    def total_weight_bytes(self) -> int:
        return self.total_params * self.weight_dtype_bytes

    @property
    def active_weight_bytes(self) -> int:
        return self.active_params * self.weight_dtype_bytes

    @property
    def d_attn(self) -> int:
        return self.n_query_heads * self.head_dim

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "attention_type": self.attention_type,
            "n_layers": self.n_layers,
            "n_attn_layers": self.n_attn_layers,
            "n_linear_layers": self.n_linear_layers,
            "d_model": self.d_model,
            "n_query_heads": self.n_query_heads,
            "head_dim": self.head_dim,
            "n_kv_heads": self.n_kv_heads,
            "total_params": self.total_params,
            "active_params": self.active_params,
            "weight_dtype_bytes": self.weight_dtype_bytes,
            "kv_dtype_bytes": self.kv_dtype_bytes,
            "d_c": self.d_c,
            "d_rope": self.d_rope,
            "n_linear_heads": self.n_linear_heads,
            "d_k": self.d_k,
            "d_v": self.d_v,
            "state_dtype_bytes": self.state_dtype_bytes,
        }


MODEL_PRESETS: dict[str, ArchitectureSpec] = {
    "mha_7b": ArchitectureSpec(
        name="MHA-7B (Llama-2-7B style)",
        attention_type="mha",
        n_layers=32,
        d_model=4096,
        n_query_heads=32,
        head_dim=128,
        n_kv_heads=32,
        total_params=7_000_000_000,
        active_params=7_000_000_000,
    ),
    "llama3_8b_gqa": ArchitectureSpec(
        name="Llama-3-8B (GQA)",
        attention_type="gqa",
        n_layers=32,
        d_model=4096,
        n_query_heads=32,
        head_dim=128,
        n_kv_heads=8,
        total_params=8_030_000_000,
        active_params=8_030_000_000,
    ),
    "llama3_70b_gqa": ArchitectureSpec(
        name="Llama-3-70B (GQA)",
        attention_type="gqa",
        n_layers=80,
        d_model=8192,
        n_query_heads=64,
        head_dim=128,
        n_kv_heads=8,
        total_params=70_600_000_000,
        active_params=70_600_000_000,
    ),
    "qwen3_32b_gqa": ArchitectureSpec(
        name="Qwen3-32B (GQA)",
        attention_type="gqa",
        n_layers=64,
        d_model=5120,
        n_query_heads=64,
        head_dim=128,
        n_kv_heads=8,
        total_params=32_800_000_000,
        active_params=32_800_000_000,
    ),
    "deepseek_v3_mla": ArchitectureSpec(
        name="DeepSeek-V3 (MLA + MoE)",
        attention_type="mla",
        n_layers=61,
        d_model=7168,
        n_query_heads=128,
        head_dim=128,
        n_kv_heads=128,
        total_params=671_000_000_000,
        active_params=37_000_000_000,
        d_c=512,
        d_rope=64,
    ),
    "hybrid_deltanet_3to1": ArchitectureSpec(
        name="Hybrid-8B (3:1 Gated DeltaNet + GQA)",
        attention_type="hybrid_deltanet",
        n_layers=32,
        d_model=4096,
        n_query_heads=32,
        head_dim=128,
        n_kv_heads=8,
        total_params=8_000_000_000,
        active_params=8_000_000_000,
        n_linear_layers=24,
        n_linear_heads=32,
        d_k=128,
        d_v=128,
    ),
}


# ---------------------------------------------------------------------------
# Contract 1: Exact KV-Cache & Recurrent-State Byte Accounting
# ---------------------------------------------------------------------------


def kv_cache_bytes_mha(
    n_layers: int,
    n_query_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = BF16_BYTES,
) -> int:
    """Exact MHA KV-cache footprint in bytes (Contract 1)."""
    if seq_len < 0 or batch_size < 0:
        raise ValueError("seq_len and batch_size must be >= 0")
    return 2 * n_layers * n_query_heads * head_dim * seq_len * batch_size * dtype_bytes


def kv_cache_bytes_gqa(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = BF16_BYTES,
) -> int:
    """Exact GQA KV-cache footprint in bytes (Contract 1)."""
    if seq_len < 0 or batch_size < 0:
        raise ValueError("seq_len and batch_size must be >= 0")
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * dtype_bytes


def kv_cache_bytes_mla(
    n_layers: int,
    d_c: int,
    d_rope: int,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = BF16_BYTES,
) -> int:
    """Exact DeepSeek MLA compressed KV + decoupled RoPE cache bytes (Contract 1)."""
    if seq_len < 0 or batch_size < 0:
        raise ValueError("seq_len and batch_size must be >= 0")
    return n_layers * (d_c + d_rope) * seq_len * batch_size * dtype_bytes


def kv_cache_bytes_hybrid_deltanet(
    n_linear_layers: int,
    n_linear_heads: int,
    d_k: int,
    d_v: int,
    n_attn_layers: int,
    kv_attn_bytes_per_layer_per_token: int,
    seq_len: int,
    batch_size: int = 1,
    state_dtype_bytes: int = BF16_BYTES,
) -> int:
    """Exact Hybrid Gated DeltaNet + Full Attention state + KV bytes (Contract 1).

    Linear layers hold an O(1)-in-seq_len recurrent state S_t of shape
    (n_linear_heads, d_k, d_v) per sequence; attention layers hold standard KV cache.
    """
    if seq_len < 0 or batch_size < 0:
        raise ValueError("seq_len and batch_size must be >= 0")
    linear_state_bytes = (
        n_linear_layers * n_linear_heads * d_k * d_v * batch_size * state_dtype_bytes
    )
    attn_kv_bytes = n_attn_layers * kv_attn_bytes_per_layer_per_token * seq_len * batch_size
    return linear_state_bytes + attn_kv_bytes


def kv_cache_bytes(
    model: ArchitectureSpec,
    seq_len: int,
    batch_size: int = 1,
) -> int:
    """Unified KV-cache / recurrent-state byte accounting dispatching to Contract 1."""
    if model.attention_type == "mha":
        return kv_cache_bytes_mha(
            n_layers=model.n_layers,
            n_query_heads=model.n_query_heads,
            head_dim=model.head_dim,
            seq_len=seq_len,
            batch_size=batch_size,
            dtype_bytes=model.kv_dtype_bytes,
        )
    if model.attention_type == "gqa":
        return kv_cache_bytes_gqa(
            n_layers=model.n_layers,
            n_kv_heads=model.n_kv_heads,
            head_dim=model.head_dim,
            seq_len=seq_len,
            batch_size=batch_size,
            dtype_bytes=model.kv_dtype_bytes,
        )
    if model.attention_type == "mla":
        return kv_cache_bytes_mla(
            n_layers=model.n_layers,
            d_c=model.d_c,
            d_rope=model.d_rope,
            seq_len=seq_len,
            batch_size=batch_size,
            dtype_bytes=model.kv_dtype_bytes,
        )
    if model.attention_type == "hybrid_deltanet":
        kv_per_layer_per_token = 2 * model.n_kv_heads * model.head_dim * model.kv_dtype_bytes
        return kv_cache_bytes_hybrid_deltanet(
            n_linear_layers=model.n_linear_layers,
            n_linear_heads=model.n_linear_heads,
            d_k=model.d_k,
            d_v=model.d_v,
            n_attn_layers=model.n_attn_layers,
            kv_attn_bytes_per_layer_per_token=kv_per_layer_per_token,
            seq_len=seq_len,
            batch_size=batch_size,
            state_dtype_bytes=model.state_dtype_bytes,
        )
    raise ValueError(f"Unsupported attention_type: {model.attention_type!r}")


# ---------------------------------------------------------------------------
# Prefill & Decode Roofline Analysis
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RooflineAnalysis:
    """Result of an analytical roofline evaluation for prefill or decode."""

    phase: Literal["prefill", "decode"]
    model_name: str
    hardware_name: str
    batch_size: int
    seq_len: int
    cached_prefix_len: int
    uncached_tokens: int
    flops: float
    bytes_transferred: int
    arithmetic_intensity: float
    ridge_point: float
    regime: Literal["compute_bound", "memory_bound", "cached"]
    compute_time_s: float
    memory_time_s: float
    latency_s: float
    tokens_per_s: float
    achieved_flops: float
    mfu: float
    kv_cache_bytes: int
    fits_in_vram: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "model_name": self.model_name,
            "hardware_name": self.hardware_name,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "cached_prefix_len": self.cached_prefix_len,
            "uncached_tokens": self.uncached_tokens,
            "flops": self.flops,
            "bytes_transferred": self.bytes_transferred,
            "arithmetic_intensity": self.arithmetic_intensity,
            "ridge_point": self.ridge_point,
            "regime": self.regime,
            "compute_time_s": self.compute_time_s,
            "memory_time_s": self.memory_time_s,
            "latency_s": self.latency_s,
            "tokens_per_s": self.tokens_per_s,
            "achieved_flops": self.achieved_flops,
            "mfu": self.mfu,
            "kv_cache_bytes": self.kv_cache_bytes,
            "fits_in_vram": self.fits_in_vram,
        }


def analyze_prefill(
    model: ArchitectureSpec,
    hw: HardwareSpec,
    batch_size: int,
    seq_len: int,
    cached_prefix_len: int = 0,
) -> RooflineAnalysis:
    """Analyze prefill roofline for batch_size sequences of length seq_len.

    When cached_prefix_len > 0 (e.g., via Radix Tree prefix caching), only the
    uncached suffix U = seq_len - cached_prefix_len undergoes linear projections
    and causal attention (attending over the cached prefix + causal suffix).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if cached_prefix_len < 0 or cached_prefix_len > seq_len:
        raise ValueError(
            f"cached_prefix_len must be in [0, {seq_len}], got {cached_prefix_len}"
        )

    uncached = seq_len - cached_prefix_len
    total_kv_bytes = kv_cache_bytes(model, seq_len=seq_len, batch_size=batch_size)
    fits_in_vram = (model.total_weight_bytes + total_kv_bytes) <= hw.vram_bytes

    if uncached == 0:
        return RooflineAnalysis(
            phase="prefill",
            model_name=model.name,
            hardware_name=hw.name,
            batch_size=batch_size,
            seq_len=seq_len,
            cached_prefix_len=cached_prefix_len,
            uncached_tokens=0,
            flops=0.0,
            bytes_transferred=0,
            arithmetic_intensity=0.0,
            ridge_point=hw.ridge_point,
            regime="cached",
            compute_time_s=0.0,
            memory_time_s=0.0,
            latency_s=0.0,
            tokens_per_s=0.0,
            achieved_flops=0.0,
            mfu=0.0,
            kv_cache_bytes=total_kv_bytes,
            fits_in_vram=fits_in_vram,
        )

    # FLOPs: projections + FFN on uncached suffix + causal attention + linear recurrence
    proj_ffn_flops = 2.0 * model.active_params * batch_size * uncached
    # U suffix queries attend to P cached prefix tokens (full U*P) + causal U*U/2 triangle
    attn_flops = (
        2.0
        * model.n_attn_layers
        * model.d_attn
        * batch_size
        * (2.0 * uncached * cached_prefix_len + uncached * uncached)
    )
    linear_flops = (
        4.0
        * model.n_linear_layers
        * model.n_linear_heads
        * model.d_k
        * model.d_v
        * batch_size
        * uncached
    )
    flops = proj_ffn_flops + attn_flops + linear_flops

    # Memory traffic: read active weights once + cached KV read / suffix KV write + activations
    activation_bytes = 2 * batch_size * uncached * model.d_model * model.weight_dtype_bytes
    bytes_transferred = model.active_weight_bytes + total_kv_bytes + activation_bytes

    ai = flops / bytes_transferred
    compute_time_s = flops / hw.peak_flops
    memory_time_s = bytes_transferred / hw.memory_bandwidth_bytes_per_s
    latency_s = max(compute_time_s, memory_time_s)
    regime: Literal["compute_bound", "memory_bound"] = (
        "compute_bound" if ai >= hw.ridge_point else "memory_bound"
    )
    tokens_per_s = (batch_size * uncached) / latency_s
    achieved_flops = flops / latency_s
    mfu = achieved_flops / hw.peak_flops

    return RooflineAnalysis(
        phase="prefill",
        model_name=model.name,
        hardware_name=hw.name,
        batch_size=batch_size,
        seq_len=seq_len,
        cached_prefix_len=cached_prefix_len,
        uncached_tokens=uncached,
        flops=flops,
        bytes_transferred=bytes_transferred,
        arithmetic_intensity=ai,
        ridge_point=hw.ridge_point,
        regime=regime,
        compute_time_s=compute_time_s,
        memory_time_s=memory_time_s,
        latency_s=latency_s,
        tokens_per_s=tokens_per_s,
        achieved_flops=achieved_flops,
        mfu=mfu,
        kv_cache_bytes=total_kv_bytes,
        fits_in_vram=fits_in_vram,
    )


def _decode_per_seq_flops(model: ArchitectureSpec, seq_len: int) -> float:
    """FLOPs per sequence for a single autoregressive decode step at context seq_len."""
    proj_ffn = 2.0 * model.active_params
    attn = 4.0 * model.n_attn_layers * model.d_attn * seq_len
    linear = 4.0 * model.n_linear_layers * model.n_linear_heads * model.d_k * model.d_v
    return proj_ffn + attn + linear


def analyze_decode(
    model: ArchitectureSpec,
    hw: HardwareSpec,
    batch_size: int,
    seq_len: int,
) -> RooflineAnalysis:
    """Analyze single-step decode roofline for batch_size sequences at context seq_len."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")

    flops = batch_size * _decode_per_seq_flops(model, seq_len)
    total_kv_bytes = kv_cache_bytes(model, seq_len=seq_len, batch_size=batch_size)
    # Active weights are read once from HBM and amortized across batch_size; KV is read per seq
    bytes_transferred = model.active_weight_bytes + total_kv_bytes

    ai = flops / bytes_transferred
    compute_time_s = flops / hw.peak_flops
    memory_time_s = bytes_transferred / hw.memory_bandwidth_bytes_per_s
    latency_s = max(compute_time_s, memory_time_s)
    regime: Literal["compute_bound", "memory_bound"] = (
        "compute_bound" if ai >= hw.ridge_point else "memory_bound"
    )
    tokens_per_s = batch_size / latency_s
    achieved_flops = flops / latency_s
    mfu = achieved_flops / hw.peak_flops
    fits_in_vram = (model.total_weight_bytes + total_kv_bytes) <= hw.vram_bytes

    return RooflineAnalysis(
        phase="decode",
        model_name=model.name,
        hardware_name=hw.name,
        batch_size=batch_size,
        seq_len=seq_len,
        cached_prefix_len=seq_len,
        uncached_tokens=1,
        flops=flops,
        bytes_transferred=bytes_transferred,
        arithmetic_intensity=ai,
        ridge_point=hw.ridge_point,
        regime=regime,
        compute_time_s=compute_time_s,
        memory_time_s=memory_time_s,
        latency_s=latency_s,
        tokens_per_s=tokens_per_s,
        achieved_flops=achieved_flops,
        mfu=mfu,
        kv_cache_bytes=total_kv_bytes,
        fits_in_vram=fits_in_vram,
    )


def batch_size_crossover(
    model: ArchitectureSpec,
    hw: HardwareSpec,
    seq_len: int,
) -> float:
    """Exact analytical batch size B* where decode reaches hw.ridge_point.

    Solves: (B * f1(S)) / (W + B * k1(S)) = I_ridge
         => B* = (I_ridge * W) / (f1(S) - I_ridge * k1(S))

    Returns math.inf if f1(S) <= I_ridge * k1(S), meaning decode remains
    memory-bandwidth-bound at every batch size due to KV-cache bandwidth pressure.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    f1 = _decode_per_seq_flops(model, seq_len)
    k1 = float(kv_cache_bytes(model, seq_len=seq_len, batch_size=1))
    ridge = hw.ridge_point
    denom = f1 - ridge * k1
    if denom <= 0.0:
        return math.inf
    return (ridge * model.active_weight_bytes) / denom


def max_vram_batch_size(
    model: ArchitectureSpec,
    hw: HardwareSpec,
    seq_len: int,
    reserve_fraction: float = 0.05,
) -> int:
    """Maximum batch size B_max(S) that fits in VRAM alongside model weights."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if not (0.0 <= reserve_fraction < 1.0):
        raise ValueError(f"reserve_fraction must be in [0, 1), got {reserve_fraction}")
    usable_vram = int(hw.vram_bytes * (1.0 - reserve_fraction))
    available_for_kv = usable_vram - model.total_weight_bytes
    if available_for_kv <= 0:
        return 0
    kv_per_seq = kv_cache_bytes(model, seq_len=seq_len, batch_size=1)
    if kv_per_seq <= 0:
        return 0
    return available_for_kv // kv_per_seq


def compare_kv_footprints(
    models: Sequence[ArchitectureSpec],
    seq_lengths: Sequence[int],
    batch_size: int = 1,
) -> list[dict[str, Any]]:
    """Compare KV-cache / recurrent-state byte footprints across models and sequence lengths."""
    if batch_size < 0:
        raise ValueError(f"batch_size must be >= 0, got {batch_size}")
    rows: list[dict[str, Any]] = []
    for model in models:
        for seq_len in seq_lengths:
            n_bytes = kv_cache_bytes(model, seq_len=seq_len, batch_size=batch_size)
            rows.append(
                {
                    "model": model.name,
                    "attention_type": model.attention_type,
                    "seq_len": seq_len,
                    "batch_size": batch_size,
                    "kv_bytes": n_bytes,
                    "kv_mib": n_bytes / (1024**2),
                    "bytes_per_token": (
                        n_bytes / (seq_len * batch_size)
                        if (seq_len > 0 and batch_size > 0)
                        else 0.0
                    ),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Empirical Pure-NumPy GEMV vs GEMM Roofline Micro-Benchmark
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GemmBenchmarkPoint:
    """Empirical timing point for X @ W with shape (batch_size, in_dim) @ (in_dim, out_dim)."""

    batch_size: int
    in_dim: int
    out_dim: int
    flops: int
    bytes_transferred: int
    arithmetic_intensity: float
    latency_s: float
    achieved_gflops: float
    achieved_gb_per_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "flops": self.flops,
            "bytes_transferred": self.bytes_transferred,
            "arithmetic_intensity": self.arithmetic_intensity,
            "latency_s": self.latency_s,
            "achieved_gflops": self.achieved_gflops,
            "achieved_gb_per_s": self.achieved_gb_per_s,
        }


def benchmark_gemv_vs_gemm(
    in_dim: int = 1024,
    out_dim: int = 1024,
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128),
    repeats: int = 5,
    dtype: Any = np.float32,
    seed: int = 0,
) -> list[GemmBenchmarkPoint]:
    """Run genuine timed NumPy GEMV (B=1) vs GEMM (B>1) matmuls to expose the roofline knee."""
    if in_dim <= 0 or out_dim <= 0 or repeats <= 0:
        raise ValueError("in_dim, out_dim, and repeats must be > 0")
    rng = np.random.default_rng(seed)
    np_dtype = np.dtype(dtype)
    dtype_bytes = int(np_dtype.itemsize)
    weight = rng.standard_normal((in_dim, out_dim)).astype(np_dtype)

    points: list[GemmBenchmarkPoint] = []
    for batch_size in batch_sizes:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        x = rng.standard_normal((batch_size, in_dim)).astype(np_dtype)
        # Warmup
        _ = x @ weight

        timings: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = x @ weight
            t1 = time.perf_counter()
            # Keep result live
            if out.shape != (batch_size, out_dim):
                raise RuntimeError("Unexpected matmul output shape")
            timings.append(t1 - t0)

        latency_s = float(np.min(timings))
        latency_s = max(latency_s, 1e-12)
        flops = 2 * batch_size * in_dim * out_dim
        bytes_transferred = (batch_size * in_dim + in_dim * out_dim + batch_size * out_dim) * dtype_bytes
        ai = flops / bytes_transferred
        achieved_gflops = (flops / latency_s) / 1e9
        achieved_gb_per_s = (bytes_transferred / latency_s) / 1e9

        points.append(
            GemmBenchmarkPoint(
                batch_size=batch_size,
                in_dim=in_dim,
                out_dim=out_dim,
                flops=flops,
                bytes_transferred=bytes_transferred,
                arithmetic_intensity=ai,
                latency_s=latency_s,
                achieved_gflops=achieved_gflops,
                achieved_gb_per_s=achieved_gb_per_s,
            )
        )
    return points
