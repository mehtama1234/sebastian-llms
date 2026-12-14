"""Zero-GPU PyTorch Programmable Latent Context Lab (MIT CSAIL 2612.15697v1).

Implements Sovereign Agent OS v7 Pillar 2:
- 100% frozen compact GQA Transformer backbone (`FrozenLatentTransformer`)
  verified by SHA-256 parameter digest before and after encoder training.
- All 3 MIT CSAIL Activation Context write modes via lightweight trainable
  sub-model encoders:
    1. `input_embedding` — latent prefix tokens written to input embeddings
    2. `hidden_residual` — latent residual deltas injected into intermediate layers
    3. `all_layer_kv`    — directly ingested all-layer Key-Value cache pairs
- Fail-closed Dual-Channel Provenance Envelope (`LatentContextReceipt` +
  `PolicyEnvelope` + `verify_latent_context`) pairing opaque latent tensors
  with a human-readable summary projection and SHA-256 digests.
- Deterministic CPU PyTorch benchmark (`seed=42` + refutation `seed=137`)
  comparing `text_truncation` vs all 3 write modes across 3 workloads:
    (a) `retrieval_compression`
    (b) `trajectory_resumption` (real CPU compaction speedup + accuracy)
    (c) `multi_agent_synthesis`

All PyTorch imports are lazy so pure-NumPy environments remain unbroken.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

from .torch_model import TorchAvailability, _require_torch, check_torch

SCHEMA_VERSION = "activation-context-benchmark.v1"
WRITE_MODES: tuple[str, ...] = (
    "input_embedding",
    "hidden_residual",
    "all_layer_kv",
)
BASELINE_MODE = "text_truncation"
ALL_MODES: tuple[str, ...] = (BASELINE_MODE, *WRITE_MODES)

# Token vocabulary layout (vocab_size = 128)
#   0..15  : retrieval keys / state / subagent markers
#  16..31  : phase / status / verifier markers
#  32..47  : retrieval value tokens (16 classes; workload 1 uses 0..7 -> 32..39)
#  48..55  : trajectory resumption action tokens (8 classes)
#  56..59  : multi-agent subagent index tokens (4 classes)
#  60..63  : multi-agent final-answer plausibility tokens (60=plausible, 61..63=rejected)
#  64..79  : filler / distractor tokens
#  80      : QUERY_TOK (retrieval)
#  81      : RESUME_TOK (trajectory resumption)
#  82      : SYNTH_TOK (multi-agent synthesis)
#  83      : VERIFIER_PASS_TOK
#  84      : VERIFIER_FAIL_TOK
#  85..95  : reasoning step tokens
#  96..127 : reserved / padding
QUERY_TOK = 80
RESUME_TOK = 81
SYNTH_TOK = 82
VERIFIER_PASS_TOK = 83
VERIFIER_FAIL_TOK = 84
PLAUSIBLE_ANS_TOK = 60
REJECTED_ANS_TOKS = (61, 62, 63)


class LatentTamperError(ValueError):
    """Fail-closed error raised when a latent context fails provenance or policy checks."""


@dataclass(frozen=True, slots=True)
class FrozenBackboneConfig:
    vocab_size: int = 128
    max_seq_len: int = 128
    d_model: int = 32
    n_layers: int = 3
    n_query_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 8
    ffn_hidden_dim: int = 64
    latent_slots: int = 4

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PolicyEnvelope:
    policy_id: str = "sovereign-v7-latent-default"
    allowed_write_modes: tuple[str, ...] = WRITE_MODES
    max_latent_slots: int = 8
    require_human_summary: bool = True
    allow_cross_backbone_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "allowed_write_modes": list(self.allowed_write_modes),
            "max_latent_slots": self.max_latent_slots,
            "require_human_summary": self.require_human_summary,
            "allow_cross_backbone_replay": self.allow_cross_backbone_replay,
        }

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class LatentContextReceipt:
    receipt_id: str
    write_mode: str
    source_sha256: str
    latent_tensor_sha256: str
    compression_ratio: float
    raw_token_count: int
    latent_slot_count: int
    backbone_sha256: str
    policy_envelope_digest: str
    human_summary_projection: str
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CompiledActivationContext:
    write_mode: str
    payload: Any
    receipt: LatentContextReceipt


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def compute_source_sha256(source_tokens: Any) -> str:
    """Compute canonical SHA-256 digest of source tokens (Tensor, list, tuple, bytes, or str)."""
    hasher = hashlib.sha256()
    if isinstance(source_tokens, bytes):
        hasher.update(b"bytes:")
        hasher.update(source_tokens)
        return hasher.hexdigest()
    if isinstance(source_tokens, str):
        hasher.update(b"str:")
        hasher.update(source_tokens.encode("utf-8"))
        return hasher.hexdigest()
    if hasattr(source_tokens, "detach") and hasattr(source_tokens, "cpu"):
        import numpy as np

        arr = np.ascontiguousarray(source_tokens.detach().cpu().numpy(), dtype="<i8")
        hasher.update(f"tensor:{arr.shape}:".encode("utf-8"))
        hasher.update(arr.tobytes())
        return hasher.hexdigest()
    import numpy as np

    arr = np.ascontiguousarray(np.asarray(source_tokens, dtype="<i8"))
    hasher.update(f"seq:{arr.shape}:".encode("utf-8"))
    hasher.update(arr.tobytes())
    return hasher.hexdigest()


def _iter_payload_tensors(payload: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten payload tensors into deterministic sorted `(key, tensor)` pairs."""
    if isinstance(payload, dict):
        items: list[tuple[str, Any]] = []
        for k in sorted(payload.keys(), key=lambda x: (str(type(x)), str(x))):
            key_str = f"{prefix}.{k}" if prefix else str(k)
            items.extend(_iter_payload_tensors(payload[k], prefix=key_str))
        return items
    if isinstance(payload, (tuple, list)):
        items = []
        for idx, item in enumerate(payload):
            key_str = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            items.extend(_iter_payload_tensors(item, prefix=key_str))
        return items
    return [(prefix or "tensor", payload)]


def compute_latent_tensor_sha256(payload: Any) -> str:
    """Compute canonical SHA-256 over float32 little-endian bytes of all latent tensors."""
    import numpy as np

    hasher = hashlib.sha256()
    pairs = _iter_payload_tensors(payload)
    if not pairs:
        raise LatentTamperError("Latent payload contains no tensors.")
    for key, tensor in pairs:
        if hasattr(tensor, "detach") and hasattr(tensor, "cpu"):
            arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4")
        else:
            arr = np.ascontiguousarray(np.asarray(tensor, dtype="<f4"))
        hasher.update(f"{key}:{arr.shape}:".encode("utf-8"))
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def verify_latent_context(
    packet: CompiledActivationContext,
    *,
    expected_backbone_sha256: str,
    policy: PolicyEnvelope,
    source_tokens: Any | None = None,
) -> bool:
    """Fail-closed Dual-Channel Provenance verification for a compiled Activation Context."""
    receipt = packet.receipt

    if packet.write_mode != receipt.write_mode:
        raise LatentTamperError(
            f"Write mode mismatch: packet={packet.write_mode!r} vs receipt={receipt.write_mode!r}"
        )
    if packet.write_mode not in WRITE_MODES:
        raise LatentTamperError(f"Unsupported write mode: {packet.write_mode!r}")
    if packet.write_mode not in policy.allowed_write_modes:
        raise LatentTamperError(
            f"Write mode {packet.write_mode!r} is disallowed by policy {policy.policy_id!r}"
        )
    if receipt.latent_slot_count <= 0 or receipt.latent_slot_count > policy.max_latent_slots:
        raise LatentTamperError(
            f"Latent slot count {receipt.latent_slot_count} violates policy max {policy.max_latent_slots}"
        )
    if receipt.policy_envelope_digest != policy.digest():
        raise LatentTamperError(
            f"Policy envelope digest mismatch: receipt={receipt.policy_envelope_digest} vs expected={policy.digest()}"
        )
    if not policy.allow_cross_backbone_replay and receipt.backbone_sha256 != expected_backbone_sha256:
        raise LatentTamperError(
            f"Backbone digest mismatch (cross-backbone replay blocked): "
            f"receipt={receipt.backbone_sha256} vs expected={expected_backbone_sha256}"
        )
    if policy.require_human_summary and not receipt.human_summary_projection.strip():
        raise LatentTamperError("Missing required human_summary_projection in LatentContextReceipt")

    actual_tensor_sha = compute_latent_tensor_sha256(packet.payload)
    if actual_tensor_sha != receipt.latent_tensor_sha256:
        raise LatentTamperError(
            f"Latent tensor tamper detected: computed={actual_tensor_sha} vs receipt={receipt.latent_tensor_sha256}"
        )

    if source_tokens is not None:
        actual_source_sha = compute_source_sha256(source_tokens)
        if actual_source_sha != receipt.source_sha256:
            raise LatentTamperError(
                f"Source token tamper detected: computed={actual_source_sha} vs receipt={receipt.source_sha256}"
            )

    return True


def _build_torch_components():
    """Lazily define PyTorch modules for FrozenLatentTransformer and the 3 write-mode encoders."""
    torch, nn, F = _require_torch()
    import numpy as np

    def _repeat_kv(x, repeats: int):
        if repeats == 1:
            return x
        return torch.repeat_interleave(x, repeats, dim=1)

    class GQAAttentionBlock(nn.Module):
        def __init__(self, cfg: FrozenBackboneConfig):
            super().__init__()
            self.d_model = cfg.d_model
            self.n_q_heads = cfg.n_query_heads
            self.n_kv_heads = cfg.n_kv_heads
            self.head_dim = cfg.head_dim
            self.kv_repeats = cfg.n_query_heads // cfg.n_kv_heads

            self.norm1 = nn.LayerNorm(cfg.d_model)
            self.q_proj = nn.Linear(cfg.d_model, cfg.n_query_heads * cfg.head_dim, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
            self.o_proj = nn.Linear(cfg.n_query_heads * cfg.head_dim, cfg.d_model, bias=False)

            self.norm2 = nn.LayerNorm(cfg.d_model)
            self.ffn_up = nn.Linear(cfg.d_model, cfg.ffn_hidden_dim, bias=False)
            self.ffn_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden_dim, bias=False)
            self.ffn_down = nn.Linear(cfg.ffn_hidden_dim, cfg.d_model, bias=False)

        def forward(
            self,
            x,
            *,
            prefix_kv: tuple[Any, Any] | None = None,
            residual_delta: Any | None = None,
            prefix_token_count: int = 0,
        ):
            if residual_delta is not None:
                x = x + residual_delta

            bsz, seq_len, _ = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(bsz, seq_len, self.n_q_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

            kv_prefix_len = 0
            if prefix_kv is not None:
                k_pre, v_pre = prefix_kv
                kv_prefix_len = int(k_pre.shape[2])
                k = torch.cat([k_pre, k], dim=2)
                v = torch.cat([v_pre, v], dim=2)

            k_rep = _repeat_kv(k, self.kv_repeats)
            v_rep = _repeat_kv(v, self.kv_repeats)

            total_k_len = k_rep.shape[2]
            scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # Causal mask: every query position attends to all prefix slots (both
            # input_embedding prefix tokens and all_layer_kv prefix entries) plus causal query positions.
            q_idx = torch.arange(seq_len, device=x.device).unsqueeze(1)
            k_idx = torch.arange(total_k_len, device=x.device).unsqueeze(0)
            if kv_prefix_len > 0:
                # k_idx < kv_prefix_len are always visible; remaining positions correspond to query positions
                causal_mask = (k_idx >= kv_prefix_len) & ((k_idx - kv_prefix_len) > q_idx)
            elif prefix_token_count > 0:
                # First prefix_token_count positions can attend to each other bidirectionally;
                # query tokens attend to all prefix tokens + causal query positions.
                causal_mask = (k_idx >= prefix_token_count) & (k_idx > q_idx)
            else:
                causal_mask = k_idx > q_idx

            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_rep)
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_q_heads * self.head_dim)
            x = x + self.o_proj(out)

            h2 = self.norm2(x)
            ffn_out = self.ffn_down(F.silu(self.ffn_gate(h2)) * self.ffn_up(h2))
            x = x + ffn_out
            return x, (k, v)

    class FrozenLatentTransformer(nn.Module):
        """Compact 3-layer GQA Transformer supporting all 3 MIT CSAIL latent write modes."""

        def __init__(self, config: FrozenBackboneConfig | None = None):
            super().__init__()
            self.config = config or FrozenBackboneConfig()
            self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.d_model)
            self.pos_embedding = nn.Embedding(self.config.max_seq_len, self.config.d_model)
            self.blocks = nn.ModuleList(
                [GQAAttentionBlock(self.config) for _ in range(self.config.n_layers)]
            )
            self.final_norm = nn.LayerNorm(self.config.d_model)
            self.output_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

        def forward(
            self,
            token_ids,
            *,
            prefix_embeds=None,
            residual_deltas: dict[int, Any] | None = None,
            prefix_kv: dict[int, tuple[Any, Any]] | None = None,
            return_kv: bool = False,
        ):
            bsz, query_len = token_ids.shape
            device = token_ids.device

            if prefix_embeds is not None:
                m_slots = int(prefix_embeds.shape[1])
                tok_pos = torch.arange(m_slots, m_slots + query_len, device=device)
                tok_emb = self.token_embedding(token_ids) + self.pos_embedding(tok_pos).unsqueeze(0)
                pre_pos = torch.arange(m_slots, device=device)
                pre_emb = prefix_embeds + self.pos_embedding(pre_pos).unsqueeze(0)
                x = torch.cat([pre_emb, tok_emb], dim=1)
                prefix_token_count = m_slots
            else:
                pos = torch.arange(query_len, device=device)
                x = self.token_embedding(token_ids) + self.pos_embedding(pos).unsqueeze(0)
                prefix_token_count = 0

            kv_out: dict[int, tuple[Any, Any]] = {}
            for layer_idx, block in enumerate(self.blocks):
                layer_kv = prefix_kv.get(layer_idx) if prefix_kv is not None else None
                layer_delta = residual_deltas.get(layer_idx) if residual_deltas is not None else None
                x, kv_pair = block(
                    x,
                    prefix_kv=layer_kv,
                    residual_delta=layer_delta,
                    prefix_token_count=prefix_token_count,
                )
                if return_kv:
                    kv_out[layer_idx] = kv_pair

            if prefix_embeds is not None:
                x = x[:, -query_len:, :]

            x = self.final_norm(x)
            logits = self.output_head(x)
            if return_kv:
                return logits, kv_out
            return logits

        def parameter_digest(self) -> str:
            hasher = hashlib.sha256()
            for name, param in sorted(self.named_parameters(), key=lambda kv: kv[0]):
                arr = np.ascontiguousarray(param.detach().cpu().numpy(), dtype="<f4")
                hasher.update(f"{name}:{arr.shape}:".encode("utf-8"))
                hasher.update(arr.tobytes())
            return hasher.hexdigest()

        def freeze(self) -> str:
            for param in self.parameters():
                param.requires_grad_(False)
                param.grad = None
            self.eval()
            return self.parameter_digest()

        def assert_frozen(self, expected_digest: str) -> None:
            for name, param in self.named_parameters():
                if param.requires_grad:
                    raise AssertionError(f"Backbone parameter {name!r} has requires_grad=True")
                if param.grad is not None:
                    raise AssertionError(f"Backbone parameter {name!r} has non-None grad")
            actual = self.parameter_digest()
            if actual != expected_digest:
                raise AssertionError(
                    f"Frozen backbone parameter digest changed: before={expected_digest} after={actual}"
                )

    class ContextSlotAggregator(nn.Module):
        """Lightweight slot-attention encoder compressing L_ctx tokens into M latent slots."""

        def __init__(self, cfg: FrozenBackboneConfig):
            super().__init__()
            self.cfg = cfg
            self.d_model = cfg.d_model
            self.latent_slots = cfg.latent_slots

            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.seg_emb = nn.Embedding(cfg.latent_slots, cfg.d_model)
            self.next_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.token_proj = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, cfg.d_model * 2),
                nn.GELU(),
                nn.Linear(cfg.d_model * 2, cfg.d_model),
            )
            # Direct content-based slot attention logits (B, L_ctx, M) for clean first-order gradients
            self.slot_logits = nn.Linear(cfg.d_model, cfg.latent_slots)
            self.slot_val = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.fuse = nn.Sequential(
                nn.LayerNorm(cfg.d_model * 2),
                nn.Linear(cfg.d_model * 2, cfg.d_model * 2),
                nn.GELU(),
                nn.Linear(cfg.d_model * 2, cfg.d_model),
            )
            self.out_norm = nn.LayerNorm(cfg.d_model)

        def forward(self, context_ids):
            bsz, ctx_len = context_ids.shape
            tok = self.tok_emb(context_ids)
            tok_next = F.pad(tok[:, 1:, :], (0, 0, 0, 1))
            seg_ids = (torch.arange(ctx_len, device=context_ids.device) * self.latent_slots) // ctx_len
            h = tok + F.gelu(self.next_proj(tok_next)) + 0.5 * self.seg_emb(seg_ids).unsqueeze(0)
            u = h + self.token_proj(h)

            # 1. Global content-based slot attention across all L_ctx tokens
            attn_weights = F.softmax(self.slot_logits(u), dim=1)  # (B, L_ctx, M)
            attn_slots = torch.matmul(attn_weights.transpose(1, 2), self.slot_val(u))  # (B, M, d_model)

            # 2. Segment max-pool preserves sparse needles / verifier-pass tokens without 1/L dilution
            if ctx_len % self.latent_slots == 0:
                seg_max = u.view(bsz, self.latent_slots, ctx_len // self.latent_slots, self.d_model).amax(dim=2)
            else:
                seg_max = u.amax(dim=1, keepdim=True).expand(bsz, self.latent_slots, self.d_model)

            slots = attn_slots + self.fuse(torch.cat([attn_slots, seg_max], dim=-1))
            return self.out_norm(slots)

    class InputEmbeddingEncoder(nn.Module):
        """Write mode 1: compiles context into (B, M, d_model) latent input prefix embeddings."""

        write_mode = "input_embedding"

        def __init__(self, cfg: FrozenBackboneConfig):
            super().__init__()
            self.aggregator = ContextSlotAggregator(cfg)
            self.proj = nn.Linear(cfg.d_model, cfg.d_model)

        def forward(self, context_ids):
            slots = self.aggregator(context_ids)
            return self.proj(slots)

    class HiddenResidualEncoder(nn.Module):
        """Write mode 2: compiles context into per-layer hidden residual deltas (B, 1, d_model)."""

        write_mode = "hidden_residual"

        def __init__(self, cfg: FrozenBackboneConfig):
            super().__init__()
            self.cfg = cfg
            self.aggregator = ContextSlotAggregator(cfg)
            self.layer_projs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(cfg.latent_slots * cfg.d_model, cfg.d_model * 2),
                        nn.GELU(),
                        nn.Linear(cfg.d_model * 2, cfg.d_model),
                    )
                    for _ in range(cfg.n_layers)
                ]
            )
            self.layer_gates = nn.Parameter(torch.ones(cfg.n_layers, 1, 1, cfg.d_model) * 0.5)

        def forward(self, context_ids) -> dict[int, Any]:
            slots = self.aggregator(context_ids)
            flat = slots.reshape(slots.shape[0], -1)
            deltas: dict[int, Any] = {}
            for layer_idx, proj in enumerate(self.layer_projs):
                delta = proj(flat).unsqueeze(1) * self.layer_gates[layer_idx]
                deltas[layer_idx] = delta
            return deltas

    class AllLayerKVEncoder(nn.Module):
        """Write mode 3: compiles context directly into all-layer KV cache pairs (B, n_kv_heads, M, head_dim)."""

        write_mode = "all_layer_kv"

        def __init__(self, cfg: FrozenBackboneConfig):
            super().__init__()
            self.cfg = cfg
            self.aggregator = ContextSlotAggregator(cfg)
            kv_dim = cfg.n_kv_heads * cfg.head_dim
            self.k_projs = nn.ModuleList([nn.Linear(cfg.d_model, kv_dim) for _ in range(cfg.n_layers)])
            self.v_projs = nn.ModuleList([nn.Linear(cfg.d_model, kv_dim) for _ in range(cfg.n_layers)])

        def forward(self, context_ids) -> dict[int, tuple[Any, Any]]:
            slots = self.aggregator(context_ids)
            bsz, m_slots, _ = slots.shape
            kv_map: dict[int, tuple[Any, Any]] = {}
            for layer_idx in range(self.cfg.n_layers):
                k = (
                    self.k_projs[layer_idx](slots)
                    .view(bsz, m_slots, self.cfg.n_kv_heads, self.cfg.head_dim)
                    .transpose(1, 2)
                    .contiguous()
                )
                v = (
                    self.v_projs[layer_idx](slots)
                    .view(bsz, m_slots, self.cfg.n_kv_heads, self.cfg.head_dim)
                    .transpose(1, 2)
                    .contiguous()
                )
                kv_map[layer_idx] = (k, v)
            return kv_map

    return (
        FrozenLatentTransformer,
        InputEmbeddingEncoder,
        HiddenResidualEncoder,
        AllLayerKVEncoder,
    )


def _set_deterministic_seed(seed: int) -> None:
    torch, _, _ = _require_torch()
    torch.set_num_threads(1)
    random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Workload Generators
# ---------------------------------------------------------------------------


def _generate_retrieval_dataset(n_samples: int, seed: int, ctx_len: int = 48):
    """Workload 1: 4 (key, value) facts embedded at random positions in a 48-token context."""
    torch, _, _ = _require_torch()
    rng = random.Random(seed)
    contexts: list[list[int]] = []
    queries: list[list[int]] = []
    targets: list[int] = []

    for _ in range(n_samples):
        ctx = [rng.randint(64, 79) for _ in range(ctx_len)]
        # Place 4 non-overlapping (key, val) pairs across the 48-token context
        # Divide into 4 segments of 12 tokens so pairs never collide and span the full context
        vals = [rng.randint(0, 7) for _ in range(4)]
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        for seg_idx, key_id in enumerate(order):
            pos = seg_idx * 12 + rng.randint(0, 9)
            ctx[pos] = key_id
            ctx[pos + 1] = 32 + vals[key_id]
        target_key = rng.randint(0, 3)
        contexts.append(ctx)
        queries.append([QUERY_TOK, target_key])
        targets.append(vals[target_key])

    return (
        torch.tensor(contexts, dtype=torch.long),
        torch.tensor(queries, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


def _generate_trajectory_dataset(n_samples: int, seed: int, ctx_len: int = 64):
    """Workload 2: 64-token multi-turn trajectory with early-turn state governing resumption action."""
    torch, _, _ = _require_torch()
    rng = random.Random(seed)
    contexts: list[list[int]] = []
    queries: list[list[int]] = []
    targets: list[int] = []

    for _ in range(n_samples):
        ctx = [rng.randint(64, 79) for _ in range(ctx_len)]
        repo_mode = rng.randint(0, 1)    # bit 0
        guard_flag = rng.randint(0, 1)   # bit 1
        error_kind = rng.randint(0, 1)   # bit 2
        # Embed state tokens in early turns (positions 2..28) so 4-token truncation drops them
        p0 = rng.randint(2, 8)
        p1 = rng.randint(11, 18)
        p2 = rng.randint(21, 28)
        ctx[p0] = 4 + repo_mode          # tokens 4..5
        ctx[p1] = 6 + guard_flag         # tokens 6..7
        ctx[p2] = 8 + error_kind         # tokens 8..9

        phase = rng.randint(0, 1)
        state_id = repo_mode + 2 * guard_flag + 4 * error_kind
        action_id = (state_id ^ (phase * 3)) % 8

        contexts.append(ctx)
        queries.append([RESUME_TOK, 16 + phase])
        targets.append(action_id)

    return (
        torch.tensor(contexts, dtype=torch.long),
        torch.tensor(queries, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


def _generate_multi_agent_dataset(n_samples: int, seed: int):
    """Workload 3: 4 subagents × 16 tokens = 64 tokens.

    2 subagents emit plausible final answers (creating genuine 50/50 ambiguity in
    final-answer-only text), while only 1 subagent's intermediate reasoning trace
    contains a valid step transition + VERIFIER_PASS_TOK.
    """
    torch, _, _ = _require_torch()
    rng = random.Random(seed)
    contexts: list[list[int]] = []
    final_answers_only: list[list[int]] = []
    queries: list[list[int]] = []
    targets: list[int] = []

    for _ in range(n_samples):
        valid_agent = rng.randint(0, 3)
        others = [a for a in range(4) if a != valid_agent]
        decoy_agent = rng.choice(others)

        full_ctx: list[int] = []
        finals: list[int] = []
        for agent_idx in range(4):
            trace = [rng.randint(85, 95) for _ in range(15)]
            trace[0] = 10 + agent_idx  # agent header token
            verify_pos = rng.randint(4, 12)
            if agent_idx == valid_agent:
                trace[verify_pos] = VERIFIER_PASS_TOK
                trace[verify_pos + 1] = VERIFIER_PASS_TOK
                final_tok = PLAUSIBLE_ANS_TOK
            elif agent_idx == decoy_agent:
                trace[verify_pos] = VERIFIER_FAIL_TOK
                trace[verify_pos + 1] = VERIFIER_FAIL_TOK
                final_tok = PLAUSIBLE_ANS_TOK  # ties with valid_agent on final answer!
            else:
                trace[verify_pos] = VERIFIER_FAIL_TOK
                final_tok = rng.choice(REJECTED_ANS_TOKS)
            full_ctx.extend(trace)
            full_ctx.append(final_tok)
            finals.append(final_tok)

        contexts.append(full_ctx)
        final_answers_only.append(finals)
        queries.append([SYNTH_TOK, 16])
        targets.append(valid_agent)

    return (
        torch.tensor(contexts, dtype=torch.long),
        torch.tensor(final_answers_only, dtype=torch.long),
        torch.tensor(queries, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


def _warm_start_backbone(backbone, *, seed: int, steps: int = 55) -> None:
    """Briefly pre-train the backbone on in-window short examples before freezing 100% of weights.

    This ensures the `text_truncation` baseline is evaluated honestly on a working frozen
    backbone rather than random chance weights.
    """
    torch, _, F = _require_torch()
    _set_deterministic_seed(seed)
    backbone.train()
    opt = torch.optim.AdamW(backbone.parameters(), lr=6e-3, weight_decay=1e-4)
    rng = random.Random(seed + 999)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        # Task A: short in-window retrieval [k, v, filler, filler, QUERY_TOK, k] -> v (32..39)
        bsz = 24
        seq_a = []
        tgt_a = []
        for _ in range(bsz):
            k = rng.randint(0, 3)
            v = rng.randint(0, 7)
            seq_a.append([k, 32 + v, rng.randint(64, 79), rng.randint(64, 79), QUERY_TOK, k])
            tgt_a.append(v)
        logits_a = backbone(torch.tensor(seq_a, dtype=torch.long))[:, -1, 32:40]
        loss_a = F.cross_entropy(logits_a, torch.tensor(tgt_a, dtype=torch.long))

        # Task B: short in-window resumption [r, g, e, filler, RESUME_TOK, phase] -> action (48..55)
        seq_b = []
        tgt_b = []
        for _ in range(bsz):
            r = rng.randint(0, 1)
            g = rng.randint(0, 1)
            e = rng.randint(0, 1)
            ph = rng.randint(0, 1)
            seq_b.append([4 + r, 6 + g, 8 + e, rng.randint(64, 79), RESUME_TOK, 16 + ph])
            tgt_b.append(((r + 2 * g + 4 * e) ^ (ph * 3)) % 8)
        logits_b = backbone(torch.tensor(seq_b, dtype=torch.long))[:, -1, 48:56]
        loss_b = F.cross_entropy(logits_b, torch.tensor(tgt_b, dtype=torch.long))

        # Task C: final-answer-only synthesis [a0, a1, a2, a3, SYNTH_TOK, 16] -> plausible index (56..59)
        seq_c = []
        tgt_c = []
        for _ in range(bsz):
            a_valid = rng.randint(0, 3)
            a_decoy = rng.choice([i for i in range(4) if i != a_valid])
            finals = [rng.choice(REJECTED_ANS_TOKS) for _ in range(4)]
            finals[a_valid] = PLAUSIBLE_ANS_TOK
            finals[a_decoy] = PLAUSIBLE_ANS_TOK
            seq_c.append([*finals, SYNTH_TOK, 16])
            tgt_c.append(a_valid)
        logits_c = backbone(torch.tensor(seq_c, dtype=torch.long))[:, -1, 56:60]
        loss_c = F.cross_entropy(logits_c, torch.tensor(tgt_c, dtype=torch.long))

        loss = loss_a + loss_b + loss_c
        loss.backward()
        opt.step()


class ActivationContextLab:
    """Zero-GPU PyTorch Programmable Latent Context Lab atop a 100% frozen GQA backbone."""

    def __init__(
        self,
        config: FrozenBackboneConfig | None = None,
        *,
        seed: int = 42,
        warm_start_steps: int = 55,
    ) -> None:
        self.config = config or FrozenBackboneConfig()
        self.seed = seed
        (
            FrozenLatentTransformer,
            InputEmbeddingEncoder,
            HiddenResidualEncoder,
            AllLayerKVEncoder,
        ) = _build_torch_components()
        self._encoder_classes = {
            "input_embedding": InputEmbeddingEncoder,
            "hidden_residual": HiddenResidualEncoder,
            "all_layer_kv": AllLayerKVEncoder,
        }
        _set_deterministic_seed(seed)
        self.backbone = FrozenLatentTransformer(self.config)
        if warm_start_steps > 0:
            _warm_start_backbone(self.backbone, seed=seed, steps=warm_start_steps)
        self.backbone_sha256 = self.backbone.freeze()
        self.encoders: dict[str, Any] = {}

    def create_encoder(self, write_mode: str, *, seed: int | None = None):
        if write_mode not in self._encoder_classes:
            raise ValueError(f"Unknown write_mode {write_mode!r}; expected one of {WRITE_MODES}")
        _set_deterministic_seed(self.seed if seed is None else seed)
        encoder = self._encoder_classes[write_mode](self.config)
        self.encoders[write_mode] = encoder
        return encoder

    def forward_with_mode(self, write_mode: str, query_ids, payload):
        if write_mode == "input_embedding":
            return self.backbone(query_ids, prefix_embeds=payload)
        if write_mode == "hidden_residual":
            return self.backbone(query_ids, residual_deltas=payload)
        if write_mode == "all_layer_kv":
            return self.backbone(query_ids, prefix_kv=payload)
        raise ValueError(f"Unsupported write_mode: {write_mode!r}")

    def compile_context(
        self,
        write_mode: str,
        context_ids,
        *,
        policy: PolicyEnvelope,
        human_summary: str,
        seed: int | None = None,
        encoder: Any | None = None,
    ) -> CompiledActivationContext:
        torch, _, _ = _require_torch()
        if write_mode not in WRITE_MODES:
            raise LatentTamperError(f"Unsupported write_mode: {write_mode!r}")
        enc = encoder if encoder is not None else self.encoders.get(write_mode)
        if enc is None:
            enc = self.create_encoder(write_mode, seed=seed)

        enc.eval()
        with torch.no_grad():
            payload = enc(context_ids)

        raw_token_count = int(context_ids.shape[-1])
        latent_slot_count = int(self.config.latent_slots)
        compression_ratio = round(raw_token_count / float(latent_slot_count), 4)
        source_sha = compute_source_sha256(context_ids)
        tensor_sha = compute_latent_tensor_sha256(payload)
        eff_seed = self.seed if seed is None else seed
        receipt_id = hashlib.sha256(
            f"{write_mode}:{source_sha}:{tensor_sha}:{eff_seed}".encode("utf-8")
        ).hexdigest()[:16]

        receipt = LatentContextReceipt(
            receipt_id=receipt_id,
            write_mode=write_mode,
            source_sha256=source_sha,
            latent_tensor_sha256=tensor_sha,
            compression_ratio=compression_ratio,
            raw_token_count=raw_token_count,
            latent_slot_count=latent_slot_count,
            backbone_sha256=self.backbone_sha256,
            policy_envelope_digest=policy.digest(),
            human_summary_projection=human_summary,
            seed=eff_seed,
        )
        packet = CompiledActivationContext(
            write_mode=write_mode,
            payload=payload,
            receipt=receipt,
        )
        verify_latent_context(
            packet,
            expected_backbone_sha256=self.backbone_sha256,
            policy=policy,
            source_tokens=context_ids,
        )
        return packet

    def train_encoder(
        self,
        write_mode: str,
        train_ctx,
        train_queries,
        train_targets,
        *,
        logit_slice: slice,
        steps: int = 120,
        batch_size: int = 32,
        lr: float = 8e-3,
        seed: int = 42,
    ):
        torch, _, F = _require_torch()
        encoder = self.create_encoder(write_mode, seed=seed)
        encoder.train()
        opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
        n_samples = int(train_ctx.shape[0])
        g = torch.Generator()
        g.manual_seed(seed)

        final_loss = 0.0
        for _ in range(steps):
            idx = torch.randint(0, n_samples, (batch_size,), generator=g)
            ctx_b = train_ctx[idx]
            qry_b = train_queries[idx]
            tgt_b = train_targets[idx]

            opt.zero_grad(set_to_none=True)
            payload = encoder(ctx_b)
            logits = self.forward_with_mode(write_mode, qry_b, payload)[:, -1, logit_slice]
            loss = F.cross_entropy(logits, tgt_b)
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().cpu().item())

        self.backbone.assert_frozen(self.backbone_sha256)
        encoder.eval()
        return encoder, round(final_loss, 4)

    def evaluate_encoder(
        self,
        write_mode: str,
        encoder,
        eval_ctx,
        eval_queries,
        eval_targets,
        *,
        logit_slice: slice,
    ) -> tuple[float, float]:
        torch, _, _ = _require_torch()
        encoder.eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            payload = encoder(eval_ctx)
            compaction_ms = (time.perf_counter() - t0) * 1000.0
            logits = self.forward_with_mode(write_mode, eval_queries, payload)[:, -1, logit_slice]
            preds = logits.argmax(dim=-1)
            acc = float((preds == eval_targets).to(torch.float32).mean().item())
        return round(acc, 4), round(compaction_ms, 3)

    def evaluate_text_truncation(
        self,
        eval_truncated_ctx,
        eval_queries,
        eval_targets,
        *,
        logit_slice: slice,
        autoregressive_summary_steps: int = 0,
        full_ctx_for_summary: Any | None = None,
    ) -> tuple[float, float]:
        torch, _, _ = _require_torch()
        with torch.no_grad():
            t0 = time.perf_counter()
            if autoregressive_summary_steps > 0 and full_ctx_for_summary is not None:
                # Real autoregressive text-summary compaction through the frozen backbone
                seq = full_ctx_for_summary
                generated: list[Any] = []
                for _ in range(autoregressive_summary_steps):
                    step_logits = self.backbone(seq[:, -self.config.max_seq_len :])[:, -1, :]
                    next_tok = step_logits.argmax(dim=-1, keepdim=True)
                    generated.append(next_tok)
                    seq = torch.cat([seq, next_tok], dim=1)
                summary_tokens = torch.cat(generated, dim=1)[:, -self.config.latent_slots :]
                compaction_ms = (time.perf_counter() - t0) * 1000.0
                inp = torch.cat([summary_tokens, eval_queries], dim=1)
            else:
                compaction_ms = (time.perf_counter() - t0) * 1000.0
                inp = torch.cat([eval_truncated_ctx, eval_queries], dim=1)

            logits = self.backbone(inp)[:, -1, logit_slice]
            preds = logits.argmax(dim=-1)
            acc = float((preds == eval_targets).to(torch.float32).mean().item())
        return round(acc, 4), round(compaction_ms, 3)


def _run_tamper_self_check(lab: ActivationContextLab, policy: PolicyEnvelope) -> bool:
    """Verify fail-closed LatentTamperError on all 5 adversarial tamper vectors."""
    torch, _, _ = _require_torch()
    sample_ctx = torch.randint(0, 64, (1, 48), dtype=torch.long, generator=torch.Generator().manual_seed(lab.seed))
    packet = lab.compile_context(
        "all_layer_kv",
        sample_ctx,
        policy=policy,
        human_summary="Verified 48-token context compiled into 4 all-layer KV slots.",
        seed=lab.seed,
    )
    assert verify_latent_context(
        packet,
        expected_backbone_sha256=lab.backbone_sha256,
        policy=policy,
        source_tokens=sample_ctx,
    )

    # 1. Perturb latent tensor by 1e-4
    k0, v0 = packet.payload[0]
    tampered_payload = dict(packet.payload)
    tampered_payload[0] = (k0.clone() + 1e-4, v0.clone())
    tampered_pkt = CompiledActivationContext(
        write_mode=packet.write_mode,
        payload=tampered_payload,
        receipt=packet.receipt,
    )
    checks_passed = True
    for bad_call in (
        lambda: verify_latent_context(
            tampered_pkt,
            expected_backbone_sha256=lab.backbone_sha256,
            policy=policy,
            source_tokens=sample_ctx,
        ),
        # 2. Wrong source tokens
        lambda: verify_latent_context(
            packet,
            expected_backbone_sha256=lab.backbone_sha256,
            policy=policy,
            source_tokens=sample_ctx + 1,
        ),
        # 3. Wrong backbone digest
        lambda: verify_latent_context(
            packet,
            expected_backbone_sha256="0" * 64,
            policy=policy,
            source_tokens=sample_ctx,
        ),
        # 4. Disallowed write mode / different policy
        lambda: verify_latent_context(
            packet,
            expected_backbone_sha256=lab.backbone_sha256,
            policy=PolicyEnvelope(policy_id="restricted", allowed_write_modes=("input_embedding",)),
            source_tokens=sample_ctx,
        ),
        # 5. Empty human summary
        lambda: lab.compile_context(
            "all_layer_kv",
            sample_ctx,
            policy=policy,
            human_summary="   ",
            seed=lab.seed,
        ),
    ):
        try:
            bad_call()
            checks_passed = False
        except LatentTamperError:
            pass
    return checks_passed


def _strip_nondeterministic_fields(obj: Any) -> Any:
    """Recursively remove wall-clock timing fields before computing deterministic digests."""
    nondet_keys = {
        "compaction_latency_ms",
        "compaction_speedup_vs_text_x",
        "best_compaction_speedup_vs_text_x",
        "elapsed_seconds",
    }
    if isinstance(obj, dict):
        return {
            k: _strip_nondeterministic_fields(v)
            for k, v in obj.items()
            if k not in nondet_keys
        }
    if isinstance(obj, list):
        return [_strip_nondeterministic_fields(v) for v in obj]
    return obj


def run_single_seed_benchmark(
    seed: int,
    *,
    n_train: int = 320,
    n_eval: int = 128,
    train_steps: int = 90,
    batch_size: int = 32,
    warm_start_steps: int = 40,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Run all 3 workloads × (text_truncation + 3 latent write modes) for one seed."""
    t_start = time.perf_counter()
    cfg = FrozenBackboneConfig()
    policy = PolicyEnvelope()
    lab = ActivationContextLab(cfg, seed=seed, warm_start_steps=warm_start_steps)
    backbone_sha_before = lab.backbone_sha256

    workloads: dict[str, dict[str, Any]] = {}

    # ---- Workload 1: Retrieval Compression (L_ctx=48, M=4, 12.0x) ----
    r_tr_ctx, r_tr_q, r_tr_y = _generate_retrieval_dataset(n_train, seed=seed + 101, ctx_len=48)
    r_ev_ctx, r_ev_q, r_ev_y = _generate_retrieval_dataset(n_eval, seed=seed + 201, ctx_len=48)
    r_slice = slice(32, 40)
    r_text_acc, r_text_ms = lab.evaluate_text_truncation(
        r_ev_ctx[:, -cfg.latent_slots :],
        r_ev_q,
        r_ev_y,
        logit_slice=r_slice,
    )
    w1_modes: dict[str, dict[str, Any]] = {
        BASELINE_MODE: {
            "accuracy": r_text_acc,
            "compression_ratio": 12.0,
            "compaction_latency_ms": r_text_ms,
        }
    }
    for mode_idx, mode in enumerate(WRITE_MODES):
        enc, final_loss = lab.train_encoder(
            mode,
            r_tr_ctx,
            r_tr_q,
            r_tr_y,
            logit_slice=r_slice,
            steps=train_steps,
            batch_size=batch_size,
            lr=1.2e-2,
            seed=seed + 1000 + mode_idx * 17,
        )
        acc, lat_ms = lab.evaluate_encoder(mode, enc, r_ev_ctx, r_ev_q, r_ev_y, logit_slice=r_slice)
        w1_modes[mode] = {
            "accuracy": acc,
            "final_train_loss": final_loss,
            "compression_ratio": 12.0,
            "compaction_latency_ms": lat_ms,
        }
    workloads["retrieval_compression"] = {
        "raw_token_count": 48,
        "latent_slot_count": cfg.latent_slots,
        "compression_ratio": 12.0,
        "modes": w1_modes,
    }

    # ---- Workload 2: Trajectory Resumption (L_ctx=64, M=4, 16.0x) ----
    t_tr_ctx, t_tr_q, t_tr_y = _generate_trajectory_dataset(n_train, seed=seed + 102, ctx_len=64)
    t_ev_ctx, t_ev_q, t_ev_y = _generate_trajectory_dataset(n_eval, seed=seed + 202, ctx_len=64)
    t_slice = slice(48, 56)
    t_text_acc, t_text_ms = lab.evaluate_text_truncation(
        t_ev_ctx[:, -cfg.latent_slots :],
        t_ev_q,
        t_ev_y,
        logit_slice=t_slice,
        autoregressive_summary_steps=8,
        full_ctx_for_summary=t_ev_ctx,
    )
    w2_modes: dict[str, dict[str, Any]] = {
        BASELINE_MODE: {
            "accuracy": t_text_acc,
            "compression_ratio": 16.0,
            "compaction_latency_ms": t_text_ms,
            "compaction_speedup_vs_text_x": 1.0,
        }
    }
    for mode_idx, mode in enumerate(WRITE_MODES):
        enc, final_loss = lab.train_encoder(
            mode,
            t_tr_ctx,
            t_tr_q,
            t_tr_y,
            logit_slice=t_slice,
            steps=train_steps,
            batch_size=batch_size,
            lr=1.2e-2,
            seed=seed + 2000 + mode_idx * 17,
        )
        acc, lat_ms = lab.evaluate_encoder(mode, enc, t_ev_ctx, t_ev_q, t_ev_y, logit_slice=t_slice)
        speedup = round(t_text_ms / max(lat_ms, 1e-3), 2)
        w2_modes[mode] = {
            "accuracy": acc,
            "final_train_loss": final_loss,
            "compression_ratio": 16.0,
            "compaction_latency_ms": lat_ms,
            "compaction_speedup_vs_text_x": speedup,
        }
    workloads["trajectory_resumption"] = {
        "raw_token_count": 64,
        "latent_slot_count": cfg.latent_slots,
        "compression_ratio": 16.0,
        "modes": w2_modes,
    }

    # ---- Workload 3: Multi-Agent Synthesis (4 × 16 = 64 tokens, M=4, 16.0x) ----
    m_tr_ctx, _, m_tr_q, m_tr_y = _generate_multi_agent_dataset(n_train, seed=seed + 103)
    m_ev_ctx, m_ev_finals, m_ev_q, m_ev_y = _generate_multi_agent_dataset(n_eval, seed=seed + 203)
    m_slice = slice(56, 60)
    m_text_acc, m_text_ms = lab.evaluate_text_truncation(
        m_ev_finals,
        m_ev_q,
        m_ev_y,
        logit_slice=m_slice,
    )
    w3_modes: dict[str, dict[str, Any]] = {
        BASELINE_MODE: {
            "accuracy": m_text_acc,
            "compression_ratio": 16.0,
            "compaction_latency_ms": m_text_ms,
        }
    }
    sample_packet: CompiledActivationContext | None = None
    for mode_idx, mode in enumerate(WRITE_MODES):
        enc, final_loss = lab.train_encoder(
            mode,
            m_tr_ctx,
            m_tr_q,
            m_tr_y,
            logit_slice=m_slice,
            steps=train_steps,
            batch_size=batch_size,
            lr=1.2e-2,
            seed=seed + 3000 + mode_idx * 17,
        )
        acc, lat_ms = lab.evaluate_encoder(mode, enc, m_ev_ctx, m_ev_q, m_ev_y, logit_slice=m_slice)
        w3_modes[mode] = {
            "accuracy": acc,
            "final_train_loss": final_loss,
            "compression_ratio": 16.0,
            "compaction_latency_ms": lat_ms,
        }
        if mode == "all_layer_kv":
            sample_packet = lab.compile_context(
                mode,
                m_ev_ctx[:1],
                policy=policy,
                human_summary=(
                    "Compiled 4 subagent trajectories (64 tokens) into 4 all-layer KV slots "
                    "(16.0x compression) with verifier-pass trace preserved for main-agent synthesis."
                ),
                seed=seed,
                encoder=enc,
            )
    workloads["multi_agent_synthesis"] = {
        "raw_token_count": 64,
        "latent_slot_count": cfg.latent_slots,
        "compression_ratio": 16.0,
        "modes": w3_modes,
    }

    # Verify backbone weights are 100% frozen after all training
    lab.backbone.assert_frozen(backbone_sha_before)
    backbone_sha_after = lab.backbone.parameter_digest()
    tamper_ok = _run_tamper_self_check(lab, policy)

    # Aggregate summary metrics
    mode_mean_acc: dict[str, float] = {}
    for mode in ALL_MODES:
        mean_a = sum(workloads[w]["modes"][mode]["accuracy"] for w in workloads) / len(workloads)
        mode_mean_acc[mode] = round(mean_a, 4)

    best_latent_mode = max(WRITE_MODES, key=lambda m: mode_mean_acc[m])
    best_latent_mean_acc = mode_mean_acc[best_latent_mode]
    text_mean_acc = mode_mean_acc[BASELINE_MODE]
    best_compaction_speedup = max(
        workloads["trajectory_resumption"]["modes"][m]["compaction_speedup_vs_text_x"]
        for m in WRITE_MODES
    )
    all_workloads_beaten = all(
        max(workloads[w]["modes"][m]["accuracy"] for m in WRITE_MODES)
        > workloads[w]["modes"][BASELINE_MODE]["accuracy"]
        for w in workloads
    )

    elapsed_s = round(time.perf_counter() - t_start, 3)
    run_record: dict[str, Any] = {
        "seed": seed,
        "backbone_config": cfg.to_dict(),
        "backbone_sha256_before": backbone_sha_before,
        "backbone_sha256_after": backbone_sha_after,
        "backbone_frozen_verified": backbone_sha_before == backbone_sha_after,
        "workloads": workloads,
        "summary": {
            "mode_mean_accuracy": mode_mean_acc,
            "best_latent_mode": best_latent_mode,
            "best_latent_mean_accuracy": best_latent_mean_acc,
            "text_truncation_mean_accuracy": text_mean_acc,
            "accuracy_gain_pp": round((best_latent_mean_acc - text_mean_acc) * 100.0, 2),
            "best_compaction_speedup_vs_text_x": best_compaction_speedup,
            "all_workloads_latent_beats_text": all_workloads_beaten,
            "elapsed_seconds": elapsed_s,
        },
    }
    run_record["run_digest"] = _sha256_json(_strip_nondeterministic_fields(run_record))
    assert sample_packet is not None
    return run_record, sample_packet.receipt.to_dict(), tamper_ok


def run_activation_context_benchmark(
    *,
    primary_seed: int = 42,
    refutation_seed: int = 137,
    n_train: int = 320,
    n_eval: int = 128,
    train_steps: int = 90,
    batch_size: int = 32,
    warm_start_steps: int = 40,
) -> dict[str, Any]:
    """Run primary (`seed=42`) and refutation (`seed=137`) CPU PyTorch benchmarks."""
    primary_run, sample_receipt, tamper_ok_primary = run_single_seed_benchmark(
        primary_seed,
        n_train=n_train,
        n_eval=n_eval,
        train_steps=train_steps,
        batch_size=batch_size,
        warm_start_steps=warm_start_steps,
    )
    refutation_run, _, tamper_ok_ref = run_single_seed_benchmark(
        refutation_seed,
        n_train=n_train,
        n_eval=n_eval,
        train_steps=train_steps,
        batch_size=batch_size,
        warm_start_steps=warm_start_steps,
    )

    backbone_frozen_verified = bool(
        primary_run["backbone_frozen_verified"] and refutation_run["backbone_frozen_verified"]
    )
    tamper_verification_passed = bool(tamper_ok_primary and tamper_ok_ref)
    refutation_distinct = primary_run["run_digest"] != refutation_run["run_digest"]

    gate_passed = bool(
        backbone_frozen_verified
        and tamper_verification_passed
        and refutation_distinct
        and primary_run["summary"]["all_workloads_latent_beats_text"]
        and refutation_run["summary"]["all_workloads_latent_beats_text"]
        and primary_run["summary"]["best_compaction_speedup_vs_text_x"] > 1.0
        and refutation_run["summary"]["best_compaction_speedup_vs_text_x"] > 1.0
    )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "gate_passed": gate_passed,
        "backbone_frozen_verified": backbone_frozen_verified,
        "tamper_verification_passed": tamper_verification_passed,
        "primary_run": primary_run,
        "refutation_run": refutation_run,
        "refutation_distinct": refutation_distinct,
        "sample_receipt": sample_receipt,
    }
    report["report_sha256"] = _sha256_json(_strip_nondeterministic_fields(report))
    return report


def render_benchmark_markdown(report: dict[str, Any]) -> str:
    """Render human-readable Markdown report for activation_context_benchmark.md."""
    p = report["primary_run"]
    r = report["refutation_run"]
    receipt = report["sample_receipt"]

    lines: list[str] = [
        "# Sovereign Agent OS v7 — Programmable Latent Context Benchmark",
        "",
        f"- **Schema Version:** `{report['schema_version']}`",
        f"- **Gate Passed:** `{report['gate_passed']}`",
        f"- **Backbone Frozen Verified (100% `requires_grad=False`, SHA-256 unchanged):** `{report['backbone_frozen_verified']}`",
        f"- **Fail-Closed Tamper Verification Passed:** `{report['tamper_verification_passed']}`",
        f"- **Refutation Seed Distinct (`seed=42` vs `seed=137`):** `{report['refutation_distinct']}`",
        f"- **Report SHA-256 (deterministic fields):** `{report['report_sha256']}`",
        "",
        "## Primary Run (`seed=42`) — Accuracy & Compression by Workload",
        "",
        f"- Backbone SHA-256 Before: `{p['backbone_sha256_before']}`",
        f"- Backbone SHA-256 After:  `{p['backbone_sha256_after']}`",
        f"- Run Digest: `{p['run_digest']}`",
        "",
        "| Workload | Compression | `text_truncation` | `input_embedding` | `hidden_residual` | `all_layer_kv` | Best Latent Gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for w_name, w_data in p["workloads"].items():
        modes = w_data["modes"]
        base_acc = modes[BASELINE_MODE]["accuracy"]
        best_lat = max(modes[m]["accuracy"] for m in WRITE_MODES)
        gain_pp = (best_lat - base_acc) * 100.0
        lines.append(
            f"| `{w_name}` | `{w_data['compression_ratio']:.1f}x` "
            f"| {base_acc * 100:.1f}% "
            f"| {modes['input_embedding']['accuracy'] * 100:.1f}% "
            f"| {modes['hidden_residual']['accuracy'] * 100:.1f}% "
            f"| {modes['all_layer_kv']['accuracy'] * 100:.1f}% "
            f"| +{gain_pp:.1f} pp |"
        )

    tr_modes = p["workloads"]["trajectory_resumption"]["modes"]
    lines.extend(
        [
            "",
            "## Trajectory Resumption — Real CPU Compaction Speedup (`seed=42`)",
            "",
            "| Mode | Compaction Latency (ms) | Speedup vs Autoregressive Text | Resumption Accuracy |",
            "|---|---:|---:|---:|",
        ]
    )
    for mode in ALL_MODES:
        m = tr_modes[mode]
        lines.append(
            f"| `{mode}` | {m['compaction_latency_ms']:.3f} | "
            f"{m['compaction_speedup_vs_text_x']:.2f}x | {m['accuracy'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Primary vs Refutation Summary",
            "",
            "| Run | Seed | Best Latent Mode | Best Latent Mean Acc | `text_truncation` Mean Acc | Gain | Best Compaction Speedup |",
            "|---|---:|---|---:|---:|---:|---:|",
            (
                f"| Primary | {p['seed']} | `{p['summary']['best_latent_mode']}` | "
                f"{p['summary']['best_latent_mean_accuracy'] * 100:.1f}% | "
                f"{p['summary']['text_truncation_mean_accuracy'] * 100:.1f}% | "
                f"+{p['summary']['accuracy_gain_pp']:.1f} pp | "
                f"{p['summary']['best_compaction_speedup_vs_text_x']:.2f}x |"
            ),
            (
                f"| Refutation | {r['seed']} | `{r['summary']['best_latent_mode']}` | "
                f"{r['summary']['best_latent_mean_accuracy'] * 100:.1f}% | "
                f"{r['summary']['text_truncation_mean_accuracy'] * 100:.1f}% | "
                f"+{r['summary']['accuracy_gain_pp']:.1f} pp | "
                f"{r['summary']['best_compaction_speedup_vs_text_x']:.2f}x |"
            ),
            "",
            "## Sample Dual-Channel Provenance Envelope (`LatentContextReceipt`)",
            "",
            f"- **Receipt ID:** `{receipt['receipt_id']}`",
            f"- **Write Mode:** `{receipt['write_mode']}` (`{receipt['raw_token_count']} -> {receipt['latent_slot_count']}` slots, `{receipt['compression_ratio']}x`)",
            f"- **Source SHA-256:** `{receipt['source_sha256']}`",
            f"- **Latent Tensor SHA-256:** `{receipt['latent_tensor_sha256']}`",
            f"- **Backbone SHA-256:** `{receipt['backbone_sha256']}`",
            f"- **Policy Envelope Digest:** `{receipt['policy_envelope_digest']}`",
            f"- **Human Summary Projection:** {receipt['human_summary_projection']}",
            "",
        ]
    )
    return "\n".join(lines)


def write_benchmark_artifacts(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "activation_context_benchmark.json"
    md_path = out_dir / "activation_context_benchmark.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_benchmark_markdown(report), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Zero-GPU PyTorch Programmable Latent Context Lab benchmark (MIT CSAIL 2612.15697v1)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write activation_context_benchmark.{json,md}",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs=2,
        default=[42, 137],
        metavar=("PRIMARY_SEED", "REFUTATION_SEED"),
        help="Primary and refutation seeds (default: 42 137).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report to stdout.",
    )
    args = parser.parse_args(argv)

    avail: TorchAvailability = check_torch()
    if not avail.available:
        raise RuntimeError(avail.reason or "torch is required to run activation_contexts benchmark")

    report = run_activation_context_benchmark(
        primary_seed=args.seeds[0],
        refutation_seed=args.seeds[1],
    )
    if args.out_dir is not None:
        json_path, md_path = write_benchmark_artifacts(report, args.out_dir)
        if not args.json:
            print(
                f"Wrote {json_path} and {md_path} "
                f"(gate_passed={report['gate_passed']}, "
                f"best_latent={report['primary_run']['summary']['best_latent_mode']}, "
                f"gain=+{report['primary_run']['summary']['accuracy_gain_pp']}pp, "
                f"speedup={report['primary_run']['summary']['best_compaction_speedup_vs_text_x']}x)"
            )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
