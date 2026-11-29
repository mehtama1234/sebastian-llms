from __future__ import annotations

import torch
from torch import Tensor, nn

from qwen3_parity.scratch.config import QWEN3_0_6B_CONFIG, Qwen3DenseConfig
from qwen3_parity.scratch.layers import (
    KVCache,
    Qwen3DecoderLayer,
    RMSNorm,
    RopeCache,
    build_rope_cache,
)


def build_causal_mask(
    seq_len: int,
    *,
    past_len: int = 0,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if past_len < 0:
        raise ValueError(f"past_len must be non-negative, got {past_len}")
    total_len = past_len + seq_len
    mask = torch.full((seq_len, total_len), float("-inf"), device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=past_len + 1)
    return mask.unsqueeze(0).unsqueeze(0)


def _sample_next_token(
    logits: Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample next token IDs of shape (batch, 1) from final-step logits (batch, vocab)."""
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / temperature
    probs = torch.softmax(scaled, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the smallest prefix whose cumulative probability reaches top_p (always keep rank 0)
        remove_mask = (cumprobs - sorted_probs) > top_p
        remove_mask[..., 0] = False
        filtered_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)
        sampled_sorted = torch.multinomial(filtered_probs, num_samples=1, generator=generator)
        return torch.gather(sorted_indices, dim=-1, index=sampled_sorted)

    return torch.multinomial(probs, num_samples=1, generator=generator)


class Qwen3ScratchModel(nn.Module):
    def __init__(self, config: Qwen3DenseConfig = QWEN3_0_6B_CONFIG) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._rope_cache: RopeCache | None = None

    def create_kv_cache(self) -> KVCache:
        return KVCache(self.config.num_hidden_layers)

    def _get_rope_cache(self, device: torch.device) -> RopeCache:
        if self._rope_cache is None or self._rope_cache.cos.device != device:
            self._rope_cache = build_rope_cache(
                head_dim=self.config.head_dim,
                max_position_embeddings=self.config.max_position_embeddings,
                rope_theta=self.config.effective_rope_theta(),
                device=device,
            )
        return self._rope_cache

    def forward(
        self,
        input_ids: Tensor,
        *,
        kv_cache: KVCache | None = None,
        offset: int | None = None,
    ) -> Tensor:
        x = self.embed_tokens(input_ids)
        rope_cache = self._get_rope_cache(x.device)
        past_len = kv_cache.seq_len if kv_cache is not None else 0
        pos_offset = past_len if offset is None else offset
        attention_mask = build_causal_mask(
            input_ids.shape[1], past_len=past_len, device=x.device, dtype=x.dtype
        )

        for layer_idx, layer in enumerate(self.layers):
            x = layer(
                x,
                rope_cache=rope_cache,
                attention_mask=attention_mask,
                offset=pos_offset,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
            )

        x = self.norm(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Autoregressive decoding supporting greedy and temperature/top-p sampling."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError(f"input_ids must have shape (batch, seq_len >= 1), got {tuple(input_ids.shape)}")

        generated = input_ids.clone()
        if max_new_tokens == 0:
            return generated

        batch_size = generated.shape[0]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=generated.device)
        kv_cache = self.create_kv_cache() if use_cache else None

        logits = self.forward(generated, kv_cache=kv_cache)

        for step in range(max_new_tokens):
            next_token = _sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_p=top_p,
                generator=generator,
            )
            if eos_token_id is not None:
                eos_fill = torch.full_like(next_token, eos_token_id)
                next_token = torch.where(finished.unsqueeze(1), eos_fill, next_token)
                finished = finished | (next_token.squeeze(1) == eos_token_id)

            generated = torch.cat((generated, next_token), dim=1)

            if eos_token_id is not None and bool(finished.all()):
                break

            if step + 1 < max_new_tokens:
                if use_cache:
                    logits = self.forward(next_token, kv_cache=kv_cache)
                else:
                    logits = self.forward(generated)

        return generated
