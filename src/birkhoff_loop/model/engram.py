"""DeepSeek Engram: Vectorized Single-Gather O(1) Multi-Head N-Gram Hash Memory.

Performance optimization:
  - Packs all `len(orders) * num_heads` hash tables into ONE contiguous `mega_table`
    embedding with precomputed `head_offsets`, replacing 16 separate Embedding launches
    with ONE vectorized hash computation + ONE fused `F.embedding` gather!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import fast_engram_hash
from .primitives import CausalShortConv, RMSNorm

_HASH_PRIMES: tuple[tuple[int, int, int], ...] = (
    (1000003, 1000033, 1000037),
    (1000039, 1000081, 1000099),
    (1000117, 1000121, 1000133),
    (1000151, 1000159, 1000171),
    (1000183, 1000187, 1000193),
    (1000199, 1000211, 1000213),
    (1000231, 1000249, 1000253),
    (1000273, 1000289, 1000291),
    (1000303, 1000313, 1000333),
    (1000357, 1000367, 1000381),
    (1000393, 1000397, 1000403),
    (1000409, 1000423, 1000427),
)


def build_canonical_vocab_map(vocab_size: int = 50304, tokenizer_name: str = "gpt2") -> torch.Tensor:
    """Build deterministic NFKC surface-normalized canonical ID table for any supported tokenizer."""
    try:
        from ..data.tokenizer import get_tokenizer

        return get_tokenizer(tokenizer_name).build_canonical_map(vocab_size)
    except Exception:
        return torch.arange(vocab_size, dtype=torch.long)


build_gpt2_canonical_map = build_canonical_vocab_map


class EngramMemory(nn.Module):
    """Vectorized O(1) Conditional N-gram hash memory with context-aware gating."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        engram_dim: int = 256,
        num_heads: int = 8,
        table_size: int = 65537,
        orders: tuple[int, ...] = (2, 3),
        gate_bias_init: float = -3.0,
        norm_eps: float = 1e-6,
        canonical_map: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if engram_dim % num_heads != 0:
            raise ValueError(f"engram_dim ({engram_dim}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.engram_dim = engram_dim
        self.num_heads = num_heads
        self.head_dim = engram_dim // num_heads
        self.table_size = table_size
        self.orders = orders
        self.max_order = max(orders)
        self.total_heads = len(orders) * num_heads

        if canonical_map is None:
            canonical_map = torch.arange(vocab_size, dtype=torch.long)
        self.register_buffer("canonical_map", canonical_map.long(), persistent=True)

        # Precompute vectorized multiplier matrix [total_heads, max_order] and active mask
        # so all (order, head) hashes evaluate in ONE tensorized pass with ZERO Python loops!
        mults = torch.zeros((self.total_heads, self.max_order), dtype=torch.int64)
        active = torch.zeros((self.total_heads, self.max_order), dtype=torch.int64)
        h_flat = 0
        for order in orders:
            for h in range(num_heads):
                primes = _HASH_PRIMES[h % len(_HASH_PRIMES)]
                for s in range(order):
                    mults[h_flat, s] = primes[s % 3] + 97 * (order + 1) + 31 * h
                    active[h_flat, s] = 1
                h_flat += 1
        self.register_buffer("hash_mults", mults, persistent=False)
        self.register_buffer("hash_active", active, persistent=False)
        self.register_buffer(
            "head_offsets",
            torch.arange(self.total_heads, dtype=torch.int64) * table_size,
            persistent=False,
        )

        # Single contiguous mega-table: ONE fused F.embedding gather instead of 16 launches!
        self.tables = nn.Embedding(self.total_heads * table_size, self.head_dim)
        nn.init.normal_(self.tables.weight, std=0.02)

        concat_dim = len(orders) * engram_dim
        # Fused key+value projection (1 GEMM instead of 2)
        self.w_kv = nn.Linear(concat_dim, 2 * d_model, bias=False)
        self.h_norm = RMSNorm(d_model, eps=norm_eps)
        self.k_norm = RMSNorm(d_model, eps=norm_eps)

        self.gate_bias = nn.Parameter(torch.tensor(gate_bias_init))
        self.short_conv = CausalShortConv(d_model, kernel_size=4)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)  # Pure residual identity at Step 0

    def lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Vectorized single-gather O(1) N-gram lookup (fused Triton hash on CUDA)."""
        bsz, seq_len = token_ids.shape
        canon = self.canonical_map[token_ids.clamp(0, self.vocab_size - 1)]  # [B, T]
        global_idx = fast_engram_hash(
            canon, self.hash_mults, self.hash_active, self.head_offsets, self.table_size
        )
        gathered = self.tables(global_idx)  # [B, T, total_heads, head_dim]
        return gathered.reshape(bsz, seq_len, self.total_heads * self.head_dim)

    def forward(
        self,
        h: torch.Tensor,
        token_ids: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        token_prefix_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inject context-gated static memory into hidden state h [B, T, D]."""
        z_full = self.lookup(token_ids)
        z = (z_full[:, token_prefix_len:] if token_prefix_len > 0 else z_full).to(h.dtype)

        k_raw, v_raw = self.w_kv(z).chunk(2, dim=-1)
        k_mem = self.k_norm(k_raw)
        h_normed = self.h_norm(h)

        score = (h_normed * k_mem).sum(dim=-1, keepdim=True) / (self.d_model**0.5)
        alpha = torch.sigmoid(score + self.gate_bias.to(score.dtype))

        gated_val = alpha * v_raw
        smoothed, next_conv = self.short_conv(gated_val, conv_state=conv_state)
        delta = self.out_proj(F.silu(smoothed))
        return delta, alpha, next_conv
