"""Core Transformer Primitives: RMSNorm / Derf, RoPE, CausalShortConv, SmearGate,
SwiGLU, and FlashAttention-Native DIFF V2 / Gated Attention with v_0 Value Residuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import fast_diff_v2_cancel


class RMSNorm(nn.Module):
    """Fused Root Mean Square Layer Normalization via native PyTorch `F.rms_norm`."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


class Derf(nn.Module):
    """Dynamic Erf normalization-free layer (CVPR 2026, arXiv:2512.10938): gamma * erf(alpha*x + s) + beta."""

    def __init__(self, dim: int, alpha_init: float = 0.5) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.shift = nn.Parameter(torch.tensor(0.0))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.erf(self.alpha * x + self.shift) * self.weight + self.bias


def build_norm(dim: int, norm_type: str = "rmsnorm", eps: float = 1e-6) -> nn.Module:
    if norm_type == "rmsnorm":
        return RMSNorm(dim, eps=eps)
    if norm_type == "derf":
        return Derf(dim)
    raise ValueError(f"Unknown norm_type '{norm_type}'. Expected 'rmsnorm' or 'derf'.")


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embeddings (RoPE) with dynamic sequence extension."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def get_cos_sin(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if needed > self.cos_cached.shape[0]:
            self._build_cache(needed)
        return (
            self.cos_cached[offset:needed],
            self.sin_cached[offset:needed],
        )


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to tensor x of shape [B, H, T, D]."""
    d2 = x.shape[-1] // 2
    cos_b = cos[None, None, :, :].to(x.dtype)
    sin_b = sin[None, None, :, :].to(x.dtype)
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos_b - x2 * sin_b, x1 * sin_b + x2 * cos_b], dim=-1)


class CausalShortConv(nn.Module):
    """4-tap causal depthwise 1D residual conv (Inkling sconv / Allen-Zhu Canon Layer)."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact causal 1D depthwise conv directly in [B, T, D] layout (no transpose or cuDNN overhead)."""
        seq_len = x.shape[1]
        pad_len = self.kernel_size - 1
        if conv_state is None:
            padded = F.pad(x, (0, 0, pad_len, 0))
        else:
            padded = torch.cat([conv_state.transpose(1, 2).to(x.dtype), x], dim=1)
        next_state = (
            padded[:, -pad_len:, :].transpose(1, 2).detach()
            if pad_len > 0
            else padded[:, :0, :].transpose(1, 2)
        )
        w = self.conv.weight[:, 0, :].to(x.dtype)  # [D, K]
        y = self.conv.bias.to(x.dtype) + padded[:, pad_len : pad_len + seq_len, :] * w[:, pad_len]
        for k in range(pad_len):
            y = y + padded[:, k : k + seq_len, :] * w[:, k]
        return x + y, next_state


class SmearGate(nn.Module):
    """Cheap gated 1-token causal smear right after token embedding.

    Frees attention heads from wasting capacity acting as trivial previous-token heads.
    Supports exact rolling 1-token state during KV-cached decoding.
    """

    def __init__(self, d_model: int, gate_dim: int = 12) -> None:
        super().__init__()
        self.gate_dim = min(gate_dim, d_model)
        self.gate_proj = nn.Linear(self.gate_dim, 1, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -2.0)  # gentle initial smear (~0.12)

    def forward(
        self,
        x: torch.Tensor,
        prev_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, T, D], optional prev_emb: [B, 1, D]. Returns (smeared_x, next_prev_emb)."""
        if prev_emb is None:
            zeros = torch.zeros((x.shape[0], 1, x.shape[2]), device=x.device, dtype=x.dtype)
            shifted = torch.cat([zeros, x[:, :-1, :]], dim=1)
        else:
            shifted = torch.cat([prev_emb, x[:, :-1, :]], dim=1)
        gate = torch.sigmoid(self.gate_proj(x[:, :, : self.gate_dim]))
        next_prev = x[:, -1:, :].detach()
        return x + gate * shifted, next_prev


class SwiGLUFFN(nn.Module):
    """Fused gate+up SwiGLU feed-forward network (no biases, Dion3/Muon-friendly)."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


@dataclass
class LayerKVCache:
    """Independent per-logical-visit KV + short-conv state (mirrors Inkling 2 Mini)."""

    k: torch.Tensor | None = None  # [B, n_kv_heads, T_past, head_dim]
    v: torch.Tensor | None = None  # [B, n_kv_heads, T_past, head_dim]
    conv_state: torch.Tensor | None = None  # [B, D, k-1]

    @property
    def seq_len(self) -> int:
        return 0 if self.k is None else int(self.k.shape[2])


class QwenGatedAttention(nn.Module):
    """Unified High-Throughput Attention supporting:
      - `attention_type="diff_v2"` (DIFF V2): doubled 2h Q heads running through
        ONE native FlashAttention GQA call, interleaved split `attn[:, 0::2] - sigmoid(lam(x)) * attn[:, 1::2]`,
        zero per-head RMSNorm, identical KV cache footprint to standard GQA.
      - `attention_type="gated_gqa"`: post-SDPA head-wise sigmoid gate.
      - Optional `ARLoop` / ResFormer `v_0` value residual mixing: `v = (1-g)*v + g*v_0`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        attention_type: str = "diff_v2",
        use_qk_norm: bool = True,
        use_gated_attention: bool = True,
        use_value_residual: bool = True,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        if attention_type not in ("diff_v2", "gated_gqa"):
            raise ValueError(f"Unknown attention_type '{attention_type}'. Expected 'diff_v2' or 'gated_gqa'.")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.attention_type = attention_type
        self.q_heads = (2 * n_heads) if attention_type == "diff_v2" else n_heads
        self.n_rep = self.q_heads // n_kv_heads
        self.head_dim = head_dim
        self.q_dim = self.q_heads * head_dim
        self.out_dim = n_heads * head_dim
        self.kv_dim = n_kv_heads * head_dim
        self.use_qk_norm = use_qk_norm
        self.use_gated_attention = use_gated_attention and (attention_type == "gated_gqa")
        self.use_value_residual = use_value_residual

        # Single fused QKV projection for Tensor Core efficiency
        self.w_qkv = nn.Linear(d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.w_o = nn.Linear(self.out_dim, d_model, bias=False)

        if use_qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=norm_eps)

        # DIFF V2 (2026): token-specific, head-wise projected lambda bounded via sigmoid
        if attention_type == "diff_v2":
            self.w_lambda = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.w_lambda.weight)
            nn.init.constant_(self.w_lambda.bias, -1.0)  # sigmoid(-1) ~ 0.27 smooth noise cancel
        elif self.use_gated_attention:
            self.w_gate = nn.Linear(d_model, self.out_dim, bias=True)
            nn.init.zeros_(self.w_gate.weight)
            nn.init.constant_(self.w_gate.bias, 2.0)

        # ARLoop (Nov 2026) / ResFormer learnable per-KV-head value residual anchor gate
        if use_value_residual:
            self.v_res_logit = nn.Parameter(torch.full((1, n_kv_heads, 1, 1), -2.2))  # sigmoid ~ 0.10

        self.register_buffer("last_max_logit", torch.zeros((), dtype=torch.float32), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: LayerKVCache | None = None,
        v0: torch.Tensor | None = None,
        track_max_logit: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (attn_output [B, T, D], raw_v_current [B, n_kv_heads, T, head_dim])."""
        bsz, seq_len, _ = x.shape
        offset = 0 if kv_cache is None else kv_cache.seq_len

        qkv = self.w_qkv(x)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(bsz, seq_len, self.q_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_cur = v.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # ARLoop (Nov 2026) value residual anchoring to first-layer values v0
        v_eff = v_cur
        if self.use_value_residual and v0 is not None:
            g_v = torch.sigmoid(self.v_res_logit).to(v_cur.dtype)
            v_eff = (1.0 - g_v) * v_cur + g_v * v0.to(v_cur.dtype)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = rope.get_cos_sin(seq_len, offset=offset)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            if kv_cache.k is not None:
                k = torch.cat([kv_cache.k, k], dim=2)
                v_eff = torch.cat([kv_cache.v, v_eff], dim=2)
            kv_cache.k = k
            kv_cache.v = v_eff

        if track_max_logit and self.training:
            with torch.no_grad():
                q_max_norm = q.float().norm(dim=-1).max()
                k_max_norm = k.float().norm(dim=-1).max()
                self.last_max_logit.copy_(q_max_norm * k_max_norm / (self.head_dim**0.5))

        is_causal = kv_cache is None or (offset == 0 and seq_len > 1)
        attn_mask = None
        if kv_cache is not None and offset > 0 and seq_len > 1:
            total_k = k.shape[2]
            q_pos = torch.arange(offset, offset + seq_len, device=x.device)[:, None]
            k_pos = torch.arange(total_k, device=x.device)[None, :]
            attn_mask = k_pos <= q_pos
            is_causal = False

        # ONE native FlashAttention GQA call — handles BOTH DIFF V2 (2h Q heads) and standard GQA!
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v_eff,
            attn_mask=attn_mask,
            is_causal=is_causal,
            enable_gqa=(self.n_rep > 1),
        )  # [B, q_heads, T, head_dim]

        if self.attention_type == "diff_v2":
            # Fused Triton interleaved cancellation + head transpose on CUDA, exact PyTorch on CPU
            y = fast_diff_v2_cancel(attn, self.w_lambda(x))
        else:
            y = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.out_dim)
            if self.use_gated_attention:
                y = y * torch.sigmoid(self.w_gate(x))

        return self.w_o(y), v_cur
