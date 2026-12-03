"""Multi-Head Loop-Native Attention Residuals (Block AttnRes + MHAR + InfiLoop + ARLoop).

Synthesizes four residual-routing mechanisms into a single depth-attention module:
  1. Block AttnRes (Kimi, Mar 2026, arXiv:2603.15031): depth-wise softmax over RMSNorm'd blocks
  2. Multi-Head Attention Residuals — MHAR (Jul 2026): splits pseudo-query w_l into H per-subspace
     heads so distinct feature subspaces attend independently across depth (0 extra parameters!)
  3. InfiLoop Temporal Decay (Oct 2026, arXiv:2610.14191): learned per-head decay bias
     `-softplus(rho_h) * dist` prevents "latent overthinking" across repeated loop passes
  4. ARLoop Sliding Depth Window (Nov 2026, arXiv:2611.05234): bounds historical depth stack to
     the most recent `window` blocks for O(1) depth memory at arbitrary test-time recurrences
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm


class BlockAttnRes(nn.Module):
    """Multi-Head Loop-Native Block Attention Residuals (MHAR + InfiLoop + ARLoop)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        window: int = 0,
        use_infiloop_decay: bool = True,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by attn_res_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.use_infiloop_decay = use_infiloop_decay

        self.key_norm = RMSNorm(d_model, eps=norm_eps)
        # Zero-initialized pseudo-query -> exact uniform depth routing at Step 0 (0 extra params vs H=1)
        self.pseudo_query = nn.Parameter(torch.zeros(n_heads, self.head_dim))

        if use_infiloop_decay:
            # Small negative init -> softplus(-4.0) ≈ 0.018 gentle initial recency preference
            self.decay_raw = nn.Parameter(torch.full((n_heads,), -4.0))
        else:
            self.decay_raw = None

    def forward(
        self,
        completed_blocks: list[torch.Tensor],
        partial_block: torch.Tensor,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Attend over recent historical blocks + active partial_block [B, T, S, D]."""
        if not completed_blocks:
            if return_weights:
                ones = torch.ones(
                    (1, *partial_block.shape[:-1], self.n_heads),
                    device=partial_block.device,
                    dtype=partial_block.dtype,
                )
                return partial_block, ones
            return partial_block

        # ARLoop (Nov 2026): restrict depth history to recent sliding window when window > 0
        sources = [*completed_blocks, partial_block]
        if self.window > 0 and len(sources) > self.window:
            sources = sources[-self.window :]

        m_len = len(sources)
        v_stack = torch.stack(sources, dim=0)  # [M, B, T, S, D]
        k_stack = self.key_norm(v_stack)  # [M, B, T, S, D]

        # MHAR (Jul 2026): reshape D -> (H, d_h) for independent per-subspace depth routing
        bsz, seq_len, n_streams, _ = partial_block.shape
        v_heads = v_stack.view(m_len, bsz, seq_len, n_streams, self.n_heads, self.head_dim)
        k_heads = k_stack.view(m_len, bsz, seq_len, n_streams, self.n_heads, self.head_dim)

        scale = self.head_dim**-0.5
        q_heads = self.pseudo_query.to(k_heads.dtype)
        logits = (k_heads * q_heads).sum(dim=-1, dtype=torch.float32) * scale

        # InfiLoop (Oct 2026): learned per-head temporal decay over depth distance (M-1 .. 0)
        if self.decay_raw is not None:
            dist = torch.arange(m_len - 1, -1, -1, device=logits.device, dtype=torch.float32)
            gamma = F.softplus(self.decay_raw.float())  # [H] >= 0
            logits = logits - dist[:, None, None, None, None] * gamma[None, None, None, None, :]

        weights = F.softmax(logits, dim=0).to(v_stack.dtype)  # [M, B, T, S, H]
        out_heads = (weights.unsqueeze(-1) * v_heads).sum(dim=0)
        out = out_heads.reshape(bsz, seq_len, n_streams, self.d_model)

        if return_weights:
            return out, weights
        return out
