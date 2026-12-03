"""Memory-efficient Chunked Linear Cross-Entropy with exact zero-VRAM z-loss.

Uses `torch.utils.checkpoint` over token chunks (default 2048) with native fused
`F.cross_entropy` + optional Olmicro/PaLM z-loss (`alpha * logsumexp(logits)^2`).
This stays 100% inside `torch.compile` / TorchInductor with zero custom autograd
graph breaks while avoiding materializing the full `[B*T, V]` logit tensor in HBM.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _chunk_ce_and_zloss(
    h_chunk: torch.Tensor,
    weight: torch.Tensor,
    t_chunk: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float,
) -> torch.Tensor:
    logits = F.linear(h_chunk, weight.to(h_chunk.dtype)).float()
    loss = F.cross_entropy(logits, t_chunk, ignore_index=ignore_index, reduction="sum")
    if z_loss_weight > 0.0:
        valid = (t_chunk != ignore_index).float()
        lse = torch.logsumexp(logits, dim=-1)
        loss = loss + z_loss_weight * ((lse * lse) * valid).sum()
    return loss


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 2048,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
) -> torch.Tensor:
    """Exact linear + cross-entropy (+ optional z-loss) without [B*T, V] logit HBM."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n_tokens = h_flat.shape[0]
    valid_count = (t_flat != ignore_index).sum().clamp_min(1).float()
    z_w = float(z_loss_weight)

    if n_tokens <= chunk_size:
        return _chunk_ce_and_zloss(h_flat, weight, t_flat, ignore_index, z_w) / valid_count

    use_ckpt = torch.is_grad_enabled() and (h_flat.requires_grad or weight.requires_grad)
    total_loss = torch.zeros((), device=h_flat.device, dtype=torch.float32)
    for start in range(0, n_tokens, chunk_size):
        end = min(n_tokens, start + chunk_size)
        h_c = h_flat[start:end]
        t_c = t_flat[start:end]
        if use_ckpt:
            chunk_loss = checkpoint(
                _chunk_ce_and_zloss,
                h_c,
                weight,
                t_c,
                ignore_index,
                z_w,
                use_reentrant=False,
            )
        else:
            chunk_loss = _chunk_ce_and_zloss(h_c, weight, t_c, ignore_index, z_w)
        total_loss = total_loss + chunk_loss
    return total_loss / valid_count
