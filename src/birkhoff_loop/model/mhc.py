"""Birkhoff-Polytope Hyper-Connections: mHC-lite (Jan 2026, arXiv:2601.05732) & Sinkhorn mHC (2512.24880).

Supports two mathematically rigorous parameterizations of doubly stochastic H_res in B_n:
  1. `mode="bvn"` (DEFAULT — mHC-lite, Yang & Gao, Jan 2026):
     Exact Birkhoff-von Neumann convex combination over all n! permutation matrices
     (for n=4, 4! = 24 matrices):
         H_res = sum_{k=1}^{n!} softmax(z)_k * P_k
     Initialized with identity permutation logit = 0.0 and all other permutations = -8.0.
     Zero approximation error (1e-7 exact doubly stochasticity!), faster than 20 Sinkhorn
     iterations, and exact smooth autograd with zero custom kernel required.
  2. `mode="sinkhorn"` (DeepSeek mHC, Dec 2025):
     Fused Triton 4x4 register-resident log-Sinkhorn-Knopp projection with PyTorch fallback.
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import fast_mhc_stream_write, fast_sinkhorn_knopp, sinkhorn_knopp_pytorch
from .primitives import RMSNorm


def build_permutation_basis(n: int) -> torch.Tensor:
    """Return all n! permutation matrices of size [n!, n, n] with index 0 == identity I_n."""
    if n > 5:
        raise ValueError(f"Exact BvN permutation basis requires n <= 5 (n! grows rapidly), got {n}")
    perms = list(itertools.permutations(range(n)))
    # Guarantee index 0 is strictly the identity permutation (0, 1, ..., n-1)
    ident = tuple(range(n))
    perms.remove(ident)
    perms.insert(0, ident)

    basis = torch.zeros((len(perms), n, n), dtype=torch.float32)
    for k, perm in enumerate(perms):
        for row, col in enumerate(perm):
            basis[k, row, col] = 1.0
    return basis


def sinkhorn_knopp(
    logits: torch.Tensor,
    num_iters: int = 15,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project unconstrained [..., n, n] logits onto the Birkhoff polytope (doubly stochastic)."""
    return fast_sinkhorn_knopp(logits, num_iters=num_iters, eps=eps)


class ManifoldHyperConnection(nn.Module):
    """One Birkhoff-constrained Hyper-Connection wrapper on an n-stream state [B, T, n, D].

    Supports `mode="bvn"` (mHC-lite exact Birkhoff-von Neumann, Jan 2026) and
    `mode="sinkhorn"` (DeepSeek mHC, Dec 2025) with one fused `phi_all` GEMM.
    """

    def __init__(
        self,
        d_model: int,
        n_streams: int = 4,
        mode: str = "bvn",
        sinkhorn_iters: int = 15,
        alpha_init: float = 0.01,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if mode not in ("bvn", "sinkhorn"):
            raise ValueError(f"Unknown mHC mode '{mode}'. Expected 'bvn' or 'sinkhorn'.")
        self.d_model = d_model
        self.n_streams = n_streams
        self.mode = mode
        self.sinkhorn_iters = sinkhorn_iters

        flat_dim = n_streams * d_model
        self.norm = RMSNorm(flat_dim, eps=norm_eps)

        # Dynamic scaling scalars initialized small (alpha = 0.01) for identity start
        self.alpha_pre = nn.Parameter(torch.tensor(alpha_init))
        self.alpha_post = nn.Parameter(torch.tensor(alpha_init))
        self.alpha_res = nn.Parameter(torch.tensor(alpha_init))

        # Static biases for H_pre (~1/n) and H_post (~1.0)
        pre_p = 1.0 / n_streams
        pre_logit = math.log(pre_p / max(1e-6, 1.0 - pre_p))
        self.bias_pre = nn.Parameter(torch.full((n_streams,), pre_logit))
        self.bias_post = nn.Parameter(torch.zeros(n_streams))

        if mode == "bvn":
            perm_basis = build_permutation_basis(n_streams)  # [n!, n, n]
            self.n_perms = perm_basis.shape[0]
            # Flatten basis to [n!, n*n] for a single ultra-fast Tensor Core matmul!
            self.register_buffer("perm_basis_flat", perm_basis.view(self.n_perms, n_streams * n_streams))
            res_out_dim = self.n_perms
            # mHC-lite exact paper init (arXiv:2601.05732): identity=0.0, all others=-8.0
            res_bias = torch.full((self.n_perms,), -8.0)
            res_bias[0] = 0.0
            self.bias_res = nn.Parameter(res_bias)
        else:
            self.n_perms = 0
            res_out_dim = n_streams * n_streams
            res_bias = torch.zeros(n_streams, n_streams)
            res_bias.fill_diagonal_(4.0)
            self.bias_res = nn.Parameter(res_bias)

        # Single fused GEMM outputting [H_pre (n), H_post (n), H_res_logits (n! or n^2)]
        self.phi_all = nn.Linear(flat_dim, 2 * n_streams + res_out_dim, bias=False)
        nn.init.normal_(self.phi_all.weight, std=1.0 / math.sqrt(flat_dim))

    def compute_mappings(
        self,
        x_streams: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (H_pre [B,T,n], H_post [B,T,n], H_res [B,T,n,n])."""
        bsz, seq_len, n, d = x_streams.shape
        x_flat = self.norm(x_streams.reshape(bsz, seq_len, n * d))

        res_dim = self.n_perms if self.mode == "bvn" else n * n
        raw_pre, raw_post, raw_res = self.phi_all(x_flat).split((n, n, res_dim), dim=-1)

        h_pre = torch.sigmoid(self.alpha_pre * raw_pre + self.bias_pre).to(x_streams.dtype)
        h_post = (2.0 * torch.sigmoid(self.alpha_post * raw_post + self.bias_post)).to(x_streams.dtype)

        if self.mode == "bvn":
            # Exact Birkhoff-von Neumann convex combination via 1 softmax + 1 matmul!
            perm_weights = F.softmax((self.alpha_res * raw_res + self.bias_res).float(), dim=-1)
            h_res = torch.matmul(perm_weights, self.perm_basis_flat.float()).view(bsz, seq_len, n, n)
            h_res = h_res.to(x_streams.dtype)
        else:
            h_res_logits = self.alpha_res * raw_res.view(bsz, seq_len, n, n) + self.bias_res
            h_res = sinkhorn_knopp(h_res_logits, num_iters=self.sinkhorn_iters).to(x_streams.dtype)
        return h_pre, h_post, h_res

    def read(self, x_streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        """Aggregate n streams into a single [B, T, D] sublayer input (Inductor-fusible)."""
        return (h_pre.to(x_streams.dtype).unsqueeze(-1) * x_streams).sum(dim=-2)

    def write(
        self,
        x_streams: torch.Tensor,
        sublayer_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        """Mix residual streams via exact Birkhoff H_res and scatter sublayer output (fused Triton on CUDA)."""
        return fast_mhc_stream_write(x_streams, sublayer_out, h_post, h_res)


__all__ = [
    "ManifoldHyperConnection",
    "build_permutation_basis",
    "sinkhorn_knopp",
    "sinkhorn_knopp_pytorch",
]
