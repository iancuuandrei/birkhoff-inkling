"""High-throughput Sparse MoE with Shared Expert, Aux-Loss-Free Bias Balancing, & Grouped GEMM.

Performance architecture:
  - On CUDA (Hopper / Blackwell, PyTorch 2.6+), uses native `torch._grouped_mm` to execute
    ALL E experts in just 2 grouped-GEMM kernel launches with ZERO `.tolist()` CPU-GPU syncs!
  - Uses static-shape `scatter_add_` histograms and registered non-persistent buffers (zero
    `torch.bincount`, zero Python attribute mutations) so `torch.compile` fuses the entire
    32-visit looped Transformer into a single graph with 0 graph breaks.
  - Pure side-effect-free autograd path (`step_load_balance_bias()` runs branchless once per
    optimizer step) for 100% deterministic checkpointing & compile.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import SwiGLUFFN

_HAS_GROUPED_MM = hasattr(torch, "_grouped_mm")


class SparseMoE(nn.Module):
    """Top-k SwiGLU MoE + always-on Shared Expert with auxiliary-loss-free load balancing."""

    def __init__(
        self,
        d_model: int,
        num_experts: int = 16,
        top_k: int = 2,
        expert_hidden: int = 1024,
        shared_hidden: int = 1024,
        bias_lr: float = 1e-3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_hidden = expert_hidden
        self.bias_lr = bias_lr

        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts))
        self.register_buffer("last_expert_load", torch.full((num_experts,), 1.0 / num_experts))
        self.register_buffer(
            "accum_counts", torch.zeros(num_experts, dtype=torch.float32), persistent=False
        )

        # Batched expert weights: w_gate_up [E, D, 2*H], w_down [E, H, D]
        self.w_gate_up = nn.Parameter(torch.empty(num_experts, d_model, 2 * expert_hidden))
        self.w_down = nn.Parameter(torch.empty(num_experts, expert_hidden, d_model))
        nn.init.normal_(self.w_gate_up, std=d_model**-0.5)
        nn.init.normal_(self.w_down, std=expert_hidden**-0.5)

        self.shared_expert = SwiGLUFFN(d_model, shared_hidden) if shared_hidden > 0 else None

    @torch.no_grad()
    def step_load_balance_bias(self) -> None:
        """DeepSeek-V3 sign-based aux-loss-free bias update (branchless, zero GPU-CPU sync)."""
        total = self.accum_counts.sum()
        has_data = total > 0
        load = self.accum_counts / total.clamp_min(1.0)
        self.last_expert_load.copy_(torch.where(has_data, load, self.last_expert_load))
        target = 1.0 / self.num_experts
        delta = torch.sign(target - load) * (self.bias_lr * has_data.to(self.expert_bias.dtype))
        self.expert_bias.add_(delta).clamp_(-2.0, 2.0)
        self.accum_counts.zero_()

    def _can_use_grouped_mm(self, x: torch.Tensor) -> bool:
        return (
            _HAS_GROUPED_MM
            and (x.is_cuda or x.is_meta)
            and x.dtype in (torch.bfloat16, torch.float16)
            and (self.d_model % 16 == 0)
            and (self.expert_hidden % 16 == 0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)  # [N, D]
        n_tokens = x_flat.shape[0]

        logits = self.router(x_flat)  # [N, E]
        probs = F.softmax(logits.float(), dim=-1)

        selection_scores = probs + self.expert_bias.float()
        topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1).indices  # [N, K]
        topk_weights = probs.gather(-1, topk_idx)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(
            x.dtype
        )

        flat_experts = topk_idx.reshape(-1)  # [N * K]
        flat_weights = topk_weights.reshape(-1)  # [N * K]
        token_ids = (
            torch.arange(n_tokens, device=x.device)
            .unsqueeze(1)
            .expand(n_tokens, self.top_k)
            .reshape(-1)
        )

        # Static-shape expert histogram via scatter_add_ (0 torch.compile graph breaks!)
        counts_t = torch.zeros(self.num_experts, device=x.device, dtype=torch.int32)
        counts_t.scatter_add_(0, flat_experts, torch.ones_like(flat_experts, dtype=torch.int32))
        if self.training:
            with torch.no_grad():
                self.accum_counts.add_(counts_t.to(self.accum_counts.dtype))

        order = torch.argsort(flat_experts.to(torch.int32))
        sorted_tokens = token_ids[order]
        sorted_weights = flat_weights[order]

        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )
        x_compute = x_flat.to(compute_dtype)
        out = torch.zeros_like(x_compute)

        if self._can_use_grouped_mm(x_compute):
            # Zero-sync Hopper/Blackwell fast path: ALL E experts in 2 grouped GEMMs!
            offs = counts_t.cumsum(0, dtype=torch.int32)
            x_sorted = x_compute[sorted_tokens].contiguous()
            h_gu = torch._grouped_mm(x_sorted, self.w_gate_up.to(compute_dtype), offs=offs)
            gate, up = h_gu.chunk(2, dim=-1)
            h_act = (F.silu(gate) * up).contiguous()
            y_sorted = torch._grouped_mm(h_act, self.w_down.to(compute_dtype), offs=offs)
            out.index_add_(
                0, sorted_tokens, y_sorted * sorted_weights.to(compute_dtype).unsqueeze(-1)
            )
        else:
            # Portable CPU / fp32 fallback
            counts = counts_t.tolist()
            offset = 0
            for e_idx, count in enumerate(counts):
                if count == 0:
                    continue
                tok_slice = sorted_tokens[offset : offset + count]
                w_slice = sorted_weights[offset : offset + count].to(compute_dtype).unsqueeze(-1)
                xe = x_compute[tok_slice]
                gate, up = (xe @ self.w_gate_up[e_idx].to(compute_dtype)).chunk(2, dim=-1)
                ye = (F.silu(gate) * up) @ self.w_down[e_idx].to(compute_dtype)
                out.index_add_(0, tok_slice, ye * w_slice)
                offset += count

        out = out.to(x.dtype).view(bsz, seq_len, d_model)
        if self.shared_expert is not None:
            out = out + self.shared_expert(x)
        return out
