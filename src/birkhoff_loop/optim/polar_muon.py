"""Dion3 Gram Newton-Schulz (Aug 2026, arXiv:2608.11612) + Polar Express Muon + Kimi K2 QK-Clip.

Combines:
  1. Polar Express minimax quintic polynomials (Amsel et al., arXiv:2505.16932)
  2. Dion3 Gram Newton-Schulz (Amsel, Dao et al., Aug 2026, arXiv:2608.11612):
     Instead of 2*k rectangular O(m^2 * n) GEMMs on X in R^{m x n} (m <= n), computes the
     small symmetric Gram matrix G_0 = X X^T in R^{m x m} ONCE, runs all k quintic iterations
     exclusively on tiny m x m matrices (Y_{i+1} = M_i Y_i, G_{i+1} = M_i G_i M_i), and applies
     Y_k @ X ONCE at the end — mathematically identical to full Polar Express with far fewer FLOPs!
  3. Dion3 Fractional Row Updates with Error Feedback (`fraction` in (0, 1]):
     Rotates through slices of rows each step, orthogonalizing only the active slice and
     decaying momentum exclusively on updated rows (preserving unselected gradients as error feedback).
  4. Kimi K2 branchless on-device QK-Clip + fused CUDA AdamW for embeddings/Engram/manifold params.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn as nn

# Verified 5-step minimax quintic coefficients with safety_factor=2e-2, cushion=2
# (Polar Express, Amsel et al., arXiv:2505.16932; matches nanochat / modded-nanogpt).
POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def polar_express_orthogonalize(
    g: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    use_gram_ns: bool = True,
) -> torch.Tensor:
    """Compute approximate matrix sign msign(G) = U V^T via Dion3 Gram-NS or standard Polar Express.

    Accepts 2D tensors [m, n] or batched 3D tensors [E, m, n] (e.g. SparseMoE experts).
    """
    if g.ndim not in (2, 3):
        raise ValueError(f"polar_express_orthogonalize expects 2D or 3D tensor, got {g.ndim}D")

    orig_dtype = g.dtype
    # Use fp32 (TF32 Tensor Cores on Hopper/Blackwell) for Gram-NS so rank-deficient updates
    # never suffer bf16 cancellation in `gram = (m_poly @ gram) @ m_poly`.
    work_dtype = torch.float32 if (use_gram_ns or not g.is_cuda) else torch.bfloat16
    x = g.to(work_dtype)

    # Transpose tall matrices so m <= n (Gram matrix G = X X^T is always on the smaller dim m)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)

    # 1.02 safety margin keeps spectral norm strictly inside the convergent domain even in bf16
    norm = x.float().norm(dim=(-2, -1), keepdim=True).clamp_min(eps) * 1.02
    x = x / norm.to(work_dtype)
    n_steps = min(steps, len(POLAR_EXPRESS_COEFFS))

    if use_gram_ns:
        # Dion3 Gram Newton-Schulz: iterate strictly on tiny m x m symmetric Gram matrix!
        m = x.shape[-2]
        eye = torch.eye(m, device=x.device, dtype=work_dtype)
        if x.ndim == 3:
            eye = eye.unsqueeze(0).expand(x.shape[0], m, m)
        gram = x @ x.transpose(-2, -1)  # [..., m, m] — ONLY rectangular Gram GEMM
        y_acc = eye
        for i in range(n_steps):
            a, b, c = POLAR_EXPRESS_COEFFS[i]
            m_poly = a * eye + b * gram + c * (gram @ gram)
            y_acc = m_poly @ y_acc
            if i < n_steps - 1:
                gram = (m_poly @ gram) @ m_poly
        out = y_acc @ x  # ONLY final rectangular GEMM!
    else:
        out = x
        for i in range(n_steps):
            a, b, c = POLAR_EXPRESS_COEFFS[i]
            gram = out @ out.transpose(-2, -1)
            poly = b * gram + c * (gram @ gram)
            out = a * out + poly @ out

    if transposed:
        out = out.transpose(-2, -1)
    return out.to(orig_dtype)


class PolarExpressMuon(torch.optim.Optimizer):
    """Dion3 Gram-NS + NorMuon (norm-preserving neuron scaling) + Cautious Weight Decay (CWD)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        steps: int = 5,
        use_gram_ns: bool = True,
        fraction: float = 1.0,
        use_normuon: bool = True,
        normuon_beta2: float = 0.95,
        use_cautious_wd: bool = True,
    ) -> None:
        if not (0.0 < fraction <= 1.0):
            raise ValueError(f"Dion3 fraction must be in (0, 1], got {fraction}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            steps=steps,
            use_gram_ns=use_gram_ns,
            fraction=fraction,
            use_normuon=use_normuon,
            normuon_beta2=normuon_beta2,
            use_cautious_wd=use_cautious_wd,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _apply_normuon(
        ortho: torch.Tensor,
        v_buf: torch.Tensor,
        beta2: float,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """NorMuon: row-wise adaptive second-moment scaling preserving exact Frobenius update norm."""
        row_sq = ortho.float().pow(2).mean(dim=-1, keepdim=True)
        v_buf.mul_(beta2).add_(row_sq, alpha=1.0 - beta2)
        orig_norm = ortho.float().norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
        scaled = ortho.float() / (v_buf.sqrt() + eps)
        new_norm = scaled.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
        return (scaled * (orig_norm / new_norm)).to(ortho.dtype)

    @staticmethod
    def _apply_weight_decay(
        param_slice: torch.Tensor,
        update_slice: torch.Tensor,
        lr: float,
        wd: float,
        cautious: bool,
    ) -> None:
        if wd <= 0.0:
            return
        if cautious:
            # Cautious Weight Decay (CWD): shrink weight ONLY where sign(update) == sign(weight)
            mask = (update_slice * param_slice >= 0).to(param_slice.dtype)
            param_slice.sub_(param_slice * mask, alpha=lr * wd)
        else:
            param_slice.mul_(1.0 - lr * wd)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            steps = group["steps"]
            use_gram_ns = group["use_gram_ns"]
            fraction = group["fraction"]
            use_normuon = group["use_normuon"]
            beta2 = group["normuon_beta2"]
            cautious_wd = group["use_cautious_wd"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                    state["slice_cursor"] = 0
                    if use_normuon:
                        v_shape = (*p.shape[:-1], 1)
                        state["normuon_v"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                buf = state["momentum_buffer"]

                m_dim, n_dim = p.shape[-2], p.shape[-1]
                rms_scale = 0.2 * math.sqrt(max(m_dim, n_dim))

                if fraction < 1.0 and p.ndim == 2 and m_dim >= 8:
                    buf.add_(g)
                    chunk = max(4, int(round(m_dim * fraction)))
                    start = state["slice_cursor"] % m_dim
                    end = min(m_dim, start + chunk)
                    state["slice_cursor"] = 0 if end >= m_dim else end

                    ortho_slice = polar_express_orthogonalize(
                        buf[start:end], steps=steps, use_gram_ns=use_gram_ns
                    )
                    if use_normuon:
                        ortho_slice = self._apply_normuon(
                            ortho_slice, state["normuon_v"][start:end], beta2=beta2
                        )
                    buf[start:end].mul_(beta)
                    self._apply_weight_decay(p[start:end], ortho_slice, lr, wd, cautious_wd)
                    p[start:end].add_(ortho_slice, alpha=-lr * rms_scale)
                else:
                    buf.mul_(beta).add_(g)
                    update_in = g.add(buf, alpha=beta) if nesterov else buf
                    ortho = polar_express_orthogonalize(
                        update_in, steps=steps, use_gram_ns=use_gram_ns
                    )
                    if use_normuon:
                        ortho = self._apply_normuon(ortho, state["normuon_v"], beta2=beta2)
                    self._apply_weight_decay(p, ortho, lr, wd, cautious_wd)
                    p.add_(ortho, alpha=-lr * rms_scale)
        return loss


@torch.no_grad()
def apply_qk_clip(
    model: nn.Module,
    threshold: float = 100.0,
    alpha: float = 0.5,
    sync_peak: bool = False,
) -> float:
    """Kimi K2 QK-Clip: branchless on-device rescaling of fused W_qkv Q/K slices."""
    if threshold <= 0.0:
        return 0.0
    peak_t: torch.Tensor | None = None
    for mod in model.modules():
        if hasattr(mod, "last_max_logit") and hasattr(mod, "w_qkv"):
            cur = mod.last_max_logit
            if not isinstance(cur, torch.Tensor):
                cur = torch.tensor(float(cur), device=mod.w_qkv.weight.device)
            peak_t = cur if peak_t is None else torch.maximum(peak_t, cur)
            eta = torch.clamp(threshold / cur.clamp_min(1e-6), max=1.0).to(mod.w_qkv.weight.dtype)
            q_end = mod.q_dim
            k_end = mod.q_dim + mod.kv_dim
            mod.w_qkv.weight[:q_end].mul_(eta.pow(alpha))
            mod.w_qkv.weight[q_end:k_end].mul_(eta.pow(1.0 - alpha))
    if peak_t is None or not sync_peak:
        return 0.0
    return float(peak_t.item())


def build_optimizers(
    model: nn.Module,
    muon_lr: float = 0.02,
    adamw_lr: float = 3e-4,
    engram_lr: float = 1e-3,
    weight_decay: float = 0.01,
    muon_momentum: float = 0.95,
    muon_steps: int = 5,
    use_gram_ns: bool = True,
    dion_fraction: float = 1.0,
    use_normuon: bool = True,
    use_cautious_wd: bool = True,
) -> tuple[PolarExpressMuon | None, torch.optim.AdamW]:
    """Split parameters cleanly between Dion3-NorMuon-CWD and fused AdamW."""
    muon_params: list[nn.Parameter] = []
    engram_table_params: list[nn.Parameter] = []
    adamw_decay_params: list[nn.Parameter] = []
    adamw_nodecay_params: list[nn.Parameter] = []

    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))

        if "engrams." in name and ".tables." in name:
            engram_table_params.append(p)
            continue

        is_excluded = (
            "tok_emb" in name
            or "lm_head" in name
            or "engrams." in name
            or "mhc_" in name
            or "block_attn_res" in name
            or "cross_loop_gates" in name
            or "short_conv" in name
            or "smear_gate" in name
            or "exit_gate" in name
            or ".router." in name
            or ".w_gate." in name
            or ".w_lambda." in name
            or "v_res_logit" in name
            or p.ndim < 2
            or p.ndim > 3
        )
        if not is_excluded and (p.ndim == 2 or (p.ndim == 3 and ("w_gate_up" in name or "w_down" in name))):
            muon_params.append(p)
        elif p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name:
            adamw_decay_params.append(p)
        else:
            adamw_nodecay_params.append(p)

    muon_opt = (
        PolarExpressMuon(
            muon_params,
            lr=muon_lr,
            momentum=muon_momentum,
            weight_decay=weight_decay,
            steps=muon_steps,
            use_gram_ns=use_gram_ns,
            fraction=dion_fraction,
            use_normuon=use_normuon,
            use_cautious_wd=use_cautious_wd,
        )
        if muon_params
        else None
    )

    adamw_groups = []
    if adamw_decay_params:
        adamw_groups.append({"params": adamw_decay_params, "lr": adamw_lr, "weight_decay": weight_decay})
    if adamw_nodecay_params:
        adamw_groups.append({"params": adamw_nodecay_params, "lr": adamw_lr, "weight_decay": 0.0})
    if engram_table_params:
        adamw_groups.append({"params": engram_table_params, "lr": engram_lr, "weight_decay": 0.0})

    use_fused = any(p.is_cuda for g in adamw_groups for p in g["params"])
    adamw_opt = torch.optim.AdamW(adamw_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
    return muon_opt, adamw_opt
