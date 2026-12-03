"""Goodfire-style All-Logical-Visits Tuned Lens for inspecting looped computation across passes.

Trains one lightweight affine translator T_v(h_v) = h_v + W_v h_v + b_v (zero-initialized
residual!) at every logical layer visit v in 0..L_logical-1, minimizing KL(p_final || p_v)
so you can quantify how Pass 1 (parse), Pass 2 (compute), and Pass 3 (verify) progressively
sharpen predictions across the looped core.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.birkhoff_loop import BirkhoffLoopLM


class TunedLensSuite(nn.Module):
    """Collection of zero-init residual affine translators, one per logical visit."""

    def __init__(self, n_visits: int, d_model: int) -> None:
        super().__init__()
        self.translators = nn.ModuleList([nn.Linear(d_model, d_model, bias=True) for _ in range(n_visits)])
        for lin in self.translators:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def translate(self, visit_idx: int, h: torch.Tensor) -> torch.Tensor:
        return h + self.translators[visit_idx](h)


def fit_tuned_lens(
    model: BirkhoffLoopLM,
    loader: Any,
    steps: int = 100,
    lr: float = 1e-2,
    device: torch.device | str = "cpu",
) -> TunedLensSuite:
    """Fit Tuned Lens probes onto a frozen BirkhoffLoopLM."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lens = TunedLensSuite(model.cfg.n_logical_layers, model.cfg.d_model).to(device)
    opt = torch.optim.AdamW(lens.parameters(), lr=lr, weight_decay=0.0)

    for _ in range(steps):
        x, _ = loader.next_batch(device)
        with torch.no_grad():
            out = model(x, return_hidden_states=True)
            final_log_probs = F.log_softmax(out["logits"].float(), dim=-1)
            final_probs = final_log_probs.exp()
            visits = [h.detach() for h in out["hidden_states"]]

        opt.zero_grad(set_to_none=True)
        total_kl = torch.zeros((), device=device)
        for v_idx, h_v in enumerate(visits):
            h_trans = lens.translate(v_idx, h_v)
            logits_v = model.lm_head(model.final_norm(h_trans)).float()
            log_probs_v = F.log_softmax(logits_v, dim=-1)
            kl = F.kl_div(log_probs_v, final_probs, reduction="batchmean")
            total_kl = total_kl + kl
        total_kl.backward()
        opt.step()

    return lens


@torch.no_grad()
def evaluate_tuned_lens(
    model: BirkhoffLoopLM,
    lens: TunedLensSuite,
    loader: Any,
    batches: int = 10,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Measure per-visit KL-to-final, top-1 agreement with final prediction, and cross-entropy."""
    model.eval()
    lens.eval()
    n_visits = model.cfg.n_logical_layers
    kl_sum = [0.0] * n_visits
    agree_sum = [0.0] * n_visits
    ce_sum = [0.0] * n_visits

    for _ in range(batches):
        x, y = loader.next_batch(device)
        out = model(x, return_hidden_states=True)
        final_logits = out["logits"].float()
        final_probs = F.softmax(final_logits, dim=-1)
        final_top1 = final_logits.argmax(dim=-1)

        for v_idx, h_v in enumerate(out["hidden_states"]):
            h_trans = lens.translate(v_idx, h_v)
            logits_v = model.lm_head(model.final_norm(h_trans)).float()
            log_probs_v = F.log_softmax(logits_v, dim=-1)
            kl_sum[v_idx] += float(F.kl_div(log_probs_v, final_probs, reduction="batchmean").item())
            agree_sum[v_idx] += float((logits_v.argmax(dim=-1) == final_top1).float().mean().item())
            ce_sum[v_idx] += float(
                F.cross_entropy(logits_v.reshape(-1, logits_v.size(-1)), y.reshape(-1)).item()
            )

    n = max(1, batches)
    return {
        "n_visits": n_visits,
        "kl_to_final": [v / n for v in kl_sum],
        "top1_agreement": [v / n for v in agree_sum],
        "cross_entropy": [v / n for v in ce_sum],
    }
