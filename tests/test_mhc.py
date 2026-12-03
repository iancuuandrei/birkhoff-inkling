"""Mathematical tests for mHC-lite (Jan 2026, arXiv:2601.05732) & Sinkhorn mHC (2512.24880)."""

import torch

from birkhoff_loop.model.mhc import (
    ManifoldHyperConnection,
    build_permutation_basis,
    sinkhorn_knopp,
)


def test_bvn_permutation_basis_and_mhc_lite_exact_invariants():
    basis = build_permutation_basis(4)
    assert basis.shape == (24, 4, 4)
    # Index 0 must strictly be identity I_4
    assert torch.equal(basis[0], torch.eye(4))
    # Every permutation matrix is orthogonal and doubly stochastic
    assert torch.allclose(basis.sum(dim=-1), torch.ones(24, 4))
    assert torch.allclose(basis.sum(dim=-2), torch.ones(24, 4))

    torch.manual_seed(42)
    mhc_lite = ManifoldHyperConnection(d_model=64, n_streams=4, mode="bvn", alpha_init=0.01)
    x_streams = torch.randn(2, 8, 4, 64, requires_grad=True)
    h_pre, h_post, h_res = mhc_lite.compute_mappings(x_streams)

    # Exact machine-precision doubly stochasticity (1e-6!) — zero Sinkhorn approximation gap
    assert (h_res >= 0).all()
    assert torch.allclose(h_res.sum(dim=-1), torch.ones_like(h_res.sum(dim=-1)), atol=1e-6)
    assert torch.allclose(h_res.sum(dim=-2), torch.ones_like(h_res.sum(dim=-2)), atol=1e-6)
    assert torch.linalg.svdvals(h_res).max().item() <= 1.0 + 1e-5

    # Exact mHC-lite identity init (identity logit=0, others=-8 -> diag > 0.98)
    assert (h_res.diagonal(dim1=-2, dim2=-1) > 0.98).all()

    # Exact compositional closure across 32 stacked layers
    prod = torch.eye(4)
    for _ in range(32):
        w = torch.softmax(torch.randn(24) * 2.0, dim=-1)
        m = torch.einsum("k,kij->ij", w, basis)
        prod = m @ prod
    assert torch.allclose(prod.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(prod.sum(dim=-2), torch.ones(4), atol=1e-5)
    assert torch.linalg.svdvals(prod).max().item() <= 1.0 + 1e-5

    h_in = mhc_lite.read(x_streams, h_pre)
    out = mhc_lite.write(x_streams, h_in * 0.5, h_post, h_res)
    out.pow(2).mean().backward()
    assert x_streams.grad is not None and torch.isfinite(x_streams.grad).all()
    for p in mhc_lite.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_sinkhorn_doubly_stochastic_and_spectral_bound():
    torch.manual_seed(0)
    logits = torch.randn(4, 16, 4, 4)
    h_res = sinkhorn_knopp(logits, num_iters=30)

    assert (h_res >= 0).all()
    row_sums = h_res.sum(dim=-1)
    col_sums = h_res.sum(dim=-2)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)
    assert torch.allclose(col_sums, torch.ones_like(col_sums), atol=1e-3)
    assert torch.linalg.svdvals(h_res).max().item() <= 1.0 + 1e-4


def test_mhc_sinkhorn_mode_near_identity_and_gradients():
    torch.manual_seed(42)
    mhc = ManifoldHyperConnection(
        d_model=64, n_streams=4, mode="sinkhorn", sinkhorn_iters=15, alpha_init=0.01
    )
    x_streams = torch.randn(2, 8, 4, 64, requires_grad=True)

    h_pre, h_post, h_res = mhc.compute_mappings(x_streams)
    assert (h_res.diagonal(dim1=-2, dim2=-1) > 0.90).all()
    h_in = mhc.read(x_streams, h_pre)
    out = mhc.write(x_streams, h_in * 0.5, h_post, h_res)
    out.pow(2).mean().backward()
    assert x_streams.grad is not None and torch.isfinite(x_streams.grad).all()
