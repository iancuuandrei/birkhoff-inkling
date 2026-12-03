"""Unit tests for MHAR/InfiLoop/ARLoop AttnRes, Engram, DIFF V2, Derf, MoE, & Dion3 Gram-NS."""

import torch

from birkhoff_loop.model.attn_res import BlockAttnRes
from birkhoff_loop.model.engram import EngramMemory
from birkhoff_loop.model.moe import SparseMoE
from birkhoff_loop.model.primitives import Derf, QwenGatedAttention, RotaryEmbedding
from birkhoff_loop.optim.polar_muon import (
    PolarExpressMuon,
    apply_qk_clip,
    polar_express_orthogonalize,
)


def test_mhar_infiloop_arloop_attn_res():
    torch.manual_seed(0)
    # Pure MHAR (no decay) -> exact uniform 1/3 weights at zero-init & scale invariance
    attn_res = BlockAttnRes(d_model=32, n_heads=4, window=0, use_infiloop_decay=False)
    b0 = torch.randn(2, 6, 4, 32)
    b1 = torch.randn(2, 6, 4, 32) * 50.0
    partial = torch.randn(2, 6, 4, 32) * 0.01

    out, weights = attn_res([b0, b1], partial, return_weights=True)
    assert out.shape == (2, 6, 4, 32)
    assert weights.shape == (3, 2, 6, 4, 4)
    assert torch.allclose(weights, torch.full_like(weights, 1.0 / 3.0), atol=1e-5)

    with torch.no_grad():
        attn_res.pseudo_query.copy_(torch.randn(4, 8))
    _, w_a = attn_res([b0, b1], partial, return_weights=True)
    _, w_b = attn_res([b0, b1 * 100.0], partial, return_weights=True)
    assert torch.allclose(w_a, w_b, atol=1e-4)

    # InfiLoop temporal decay + ARLoop sliding window (cap 5 sources to window=3)
    infiloop = BlockAttnRes(d_model=32, n_heads=4, window=3, use_infiloop_decay=True)
    with torch.no_grad():
        infiloop.decay_raw.fill_(0.5)  # Strong recency decay
    _, w_inf = infiloop([b0, b1, b0, b1], partial, return_weights=True)
    assert w_inf.shape[0] == 3  # Windowed to last 3 blocks
    # Most recent source (index 2) gets strictly higher weight than oldest in window (index 0)
    assert w_inf[2].mean().item() > w_inf[0].mean().item()


def test_engram_strict_causality_and_silent_start():
    torch.manual_seed(7)
    engram = EngramMemory(
        d_model=32,
        vocab_size=256,
        engram_dim=32,
        num_heads=4,
        table_size=127,
        orders=(2, 3),
    )
    h = torch.randn(2, 10, 32)
    ids_a = torch.randint(0, 256, (2, 10))
    ids_b = ids_a.clone()
    ids_b[:, 6:] = torch.randint(0, 256, (2, 4))

    delta_0, alpha_0, _ = engram(h, ids_a)
    assert torch.allclose(delta_0, torch.zeros_like(delta_0), atol=1e-7)
    assert alpha_0.mean().item() < 0.15

    with torch.no_grad():
        engram.out_proj.weight.normal_(std=0.1)
    delta_a, _, _ = engram(h, ids_a)
    delta_b, _, _ = engram(h, ids_b)
    assert torch.allclose(delta_a[:, :6], delta_b[:, :6], atol=1e-6)
    assert not torch.allclose(delta_a[:, 6:], delta_b[:, 6:], atol=1e-5)


def test_diff_v2_and_derf_primitives():
    torch.manual_seed(19)
    derf = Derf(32)
    x = torch.randn(2, 10, 32, requires_grad=True)
    x_norm = derf(x)
    assert x_norm.shape == x.shape

    rope = RotaryEmbedding(head_dim=8, max_seq_len=32)
    diff_v2 = QwenGatedAttention(
        d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, attention_type="diff_v2"
    )
    assert diff_v2.q_heads == 8  # Doubled query heads for native FlashAttention DIFF V2
    y, v_cur = diff_v2(x_norm, rope=rope, track_max_logit=True)
    assert y.shape == (2, 10, 32)
    assert v_cur.shape == (2, 2, 10, 8)
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_sparse_moe_routing_and_deferred_bias_update():
    torch.manual_seed(11)
    moe = SparseMoE(
        d_model=32, num_experts=8, top_k=2, expert_hidden=64, shared_hidden=32, bias_lr=0.05
    )
    x = torch.randn(2, 12, 32, requires_grad=True)
    bias_before = moe.expert_bias.clone()
    y = moe(x)
    assert y.shape == x.shape
    assert torch.allclose(moe.expert_bias, bias_before)
    moe.step_load_balance_bias()
    assert not torch.allclose(moe.expert_bias, bias_before)
    assert abs(moe.last_expert_load.sum().item() - 1.0) < 1e-5
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_dion3_gram_ns_equivalence_fractional_updates_and_qk_clip():
    torch.manual_seed(3)
    # 1. Exact mathematical equivalence between Dion3 Gram-NS and standard Polar Express!
    g2d = torch.randn(24, 96)
    o_std = polar_express_orthogonalize(g2d, steps=5, use_gram_ns=False)
    o_gram = polar_express_orthogonalize(g2d, steps=5, use_gram_ns=True)
    assert torch.allclose(o_gram, o_std, atol=1e-4)

    svals = torch.linalg.svdvals(o_gram)
    assert svals.min().item() > 0.65
    assert svals.max().item() < 1.25

    g3d = torch.randn(4, 16, 48)
    o3_std = polar_express_orthogonalize(g3d, steps=5, use_gram_ns=False)
    o3_gram = polar_express_orthogonalize(g3d, steps=5, use_gram_ns=True)
    assert torch.allclose(o3_gram, o3_std, atol=1e-4)

    # 2. Dion3 fractional row update with error feedback converges cleanly
    w = torch.nn.Parameter(torch.randn(32, 32))
    opt = PolarExpressMuon([w], lr=0.05, steps=5, use_gram_ns=True, fraction=0.25)
    initial = w.pow(2).sum().item()
    for _ in range(16):
        opt.zero_grad()
        w.pow(2).sum().backward()
        opt.step()
    assert w.pow(2).sum().item() < initial

    # 3. Branchless QK-Clip on fused DIFF V2 W_qkv (scales Q and K slices, preserves V!)
    attn = QwenGatedAttention(
        d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, attention_type="diff_v2"
    )
    q_end = attn.q_dim
    k_end = attn.q_dim + attn.kv_dim
    q_norm_before = attn.w_qkv.weight[:q_end].norm().item()
    k_norm_before = attn.w_qkv.weight[q_end:k_end].norm().item()
    v_norm_before = attn.w_qkv.weight[k_end:].norm().item()
    attn.last_max_logit.fill_(200.0)
    peak = apply_qk_clip(attn, threshold=100.0, alpha=0.5, sync_peak=True)
    assert peak == 200.0
    assert abs(attn.w_qkv.weight[:q_end].norm().item() / q_norm_before - (0.5**0.5)) < 1e-5
    assert abs(attn.w_qkv.weight[q_end:k_end].norm().item() / k_norm_before - (0.5**0.5)) < 1e-5
    assert abs(attn.w_qkv.weight[k_end:].norm().item() - v_norm_before) < 1e-6


def test_sparse_moe_loop_zero_torch_compile_graph_breaks():
    """Verify full looped SparseMoE (_grouped_mm path) traces into 1 graph with 0 graph breaks."""
    from birkhoff_loop.config import get_preset
    from birkhoff_loop.model.birkhoff_loop import BirkhoffLoopLM

    for ckpt in (False, True):
        cfg = get_preset("scale-1.2b-moe").model
        cfg.n_prelude_layers = 2
        cfg.n_core_layers = 2
        cfg.n_coda_layers = 1
        cfg.num_passes = 2
        cfg.moe_start_layer = 1
        cfg.gradient_checkpointing = ckpt
        with torch.device("meta"):
            model = BirkhoffLoopLM(cfg, build_canonical_vocab=False).to(torch.bfloat16)
            x = torch.empty((2, 64), dtype=torch.long)
            y = torch.empty((2, 64), dtype=torch.long)
        torch._dynamo.reset()
        exp = torch._dynamo.explain(model)(x, targets=y)
        assert exp.graph_break_count == 0, (
            f"Expected 0 Dynamo graph breaks (ckpt={ckpt}), got {exp.graph_break_count}"
        )
