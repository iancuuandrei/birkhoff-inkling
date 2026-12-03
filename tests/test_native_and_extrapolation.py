"""Tests for C++20 + OpenMP native engine bit-exact parity & test-time loop extrapolation (1..5 passes)."""

import numpy as np
import torch

from birkhoff_loop.config import ModelConfig
from birkhoff_loop.data.multihop import MultiHopConfig, generate_multihop_batch
from birkhoff_loop.model.birkhoff_loop import BirkhoffLoopLM
from birkhoff_loop.model.engram import EngramMemory
from birkhoff_loop.model.kernels import engram_hash_pytorch
from birkhoff_loop.native import (
    audit_shard_tokens,
    engram_hash_batch_native,
    is_native_available,
    paired_block_bootstrap,
)


def test_native_engram_hash_bit_exact_parity_with_pytorch():
    assert is_native_available(), "Expected C++20 native engine to be built."
    torch.manual_seed(0)
    engram = EngramMemory(d_model=64, vocab_size=1024, engram_dim=64, num_heads=8, table_size=509)
    tok = torch.randint(0, 1024, (4, 32), dtype=torch.int64)

    pt_idx = engram_hash_pytorch(
        engram.canonical_map[tok],
        engram.hash_mults,
        engram.hash_active,
        engram.head_offsets,
        engram.table_size,
    )
    cpp_idx = engram_hash_batch_native(
        tok.numpy(),
        engram.canonical_map.numpy(),
        engram.hash_mults.numpy(),
        engram.hash_active.numpy(),
        engram.head_offsets.numpy(),
        engram.table_size,
    )
    assert np.array_equal(pt_idx.numpy(), cpp_idx)


def test_native_multihop_graph_validity_bootstrap_and_shard_audit():
    assert is_native_available()
    cfg = MultiHopConfig(num_nodes=16, hops=5)
    x, y, ans_pos = generate_multihop_batch(batch_size=8, cfg=cfg, seed=123, use_native=True)
    assert x.shape == (8, 4 * 16 + 3)

    # Verify every generated C++20 graph's ground-truth answer by explicitly walking the emitted edges!
    for b in range(8):
        edges: dict[int, int] = {}
        for i in range(cfg.num_nodes):
            u = int(x[b, 4 * i].item())
            v = int(x[b, 4 * i + 2].item())
            edges[u] = v
        start = int(x[b, 4 * cfg.num_nodes + 1].item())
        cur = start
        for _ in range(cfg.hops):
            cur = edges[cur]
        assert int(y[b, ans_pos[b]].item()) == cur

    # Paired moving-block bootstrap detects clearly improved candidate (negative delta)
    rng = np.random.default_rng(7)
    diffs = rng.normal(-0.08, 0.05, size=1024)
    stats = paired_block_bootstrap(diffs, block_len=32, n_replicates=2000, seed=7)
    assert stats["mean_delta"] < -0.05
    assert stats["ci95_high"] < 0.0
    assert stats["p_value_one_sided"] < 0.01

    # Shard auditor matches NumPy exactly
    toks = rng.integers(0, 1024, size=50_000, dtype=np.uint16)
    res = audit_shard_tokens(toks, vocab_size=1024, eot_token=100)
    assert res["backend"] == "cpp20_openmp"
    assert res["num_tokens"] == 50_000
    assert res["oob_count"] == 0
    assert res["doc_count"] == int(np.sum(toks == 100))
    assert res["unigram_entropy_nats"] > 6.5


def test_test_time_loop_extrapolation_1_to_5_passes():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=256,
        max_seq_len=32,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        ffn_hidden=128,
        n_prelude_layers=2,
        n_core_layers=2,
        n_coda_layers=2,
        num_passes=3,
        cross_loop_gate_rank=16,
        attn_res_block_size=2,
        attn_res_heads=4,
        attn_res_window=4,
        use_infiloop_decay=True,
        engram_layers=(1,),
        engram_dim=32,
        engram_num_heads=4,
        engram_table_size=127,
    )
    model = BirkhoffLoopLM(cfg).eval()
    x = torch.randint(0, 256, (2, 12))
    y = torch.randint(0, 256, (2, 12))

    # Zero-retraining test-time scaling across 1, 2, 3, 4, 5 core loops!
    for p in (1, 2, 3, 4, 5):
        out = model(
            x,
            targets=y,
            return_hidden_states=True,
            num_passes_override=p,
            return_logits=True,
        )
        assert out["logits"].shape == (2, 12, 256)
        assert torch.isfinite(out["loss"])
        assert len(out["hidden_states"]) == 2 + 2 * p + 2
