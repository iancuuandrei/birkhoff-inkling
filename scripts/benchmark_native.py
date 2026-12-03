"""Benchmark C++20 + OpenMP native routines vs pure Python/NumPy on the current machine."""

from __future__ import annotations

import time

import numpy as np
import torch

from birkhoff_loop.data.multihop import MultiHopConfig, generate_multihop_batch
from birkhoff_loop.model.engram import EngramMemory
from birkhoff_loop.native import (
    audit_shard_tokens,
    engram_hash_batch_native,
    generate_multihop_native,
    is_native_available,
    paired_block_bootstrap,
)


def _time_ms(fn, reps: int = 5) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / reps


def main() -> None:
    assert is_native_available(), "Build native library first: python native/build_native.py --force"
    rng = np.random.default_rng(42)

    # 1. Multi-Head Causal Engram Rolling Prime Hasher (32 x 2048 tokens x 16 heads)
    engram = EngramMemory(d_model=256, vocab_size=50304, engram_dim=256, num_heads=8, table_size=65537)
    tok_np = rng.integers(0, 50304, size=(32, 2048), dtype=np.int64)
    tok_t = torch.from_numpy(tok_np)
    cmap_np = engram.canonical_map.numpy()
    mults_np = engram.hash_mults.numpy()
    act_np = engram.hash_active.numpy()
    offs_np = engram.head_offsets.numpy()

    def _engram_py():
        canon = engram.canonical_map[tok_t]
        from birkhoff_loop.model.kernels import engram_hash_pytorch

        return engram_hash_pytorch(canon, engram.hash_mults, engram.hash_active, engram.head_offsets, engram.table_size)

    def _engram_cpp():
        return engram_hash_batch_native(tok_np, cmap_np, mults_np, act_np, offs_np, engram.table_size)

    t_eng_py = _time_ms(_engram_py, reps=5)
    t_eng_cpp = _time_ms(_engram_cpp, reps=10)

    # 2. Synthetic Multi-Hop Graph Cycle Generator (4,096 graphs x 32 nodes x 8 hops)
    mh_cfg = MultiHopConfig(num_nodes=32, hops=8)
    gen = torch.Generator().manual_seed(0)

    def _mh_py():
        return generate_multihop_batch(1024, mh_cfg, generator=gen, use_native=False)

    def _mh_cpp():
        return generate_multihop_native(1024, 32, 8, seed=42)

    t_mh_py = _time_ms(_mh_py, reps=3)
    t_mh_cpp = _time_ms(_mh_cpp, reps=10)

    # 3. Paired Moving-Block Bootstrap (10,000 replicates over 8,192 token-level NLL diffs)
    diffs = rng.normal(-0.04, 0.25, size=8192).astype(np.float64)

    def _boot_py():
        r = np.random.default_rng(42)
        bl = 64
        prefix = np.concatenate([[0.0], np.cumsum(diffs)])
        n = diffs.size
        n_blk = (n + bl - 1) // bl
        out = np.empty(10_000, dtype=np.float64)
        for rep in range(10_000):
            starts = r.integers(0, n - bl + 1, size=n_blk)
            out[rep] = np.sum(prefix[starts + bl] - prefix[starts]) / (n_blk * bl)
        return out

    def _boot_cpp():
        return paired_block_bootstrap(diffs, block_len=64, n_replicates=10_000, seed=42)

    t_boot_py = _time_ms(_boot_py, reps=2)
    t_boot_cpp = _time_ms(_boot_cpp, reps=10)

    # 4. Binary uint16 Shard Auditor (10M tokens)
    shard_toks = rng.integers(0, 50304, size=10_000_000, dtype=np.uint16)

    def _audit_py():
        counts = np.bincount(shard_toks, minlength=50304)
        probs = counts[counts > 0].astype(np.float64) / shard_toks.size
        return int(shard_toks.max()), int(np.sum(shard_toks >= 50304)), int(np.sum(shard_toks == 50256)), float(-np.sum(probs * np.log(probs)))

    def _audit_cpp():
        return audit_shard_tokens(shard_toks, vocab_size=50304, eot_token=50256)

    t_aud_py = _time_ms(_audit_py, reps=3)
    t_aud_cpp = _time_ms(_audit_cpp, reps=10)

    print("| Routine | Workload | Python / PyTorch | C++20 + OpenMP | Speedup |")
    print("|---|---|---:|---:|---:|")
    print(f"| Engram 16-Head Causal Hasher | 65.5k tokens × 16 heads | `{t_eng_py:.2f} ms` | `{t_eng_cpp:.2f} ms` | **{t_eng_py/t_eng_cpp:.1f}x** |")
    print(f"| Multi-Hop Cycle Generator | 1,024 graphs × 32 nodes | `{t_mh_py:.2f} ms` | `{t_mh_cpp:.2f} ms` | **{t_mh_py/t_mh_cpp:.1f}x** |")
    print(f"| Paired Moving-Block Bootstrap | 10k replicates × 8k tokens | `{t_boot_py:.2f} ms` | `{t_boot_cpp:.2f} ms` | **{t_boot_py/t_boot_cpp:.1f}x** |")
    print(f"| Binary Shard Auditor (Entropy + OOB) | 10M uint16 tokens | `{t_aud_py:.2f} ms` | `{t_aud_cpp:.2f} ms` | **{t_aud_py/t_aud_cpp:.1f}x** |")


if __name__ == "__main__":
    main()
