"""Typed ctypes bindings to the C++20 + OpenMP native engine with automatic Python fallbacks."""

from __future__ import annotations

import contextlib
import ctypes
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np

_LIB: ctypes.CDLL | None = None
_TRIED_LOAD = False


def _candidate_lib_paths() -> list[Path]:
    sys_name = platform.system().lower()
    fname = (
        "libbirkhoff_native.dll"
        if sys_name == "windows"
        else ("libbirkhoff_native.dylib" if sys_name == "darwin" else "libbirkhoff_native.so")
    )
    repo_root = Path(__file__).resolve().parents[3]
    return [
        repo_root / "native" / fname,
        Path.cwd() / "native" / fname,
    ]


def _load_library() -> ctypes.CDLL | None:
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True

    if platform.system().lower() == "windows":
        # Ensure MinGW runtime directory (if g++ is installed) is searchable for libgomp
        import shutil

        gpp = shutil.which("g++")
        if gpp:
            with contextlib.suppress(Exception):
                os.add_dll_directory(str(Path(gpp).resolve().parent))

    for path in _candidate_lib_paths():
        if path.exists():
            try:
                lib = ctypes.CDLL(str(path))
                _bind_signatures(lib)
                _LIB = lib
                return _LIB
            except OSError:
                continue
    return None


def _bind_signatures(lib: ctypes.CDLL) -> None:
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f64_p = ctypes.POINTER(ctypes.c_double)

    lib.engram_hash_batch.argtypes = [
        i64_p,
        i64_p,
        ctypes.c_int64,
        i64_p,
        i64_p,
        i64_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        i64_p,
    ]
    lib.engram_hash_batch.restype = None

    lib.generate_multihop_batch_cpp.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint64,
        i64_p,
        i64_p,
    ]
    lib.generate_multihop_batch_cpp.restype = None

    lib.paired_block_bootstrap_cpp.argtypes = [
        f64_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint64,
        f64_p,
    ]
    lib.paired_block_bootstrap_cpp.restype = None

    lib.audit_shard_tokens_cpp.argtypes = [
        u16_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint16,
        i64_p,
        i64_p,
        i64_p,
        f64_p,
    ]
    lib.audit_shard_tokens_cpp.restype = None


def is_native_available() -> bool:
    return _load_library() is not None


def engram_hash_batch_native(
    token_ids: np.ndarray,
    canonical_map: np.ndarray,
    hash_mults: np.ndarray,
    hash_active: np.ndarray,
    head_offsets: np.ndarray,
    table_size: int,
) -> np.ndarray:
    """Compute [B, T, total_heads] global Engram indices via C++20 + OpenMP (or NumPy fallback)."""
    tok = np.ascontiguousarray(token_ids, dtype=np.int64)
    cmap = np.ascontiguousarray(canonical_map, dtype=np.int64)
    mults = np.ascontiguousarray(hash_mults, dtype=np.int64)
    act = np.ascontiguousarray(hash_active, dtype=np.int64)
    offs = np.ascontiguousarray(head_offsets, dtype=np.int64)
    bsz, seq_len = tok.shape
    total_heads, max_order = mults.shape
    out = np.empty((bsz, seq_len, total_heads), dtype=np.int64)

    lib = _load_library()
    if lib is not None:
        lib.engram_hash_batch(
            tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            cmap.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(cmap.size),
            mults.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            act.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(bsz),
            int(seq_len),
            int(total_heads),
            int(max_order),
            int(table_size),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return out

    # Pure-NumPy bit-exact fallback
    canon = cmap[np.clip(tok, 0, cmap.size - 1)]
    acc = np.zeros((bsz, seq_len, total_heads), dtype=np.int64)
    for s in range(max_order):
        shifted = canon if s == 0 else np.pad(canon[:, :-s], ((0, 0), (s, 0)), constant_values=0)
        tok_s = (shifted[:, :, None] + 1) * mults[None, None, :, s]
        step_acc = np.remainder(acc * np.int64(1315423911) + tok_s, np.int64(table_size))
        acc = np.where(act[None, None, :, s] != 0, step_acc, acc)
    return np.clip(acc, 0, table_size - 1) + offs[None, None, :]


def generate_multihop_native(
    batch_size: int,
    num_nodes: int,
    hops: int,
    vocab_offset: int = 16,
    sep_token: int = 1,
    arrow_token: int = 2,
    query_token: int = 3,
    answer_token: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fast C++20 + OpenMP multi-hop pointer-chasing generator; returns None if lib unavailable."""
    lib = _load_library()
    if lib is None:
        return None
    seq_len = 4 * num_nodes + 3
    out_x = np.empty((batch_size, seq_len), dtype=np.int64)
    out_y = np.empty((batch_size, seq_len), dtype=np.int64)
    lib.generate_multihop_batch_cpp(
        int(batch_size),
        int(num_nodes),
        int(hops),
        int(vocab_offset),
        int(sep_token),
        int(arrow_token),
        int(query_token),
        int(answer_token),
        int(seed) & ((1 << 64) - 1),
        out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return out_x, out_y


def paired_block_bootstrap(
    diffs: np.ndarray,
    block_len: int = 64,
    n_replicates: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired moving-block bootstrap for model comparison (diffs = candidate_loss - baseline_loss)."""
    d = np.ascontiguousarray(diffs, dtype=np.float64).reshape(-1)
    n = int(d.size)
    means = np.empty(n_replicates, dtype=np.float64)

    lib = _load_library()
    if lib is not None:
        lib.paired_block_bootstrap_cpp(
            d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            int(block_len),
            int(n_replicates),
            int(seed) & ((1 << 64) - 1),
            means.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    else:
        rng = np.random.default_rng(seed)
        bl = max(1, min(block_len, n))
        prefix = np.concatenate([[0.0], np.cumsum(d)])
        max_start = n - bl + 1
        n_blocks = (n + bl - 1) // bl
        for r in range(n_replicates):
            starts = rng.integers(0, max_start, size=n_blocks)
            total = 0.0
            cnt = 0
            for st in starts:
                take = min(bl, n - cnt)
                total += prefix[st + take] - prefix[st]
                cnt += take
            means[r] = total / cnt

    return {
        "mean_delta": float(d.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "p_value_one_sided": float(np.mean(means >= 0.0)),
    }


def audit_shard_tokens(
    tokens: np.ndarray,
    vocab_size: int = 50304,
    eot_token: int = 50256,
) -> dict[str, Any]:
    """Audit a uint16 shard for max token ID, out-of-bounds tokens, EOT docs, and unigram entropy."""
    tok = np.ascontiguousarray(tokens, dtype=np.uint16).reshape(-1)
    lib = _load_library()
    if lib is not None:
        c_max = ctypes.c_int64(0)
        c_oob = ctypes.c_int64(0)
        c_doc = ctypes.c_int64(0)
        c_ent = ctypes.c_double(0.0)
        lib.audit_shard_tokens_cpp(
            tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(tok.size),
            int(vocab_size),
            int(eot_token),
            ctypes.byref(c_max),
            ctypes.byref(c_oob),
            ctypes.byref(c_doc),
            ctypes.byref(c_ent),
        )
        return {
            "num_tokens": int(tok.size),
            "max_token": int(c_max.value),
            "oob_count": int(c_oob.value),
            "doc_count": int(c_doc.value),
            "unigram_entropy_nats": float(c_ent.value),
            "backend": "cpp20_openmp",
        }

    counts = np.bincount(tok, minlength=min(65536, max(vocab_size, int(tok.max()) + 1)))
    probs = counts[counts > 0].astype(np.float64) / max(1, tok.size)
    return {
        "num_tokens": int(tok.size),
        "max_token": int(tok.max()) if tok.size else 0,
        "oob_count": int(np.sum(tok >= vocab_size)),
        "doc_count": int(np.sum(tok == eot_token)),
        "unigram_entropy_nats": float(-np.sum(probs * np.log(probs))),
        "backend": "numpy",
    }


__all__ = [
    "audit_shard_tokens",
    "engram_hash_batch_native",
    "generate_multihop_native",
    "is_native_available",
    "paired_block_bootstrap",
]
