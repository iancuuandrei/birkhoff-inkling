"""Core architectural components of Birkhoff-Loop."""

from .attn_res import BlockAttnRes
from .birkhoff_loop import BirkhoffLoopLM, PassCache
from .engram import EngramMemory, build_gpt2_canonical_map
from .mhc import ManifoldHyperConnection, build_permutation_basis, sinkhorn_knopp
from .moe import SparseMoE
from .primitives import (
    CausalShortConv,
    Derf,
    QwenGatedAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLUFFN,
    build_norm,
)

__all__ = [
    "BirkhoffLoopLM",
    "BlockAttnRes",
    "CausalShortConv",
    "Derf",
    "EngramMemory",
    "ManifoldHyperConnection",
    "PassCache",
    "QwenGatedAttention",
    "RMSNorm",
    "RotaryEmbedding",
    "SparseMoE",
    "SwiGLUFFN",
    "build_gpt2_canonical_map",
    "build_norm",
    "build_permutation_basis",
    "sinkhorn_knopp",
]
