"""Synthetic Multi-Hop Depth & Variable-Tracking Benchmark (Allen-Zhu Depo-style).

Generates exact k-hop pointer-chasing / permutation chains in token ID space:
    [edges in shuffled order: u_1 -> v_1, u_2 -> v_2, ...] [QUERY] [start_node] [HOPS=k] -> [target_node]

Directly measures whether looped depth (Inkling + mHC + Block AttnRes) scales reasoning
depth further than iso-param shallow non-looped transformers!
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..native import generate_multihop_native


@dataclass
class MultiHopConfig:
    num_nodes: int = 32
    hops: int = 4
    vocab_offset: int = 16  # Reserve IDs 0..15 for special markers
    sep_token: int = 1
    arrow_token: int = 2
    query_token: int = 3
    answer_token: int = 4


def generate_multihop_batch(
    batch_size: int,
    cfg: MultiHopConfig,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    seed: int | None = None,
    use_native: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a batch of shuffled directed-cycle pointer chains of exact depth `cfg.hops`.

    Uses the C++20 + OpenMP native engine automatically when built (and no PyTorch Generator
    override is requested), falling back seamlessly to pure PyTorch.
    """
    n = cfg.num_nodes
    seq_len = 4 * n + 4

    if use_native and generator is None:
        native_seed = int(seed if seed is not None else torch.randint(0, 2**31 - 1, (1,)).item())
        res = generate_multihop_native(
            batch_size=batch_size,
            num_nodes=n,
            hops=cfg.hops,
            vocab_offset=cfg.vocab_offset,
            sep_token=cfg.sep_token,
            arrow_token=cfg.arrow_token,
            query_token=cfg.query_token,
            answer_token=cfg.answer_token,
            seed=native_seed,
        )
        if res is not None:
            x_np, y_np = res
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            answer_pos = torch.full((batch_size,), seq_len - 2, dtype=torch.long, device=device)
            return x, y, answer_pos

    input_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    for b in range(batch_size):
        # Random single Hamiltonian permutation cycle so every node has a unique k-hop target
        perm = torch.randperm(n, generator=generator)
        nxt = torch.empty(n, dtype=torch.long)
        for idx in range(n):
            nxt[perm[idx]] = perm[(idx + 1) % n]

        # Emit edges in shuffled order so the model must actually perform k-hop graph traversal
        edge_order = torch.randperm(n, generator=generator)
        pos = 0
        for u_t in edge_order.tolist():
            v_t = int(nxt[u_t].item())
            input_ids[b, pos] = cfg.vocab_offset + u_t
            input_ids[b, pos + 1] = cfg.arrow_token
            input_ids[b, pos + 2] = cfg.vocab_offset + v_t
            input_ids[b, pos + 3] = cfg.sep_token
            pos += 4

        start = int(torch.randint(0, n, (1,), generator=generator).item())
        cur = start
        for _ in range(cfg.hops):
            cur = int(nxt[cur].item())
        target_node = cur

        input_ids[b, pos] = cfg.query_token
        input_ids[b, pos + 1] = cfg.vocab_offset + start
        input_ids[b, pos + 2] = cfg.answer_token
        input_ids[b, pos + 3] = cfg.vocab_offset + target_node

        # Next-token prediction: input[:, :-1] predicts targets[:, 1:] -> supervise final token!
        targets[b, pos + 3] = cfg.vocab_offset + target_node

    # Shift into standard autoregressive (x, y) alignment
    x = input_ids[:, :-1].to(device)
    y = targets[:, 1:].to(device)
    answer_pos = torch.full((batch_size,), seq_len - 2, dtype=torch.long, device=device)
    return x, y, answer_pos
