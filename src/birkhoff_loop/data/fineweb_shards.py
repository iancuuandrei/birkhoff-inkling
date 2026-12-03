"""Exact llm.c / modded-nanogpt uint16 binary shard loader + HF downloader (kjj0/fineweb10B-gpt2)."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

SHARD_MAGIC = 20240520
SHARD_VERSION = 1
SHARD_HEADER_INTS = 256  # 256 * int32 = 1024-byte header


def write_shard(path: str | os.PathLike[str], tokens: np.ndarray) -> Path:
    """Write uint16 token array in exact llm.c / modded-nanogpt 1024-byte header format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok_u16 = np.asarray(tokens, dtype=np.uint16)
    header = np.zeros(SHARD_HEADER_INTS, dtype=np.int32)
    header[0] = SHARD_MAGIC
    header[1] = SHARD_VERSION
    header[2] = int(tok_u16.size)
    with open(out_path, "wb") as f:
        f.write(header.tobytes())
        f.write(tok_u16.tobytes())
    return out_path


def load_shard_tokens(path: str | os.PathLike[str]) -> np.memmap:
    """Memory-map a modded-nanogpt .bin shard after verifying its 256xint32 header."""
    p = Path(path)
    header = np.fromfile(p, dtype=np.int32, count=SHARD_HEADER_INTS)
    if header.size < 3:
        raise ValueError(f"Corrupt shard (too small): {p}")
    if int(header[0]) != SHARD_MAGIC:
        raise ValueError(f"Magic mismatch in {p}: expected {SHARD_MAGIC}, got {int(header[0])}")
    if int(header[1]) != SHARD_VERSION:
        raise ValueError(f"Version mismatch in {p}: expected {SHARD_VERSION}, got {int(header[1])}")
    num_tokens = int(header[2])
    offset_bytes = SHARD_HEADER_INTS * 4
    mm = np.memmap(p, dtype=np.uint16, mode="r", offset=offset_bytes, shape=(num_tokens,))
    return mm


def download_fineweb_shards(
    out_dir: str | os.PathLike[str] = "data/fineweb10B",
    num_train_shards: int = 20,
    repo_id: str = "kjj0/fineweb10B-gpt2",
) -> list[Path]:
    """Download pre-tokenized uint16 shards from kjj0/fineweb10B-gpt2 (100M tokens/shard).

    - 20 shards = 2B tokens (~4 GB, ideal for 5-way ablations)
    - 100 shards = 10B tokens (~20 GB, full FineWeb10B hero run)
    """
    from huggingface_hub import hf_hub_download

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    val_file = "fineweb_val_000000.bin"
    val_path = hf_hub_download(
        repo_id=repo_id,
        filename=val_file,
        repo_type="dataset",
        local_dir=str(target_dir),
    )
    downloaded.append(Path(val_path))

    for idx in range(1, num_train_shards + 1):
        fname = f"fineweb_train_{idx:06d}.bin"
        fpath = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            local_dir=str(target_dir),
        )
        downloaded.append(Path(fpath))
    return downloaded


class ShardDataLoader:
    """Deterministic, zero-overhead, resumable sequential memmap batch loader."""

    def __init__(
        self,
        pattern: str,
        batch_size: int,
        seq_len: int,
    ) -> None:
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise FileNotFoundError(f"No shard files matched pattern: {pattern}")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.shard_idx = 0
        self.pos = 0
        self._tokens = load_shard_tokens(self.files[self.shard_idx])

    def _advance_shard(self) -> None:
        self.shard_idx = (self.shard_idx + 1) % len(self.files)
        self.pos = 0
        self._tokens = load_shard_tokens(self.files[self.shard_idx])

    def next_batch(self, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        span = self.batch_size * self.seq_len + 1
        if self.pos + span > len(self._tokens):
            self._advance_shard()
            if span > len(self._tokens):
                raise ValueError(
                    f"Shard {self.files[self.shard_idx]} has {len(self._tokens)} tokens, "
                    f"smaller than required batch span {span}."
                )
        chunk = np.array(self._tokens[self.pos : self.pos + span], dtype=np.int64)
        self.pos += self.batch_size * self.seq_len
        x = torch.from_numpy(chunk[:-1]).view(self.batch_size, self.seq_len)
        y = torch.from_numpy(chunk[1:]).view(self.batch_size, self.seq_len)
        if str(device) != "cpu":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        return x, y

    def state_dict(self) -> dict[str, Any]:
        return {"shard_idx": self.shard_idx, "pos": self.pos}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.shard_idx = int(state["shard_idx"]) % len(self.files)
        self._tokens = load_shard_tokens(self.files[self.shard_idx])
        self.pos = min(int(state["pos"]), max(0, len(self._tokens) - 1))
