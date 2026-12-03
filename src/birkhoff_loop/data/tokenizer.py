"""Unified tokenizer adapter supporting tiktoken (GPT-2) and HuggingFace tokenizers (SmolLM2, Dolma2, Qwen3, DeepSeek).

Also provides tokenizer-agnostic NFKC surface canonicalization for DeepSeek Engram memory.
"""

from __future__ import annotations

import unicodedata
from functools import lru_cache
from typing import Any

import torch


class TokenizerAdapter:
    """Thin, fast wrapper giving a uniform API across tiktoken and HuggingFace AutoTokenizer."""

    def __init__(self, name: str = "gpt2") -> None:
        self.name = name
        self._backend: str = ""
        self._tok: Any = None
        self.eot_id: int = 0
        self.vocab_size: int = 50304

        if name in ("gpt2", "r50k_base", "p50k_base", "cl100k_base", "o200k_base"):
            import tiktoken

            enc = tiktoken.get_encoding(name)
            self._backend = "tiktoken"
            self._tok = enc
            self.eot_id = int(enc._special_tokens.get("<|endoftext|>", enc.eot_token))
            self.vocab_size = int(enc.n_vocab)
        else:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            # Pretraining packs arbitrary-length documents into fixed seq_len blocks;
            # silence harmless HF "sequence length > model_max_length" warnings.
            tok.model_max_length = 1_000_000_000
            self._backend = "hf"
            self._tok = tok
            eos = tok.eos_token_id if tok.eos_token_id is not None else tok.bos_token_id
            self.eot_id = int(eos if eos is not None else 0)
            self.vocab_size = int(len(tok))

    def encode(self, text: str) -> list[int]:
        if self._backend == "tiktoken":
            return self._tok.encode_ordinary(text)
        return self._tok.encode(text, add_special_tokens=False)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Parallel Rust batch tokenization (releases GIL, ~10x faster than per-doc encode)."""
        if not texts:
            return []
        if self._backend == "tiktoken":
            return self._tok.encode_ordinary_batch(texts)
        return self._tok(
            texts,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]

    def decode(self, ids: list[int]) -> str:
        if self._backend == "tiktoken":
            return self._tok.decode(ids)
        return self._tok.decode(ids, skip_special_tokens=False)

    def decode_single(self, token_id: int) -> str:
        if self._backend == "tiktoken":
            return self._tok.decode_single_token_bytes(token_id).decode("utf-8", errors="ignore")
        return self._tok.decode([token_id], skip_special_tokens=False)

    def build_canonical_map(self, padded_vocab_size: int) -> torch.Tensor:
        """Build deterministic NFKC-lowercase surface canonical map for Engram N-gram hashing."""
        canonical = torch.arange(padded_vocab_size, dtype=torch.long)
        n_real = min(self.vocab_size, padded_vocab_size)
        seen: dict[str, int] = {}
        next_id = 0
        for tid in range(n_real):
            try:
                raw = self.decode_single(tid)
                normed = unicodedata.normalize("NFKC", raw).strip().lower()
                key = normed if normed else f"__raw_{tid}"
            except Exception:
                key = f"__raw_{tid}"
            if key not in seen:
                seen[key] = next_id
                next_id += 1
            canonical[tid] = seen[key]
        for tid in range(n_real, padded_vocab_size):
            canonical[tid] = next_id + (tid - n_real)
        return canonical


@lru_cache(maxsize=8)
def get_tokenizer(name: str = "gpt2") -> TokenizerAdapter:
    return TokenizerAdapter(name)


def padded_vocab_for_tokenizer(name: str, multiple: int = 64) -> int:
    """Return hardware-aligned vocab size (>= tokenizer vocab) for common small-model tokenizers."""
    known = {
        "gpt2": 50304,
        "HuggingFaceTB/SmolLM2-1.7B": 49152,
        "HuggingFaceTB/SmolLM2-360M": 49152,
        "HuggingFaceTB/SmolLM2-135M": 49152,
        "allenai/dolma2-tokenizer": 100288,
        "deepseek-ai/DeepSeek-V3": 129280,
        "Qwen/Qwen3-0.6B": 151936,
    }
    if name in known:
        return known[name]
    v = get_tokenizer(name).vocab_size
    return ((v + multiple - 1) // multiple) * multiple
