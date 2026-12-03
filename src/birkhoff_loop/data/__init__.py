"""Data loaders, tokenizers, and synthetic Multi-Hop depth evaluation."""

from .curated_mix import WSD_MIX_PRESETS, CuratedWSDMixLoader
from .fineweb_shards import (
    SHARD_HEADER_INTS,
    SHARD_MAGIC,
    SHARD_VERSION,
    ShardDataLoader,
    download_fineweb_shards,
    load_shard_tokens,
    write_shard,
)
from .multihop import MultiHopConfig, generate_multihop_batch
from .streaming_edu import StreamingFineWebEduLoader
from .tokenizer import TokenizerAdapter, get_tokenizer, padded_vocab_for_tokenizer

__all__ = [
    "SHARD_HEADER_INTS",
    "SHARD_MAGIC",
    "SHARD_VERSION",
    "WSD_MIX_PRESETS",
    "CuratedWSDMixLoader",
    "MultiHopConfig",
    "ShardDataLoader",
    "StreamingFineWebEduLoader",
    "TokenizerAdapter",
    "download_fineweb_shards",
    "generate_multihop_batch",
    "get_tokenizer",
    "load_shard_tokens",
    "padded_vocab_for_tokenizer",
    "write_shard",
]
