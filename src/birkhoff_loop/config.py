"""Configuration dataclasses and reproducible ablation / scaling presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    """Architecture configuration for Birkhoff-Loop and iso-FLOPs baselines."""

    # Vocabulary, tokenizer & sequence length (GPT-2 50304 for FineWeb10B; SmolLM2 49152 for Hero)
    tokenizer_name: str = "gpt2"
    vocab_size: int = 50304
    max_seq_len: int = 2048

    # Core transformer geometry
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 64
    ffn_hidden: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    norm_type: str = "rmsnorm"  # "rmsnorm" | "derf" (arXiv:2512.10938)
    use_peri_norm: bool = True  # Post-sublayer RMSNorm bounding residual deltas
    use_embed_norm: bool = True  # sqrt(d_model) scaling + RMSNorm after token embedding
    tie_embeddings: bool = True

    # Macro looped layout: prelude + core * num_passes + coda
    n_prelude_layers: int = 4
    n_core_layers: int = 8
    n_coda_layers: int = 4
    num_passes: int = 3
    cross_loop_gate_rank: int = 64

    # Attention: DIFF V2 (doubled Q heads, token-specific sigmoid lambda) or Gated GQA
    attention_type: str = "diff_v2"  # "diff_v2" | "gated_gqa"
    use_gated_attention: bool = True  # Used when attention_type == "gated_gqa"
    use_qk_norm: bool = True
    use_value_residual: bool = True  # First-layer v_0 value residual anchor
    use_smear_gate: bool = True  # 1-token causal smear gate after embedding
    use_short_conv: bool = True
    short_conv_kernel: int = 4

    # Training objectives: Chunked CCE + zero-VRAM z-loss, Multi-Token Prediction (MTP), & Ouro Exit Gate
    use_chunked_ce: bool = True  # Cut Cross-Entropy style chunking (cuts VRAM ~40-50%)
    ce_chunk_size: int = 2048
    z_loss_weight: float = 1e-5  # Ai2 Olmicro/PaLM zero-VRAM logit z-loss (applied in training only)
    use_mtp: bool = True  # DeepSeek-V3/V4 / MiMo-V2 t+2 Multi-Token Prediction auxiliary head
    mtp_loss_weight: float = 0.2
    use_exit_gate: bool = True  # Ouro-style per-pass adaptive halting gate + entropy regularizer
    exit_loss_weight: float = 0.1
    exit_entropy_weight: float = 0.01

    # Birkhoff-Polytope Hyper-Connections: mHC-lite (arXiv:2601.05732) vs Sinkhorn mHC
    use_mhc: bool = True
    mhc_mode: str = "bvn"  # "bvn" (mHC-lite exact 24-perm BvN) | "sinkhorn" (mHC)
    mhc_streams: int = 4
    mhc_sinkhorn_iters: int = 15
    mhc_alpha_init: float = 0.01

    # Multi-Head Loop-Native Attention Residuals: Block AttnRes (Mar 26) + MHAR (Jul 26)
    # + InfiLoop temporal decay (Oct 26, arXiv:2610.14191) + ARLoop sliding window (Nov 26, 2611.05234)
    use_block_attn_res: bool = True
    attn_res_block_size: int = 4  # 32 / 4 = 8 blocks
    attn_res_heads: int = 8  # MHAR per-subspace depth routing heads (1 = vanilla Block AttnRes)
    attn_res_window: int = 4  # ARLoop sliding window over recent blocks (0 = full history)
    use_infiloop_decay: bool = True  # InfiLoop learned temporal decay preventing latent overthinking

    # DeepSeek Engram Conditional Memory (arXiv:2601.07372)
    use_engram: bool = True
    engram_layers: tuple[int, ...] = (1, 3)
    engram_dim: int = 256
    engram_num_heads: int = 8
    engram_table_size: int = 65537
    engram_orders: tuple[int, ...] = (2, 3)
    engram_gate_bias_init: float = -3.0

    # Sparse MoE (Grouped-MM Hopper/Blackwell + aux-loss-free load balancing)
    use_moe: bool = False
    moe_num_experts: int = 20
    moe_top_k: int = 2
    moe_expert_hidden: int = 1024
    moe_shared_hidden: int = 1024
    moe_bias_lr: float = 1e-3
    moe_start_layer: int = 2

    # Training memory helper
    gradient_checkpointing: bool = False

    @property
    def n_physical_layers(self) -> int:
        return self.n_prelude_layers + self.n_core_layers + self.n_coda_layers

    @property
    def n_logical_layers(self) -> int:
        return (
            self.n_prelude_layers
            + self.n_core_layers * self.num_passes
            + self.n_coda_layers
        )

    @property
    def active_streams(self) -> int:
        return self.mhc_streams if self.use_mhc else 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["engram_layers"] = list(self.engram_layers)
        d["engram_orders"] = list(self.engram_orders)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        d = dict(data)
        if "engram_layers" in d:
            d["engram_layers"] = tuple(d["engram_layers"])
        if "engram_orders" in d:
            d["engram_orders"] = tuple(d["engram_orders"])
        return cls(**d)


@dataclass
class TrainConfig:
    """Training, WSD schedule, Dion3-Gram-Muon optimizer, and Colab resumption configuration."""

    preset_name: str = "ablation-full"
    run_name: str = "birkhoff_loop"
    out_dir: str = "runs/birkhoff_loop"

    # Data source: "fineweb_shards" | "climbmix_wsd" | "permissive_wsd" | "fineweb_edu_stream"
    data_source: str = "fineweb_shards"
    data_dir: str = "data/fineweb10B"
    hf_dataset: str = "HuggingFaceFW/fineweb-edu"
    hf_subset: str = "sample-100BT"

    # Batch & token budget
    seq_len: int = 1024
    micro_batch_size: int = 16
    grad_accum_steps: int = 16  # 262,144 tokens / step
    total_tokens: int = 2_000_000_000

    # Dion3 Gram-NS + NorMuon (neuron-wise adaptive norm) + Cautious Weight Decay (CWD)
    muon_lr: float = 0.02
    adamw_lr: float = 3e-4
    engram_lr: float = 1e-3
    weight_decay: float = 0.01
    muon_momentum: float = 0.95
    muon_steps: int = 5
    use_gram_ns: bool = True  # Dion3 Gram-matrix Polar Express (5x fewer rectangular GEMMs!)
    dion_fraction: float = 1.0  # Set 0.25 for Dion3 fractional row updates w/ error feedback
    use_normuon: bool = True  # NorMuon row-wise variance scaling with Frobenius norm preservation
    use_cautious_wd: bool = True  # Cautious Weight Decay: decay only when sign(update) == sign(weight)
    qk_clip_threshold: float = 100.0
    grad_clip: float = 1.0
    skip_step_sigma: float = 4.0  # OLMo 2 / Olmicro rolling loss-spike guard (<=0 disables)

    # WSD (Warmup-Stable-Decay) schedule + CPU SWA weight averaging over decay tail
    warmup_fraction: float = 0.03
    decay_fraction: float = 0.15
    min_lr_ratio: float = 0.05
    use_swa_decay: bool = True  # Free zero-VRAM CPU SWA checkpoint souping over WSD decay tail

    # Precision & runtime
    dtype: str = "bfloat16"
    use_compile: bool = True
    use_fp8: bool = False
    seed: int = 42

    # Logging, eval & atomic Colab Drive checkpointing
    log_interval: int = 20
    eval_interval: int = 250
    eval_batches: int = 20
    save_interval: int = 500
    resume: bool = True

    model: ModelConfig = field(default_factory=ModelConfig)

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    @property
    def total_steps(self) -> int:
        return max(1, self.total_tokens // self.tokens_per_step)


def _make_presets() -> dict[str, TrainConfig]:
    """Curated 5-way iso-FLOPs ablation ladder + 1.27B / 1.99B single-GPU scaling presets."""
    base_ablation = dict(
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        head_dim=64,
        ffn_hidden=2048,
        max_seq_len=1024,
        attention_type="diff_v2",
        use_qk_norm=True,
        use_value_residual=True,
        use_short_conv=True,
        use_moe=False,
    )

    presets: dict[str, TrainConfig] = {
        "debug-tiny": TrainConfig(
            preset_name="debug-tiny",
            run_name="debug_tiny",
            out_dir="runs/debug_tiny",
            seq_len=128,
            micro_batch_size=4,
            grad_accum_steps=2,
            total_tokens=20_480,
            use_compile=False,
            dtype="float32",
            log_interval=2,
            eval_interval=5,
            eval_batches=2,
            save_interval=10,
            model=ModelConfig(
                vocab_size=1024,
                max_seq_len=128,
                d_model=128,
                n_heads=4,
                n_kv_heads=2,
                head_dim=32,
                ffn_hidden=256,
                n_prelude_layers=2,
                n_core_layers=2,
                n_coda_layers=2,
                num_passes=3,
                cross_loop_gate_rank=16,
                attention_type="diff_v2",
                mhc_mode="bvn",
                mhc_streams=4,
                attn_res_block_size=2,
                attn_res_heads=4,
                attn_res_window=4,
                use_infiloop_decay=True,
                engram_layers=(1,),
                engram_dim=64,
                engram_num_heads=4,
                engram_table_size=257,
            ),
        ),
        "baseline-dense-32l": TrainConfig(
            preset_name="baseline-dense-32l",
            run_name="01_baseline_dense_32l",
            out_dir="runs/01_baseline_dense_32l",
            total_tokens=2_000_000_000,
            model=ModelConfig(
                **base_ablation,
                n_prelude_layers=32,
                n_core_layers=0,
                n_coda_layers=0,
                num_passes=1,
                use_mhc=False,
                use_block_attn_res=False,
                use_engram=False,
            ),
        ),
        "baseline-dense-16l": TrainConfig(
            preset_name="baseline-dense-16l",
            run_name="02_baseline_dense_16l_2xtok",
            out_dir="runs/02_baseline_dense_16l_2xtok",
            total_tokens=4_000_000_000,
            model=ModelConfig(
                **base_ablation,
                n_prelude_layers=16,
                n_core_layers=0,
                n_coda_layers=0,
                num_passes=1,
                use_mhc=False,
                use_block_attn_res=False,
                use_engram=False,
            ),
        ),
        "ablation-loop": TrainConfig(
            preset_name="ablation-loop",
            run_name="03_ablation_loop",
            out_dir="runs/03_ablation_loop",
            total_tokens=2_000_000_000,
            model=ModelConfig(
                **base_ablation,
                n_prelude_layers=4,
                n_core_layers=8,
                n_coda_layers=4,
                num_passes=3,
                use_mhc=False,
                use_block_attn_res=True,
                attn_res_block_size=4,
                attn_res_heads=8,
                attn_res_window=4,
                use_infiloop_decay=True,
                use_engram=False,
            ),
        ),
        "ablation-mhc-loop": TrainConfig(
            preset_name="ablation-mhc-loop",
            run_name="04_ablation_mhc_lite_loop",
            out_dir="runs/04_ablation_mhc_lite_loop",
            total_tokens=2_000_000_000,
            model=ModelConfig(
                **base_ablation,
                n_prelude_layers=4,
                n_core_layers=8,
                n_coda_layers=4,
                num_passes=3,
                use_mhc=True,
                mhc_mode="bvn",
                mhc_streams=4,
                use_block_attn_res=True,
                attn_res_block_size=4,
                attn_res_heads=8,
                attn_res_window=4,
                use_infiloop_decay=True,
                use_engram=False,
            ),
        ),
        "ablation-full": TrainConfig(
            preset_name="ablation-full",
            run_name="05_birkhoff_loop_full",
            out_dir="runs/05_birkhoff_loop_full",
            total_tokens=2_000_000_000,
            model=ModelConfig(
                **base_ablation,
                n_prelude_layers=4,
                n_core_layers=8,
                n_coda_layers=4,
                num_passes=3,
                use_mhc=True,
                mhc_mode="bvn",
                mhc_streams=4,
                use_block_attn_res=True,
                attn_res_block_size=4,
                attn_res_heads=8,
                attn_res_window=4,
                use_infiloop_decay=True,
                use_engram=True,
                engram_layers=(1, 3),
                engram_dim=192,
                engram_num_heads=8,
                engram_table_size=32771,
            ),
        ),
        "scale-1.2b-moe": TrainConfig(
            preset_name="scale-1.2b-moe",
            run_name="scale_1.2b_birkhoff_loop",
            out_dir="runs/scale_1.2b_birkhoff_loop",
            data_source="climbmix_wsd",
            seq_len=2048,
            micro_batch_size=8,
            grad_accum_steps=32,
            total_tokens=15_000_000_000,
            save_interval=200,
            muon_lr=0.015,
            adamw_lr=2.5e-4,
            engram_lr=1e-3,
            use_gram_ns=True,
            dion_fraction=1.0,  # Full-rank NorMuon on single GPU (1-3% overhead, zero subsampling loss)
            model=ModelConfig(
                tokenizer_name="HuggingFaceTB/SmolLM2-1.7B",
                vocab_size=49152,  # Compute-optimal 49k vocab (1-digit math + Python indent)
                d_model=1024,
                n_heads=16,
                n_kv_heads=4,
                head_dim=64,
                ffn_hidden=2816,
                max_seq_len=2048,
                n_prelude_layers=4,
                n_core_layers=8,
                n_coda_layers=4,
                num_passes=3,
                cross_loop_gate_rank=64,
                attention_type="diff_v2",
                use_value_residual=True,
                use_mhc=True,
                mhc_mode="bvn",
                mhc_streams=4,
                use_block_attn_res=True,
                attn_res_block_size=4,
                attn_res_heads=8,
                attn_res_window=4,
                use_infiloop_decay=True,
                use_engram=True,
                engram_layers=(1, 3),
                engram_dim=256,
                engram_num_heads=8,
                engram_table_size=196613,
                use_moe=True,
                moe_num_experts=20,
                moe_top_k=2,
                moe_expert_hidden=1024,
                moe_shared_hidden=1024,
                moe_start_layer=2,
                gradient_checkpointing=True,
            ),
        ),
        "scale-2.0b-moe": TrainConfig(
            preset_name="scale-2.0b-moe",
            run_name="scale_2.0b_birkhoff_loop",
            out_dir="runs/scale_2.0b_birkhoff_loop",
            data_source="climbmix_wsd",
            seq_len=2048,
            micro_batch_size=6,
            grad_accum_steps=44,
            total_tokens=30_000_000_000,
            save_interval=200,
            muon_lr=0.012,
            adamw_lr=2e-4,
            engram_lr=8e-4,
            use_gram_ns=True,
            dion_fraction=1.0,  # Full-rank NorMuon on single GPU
            model=ModelConfig(
                tokenizer_name="HuggingFaceTB/SmolLM2-1.7B",
                vocab_size=49152,
                d_model=1280,
                n_heads=20,
                n_kv_heads=4,
                head_dim=64,
                ffn_hidden=3456,
                max_seq_len=2048,
                n_prelude_layers=4,
                n_core_layers=8,
                n_coda_layers=4,
                num_passes=3,
                cross_loop_gate_rank=64,
                attention_type="diff_v2",
                use_value_residual=True,
                use_mhc=True,
                mhc_mode="bvn",
                mhc_streams=4,
                use_block_attn_res=True,
                attn_res_block_size=4,
                attn_res_heads=8,
                attn_res_window=4,
                use_infiloop_decay=True,
                use_engram=True,
                engram_layers=(1, 3),
                engram_dim=320,
                engram_num_heads=8,
                engram_table_size=262147,
                use_moe=True,
                moe_num_experts=20,
                moe_top_k=2,
                moe_expert_hidden=1280,
                moe_shared_hidden=1280,
                moe_start_layer=2,
                gradient_checkpointing=True,
            ),
        ),
    }
    return presets


_PRESET_ALIASES: dict[str, str] = {
    "ablation-inkling-loop": "ablation-loop",
    "hero-1.2b-moe": "scale-1.2b-moe",
    "beast-2.0b-moe": "scale-2.0b-moe",
}


def list_presets() -> list[str]:
    return list(_make_presets().keys())


def get_preset(name: str) -> TrainConfig:
    canonical = _PRESET_ALIASES.get(name, name)
    presets = _make_presets()
    if canonical not in presets:
        raise ValueError(f"Unknown preset '{name}'. Available: {', '.join(presets)}")
    return presets[canonical]
