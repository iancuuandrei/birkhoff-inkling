"""End-to-end tests: all presets, causality, exact KV-cache equivalence, shards, trainer & Tuned Lens."""

from pathlib import Path

import numpy as np
import torch

from birkhoff_loop.config import ModelConfig, get_preset, list_presets
from birkhoff_loop.data.fineweb_shards import ShardDataLoader, write_shard
from birkhoff_loop.data.multihop import MultiHopConfig, generate_multihop_batch
from birkhoff_loop.engine.trainer import Trainer, load_checkpoint
from birkhoff_loop.engine.tuned_lens import evaluate_tuned_lens, fit_tuned_lens
from birkhoff_loop.model.birkhoff_loop import BirkhoffLoopLM, PassCache
from birkhoff_loop.optim.polar_muon import build_optimizers


def _tiny_cfg(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=256,
        max_seq_len=64,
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
        mhc_mode="bvn",
        mhc_streams=4,
        mhc_sinkhorn_iters=10,
        attn_res_block_size=2,
        attn_res_heads=4,
        attn_res_window=4,
        use_infiloop_decay=True,
        attention_type="diff_v2",
        use_value_residual=True,
        engram_layers=(1, 3),
        engram_dim=32,
        engram_num_heads=4,
        engram_table_size=127,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_hidden=64,
        moe_shared_hidden=64,
        moe_start_layer=1,
    )
    base.update(overrides)
    return ModelConfig(**base)


def test_all_presets_defined_and_valid():
    names = list_presets()
    for expected in (
        "debug-tiny",
        "baseline-dense-32l",
        "baseline-dense-16l",
        "ablation-loop",
        "ablation-mhc-loop",
        "ablation-full",
        "scale-1.2b-moe",
        "scale-2.0b-moe",
    ):
        assert expected in names
        cfg = get_preset(expected)
        assert cfg.total_steps >= 1


def test_ablation_modes_forward_backward_and_param_split():
    torch.manual_seed(0)
    modes = [
        dict(n_prelude_layers=4, n_core_layers=0, n_coda_layers=0, num_passes=1, use_mhc=False, use_block_attn_res=False, use_engram=False, use_moe=False, attention_type="gated_gqa"),
        dict(use_mhc=False, use_block_attn_res=True, use_engram=False, use_moe=False, attention_type="diff_v2"),
        dict(use_mhc=True, mhc_mode="sinkhorn", use_block_attn_res=True, use_engram=False, use_moe=False),
        dict(use_mhc=True, mhc_mode="bvn", use_block_attn_res=True, use_engram=True, use_moe=False, norm_type="derf"),
        dict(use_mhc=True, mhc_mode="bvn", use_block_attn_res=True, use_engram=True, use_moe=True, gradient_checkpointing=True),
    ]
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    for mode in modes:
        model = BirkhoffLoopLM(_tiny_cfg(**mode))
        out = model(
            x,
            targets=y,
            return_hidden_states=True,
            return_telemetry=True,
            track_max_logit=True,
            return_logits=True,
        )
        assert out["logits"].shape == (2, 16, 256)
        assert torch.isfinite(out["loss"])
        assert len(out["hidden_states"]) == model.cfg.n_logical_layers
        out["loss"].backward()

        muon_opt, adamw_opt = build_optimizers(model)
        assert muon_opt is not None
        assert len(adamw_opt.param_groups) >= 1
        muon_opt.step()
        adamw_opt.step()


def test_strict_autoregressive_causality():
    torch.manual_seed(5)
    model = BirkhoffLoopLM(_tiny_cfg(use_mhc=True, use_block_attn_res=True, use_engram=True, use_moe=False))
    # Activate non-zero Engram & short_conv weights so causal leaks would be exposed
    with torch.no_grad():
        for m in model.engrams.values():
            m.out_proj.weight.normal_(std=0.05)
        for layer in [*model.prelude_layers, *model.core_layers, *model.coda_layers]:
            if layer.short_conv is not None:
                layer.short_conv.conv.weight.normal_(std=0.05)
    model.eval()

    x_a = torch.randint(0, 256, (2, 14))
    x_b = x_a.clone()
    x_b[:, 7:] = torch.randint(0, 256, (2, 7))

    logits_a = model(x_a)["logits"]
    logits_b = model(x_b)["logits"]
    assert torch.allclose(logits_a[:, :7], logits_b[:, :7], atol=1e-5)
    assert not torch.allclose(logits_a[:, 7:], logits_b[:, 7:], atol=1e-4)


def test_kv_cache_exact_equivalence_across_loops_and_engram():
    torch.manual_seed(9)
    model = BirkhoffLoopLM(_tiny_cfg(use_mhc=True, use_block_attn_res=True, use_engram=True, use_moe=False))
    with torch.no_grad():
        for m in model.engrams.values():
            m.out_proj.weight.normal_(std=0.05)
        for layer in [*model.prelude_layers, *model.core_layers, *model.coda_layers]:
            if layer.short_conv is not None:
                layer.short_conv.conv.weight.normal_(std=0.05)
    model.eval()

    seq = torch.randint(0, 256, (1, 12))
    full_logits = model(seq)["logits"]

    # Incremental prefill (first 8 tokens) + 1-by-1 decode (last 4 tokens)
    cache = PassCache.create(model.cfg)
    out_prefill = model(seq[:, :8], past_cache=cache)["logits"]
    assert torch.allclose(out_prefill, full_logits[:, :8], atol=1e-4)

    step_logits = []
    for t in range(8, 12):
        out_t = model(seq[:, t : t + 1], past_cache=cache)["logits"]
        step_logits.append(out_t)
    cached_tail = torch.cat(step_logits, dim=1)
    assert torch.allclose(cached_tail, full_logits[:, 8:], atol=1e-4)

    # Smoke test generate()
    gen = model.generate(seq[:, :4], max_new_tokens=4, temperature=0.0)
    assert gen.shape == (1, 8)


def test_shard_loader_trainer_resume_multihop_and_tuned_lens(tmp_path: Path):
    # 1. Write synthetic llm.c / modded-nanogpt binary shards
    rng = np.random.default_rng(0)
    train_toks = rng.integers(0, 1024, size=10_000, dtype=np.uint16)
    val_toks = rng.integers(0, 1024, size=4_000, dtype=np.uint16)
    data_dir = tmp_path / "shards"
    write_shard(data_dir / "fineweb_train_000001.bin", train_toks)
    write_shard(data_dir / "fineweb_val_000000.bin", val_toks)

    # 2. Train for 4 steps, save checkpoint, resume to step 6
    cfg = get_preset("debug-tiny")
    cfg.data_dir = str(data_dir)
    cfg.out_dir = str(tmp_path / "run")
    cfg.eval_interval = 3
    cfg.save_interval = 4
    cfg.log_interval = 2

    trainer1 = Trainer(cfg, device="cpu", build_canonical_vocab=False)
    res1 = trainer1.train(max_steps=4)
    assert res1["final_step"] == 4
    assert (Path(cfg.out_dir) / "latest.pt").exists()

    trainer2 = Trainer(cfg, device="cpu", build_canonical_vocab=False)
    assert trainer2.step == 4
    res2 = trainer2.train(max_steps=6)
    assert res2["final_step"] == 6

    # 3. Reload checkpoint cleanly & fit Goodfire-style Tuned Lens across all 10 logical visits
    loaded, payload = load_checkpoint(Path(cfg.out_dir) / "latest.pt", device="cpu")
    assert payload["step"] == 6
    val_loader = ShardDataLoader(str(data_dir / "fineweb_val_*.bin"), batch_size=2, seq_len=32)
    lens = fit_tuned_lens(loaded, val_loader, steps=3, device="cpu")
    lens_metrics = evaluate_tuned_lens(loaded, lens, val_loader, batches=2, device="cpu")
    assert lens_metrics["n_visits"] == loaded.cfg.n_logical_layers
    assert len(lens_metrics["kl_to_final"]) == loaded.cfg.n_logical_layers

    # 4. Synthetic Multi-Hop reasoning depth generator check
    x_mh, y_mh, ans_pos = generate_multihop_batch(
        batch_size=4,
        cfg=MultiHopConfig(num_nodes=12, hops=4),
        generator=torch.Generator().manual_seed(0),
    )
    assert x_mh.shape == y_mh.shape
    assert (y_mh[torch.arange(4), ans_pos] >= 16).all()
