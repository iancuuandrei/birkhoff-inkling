"""Tests for training stability, WSD phase handoff, SWA averaging, and cross-tokenizer evaluation:
  1. Exact zero-VRAM z-loss forward & analytical backward grad parity in chunked_linear_cross_entropy
  2. Peri-Norm + scaled/normed embeddings exact KV-cache equivalence across loops
  3. SkipStep rolling spike guard + automatic WSD pre-decay checkpoint + CPU SWA weight averaging
  4. CuratedWSDMixLoader live Stage-1 -> Stage-2 annealing phase switch
  5. Exact UTF-8 Bits-Per-Byte (BPB) scorer & centered CORE aggregate
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from birkhoff_loop.config import ModelConfig, get_preset
from birkhoff_loop.data.curated_mix import CuratedWSDMixLoader
from birkhoff_loop.data.tokenizer import get_tokenizer
from birkhoff_loop.engine.trainer import Trainer
from birkhoff_loop.engine.zeroshot import compute_centered_core_score, evaluate_bpb
from birkhoff_loop.model.birkhoff_loop import BirkhoffLoopLM, PassCache
from birkhoff_loop.model.losses import chunked_linear_cross_entropy


def test_chunked_linear_ce_with_z_loss_exact_forward_and_backward() -> None:
    torch.manual_seed(7)
    n, d, v = 37, 24, 113
    z_w = 1e-3

    h1 = torch.randn(n, d, requires_grad=True)
    w1 = torch.randn(v, d, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    targets = torch.randint(0, v, (n,))
    targets[3] = -100
    targets[17] = -100

    # Reference autograd: CE + z_w * mean_valid(logsumexp(logits)^2)
    logits = F.linear(h1, w1).float()
    ce = F.cross_entropy(logits, targets, ignore_index=-100)
    valid = (targets != -100).float()
    lse = torch.logsumexp(logits, dim=-1)
    ref_loss = ce + z_w * ((lse * lse) * valid).sum() / valid.sum().clamp_min(1.0)
    ref_loss.backward()

    # Chunked zero-VRAM analytical forward + backward
    chunk_loss = chunked_linear_cross_entropy(
        h2, w2, targets, chunk_size=11, ignore_index=-100, z_loss_weight=z_w
    )
    chunk_loss.backward()

    assert torch.allclose(ref_loss, chunk_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)

    # Mixed-dtype autocast regression: bf16 hidden + fp32 master weight outside autocast backward
    h_bf16 = h1.detach().to(torch.bfloat16).requires_grad_(True)
    w_fp32 = w1.detach().to(torch.float32).requires_grad_(True)
    mixed_loss = chunked_linear_cross_entropy(h_bf16, w_fp32, targets, chunk_size=11, z_loss_weight=1e-5)
    mixed_loss.backward()
    assert h_bf16.grad is not None and torch.isfinite(h_bf16.grad).all()
    assert w_fp32.grad is not None and torch.isfinite(w_fp32.grad).all()


def test_olmicro_peri_norm_and_embed_norm_kv_cache_parity() -> None:
    torch.manual_seed(11)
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
        n_coda_layers=1,
        num_passes=3,
        use_peri_norm=True,
        use_embed_norm=True,
        use_mhc=True,
        mhc_mode="bvn",
        use_engram=True,
        engram_layers=(1,),
        engram_dim=32,
        engram_num_heads=4,
        engram_table_size=127,
    )
    model = BirkhoffLoopLM(cfg).eval()
    assert model.embed_norm is not None
    assert model.prelude_layers[0].attn_post_norm is not None
    assert model.prelude_layers[0].ffn_post_norm is not None

    x = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        full_logits = model(x, return_logits=True)["logits"]
        cache = PassCache.create(cfg)
        l_prefill = model(x[:, :6], past_cache=cache, return_logits=True)["logits"]
        step_logits = [l_prefill]
        for t in range(6, 10):
            step_logits.append(model(x[:, t : t + 1], past_cache=cache, return_logits=True)["logits"])
        cached_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4, f"Peri-Norm + embed_norm KV cache mismatch: {max_diff}"


def test_trainer_skip_step_wsd_phase_handoff_and_cpu_swa(tmp_path: Path) -> None:
    cfg = get_preset("debug-tiny")
    cfg.out_dir = str(tmp_path / "run_v05")
    cfg.total_tokens = 8 * cfg.tokens_per_step
    cfg.eval_interval = 4
    cfg.save_interval = 4
    cfg.warmup_fraction = 0.2
    cfg.decay_fraction = 0.5
    cfg.use_swa_decay = True

    class _DummyPhaseLoader:
        def __init__(self, bsz: int, seq: int, vocab: int) -> None:
            self.bsz = bsz
            self.seq = seq
            self.vocab = vocab
            self.phases: list[str] = ["stable"]

        def set_phase(self, p: str) -> None:
            self.phases.append(p)

        def next_batch(self, device):
            g = torch.Generator().manual_seed(123)
            x = torch.randint(0, self.vocab, (self.bsz, self.seq), generator=g)
            y = torch.randint(0, self.vocab, (self.bsz, self.seq), generator=g)
            return x.to(device), y.to(device)

    train_loader = _DummyPhaseLoader(cfg.micro_batch_size, cfg.seq_len, cfg.model.vocab_size)
    val_loader = _DummyPhaseLoader(cfg.micro_batch_size, cfg.seq_len, cfg.model.vocab_size)

    trainer = Trainer(cfg, train_loader=train_loader, val_loader=val_loader, device="cpu", build_canonical_vocab=False)

    # Verify SkipStep catches non-finite and >4-sigma loss spikes
    assert trainer._should_skip_step(float("nan"), 1.0) is True
    assert trainer._should_skip_step(1.0, float("inf")) is True
    for _ in range(55):
        assert trainer._should_skip_step(3.0, 0.5) is False
    assert trainer._should_skip_step(9.0, 0.5) is True

    # Reset EMA and run full short WSD training to verify pre_decay.pt, phase switch, & swa.pt
    trainer._loss_ema = None
    trainer._loss_count = 0
    res = trainer.train(max_steps=8)
    assert "anneal" in train_loader.phases
    assert (Path(cfg.out_dir) / "pre_decay.pt").exists()
    assert (Path(cfg.out_dir) / "swa.pt").exists()
    assert res["swa_val"] is not None


def test_curated_wsd_mix_loader_phase_switching() -> None:
    def _gen(tag: str):
        while True:
            yield {"text": f"Sample {tag} document about mathematics and transformers 12345."}

    fake_iters = {
        k: _gen(k)
        for k in ("climbmix", "stack_edu", "finemath", "cosmopedia", "fineweb_edu")
    }
    loader = CuratedWSDMixLoader(
        batch_size=2,
        seq_len=16,
        mix_preset="climbmix_wsd",
        tokenizer_name="gpt2",
        prefetch_batches=2,
        custom_iterators=fake_iters,
    )
    try:
        x1, y1 = loader.next_batch("cpu")
        assert x1.shape == (2, 16) and y1.shape == (2, 16)
        assert loader.phase == "stable"
        loader.set_phase("anneal")
        assert loader.phase == "anneal"
        x2, y2 = loader.next_batch("cpu")
        assert x2.shape == (2, 16) and y2.shape == (2, 16)
    finally:
        loader.close()


def test_utf8_bpb_and_centered_core_score() -> None:
    cfg = get_preset("debug-tiny").model
    cfg.vocab_size = 50304
    model = BirkhoffLoopLM(cfg, build_canonical_vocab=False).eval()
    tok = get_tokenizer("gpt2")

    texts = [
        "The Birkhoff polytope is the convex hull of permutation matrices.",
        "Looped Transformers decouple physical parameters from logical reasoning depth.",
    ]
    bpb_res = evaluate_bpb(model, texts, encode_fn=tok.encode, device="cpu")
    assert bpb_res["bpb"] > 0.0 and math.isfinite(bpb_res["bpb"])
    assert bpb_res["utf8_bytes"] == sum(len(t.encode("utf-8")) for t in texts)

    # Random guessing -> 0.0; perfect -> 1.0
    chance_scores = {
        "hellaswag": {"acc_norm": 0.25},
        "piqa": {"acc_norm": 0.50},
        "mmlu_cloze": {"acc_norm": 0.25},
    }
    perfect_scores = {
        "hellaswag": {"acc_norm": 1.0},
        "piqa": {"acc_norm": 1.0},
        "mmlu_cloze": {"acc_norm": 1.0},
    }
    assert abs(compute_centered_core_score(chance_scores)) < 1e-6
    assert abs(compute_centered_core_score(perfect_scores) - 1.0) < 1e-6


def test_full_model_bf16_autocast_forward_backward_dense_and_moe() -> None:
    import warnings

    for use_moe, mhc_mode, grad_ckpt in (
        (False, "bvn", False),
        (True, "bvn", False),
        (False, "sinkhorn", True),
    ):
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
            n_coda_layers=1,
            num_passes=3,
            use_mhc=True,
            mhc_mode=mhc_mode,
            use_block_attn_res=True,
            use_engram=True,
            engram_layers=(1,),
            engram_dim=32,
            engram_num_heads=4,
            engram_table_size=67,
            use_moe=use_moe,
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_hidden=64,
            moe_shared_hidden=64,
            moe_start_layer=1,
            use_peri_norm=True,
            use_embed_norm=True,
            use_mtp=True,
            use_exit_gate=True,
            use_smear_gate=True,
            gradient_checkpointing=grad_ckpt,
        )
        m = BirkhoffLoopLM(cfg).train()
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out = m(x, targets=y, return_telemetry=True)
            out["loss"].backward()
        dtype_warns = [str(w.message) for w in caught if "Mismatch dtype" in str(w.message)]
        assert not dtype_warns, f"Unexpected dtype mismatch warnings: {dtype_warns}"
        assert torch.isfinite(out["loss"])

