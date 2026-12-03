"""Tests for Chunked Linear CE, NorMuon, Cautious WD, SmearGate, MTP, Ouro Exit Gate, and Zero-Shot eval."""

import torch
import torch.nn.functional as F

from birkhoff_loop.config import ModelConfig
from birkhoff_loop.engine.zeroshot import MultipleChoiceExample, evaluate_multiple_choice
from birkhoff_loop.model.birkhoff_loop import BirkhoffLoopLM
from birkhoff_loop.model.losses import chunked_linear_cross_entropy
from birkhoff_loop.optim.polar_muon import PolarExpressMuon, polar_express_orthogonalize


def test_chunked_linear_cross_entropy_exact_forward_and_backward_parity():
    torch.manual_seed(0)
    h1 = torch.randn(3, 10, 32, requires_grad=True)
    w1 = torch.randn(128, 32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    targets = torch.randint(0, 128, (3, 10))
    targets[0, :3] = -100  # Verify ignore_index handling across chunk boundaries!
    targets[2, -2:] = -100

    # Standard PyTorch reference
    ref_logits = F.linear(h1, w1)
    ref_loss = F.cross_entropy(ref_logits.reshape(-1, 128), targets.reshape(-1), ignore_index=-100)
    ref_loss.backward()

    # Chunked Linear CE with non-divisible chunk_size=7
    chk_loss = chunked_linear_cross_entropy(h2, w2, targets, chunk_size=7, ignore_index=-100)
    chk_loss.backward()

    assert torch.allclose(chk_loss, ref_loss, atol=1e-5)
    assert torch.allclose(h2.grad, h1.grad, atol=1e-5)
    assert torch.allclose(w2.grad, w1.grad, atol=1e-5)


def test_normuon_norm_preservation_and_cautious_weight_decay():
    torch.manual_seed(4)
    # 1. NorMuon preserves exact Frobenius norm of the orthogonalized update!
    ortho = torch.randn(16, 32)
    v_buf = torch.rand(16, 1) + 0.1
    scaled = PolarExpressMuon._apply_normuon(ortho, v_buf, beta2=0.9)
    assert abs(scaled.norm().item() - ortho.norm().item()) < 1e-4

    # 2. Cautious Weight Decay ONLY shrinks weights whose sign matches the update sign!
    p = torch.tensor([[2.0, -2.0], [3.0, -3.0]])
    u = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])  # aligned on (0,0) and (1,1); opposed on (0,1) and (1,0)
    p_before = p.clone()
    PolarExpressMuon._apply_weight_decay(p, u, lr=0.1, wd=0.5, cautious=True)
    assert abs(p[0, 0].item() - p_before[0, 0].item() * 0.95) < 1e-6
    assert abs(p[1, 1].item() - p_before[1, 1].item() * 0.95) < 1e-6
    assert abs(p[0, 1].item() - p_before[0, 1].item()) < 1e-6  # Opposed sign -> zero decay!
    assert abs(p[1, 0].item() - p_before[1, 0].item()) < 1e-6  # Opposed sign -> zero decay!


def test_mtp_ouro_exit_gate_chunked_training_and_zeroshot_eval():
    torch.manual_seed(12)
    cfg = ModelConfig(
        vocab_size=128,
        max_seq_len=32,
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
        use_smear_gate=True,
        use_chunked_ce=True,
        ce_chunk_size=11,
        use_mtp=True,
        mtp_loss_weight=0.2,
        use_exit_gate=True,
        exit_loss_weight=0.1,
        exit_entropy_weight=0.01,
        engram_layers=(1,),
        engram_dim=32,
        engram_num_heads=4,
        engram_table_size=67,
    )
    model = BirkhoffLoopLM(cfg).train()
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    # Training with chunked CE (logits=None to save VRAM!) + MTP + Ouro Exit Gate
    out = model(x, targets=y, return_telemetry=True)
    assert out["logits"] is None
    assert torch.isfinite(out["loss"])
    exit_probs = out["telemetry"]["exit_probs"]
    assert len(exit_probs) == 3
    assert abs(sum(exit_probs) - 1.0) < 1e-4

    out["loss"].backward()
    assert model.mtp_head.proj.weight.grad is not None
    assert model.exit_gate.proj.weight.grad is not None
    assert model.smear_gate.gate_proj.weight.grad is not None

    # Zero-shot multiple-choice scorer sanity test
    def _toy_encode(s: str) -> list[int]:
        return [ord(c) % 128 for c in s]

    exs = [
        MultipleChoiceExample(context="The sky is", endings=[" blue", " green"], label=0),
        MultipleChoiceExample(context="2 + 2 =", endings=[" 5", " 4"], label=1),
    ]
    zs = evaluate_multiple_choice(model, exs, encode_fn=_toy_encode, num_passes_override=4)
    assert zs["n_examples"] == 2.0
    assert 0.0 <= zs["acc"] <= 1.0
    assert 0.0 <= zs["acc_norm"] <= 1.0


def test_polar_express_rank1_and_bf16_stability() -> None:
    torch.manual_seed(13)
    rank1 = torch.randn(64, 1) @ torch.randn(1, 128)
    for dtype in (torch.float32, torch.bfloat16):
        for use_gram in (True, False):
            out = polar_express_orthogonalize(rank1.to(dtype), steps=5, use_gram_ns=use_gram)
            assert torch.isfinite(out).all(), f"Non-finite Polar Express output ({dtype}, gram={use_gram})"
            assert out.float().norm().item() < 5.0

