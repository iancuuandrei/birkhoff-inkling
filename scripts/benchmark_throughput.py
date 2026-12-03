"""Single-GPU throughput, TFLOPs, & peak VRAM benchmark for Birkhoff-Loop presets."""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext

import torch

from birkhoff_loop import BirkhoffLoopLM, get_preset, list_presets
from birkhoff_loop.engine.trainer import _maybe_enable_fp8
from birkhoff_loop.optim import apply_qk_clip, build_optimizers


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark forward+backward+step tok/s & TFLOPs.")
    parser.add_argument("--preset", type=str, default="ablation-full", choices=list_presets())
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--fp8", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_preset(args.preset)
    bsz = args.batch_size or cfg.micro_batch_size
    seq_len = args.seq_len or cfg.seq_len

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    raw_model = BirkhoffLoopLM(cfg.model, build_canonical_vocab=False).to(device)
    fp8_on = _maybe_enable_fp8(raw_model, args.fp8)
    summary = raw_model.param_summary()
    muon_opt, adamw_opt = build_optimizers(
        raw_model,
        muon_lr=cfg.muon_lr,
        adamw_lr=cfg.adamw_lr,
        engram_lr=cfg.engram_lr,
        use_gram_ns=cfg.use_gram_ns,
        dion_fraction=cfg.dion_fraction,
        use_normuon=cfg.use_normuon,
        use_cautious_wd=cfg.use_cautious_wd,
    )
    moe_mods = [m for m in raw_model.modules() if hasattr(m, "step_load_balance_bias")]

    model = torch.compile(raw_model) if (args.compile and device.type == "cuda") else raw_model
    model.train()

    x = torch.randint(0, cfg.model.vocab_size, (bsz, seq_len), device=device)
    y = torch.randint(0, cfg.model.vocab_size, (bsz, seq_len), device=device)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    def _step() -> None:
        if muon_opt is not None:
            muon_opt.zero_grad(set_to_none=True)
        adamw_opt.zero_grad(set_to_none=True)
        with amp_ctx:
            out = model(x, targets=y, track_max_logit=True)
        out["loss"].backward()
        if muon_opt is not None:
            muon_opt.step()
        adamw_opt.step()
        apply_qk_clip(raw_model, threshold=100.0, sync_peak=False)
        for m in moe_mods:
            m.step_load_balance_bias()

    for _ in range(args.warmup):
        _step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(args.iters):
        _step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / args.iters

    tok_per_sec = (bsz * seq_len) / dt
    achieved_tflops = (tok_per_sec * summary["est_train_flops_per_token"]) / 1e12
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0

    print(
        f"preset={args.preset} | device={device} | compile={args.compile} | fp8={fp8_on}\n"
        f"batch={bsz} x seq={seq_len} ({bsz*seq_len:,} tok/step) | {dt*1000:.1f} ms/step\n"
        f"throughput={tok_per_sec:,.0f} tok/s | achieved={achieved_tflops:.1f} TFLOPs | "
        f"peak_vram={peak_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
