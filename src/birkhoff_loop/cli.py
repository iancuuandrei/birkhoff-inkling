"""Command-line interface for Birkhoff-Loop downloading, training, eval, and Tuned Lens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import get_preset, list_presets
from .data.fineweb_shards import ShardDataLoader, download_fineweb_shards
from .data.multihop import MultiHopConfig, generate_multihop_batch
from .data.tokenizer import padded_vocab_for_tokenizer
from .engine.autopilot import ABLATION_LADDER, PIPELINE_MODES, AutopilotConfig, AutopilotRunner
from .engine.trainer import Trainer, load_checkpoint
from .engine.tuned_lens import evaluate_tuned_lens, fit_tuned_lens
from .engine.zeroshot import ALL_ZEROSHOT_TASKS, evaluate_hf_reference, run_zeroshot_suite


def main_download() -> None:
    parser = argparse.ArgumentParser(description="Download pre-tokenized kjj0/fineweb10B-gpt2 shards.")
    parser.add_argument("--out-dir", type=str, default="data/fineweb10B")
    parser.add_argument("--shards", type=int, default=20, help="Number of 100M-token train shards (20=2B, 100=10B)")
    parser.add_argument("--repo-id", type=str, default="kjj0/fineweb10B-gpt2")
    args = parser.parse_args()
    paths = download_fineweb_shards(args.out_dir, num_train_shards=args.shards, repo_id=args.repo_id)
    print(f"Downloaded {len(paths)} shard(s) into {args.out_dir}")


def main_train() -> None:
    parser = argparse.ArgumentParser(description="Train Birkhoff-Loop or iso-FLOPs baseline preset.")
    parser.add_argument("--preset", type=str, default="ablation-full", choices=list_presets())
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument(
        "--data-source",
        type=str,
        default=None,
        choices=["fineweb_shards", "climbmix_wsd", "permissive_wsd", "fineweb_edu_stream"],
    )
    parser.add_argument("--tokenizer", type=str, default=None, help="Override tokenizer (e.g. gpt2, HuggingFaceTB/SmolLM2-1.7B)")
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--fp8", action="store_true", help="Enable torchao float8 training (H100 / RTX PRO 6000)")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = get_preset(args.preset)
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.data_source is not None:
        cfg.data_source = args.data_source
    if args.tokenizer is not None:
        cfg.model.tokenizer_name = args.tokenizer
        cfg.model.vocab_size = padded_vocab_for_tokenizer(args.tokenizer)
    if args.total_tokens is not None:
        cfg.total_tokens = args.total_tokens
    if args.micro_batch_size is not None:
        cfg.micro_batch_size = args.micro_batch_size
    if args.grad_accum is not None:
        cfg.grad_accum_steps = args.grad_accum
    if args.fp8:
        cfg.use_fp8 = True
    if args.no_compile:
        cfg.use_compile = False
    if args.no_resume:
        cfg.resume = False

    trainer = Trainer(cfg)
    result = trainer.train(max_steps=args.max_steps)
    print(json.dumps(result, indent=2))


def main_eval() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on shards or synthetic multi-hop depth.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/fineweb10B")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--multihop", action="store_true", help="Also run 2/4/8-hop synthetic depth probe")
    parser.add_argument(
        "--extrapolate-loops",
        type=int,
        nargs="*",
        default=None,
        help="Evaluate test-time compute extrapolation across loop counts (e.g. 1 2 3 4 5)",
    )
    parser.add_argument(
        "--zeroshot",
        type=str,
        nargs="*",
        default=None,
        choices=list(ALL_ZEROSHOT_TASKS),
        help="Run zero-shot Cloze-Formulation LLM benchmarks + centered CORE score",
    )
    parser.add_argument("--zeroshot-limit", type=int, default=300)
    parser.add_argument(
        "--compare-olmicro",
        action="store_true",
        help="Also benchmark allenai/olmicro-275m-base@stage1-step0001000 (2.62B tok) on identical tasks",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, device=device)
    model.eval()
    report: dict[str, object] = {"param_summary": model.param_summary()}

    val_pattern = str(Path(args.data_dir) / "fineweb_val_*.bin")
    try:
        loader = ShardDataLoader(val_pattern, batch_size=args.batch_size, seq_len=args.seq_len)
        batches_cache = [loader.next_batch(device) for _ in range(args.batches)]
        losses = []
        with torch.no_grad():
            for x, y in batches_cache:
                out = model(x, targets=y)
                losses.append(float(out["loss"].item()))
        report["val_loss"] = sum(losses) / len(losses)

        if args.extrapolate_loops:
            extrap: dict[str, float] = {}
            with torch.no_grad():
                for p_cnt in args.extrapolate_loops:
                    p_losses = [
                        float(model(x, targets=y, num_passes_override=p_cnt)["loss"].item())
                        for x, y in batches_cache
                    ]
                    extrap[f"{p_cnt}_passes_val_loss"] = sum(p_losses) / len(p_losses)
            report["loop_extrapolation"] = extrap
    except FileNotFoundError:
        report["val_loss"] = None

    if args.multihop:
        mh_res = {}
        gen = torch.Generator().manual_seed(1234)
        for hops in (2, 4, 8):
            x, y, ans_pos = generate_multihop_batch(
                batch_size=32,
                cfg=MultiHopConfig(num_nodes=24, hops=hops),
                generator=gen,
                device=device,
            )
            with torch.no_grad():
                logits = model(x)["logits"]
                preds = logits[torch.arange(x.size(0), device=device), ans_pos].argmax(dim=-1)
                gold = y[torch.arange(x.size(0), device=device), ans_pos]
                mh_res[f"{hops}_hop_acc"] = float((preds == gold).float().mean().item())
        report["multihop"] = mh_res

    if args.zeroshot:
        report["zeroshot"] = run_zeroshot_suite(
            model, tasks=args.zeroshot, max_examples=args.zeroshot_limit, device=device
        )
    if args.compare_olmicro:
        report["olmicro_275m_2.6b_ref"] = evaluate_hf_reference(
            repo_id="allenai/olmicro-275m-base",
            revision="stage1-step0001000",
            tasks=args.zeroshot or ALL_ZEROSHOT_TASKS,
            max_examples=args.zeroshot_limit,
            device=device,
        )

    print(json.dumps(report, indent=2))


def main_lens() -> None:
    parser = argparse.ArgumentParser(description="Fit & evaluate Goodfire-style Tuned Lens across all logical visits.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/fineweb10B")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fit-steps", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--out-json", type=str, default="tuned_lens_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, device=device)
    loader = ShardDataLoader(
        str(Path(args.data_dir) / "fineweb_val_*.bin"),
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )
    lens = fit_tuned_lens(model, loader, steps=args.fit_steps, device=device)
    metrics = evaluate_tuned_lens(model, lens, loader, batches=args.eval_batches, device=device)
    Path(args.out_json).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved Tuned Lens report to {args.out_json}")
    print(json.dumps(metrics, indent=2))


def main_autopilot() -> None:
    parser = argparse.ArgumentParser(
        description="Start-to-end automated Birkhoff-Loop pipeline (ingest -> train -> eval -> bootstrap -> report)."
    )
    parser.add_argument("--mode", type=str, default="ablation-ladder", choices=list(PIPELINE_MODES))
    parser.add_argument("--work-dir", type=str, default="runs/autopilot")
    parser.add_argument("--drive-data-dir", type=str, default="data/fineweb10B")
    parser.add_argument("--local-data-dir", type=str, default=None)
    parser.add_argument("--shards", type=int, default=None, help="Override train shard count (auto if omitted)")
    parser.add_argument("--ablation-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--hero-tokens", type=int, default=15_000_000_000)
    parser.add_argument(
        "--hero-data-source",
        type=str,
        default="climbmix_wsd",
        choices=["climbmix_wsd", "permissive_wsd", "fineweb_edu_stream", "fineweb_shards"],
    )
    parser.add_argument("--compare-olmicro", action="store_true", help="Benchmark allenai/olmicro-275m-base@step1000 alongside runs")
    parser.add_argument("--ablation-presets", nargs="*", default=None, choices=list(ABLATION_LADDER))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--fp8", action="store_true", help="Force-enable torchao FP8 when hardware supports it")
    parser.add_argument("--no-fp8", action="store_true", help="Force-disable FP8")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-zeroshot", action="store_true")
    parser.add_argument("--no-lens", action="store_true")
    parser.add_argument("--no-multihop", action="store_true")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--zeroshot-limit", type=int, default=300)
    parser.add_argument("--webhook-url", type=str, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=None)
    args = parser.parse_args()

    enable_fp8: bool | None = None
    if args.fp8:
        enable_fp8 = True
    elif args.no_fp8:
        enable_fp8 = False

    cfg = AutopilotConfig(
        mode=args.mode,
        work_dir=args.work_dir,
        drive_data_dir=args.drive_data_dir,
        local_data_dir=args.local_data_dir,
        num_train_shards=args.shards,
        ablation_tokens=args.ablation_tokens,
        hero_tokens=args.hero_tokens,
        hero_data_source=args.hero_data_source,
        max_steps_override=args.max_steps,
        ablation_presets=args.ablation_presets if args.ablation_presets else list(ABLATION_LADDER),
        enable_fp8=enable_fp8,
        disable_compile=args.no_compile,
        eval_batches=args.eval_batches,
        run_multihop=not args.no_multihop,
        run_tuned_lens=not args.no_lens,
        run_zeroshot=not args.no_zeroshot,
        zeroshot_limit=args.zeroshot_limit,
        webhook_url=args.webhook_url,
        hf_repo_id=args.hf_repo_id,
        skip_ingest=args.skip_ingest,
        compare_olmicro=args.compare_olmicro,
    )
    runner = AutopilotRunner(cfg)
    summary = runner.run()
    print(f"\n[autopilot] Done! Report saved to: {summary['report_path']}")
