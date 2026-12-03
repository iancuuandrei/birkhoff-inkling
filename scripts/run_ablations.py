"""Launch the strict 5-way iso-FLOPs Birkhoff-Loop ablation ladder and print a summary table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from birkhoff_loop.config import get_preset
from birkhoff_loop.engine.trainer import Trainer

ABLATION_ORDER = [
    "baseline-dense-32l",
    "baseline-dense-16l",
    "ablation-loop",
    "ablation-mhc-loop",
    "ablation-full",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-way iso-FLOPs Birkhoff-Loop ablation suite.")
    parser.add_argument("--data-dir", type=str, default="data/fineweb10B")
    parser.add_argument("--out-root", type=str, default="runs/ablations")
    parser.add_argument("--tokens", type=int, default=2_000_000_000, help="Base token budget (16L baseline gets 2x)")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, choices=ABLATION_ORDER)
    args = parser.parse_args()

    selected = args.only if args.only else ABLATION_ORDER
    results: list[dict] = []

    for name in selected:
        cfg = get_preset(name)
        cfg.data_dir = args.data_dir
        cfg.out_dir = str(Path(args.out_root) / cfg.run_name)
        # Iso-params 16L dense model trains for 2x tokens to match 32-visit active FLOPs
        cfg.total_tokens = args.tokens * (2 if name == "baseline-dense-16l" else 1)
        cfg.use_fp8 = args.fp8
        if args.no_compile:
            cfg.use_compile = False

        print(f"\n{'=' * 72}\nRunning ablation: {name} ({cfg.total_tokens:,} tokens)\n{'=' * 72}")
        trainer = Trainer(cfg)
        summary = trainer.train()
        results.append({"preset": name, **summary})

    summary_path = Path(args.out_root) / "ablation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n| Preset | Physical L | Logical L | Total Params | Eff. Active | Best Val Loss |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        ps = r["param_summary"]
        print(
            f"| `{r['preset']}` | {ps['physical_layers']} | {ps['logical_layers']} | "
            f"{ps['total_params']/1e6:.1f}M | {ps['effective_active_params_looped']/1e6:.1f}M | "
            f"{r['best_val_loss']:.4f} |"
        )


if __name__ == "__main__":
    main()
