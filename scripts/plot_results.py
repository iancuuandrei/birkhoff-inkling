"""Publication-grade figure generator for Birkhoff-Loop ablations & 32-visit Tuned Lens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def plot_iso_flops_pareto(runs_root: Path, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
    plotted = 0
    for run_dir in sorted(runs_root.iterdir()):
        metrics_file = run_dir / "metrics.jsonl"
        if not metrics_file.exists():
            continue
        flops, vals = [], []
        for line in metrics_file.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if "val_loss" in rec and "cum_flops" in rec:
                flops.append(rec["cum_flops"] / 1e18)
                vals.append(rec["val_loss"])
        if flops:
            ax.plot(flops, vals, marker="o", markersize=3, linewidth=2.0, label=run_dir.name)
            plotted += 1

    if plotted == 0:
        plt.close(fig)
        return
    ax.set_xlabel("Cumulative Active Training FLOPs (×10¹⁸)")
    ax.set_ylabel("FineWeb Validation Cross-Entropy Loss")
    ax.set_title("Iso-FLOPs Ablation Ladder — Birkhoff-Loop")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def plot_tuned_lens(lens_json: Path, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    data = json.loads(lens_json.read_text(encoding="utf-8"))
    visits = list(range(1, data["n_visits"] + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
    ax1.plot(visits, data["kl_to_final"], marker="o", linewidth=2.0)
    ax1.set_xlabel("Logical Layer Visit (Prelude → Core×3 → Coda)")
    ax1.set_ylabel("KL(p_final || p_visit)")
    ax1.set_title("Tuned Lens — Convergence Across Loop Passes")
    ax1.grid(True, alpha=0.25)

    ax2.plot(visits, [a * 100.0 for a in data["top1_agreement"]], marker="s", linewidth=2.0)
    ax2.set_xlabel("Logical Layer Visit")
    ax2.set_ylabel("Top-1 Agreement with Final Logits (%)")
    ax2.set_title("Tuned Lens — Per-Pass Prediction Agreement")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures from ablation runs & Tuned Lens JSON.")
    parser.add_argument("--runs-root", type=str, default=None, help="Directory containing ablation run subdirs")
    parser.add_argument("--lens-json", type=str, default=None, help="Path to tuned_lens.json")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.runs_root:
        plot_iso_flops_pareto(Path(args.runs_root), out_dir / "pareto_iso_flops.png")
    if args.lens_json:
        plot_tuned_lens(Path(args.lens_json), out_dir / "tuned_lens_visits.png")


if __name__ == "__main__":
    main()
