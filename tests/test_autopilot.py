"""End-to-end tests for the crash-resumable Autopilot orchestrator & hardware auto-tuner."""

from __future__ import annotations

import json
from pathlib import Path

from birkhoff_loop.config import get_preset
from birkhoff_loop.engine.autopilot import (
    AutopilotConfig,
    AutopilotRunner,
    auto_tune_train_config,
)


def test_auto_tune_preserves_tokens_per_step_across_gpu_tiers() -> None:
    base_tok = get_preset("ablation-full").tokens_per_step
    for vram_gb, cc, expect_ckpt in [
        (96.0, "12.0", False),
        (80.0, "9.0", False),
        (40.0, "8.0", False),
        (24.0, "8.9", True),
        (16.0, "7.5", True),
    ]:
        cfg = get_preset("ablation-full")
        hw = {
            "cuda_available": True,
            "vram_gb": vram_gb,
            "compute_capability": cc,
            "bf16_supported": True,
            "fp8_capable": float(cc) >= 8.9,
            "torchao_available": True,
        }
        tuned = auto_tune_train_config(cfg, hw)
        assert tuned.tokens_per_step == base_tok
        assert tuned.model.gradient_checkpointing is expect_ckpt

    # Scaled 1.27B MoE on 96 GB Blackwell fits without activation checkpointing (~52 GB) and auto-enables FP8
    scaled = auto_tune_train_config(
        get_preset("scale-1.2b-moe"),
        {
            "cuda_available": True,
            "vram_gb": 96.0,
            "compute_capability": "12.0",
            "bf16_supported": True,
            "fp8_capable": True,
            "torchao_available": True,
        },
    )
    assert scaled.use_fp8 is True
    assert scaled.model.gradient_checkpointing is False
    # On 80 GB H100/A100 or 2.0B MoE on 96 GB, gradient checkpointing stays enabled
    scaled_80g = auto_tune_train_config(
        get_preset("scale-1.2b-moe"),
        {
            "cuda_available": True,
            "vram_gb": 80.0,
            "compute_capability": "9.0",
            "bf16_supported": True,
            "fp8_capable": True,
            "torchao_available": True,
        },
    )
    assert scaled_80g.model.gradient_checkpointing is True
    scaled_2b = auto_tune_train_config(
        get_preset("scale-2.0b-moe"),
        {
            "cuda_available": True,
            "vram_gb": 96.0,
            "compute_capability": "12.0",
            "bf16_supported": True,
            "fp8_capable": True,
            "torchao_available": True,
        },
    )
    assert scaled_2b.model.gradient_checkpointing is True
    # Backward-compatible preset alias check
    assert get_preset("hero-1.2b-moe").preset_name == "scale-1.2b-moe"


def test_autopilot_smoke_e2e_and_idempotent_resume(tmp_path: Path) -> None:
    drive_data = tmp_path / "drive_data"
    local_data = tmp_path / "local_ssd_data"
    work_dir = tmp_path / "autopilot_work"

    cfg = AutopilotConfig(
        mode="smoke-test",
        work_dir=str(work_dir),
        drive_data_dir=str(drive_data),
        local_data_dir=str(local_data),
        max_steps_override=2,
        eval_batches=2,
        bootstrap_replicates=100,
        extrapolate_passes=[1, 2, 3],
        run_multihop=True,
        run_tuned_lens=True,
        tuned_lens_steps=2,
        run_zeroshot=False,
    )

    runner = AutopilotRunner(cfg)
    summary = runner.run()

    assert summary["status"] == "completed"
    # smoke-test isolates synthetic shards inside work_dir/smoke_shards without touching drive_data
    assert (work_dir / "smoke_shards" / "manifest.json").exists()
    assert not (drive_data / "manifest.json").exists()
    assert (work_dir / "pipeline_state.json").exists()
    assert (work_dir / "pipeline_summary.json").exists()
    assert (work_dir / "RESULTS_REPORT.md").exists()
    assert "debug-tiny" in summary["eval_reports"]
    assert "loop_extrapolation" in summary["eval_reports"]["debug-tiny"]
    assert set(summary["eval_reports"]["debug-tiny"]["loop_extrapolation"].keys()) == {"1", "2", "3"}

    report_md = (work_dir / "RESULTS_REPORT.md").read_text(encoding="utf-8")
    assert "Autopilot Results Report" in report_md
    assert "debug-tiny" in report_md

    # Second run must cleanly detect completed stages and skip without error
    state_before = json.loads((work_dir / "pipeline_state.json").read_text(encoding="utf-8"))
    runner2 = AutopilotRunner(cfg)
    summary2 = runner2.run()
    assert summary2["status"] == "completed"
    assert state_before["stages"]["train:debug-tiny"]["status"] == "done"
