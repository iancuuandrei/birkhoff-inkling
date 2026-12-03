"""End-to-end crash-resumable Autopilot orchestrator for Birkhoff-Loop.

Automates the complete research lifecycle from a single command or single Colab 'Run all':
  1. Hardware detection & OOM-safe auto-tuning (RTX PRO 6000 / H100 / A100 / L4 / CPU)
  2. Native C++20 + OpenMP compilation check
  3. Resumable dataset ingestion (`kjj0/fineweb10B-gpt2` or synthetic smoke shards) + C++20 audit
  4. Fast local NVMe SSD staging (Drive -> `/content/data`)
  5. Iso-FLOPs 5-way ablation ladder and/or Hero 1.26B / Beast 2.0B Sparse MoE WSD training
     with atomic checkpoint resume & automatic OOM micro-batch backoff
  6. Full automated evaluation: val loss, per-sequence losses, loop extrapolation (K=1..5),
     2/4/8-hop pointer chasing, zero-shot benchmarks (HellaSwag/PIQA/ARC-Easy), 32-visit Tuned Lens
  7. C++20 paired moving-block bootstrap significance testing
  8. Publication figure generation + Markdown RESULTS_REPORT.md
  9. Optional webhook notifications (Discord/Slack/ntfy) & Hugging Face Hub upload
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..config import TrainConfig, get_preset
from ..data.fineweb_shards import (
    ShardDataLoader,
    download_fineweb_shards,
    load_shard_tokens,
    write_shard,
)
from ..data.multihop import MultiHopConfig, generate_multihop_batch
from ..data.tokenizer import get_tokenizer, padded_vocab_for_tokenizer
from ..native import audit_shard_tokens, is_native_available, paired_block_bootstrap
from .trainer import Trainer, load_checkpoint
from .tuned_lens import evaluate_tuned_lens, fit_tuned_lens
from .zeroshot import ALL_ZEROSHOT_TASKS, evaluate_bpb, evaluate_hf_reference, run_zeroshot_suite

ABLATION_LADDER = (
    "baseline-dense-32l",
    "baseline-dense-16l",
    "ablation-loop",
    "ablation-mhc-loop",
    "ablation-full",
)

PIPELINE_MODES = (
    "smoke-test",
    "ablation-ladder",
    "scale-1.2b",
    "scale-2.0b",
    "full-e2e",
)

_MODE_ALIASES: dict[str, str] = {
    "hero-1.2b": "scale-1.2b",
    "beast-2.0b": "scale-2.0b",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def detect_hardware_profile() -> dict[str, Any]:
    """Detect GPU/CPU capabilities, VRAM, FP8 readiness, and native C++20 availability."""
    profile: dict[str, Any] = {
        "timestamp_utc": _utc_now(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_cores": os.cpu_count() or 1,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": "cpu",
        "vram_gb": 0.0,
        "compute_capability": None,
        "bf16_supported": False,
        "fp8_capable": False,
        "torchao_available": False,
        "native_cpp_available": is_native_available(),
    }
    try:
        import torchao  # noqa: F401

        profile["torchao_available"] = True
    except Exception:
        profile["torchao_available"] = False

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        major, minor = props.major, props.minor
        vram_gb = props.total_memory / (1024**3)
        profile.update(
            {
                "gpu_name": props.name,
                "vram_gb": round(vram_gb, 2),
                "compute_capability": f"{major}.{minor}",
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "fp8_capable": bool((major > 8) or (major == 8 and minor >= 9)),
            }
        )
    return profile


def auto_tune_train_config(
    cfg: TrainConfig,
    hw: dict[str, Any],
    enable_fp8: bool | None = None,
    disable_compile: bool = False,
) -> TrainConfig:
    """Auto-tune micro_batch_size, grad_accum_steps, FP8, and checkpointing for detected hardware.

    Preserves exact target tokens-per-step (`micro_batch_size * grad_accum_steps * seq_len`)
    so optimization dynamics remain strictly iso-batch across GPUs.
    """
    if not hw["cuda_available"]:
        cfg.dtype = "float32"
        cfg.use_compile = False
        cfg.use_fp8 = False
        return cfg

    vram_gb = float(hw["vram_gb"])
    target_batch_seqs = cfg.micro_batch_size * cfg.grad_accum_steps
    is_scaled_moe = cfg.preset_name in ("scale-1.2b-moe", "scale-2.0b-moe")

    # Empirically safe micro-batch & checkpointing settings per GPU VRAM tier
    if is_scaled_moe:
        if vram_gb >= 90:
            # 95 GB RTX PRO 6000 Blackwell: 1.2B fits cleanly (~52 GB) without activation
            # recomputation (~35-40% faster!); automatic OOM backoff turns ckpt_grad on if needed.
            if cfg.preset_name == "scale-1.2b-moe":
                mbs = 8
                cfg.model.gradient_checkpointing = False
            else:
                mbs = 6
                cfg.model.gradient_checkpointing = True
        elif vram_gb >= 75:
            mbs = 6 if cfg.preset_name == "scale-1.2b-moe" else 4
            cfg.model.gradient_checkpointing = True
        elif vram_gb >= 38:
            mbs = 2
            cfg.model.gradient_checkpointing = True
        else:
            mbs = 1
            cfg.model.gradient_checkpointing = True
    elif cfg.preset_name == "debug-tiny":
        mbs = cfg.micro_batch_size
    else:
        if vram_gb >= 75:
            mbs = 16
            cfg.model.gradient_checkpointing = False
        elif vram_gb >= 38:
            mbs = 8
            cfg.model.gradient_checkpointing = False
        elif vram_gb >= 20:
            mbs = 4
            cfg.model.gradient_checkpointing = True
        else:
            mbs = 2
            cfg.model.gradient_checkpointing = True

    # Ensure mbs divides target_batch_seqs cleanly (or round grad_accum up)
    while mbs > 1 and target_batch_seqs % mbs != 0:
        mbs //= 2
    cfg.micro_batch_size = max(1, mbs)
    cfg.grad_accum_steps = max(1, math.ceil(target_batch_seqs / cfg.micro_batch_size))

    cfg.dtype = "bfloat16" if hw["bf16_supported"] else "float16"
    cfg.use_compile = not disable_compile

    if enable_fp8 is True:
        cfg.use_fp8 = bool(hw["fp8_capable"] and hw["torchao_available"])
    elif enable_fp8 is False:
        cfg.use_fp8 = False
    else:
        # Auto-enable FP8 only for scaled MoE presets on Blackwell/Hopper when torchao is installed
        cfg.use_fp8 = bool(is_scaled_moe and hw["fp8_capable"] and hw["torchao_available"])

    return cfg


def ensure_native_compiled(repo_root: Path | None = None) -> bool:
    """Compile the C++20 + OpenMP native engine automatically if not yet built."""
    if is_native_available():
        return True
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[3]
    builder = root / "native" / "build_native.py"
    if not builder.exists():
        return False
    try:
        res = subprocess.run(
            [sys.executable, str(builder)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if res.returncode == 0:
            # Reset cached load flag so newly compiled library is picked up
            import birkhoff_loop.native as native_mod

            native_mod._TRIED_LOAD = False
            native_mod._LIB = None
            return is_native_available()
    except Exception:
        pass
    return False


def send_webhook(webhook_url: str | None, title: str, body: str) -> None:
    """Fire-and-forget notification to Discord, Slack, or ntfy.sh."""
    if not webhook_url:
        return
    try:
        if "ntfy.sh" in webhook_url:
            req = urllib.request.Request(
                webhook_url,
                data=f"{title}\n{body}".encode(),
                headers={"Title": title},
                method="POST",
            )
        elif "discord.com/api/webhooks" in webhook_url:
            payload = json.dumps({"content": f"**{title}**\n{body}"}).encode("utf-8")
            req = urllib.request.Request(
                webhook_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        else:
            payload = json.dumps({"text": f"*{title}*\n{body}"}).encode("utf-8")
            req = urllib.request.Request(
                webhook_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as exc:
        print(f"[autopilot][warn] Webhook notification failed: {exc}")


@dataclass
class AutopilotConfig:
    """Configuration for start-to-end automated execution."""

    mode: str = "ablation-ladder"  # smoke-test | ablation-ladder | hero-1.2b | beast-2.0b | full-e2e
    work_dir: str = "runs/autopilot"
    drive_data_dir: str = "data/fineweb10B"
    local_data_dir: str | None = None  # If set (e.g. /content/data/fineweb10B), stages Drive -> local NVMe

    # Dataset ingestion settings
    repo_id: str = "kjj0/fineweb10B-gpt2"
    num_train_shards: int | None = None  # Auto-computed from mode/tokens when None
    audit_shards: bool = True

    # Training overrides
    ablation_tokens: int = 2_000_000_000  # Base tokens for A1/A3/A4/A5 (A2 gets 2x)
    hero_tokens: int = 15_000_000_000
    hero_data_source: str = "climbmix_wsd"  # climbmix_wsd | permissive_wsd | fineweb_edu_stream | fineweb_shards
    max_steps_override: int | None = None  # Optional cap for fast tests / timed sessions
    ablation_presets: list[str] = field(default_factory=lambda: list(ABLATION_LADDER))
    enable_fp8: bool | None = None  # None = auto
    disable_compile: bool = False

    # Evaluation settings
    eval_batches: int = 20
    bootstrap_replicates: int = 10_000
    extrapolate_passes: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    run_multihop: bool = True
    run_tuned_lens: bool = True
    tuned_lens_steps: int = 80
    run_zeroshot: bool = True
    zeroshot_tasks: list[str] = field(default_factory=lambda: list(ALL_ZEROSHOT_TASKS))
    zeroshot_limit: int = 300
    compare_olmicro: bool = False
    olmicro_repo: str = "allenai/olmicro-275m-base"
    olmicro_revision: str = "stage1-step0001000"  # 2.62B-token iso-token Ai2 Olmicro reference

    # Automation & export
    webhook_url: str | None = None
    hf_repo_id: str | None = None
    hf_token: str | None = None
    skip_ingest: bool = False

    def required_shards(self) -> int:
        if self.num_train_shards is not None:
            return int(self.num_train_shards)
        if self.mode == "smoke-test":
            return 0  # Uses synthetic local shards
        if self.mode in ("ablation-ladder", "full-e2e"):
            # A2 runs 2x ablation_tokens; each FineWeb shard has 100M tokens
            max_tokens = self.ablation_tokens * (
                2 if "baseline-dense-16l" in self.ablation_presets else 1
            )
            return max(1, min(100, math.ceil(max_tokens / 100_000_000)))
        if self.mode in ("scale-1.2b", "scale-2.0b", "hero-1.2b", "beast-2.0b"):
            if self.hero_data_source == "fineweb_shards":
                return max(1, min(100, math.ceil(self.hero_tokens / 100_000_000)))
            return 1  # Need val shard + 1 train shard only for val/lens
        return 20


class AutopilotRunner:
    """Crash-resumable state-machine orchestrator for Birkhoff-Loop."""

    def __init__(self, cfg: AutopilotConfig) -> None:
        cfg.mode = _MODE_ALIASES.get(cfg.mode, cfg.mode)
        if cfg.mode not in PIPELINE_MODES:
            raise ValueError(f"Unknown mode '{cfg.mode}'. Choose from: {', '.join(PIPELINE_MODES)}")
        self.cfg = cfg
        self.work_dir = Path(cfg.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir = self.work_dir / "runs"
        self.eval_dir = self.work_dir / "eval"
        self.plots_dir = self.work_dir / "plots"
        self.state_path = self.work_dir / "pipeline_state.json"
        self.summary_path = self.work_dir / "pipeline_summary.json"
        self.report_path = self.work_dir / "RESULTS_REPORT.md"

        self.drive_data_dir = Path(cfg.drive_data_dir)
        self.active_data_dir = Path(cfg.local_data_dir) if cfg.local_data_dir else self.drive_data_dir

        self.state = self._load_state()
        self.hw: dict[str, Any] = {}

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "mode": self.cfg.mode,
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "stages": {},
            "results": {},
        }

    def _save_state(self) -> None:
        self.state["updated_utc"] = _utc_now()
        _atomic_write_json(self.state_path, self.state)

    def _stage_done(self, name: str) -> bool:
        return self.state.get("stages", {}).get(name, {}).get("status") == "done"

    def _mark_stage(self, name: str, status: str, detail: dict[str, Any] | None = None) -> None:
        self.state.setdefault("stages", {})[name] = {
            "status": status,
            "timestamp_utc": _utc_now(),
            "detail": detail or {},
        }
        self._save_state()

    def _notify(self, title: str, body: str) -> None:
        print(f"\n[autopilot] {title}: {body}")
        send_webhook(self.cfg.webhook_url, f"Birkhoff-Loop | {title}", body)

    # ------------------------------------------------------------------
    # Stage 1: Hardware, native compilation, ingestion, and SSD staging
    # ------------------------------------------------------------------
    def _stage_hardware_and_native(self) -> None:
        ensure_native_compiled()
        self.hw = detect_hardware_profile()
        _atomic_write_json(self.work_dir / "hardware_profile.json", self.hw)
        self._mark_stage("hardware", "done", self.hw)
        print(
            f"[autopilot] Hardware: {self.hw['gpu_name']} ({self.hw['vram_gb']} GB VRAM, "
            f"CC={self.hw['compute_capability']}, FP8={self.hw['fp8_capable'] and self.hw['torchao_available']}, "
            f"C++20={self.hw['native_cpp_available']})"
        )

    def _create_synthetic_smoke_shards(self, target_dir: Path) -> dict[str, Any]:
        target_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)
        vocab = 1024
        train_path = target_dir / "fineweb_train_000001.bin"
        val_path = target_dir / "fineweb_val_000000.bin"
        if not train_path.exists():
            write_shard(train_path, rng.integers(0, vocab, size=65_536, dtype=np.uint16))
        if not val_path.exists():
            write_shard(val_path, rng.integers(0, vocab, size=32_768, dtype=np.uint16))
        manifest = {
            "source": "synthetic_smoke",
            "created_utc": _utc_now(),
            "shards": [
                {"file": val_path.name, **audit_shard_tokens(load_shard_tokens(val_path), vocab_size=vocab)},
                {"file": train_path.name, **audit_shard_tokens(load_shard_tokens(train_path), vocab_size=vocab)},
            ],
        }
        _atomic_write_json(target_dir / "manifest.json", manifest)
        return manifest

    def _stage_ingest(self) -> None:
        if self.cfg.skip_ingest:
            self._mark_stage("ingest", "done", {"skipped": True})
            return

        if self.cfg.mode == "smoke-test":
            # Isolate synthetic smoke shards under work_dir so real FineWeb10B data is never touched
            smoke_dir = self.work_dir / "smoke_shards"
            self.drive_data_dir = smoke_dir
            self.active_data_dir = smoke_dir
            manifest = self._create_synthetic_smoke_shards(smoke_dir)
            self._mark_stage("ingest", "done", {"synthetic": True, "n_shards": len(manifest["shards"])})
            return

        n_shards = self.cfg.required_shards()
        self.drive_data_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.drive_data_dir / "manifest.json"

        # Fast-skip if all required files already exist and are verified in manifest.json (e.g. from Notebook 01)
        expected_files = ["fineweb_val_000000.bin"] + [
            f"fineweb_train_{idx:06d}.bin" for idx in range(1, n_shards + 1)
        ]
        missing = [f for f in expected_files if not (self.drive_data_dir / f).exists()]
        if not missing and manifest_path.exists():
            try:
                existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                audited_files = {
                    entry.get("file")
                    for entry in existing_manifest.get("shards", [])
                    if int(entry.get("oob_count", 0)) == 0
                }
                if int(existing_manifest.get("total_oob", 1)) == 0 and set(expected_files).issubset(audited_files):
                    self._mark_stage(
                        "ingest",
                        "done",
                        {
                            "num_shards": len(expected_files),
                            "total_tokens": existing_manifest.get("total_tokens"),
                            "reused_manifest": True,
                        },
                    )
                    print(
                        f"[autopilot] Reusing pre-audited Drive manifest for {len(expected_files)} shards "
                        f"in {self.drive_data_dir} (0 OOB, skipped re-download/audit)."
                    )
                    return
            except Exception:
                pass

        # Check free disk space (~200 MB per shard)
        needed_gb = len(missing) * 0.21
        free_gb = shutil.disk_usage(self.drive_data_dir).free / (1024**3)
        if missing and free_gb < needed_gb + 0.5:
            raise RuntimeError(
                f"Insufficient free space in {self.drive_data_dir}: "
                f"need ~{needed_gb:.1f} GB for {len(missing)} missing shards, only {free_gb:.1f} GB free."
            )

        if missing:
            self._notify(
                "Stage 1/5: Data Ingest",
                f"Downloading {len(missing)}/{len(expected_files)} shards from `{self.cfg.repo_id}` to `{self.drive_data_dir}`.",
            )
            last_err: Exception | None = None
            for attempt in range(1, 4):
                try:
                    download_fineweb_shards(
                        out_dir=self.drive_data_dir,
                        num_train_shards=n_shards,
                        repo_id=self.cfg.repo_id,
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    wait_s = 5 * attempt
                    print(f"[autopilot][warn] Download attempt {attempt}/3 failed ({exc}); retrying in {wait_s}s...")
                    time.sleep(wait_s)
            if last_err is not None:
                raise last_err

        # Audit shards with C++20 + OpenMP
        audit_entries: list[dict[str, Any]] = []
        total_tokens = 0
        total_oob = 0
        for fname in expected_files:
            fpath = self.drive_data_dir / fname
            mm = load_shard_tokens(fpath)
            if self.cfg.audit_shards:
                rep = audit_shard_tokens(mm, vocab_size=50304, eot_token=50256)
            else:
                rep = {"num_tokens": int(mm.size), "oob_count": 0, "backend": "header_only"}
            total_tokens += int(rep["num_tokens"])
            total_oob += int(rep.get("oob_count", 0))
            audit_entries.append({"file": fname, **rep})

        if total_oob > 0:
            raise RuntimeError(f"Shard integrity audit failed: {total_oob} out-of-bounds token IDs found.")

        manifest = {
            "repo_id": self.cfg.repo_id,
            "created_utc": _utc_now(),
            "num_shards": len(audit_entries),
            "total_tokens": total_tokens,
            "total_oob": total_oob,
            "shards": audit_entries,
        }
        _atomic_write_json(manifest_path, manifest)
        self._mark_stage(
            "ingest",
            "done",
            {"num_shards": len(audit_entries), "total_tokens": total_tokens},
        )
        print(f"[autopilot] Verified {len(audit_entries)} shards ({total_tokens/1e9:.2f}B tokens, 0 OOB).")

    def _stage_local_ssd(self) -> None:
        if self.active_data_dir.resolve() == self.drive_data_dir.resolve():
            self._mark_stage("stage_ssd", "done", {"staged": False, "path": str(self.active_data_dir)})
            return

        self.active_data_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.mode == "smoke-test":
            src_files = sorted(self.drive_data_dir.glob("fineweb_*.bin"))
        else:
            n_shards = self.cfg.required_shards()
            needed = ["fineweb_val_000000.bin"] + [
                f"fineweb_train_{idx:06d}.bin" for idx in range(1, n_shards + 1)
            ]
            src_files = [self.drive_data_dir / f for f in needed if (self.drive_data_dir / f).exists()]
            if not src_files:
                src_files = sorted(self.drive_data_dir.glob("fineweb_*.bin"))
        to_copy = [
            src
            for src in src_files
            if not (self.active_data_dir / src.name).exists()
            or (self.active_data_dir / src.name).stat().st_size != src.stat().st_size
        ]

        if to_copy:
            print(f"[autopilot] Staging {len(to_copy)} shard(s) from Drive -> local NVMe ({self.active_data_dir})...")
            t0 = time.perf_counter()

            def _copy_one(src: Path) -> str:
                dst = self.active_data_dir / src.name
                tmp = dst.with_suffix(".bin.tmp")
                shutil.copy2(src, tmp)
                tmp.replace(dst)
                return src.name

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(_copy_one, to_copy))
            dt = time.perf_counter() - t0
            print(f"[autopilot] Staged {len(to_copy)} shards in {dt:.1f}s.")

        self._mark_stage(
            "stage_ssd",
            "done",
            {"staged": True, "count": len(src_files), "path": str(self.active_data_dir)},
        )

    # ------------------------------------------------------------------
    # Stage 2: OOM-safe, crash-resumable training
    # ------------------------------------------------------------------
    def _train_preset(self, preset_name: str, total_tokens: int | None = None, data_source: str | None = None) -> dict[str, Any]:
        stage_key = f"train:{preset_name}"
        cfg = get_preset(preset_name)
        cfg.data_dir = str(self.active_data_dir)
        cfg.out_dir = str(self.runs_dir / cfg.run_name)
        if data_source is not None:
            cfg.data_source = data_source
            if data_source == "fineweb_shards" and cfg.model.tokenizer_name != "gpt2":
                # Pre-tokenized fineweb10B shards use GPT-2 token IDs (0..50256)
                cfg.model.tokenizer_name = "gpt2"
                cfg.model.vocab_size = padded_vocab_for_tokenizer("gpt2")
        if total_tokens is not None:
            cfg.total_tokens = total_tokens

        cfg = auto_tune_train_config(
            cfg,
            self.hw,
            enable_fp8=self.cfg.enable_fp8,
            disable_compile=self.cfg.disable_compile,
        )

        # If already marked done and checkpoint exists, skip immediately
        best_ckpt = Path(cfg.out_dir) / "best.pt"
        latest_ckpt = Path(cfg.out_dir) / "latest.pt"
        if self._stage_done(stage_key) and (best_ckpt.exists() or latest_ckpt.exists()):
            print(f"[autopilot] Skipping completed training stage `{preset_name}`.")
            return self.state["results"].get(stage_key, {})

        self._notify(
            f"Training `{preset_name}`",
            f"tokens={cfg.total_tokens:,} | mbs={cfg.micro_batch_size}x{cfg.grad_accum_steps} | "
            f"dtype={cfg.dtype} | fp8={cfg.use_fp8} | ckpt_grad={cfg.model.gradient_checkpointing}",
        )

        # Automatic OOM backoff retry loop (halves micro_batch_size, doubles grad_accum_steps)
        for attempt in range(4):
            try:
                trainer = Trainer(cfg)
                summary = trainer.train(max_steps=self.cfg.max_steps_override)
                out = {
                    "preset": preset_name,
                    "run_name": cfg.run_name,
                    "out_dir": cfg.out_dir,
                    "checkpoint": str(best_ckpt if best_ckpt.exists() else latest_ckpt),
                    **summary,
                }
                self.state.setdefault("results", {})[stage_key] = out
                self._mark_stage(stage_key, "done", {"best_val_loss": out["best_val_loss"], "step": out["final_step"]})
                self._notify(
                    f"Completed `{preset_name}`",
                    f"step={out['final_step']} | best_val_loss={out['best_val_loss']:.4f}",
                )
                return out
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if cfg.micro_batch_size <= 1 and cfg.model.gradient_checkpointing and not cfg.use_compile:
                    raise
                if not cfg.model.gradient_checkpointing:
                    print(
                        f"[autopilot][warn] CUDA OOM on `{preset_name}` (attempt {attempt + 1}); "
                        f"enabling gradient checkpointing while keeping mbs={cfg.micro_batch_size} & torch.compile=True"
                    )
                    cfg.model.gradient_checkpointing = True
                elif cfg.micro_batch_size > 1:
                    new_mbs = max(1, cfg.micro_batch_size // 2)
                    print(
                        f"[autopilot][warn] CUDA OOM on `{preset_name}` (attempt {attempt + 1}); "
                        f"halving micro_batch_size {cfg.micro_batch_size} -> {new_mbs} (keeping torch.compile=True)"
                    )
                    cfg.micro_batch_size = new_mbs
                    cfg.grad_accum_steps *= 2
                else:
                    print(
                        f"[autopilot][warn] CUDA OOM on `{preset_name}` at mbs=1; disabling torch.compile as last resort"
                    )
                    cfg.use_compile = False
        raise RuntimeError(f"Failed to train `{preset_name}` after OOM retries.")

    # ------------------------------------------------------------------
    # Stage 3: Full evaluation, Tuned Lens, and C++20 Paired Bootstrap
    # ------------------------------------------------------------------
    @staticmethod
    def _retokenize_batches(
        raw_texts: list[str],
        tokenizer_name: str,
        batch_size: int,
        seq_len: int,
        max_batches: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        tok = get_tokenizer(tokenizer_name)
        buf: list[int] = []
        span = batch_size * seq_len + 1
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for t in raw_texts:
            buf.append(tok.eot_id)
            buf.extend(tok.encode(t))
            while len(buf) >= span and len(out) < max_batches:
                chunk = np.asarray(buf[:span], dtype=np.int64)
                del buf[: batch_size * seq_len]
                out.append(
                    (
                        torch.from_numpy(chunk[:-1]).view(batch_size, seq_len),
                        torch.from_numpy(chunk[1:]).view(batch_size, seq_len),
                    )
                )
            if len(out) >= max_batches:
                break
        return out

    @torch.no_grad()
    def _eval_run(
        self,
        preset_name: str,
        ckpt_path: str,
        shared_val_batches: list[tuple[torch.Tensor, torch.Tensor]],
        raw_bpb_texts: list[str],
        device: torch.device,
    ) -> dict[str, Any]:
        stage_key = f"eval:{preset_name}"
        eval_json = self.eval_dir / f"{preset_name}_eval.json"
        if self._stage_done(stage_key) and eval_json.exists():
            print(f"[autopilot] Skipping completed eval stage `{preset_name}`.")
            return json.loads(eval_json.read_text(encoding="utf-8"))

        model, _ = load_checkpoint(ckpt_path, device=device)
        model.eval()
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (device.type == "cuda" and self.hw.get("bf16_supported"))
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )

        # Pick matching-tokenizer batches (re-tokenizes held-out UTF-8 text cleanly if non-GPT-2)
        if model.cfg.tokenizer_name == "gpt2" or model.cfg.vocab_size < 32000:
            eval_batches = shared_val_batches
        else:
            eval_bsz = shared_val_batches[0][0].shape[0]
            eval_seq = min(model.cfg.max_seq_len, shared_val_batches[0][0].shape[1])
            eval_batches = self._retokenize_batches(
                raw_bpb_texts,
                model.cfg.tokenizer_name,
                batch_size=eval_bsz,
                seq_len=eval_seq,
                max_batches=len(shared_val_batches),
            )

        # 1. Exact per-sequence validation cross-entropy (for paired moving-block bootstrap)
        seq_losses: list[float] = []
        for x_cpu, y_cpu in eval_batches:
            x = x_cpu.to(device, non_blocking=True)
            y = y_cpu.to(device, non_blocking=True)
            with amp_ctx:
                logits = model(x, return_logits=True)["logits"]
            tok_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="none",
            ).view(x.size(0), x.size(1))
            seq_losses.extend(tok_loss.mean(dim=-1).cpu().tolist())

        val_loss = float(np.mean(seq_losses)) if seq_losses else float("nan")
        report: dict[str, Any] = {
            "preset": preset_name,
            "tokenizer": model.cfg.tokenizer_name,
            "checkpoint": ckpt_path,
            "param_summary": model.param_summary(),
            "val_loss": val_loss,
            "val_ppl": math.exp(min(20.0, val_loss)) if math.isfinite(val_loss) else float("nan"),
            "seq_losses": seq_losses,
        }

        # 1b. Exact tokenizer-agnostic UTF-8 Bits-Per-Byte (BPB) on shared raw text
        if raw_bpb_texts and model.cfg.vocab_size >= 32000:
            try:
                tok = get_tokenizer(model.cfg.tokenizer_name)
                report["bpb"] = evaluate_bpb(model, raw_bpb_texts, encode_fn=tok.encode, device=device)
            except Exception as exc:
                print(f"[autopilot][warn] BPB eval failed for `{preset_name}` ({exc})")

        # 2. Zero-retraining test-time compute extrapolation (K=1..5) for looped models
        if model.cfg.n_core_layers > 0 and self.cfg.extrapolate_passes and eval_batches:
            extrap: dict[str, float] = {}
            probe_batches = eval_batches[: max(1, min(8, len(eval_batches)))]
            for k in self.cfg.extrapolate_passes:
                p_losses = []
                for x_cpu, y_cpu in probe_batches:
                    x = x_cpu.to(device, non_blocking=True)
                    y = y_cpu.to(device, non_blocking=True)
                    with amp_ctx:
                        out = model(x, targets=y, num_passes_override=int(k))
                    p_losses.append(float(out["loss"].item()))
                extrap[str(k)] = float(np.mean(p_losses))
            report["loop_extrapolation"] = extrap

        # 3. 2/4/8-hop pointer chasing reasoning probe
        if self.cfg.run_multihop:
            mh: dict[str, float] = {}
            gen = torch.Generator().manual_seed(1234)
            max_nodes = min(24, max(6, (model.cfg.max_seq_len - 4) // 4))
            for hops in (2, 4, 8):
                if hops >= max_nodes:
                    continue
                x, y, ans_pos = generate_multihop_batch(
                    batch_size=32,
                    cfg=MultiHopConfig(num_nodes=max_nodes, hops=hops),
                    generator=gen,
                    device=device,
                )
                with amp_ctx:
                    logits = model(x, return_logits=True)["logits"]
                preds = logits[torch.arange(x.size(0), device=device), ans_pos].argmax(dim=-1)
                gold = y[torch.arange(x.size(0), device=device), ans_pos]
                mh[f"{hops}_hop_acc"] = float((preds == gold).float().mean().item())
            report["multihop"] = mh

        # 4. Zero-shot Cloze-Formulation benchmarks + centered CORE score (skip synthetic tiny vocab)
        if self.cfg.run_zeroshot and model.cfg.vocab_size >= 32000:
            try:
                report["zeroshot"] = run_zeroshot_suite(
                    model,
                    tasks=self.cfg.zeroshot_tasks,
                    max_examples=self.cfg.zeroshot_limit,
                    device=device,
                )
            except Exception as exc:
                print(f"[autopilot][warn] Zero-shot eval skipped for `{preset_name}` ({exc})")
                report["zeroshot_error"] = str(exc)

        # 5. Quick qualitative generation sample (for real vocab models)
        if model.cfg.vocab_size >= 32000:
            try:
                tok = get_tokenizer(model.cfg.tokenizer_name)
                prompt = "The Birkhoff polytope is the set of doubly stochastic matrices, which in deep learning"
                prompt_ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
                gen_ids = model.generate(prompt_ids, max_new_tokens=64, temperature=0.7, top_k=40)
                report["sample_generation"] = tok.decode(gen_ids[0].tolist())
            except Exception as exc:
                report["sample_generation_error"] = str(exc)

        _atomic_write_json(eval_json, report)
        self.state.setdefault("results", {})[stage_key] = {
            k: v for k, v in report.items() if k != "seq_losses"
        }
        self._mark_stage(stage_key, "done", {"val_loss": val_loss})

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return report

    def _run_tuned_lens_for(
        self,
        preset_name: str,
        ckpt_path: str,
        raw_bpb_texts: list[str],
        device: torch.device,
    ) -> dict[str, Any] | None:
        if not self.cfg.run_tuned_lens:
            return None
        stage_key = f"lens:{preset_name}"
        out_json = self.eval_dir / f"{preset_name}_tuned_lens.json"
        if self._stage_done(stage_key) and out_json.exists():
            return json.loads(out_json.read_text(encoding="utf-8"))

        model, _ = load_checkpoint(ckpt_path, device=device)
        seq_len = min(512, model.cfg.max_seq_len)
        bsz = 4 if device.type == "cpu" else 8
        if model.cfg.tokenizer_name == "gpt2" or model.cfg.vocab_size < 32000:
            loader: Any = ShardDataLoader(
                str(self.active_data_dir / "fineweb_val_*.bin"),
                batch_size=bsz,
                seq_len=seq_len,
            )
        else:
            batches = self._retokenize_batches(
                raw_bpb_texts,
                model.cfg.tokenizer_name,
                batch_size=bsz,
                seq_len=seq_len,
                max_batches=max(16, self.cfg.tuned_lens_steps),
            )
            if not batches:
                del model
                return None

            class _MemBatchLoader:
                def __init__(self, items):
                    self._items = items
                    self._idx = 0

                def next_batch(self, dev):
                    x, y = self._items[self._idx % len(self._items)]
                    self._idx += 1
                    return x.to(dev), y.to(dev)

            loader = _MemBatchLoader(batches)

        lens = fit_tuned_lens(model, loader, steps=self.cfg.tuned_lens_steps, device=device)
        metrics = evaluate_tuned_lens(
            model,
            lens,
            loader,
            batches=max(2, min(8, self.cfg.eval_batches)),
            device=device,
        )
        _atomic_write_json(out_json, metrics)
        self.state.setdefault("results", {})[stage_key] = metrics
        self._mark_stage(stage_key, "done", {"n_visits": metrics["n_visits"]})
        del model, lens
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return metrics

    def _run_paired_bootstrap(self, eval_reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Compute C++20 paired moving-block bootstrap comparing candidate vs every other run."""
        candidate_key = (
            "ablation-full"
            if "ablation-full" in eval_reports
            else (next(iter(eval_reports)) if eval_reports else None)
        )
        if candidate_key is None or len(eval_reports) < 2:
            return {}
        cand_losses = np.asarray(eval_reports[candidate_key].get("seq_losses", []), dtype=np.float64)
        if cand_losses.size < 4:
            return {}

        comparisons: dict[str, Any] = {}
        for other_key, rep in eval_reports.items():
            if other_key == candidate_key:
                continue
            other_losses = np.asarray(rep.get("seq_losses", []), dtype=np.float64)
            n = min(cand_losses.size, other_losses.size)
            if n < 4:
                continue
            diffs = cand_losses[:n] - other_losses[:n]
            comparisons[f"{candidate_key}_vs_{other_key}"] = paired_block_bootstrap(
                diffs,
                block_len=min(32, max(2, n // 4)),
                n_replicates=self.cfg.bootstrap_replicates,
                seed=42,
            )
        _atomic_write_json(self.eval_dir / "paired_bootstrap.json", comparisons)
        self._mark_stage("bootstrap", "done", {"pairs": len(comparisons)})
        return comparisons

    # ------------------------------------------------------------------
    # Stage 4: Figures, Markdown Report, and Optional HF Hub Publish
    # ------------------------------------------------------------------
    def _generate_plots(self, eval_reports: dict[str, dict[str, Any]], lens_json: Path | None) -> list[str]:
        saved: list[str] = []
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            print(f"[autopilot][warn] matplotlib unavailable ({exc}); skipping plots.")
            return saved

        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # 1. Iso-FLOPs Pareto curve across runs
        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
        plotted = 0
        for run_dir in sorted(self.runs_dir.iterdir()) if self.runs_dir.exists() else []:
            mf = run_dir / "metrics.jsonl"
            if not mf.exists():
                continue
            flops, vals = [], []
            for line in mf.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if "val_loss" in rec and "cum_flops" in rec:
                    flops.append(rec["cum_flops"] / 1e18)
                    vals.append(rec["val_loss"])
            if flops:
                ax.plot(flops, vals, marker="o", markersize=3, linewidth=2.0, label=run_dir.name)
                plotted += 1
        if plotted > 0:
            ax.set_xlabel("Cumulative Active Training FLOPs (×10¹⁸)")
            ax.set_ylabel("Validation Cross-Entropy Loss")
            ax.set_title("Iso-FLOPs Ablation Ladder — Birkhoff-Loop")
            ax.grid(True, alpha=0.25)
            ax.legend(frameon=False, fontsize=8.5)
            fig.tight_layout()
            out_p = self.plots_dir / "pareto_iso_flops.png"
            fig.savefig(out_p)
            saved.append(str(out_p))
        plt.close(fig)

        # 2. Loop Extrapolation curve (K = 1..5)
        extrap_runs = {k: v["loop_extrapolation"] for k, v in eval_reports.items() if "loop_extrapolation" in v}
        if extrap_runs:
            fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=160)
            for name, ex in extrap_runs.items():
                ks = sorted(int(k) for k in ex)
                ys = [ex[str(k)] for k in ks]
                ax.plot(ks, ys, marker="o", linewidth=2.0, label=name)
            ax.set_xlabel("Test-Time Core Loop Passes (K)")
            ax.set_ylabel("Validation Loss")
            ax.set_title("Zero-Retraining Test-Time Compute Extrapolation")
            ax.set_xticks(sorted({int(k) for ex in extrap_runs.values() for k in ex}))
            ax.grid(True, alpha=0.25)
            ax.legend(frameon=False, fontsize=8.5)
            fig.tight_layout()
            out_p = self.plots_dir / "loop_extrapolation.png"
            fig.savefig(out_p)
            saved.append(str(out_p))
            plt.close(fig)

        # 3. 32-Visit Tuned Lens
        if lens_json is not None and lens_json.exists():
            data = json.loads(lens_json.read_text(encoding="utf-8"))
            visits = list(range(1, data["n_visits"] + 1))
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
            ax1.plot(visits, data["kl_to_final"], marker="o", linewidth=2.0)
            ax1.set_xlabel("Logical Visit")
            ax1.set_ylabel("KL(p_final || p_visit)")
            ax1.set_title("Tuned Lens — Convergence Across Visits")
            ax1.grid(True, alpha=0.25)

            ax2.plot(visits, [a * 100.0 for a in data["top1_agreement"]], marker="s", linewidth=2.0)
            ax2.set_xlabel("Logical Visit")
            ax2.set_ylabel("Top-1 Agreement (%)")
            ax2.set_title("Tuned Lens — Per-Visit Prediction Agreement")
            ax2.grid(True, alpha=0.25)
            fig.tight_layout()
            out_p = self.plots_dir / "tuned_lens_visits.png"
            fig.savefig(out_p)
            saved.append(str(out_p))
            plt.close(fig)

        self._mark_stage("plots", "done", {"files": saved})
        return saved

    def _write_markdown_report(
        self,
        train_summaries: dict[str, Any],
        eval_reports: dict[str, dict[str, Any]],
        bootstrap: dict[str, Any],
        plots: list[str],
        olmicro_ref: dict[str, Any] | None = None,
    ) -> None:
        lines = [
            "# Birkhoff-Loop Autopilot Results Report",
            "",
            f"- **Generated (UTC):** `{_utc_now()}`",
            f"- **Pipeline Mode:** `{self.cfg.mode}`",
            f"- **Hardware:** `{self.hw.get('gpu_name')}` ({self.hw.get('vram_gb')} GB VRAM, CC `{self.hw.get('compute_capability')}`, C++20 native=`{self.hw.get('native_cpp_available')}`)",
            "",
            "## 1. Training & Validation Summary",
            "",
            "| Preset | Tokenizer | Phys→Log | Total Params | Eff. Active | Best Val Loss | Eval Val Loss | UTF-8 BPB | Eval PPL |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for preset, ts in train_summaries.items():
            ps = ts.get("param_summary", {})
            er = eval_reports.get(preset, {})
            ev_loss = er.get("val_loss")
            ev_ppl = er.get("val_ppl")
            bpb_v = er.get("bpb", {}).get("bpb") if isinstance(er.get("bpb"), dict) else None
            ev_loss_s = f"{ev_loss:.4f}" if isinstance(ev_loss, (int, float)) and math.isfinite(ev_loss) else "—"
            ev_ppl_s = f"{ev_ppl:.2f}" if isinstance(ev_ppl, (int, float)) and math.isfinite(ev_ppl) else "—"
            bpb_s = f"{bpb_v:.4f}" if isinstance(bpb_v, (int, float)) and math.isfinite(bpb_v) else "—"
            tok_label = str(er.get("tokenizer", "gpt2")).split("/")[-1]
            lines.append(
                f"| `{preset}` | `{tok_label}` | {ps.get('physical_layers', '—')}→{ps.get('logical_layers', '—')} | "
                f"{ps.get('total_params', 0)/1e6:.1f}M | {ps.get('effective_active_params_looped', 0)/1e6:.1f}M | "
                f"{ts.get('best_val_loss', float('nan')):.4f} | {ev_loss_s} | {bpb_s} | {ev_ppl_s} |"
            )

        if olmicro_ref is not None:
            obpb = olmicro_ref.get("bpb", {}).get("bpb") if isinstance(olmicro_ref.get("bpb"), dict) else None
            obpb_s = f"{obpb:.4f}" if isinstance(obpb, (int, float)) and math.isfinite(obpb) else "—"
            lines.append(
                f"| `ref:{olmicro_ref.get('repo_id')}@{olmicro_ref.get('revision')}` | `dolma2` | 10→10 (4:1 GDN) | "
                f"{olmicro_ref.get('n_params', 0)/1e6:.1f}M | {olmicro_ref.get('n_params', 0)/1e6:.1f}M | — | — | {obpb_s} | — |"
            )

        if bootstrap:
            lines += [
                "",
                "## 2. Paired Moving-Block Bootstrap Significance (Candidate − Baseline)",
                "",
                "| Comparison | Mean Δ Loss | 95% CI | One-Sided p-value |",
                "| :--- | :---: | :---: | :---: |",
            ]
            for pair, stat in bootstrap.items():
                lines.append(
                    f"| `{pair}` | {stat['mean_delta']:+.4f} | "
                    f"[{stat['ci95_low']:+.4f}, {stat['ci95_high']:+.4f}] | {stat['p_value_one_sided']:.4g} |"
                )

        extrap_rows = [(k, v["loop_extrapolation"]) for k, v in eval_reports.items() if "loop_extrapolation" in v]
        if extrap_rows:
            ks = sorted({int(k) for _, ex in extrap_rows for k in ex})
            header = "| Preset | " + " | ".join(f"K={k}" for k in ks) + " |"
            sep = "| :--- | " + " | ".join(":---:" for _ in ks) + " |"
            lines += ["", "## 3. Zero-Retraining Test-Time Loop Extrapolation", "", header, sep]
            for name, ex in extrap_rows:
                vals = " | ".join(f"{ex.get(str(k), float('nan')):.4f}" for k in ks)
                lines.append(f"| `{name}` | {vals} |")

        zs_rows: list[tuple[str, dict[str, Any]]] = [
            (k, v["zeroshot"]) for k, v in eval_reports.items() if "zeroshot" in v
        ]
        if olmicro_ref is not None and "zeroshot" in olmicro_ref:
            zs_rows.append(
                (f"ref:{olmicro_ref.get('repo_id')}@{olmicro_ref.get('revision')}", olmicro_ref["zeroshot"])
            )
        if zs_rows:
            lines += [
                "",
                "## 4. Zero-Shot Cloze-Formulation Benchmarks (`acc_norm`) & Centered CORE",
                "",
                "| Model | HellaSwag | PIQA | ARC-Easy | ARC-Chal | WinoGrande | MMLU-CF | CORE (Centered) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for name, zs in zs_rows:
                def _fmt(task: str, _zs: dict[str, Any] = zs) -> str:
                    if task in _zs and isinstance(_zs[task], dict):
                        return f"{_zs[task]['acc_norm'] * 100:.2f}%"
                    return "—"

                core_v = zs.get("core_centered")
                core_s = f"{core_v:+.4f}" if isinstance(core_v, (int, float)) else "—"
                lines.append(
                    f"| `{name}` | {_fmt('hellaswag')} | {_fmt('piqa')} | {_fmt('arc_easy')} | "
                    f"{_fmt('arc_challenge')} | {_fmt('winogrande')} | {_fmt('mmlu_cloze')} | **{core_s}** |"
                )

        if plots:
            lines += ["", "## 5. Generated Figures", ""]
            for p in plots:
                lines.append(f"- `{Path(p).name}`")

        _atomic_write_text(self.report_path, "\n".join(lines) + "\n")
        self._mark_stage("report", "done", {"path": str(self.report_path)})

    def _publish_to_hf(self) -> None:
        if not self.cfg.hf_repo_id:
            return
        token = self.cfg.hf_token or os.environ.get("HF_TOKEN")
        if not token:
            print("[autopilot][warn] hf_repo_id set but no HF_TOKEN found; skipping Hugging Face upload.")
            return
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
            api.create_repo(repo_id=self.cfg.hf_repo_id, repo_type="model", exist_ok=True)
            for fname in ("RESULTS_REPORT.md", "pipeline_summary.json", "hardware_profile.json"):
                fp = self.work_dir / fname
                if fp.exists():
                    api.upload_file(path_or_fileobj=str(fp), path_in_repo=fname, repo_id=self.cfg.hf_repo_id)
            if self.plots_dir.exists():
                api.upload_folder(
                    folder_path=str(self.plots_dir),
                    path_in_repo="plots",
                    repo_id=self.cfg.hf_repo_id,
                )
            self._mark_stage("publish_hf", "done", {"repo_id": self.cfg.hf_repo_id})
            print(f"[autopilot] Published report & plots to https://huggingface.co/{self.cfg.hf_repo_id}")
        except Exception as exc:
            print(f"[autopilot][warn] HF upload failed: {exc}")

    # ------------------------------------------------------------------
    # Master run entrypoint
    # ------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        t_start = time.perf_counter()
        try:
            self._stage_hardware_and_native()
            self._stage_ingest()
            self._stage_local_ssd()

            train_summaries: dict[str, Any] = {}
            if self.cfg.mode == "smoke-test":
                train_summaries["debug-tiny"] = self._train_preset("debug-tiny")
            elif self.cfg.mode in ("ablation-ladder", "full-e2e"):
                for preset in self.cfg.ablation_presets:
                    tok = self.cfg.ablation_tokens * (2 if preset == "baseline-dense-16l" else 1)
                    train_summaries[preset] = self._train_preset(preset, total_tokens=tok, data_source="fineweb_shards")

            if self.cfg.mode in ("scale-1.2b", "full-e2e"):
                train_summaries["scale-1.2b-moe"] = self._train_preset(
                    "scale-1.2b-moe",
                    total_tokens=self.cfg.hero_tokens,
                    data_source=self.cfg.hero_data_source,
                )
            elif self.cfg.mode == "scale-2.0b":
                train_summaries["scale-2.0b-moe"] = self._train_preset(
                    "scale-2.0b-moe",
                    total_tokens=self.cfg.hero_tokens,
                    data_source=self.cfg.hero_data_source,
                )

            # Build shared validation batches once (on CPU) + raw UTF-8 texts for cross-tokenizer BPB
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            val_pattern = str(self.active_data_dir / "fineweb_val_*.bin")
            first_preset = next(iter(train_summaries))
            sample_cfg = get_preset(first_preset)
            eval_seq_len = min(1024, sample_cfg.seq_len)
            eval_bsz = 4 if device.type == "cpu" else 8
            val_loader = ShardDataLoader(val_pattern, batch_size=eval_bsz, seq_len=eval_seq_len)
            shared_val_batches = [val_loader.next_batch("cpu") for _ in range(self.cfg.eval_batches)]

            raw_bpb_texts: list[str] = []
            if self.cfg.mode != "smoke-test":
                try:
                    gpt2_tok = get_tokenizer("gpt2")
                    for x_cpu, _ in shared_val_batches[: max(1, min(8, len(shared_val_batches)))]:
                        for row in x_cpu.tolist():
                            raw_bpb_texts.append(gpt2_tok.decode(row))
                except Exception:
                    raw_bpb_texts = []

            eval_reports: dict[str, dict[str, Any]] = {}
            for preset, ts in train_summaries.items():
                eval_reports[preset] = self._eval_run(
                    preset, ts["checkpoint"], shared_val_batches, raw_bpb_texts, device
                )

            # Optional external iso-token Ai2 Olmicro-275M@2.62B comparator on identical BPB & CF tasks
            olmicro_ref: dict[str, Any] | None = None
            if self.cfg.compare_olmicro and self.cfg.mode != "smoke-test":
                ref_json = self.eval_dir / "olmicro_ref_eval.json"
                if self._stage_done("eval:olmicro_ref") and ref_json.exists():
                    olmicro_ref = json.loads(ref_json.read_text(encoding="utf-8"))
                else:
                    try:
                        print(
                            f"[autopilot] Evaluating external reference {self.cfg.olmicro_repo}@{self.cfg.olmicro_revision}..."
                        )
                        olmicro_ref = evaluate_hf_reference(
                            repo_id=self.cfg.olmicro_repo,
                            revision=self.cfg.olmicro_revision,
                            raw_bpb_texts=raw_bpb_texts,
                            tasks=self.cfg.zeroshot_tasks if self.cfg.run_zeroshot else (),
                            max_examples=self.cfg.zeroshot_limit,
                            device=device,
                        )
                        _atomic_write_json(ref_json, olmicro_ref)
                        self._mark_stage("eval:olmicro_ref", "done", {"repo": self.cfg.olmicro_repo})
                    except Exception as exc:
                        print(f"[autopilot][warn] Olmicro external comparison skipped ({exc})")

            # Run Tuned Lens on the primary looped model
            lens_target = (
                "scale-1.2b-moe"
                if "scale-1.2b-moe" in train_summaries
                else (
                    "scale-2.0b-moe"
                    if "scale-2.0b-moe" in train_summaries
                    else ("ablation-full" if "ablation-full" in train_summaries else first_preset)
                )
            )
            lens_metrics = self._run_tuned_lens_for(
                lens_target, train_summaries[lens_target]["checkpoint"], raw_bpb_texts, device
            )
            lens_json = self.eval_dir / f"{lens_target}_tuned_lens.json" if lens_metrics is not None else None

            bootstrap = self._run_paired_bootstrap(eval_reports)
            plots = self._generate_plots(eval_reports, lens_json)
            self._write_markdown_report(train_summaries, eval_reports, bootstrap, plots, olmicro_ref=olmicro_ref)
            self._publish_to_hf()

            elapsed_s = round(time.perf_counter() - t_start, 2)
            summary = {
                "status": "completed",
                "mode": self.cfg.mode,
                "elapsed_seconds": elapsed_s,
                "hardware": self.hw,
                "config": asdict(self.cfg),
                "train_summaries": train_summaries,
                "eval_reports": {
                    k: {ek: ev for ek, ev in v.items() if ek != "seq_losses"}
                    for k, v in eval_reports.items()
                },
                "olmicro_ref": olmicro_ref,
                "paired_bootstrap": bootstrap,
                "plots": plots,
                "report_path": str(self.report_path),
            }
            _atomic_write_json(self.summary_path, summary)
            self._notify(
                "Autopilot Finished",
                f"Mode `{self.cfg.mode}` completed in {elapsed_s/60:.1f} min. Report: `{self.report_path}`",
            )
            return summary
        except Exception as exc:
            tb = traceback.format_exc()
            self._notify("Autopilot Error", f"{type(exc).__name__}: {exc}")
            _atomic_write_text(self.work_dir / "last_error.log", tb)
            raise
