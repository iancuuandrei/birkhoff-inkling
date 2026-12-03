"""Colab-resumable single-GPU WSD trainer with Polar Express Muon, QK-Clip, FP8, & telemetry."""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..config import ModelConfig, TrainConfig
from ..data.curated_mix import WSD_MIX_PRESETS, CuratedWSDMixLoader
from ..data.fineweb_shards import ShardDataLoader
from ..data.streaming_edu import StreamingFineWebEduLoader
from ..model.birkhoff_loop import BirkhoffLoopLM
from ..optim.polar_muon import apply_qk_clip, build_optimizers
from ..optim.schedule import WSDSchedule


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    return torch.float32


def _maybe_enable_fp8(model: nn.Module, enabled: bool) -> bool:
    """Optionally apply torchao float8 dynamic linear conversion (H100 / RTX PRO 6000)."""
    if not enabled:
        return False
    try:
        from torchao.float8 import convert_to_float8_training

        def _filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            # Keep sensitive projections and T-1 sliced heads/gates (B*(T-1) not div by 16) in BF16
            if any(
                tag in fqn
                for tag in ("lm_head", "mtp_head", "smear_gate", "exit_gate", "mhc_", "router")
            ):
                return False
            return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)

        convert_to_float8_training(model, module_filter_fn=_filter)
        return True
    except Exception as exc:
        print(f"[warn] torchao FP8 unavailable ({exc}); falling back to bf16.")
        return False


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[BirkhoffLoopLM, dict[str, Any]]:
    """Load a saved Birkhoff-Loop checkpoint cleanly."""
    payload = torch.load(path, map_location=device, weights_only=False)
    mcfg = ModelConfig.from_dict(payload["model_config"])
    model = BirkhoffLoopLM(mcfg, build_canonical_vocab=False).to(device)
    state = payload["model_state"]
    # Strip torch.compile `_orig_mod.` prefix if present
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(cleaned)
    return model, payload


class Trainer:
    """Single-GPU trainer engineered for zero-loss Colab sessions & iso-FLOPs ablations."""

    def __init__(
        self,
        cfg: TrainConfig,
        train_loader: Any | None = None,
        val_loader: Any | None = None,
        device: str | torch.device | None = None,
        build_canonical_vocab: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.amp_dtype = _resolve_dtype(cfg.dtype, self.device)
        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "metrics.jsonl"

        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.raw_model = BirkhoffLoopLM(
            cfg.model,
            build_canonical_vocab=build_canonical_vocab,
        ).to(self.device)
        self.fp8_active = _maybe_enable_fp8(self.raw_model, cfg.use_fp8)

        self.summary = self.raw_model.param_summary()
        self.muon_opt, self.adamw_opt = build_optimizers(
            self.raw_model,
            muon_lr=cfg.muon_lr,
            adamw_lr=cfg.adamw_lr,
            engram_lr=cfg.engram_lr,
            weight_decay=cfg.weight_decay,
            muon_momentum=cfg.muon_momentum,
            muon_steps=cfg.muon_steps,
            use_gram_ns=cfg.use_gram_ns,
            dion_fraction=cfg.dion_fraction,
            use_normuon=cfg.use_normuon,
            use_cautious_wd=cfg.use_cautious_wd,
        )
        self.schedule = WSDSchedule(
            total_steps=cfg.total_steps,
            warmup_fraction=cfg.warmup_fraction,
            decay_fraction=cfg.decay_fraction,
            min_lr_ratio=cfg.min_lr_ratio,
        )

        # Save initial base LRs for WSD scaling
        self._muon_base_lrs = (
            [g["lr"] for g in self.muon_opt.param_groups] if self.muon_opt is not None else []
        )
        self._adamw_base_lrs = [g["lr"] for g in self.adamw_opt.param_groups]

        self.train_loader = train_loader if train_loader is not None else self._build_loader("train")
        self.val_loader = val_loader if val_loader is not None else self._build_loader("val")
        self._moe_modules = [
            mod for mod in self.raw_model.modules() if hasattr(mod, "step_load_balance_bias")
        ]

        self.step = 0
        self.tokens_seen = 0
        self.best_val_loss = float("inf")
        self.skipped_steps = 0
        self._loss_ema: float | None = None
        self._loss_var: float = 0.0
        self._loss_count: int = 0
        self._entered_decay = False
        self._swa_state: dict[str, torch.Tensor] | None = None
        self._swa_count: int = 0

        if cfg.resume and (self.out_dir / "latest.pt").exists():
            self._resume(self.out_dir / "latest.pt")

        if cfg.use_compile and self.device.type == "cuda":
            self.model: nn.Module = torch.compile(self.raw_model)
        else:
            self.model = self.raw_model

    def _build_loader(self, split: str) -> Any:
        if self.cfg.data_source == "fineweb_shards":
            pattern = str(Path(self.cfg.data_dir) / f"fineweb_{split}_*.bin")
            return ShardDataLoader(
                pattern=pattern,
                batch_size=self.cfg.micro_batch_size,
                seq_len=self.cfg.seq_len,
            )
        if self.cfg.data_source in WSD_MIX_PRESETS:
            is_train = split == "train"
            return CuratedWSDMixLoader(
                batch_size=self.cfg.micro_batch_size,
                seq_len=self.cfg.seq_len,
                mix_preset=self.cfg.data_source,
                tokenizer_name=self.cfg.model.tokenizer_name,
                seed=self.cfg.seed + (0 if is_train else 999),
                initial_phase="stable" if is_train else "anneal",
                prefetch_batches=64 if is_train else 8,
                lazy_start=not is_train,
            )
        if self.cfg.data_source == "fineweb_edu_stream":
            return StreamingFineWebEduLoader(
                batch_size=self.cfg.micro_batch_size,
                seq_len=self.cfg.seq_len,
                dataset_name=self.cfg.hf_dataset,
                subset=self.cfg.hf_subset,
                split="train",
                seed=self.cfg.seed + (0 if split == "train" else 999),
                tokenizer_name=self.cfg.model.tokenizer_name,
            )
        raise ValueError(f"Unsupported data_source: {self.cfg.data_source}")

    def _should_skip_step(self, step_loss: float, grad_norm: float) -> bool:
        """OLMo 2 / Olmicro SkipStep guard: skip non-finite or >k-sigma loss spikes."""
        if (not math.isfinite(step_loss)) or (not math.isfinite(grad_norm)):
            return True
        if self._loss_ema is None:
            self._loss_ema = step_loss
            self._loss_var = 0.0
            self._loss_count = 1
            return False
        std = max(0.05, math.sqrt(max(0.0, self._loss_var)))
        if (
            self.cfg.skip_step_sigma > 0.0
            and self._loss_count >= 50
            and step_loss > self._loss_ema + self.cfg.skip_step_sigma * std
        ):
            return True
        # Update rolling EMA mean & variance (alpha = 0.05)
        alpha = 0.05
        delta = step_loss - self._loss_ema
        self._loss_ema += alpha * delta
        self._loss_var = (1.0 - alpha) * (self._loss_var + alpha * delta * delta)
        self._loss_count += 1
        return False

    @torch.no_grad()
    def _update_swa(self) -> None:
        """Accumulate zero-GPU-VRAM CPU float32 SWA weight average over WSD decay tail."""
        self._swa_count += 1
        if self._swa_state is None:
            self._swa_state = {
                k: v.detach().float().cpu().clone()
                for k, v in self.raw_model.state_dict().items()
            }
            return
        inv_n = 1.0 / self._swa_count
        for k, v in self.raw_model.state_dict().items():
            cur = v.detach().float().cpu()
            if cur.is_floating_point():
                self._swa_state[k].add_(cur - self._swa_state[k], alpha=inv_n)
            else:
                self._swa_state[k].copy_(cur)

    @torch.no_grad()
    def _finalize_swa(self) -> dict[str, float] | None:
        if (not self.cfg.use_swa_decay) or self._swa_state is None or self._swa_count < 2:
            return None
        backup = {k: v.detach().clone() for k, v in self.raw_model.state_dict().items()}
        swa_cast = {
            k: self._swa_state[k].to(device=v.device, dtype=v.dtype)
            for k, v in self.raw_model.state_dict().items()
        }
        self.raw_model.load_state_dict(swa_cast)
        swa_val = self.evaluate()
        self._save("swa")
        print(
            f"  [swa] averaged {self._swa_count} decay snapshots | "
            f"swa_val_loss {swa_val['val_loss']:.4f} (best_single={self.best_val_loss:.4f})"
        )
        if swa_val["val_loss"] < self.best_val_loss:
            self.best_val_loss = swa_val["val_loss"]
            self._save("best")
            print("  [swa] SWA beat best single checkpoint -> promoted to best.pt!")
        else:
            self.raw_model.load_state_dict(backup)
        return swa_val

    def _autocast(self):
        if self.device.type == "cuda" and self.amp_dtype in (torch.bfloat16, torch.float16):
            return torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype)
        return nullcontext()

    def _apply_lr(self, step: int) -> float:
        mult = self.schedule.multiplier(step)
        if self.muon_opt is not None:
            for g, base in zip(self.muon_opt.param_groups, self._muon_base_lrs, strict=True):
                g["lr"] = base * mult
        for g, base in zip(self.adamw_opt.param_groups, self._adamw_base_lrs, strict=True):
            g["lr"] = base * mult
        return mult

    def _save(self, tag: str = "latest") -> Path:
        ckpt_path = self.out_dir / f"{tag}.pt"
        payload = {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "best_val_loss": self.best_val_loss,
            "model_config": self.cfg.model.to_dict(),
            "model_state": self.raw_model.state_dict(),
            "muon_state": self.muon_opt.state_dict() if self.muon_opt is not None else None,
            "adamw_state": self.adamw_opt.state_dict(),
            "train_loader_state": (
                self.train_loader.state_dict() if hasattr(self.train_loader, "state_dict") else None
            ),
            "param_summary": self.summary,
        }
        tmp = ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(ckpt_path)
        return ckpt_path

    def _resume(self, ckpt_path: Path) -> None:
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cleaned = {k.replace("_orig_mod.", ""): v for k, v in payload["model_state"].items()}
        self.raw_model.load_state_dict(cleaned)
        if self.muon_opt is not None and payload.get("muon_state") is not None:
            self.muon_opt.load_state_dict(payload["muon_state"])
        self.adamw_opt.load_state_dict(payload["adamw_state"])
        self.step = int(payload["step"])
        self.tokens_seen = int(payload["tokens_seen"])
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        if payload.get("train_loader_state") is not None and hasattr(
            self.train_loader, "load_state_dict"
        ):
            self.train_loader.load_state_dict(payload["train_loader_state"])
        print(f"[resume] Loaded {ckpt_path} at step {self.step} ({self.tokens_seen:,} tokens)")

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        self.raw_model.eval()
        losses: list[float] = []
        telemetry_sample: dict[str, Any] | None = None
        for idx in range(self.cfg.eval_batches):
            x, y = self.val_loader.next_batch(self.device)
            with self._autocast():
                out = self.raw_model(x, targets=y, return_telemetry=(idx == 0))
            losses.append(float(out["loss"].item()))
            if idx == 0:
                telemetry_sample = out.get("telemetry")
        self.raw_model.train()

        val_loss = sum(losses) / max(1, len(losses))
        metrics: dict[str, float] = {
            "val_loss": val_loss,
            "val_ppl": math.exp(min(20.0, val_loss)),
        }
        if telemetry_sample is not None:
            norms = telemetry_sample.get("visit_norms", [])
            if norms:
                metrics["visit_norm_min"] = min(norms)
                metrics["visit_norm_max"] = max(norms)
            gates = telemetry_sample.get("engram_gates", {})
            if gates:
                metrics["engram_gate_mean"] = sum(gates.values()) / len(gates)
        return metrics

    def _log_jsonl(self, record: dict[str, Any]) -> None:
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def train(self, max_steps: int | None = None) -> dict[str, Any]:
        """Run training loop up to `max_steps` (or `cfg.total_steps`)."""
        target_steps = self.cfg.total_steps if max_steps is None else max_steps
        self.raw_model.train()

        print(
            f"[start] preset={self.cfg.preset_name} device={self.device} dtype={self.amp_dtype} "
            f"fp8={self.fp8_active} steps={self.step}->{target_steps} "
            f"tok/step={self.cfg.tokens_per_step:,}"
        )
        print(f"[params] {json.dumps(self.summary)}")

        last_val: dict[str, float] = {}
        # Average only the low-LR final 40% of WSD decay (with at least 2 snapshots on short runs)
        swa_start = self.schedule.stable_end + (
            int(0.6 * self.schedule.decay_steps) if self.schedule.decay_steps >= 10 else 0
        )
        swa_window = max(1, target_steps - swa_start)
        swa_stride = max(1, swa_window // 10)
        while self.step < target_steps:
            t0 = time.perf_counter()
            cur_phase = self.schedule.phase(self.step)
            if cur_phase == "decay" and not self._entered_decay:
                self._entered_decay = True
                if self.step > 0:
                    self._save("pre_decay")
                if hasattr(self.train_loader, "set_phase"):
                    self.train_loader.set_phase("anneal")

            lr_mult = self._apply_lr(self.step)

            if self.muon_opt is not None:
                self.muon_opt.zero_grad(set_to_none=True)
            self.adamw_opt.zero_grad(set_to_none=True)

            accum_loss_t = torch.zeros((), device=self.device, dtype=torch.float32)
            for micro_idx in range(self.cfg.grad_accum_steps):
                x, y = self.train_loader.next_batch(self.device)
                track_qk = (micro_idx == 0) and (self.cfg.qk_clip_threshold > 0.0)
                with self._autocast():
                    out = self.model(x, targets=y, track_max_logit=track_qk)
                    loss = out["loss"] / self.cfg.grad_accum_steps
                loss.backward()
                accum_loss_t.add_(loss.detach().float())

            grad_norm_t = torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.grad_clip)
            accum_loss = float(accum_loss_t.item())
            grad_norm = float(grad_norm_t.item())
            skipped = self._should_skip_step(accum_loss, grad_norm)

            next_step = self.step + 1
            should_log = (
                (next_step % self.cfg.log_interval == 0)
                or (next_step == 1)
                or (next_step == target_steps)
                or skipped
            )

            if skipped:
                self.skipped_steps += 1
                peak_qk = 0.0
                print(
                    f"  [skip-step] step {next_step} skipped! loss={accum_loss:.4f} "
                    f"gnorm={grad_norm:.2f} (total_skipped={self.skipped_steps})"
                )
            else:
                if self.muon_opt is not None:
                    self.muon_opt.step()
                self.adamw_opt.step()

                peak_qk = apply_qk_clip(
                    self.raw_model,
                    threshold=self.cfg.qk_clip_threshold,
                    sync_peak=should_log,
                )
                for mod in self._moe_modules:
                    mod.step_load_balance_bias()

            self.step = next_step
            self.tokens_seen += self.cfg.tokens_per_step
            dt = max(1e-6, time.perf_counter() - t0)
            tok_per_sec = self.cfg.tokens_per_step / dt
            cum_flops = self.tokens_seen * self.summary["est_train_flops_per_token"]

            if (
                self.cfg.use_swa_decay
                and (not skipped)
                and (cur_phase == "decay")
                and (self.step >= swa_start)
                and (((self.step - swa_start) % swa_stride == 0) or (self.step == target_steps))
            ):
                self._update_swa()

            if should_log:
                rec = {
                    "step": self.step,
                    "tokens_seen": self.tokens_seen,
                    "cum_flops": cum_flops,
                    "train_loss": accum_loss,
                    "grad_norm": grad_norm,
                    "lr_mult": lr_mult,
                    "phase": cur_phase,
                    "skipped": skipped,
                    "peak_qk_logit": peak_qk,
                    "tok_per_sec": tok_per_sec,
                }
                self._log_jsonl(rec)
                print(
                    f"step {self.step:6d}/{target_steps} [{cur_phase[:3]}] | loss {accum_loss:.4f} | "
                    f"gnorm {grad_norm:.2f} | qk {peak_qk:.1f} | {tok_per_sec:,.0f} tok/s | "
                    f"tok {self.tokens_seen/1e6:.1f}M"
                )

            if self.step % self.cfg.eval_interval == 0 or self.step == target_steps:
                last_val = self.evaluate()
                rec = {
                    "step": self.step,
                    "tokens_seen": self.tokens_seen,
                    "cum_flops": cum_flops,
                    **last_val,
                }
                self._log_jsonl(rec)
                print(
                    f"  [eval] step {self.step} | val_loss {last_val['val_loss']:.4f} | "
                    f"ppl {last_val['val_ppl']:.2f} | "
                    f"norm [{last_val.get('visit_norm_min', 0):.2f}, {last_val.get('visit_norm_max', 0):.2f}]"
                )
                if last_val["val_loss"] < self.best_val_loss:
                    self.best_val_loss = last_val["val_loss"]
                    self._save("best")

            if self.step % self.cfg.save_interval == 0 or self.step == target_steps:
                self._save("latest")

        swa_val = self._finalize_swa()
        return {
            "final_step": self.step,
            "tokens_seen": self.tokens_seen,
            "best_val_loss": self.best_val_loss,
            "skipped_steps": self.skipped_steps,
            "swa_val": swa_val,
            "last_val": last_val,
            "param_summary": self.summary,
        }
