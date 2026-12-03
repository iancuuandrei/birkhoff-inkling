"""Training, evaluation, Autopilot orchestration, and 32-visit Tuned Lens engines."""

from .autopilot import AutopilotConfig, AutopilotRunner
from .trainer import Trainer, load_checkpoint
from .tuned_lens import TunedLensSuite, evaluate_tuned_lens, fit_tuned_lens
from .zeroshot import (
    ALL_ZEROSHOT_TASKS,
    compute_centered_core_score,
    evaluate_bpb,
    evaluate_hf_reference,
    run_zeroshot_suite,
)

__all__ = [
    "ALL_ZEROSHOT_TASKS",
    "AutopilotConfig",
    "AutopilotRunner",
    "Trainer",
    "TunedLensSuite",
    "compute_centered_core_score",
    "evaluate_bpb",
    "evaluate_hf_reference",
    "evaluate_tuned_lens",
    "fit_tuned_lens",
    "load_checkpoint",
    "run_zeroshot_suite",
]
