"""Birkhoff-Loop: Looped-Depth Transformer with Exact Birkhoff-von Neumann Hyper-Connections."""

from .config import ModelConfig, TrainConfig, get_preset, list_presets
from .model.birkhoff_loop import BirkhoffLoopLM

__version__ = "0.5.0"

__all__ = [
    "BirkhoffLoopLM",
    "ModelConfig",
    "TrainConfig",
    "__version__",
    "get_preset",
    "list_presets",
]
