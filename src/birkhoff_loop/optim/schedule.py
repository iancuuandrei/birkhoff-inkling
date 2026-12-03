"""WSD (Warmup-Stable-Decay) learning rate schedule for seamless multi-session Colab scaling."""

from __future__ import annotations

import math


class WSDSchedule:
    """Warmup -> Constant Stable Plateau -> Cosine Cooldown Decay.

    Because the plateau phase uses constant LR, you can extend `total_steps`
    across Colab sessions (10B -> 20B -> 30B tokens) without restarting training,
    then trigger the final cooldown decay on high-quality math/code/edu data.
    """

    def __init__(
        self,
        total_steps: int,
        warmup_fraction: float = 0.03,
        decay_fraction: float = 0.15,
        min_lr_ratio: float = 0.05,
    ) -> None:
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(1, int(self.total_steps * warmup_fraction))
        self.decay_steps = max(1, int(self.total_steps * decay_fraction))
        self.stable_end = max(self.warmup_steps, self.total_steps - self.decay_steps)
        self.min_lr_ratio = min_lr_ratio

    def phase(self, step: int) -> str:
        if step < self.warmup_steps:
            return "warmup"
        if step < self.stable_end:
            return "stable"
        return "decay"

    def multiplier(self, step: int) -> float:
        if step < self.warmup_steps:
            return max(1e-4, (step + 1) / self.warmup_steps)
        if step < self.stable_end:
            return 1.0
        progress = min(1.0, (step - self.stable_end) / max(1, self.total_steps - self.stable_end))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
