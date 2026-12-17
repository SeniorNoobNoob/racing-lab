"""The training loop, independent of who is watching. The web app, the command line and the cloud all use it.

trainer = Trainer(config)
while ...:
    update = trainer.advance()     # one update, and now and then a test drive
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor

from racing_lab.approaches.base import LOOKS_BACK, Approach, Workshop
from racing_lab.registry import APPROACHES
from racing_lab.training.config import RunConfig
from racing_lab.training.evaluate import Evaluation, evaluate
from racing_lab.world.levels import LEVELS
from racing_lab.world.race import Race
from racing_lab.world.rewards import REWARDS

__all__ = ["Trainer", "Update", "build_approach"]


@dataclass(frozen=True)
class Update:
    """What one update produced."""

    number: int
    steps: int  # simulated steps used since the start
    seconds: float  # time spent training, without pauses and test drives
    metrics: dict[str, float]
    evaluation: Evaluation | None

    def row(self) -> dict[str, float | int]:
        """Flat numbers for charts."""
        return {"update": self.number, "steps": self.steps, "seconds": round(self.seconds, 3), **self.metrics}


def build_approach(config: RunConfig, device: torch.device) -> Approach:
    """Create the untrained approach described by the config."""
    level = LEVELS[config.level]

    def build_race(cars: int) -> Race:
        looks_back = int(config.settings.get(LOOKS_BACK.key, 0))
        reward = REWARDS[config.reward]
        return Race(
            level.tracks, level.obstacles, reward, cars, config.seed, device, looks_back=looks_back, rivals=level.rivals
        )

    torch.manual_seed(config.seed)  # PyTorch draws the first weights of a network from its global generator
    return APPROACHES[config.approach](Workshop(build_race, config.settings, config.seed, device))


class Trainer:
    """Runs updates and test drives for one configuration."""

    def __init__(
        self, config: RunConfig, device: torch.device | None = None, knowledge: dict[str, Tensor] | None = None
    ):
        """`knowledge` is what a saved driver had learned, to train it further instead of starting from nothing."""
        self.config = config
        self.level = LEVELS[config.level]
        self.approach = build_approach(config, device or torch.device("cpu"))
        if knowledge:
            self.approach.import_state(knowledge)
        self.updates = 0
        self.seconds = 0.0

    def first_test(self) -> Evaluation:
        """Test drive before any (further) training, the starting point of every learning curve."""
        return evaluate(self.approach, self.level, self.updates, self.seconds)

    def knowledge(self) -> dict[str, Tensor]:
        """A copy of everything learned so far that later updates do not touch."""
        return {name: value.detach().cpu().clone() for name, value in self.approach.export_state().items()}

    def advance(self, always_test: bool = False) -> Update:
        """Do one update. Every few updates, or if asked to, a test drive follows."""
        started = time.perf_counter()
        metrics = self.approach.train_step()
        self.seconds += time.perf_counter() - started
        self.updates += 1
        for name, value in metrics.items():
            if not math.isfinite(value):
                raise FloatingPointError(
                    f"The numbers exploded: “{name}” is no longer a number. Lower the learning rate."
                )
        evaluation = None
        if always_test or self.updates % self.approach.evaluate_every == 0:
            evaluation = evaluate(self.approach, self.level, self.updates, self.seconds)
        return Update(self.updates, self.approach.steps_driven, self.seconds, metrics, evaluation)
