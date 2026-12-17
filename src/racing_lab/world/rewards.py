"""What counts as "good". The reward is the only thing that tells a trial-and-error learner what we want.

The last two rewards are deliberately flawed. They show that a learner optimises what you measure, which
is not always what you meant (reward hacking).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from racing_lab.world.car import SECONDS_PER_STEP

__all__ = ["REWARDS", "Reward"]

CRASH = -2.0  # most of a crash's cost is everything the car can no longer earn afterwards


@dataclass(frozen=True)
class Reward:
    """A reward rule: metres gained along the track, speed and crashes in, points per car out."""

    id: str
    label: str
    explanation: str
    points: Callable[[Tensor, Tensor], Tensor]

    def __call__(self, progress: Tensor, speed: Tensor, crashed: Tensor) -> Tensor:
        """Points for one step. `progress` in metres, `speed` in m/s, `crashed` as booleans, all [cars]."""
        return torch.where(crashed, CRASH, self.points(progress, speed))


REWARDS = {
    reward.id: reward
    for reward in (
        Reward(
            "progress",
            "Progress along the track",
            "0.1 points per metre gained along the lap. Driving faster earns more per second, so this asks for "
            "exactly what we want: quick laps without crashing.",
            lambda progress, speed: 0.1 * progress,
        ),
        Reward(
            "record",
            "Fastest lap",
            "Like progress, but a metre counts more the faster it is driven: twice the speed earns four times the "
            "points per second. The driver takes more risk for a record.",
            lambda progress, speed: 0.1 * progress * progress.abs() / 1.5,  # equal to "progress" at 15 m/s
        ),
        Reward(
            "speed",
            "Speed only",
            "Points for being fast, no matter where the car is going. Close to what we want, but a detour is "
            "worth as much as the racing line.",
            lambda progress, speed: 0.1 * speed * SECONDS_PER_STEP,
        ),
        Reward(
            "survival",
            "Not crashing",
            "The same points for every step without a crash. It sounds sensible, but nothing in it asks for speed, "
            "or even for driving. Try it and look at the lap time.",
            lambda progress, speed: torch.full_like(speed, 0.1),
        ),
    )
}
