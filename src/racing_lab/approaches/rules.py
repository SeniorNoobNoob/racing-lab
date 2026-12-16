"""Approach 0: no learning at all. A person writes the rules.

This is the baseline. If a trained driver cannot beat a few if-statements, the training was not worth it.
"""

from __future__ import annotations

import torch
from torch import Tensor

from racing_lab.approaches.base import Approach, Inspection, Workshop
from racing_lab.world.car import BRAKES, TOP_SPEED
from racing_lab.world.sensors import SENSOR_ANGLES, SENSOR_RANGE

__all__ = ["Rules"]

CAUTION = 0.35  # share of the full braking power the rules count on
AHEAD = SENSOR_ANGLES.index(0)


class Rules(Approach):
    """Steer towards the open road, and drive only as fast as you can still stop."""

    evaluate_every = 1
    pause_after = 3

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        self.race = workshop.build_race(48)
        self.angles = torch.deg2rad(torch.tensor(SENSOR_ANGLES, dtype=torch.float32, device=self.device))

    def act(self, observations: Tensor) -> Tensor:
        """Apply both rules to every car."""
        distance = observations[:, :-1] * SENSOR_RANGE
        speed = observations[:, -1] * TOP_SPEED

        # Rule 1: steer towards the average of all directions, where a long free view counts much more.
        pull = distance.square()
        direction = (pull * self.angles).sum(1) / pull.sum(1)
        steering = (direction * 2.5).clamp(-1, 1)

        # Rule 2: never be faster than the braking distance allows. From v² = 2 * braking * distance.
        free_road = distance[:, AHEAD - 1 : AHEAD + 2].amin(1)
        safe_speed = (2 * CAUTION * BRAKES * free_road).sqrt()
        throttle = (safe_speed - speed).clamp(-1, 1)
        return torch.stack((steering, throttle), dim=1)

    def train_step(self) -> dict[str, float]:
        """Nothing to learn. Drive a little so there is something to watch."""
        for _ in range(100):
            result = self.race.step(self.act(self.race.observe()))
            self.race.restart(result.ended)
        self.steps_driven += 100 * self.race.cars
        return {}

    def inspect(self, observation: Tensor) -> Inspection:
        """Say which rule led to which decision."""
        steering, throttle = self.act(observation[None])[0].tolist()
        free_road = float(observation[AHEAD - 1 : AHEAD + 2].min()) * SENSOR_RANGE
        safe_speed = (2 * CAUTION * BRAKES * free_road) ** 0.5
        return Inspection(
            action=(steering, throttle),
            explanation=[
                f"Rule 1: the open road pulls the steering to {steering:+.2f}.",
                f"Rule 2: {free_road:.0f} m of free road allow {safe_speed:.1f} m/s.",
                f"It drives {float(observation[-1]) * TOP_SPEED:.1f} m/s, so the throttle goes to {throttle:+.2f}.",
            ],
        )

    def export_state(self) -> dict[str, Tensor]:
        """Nothing was learned, so there is nothing to save."""
        return {}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Nothing to restore."""
