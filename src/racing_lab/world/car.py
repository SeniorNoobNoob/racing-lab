"""How a car moves. One rule matters most: the faster you go, the less you can turn.

Tyres only hold a limited sideways force. At high speed the car therefore runs wide however hard the driver
steers, so a good driver has to learn to brake before a bend.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["CAR_RADIUS", "SECONDS_PER_STEP", "TOP_SPEED", "drive"]

SECONDS_PER_STEP = 0.1  # simulated time between two decisions
CAR_RADIUS = 1.0  # metres; the car is treated as a disc
TOP_SPEED = 20.0  # metres per second
ENGINE = 6.0  # m/s² at full throttle
BRAKES = 12.0  # m/s² at full braking
GRIP = 12.0  # m/s² of sideways force before the tyres slide
TIGHTEST_TURN = 6.0  # metres; turning radius at full steering lock and low speed


def drive(position: Tensor, heading: Tensor, speed: Tensor, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Move every car by one time step and return the new position, heading and speed.

    `action` is [cars, 2] with values from -1 to 1: steering (positive is left) and throttle (negative brakes).
    """
    steering, throttle = action.clamp(-1, 1).unbind(1)
    force = torch.where(throttle > 0, throttle * ENGINE, throttle * BRAKES)
    speed = (speed + force * SECONDS_PER_STEP).clamp(0, TOP_SPEED)

    wanted_curve = steering / TIGHTEST_TURN  # 1 / turning radius
    possible_curve = GRIP / speed.clamp_min(1).square()
    curve = torch.maximum(torch.minimum(wanted_curve, possible_curve), -possible_curve)

    heading = heading + curve * speed * SECONDS_PER_STEP
    direction = torch.stack((heading.cos(), heading.sin()), dim=1)
    return position + direction * speed[:, None] * SECONDS_PER_STEP, heading, speed
