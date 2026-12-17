"""What a driver sees: nine distance sensors, like a parking radar, plus its own speed.

No driver gets its position on the map. It has to react to what is around it, which is also why a driver
trained on one track has a chance on another one.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "CHANGE_SCALE",
    "FEATURES",
    "FEATURE_NAMES",
    "MIDDLE",
    "MOMENT_STEPS",
    "SENSOR_ANGLES",
    "SENSOR_RANGE",
    "distances_to_discs",
    "distances_to_walls",
    "feature_name",
    "standardize",
]

SENSOR_ANGLES = (-90, -60, -35, -15, 0, 15, 35, 60, 90)  # degrees from the heading; negative is right
SENSOR_RANGE = 50.0  # metres; anything further away reads as 50
FEATURE_NAMES = (*(f"{abs(a)}° {'right' if a < 0 else 'left' if a else 'ahead'}" for a in SENSOR_ANGLES), "speed")
FEATURES = len(FEATURE_NAMES)
MOMENT_STEPS = 5  # steps between two remembered moments: half a second, enough to see an obstacle move


CHANGE_SCALE = 3.0  # changes are small next to distances, so they are enlarged to be noticed (docs/DECISIONS.md)
MIDDLE = 0.25  # a typical sensor value; `standardize` turns it into 0


def feature_name(number: int) -> str:
    """Name of one input. Drivers with a memory see all features of now first, then how each has changed."""
    moment, feature = divmod(number, FEATURES)
    return FEATURE_NAMES[feature] + (f" change, {moment * MOMENT_STEPS / 10:.1f} s" if moment else "")


def standardize(observations: Tensor) -> Tensor:
    """Centre the values around 0 and spread them out, which neural networks need to learn well.

    Most distances are below 0.5, and a network hardly notices such small differences. PPO also learns without
    this line, but ends up half a second per lap slower on the hairpins (docs/DECISIONS.md).
    """
    return (observations - MIDDLE) * 5


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def distances_to_walls(origin: Tensor, rays: Tensor, wall_start: Tensor, wall_step: Tensor) -> Tensor:
    """Distance along every ray to the closest wall piece.

    Shapes: origin [cars, 2], rays [cars, rays, 2], walls [cars, pieces, 2]. Solves
    `origin + distance * ray = start + share * step` for each pair; it is a hit when 0 <= share <= 1.
    """
    to_wall = wall_start - origin[:, None]
    turned_step = torch.stack((wall_step[..., 1], -wall_step[..., 0]), dim=-1)
    turned_wall = torch.stack((to_wall[..., 1], -to_wall[..., 0]), dim=-1)
    facing = rays @ turned_step.transpose(1, 2)  # cross product of every ray with every wall piece
    distance = _cross(to_wall, wall_step)[:, None] / facing
    share = -(rays @ turned_wall.transpose(1, 2)) / facing
    hit = (share >= 0) & (share <= 1) & (distance > 0)
    return torch.where(hit, distance, SENSOR_RANGE).amin(-1).clamp_max(SENSOR_RANGE)


def distances_to_discs(origin: Tensor, rays: Tensor, centres: Tensor, radius: float) -> Tensor:
    """Distance along every ray to the closest obstacle. `centres` is [cars, obstacles, 2]."""
    offset = centres - origin[:, None]
    along = rays @ offset.transpose(1, 2)  # how far along the ray the obstacle's centre lies
    inside = radius**2 - offset.square().sum(-1)[:, None] + along.square()
    entry = along - inside.clamp_min(0).sqrt()
    return torch.where((inside >= 0) & (entry > 0), entry, SENSOR_RANGE).amin(-1)
