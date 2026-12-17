"""Unsupervised learning: find the typical situations of a drive, without anyone naming them first.

Two classic algorithms, both written out:

    k-means   groups similar observations
    PCA       squashes ten numbers per observation to two, so that they fit on a flat picture
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from racing_lab.approaches.base import Approach
from racing_lab.world.car import TOP_SPEED
from racing_lab.world.levels import Level
from racing_lab.world.race import Race
from racing_lab.world.rewards import REWARDS
from racing_lab.world.sensors import FEATURES, SENSOR_RANGE

__all__ = ["find_situations", "k_means", "principal_components"]

GROUPS = 3  # few enough that every group keeps a clearly different colour
POINTS = 900
DRIVE_STEPS = 120


def k_means(points: Tensor, groups: int, random: torch.Generator, rounds: int = 50) -> tuple[Tensor, Tensor]:
    """Returns the group of every point and the centres of the groups.

    Start with random points as centres, then repeat: every point joins its closest centre, every centre moves
    to the middle of its points. Stop when nobody changes sides.
    """
    centres = points[torch.randperm(len(points), generator=random)[:groups]].clone()
    group = torch.full((len(points),), -1)
    for _ in range(rounds):
        closest = torch.cdist(points, centres).argmin(1)
        if torch.equal(closest, group):
            break
        group = closest
        for g in range(groups):
            if (group == g).any():
                centres[g] = points[group == g].mean(0)
    return group, centres


def principal_components(points: Tensor) -> tuple[Tensor, Tensor]:
    """The two directions in which the points differ most, as [2, features], and their share of all variation."""
    centred = points - points.mean(0)
    _, strength, directions = torch.linalg.svd(centred, full_matrices=False)
    variation = strength.square()
    return directions[:2], variation[:2] / variation.sum().clamp_min(1e-12)


def find_situations(approach: Approach, level: Level) -> dict[str, Any]:
    """Let the driver drive, collect what it sees and group it. Positions are only for drawing."""
    reward = REWARDS["progress"]
    race = Race(
        level.tracks[:1],
        level.obstacles,
        reward,
        64,
        7,
        approach.device,
        looks_back=approach.looks_back,
        rivals=level.rivals,
    )
    seen, places = [], []
    for _ in range(DRIVE_STEPS):
        observations = race.observe()
        seen.append(observations[:, :FEATURES])  # only the present, also for drivers with a memory
        places.append(race.position)
        race.restart(race.step(approach.act(observations)).ended)

    random = torch.Generator().manual_seed(7)
    observations, positions = torch.cat(seen).cpu(), torch.cat(places).cpu()
    rows = torch.randperm(len(observations), generator=random)[:POINTS]
    observations, positions = observations[rows], positions[rows]

    # Give every feature the same weight, otherwise the one with the largest numbers decides everything.
    scaled = (observations - observations.mean(0)) / observations.std(0).clamp_min(1e-6)
    group, _ = k_means(scaled, GROUPS, random)
    directions, share = principal_components(scaled)
    flat = (scaled - scaled.mean(0)) @ directions.T
    return {
        "points": [[round(v, 2) for v in row] for row in flat.tolist()],
        "positions": [[round(v, 1) for v in row] for row in positions.tolist()],
        "group": group.tolist(),
        "explained": [round(v, 3) for v in share.tolist()],
        "groups": [_describe(observations[group == g], len(observations)) for g in range(GROUPS)],
    }


def _describe(members: Tensor, total: int) -> dict[str, Any]:
    """What the members of a group have in common, in metres and m/s."""
    if len(members) == 0:
        return {"share": 0.0, "ahead": 0.0, "left": 0.0, "right": 0.0, "speed": 0.0}
    middle = members.mean(0)
    distance = (middle[:-1] * SENSOR_RANGE).tolist()
    return {
        "share": round(len(members) / total, 3),
        "ahead": round(distance[4], 1),
        "left": round(sum(distance[5:8]) / 3, 1),
        "right": round(sum(distance[1:4]) / 3, 1),
        "speed": round(float(middle[-1]) * TOP_SPEED, 1),
    }
