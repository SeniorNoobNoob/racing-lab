"""The decision map: put a car on every spot of the track and ask the driver what it would do there."""

from __future__ import annotations

import math
from typing import Any

import torch

from racing_lab.approaches.base import Approach
from racing_lab.world.car import CAR_RADIUS, TOP_SPEED
from racing_lab.world.levels import Level
from racing_lab.world.race import Race
from racing_lab.world.rewards import REWARDS
from racing_lab.world.track import STATIONS

__all__ = ["policy_map"]

LANES = 9  # spots next to each other across the road


def policy_map(approach: Approach, level: Level, speed: float) -> dict[str, Any]:
    """Steering, throttle and expected reward for a grid of spots on the level's first track.

    Every car points along the road and drives `speed` m/s. Obstacles are where they are at the start.
    """
    speed = min(max(speed, 0.0), TOP_SPEED)
    race = Race(
        level.tracks[:1],
        level.obstacles,
        REWARDS["progress"],
        STATIONS * LANES,
        0,
        approach.device,
        random_start=False,
        looks_back=approach.looks_back,
    )
    station = torch.arange(STATIONS, device=race.device).repeat_interleave(LANES)
    share = torch.linspace(-1, 1, LANES, device=race.device).repeat(STATIONS)
    side = share * (race.half_width - CAR_RADIUS - 0.2)
    race.position = race.centre[race.rows, station] + side[:, None] * race.normal[race.rows, station]
    tangent = race.tangent[race.rows, station]
    race.heading = torch.atan2(tangent[:, 1], tangent[:, 0]) % math.tau
    race.speed = torch.full_like(race.speed, speed)

    observations = race.observe()
    actions = approach.act(observations)
    values = approach.values(observations)
    return {
        "speed": speed,
        "lanes": LANES,
        "positions": [[round(v, 1) for v in row] for row in race.position.tolist()],
        "steering": [round(v, 2) for v in actions[:, 0].tolist()],
        "throttle": [round(v, 2) for v in actions[:, 1].tolist()],
        "values": None if values is None else [round(v, 2) for v in values.tolist()],
    }
