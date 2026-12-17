"""The driving instructor: a hand-written driver that is allowed to look at the map.

It is not a learner and not a fair competitor, because it knows the exact shape of the road ahead. Its job
is to show the imitation learners what good driving looks like.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from racing_lab.world.car import BRAKES, GRIP, TIGHTEST_TURN, TOP_SPEED
from racing_lab.world.race import Race
from racing_lab.world.track import STATIONS

__all__ = ["demonstrate"]

CAUTION = 0.8  # share of the physical limit the instructor uses
LOOK_AHEAD = 60.0  # metres checked for bends
PASSING_MARGIN = 2.0  # metres between the car's centre and the wall while passing an obstacle


def demonstrate(race: Race) -> Tensor:
    """The instructor's steering and throttle for every car's current situation [cars, 2]."""
    lap_position, side = race.locate()
    spacing = race.length / STATIONS
    station = (lap_position / spacing).long() % STATIONS

    # Steering: aim at a point on the road ahead, further away when driving faster ("pure pursuit").
    reach = 5 + 0.35 * race.speed
    aim_station = (station + (reach / spacing).round().long()) % STATIONS
    aim = race.centre[race.rows, aim_station]
    aim = aim + _evade(race, lap_position, reach)[:, None] * race.normal[race.rows, aim_station]
    to_aim = aim - race.position
    angle = torch.atan2(to_aim[:, 1], to_aim[:, 0]) - race.heading
    curve = 2 * angle.sin() / to_aim.norm(dim=1).clamp_min(1)
    steering = (curve * TIGHTEST_TURN).clamp(-1, 1)

    # Speed: for every point ahead, how fast may I be now and still brake down to that bend's limit?
    steps = torch.arange(int(LOOK_AHEAD / float(spacing.min())), device=race.device)
    ahead = (station[:, None] + steps) % STATIONS
    tangent = race.tangent.gather(1, ahead[..., None].expand(-1, -1, 2))
    bend = (tangent[:, 1:] * tangent[:, :-1]).sum(-1).clamp(-1, 1).acos() / spacing[:, None]
    corner_speed_squared = CAUTION * GRIP / bend.clamp_min(1e-3)
    distance = steps[:-1] * spacing[:, None]
    limit = (corner_speed_squared + 2 * CAUTION * BRAKES * distance).amin(1).sqrt().clamp_max(TOP_SPEED)
    throttle = ((limit - race.speed) * 0.8).clamp(-1, 1)
    return torch.stack((steering, throttle), dim=1)


def _evade(race: Race, lap_position: Tensor, reach: Tensor) -> Tensor:
    """Metres to aim left (+) or right (-) of the centre line to pass the next obstacle on its free side."""
    if not race.has_obstacles:
        return torch.zeros_like(reach)
    place = (race.obstacle_base[:, :, None] - race.centre[:, None]).square().sum(-1).argmin(-1) / STATIONS
    length = race.length[:, None]
    distance = (place * length - lap_position[:, None] + 6) % length - 6  # stays "next" until 6 m behind the car
    distance = distance.masked_fill(race.obstacle_missing, math.inf)
    nearest = distance.argmin(1)
    gap = distance[race.rows, nearest]
    # A moving obstacle matters where it will be when the car gets there, not where it is now.
    arrival = race.clock + gap.clamp_min(0) / race.speed.clamp_min(5)
    swing = torch.sin(arrival * math.tau / race.obstacle_period[race.rows, nearest])
    blocked_side = race.obstacle_side[race.rows, nearest] + race.obstacle_sway[race.rows, nearest] * swing
    free_side = torch.where(blocked_side > 0, -1.0, 1.0) * (race.half_width - PASSING_MARGIN)
    return torch.where(gap < reach + 12, free_side, 0.0)
