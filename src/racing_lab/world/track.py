"""Race tracks: a closed centre line with walls at a fixed distance on both sides.

A track is stored as STATIONS points, evenly spaced along the centre line. "Where am I on the lap?" then
becomes "which station is closest?", which is easy to compute for hundreds of cars at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["STATIONS", "Obstacle", "Track", "oval", "random_track", "track_through", "wavy"]

STATIONS = 120  # points per centre line; every track has the same number so tracks can be stacked
FINE = 2400  # points used while a curve is being shaped, before it is reduced to STATIONS


@dataclass(frozen=True)
class Obstacle:
    """A disc on the road. With `sway` it slides from side to side."""

    lap_share: float  # position along the lap, 0 to 1
    side: float  # metres from the centre line, positive is left
    sway: float = 0.0  # metres to each side of that
    period: float = 8.0  # seconds for one full swing


@dataclass(frozen=True)
class Track:
    """One closed track. All positions are in metres, driven counter-clockwise or as listed."""

    name: str
    centre: Tensor  # [STATIONS, 2]
    half_width: float  # metres from the centre line to each wall
    obstacles: tuple[Obstacle, ...] = ()

    @property
    def length(self) -> float:
        """Length of one lap along the centre line, in metres."""
        return float((self.centre.roll(-1, 0) - self.centre).norm(dim=1).sum())

    @property
    def tangent(self) -> Tensor:
        """Driving direction at each station, as unit vectors [STATIONS, 2]."""
        ahead = self.centre.roll(-1, 0) - self.centre.roll(1, 0)
        return ahead / ahead.norm(dim=1, keepdim=True)

    @property
    def normal(self) -> Tensor:
        """Direction to the left wall at each station: the tangent turned by 90 degrees."""
        tangent = self.tangent
        return torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)

    @property
    def left_wall(self) -> Tensor:
        """Wall points on the left side [STATIONS, 2]."""
        return self.centre + self.half_width * self.normal

    @property
    def right_wall(self) -> Tensor:
        """Wall points on the right side [STATIONS, 2]."""
        return self.centre - self.half_width * self.normal

    def wall_clearance(self) -> float:
        """Smallest distance from any wall point to the centre line.

        On a usable track this is about half_width. Much less means that a bend is too tight or that two
        parts of the track overlap, so the drawn walls would not match the crash rule.
        """
        walls = torch.cat((self.left_wall, self.right_wall))
        return float(torch.cdist(walls, self.centre).min())


def _evenly_spaced(points: Tensor, count: int) -> Tensor:
    """Walk along a closed curve and place `count` points at equal distances."""
    closed = torch.cat((points, points[:1]))
    travelled = torch.cat((torch.zeros(1), (closed[1:] - closed[:-1]).norm(dim=1).cumsum(0)))
    wanted = torch.arange(count) * travelled[-1] / count
    after = torch.searchsorted(travelled, wanted, right=True).clamp(1, len(points))
    before = after - 1
    share = (wanted - travelled[before]) / (travelled[after] - travelled[before])
    return closed[before] + share[:, None] * (closed[after] - closed[before])


def track_through(name: str, corners: list[tuple[float, float]], half_width: float, smoothing: float) -> Track:
    """Round off a polygon: average every point with its neighbours within `smoothing` metres."""
    fine = _evenly_spaced(torch.tensor(corners, dtype=torch.float32), FINE)
    spacing = float((fine[1] - fine[0]).norm())
    reach = max(1, round(smoothing / spacing))
    for _ in range(3):  # three passes of a moving average come close to a smooth bell-shaped filter
        wrapped = torch.cat((fine[-reach:], fine, fine[:reach])).T[:, None]
        fine = torch.nn.functional.avg_pool1d(wrapped, 2 * reach + 1, stride=1)[:, 0].T
    return Track(name, _evenly_spaced(fine, STATIONS), half_width)


def _polar_track(name: str, radius: Tensor, angle: Tensor, stretch: float, half_width: float) -> Track:
    curve = torch.stack((stretch * radius * angle.cos(), radius * angle.sin()), dim=1)
    return Track(name, _evenly_spaced(curve, STATIONS), half_width)


def oval(half_width: float) -> Track:
    """The simplest circuit: left turns only."""
    angle = torch.arange(FINE) * math.tau / FINE
    return _polar_track("Oval", torch.full((FINE,), 27.0), angle, 1.7, half_width)


def wavy(half_width: float) -> Track:
    """An oval with bulges, so that left and right bends alternate."""
    angle = torch.arange(FINE) * math.tau / FINE
    return _polar_track("Curves", 32 + 6.5 * torch.cos(4 * angle), angle, 1.45, half_width)


def random_track(seed: int, half_width: float) -> Track:
    """A random circuit. The same seed always gives the same track.

    The radius is a sum of a few random waves around a circle. Shapes whose walls would overlap are
    thrown away and drawn again.
    """
    random = torch.Generator().manual_seed(seed)
    angle = torch.arange(FINE) * math.tau / FINE
    while True:
        radius = torch.full((FINE,), 34.0)
        for waves in range(2, 6):
            height, shift = torch.rand(2, generator=random).tolist()
            radius += height * 13 / waves * torch.cos(waves * angle + shift * math.tau)
        track = _polar_track(f"Random {seed}", radius, angle, 1.35, half_width)
        if track.wall_clearance() > 0.97 * half_width:
            return track
