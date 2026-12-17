"""The simulator: hundreds of cars, each alone on its own copy of a track or in a small group that shares one.

Every tensor has one row per car, so one call to `step` moves all of them. The loop every learner uses is:

    observations = race.observe()            # what each driver sees
    result = race.step(actions)              # steer and throttle, then rewards and crashes
    race.restart(result.ended)               # put finished cars back on the track

Restarting is a separate call on purpose: a learner may want to look at the last moment of a lap first.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from racing_lab.world.car import CAR_RADIUS, SECONDS_PER_STEP, TOP_SPEED, drive
from racing_lab.world.levels import OBSTACLE_RADIUS
from racing_lab.world.rewards import Reward
from racing_lab.world.sensors import (
    CHANGE_SCALE,
    MIDDLE,
    MOMENT_STEPS,
    SENSOR_ANGLES,
    SENSOR_RANGE,
    distances_to_discs,
    distances_to_walls,
)
from racing_lab.world.track import STATIONS, Obstacle, Track

__all__ = ["GRID_GAP", "SET_BACK", "Film", "Race", "StepResult"]

TIME_LIMIT = 400  # steps (40 s) before a training attempt ends without a crash
GRID_GAP = 6.0  # metres between two places on the starting grid
GRID_SIDE = 1.8  # metres from the centre line, alternating left and right
GRACE = 10  # steps after a start in which cars cannot collide with each other
SET_BACK = 8.0  # metres a car loses when it is put back after a crash
FAR_AWAY = 1e5  # metres


@dataclass(frozen=True)
class StepResult:
    """What happened to every car in one step. All tensors are [cars]."""

    reward: Tensor
    crashed: Tensor
    timed_out: Tensor
    progress: Tensor  # metres gained along the track in this step

    @property
    def ended(self) -> Tensor:
        """Cars that need a restart."""
        return self.crashed | self.timed_out


class Film:
    """Records where the first few cars are, so the browser can play back what training looked like."""

    def __init__(self, cars: int = 48, max_frames: int = 240):
        self.cars = cars
        self.max_frames = max_frames
        self.frames: list[Tensor] = []

    def add(self, race: Race, crashed: Tensor) -> None:
        """Store one moment: x, y, heading, crashed and race clock for every filmed car."""
        if len(self.frames) < self.max_frames:
            n = self.cars
            columns = (*race.position[:n].unbind(1), race.heading[:n], crashed[:n].float(), race.clock[:n])
            self.frames.append(torch.stack(columns, dim=1))

    def develop(self) -> list[list[list[float]]]:
        """Hand over the recording as plain lists [frame][car][value] and start a new one."""
        frames = [[[round(v, 2) for v in car] for car in frame.tolist()] for frame in self.frames]
        self.frames = []
        return frames


class Race:
    """Many cars driving at the same time. With several tracks, the cars are spread evenly over them."""

    def __init__(
        self,
        tracks: Sequence[Track],
        obstacles: Sequence[Obstacle],
        reward: Reward,
        cars: int,
        seed: int,
        device: torch.device,
        random_start: bool = True,
        looks_back: int = 0,
        rivals: int = 0,
        grid: bool = False,
    ):
        """With `rivals`, every 1 + rivals cars in a row share one track, see each other and can collide.

        `grid` lets them start behind each other instead of all at the same spot.
        """
        self.reward = reward
        self.cars = cars
        self.device = device
        self.random_start = random_start
        self.random = torch.Generator(device).manual_seed(seed)
        self.film: Film | None = None
        self.looks_back = looks_back  # how many earlier moments `observe` adds
        self.past: deque[Tensor] = deque(maxlen=looks_back * MOMENT_STEPS)  # what was seen in the last steps
        self.seen: Tensor | None = None  # what is seen right now, once somebody has looked

        self.rivals = rivals
        numbers = torch.arange(cars, device=device)
        group, self.slot = numbers // (1 + rivals), numbers % (1 + rivals)
        self.grid = grid
        self.track_of = group % len(tracks)
        if rivals:
            others = (self.slot[:, None] + torch.arange(1, 1 + rivals, device=device)) % (1 + rivals)
            rival = group[:, None] * (1 + rivals) + others
            self.is_missing = rival >= cars  # the last group may be smaller
            self.rival = rival.clamp_max(cars - 1)  # car numbers [cars, rivals]
        self.out = torch.zeros(cars, dtype=torch.bool, device=device)  # crashed and not restarted yet: not on the road
        self._load_tracks(tracks)
        self._load_obstacles(tracks, obstacles)

        self.position = torch.zeros(cars, 2, device=device)
        self.heading = torch.zeros(cars, device=device)
        self.speed = torch.zeros(cars, device=device)
        self.age = torch.zeros(cars, dtype=torch.long, device=device)  # steps since the last restart
        self.attempt = torch.zeros_like(self.age)  # the same, but `age` begins at a random number
        self.clock = torch.zeros(cars, device=device)  # seconds; moves the obstacles
        self.lap_position = torch.zeros(cars, device=device)  # metres from the start line
        self.restart(torch.ones(cars, dtype=torch.bool, device=device))
        if random_start:
            # Otherwise all cars would reach the time limit in the same step, again and again.
            self.age = torch.randint(TIME_LIMIT, (cars,), generator=self.random, device=device)

    def _load_tracks(self, tracks: Sequence[Track]) -> None:
        def per_car(values: list[Tensor]) -> Tensor:
            return torch.stack(values).to(self.device)[self.track_of]

        self.centre = per_car([t.centre for t in tracks])
        self.tangent = per_car([t.tangent for t in tracks])
        self.normal = per_car([t.normal for t in tracks])
        self.length = per_car([torch.tensor(t.length) for t in tracks])
        self.half_width = per_car([torch.tensor(t.half_width) for t in tracks])
        walls = [torch.cat((t.left_wall, t.right_wall)) for t in tracks]
        next_points = [torch.cat((t.left_wall.roll(-1, 0), t.right_wall.roll(-1, 0))) for t in tracks]
        self.wall_start = per_car(walls)
        self.wall_step = per_car([end - start for start, end in zip(walls, next_points, strict=True)])
        self.sensor_angles = torch.deg2rad(torch.tensor(SENSOR_ANGLES, dtype=torch.float32, device=self.device))
        self.rows = torch.arange(self.cars, device=self.device)

    def _load_obstacles(self, tracks: Sequence[Track], everywhere: Sequence[Obstacle]) -> None:
        lists = [[*track.obstacles, *everywhere] for track in tracks]
        most = max(len(obstacles) for obstacles in lists)
        self.has_obstacles = most > 0
        if not self.has_obstacles:
            return
        # Tracks with fewer obstacles are filled up with missing ones, so that all rows have the same length.
        filled = [[*obstacles, *[Obstacle(0, 0)] * (most - len(obstacles))] for obstacles in lists]

        def per_car(values: list[list[float]]) -> Tensor:
            return torch.tensor(values, dtype=torch.float32, device=self.device)[self.track_of]

        station = per_car([[round(o.lap_share * STATIONS) % STATIONS for o in row] for row in filled]).long()
        rows = self.rows[:, None]
        self.obstacle_base = self.centre[rows, station]
        self.obstacle_normal = self.normal[rows, station]
        self.obstacle_side = per_car([[o.side for o in row] for row in filled])
        self.obstacle_sway = per_car([[o.sway for o in row] for row in filled])
        self.obstacle_period = per_car([[o.period for o in row] for row in filled])
        self.obstacle_missing = per_car([[float(i >= len(o)) for i in range(most)] for o in lists]) > 0

    def obstacles(self) -> Tensor:
        """Where the obstacles are right now for every car [cars, obstacles, 2]. Missing ones are far away."""
        swing = torch.sin(self.clock[:, None] * math.tau / self.obstacle_period)
        place = self.obstacle_base + (self.obstacle_side + self.obstacle_sway * swing)[..., None] * self.obstacle_normal
        return torch.where(self.obstacle_missing[..., None], FAR_AWAY, place)

    def locate(self) -> tuple[Tensor, Tensor]:
        """Metres from the start line along the track, and metres left (+) or right (-) of the centre line."""
        station = (self.centre - self.position[:, None]).square().sum(-1).argmin(1)
        offset = self.position - self.centre[self.rows, station]
        along = (offset * self.tangent[self.rows, station]).sum(1)
        side = (offset * self.normal[self.rows, station]).sum(1)
        return (station * self.length / STATIONS + along) % self.length, side

    def _rivals(self) -> Tensor:
        """Where the rivals of every car are [cars, rivals, 2]. Those that are not on the road are far away."""
        is_gone = self.is_missing | self.out[self.rival]
        return torch.where(is_gone[..., None], FAR_AWAY, self.position[self.rival])

    def _hits_rival(self) -> Tensor:
        """Who drives into somebody in front crashes. The one who is hit from behind did nothing wrong and goes on."""
        offset = self._rivals() - self.position[:, None]
        direction = torch.stack((self.heading.cos(), self.heading.sin()), dim=1)
        is_ahead = (offset @ direction[:, :, None]).squeeze(-1) > 0
        # Cars appear at random spots, sometimes on top of each other. So there is a moment to get away.
        is_fresh = (self.attempt[:, None] < GRACE) | (self.attempt[self.rival] < GRACE)
        return ((offset.norm(dim=-1) < 2 * CAR_RADIUS) & is_ahead & ~is_fresh).any(1) & ~self.out

    def put_back(self, mask: Tensor) -> None:
        """Place crashed cars on the middle of the road again, standing, `SET_BACK` metres before the spot."""
        place = (self.locate()[0] - SET_BACK) % self.length
        station = (place / self.length * STATIONS).long() % STATIONS
        tangent = self.tangent[self.rows, station]
        self.position = torch.where(mask[:, None], self.centre[self.rows, station], self.position)
        self.heading = torch.where(mask, torch.atan2(tangent[:, 1], tangent[:, 0]), self.heading)
        self.speed = torch.where(mask, 0.0, self.speed)
        self.attempt = torch.where(mask, 0, self.attempt)
        self.lap_position = torch.where(mask, self.locate()[0], self.lap_position)
        self.out = self.out & ~mask
        self.seen = None

    def restart(self, mask: Tensor) -> None:
        """Put the cars selected by `mask` back on the track.

        With `random_start` they begin anywhere on the lap at any speed. Learners see the whole track from the
        first minute this way, instead of only the part before the first crash.
        """
        share, side, turn, pace, time = torch.rand(5, self.cars, generator=self.random, device=self.device)
        if self.random_start:
            station = (share * STATIONS).long()
            side = (side - 0.5) * self.half_width
            turn = (turn - 0.5) * 0.6
            speed = pace * TOP_SPEED / 2
            clock = time * 60
        else:
            station = torch.zeros_like(self.age)
            side = (side - 0.5) * 2
            if self.grid:
                station = (-self.slot * GRID_GAP * STATIONS / self.length).round().long() % STATIONS
                side = side * 0.2 + (self.slot % 2 * 2 - 1) * GRID_SIDE
            turn = (turn - 0.5) * 0.1
            speed = torch.zeros_like(pace)
            clock = torch.zeros_like(time)
        self.clock = torch.where(mask, clock, self.clock)

        position = self.centre[self.rows, station] + side[:, None] * self.normal[self.rows, station]
        if self.has_obstacles:
            blocked = (self.obstacles() - position[:, None]).norm(dim=-1).amin(1) < OBSTACLE_RADIUS + CAR_RADIUS + 3
            position = torch.where(blocked[:, None], self.centre[:, 0], position)  # no obstacle at the start line
            station = torch.where(blocked, 0, station)
        tangent = self.tangent[self.rows, station]
        heading = torch.atan2(tangent[:, 1], tangent[:, 0]) + turn

        self.position = torch.where(mask[:, None], position, self.position)
        self.heading = torch.where(mask, heading, self.heading)
        self.speed = torch.where(mask, speed, self.speed)
        self.age = torch.where(mask, 0, self.age)
        self.attempt = torch.where(mask, 0, self.attempt)
        self.out = self.out & ~mask
        self.seen = None
        self.lap_position = torch.where(mask, self.locate()[0], self.lap_position)

    def observe(self) -> Tensor:
        """What every driver sees, scaled to 0..1: nine distances and the speed [cars, FEATURES].

        With `looks_back`, the change of each number since earlier moments follows, so there are
        FEATURES * (1 + looks_back). Right after a restart there is no past yet. Then the oldest known moment
        stands in for the missing ones.
        """
        self.seen = self._look()
        moments = [self.seen]
        for steps in range(MOMENT_STEPS, self.looks_back * MOMENT_STEPS + 1, MOMENT_STEPS):
            if steps <= len(self.past):
                moments.append(torch.where(self.attempt[:, None] >= steps, self.past[-steps], moments[-1]))
            else:
                moments.append(moments[-1])
        changes = [MIDDLE + CHANGE_SCALE * (self.seen - then) for then in moments[1:]]  # no change reads as MIDDLE
        return torch.cat((self.seen, *changes), dim=1)

    def _look(self) -> Tensor:
        angle = self.heading[:, None] + self.sensor_angles
        rays = torch.stack((angle.cos(), angle.sin()), dim=-1)
        distance = distances_to_walls(self.position, rays, self.wall_start, self.wall_step)
        if self.has_obstacles:
            discs = distances_to_discs(self.position, rays, self.obstacles(), OBSTACLE_RADIUS)
            distance = torch.minimum(distance, discs)
        if self.rivals:
            distance = torch.minimum(distance, distances_to_discs(self.position, rays, self._rivals(), CAR_RADIUS))
        return torch.cat((distance / SENSOR_RANGE, self.speed[:, None] / TOP_SPEED), dim=1)

    def step(self, actions: Tensor) -> StepResult:
        """Drive all cars for 0.1 seconds. `actions` is [cars, 2]: steering and throttle from -1 to 1."""
        if self.looks_back:
            self.past.append(self._look() if self.seen is None else self.seen)
        self.seen = None
        self.position, self.heading, self.speed = drive(self.position, self.heading, self.speed, actions)
        self.clock = self.clock + SECONDS_PER_STEP
        self.age = self.age + 1
        self.attempt = self.attempt + 1

        before = self.lap_position
        self.lap_position, side = self.locate()
        # Crossing the start line jumps from `length` to 0; the remainder turns that into a small step again.
        half = self.length / 2
        progress = (self.lap_position - before + half) % self.length - half

        crashed = side.abs() > self.half_width - CAR_RADIUS
        if self.has_obstacles:
            # A car moves at most 2 m per step and an obstacle is 4.6 m across for it, so none is jumped over.
            gap = (self.obstacles() - self.position[:, None]).norm(dim=-1).amin(1)
            crashed = crashed | (gap < OBSTACLE_RADIUS + CAR_RADIUS)
        if self.rivals:
            crashed = crashed | self._hits_rival()
        self.out = self.out | crashed
        timed_out = (self.age >= TIME_LIMIT) & ~crashed

        if self.film:
            self.film.add(self, crashed)
        return StepResult(self.reward(progress, self.speed, crashed), crashed, timed_out, progress)

    def even_out(self, points: Tensor) -> Tensor:
        """Make points per car comparable across tracks, because some tracks earn more than others.

        Every car is compared with the average of all cars on its own track. With one track nothing changes.
        """
        average = torch.bincount(self.track_of, weights=points) / torch.bincount(self.track_of)
        return (points - average[self.track_of] + points.mean()).to(points.dtype)
