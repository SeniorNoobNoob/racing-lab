"""The test drive: one lap against the clock, from the start line, without random actions.

Training numbers are misleading, because learners try out strange things while training. Every comparison in
this project therefore uses these test drives, which are the same for every approach.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor

from racing_lab.approaches.base import Approach
from racing_lab.world.car import SECONDS_PER_STEP
from racing_lab.world.levels import Level
from racing_lab.world.race import Race
from racing_lab.world.rewards import REWARDS
from racing_lab.world.track import Track

__all__ = ["Evaluation", "Replay", "Score", "evaluate"]

LAPS = 12  # test drives per score, or a few more, so that every track gets the same number
LONGEST_LAP = 600  # steps (60 s) until a test drive is stopped
REPLAYS = 3  # recorded drives per score, with several tracks five
TEST_SEED = 4242  # fixed, so every approach gets the same starts


@dataclass(frozen=True)
class Score:
    """Result of several test drives."""

    finished: float  # share of cars that completed the lap
    crashed: float  # share of cars that hit something
    progress: float  # average share of the lap that was driven, 0 to 1
    best_lap: float | None  # seconds
    mean_lap: float | None  # seconds, finished cars only


@dataclass(frozen=True)
class Replay:
    """One recorded test drive, one point per 0.1 s."""

    track: int  # number of the track within its group
    unseen: bool  # whether it is one of the tracks that training never saw
    points: list[list[float]]  # x, y, heading, speed
    crashed: bool
    lap_time: float | None
    observations: list[list[float]]  # what the driver saw; only for the first replay


@dataclass(frozen=True)
class Evaluation:
    """All test drives at one moment of the training."""

    update: int
    steps: int
    seconds: float
    known: Score
    unseen: Score | None
    replays: list[Replay]
    best_laps: list[float | None]  # fastest lap on each training track

    def summary(self) -> dict[str, Any]:
        """Everything except the recordings, for charts and tables."""
        unseen = asdict(self.unseen) if self.unseen else None
        return {
            "update": self.update,
            "steps": self.steps,
            "seconds": round(self.seconds, 2),
            "known": asdict(self.known),
            "best_laps": self.best_laps,
            "unseen": unseen,
        }


def evaluate(approach: Approach, level: Level, update: int = 0, seconds: float = 0.0) -> Evaluation:
    """Let the approach drive its best on the level's tracks, and on its unseen tracks if there are any."""
    known, replays, best_laps = _test_drive(approach, level, level.tracks, unseen=False)
    unseen = None
    if level.unseen_tracks:
        unseen, more, _ = _test_drive(approach, level, level.unseen_tracks, unseen=True)
        replays += more
    return Evaluation(update, approach.steps_driven, seconds, known, unseen, replays, best_laps)


def _test_drive(
    approach: Approach, level: Level, tracks: tuple[Track, ...], unseen: bool
) -> tuple[Score, list[Replay], list[float | None]]:
    cars = math.ceil(LAPS / len(tracks)) * len(tracks)
    filmed = REPLAYS if len(tracks) == 1 else 5
    race = Race(
        tracks,
        level.obstacles,
        REWARDS["progress"],
        cars,
        TEST_SEED,
        approach.device,
        random_start=False,
        looks_back=approach.looks_back,
        rivals=level.rivals,
        grid=level.rivals > 0,
    )
    driving = torch.ones(cars, dtype=torch.bool, device=race.device)
    crashed = torch.zeros_like(driving)
    distance = torch.zeros(cars, device=race.device)
    lap_time = torch.full((cars,), torch.nan, device=race.device)
    path, seen, steps = [_where(race, filmed)], [], torch.zeros(cars, dtype=torch.long, device=race.device)

    for step in range(1, LONGEST_LAP + 1):
        observations = race.observe()
        result = race.step(approach.act(observations))
        distance += result.progress * driving
        steps += driving
        path.append(_where(race, filmed))
        seen.append(observations[0])

        done = driving & ~result.crashed & (distance >= race.length)
        # The line was crossed within this step. What was driven beyond it tells when, so records are not rounded.
        beyond = (distance - race.length) / result.progress.clamp_min(1e-6)
        lap_time = torch.where(done, (step - beyond) * SECONDS_PER_STEP, lap_time)
        crashed |= driving & result.crashed
        driving &= ~(done | result.crashed)
        if not driving.any():
            break

    finished = ~lap_time.isnan()
    score = Score(
        finished=float(finished.float().mean()),
        crashed=float(crashed.float().mean()),
        progress=float((distance / race.length).clamp(0, 1).mean()),
        best_lap=round(float(lap_time[finished].min()), 2) if finished.any() else None,
        mean_lap=round(float(lap_time[finished].mean()), 2) if finished.any() else None,
    )
    points = torch.stack(path)
    replays = []
    for car in range(filmed):
        end = int(steps[car])
        replays.append(
            Replay(
                track=car % len(tracks),
                unseen=unseen,
                points=_rounded(points[: end + 1, car], 2),
                crashed=bool(crashed[car]),
                lap_time=round(float(lap_time[car]), 2) if finished[car] else None,
                observations=_rounded(torch.stack(seen)[:end], 3) if car == 0 and not unseen else [],
            )
        )
    best = [lap_time[race.track_of == i] for i in range(len(tracks))]
    best_laps = [None if times.isnan().all() else round(float(times[~times.isnan()].min()), 2) for times in best]
    return score, replays, best_laps


def _where(race: Race, n: int) -> Tensor:
    return torch.stack((*race.position[:n].unbind(1), race.heading[:n], race.speed[:n]), dim=1)


def _rounded(values: Tensor, digits: int) -> list[list[float]]:
    return [[round(v, digits) for v in row] for row in values.tolist()]
