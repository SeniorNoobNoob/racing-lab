"""The live show: a small group of cars that drives without interruption while the training runs elsewhere.

The training is much faster than real time and jumps around, so watching it directly is confusing. The show has
its own cars, its own clock and its own copy of the driver. After an update the copy gets the new knowledge while
the cars keep rolling. What you see is always "the same cars, now a bit smarter".

Cars leave the start line one after the other. A car that crashes or stops moving goes back into the queue.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor

from racing_lab.approaches.base import Approach
from racing_lab.training.config import RunConfig
from racing_lab.training.trainer import build_approach
from racing_lab.world.car import SECONDS_PER_STEP
from racing_lab.world.levels import LEVELS, Level
from racing_lab.world.race import Race
from racing_lab.world.rewards import REWARDS

__all__ = ["LiveShow", "Show"]

CARS = 12
GATE = 12  # steps between two cars leaving the start line
WRECK_TIME = 10  # steps a crashed car stays visible
PATIENCE = 40  # steps a car may stand still before it is sent back
STEPS_PER_TICK = 2  # 2 steps of 0.1 s every 0.1 s: the show runs at twice the real speed
TICK = 0.1  # seconds

WAITING, DRIVING, CRASHED, STOPPED = range(4)


class Show:
    """The cars of the show, one step at a time. No threads and no clock in here."""

    def __init__(self, level: Level, track: int = 0, unseen: bool = False, looks_back: int = 0):
        chosen = (level.unseen_tracks if unseen else level.tracks)[track]
        self.race = Race(
            [chosen],
            level.obstacles,
            REWARDS["progress"],
            CARS,
            1,
            torch.device("cpu"),
            random_start=False,
            looks_back=looks_back,
            rivals=CARS - 1 if level.rivals else 0,  # on a level with traffic, everybody on screen is part of it
        )
        self.steps = 0
        self.phase = [WAITING] * CARS
        self.phase_age = [0] * CARS  # steps since the phase began
        self.distance = torch.zeros(CARS)  # metres in the current lap
        self.lap_steps = [0] * CARS
        self.moved_at = [0] * CARS  # phase_age when the car last got ahead
        self.farthest = torch.zeros(CARS)

    def step(self, approach: Approach) -> dict[str, Any]:
        """Move all cars by 0.1 s. Returns positions, what each car sees, finished laps and ended attempts."""
        self._release_next_car()
        self.race.clock.fill_(self.steps * SECONDS_PER_STEP)  # all cars meet the same moving obstacles
        driving = torch.tensor([phase == DRIVING for phase in self.phase])
        self.race.out = ~driving
        seen = self.race.observe()
        actions = torch.where(driving[:, None], approach.act(seen), torch.tensor([0.0, -1.0]))
        result = self.race.step(actions)
        self.race.speed = torch.where(driving & ~result.crashed, self.race.speed, 0.0)
        self.distance += result.progress * driving
        self.steps += 1
        laps, ends = self._judge(result.crashed)
        x, y = self.race.position.T.tolist()
        columns = zip(x, y, self.race.heading.tolist(), self.phase, strict=True)
        return {
            "cars": [[round(a, 2), round(b, 2), round(c, 3), phase] for a, b, c, phase in columns],
            "seen": [[round(v, 3) for v in row] for row in seen.tolist()],
            "laps": laps,
            "ends": ends,
        }

    def _release_next_car(self) -> None:
        if self.steps % GATE or WAITING not in self.phase:
            return
        car = self.phase.index(WAITING)
        mask = torch.zeros(CARS, dtype=torch.bool)
        mask[car] = True
        self.race.restart(mask)
        self._enter(car, DRIVING)
        self.distance[car] = self.farthest[car] = 0
        self.lap_steps[car] = self.moved_at[car] = 0

    def _enter(self, car: int, phase: int) -> None:
        self.phase[car] = phase
        self.phase_age[car] = 0

    def _judge(self, crashed: Tensor) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        """Notice finished laps, crashes and parked cars, and move everybody on to their next phase."""
        laps, ends = [], []
        length = self.race.length.tolist()
        for car, (phase, distance, hit) in enumerate(
            zip(self.phase, self.distance.tolist(), crashed.tolist(), strict=True)
        ):
            self.phase_age[car] += 1
            if phase == DRIVING:
                self.lap_steps[car] += 1
                if distance > self.farthest[car] + 1:
                    self.farthest[car] = distance
                    self.moved_at[car] = self.phase_age[car]
                if hit or self.phase_age[car] - self.moved_at[car] > PATIENCE:
                    self._enter(car, CRASHED if hit else STOPPED)
                    ends.append({"car": car, "share": round(max(0.0, distance / length[car]), 3)})
                elif distance >= length[car]:
                    laps.append({"car": car, "time": round(self.lap_steps[car] * SECONDS_PER_STEP, 1)})
                    self.distance[car] -= length[car]
                    self.farthest[car] = self.distance[car]
                    self.lap_steps[car] = 0
            elif phase in (CRASHED, STOPPED) and self.phase_age[car] > WRECK_TIME:
                self._enter(car, WAITING)
        return laps, ends


class LiveShow:
    """Runs a show in its own thread at a steady pace, as long as somebody is watching."""

    def __init__(self, config: RunConfig, send: Callable[..., None], has_audience: Callable[[], bool]):
        self._approach = build_approach(config, torch.device("cpu"))
        self._level = LEVELS[config.level]
        self._show = Show(self._level, looks_back=self._approach.looks_back)
        self._send = send
        self._has_audience = has_audience
        self._lock = threading.Lock()  # guards the driver copy and the show
        self._update = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="show", daemon=True)

    def start(self) -> None:
        """Let the cars roll."""
        self._thread.start()

    def end(self) -> None:
        """Stop the thread and wait for it."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def learn(self, state: dict[str, Tensor], update: int) -> None:
        """Give the copy the newest knowledge. `state` must not change any more."""
        with self._lock:
            self._approach.import_state(state)
            self._update = update

    def choose_track(self, track: int, unseen: bool) -> None:
        """Move the show to another track of the level. Raises IndexError if there is no such track."""
        show = Show(self._level, track, unseen, self._approach.looks_back)
        with self._lock:
            self._show = show

    @property
    def inputs(self) -> int:
        """How many numbers the driver on show expects in an observation."""
        return self._approach.inputs

    def inspect(self, observation: Tensor) -> dict[str, Any]:
        """Look into the head of the driver on show."""
        with self._lock:
            return asdict(self._approach.inspect(observation))

    def _run(self) -> None:
        due = time.monotonic()
        while not self._stop.is_set():
            due += TICK
            if self._has_audience():
                with self._lock:
                    frames = [self._show.step(self._approach) for _ in range(STEPS_PER_TICK)]
                    clock, update = self._show.steps, self._update
                self._send("show", frames=frames, steps=clock, update=update)
            late = time.monotonic() - due
            if late > 1:
                due = time.monotonic()  # the computer was busy or asleep; go on from here instead of rushing
            self._stop.wait(max(0.0, -late))
