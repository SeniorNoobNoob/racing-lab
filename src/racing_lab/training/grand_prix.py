"""A race between saved drivers: all on the same track, at the same time.

One race says little, because the first place on the grid is an advantage. So there are as many heats as drivers,
and in every heat everybody starts one place further back. All heats run at once, as separate groups of cars.

A car that crashes stands still for a moment and is then put back on the road. Whoever crashes loses time, but
one mistake does not end the race. Parking counts as a crash too, otherwise one parked car would block the others.
"""

from __future__ import annotations

from typing import Any

import torch

from racing_lab.approaches.base import Approach
from racing_lab.world.car import SECONDS_PER_STEP
from racing_lab.world.levels import LEVELS, Level
from racing_lab.world.race import GRID_GAP, SET_BACK, Race
from racing_lab.world.rewards import REWARDS

__all__ = ["CHAMPIONSHIP", "MOST_DRIVERS", "MOST_LAPS", "championship", "race_drivers"]

MOST_DRIVERS = 12
MOST_LAPS = 5
PENALTY = 20  # steps a crashed car has to wait
PATIENCE = 30  # steps a car may stand still
LONGEST_LAP = 450  # steps (45 s) per lap until the race is stopped

RACING, CRASHED, FINISHED = range(3)

# The courses of a championship: level, track, unseen. The last two are tracks that no training ever uses.
CHAMPIONSHIP = ((1, 0, False), (2, 0, False), (3, 0, False), (4, 0, False), (5, 0, False), (6, 0, True), (6, 1, True))


def race_drivers(
    drivers: list[Approach], level: Level, track: int = 0, unseen: bool = False, laps: int = 2, contact: bool = True
) -> dict[str, Any]:
    """Let the drivers race. Returns the first heat as a film and the result of every driver over all heats.

    Without `contact` the cars neither see nor touch each other, and everybody starts at the line.
    """
    count = len(drivers)
    cars = count * count
    chosen = (level.unseen_tracks if unseen else level.tracks)[track]
    race = Race(
        [chosen],
        level.obstacles,
        REWARDS["progress"],
        cars,
        1,
        torch.device("cpu"),
        random_start=False,
        looks_back=max(driver.looks_back for driver in drivers),
        rivals=count - 1 if contact else 0,
        grid=contact,
    )
    race.clock.zero_()
    heat, place = torch.arange(cars) // count, torch.arange(cars) % count
    cars_of = [torch.nonzero((place + heat) % count == d).flatten() for d in range(count)]

    length = chosen.length
    distance = -place * GRID_GAP if contact else torch.zeros(cars)  # metres from the start line
    waited = torch.zeros(cars, dtype=torch.long)
    crashes = torch.zeros(cars, dtype=torch.long)
    farthest, moved_at = distance.clone(), torch.zeros(cars, dtype=torch.long)  # to notice parked cars
    lap_ends: list[list[float]] = [[0.0] for _ in range(cars)]  # race time at the end of every lap
    finished = torch.zeros(cars, dtype=torch.bool)
    film = []

    for step in range(1, LONGEST_LAP * laps + 1):
        seen = race.observe()
        actions = torch.zeros(cars, 2)
        for driver, own in zip(drivers, cars_of, strict=True):
            actions[own] = driver.act(seen[own, : driver.inputs])  # a longer memory than its own is cut off
        was_out = race.out
        race.speed = torch.where(was_out, 0.0, race.speed)
        result = race.step(torch.where(was_out[:, None], 0.0, actions))
        distance = distance + torch.where(was_out, 0.0, result.progress)

        for car in (
            torch.nonzero(distance >= length * torch.tensor([len(ends) for ends in lap_ends])).flatten().tolist()
        ):
            if not finished[car]:
                # The line was crossed somewhere within this step. The share that is too far tells when.
                beyond = float(distance[car]) - length * len(lap_ends[car])
                lap_ends[car].append((step - beyond / max(float(result.progress[car]), 1e-6)) * SECONDS_PER_STEP)
                finished[car] = len(lap_ends[car]) > laps

        is_moving = distance > farthest + 1
        farthest = torch.where(is_moving, distance, farthest)
        moved_at = torch.where(is_moving | race.out, step, moved_at)
        is_parked = step - moved_at > PATIENCE
        crashes += (result.crashed | is_parked) & ~was_out & ~finished
        race.out = race.out | is_parked | finished  # finished cars leave the road
        waited = torch.where(race.out & ~finished, waited + 1, 0)
        returning = waited > PENALTY
        if returning.any():
            race.put_back(returning)
            distance = torch.where(returning, distance - SET_BACK, distance)
            farthest = torch.where(returning, distance, farthest)

        phase = torch.where(finished, FINISHED, torch.where(race.out, CRASHED, RACING))
        columns = (*race.position[:count].unbind(1), race.heading[:count], phase[:count], distance[:count] / length)
        film.append([[round(v, 2) for v in car] for car in torch.stack(columns, dim=1).tolist()])
        if finished.all():
            break

    def order(car: int) -> tuple[float, float]:
        return (lap_ends[car][-1] if finished[car] else float("inf"), -float(distance[car]))

    places = [0] * cars
    for first in range(0, cars, count):
        for rank, car in enumerate(sorted(range(first, first + count), key=order), start=1):
            places[car] = rank

    results = []
    for number, own in enumerate(cars_of):
        mine = own.tolist()
        times = [lap_ends[car][-1] for car in mine if finished[car]]
        single = [b - a for car in mine for a, b in zip(lap_ends[car][:-1], lap_ends[car][1:], strict=True)]
        results.append(
            {
                "driver": number,
                "place": round(sum(places[car] for car in mine) / count, 2),
                "wins": sum(places[car] == 1 for car in mine),
                "finished": len(times),
                "time": round(sum(times) / len(times), 2) if times else None,
                "best_lap": round(min(single), 2) if single else None,
                "crashes": round(float(crashes[own].float().mean()), 1),
            }
        )
    results.sort(key=lambda r: (r["place"], r["time"] or float("inf")))
    return {"heats": count, "laps": laps, "frames": film, "results": results}


def championship(drivers: list[Approach], laps: int = 2, contact: bool = True) -> dict[str, Any]:
    """One race on every course. The average place over all of them decides."""
    races = []
    for level, track, unseen in CHAMPIONSHIP:
        race = race_drivers(drivers, LEVELS[level], track, unseen, laps, contact)
        races.append({"level": level, "track": track, "unseen": unseen, **race})
    results = []
    for number in range(len(drivers)):
        mine = [next(r for r in race["results"] if r["driver"] == number) for race in races]
        results.append(
            {
                "driver": number,
                "place": round(sum(r["place"] for r in mine) / len(mine), 2),
                "wins": sum(r["wins"] for r in mine),
                "finished": sum(r["finished"] for r in mine),
                "crashes": round(sum(r["crashes"] for r in mine) / len(mine), 1),
                "places": [r["place"] for r in mine],
            }
        )
    results.sort(key=lambda r: (r["place"], -r["wins"]))
    return {"heats": len(races) * len(drivers), "laps": laps, "races": races, "results": results}
