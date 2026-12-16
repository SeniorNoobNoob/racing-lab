"""The story of one update: record what the cars did, how it was judged, and what changed in the driver.

Learning always has the same three parts, whatever the approach:

    drive    gather experience
    judge    find out which decisions were good
    change   adjust the driver a little

This runs one real update and keeps the evidence for each part.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from racing_lab.analysis.policy_map import policy_map
from racing_lab.training.trainer import Trainer, Update
from racing_lab.world.race import Film

__all__ = ["tell_story"]

CARS = 24  # recorded cars on the shown track
MAP_SPEED = 10.0  # m/s at which the decisions before and after are compared


def tell_story(trainer: Trainer) -> tuple[dict[str, Any], Update]:
    """Do one update and describe it. Counts as a normal update, the driver really learns from it."""
    approach, tracks = trainer.approach, len(trainer.level.tracks)
    before = policy_map(approach, trainer.level, MAP_SPEED)
    approach.prepare_story()
    approach.judgement = None
    film = Film(cars=CARS * tracks, max_frames=250)
    approach.race.film = film
    try:
        update = trainer.advance(always_test=True)
    finally:
        approach.race.film = None
    after = policy_map(approach, trainer.level, MAP_SPEED)

    # With several tracks, car 0 drives on the first one, then every `tracks`-th car.
    frames = [frame[::tracks] for frame in film.develop()]
    judgement = None
    if approach.judgement is not None:
        judgement = _scaled(approach.judgement[: len(frames), : CARS * tracks : tracks])
    return {
        "update": update.number,
        "frames": frames,
        "judgement": judgement,
        "change": {
            name: [round(b - a, 3) for a, b in zip(before[name], after[name], strict=True)]
            for name in ("steering", "throttle")
        },
    }, update


def _scaled(judgement: Tensor) -> list[list[float]]:
    """Bring the values to -1..1. The largest 5 % are cut off, so that one crash does not outshine everything."""
    size = torch.quantile(judgement.abs().flatten().float(), 0.95).clamp_min(1e-6)
    return [[round(v, 2) for v in row] for row in (judgement / size).clamp(-1, 1).tolist()]
