"""Everything the browser needs once at the start: levels, approaches, settings, rewards, terms."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from torch import Tensor

from racing_lab.analysis.policy_map import LANES
from racing_lab.approaches.base import LOOKS_BACK
from racing_lab.lessons import glossary, lesson
from racing_lab.registry import APPROACHES
from racing_lab.world.car import CAR_RADIUS, TOP_SPEED
from racing_lab.world.levels import LEVELS, OBSTACLE_RADIUS, Level
from racing_lab.world.rewards import REWARDS
from racing_lab.world.sensors import FEATURES, SENSOR_ANGLES, SENSOR_RANGE, feature_name
from racing_lab.world.track import STATIONS, Track

__all__ = ["catalog"]


def catalog() -> dict[str, Any]:
    """A plain description of the whole lab."""
    return {
        "levels": [_level(level) for level in LEVELS.values()],
        "approaches": [
            lesson(name)
            | {
                "settings": [asdict(s) | {"whole": s.is_whole} for s in approach.settings],
                "metrics": [asdict(m) for m in approach.metrics],
                # Copying a teacher ignores the reward, so the app can say so instead of offering a useless choice.
                "learns": name != "rules",
                "uses_reward": approach.__module__.startswith("racing_lab.approaches") and name != "rules",
            }
            for name, approach in APPROACHES.items()
        ],
        "rewards": [{"id": r.id, "label": r.label, "explanation": r.explanation} for r in REWARDS.values()],
        "glossary": glossary(),
        "sensors": {
            "names": [feature_name(i) for i in range(FEATURES * (1 + LOOKS_BACK.maximum))],
            "angles": SENSOR_ANGLES,
            "range": SENSOR_RANGE,
        },
        "car": {"radius": CAR_RADIUS, "top_speed": TOP_SPEED},
        "obstacle_radius": OBSTACLE_RADIUS,
        "lanes": LANES,
    }


def _level(level: Level) -> dict[str, Any]:
    return {
        "number": level.number,
        "name": level.name,
        "rivals": level.rivals,
        "lesson": level.lesson,
        "tracks": [_track(t, level) for t in level.tracks],
        "unseen_tracks": [_track(t, level) for t in level.unseen_tracks],
    }


def _track(track: Track, level: Level) -> dict[str, Any]:
    obstacles = []
    for obstacle in (*track.obstacles, *level.obstacles):
        station = round(obstacle.lap_share * STATIONS) % STATIONS
        obstacles.append(
            {
                "base": _points(track.centre[station][None])[0],
                "normal": [round(v, 4) for v in track.normal[station].tolist()],
                "side": obstacle.side,
                "sway": obstacle.sway,
                "period": obstacle.period,
            }
        )
    return {
        "name": track.name,
        "length": round(track.length),
        "centre": _points(track.centre),
        "left": _points(track.left_wall),
        "right": _points(track.right_wall),
        "obstacles": obstacles,
    }


def _points(points: Tensor) -> list[list[float]]:
    return [[round(v, 2) for v in point] for point in points.tolist()]
