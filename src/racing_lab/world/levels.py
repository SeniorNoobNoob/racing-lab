"""The levels. Each one adds a single difficulty to the one before."""

from __future__ import annotations

from dataclasses import dataclass

from racing_lab.world.track import Track, oval, random_track, track_through, wavy

__all__ = ["LEVELS", "OBSTACLE_RADIUS", "Level", "Obstacle"]

OBSTACLE_RADIUS = 1.3  # metres
TRAINING_SEEDS = range(100, 112)
UNSEEN_SEEDS = range(900, 908)


@dataclass(frozen=True)
class Obstacle:
    """A disc on the road. With `sway` it slides from side to side."""

    lap_share: float  # position along the lap, 0 to 1
    side: float  # metres from the centre line, positive is left
    sway: float = 0.0  # metres to each side of that
    period: float = 8.0  # seconds for one full swing


@dataclass(frozen=True)
class Level:
    """A task: tracks to train on, obstacles, and for level 6 tracks that training never sees."""

    number: int
    name: str
    lesson: str
    tracks: tuple[Track, ...]
    unseen_tracks: tuple[Track, ...] = ()
    obstacles: tuple[Obstacle, ...] = ()
    rivals: int = 0  # other cars on the same road


# The list starts on a straight, because the first point becomes the start line.
HAIRPIN_CORNERS = [(-15, -28), (50, -28), (50, -4), (-12, -4), (-12, 18), (50, 18), (50, 42), (-50, 42), (-50, -28)]


def _levels() -> dict[int, Level]:
    curves = wavy(5.0)
    return {
        level.number: level
        for level in (
            Level(1, "Oval", "Left turns only. The car has to learn to steer and not to hit a wall.", (oval(5.5),)),
            Level(2, "Curves", "Left and right bends. Always steering the same way no longer works.", (curves,)),
            Level(
                3,
                "Hairpins",
                "Tight bends after long straights. Whoever does not brake in time runs out of grip.",
                (track_through("Hairpins", HAIRPIN_CORNERS, 4.5, 6.0),),
            ),
            Level(
                4,
                "Obstacles",
                "The curves again, now with discs on the road. The fastest line is sometimes blocked.",
                (curves,),
                obstacles=tuple(Obstacle((i + 0.5) / 6, side) for i, side in enumerate((2, -2, 1.5, -2, 2, -1.5))),
            ),
            Level(
                5,
                "Moving obstacles",
                "The discs slide from side to side. The same spot can be free on one lap and blocked on the next.",
                (curves,),
                obstacles=tuple(Obstacle((i + 0.5) / 5, 0, sway=2.5, period=7 + i) for i in range(5)),
            ),
            Level(
                6,
                "Unknown tracks",
                "Training uses 12 random tracks, the test uses 8 others. Did it learn to drive, or just learn "
                "these tracks by heart?",
                tuple(random_track(seed, 4.5) for seed in TRAINING_SEEDS),
                unseen_tracks=tuple(random_track(seed, 4.5) for seed in UNSEEN_SEEDS),
            ),
            Level(
                7,
                "Traffic",
                "Four cars share the curves, see each other and can collide. Whoever drives into another car is out.",
                (curves,),
                rivals=3,
            ),
        )
    }


LEVELS = _levels()
