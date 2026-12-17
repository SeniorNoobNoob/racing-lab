"""The levels. Each one adds a single difficulty to the one before."""

from __future__ import annotations

from dataclasses import dataclass, replace

from racing_lab.world.track import Obstacle, Track, oval, random_track, track_through, wavy

__all__ = ["ALL_COURSES", "LEVELS", "OBSTACLE_RADIUS", "Level"]

OBSTACLE_RADIUS = 1.3  # metres
TRAINING_SEEDS = range(100, 112)
UNSEEN_SEEDS = range(900, 908)
RANDOM_LEVEL = 6  # number of the first level without a course of its own
ALL_COURSES = 8  # number of the level that mixes the others


@dataclass(frozen=True)
class Level:
    """A task: tracks to train on, obstacles, and for level 6 tracks that training never sees."""

    number: int
    name: str
    lesson: str
    tracks: tuple[Track, ...]
    unseen_tracks: tuple[Track, ...] = ()
    obstacles: tuple[Obstacle, ...] = ()  # on all of its tracks, in addition to those a track brings along
    rivals: int = 0  # other cars on the same road

    def course_of(self, track: int) -> int | None:
        """Which level's course is this training track? Lap records are kept per course. None for random tracks."""
        if self.number == ALL_COURSES:
            return track + 1 if track < RANDOM_LEVEL - 1 else None
        return None if len(self.tracks) > 1 else self.number


# The list starts on a straight, because the first point becomes the start line.
HAIRPIN_CORNERS = [(-15, -28), (50, -28), (50, -4), (-12, -4), (-12, 18), (50, 18), (50, 42), (-50, 42), (-50, -28)]


def _levels() -> dict[int, Level]:
    simple, curves = oval(5.5), wavy(5.0)
    hairpins = track_through("Hairpins", HAIRPIN_CORNERS, 4.5, 6.0)
    standing = tuple(Obstacle((i + 0.5) / 6, side) for i, side in enumerate((2, -2, 1.5, -2, 2, -1.5)))
    moving = tuple(Obstacle((i + 0.5) / 5, 0, sway=2.5, period=7 + i) for i in range(5))
    training = tuple(random_track(seed, 4.5) for seed in TRAINING_SEEDS)
    unseen = tuple(random_track(seed, 4.5) for seed in UNSEEN_SEEDS)
    return {
        level.number: level
        for level in (
            Level(1, "Oval", "Left turns only. The car has to learn to steer and not to hit a wall.", (simple,)),
            Level(2, "Curves", "Left and right bends. Always steering the same way no longer works.", (curves,)),
            Level(
                3,
                "Hairpins",
                "Tight bends after long straights. Whoever does not brake in time runs out of grip.",
                (hairpins,),
            ),
            Level(
                4,
                "Obstacles",
                "The curves again, now with discs on the road. The fastest line is sometimes blocked.",
                (curves,),
                obstacles=standing,
            ),
            Level(
                5,
                "Moving obstacles",
                "The discs slide from side to side. The same spot can be free on one lap and blocked on the next.",
                (curves,),
                obstacles=moving,
            ),
            Level(
                6,
                "Unknown tracks",
                "Training uses 12 random tracks, the test uses 8 others. Did it learn to drive, or just learn "
                "these tracks by heart?",
                training,
                unseen_tracks=unseen,
            ),
            Level(
                7,
                "Traffic",
                "Four cars share the curves, see each other and can collide. Whoever drives into another car is out.",
                (curves,),
                rivals=3,
            ),
            Level(
                ALL_COURSES,
                "All courses",
                "Levels 1 to 5 and five random tracks at the same time. Harder, but the driver does not forget one "
                "course while it learns the next.",
                (
                    simple,
                    curves,
                    hairpins,
                    replace(curves, name="Obstacles", obstacles=standing),
                    replace(curves, name="Moving obstacles", obstacles=moving),
                    *training[: RANDOM_LEVEL - 1],  # half of the cars drive on them
                ),
                unseen_tracks=unseen,
            ),
        )
    }


LEVELS = _levels()
