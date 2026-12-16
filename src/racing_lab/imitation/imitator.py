"""What all imitation learners share: the lessons with the instructor and the split of the data.

    1. the instructor drives, and we write down "in this situation it did that"
    2. a quarter of the cars is set aside as validation data, which no model may learn from
    3. the model is fitted to the rest (this part differs, see the other files in this folder)
    4. optional: the student drives, the instructor says what it would have done, and that is added to the data

Step 4 is called DAgger. Without it a student only knows situations in which the instructor already drove
well. After its first small mistake it is somewhere it has never been, and errors pile up.
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np
import torch
from torch import Tensor

from racing_lab.approaches.base import Approach, Metric, Setting, Workshop
from racing_lab.world.demo_driver import demonstrate
from racing_lab.world.sensors import FEATURES

__all__ = ["Imitator"]

LESSON_STEPS = 60  # steps per lesson
VALIDATION_SHARE = 4  # every 4th car is validation data
MAX_EXAMPLES = 40_000  # the oldest examples are dropped beyond this
SHOWN_EXAMPLES = 1500  # examples used to measure the errors


class Imitator(Approach):
    """Base class: collects examples and measures errors. Subclasses fit a model to them."""

    settings = (
        Setting("cars", "Cars", 64, 8, 512, "Cars per lesson. More cars show more situations."),
        Setting(
            "corrections", "Corrections", 1, 0, 1, "1: the instructor also corrects the student (DAgger). 0: never."
        ),
        Setting("lesson_every", "Updates per lesson", 5, 1, 100, "How many updates pass until the next lesson."),
    )
    metrics = (
        Metric("training_error", "Training error", "Mean squared error on the examples the model learned from."),
        Metric(
            "validation_error",
            "Validation error",
            "The same on cars it never learned from. Much higher than the training error means overfitting.",
        ),
        Metric("examples", "Examples", "Number of situations with the instructor's answer."),
    )
    evaluate_every = 5
    pause_after = 200  # copying a teacher has an end, unlike trial and error

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.corrections = bool(options["corrections"])
        self.lesson_every = int(options["lesson_every"])
        self.race = workshop.build_race(int(options["cars"]))
        self.shuffle = np.random.default_rng(workshop.seed)
        self.seen = np.zeros((0, FEATURES), dtype=np.float32)  # the questions: what the car saw
        self.shown = np.zeros((0, 2), dtype=np.float32)  # the answers: what the instructor did
        self.validation_seen, self.validation_shown = self.seen, self.shown
        self.updates = 0
        self._wants_lesson = False

    @abstractmethod
    def fit(self) -> None:
        """Improve the model using `self.seen` and `self.shown`."""

    @abstractmethod
    def predict(self, seen: np.ndarray) -> np.ndarray:
        """The model's steering and throttle for each row of sensor values."""

    def prepare_story(self) -> None:
        """Take a lesson in the next update, so that there is something to see."""
        self._wants_lesson = True

    def _lesson(self, student_drives: bool) -> None:
        """Drive for a few seconds and write down the instructor's answer to every situation."""
        validation = (torch.arange(self.race.cars) % VALIDATION_SHARE == 0).numpy()
        agreements = []
        for _ in range(LESSON_STEPS):
            observations = self.race.observe()
            answer = demonstrate(self.race)
            guess = self.act(observations)
            result = self.race.step(guess if student_drives else answer)
            agreements.append(0.5 - (guess - answer).abs().amax(1))  # 0.5 = same answer, below 0 = far off
            self.race.restart(result.ended)
            seen, shown = observations.cpu().numpy(), answer.cpu().numpy()
            # Split by car, not by row: neighbouring moments of one car are nearly the same, so a random
            # split would leak the answers of the validation data into the training data.
            self.seen = np.concatenate((self.seen, seen[~validation]))[-MAX_EXAMPLES:]
            self.shown = np.concatenate((self.shown, shown[~validation]))[-MAX_EXAMPLES:]
            self.validation_seen = np.concatenate((self.validation_seen, seen[validation]))[-MAX_EXAMPLES:]
            self.validation_shown = np.concatenate((self.validation_shown, shown[validation]))[-MAX_EXAMPLES:]
        self.judgement = torch.stack(agreements)
        self.steps_driven += LESSON_STEPS * self.race.cars

    def _error(self, seen: np.ndarray, shown: np.ndarray) -> float:
        """Mean squared error on a random sample."""
        rows = self.shuffle.integers(len(seen), size=min(SHOWN_EXAMPLES, len(seen)))
        return float(np.mean((self.predict(seen[rows]) - shown[rows]) ** 2))

    def train_step(self) -> dict[str, float]:
        """Take a lesson if one is due, then improve the model."""
        if self.updates == 0:
            self._lesson(student_drives=False)
        elif self._wants_lesson or self.updates % self.lesson_every == 0:
            self._lesson(student_drives=self.corrections)
        self._wants_lesson = False
        self.fit()
        self.updates += 1
        return {
            "training_error": self._error(self.seen, self.shown),
            "validation_error": self._error(self.validation_seen, self.validation_shown),
            "examples": float(len(self.seen)),
        }

    def act(self, observations: Tensor) -> Tensor:
        """Do what the model thinks the instructor would do."""
        answer = self.predict(observations.cpu().numpy())
        return torch.from_numpy(answer.astype(np.float32)).to(self.device).clamp(-1, 1)
