"""The training camp: several approaches learn the same course with the same budget, one after the other.

Comparing algorithms is only fair if they had the same chances. Here they get the same course, the same goal, the
same seed and the same budget: either minutes of computing or simulated steps of driving.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from racing_lab.registry import APPROACHES
from racing_lab.training.config import ConfigError, RunConfig
from racing_lab.training.runs import RunRecorder, RunStore

__all__ = ["Budget", "Camp"]


@dataclass(frozen=True)
class Budget:
    """When a training is over. Exactly one of the two counts."""

    seconds: float | None = None
    steps: int | None = None

    def share(self, seconds: float, steps: int) -> float:
        """How much of the budget is used, 0 to 1."""
        return min(1.0, seconds / self.seconds if self.seconds else steps / self.steps)


class Camp:
    """At most one camp at a time, in its own thread."""

    def __init__(self, store: RunStore):
        self.store = store
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._pupils: list[dict[str, Any]] = []
        self._lock = threading.Lock()  # guards the pupils

    @property
    def is_running(self) -> bool:
        """Whether somebody is still training."""
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict[str, Any]:
        """Every pupil with its state: waiting, training, done, stopped or failed."""
        with self._lock:
            return {"running": self.is_running, "pupils": [dict(pupil) for pupil in self._pupils]}

    def start(self, configs: list[RunConfig], budget: Budget) -> None:
        """Train all of them in the background."""
        if self.is_running:
            raise ConfigError("A training camp is already running. Stop it first.")
        self._stop.clear()
        with self._lock:
            self._pupils = [
                {"approach": c.approach, "state": "waiting", "share": 0.0, "run": None, "best": None} for c in configs
            ]
        self._thread = threading.Thread(target=self._run, args=(configs, budget), name="camp", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """End it. What was trained so far stays saved."""
        self._stop.set()
        if self._thread:
            self._thread.join()

    def _run(self, configs: list[RunConfig], budget: Budget) -> None:
        for number, config in enumerate(configs):
            if self._stop.is_set():
                self._note(number, state="stopped")
                continue

            def note(number: int = number, **news: Any) -> None:
                self._note(number, **news)

            try:
                self._train(self.store.open(config), budget, note)
            except FloatingPointError:
                note(state="failed")
            except Exception:
                note(state="failed")
                for later in range(number + 1, len(configs)):
                    self._note(later, state="stopped")
                raise

    def _train(self, recorder: RunRecorder, budget: Budget, note: Callable[..., None]) -> None:
        trainer = recorder.trainer
        note(state="training", run=recorder.folder.name)
        recorder.test_drive(trainer.first_test())
        share = 0.0
        while share < 1 and not self._stop.is_set():
            recorder.update(trainer.advance())
            # Written rules do not learn. They come along as a yardstick, one update is enough.
            learns = bool(APPROACHES[trainer.config.approach].metrics)
            share = budget.share(trainer.seconds, trainer.approach.steps_driven) if learns else 1.0
            note(share=round(share, 3), best=recorder.best)
        recorder.test_drive(trainer.first_test())
        note(state="done" if share >= 1 else "stopped", best=recorder.best)

    def _note(self, number: int, **news: Any) -> None:
        with self._lock:
            self._pupils[number].update(news)
