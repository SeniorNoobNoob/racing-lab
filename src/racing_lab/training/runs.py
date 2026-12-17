"""Saved runs on disk. One folder per run:

run.json          configuration, learning curve and test results
replay-12.json    recorded test drives after update 12
model.pt          what the approach knew at the last test drive
best.pt           what it knew at its best test drive; this version races and is trained further
"""  # noqa: D205, D415

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from racing_lab.approaches.base import Approach
from racing_lab.registry import APPROACHES
from racing_lab.training.config import ConfigError, RunConfig
from racing_lab.training.evaluate import Evaluation
from racing_lab.training.trainer import Trainer, Update, build_approach
from racing_lab.world.levels import LEVELS

__all__ = ["RunError", "RunRecorder", "RunStore", "improve_records"]

RUN_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,80}")


class RunError(LookupError):
    """A saved run is missing or unreadable."""


def _write_json(path: Path, data: Any) -> None:
    """Write to a second file first, so a crash never leaves a half-written one."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), "utf-8")
    temporary.replace(path)


def quality(evaluation: dict[str, Any]) -> tuple[float, float, float]:
    """Compare test drives by this: first how many cars finish, then how fast, then how far they get."""
    known = evaluation["known"]
    return known["finished"], -(known["mean_lap"] or math.inf), known["progress"]


def best_laps(level: int, evaluation: dict[str, Any]) -> dict[int, float]:
    """The fastest lap of a test drive on every course it took place on: level number -> seconds."""
    laps = evaluation.get("best_laps") or [evaluation["known"]["best_lap"]]  # older runs only know one number
    courses = [LEVELS[level].course_of(track) for track in range(len(laps))]
    return {course: lap for course, lap in zip(courses, laps, strict=True) if course and lap}


class RunRecorder:
    """Writes one run while it happens. A run appears on disk with its first update."""

    def __init__(self, folder: Path, trainer: Trainer, saved: dict[str, Any] | None = None):
        """`saved` is what `RunStore.load` returned, if this run goes on."""
        self.folder = folder
        self.trainer = trainer
        self.history: list[dict[str, float | int]] = saved["history"] if saved else []
        self.evaluations: list[dict[str, Any]] = saved["evaluations"] if saved else []
        self.best: dict[str, Any] | None = saved and (saved.get("best") or self.evaluations[-1])

    def test_drive(self, evaluation: Evaluation) -> None:
        """Store a test drive and, once there was an update, everything else too."""
        summary = evaluation.summary()
        if self.evaluations and self.evaluations[-1]["update"] == summary["update"]:
            self.evaluations.pop()  # tested again after a break, without learning in between
        self.evaluations.append(summary)
        self.folder.mkdir(parents=True, exist_ok=True)
        _write_json(self.folder / f"replay-{evaluation.update}.json", [asdict(r) for r in evaluation.replays])
        if self.best is None or quality(summary) > quality(self.best):
            self.best = summary
            torch.save(self.trainer.knowledge(), self.folder / "best.pt")
        self.save()

    def update(self, update: Update) -> None:
        """Store the numbers of one update."""
        self.history.append(update.row())
        if update.evaluation:
            self.test_drive(update.evaluation)

    def save(self) -> None:
        """Write the summary and the model."""
        data = {
            "id": self.folder.name,
            "config": self.trainer.config.as_dict(),
            "history": self.history,
            "evaluations": self.evaluations,
            "best": self.best,
        }
        _write_json(self.folder / "run.json", data)
        state = {name: tensor.detach().cpu() for name, tensor in self.trainer.approach.export_state().items()}
        torch.save(state, self.folder / "model.pt")


class RunStore:
    """All runs in one folder."""

    def __init__(self, root: Path):
        self.root = root

    def new_folder(self, config: RunConfig) -> Path:
        """A free folder name made of time, approach and level."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}-{config.approach}-level{config.level}"
        folder, number = self.root / name, 2
        while folder.exists():
            folder, number = self.root / f"{name}-{number}", number + 1
        return folder

    def _folder(self, run_id: str) -> Path:
        # The id comes from the browser. Only plain names are allowed, so it cannot point outside `root`.
        if not RUN_ID.fullmatch(run_id) or not (self.root / run_id / "run.json").is_file():
            raise RunError("This run does not exist.")
        return self.root / run_id

    def list(self) -> list[dict[str, Any]]:
        """Short description of every readable run, newest first."""
        runs = []
        for path in sorted(self.root.glob("*/run.json"), reverse=True):
            try:
                data = json.loads(path.read_text("utf-8"))
                config = RunConfig.checked(data["config"])
            except (ValueError, KeyError):
                continue  # written by an older version or damaged; one bad run must not hide the others
            if data["history"]:
                runs.append(
                    {
                        "id": path.parent.name,
                        "config": config.as_dict(),
                        "updates": data["history"][-1]["update"],
                        "steps": data["history"][-1]["steps"],
                        "seconds": data["history"][-1]["seconds"],
                        "last": data["evaluations"][-1],
                        "best": data.get("best") or data["evaluations"][-1],
                    }
                )
        return runs

    def load(self, run_id: str) -> dict[str, Any]:
        """The full learning curve of one run."""
        return json.loads((self._folder(run_id) / "run.json").read_text("utf-8"))

    def replays(self, run_id: str, update: int) -> list[dict[str, Any]]:
        """The recorded test drives after one update."""
        path = self._folder(run_id) / f"replay-{update}.json"
        if not path.is_file():
            raise RunError("There is no recording for this update.")
        return json.loads(path.read_text("utf-8"))

    def model(self, run_id: str) -> dict[str, Tensor]:
        """What the approach knew at its best. Only plain tensors are read, never code."""
        folder = self._folder(run_id)
        best = folder / "best.pt"
        return torch.load(best if best.is_file() else folder / "model.pt", weights_only=True)

    def driver(self, run_id: str) -> tuple[RunConfig, Approach]:
        """The saved driver, ready to drive."""
        config = RunConfig.checked(self.load(run_id)["config"])
        approach = build_approach(config, torch.device("cpu"))
        approach.import_state(self.model(run_id))
        return config, approach

    def knowledge_for(self, config: RunConfig) -> dict[str, Tensor] | None:
        """What the driver that `config` wants to start from has learned. None if it starts from nothing."""
        if config.start_from is None:
            return None
        saved = RunConfig.checked(self.load(config.start_from)["config"])
        if saved.approach != config.approach:
            raise ConfigError("A saved driver can only be trained further with its own approach.")
        for setting in APPROACHES[config.approach].settings:
            if setting.fixed and saved.settings[setting.key] != config.settings[setting.key]:
                value = saved.settings[setting.key]
                raise ConfigError(f"This driver was built with “{setting.label}” at {value}. That cannot change now.")
        return self.model(config.start_from)

    def open(self, config: RunConfig, device: torch.device | None = None) -> RunRecorder:
        """Begin the training that `config` describes.

        A saved driver stays the same run as long as it stays on its course. On another course a new run branches
        off, and the old one keeps what it was.
        """
        knowledge = self.knowledge_for(config)
        saved = self.load(config.start_from) if config.start_from else None
        if not saved or saved["config"]["level"] != config.level:
            return RunRecorder(self.new_folder(config), Trainer(config, device, knowledge))
        same_run = replace(config, start_from=saved["config"].get("start_from"), seed=saved["config"]["seed"])
        trainer = Trainer(same_run, device, knowledge)
        last = saved["history"][-1]
        trainer.updates, trainer.seconds, trainer.approach.steps_driven = last["update"], last["seconds"], last["steps"]
        return RunRecorder(self._folder(config.start_from), trainer, saved)

    def records(self) -> dict[int, dict[str, Any]]:
        """The fastest lap ever driven in a test drive on every course, and by whom."""
        records: dict[int, dict[str, Any]] = {}
        for path in sorted(self.root.glob("*/run.json")):
            try:
                data = json.loads(path.read_text("utf-8"))
                config = RunConfig.checked(data["config"])
                for evaluation in data["evaluations"]:
                    improve_records(records, evaluation, config, path.parent.name)
            except (ValueError, KeyError):
                continue  # see `list`
        return records


def improve_records(
    records: dict[int, dict[str, Any]], evaluation: dict[str, Any], config: RunConfig, run_id: str
) -> None:
    """Enter the laps of one test drive into `records` where they are faster."""
    for course, lap in best_laps(config.level, evaluation).items():
        if course not in records or lap < records[course]["lap"]:
            records[course] = {"lap": lap, "run": run_id, "approach": config.approach, "update": evaluation["update"]}
