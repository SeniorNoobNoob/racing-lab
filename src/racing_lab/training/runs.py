"""Saved runs on disk. One folder per run:

run.json          configuration, learning curve and test results
replay-12.json    recorded test drives after update 12
model.pt          what the approach knew at the last test drive
"""  # noqa: D205, D415

from __future__ import annotations

import json
import re
from dataclasses import asdict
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

__all__ = ["RunError", "RunRecorder", "RunStore"]

RUN_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,80}")


class RunError(LookupError):
    """A saved run is missing or unreadable."""


def _write_json(path: Path, data: Any) -> None:
    """Write to a second file first, so a crash never leaves a half-written one."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), "utf-8")
    temporary.replace(path)


class RunRecorder:
    """Writes one run while it happens. A run appears on disk with its first update."""

    def __init__(self, folder: Path, trainer: Trainer):
        self.folder = folder
        self.trainer = trainer
        self.history: list[dict[str, float | int]] = []
        self.evaluations: list[dict[str, Any]] = []

    def test_drive(self, evaluation: Evaluation) -> None:
        """Store a test drive and, once there was an update, everything else too."""
        self.evaluations.append(evaluation.summary())
        self.folder.mkdir(parents=True, exist_ok=True)
        _write_json(self.folder / f"replay-{evaluation.update}.json", [asdict(r) for r in evaluation.replays])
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
        """What the approach had learned. Only plain tensors are read, never code."""
        return torch.load(self._folder(run_id) / "model.pt", weights_only=True)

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
