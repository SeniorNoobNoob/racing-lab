"""Approach: k nearest neighbours. Do not train at all, just remember everything.

    1. keep all examples
    2. for a new situation, find the k most similar remembered ones
    3. answer with the average of what the instructor did there

Adding data is free, but every single decision has to search the whole memory.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from racing_lab.approaches.base import Inspection, Option, Setting, Workshop
from racing_lab.imitation.imitator import Imitator

__all__ = ["NeighborImitator"]


class NeighborImitator(Imitator):
    """k-nearest-neighbour regression."""

    settings = (
        *Imitator.settings,
        Setting("k", "Neighbours (k)", 5, 1, 100, "With 1 it copies the single closest memory, mistakes included."),
    )

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        self.k = int(workshop.settings["k"])
        self.lesson_every = 1  # new memories are the only way this model can improve

    def fit(self) -> None:
        """Nothing to do: the examples are the model."""

    def _closest(self, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distances to the k most similar memories and their row numbers [rows, k], closest first."""
        distance = torch.cdist(torch.from_numpy(seen), torch.from_numpy(self.seen))
        closest = distance.topk(min(self.k, len(self.seen)), dim=1, largest=False)
        return closest.values.numpy(), closest.indices.numpy()

    def predict(self, seen: np.ndarray) -> np.ndarray:
        """Average the instructor's answers of the most similar situations."""
        if len(self.seen) == 0:
            return np.zeros((len(seen), 2), dtype=np.float32)
        return self.shown[self._closest(seen)[1]].mean(1)

    def inspect(self, observation: Tensor) -> Inspection:
        """Show which memories were used."""
        steering, throttle = self.act(observation[None])[0].tolist()
        options = []
        if len(self.seen):
            distances, rows = self._closest(observation[None].cpu().numpy())
            options = [
                Option(f"#{row}: steer {self.shown[row, 0]:+.2f}, throttle {self.shown[row, 1]:+.2f}", float(distance))
                for distance, row in zip(distances[0][:9], rows[0][:9], strict=True)
            ]
        return Inspection(
            action=(steering, throttle),
            explanation=[
                f"Compared with {len(self.seen):,} remembered situations, then averaged the closest {self.k}."
            ],
            options_title="Closest memories (smaller distance = more similar)",
            options=options,
        )

    def export_state(self) -> dict[str, Tensor]:
        """All remembered examples."""
        return {"seen": torch.from_numpy(self.seen), "shown": torch.from_numpy(self.shown)}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore the memories."""
        self.seen = state["seen"].numpy()
        self.shown = state["shown"].numpy()
