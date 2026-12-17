"""Approach: linear regression. The smallest model there is: output = weights * input + bias.

Training is plain gradient descent, written out by hand:

    1. predict               prediction = inputs @ weights + bias
    2. measure the error     loss = average of (prediction - answer)²
    3. find the slope        how the loss changes when a weight changes
    4. step downhill         weights = weights - learning_rate * slope
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from racing_lab.approaches.base import Inspection, Setting, Workshop
from racing_lab.imitation.imitator import Imitator

__all__ = ["LinearImitator"]

STEPS_PER_UPDATE = 20


class LinearImitator(Imitator):
    """Linear regression fitted with gradient descent."""

    settings = (
        *Imitator.settings,
        Setting("learning_rate", "Learning rate", 0.2, 0.001, 3.0, "Size of one step downhill. Try 1.0: it explodes."),
    )

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        self.learning_rate = workshop.settings["learning_rate"]
        self.weights = np.zeros((self.inputs, 2), dtype=np.float32)
        self.bias = np.zeros(2, dtype=np.float32)

    def predict(self, seen: np.ndarray) -> np.ndarray:
        """Weighted sum of the sensor values."""
        return seen @ self.weights + self.bias

    def fit(self) -> None:
        """A few steps of gradient descent on all examples."""
        for _ in range(STEPS_PER_UPDATE):
            error = self.predict(self.seen) - self.shown
            # Derivative of error² is 2 * error, times the input that the weight belongs to.
            weight_slope = 2 * self.seen.T @ error / len(error)
            bias_slope = 2 * error.mean(0)
            self.weights -= self.learning_rate * weight_slope
            self.bias -= self.learning_rate * bias_slope
        # A learning rate that is too high makes the numbers grow without limit. Stop at a huge value, so the
        # app can still show what happened.
        self.weights = np.nan_to_num(self.weights, posinf=1e6, neginf=-1e6).clip(-1e6, 1e6)
        self.bias = np.nan_to_num(self.bias, posinf=1e6, neginf=-1e6).clip(-1e6, 1e6)

    def inspect(self, observation: Tensor) -> Inspection:
        """The model is its weights, so show them directly."""
        steering, throttle = self.act(observation[None])[0].tolist()
        return Inspection(
            action=(steering, throttle),
            explanation=[
                f"Each line is one weight. The whole model is these {self.weights.size} numbers and 2 biases."
            ],
            layers=[observation.tolist(), [steering, throttle]],
            weights=[self.weights.T.tolist()],
        )

    def export_state(self) -> dict[str, Tensor]:
        """Weights and biases."""
        return {"weights": torch.from_numpy(self.weights), "bias": torch.from_numpy(self.bias)}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore weights and biases."""
        self.weights = state["weights"].numpy()
        self.bias = state["bias"].numpy()
