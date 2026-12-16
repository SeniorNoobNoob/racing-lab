"""Approach: a neural network with backpropagation written out by hand. No PyTorch, only NumPy.

This file is the place to understand how networks learn. `Network` has three methods worth reading slowly:

    forward   inputs -> layer -> layer -> output, remembering every intermediate result
    backward  walks back from the error to every weight with the chain rule
    descend   moves every weight a small step downhill

PyTorch does exactly the same in the other approaches, just automatically. A test compares both.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from racing_lab.approaches.base import Inspection, Metric, Setting, Workshop
from racing_lab.imitation.imitator import Imitator
from racing_lab.world.sensors import FEATURES

__all__ = ["Network", "NetworkImitator"]


class Network:
    """A fully connected network with tanh after every hidden layer."""

    def __init__(self, sizes: tuple[int, ...], random: np.random.Generator):
        # Small random start values. All zeros would make all neurons of a layer identical forever.
        self.weights = [
            random.normal(0, 1 / np.sqrt(before), (before, after)).astype(np.float32)
            for before, after in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        self.biases = [np.zeros(after, dtype=np.float32) for after in sizes[1:]]
        self.velocity = [np.zeros_like(p) for p in self.weights + self.biases]

    def forward(self, inputs: np.ndarray) -> list[np.ndarray]:
        """Compute layer by layer. Returns the values of all layers; the last one is the prediction."""
        layers = [inputs]
        for i, (weights, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            total = layers[-1] @ weights + bias
            is_output = i == len(self.weights) - 1
            layers.append(total if is_output else np.tanh(total))
        return layers

    def backward(self, layers: list[np.ndarray], answers: np.ndarray) -> list[np.ndarray]:
        """The slope of the mean squared error for every weight and bias, found from back to front."""
        weight_slopes: list[np.ndarray] = []
        bias_slopes: list[np.ndarray] = []
        # Blame of the output neurons: the derivative of the mean of (prediction - answer)².
        blame = 2 * (layers[-1] - answers) / answers.size
        for i in reversed(range(len(self.weights))):
            # A weight's slope = value coming in (layer i) times the blame of the neuron it leads to.
            weight_slopes.insert(0, layers[i].T @ blame)
            bias_slopes.insert(0, blame.sum(0))
            if i > 0:
                # Pass the blame back through the weights, then through tanh, whose derivative is 1 - tanh².
                blame = (blame @ self.weights[i].T) * (1 - layers[i] ** 2)
        return weight_slopes + bias_slopes

    def descend(self, slopes: list[np.ndarray], learning_rate: float, momentum: float) -> None:
        """One step downhill. Momentum keeps part of the last step, like a ball that rolls on."""
        for i, (parameter, slope) in enumerate(zip(self.weights + self.biases, slopes, strict=True)):
            self.velocity[i] = momentum * self.velocity[i] - learning_rate * slope
            parameter += self.velocity[i]  # changes the array in place, so self.weights sees it too


class NetworkImitator(Imitator):
    """Neural network regression with stochastic gradient descent."""

    settings = (
        *Imitator.settings,
        Setting("learning_rate", "Learning rate", 0.05, 0.0001, 2.0, "Size of one step downhill. Too high explodes."),
        Setting("momentum", "Momentum", 0.9, 0.0, 0.99, "Share of the last step that is kept."),
        Setting("batch", "Batch size", 64, 4, 1024, "Examples per step. Small batches are noisy but quick."),
        Setting("neurons", "Neurons per layer", 32, 2, 128, "Size of both hidden layers. Try 2: it underfits."),
    )
    metrics = (
        *Imitator.metrics,
        Metric(
            "slope", "Slope size", "Length of the gradient. Near zero means flat ground: learning is done or stuck."
        ),
    )

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.learning_rate = options["learning_rate"]
        self.momentum = options["momentum"]
        self.batch = int(options["batch"])
        neurons = int(options["neurons"])
        self.network = Network((FEATURES, neurons, neurons, 2), self.shuffle)
        self.slope_size = 0.0

    def fit(self) -> None:
        """One epoch: see every example once, in random order and in small batches."""
        order = self.shuffle.permutation(len(self.seen))
        sizes = []
        for start in range(0, len(order), self.batch):
            rows = order[start : start + self.batch]
            layers = self.network.forward(self.seen[rows])
            slopes = self.network.backward(layers, self.shown[rows])
            length = float(np.sqrt(sum((s**2).sum() for s in slopes)))
            if not np.isfinite(length):
                raise FloatingPointError(
                    "The network exploded: the loss is no longer a number. Lower the learning rate."
                )
            self.network.descend(slopes, self.learning_rate, self.momentum)
            sizes.append(length)
        self.slope_size = float(np.mean(sizes))

    def train_step(self) -> dict[str, float]:
        """Report the size of the gradient in addition to the errors."""
        return super().train_step() | {"slope": self.slope_size}

    def predict(self, seen: np.ndarray) -> np.ndarray:
        """Run the network forwards."""
        return self.network.forward(seen)[-1]

    def inspect(self, observation: Tensor) -> Inspection:
        """Show every neuron and weight."""
        layers = [layer[0].tolist() for layer in self.network.forward(observation[None].cpu().numpy())]
        steering, throttle = self.act(observation[None])[0].tolist()
        layers[-1] = [steering, throttle]
        return Inspection(
            action=(steering, throttle),
            explanation=["All of this is plain NumPy. Open the Code panel to see how the weights are found."],
            layers=layers,
            weights=[weights.T.tolist() for weights in self.network.weights],
        )

    def export_state(self) -> dict[str, Tensor]:
        """All weights and biases."""
        parameters = self.network.weights + self.network.biases
        return {f"parameter{i}": torch.from_numpy(p.copy()) for i, p in enumerate(parameters)}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore all weights and biases."""
        parameters = [state[f"parameter{i}"].numpy() for i in range(len(state))]
        half = len(parameters) // 2
        self.network.weights, self.network.biases = parameters[:half], parameters[half:]
