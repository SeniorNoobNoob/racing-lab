"""The neural networks used by REINFORCE, PPO and DQN. PyTorch computes the gradients here.

To see how gradients are computed by hand, read `imitation/network.py`.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from racing_lab.world.sensors import standardize

__all__ = ["GaussianDriver", "build_network", "look_inside"]

HIDDEN = 64  # neurons per hidden layer


class Standardize(nn.Module):
    """First layer of every network: brings the sensor values into a good range. Nothing in it is learned."""

    def forward(self, observations: Tensor) -> Tensor:
        """Centred and scaled observations."""
        return standardize(observations)


def build_network(inputs: int, outputs: int) -> nn.Sequential:
    """Two hidden layers with tanh activations. Without the activations it would only be a linear function."""
    return nn.Sequential(
        Standardize(),
        nn.Linear(inputs, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, outputs),
    )


@torch.no_grad()
def look_inside(network: nn.Sequential, observation: Tensor) -> tuple[list[list[float]], list[list[list[float]]]]:
    """The value of every neuron and the weights between the layers, for drawing the network."""
    layers = [observation.tolist()]
    weights = []
    signal = observation
    for part in network:
        signal = part(signal)
        if isinstance(part, nn.Linear):
            weights.append(part.weight.tolist())
            layers.append(signal.tolist())
        elif isinstance(part, nn.Tanh):
            layers[-1] = signal.tolist()  # show the neuron after its activation function
    return layers, weights


class GaussianDriver(nn.Module):
    """A network that answers with a probability instead of a fixed action.

    For steering and throttle it gives the middle of a bell curve, and `log_spread` sets the width. Training
    draws a random action from the curve, so the driver tries things out. A test drive uses the middle.
    Actions are squeezed into -1..1 with tanh afterwards; the probabilities refer to the value before that.
    """

    def __init__(self, inputs: int, spread: float):
        super().__init__()
        self.network = build_network(inputs, 2)
        with torch.no_grad():
            self.network[-1].weight *= 0.1  # start undecided instead of with strong random opinions
        self.log_spread = nn.Parameter(torch.full((2,), float(spread)).log())

    def forward(self, observations: Tensor) -> Normal:
        """The bell curves for steering and throttle."""
        return Normal(self.network(observations), self.log_spread.exp(), validate_args=False)

    def drive(self, observations: Tensor) -> Tensor:
        """The most likely action, without chance."""
        return torch.tanh(self.network(observations))
