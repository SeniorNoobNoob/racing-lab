"""What every approach has in common.

The trainer, the web app and the tests only know this interface. To add an approach, subclass `Approach`,
fill in the five methods, list the class in `registry.py` and write a lesson in `lessons/<id>.toml`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import torch
from torch import Tensor

from racing_lab.world.race import Race
from racing_lab.world.sensors import FEATURES

__all__ = [
    "DISCRETE_ACTIONS",
    "DISCRETE_NAMES",
    "LOOKS_BACK",
    "Approach",
    "Inspection",
    "Metric",
    "Option",
    "Setting",
    "Workshop",
]

# Value-based learners cannot choose "steer 0.37". They pick one of these nine combinations instead.
_STEERING = ((1.0, "left"), (0.0, "straight"), (-1.0, "right"))
_THROTTLE = ((1.0, "gas"), (0.0, "roll"), (-1.0, "brake"))
DISCRETE_ACTIONS = tuple((steering, throttle) for steering, _ in _STEERING for throttle, _ in _THROTTLE)
DISCRETE_NAMES = tuple(f"{steering} + {throttle}" for _, steering in _STEERING for _, throttle in _THROTTLE)


@dataclass(frozen=True)
class Setting:
    """A hyperparameter: a number you choose before training, which the model does not learn."""

    key: str
    label: str
    default: float
    minimum: float
    maximum: float
    explanation: str
    fixed: bool = False  # part of the driver's shape, so it cannot change when a saved driver is trained further

    @property
    def is_whole(self) -> bool:
        """Whether only whole numbers make sense."""
        return isinstance(self.default, int)


# Shared by every approach that can take more inputs. The race does the remembering.
LOOKS_BACK = Setting(
    "looks_back",
    "Looks back",
    0,
    0,
    4,
    "Earlier moments to compare with, 0.5 s apart. 0 sees only now, 1 shows what moves, more is harder to learn.",
    fixed=True,
)


@dataclass(frozen=True)
class Metric:
    """A number reported after every update, with what it means and which way it should move."""

    key: str
    label: str
    explanation: str


@dataclass(frozen=True)
class Option:
    """One of several choices a driver weighed up, for example an action and its expected reward."""

    label: str
    value: float
    chosen: bool = False


@dataclass(frozen=True)
class Inspection:
    """A look inside the driver's head for one situation. Parts that an approach does not have stay empty."""

    action: tuple[float, float]
    explanation: list[str] = field(default_factory=list)
    options_title: str = ""
    options: list[Option] = field(default_factory=list)
    layers: list[list[float]] = field(default_factory=list)  # neuron values, input layer first
    weights: list[list[list[float]]] = field(default_factory=list)  # between those layers, [to][from]
    # For networks whose connections skip layers: (from, to, weight), neurons counted through all layers in order.
    links: list[tuple[int, int, float]] = field(default_factory=list)
    value: float | None = None  # expected future reward


@dataclass(frozen=True)
class Workshop:
    """Everything an approach needs to start: a way to build races, its settings, a seed and a device."""

    build_race: Callable[[int], Race]  # number of cars -> a race on the training tracks
    settings: dict[str, float]
    seed: int
    device: torch.device


class Approach(ABC):
    """One way of learning to drive."""

    settings: ClassVar[tuple[Setting, ...]] = ()
    metrics: ClassVar[tuple[Metric, ...]] = ()
    evaluate_every: ClassVar[int] = 10  # updates between two test drives
    pause_after: ClassVar[int] = 1000  # updates after which the app pauses, so a forgotten run ends
    race: Race  # where this approach gathers its experience

    def __init__(self, workshop: Workshop):
        self.device = workshop.device
        self.random = torch.Generator(workshop.device).manual_seed(workshop.seed)
        self.looks_back = int(workshop.settings.get(LOOKS_BACK.key, 0))
        self.inputs = FEATURES * (1 + self.looks_back)  # numbers in one observation
        self.judgement: Tensor | None = None  # [steps, cars]: how good each decision of the last update was
        self.steps_driven = 0  # total simulated steps used so far, the fair way to compare approaches

    @abstractmethod
    def train_step(self) -> dict[str, float]:
        """Do one update and return its metrics."""

    @abstractmethod
    def act(self, observations: Tensor) -> Tensor:
        """The best known steering and throttle for each observation, without any random exploration."""

    def prepare_story(self) -> None:  # noqa: B027 (most approaches have nothing to prepare)
        """Called before an update that is going to be explained. Such an update should include driving."""

    def values(self, observations: Tensor) -> Tensor | None:
        """Expected future reward for each observation, or None if the approach does not estimate it."""
        return None

    @abstractmethod
    def inspect(self, observation: Tensor) -> Inspection:
        """Explain the decision for a single observation [inputs]."""

    @abstractmethod
    def export_state(self) -> dict[str, Tensor]:
        """Everything that was learned, as named tensors."""

    @abstractmethod
    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore what `export_state` returned."""
