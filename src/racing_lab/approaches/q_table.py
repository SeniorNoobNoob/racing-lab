"""Approach: Q-learning with a table. The purest form of learning by trial and error.

The table has one row per situation and one column per action. A cell holds Q: the total reward the driver
expects if it takes that action now and drives well afterwards. After every step the cell is corrected a bit:

    target = reward + discount * best Q of the next situation
    Q      = Q + learning_rate * (target - Q)

A table needs a limited number of rows, so the sensors are rounded into a few rough classes. That makes it
easy to understand and is also its weakness: situations in the same class get the same answer.
"""

from __future__ import annotations

import torch
from torch import Tensor

from racing_lab.approaches.base import (
    DISCRETE_ACTIONS,
    DISCRETE_NAMES,
    Approach,
    Inspection,
    Metric,
    Option,
    Setting,
    Workshop,
)
from racing_lab.world.car import TOP_SPEED
from racing_lab.world.sensors import SENSOR_ANGLES, SENSOR_RANGE

__all__ = ["QTable"]

ROLLOUT = 50  # steps per update

# Borders between the classes. Three borders make four classes.
AHEAD_BORDERS = (6.0, 11.0, 17.0, 25.0)  # metres of free road
SPEED_BORDERS = (4.0, 8.0, 12.0, 16.0)  # m/s
LEAN_BORDERS = (-0.45, -0.2, -0.06, 0.06, 0.2, 0.45)  # -1 = only space on the right, 1 = only on the left
SIDE_BORDERS = (-0.3, 0.3)
CLASSES = tuple(len(b) + 1 for b in (AHEAD_BORDERS, SPEED_BORDERS, LEAN_BORDERS, SIDE_BORDERS))
ROWS = CLASSES[0] * CLASSES[1] * CLASSES[2] * CLASSES[3]


def _pair(angle: int) -> tuple[int, int]:
    return SENSOR_ANGLES.index(angle), SENSOR_ANGLES.index(-angle)


def _lean(distance: Tensor, angle: int) -> Tensor:
    """Compare the space on the left and the right at one angle: -1 (all right) to 1 (all left)."""
    left, right = _pair(angle)
    return (distance[:, left] - distance[:, right]) / (distance[:, left] + distance[:, right]).clamp_min(1e-3)


class QTable(Approach):
    """Tabular Q-learning with an exploration rate that shrinks over time."""

    settings = (
        Setting("cars", "Cars", 128, 8, 1024, "Cars that gather experience at the same time, all using one table."),
        Setting("learning_rate", "Learning rate", 0.1, 0.005, 1.0, "How far one experience moves a cell."),
        Setting("discount", "Discount", 0.97, 0.5, 0.999, "How much later rewards count. 0.97 looks about 3 s ahead."),
        Setting("exploration", "Final exploration", 0.05, 0.0, 0.5, "Share of random actions after the first phase."),
        Setting("explore_updates", "Exploration phase", 120, 1, 2000, "Updates until exploration reaches its end."),
    )
    metrics = (
        Metric("surprise", "Surprise", "Average correction of a cell (TD error). Falls as predictions get better."),
        Metric("reward", "Reward per step", "Average reward while exploring. Should rise."),
        Metric("visited", "Table filled", "Share of cells tried at least once. Some situations never happen."),
        Metric("exploration", "Exploration", "Share of random actions right now."),
    )
    evaluate_every = 10

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.learning_rate = options["learning_rate"]
        self.discount = options["discount"]
        self.final_exploration = options["exploration"]
        self.explore_updates = options["explore_updates"]
        self.race = workshop.build_race(int(options["cars"]))
        self.actions = torch.tensor(DISCRETE_ACTIONS, device=self.device)
        self.table = torch.zeros(ROWS, len(DISCRETE_ACTIONS), device=self.device)
        self.visits = torch.zeros_like(self.table)
        self.updates = 0
        self.borders = [
            torch.tensor(b, device=self.device) for b in (AHEAD_BORDERS, SPEED_BORDERS, LEAN_BORDERS, SIDE_BORDERS)
        ]

    def row(self, observations: Tensor) -> Tensor:
        """Turn observations into table rows by rounding them into classes [cars]."""
        distance = observations[:, :-1] * SENSOR_RANGE
        values = (
            distance[:, SENSOR_ANGLES.index(0)],
            observations[:, -1] * TOP_SPEED,
            _lean(distance, 35),
            _lean(distance, 90),
        )
        row = torch.zeros(len(observations), dtype=torch.long, device=self.device)
        for value, borders, classes in zip(values, self.borders, CLASSES, strict=True):
            row = row * classes + torch.bucketize(value.contiguous(), borders)
        return row

    @property
    def exploration(self) -> float:
        """Start with only random actions and become steadily more serious."""
        progress = min(1.0, self.updates / self.explore_updates)
        return 1.0 + progress * (self.final_exploration - 1.0)

    def choose(self, row: Tensor) -> Tensor:
        """Epsilon-greedy: usually the best known action, sometimes a random one to discover something new."""
        best = self.table[row].argmax(1)
        anything = torch.randint(len(self.actions), best.shape, generator=self.random, device=self.device)
        explore = torch.rand(best.shape, generator=self.random, device=self.device) < self.exploration
        return torch.where(explore, anything, best)

    def train_step(self) -> dict[str, float]:
        """Drive for a while and correct the table after every single step."""
        surprise = reward = 0.0
        errors = []
        row = self.row(self.race.observe())
        for _ in range(ROLLOUT):
            action = self.choose(row)
            result = self.race.step(self.actions[action])
            next_row = self.row(self.race.observe())

            # After a crash there is no future, so only the reward itself counts.
            future = self.table[next_row].amax(1) * ~result.crashed
            error = result.reward + self.discount * future - self.table[row, action]
            self._correct(row, action, error)

            errors.append(error)
            surprise += float(error.abs().mean())
            reward += float(result.reward.mean())
            self.race.restart(result.ended)
            row = self.row(self.race.observe()) if result.ended.any() else next_row
        self.judgement = torch.stack(errors)
        self.updates += 1
        self.steps_driven += ROLLOUT * self.race.cars
        return {
            "surprise": surprise / ROLLOUT,
            "reward": reward / ROLLOUT,
            "visited": float((self.visits > 0).float().mean()),
            "exploration": self.exploration,
        }

    def _correct(self, row: Tensor, action: Tensor, error: Tensor) -> None:
        """Move each visited cell towards its target. Cars in the same cell share one averaged correction."""
        cell = row * len(self.actions) + action
        total = torch.zeros(self.table.numel(), device=self.device).index_add_(0, cell, error)
        count = torch.zeros_like(total).index_add_(0, cell, torch.ones_like(error))
        self.table += self.learning_rate * (total / count.clamp_min(1)).view_as(self.table)
        self.visits += count.view_as(self.visits)

    def act(self, observations: Tensor) -> Tensor:
        """Look up the best action."""
        return self.actions[self.table[self.row(observations)].argmax(1)]

    def values(self, observations: Tensor) -> Tensor:
        """The best Q of each situation."""
        return self.table[self.row(observations)].amax(1)

    def inspect(self, observation: Tensor) -> Inspection:
        """Show the table row that belongs to this situation."""
        row = int(self.row(observation[None])[0])
        values = self.table[row].tolist()
        best = int(self.table[row].argmax())
        visits = int(self.visits[row].sum())
        return Inspection(
            action=DISCRETE_ACTIONS[best],
            explanation=[f"This situation is row {row} of {ROWS}. The cars have been here {visits:,} times."],
            options_title="Expected reward per action (Q)",
            options=[Option(n, v, i == best) for i, (n, v) in enumerate(zip(DISCRETE_NAMES, values, strict=True))],
            value=values[best],
        )

    def export_state(self) -> dict[str, Tensor]:
        """The table, the visit counts and the number of updates."""
        return {"table": self.table, "visits": self.visits, "updates": torch.tensor(self.updates)}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore the table."""
        self.table = state["table"].to(self.device)
        self.visits = state["visits"].to(self.device)
        self.updates = int(state["updates"])
