"""Approach: DQN (deep Q-network). Q-learning, but a neural network replaces the table.

The network reads the exact sensor values and estimates Q for all nine actions at once. Similar situations
get similar answers, so nothing has to be rounded. That makes learning unstable, which two tricks repair:

    replay memory   learn from random old experiences instead of the last, very similar ones
    target network  compute the targets with a slowly following copy, so the goal does not move all the time

It also uses "double" Q-learning: one network picks the next action, the other one judges it. Otherwise the
estimates become too optimistic.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor

from racing_lab.approaches.base import (
    DISCRETE_ACTIONS,
    DISCRETE_NAMES,
    LOOKS_BACK,
    Approach,
    Inspection,
    Metric,
    Option,
    Setting,
    Workshop,
)
from racing_lab.approaches.networks import build_network, look_inside

__all__ = ["Dqn", "ReplayMemory"]

BATCH = 256  # experiences per gradient step
DRIVE_STEPS = 32  # steps per update; there is one gradient step after each of them


class ReplayMemory:
    """Remembers the last `capacity` experiences. When it is full, new ones overwrite the oldest."""

    def __init__(self, capacity: int, inputs: int, device: torch.device, action: Tensor | None = None):
        """`action` is an example of one action if it is not the number of a choice."""
        action = torch.tensor(0) if action is None else action
        self.capacity = capacity
        self.filled = 0
        self.next_slot = 0
        self.columns = (
            torch.zeros(capacity, inputs, device=device),  # what the driver saw
            torch.zeros(capacity, *action.shape, dtype=action.dtype, device=device),  # which action it took
            torch.zeros(capacity, device=device),  # the reward
            torch.zeros(capacity, inputs, device=device),  # what it saw next
            torch.zeros(capacity, dtype=torch.bool, device=device),  # whether it crashed
        )

    def add(self, *experience: Tensor) -> None:
        """Store one experience per car."""
        count = len(experience[0])
        slots = (self.next_slot + torch.arange(count, device=experience[0].device)) % self.capacity
        for column, values in zip(self.columns, experience, strict=True):
            column[slots] = values
        self.next_slot = (self.next_slot + count) % self.capacity
        self.filled = min(self.capacity, self.filled + count)

    def sample(self, count: int, random: torch.Generator) -> tuple[Tensor, ...]:
        """Draw random experiences."""
        rows = torch.randint(self.filled, (count,), generator=random, device=random.device)
        return tuple(column[rows] for column in self.columns)


class Dqn(Approach):
    """Double DQN with replay memory and a target network."""

    settings = (
        Setting("cars", "Cars", 64, 8, 1024, "Cars that gather experience at the same time."),
        Setting("learning_rate", "Learning rate", 0.0015, 0.00001, 0.05, "Size of one step downhill."),
        Setting("discount", "Discount", 0.98, 0.5, 0.999, "How much later rewards count. 0.98 looks about 5 s ahead."),
        Setting("memory", "Replay memory", 100_000, 1000, 500_000, "How many experiences are remembered."),
        Setting("follow", "Target follow rate", 0.01, 0.001, 1.0, "How fast the target network follows. 1 = no copy."),
        Setting("exploration", "Final exploration", 0.05, 0.0, 0.5, "Share of random actions after the first phase."),
        Setting("explore_updates", "Exploration phase", 80, 1, 2000, "Updates until exploration reaches its end."),
        LOOKS_BACK,
    )
    metrics = (
        Metric("loss", "Prediction error", "Gap between Q and its target. May rise, because targets keep moving."),
        Metric("reward", "Reward per step", "Average reward while exploring. Should rise."),
        Metric("q", "Average Q", "Reward the network expects. If it grows without limit, learning is unstable."),
        Metric("exploration", "Exploration", "Share of random actions right now."),
        Metric("memory", "Memory filled", "Share of the replay memory in use."),
    )
    evaluate_every = 10

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.discount = options["discount"]
        self.follow = options["follow"]
        self.final_exploration = options["exploration"]
        self.explore_updates = options["explore_updates"]
        self.race = workshop.build_race(int(options["cars"]))
        self.actions = torch.tensor(DISCRETE_ACTIONS, device=self.device)
        self.network = build_network(self.inputs, len(DISCRETE_ACTIONS)).to(self.device)
        self.target = copy.deepcopy(self.network)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=options["learning_rate"])
        self.memory = ReplayMemory(max(int(options["memory"]), self.race.cars), self.inputs, self.device)
        self.updates = 0

    @property
    def exploration(self) -> float:
        """Start with only random actions and become steadily more serious."""
        progress = min(1.0, self.updates / self.explore_updates)
        return 1.0 + progress * (self.final_exploration - 1.0)

    @torch.no_grad()
    def _drive(self) -> tuple[Tensor, Tensor]:
        """One step with every car. Goes into the memory. Returns the rewards and how surprising they were."""
        observations = self.race.observe()
        q = self.network(observations)
        best = q.argmax(1)
        anything = torch.randint(len(self.actions), best.shape, generator=self.random, device=self.device)
        explore = torch.rand(best.shape, generator=self.random, device=self.device) < self.exploration
        action = torch.where(explore, anything, best)
        result = self.race.step(self.actions[action])
        next_observations = self.race.observe()
        self.memory.add(observations, action, result.reward, next_observations, result.crashed)
        self.race.restart(result.ended)
        future = self.target(next_observations).amax(1) * ~result.crashed
        surprise = result.reward + self.discount * future - q[self.race.rows, action]
        return result.reward, surprise

    def _learn(self) -> tuple[Tensor, Tensor]:
        """One gradient step on random memories. Returns the loss and the average Q."""
        observations, action, reward, next_observations, crashed = self.memory.sample(BATCH, self.random)
        with torch.no_grad():
            next_action = self.network(next_observations).argmax(1, keepdim=True)
            next_q = self.target(next_observations).gather(1, next_action).squeeze(1)
            goal = reward + self.discount * next_q * ~crashed
        q = self.network(observations).gather(1, action[:, None]).squeeze(1)
        # Huber loss: squared for small errors, but a single crash cannot produce a giant gradient.
        loss = torch.nn.functional.smooth_l1_loss(q, goal)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
        self.optimizer.step()
        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.network.parameters(), strict=True):
                slow += self.follow * (fast - slow)
        return loss.detach(), q.detach().mean()

    def train_step(self) -> dict[str, float]:
        """Alternate between driving and learning."""
        rewards, surprises, results = [], [], []
        for _ in range(DRIVE_STEPS):
            reward, surprise = self._drive()
            rewards.append(reward.mean())
            surprises.append(surprise)
            results.append(torch.stack(self._learn()))
        self.judgement = torch.stack(surprises)
        self.updates += 1
        self.steps_driven += DRIVE_STEPS * self.race.cars
        loss, q = torch.stack(results).mean(0).tolist()
        return {
            "loss": loss,
            "reward": float(torch.stack(rewards).mean()),
            "q": q,
            "exploration": self.exploration,
            "memory": self.memory.filled / self.memory.capacity,
        }

    @torch.no_grad()
    def act(self, observations: Tensor) -> Tensor:
        """The action with the highest expected reward."""
        return self.actions[self.network(observations).argmax(1)]

    @torch.no_grad()
    def values(self, observations: Tensor) -> Tensor:
        """The best Q of each situation."""
        return self.network(observations).amax(1)

    def inspect(self, observation: Tensor) -> Inspection:
        """Show the network and its nine estimates."""
        layers, weights = look_inside(self.network, observation)
        values = layers[-1]
        best = max(range(len(values)), key=values.__getitem__)
        return Inspection(
            action=DISCRETE_ACTIONS[best],
            explanation=[f"Best guess: “{DISCRETE_NAMES[best]}” is worth {values[best]:.2f} points from here."],
            options_title="Expected reward per action (Q)",
            options=[Option(n, v, i == best) for i, (n, v) in enumerate(zip(DISCRETE_NAMES, values, strict=True))],
            layers=layers,
            weights=weights,
            value=values[best],
        )

    def export_state(self) -> dict[str, Tensor]:
        """The weights of the main network."""
        return dict(self.network.state_dict())

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore the network and copy it to the target network. Memory and optimizer start fresh."""
        self.network.load_state_dict(state)
        self.target.load_state_dict(state)
        self.updates = int(self.explore_updates)  # it already knows something, so no long phase of random driving
