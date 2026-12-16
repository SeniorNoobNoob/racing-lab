"""Approach: PPO (proximal policy optimization), the workhorse of modern reinforcement learning.

Two networks work together:

    actor   decides how to drive (like in REINFORCE)
    critic  predicts how much reward is still to come from a situation

    1. drive for a short while with the current actor
    2. compare what happened with what the critic expected: the "advantage" of every action
    3. make actions with a positive advantage more likely, but clip changes that are too large
    4. teach the critic to predict better
    5. repeat 3 and 4 a few times on the same data, then throw it away

The formulas follow the Circle Dot project this lab grew out of.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from racing_lab.approaches.base import Approach, Inspection, Metric, Setting, Workshop
from racing_lab.approaches.networks import GaussianDriver, build_network, look_inside
from racing_lab.world.sensors import FEATURES

__all__ = ["Ppo", "advantages"]

BATCH = 2048  # experiences per gradient step
CRITIC_WEIGHT = 0.5  # how much the critic's error counts next to the actor's
MAX_GRADIENT = 0.5  # longer gradients are shortened to this length


def advantages(rewards: Tensor, values: Tensor, ended: Tensor, last_value: Tensor, discount: float, trust: float):
    """Generalized advantage estimation: how much better did it go than the critic expected? [steps, cars].

    `error` is the surprise of a single step. `trust` (lambda) decides how many later surprises are added on
    top: 0 believes only the critic, 1 believes only what really happened.
    """
    result = torch.zeros_like(rewards)
    next_value, future = last_value, torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        goes_on = (~ended[t]).float()
        error = rewards[t] + discount * goes_on * next_value - values[t]
        future = error + discount * trust * goes_on * future
        result[t] = future
        next_value = values[t]
    return result


@dataclass(frozen=True)
class Rollout:
    """Experience of one update, flattened to one row per decision."""

    observations: Tensor
    raw_actions: Tensor
    log_probability: Tensor  # of the action, at the time it was taken
    advantage: Tensor
    returns: Tensor  # what the critic should have predicted
    mean_reward: float


class Ppo(Approach):
    """PPO-Clip with separate actor and critic networks."""

    settings = (
        Setting("cars", "Cars", 256, 16, 2048, "Cars that gather experience at the same time."),
        Setting("rollout", "Steps per update", 32, 8, 256, "How long the cars drive before the networks learn."),
        Setting("learning_rate", "Learning rate", 0.002, 0.00001, 0.05, "Size of one step downhill."),
        Setting("discount", "Discount", 0.98, 0.5, 0.999, "How much later rewards count. 0.98 looks about 5 s ahead."),
        Setting("trust", "Lambda", 0.95, 0.0, 1.0, "0 believes the critic, 1 believes what really happened."),
        Setting("clip", "Clip range", 0.2, 0.02, 1.0, "How far one update may change an action's probability."),
        Setting(
            "passes", "Passes over the data", 6, 1, 20, "How often each experience is reused before it is dropped."
        ),
        Setting("curiosity", "Entropy bonus", 0.01, 0.0, 0.1, "Small reward for staying random, so it keeps trying."),
        Setting("spread", "Start spread", 0.7, 0.05, 2.0, "How random the actions are at the beginning."),
    )
    metrics = (
        Metric("reward", "Reward per step", "Average reward while trying things out. Should rise."),
        Metric("critic_loss", "Critic error", "How wrong the critic's predictions are. Rises when driving changes."),
        Metric(
            "explained",
            "Critic quality",
            "1 = predicts perfectly, 0 = guessing. Drops once all cars drive alike, as little is left to predict.",
        ),
        Metric("clipped", "Clipped", "Share of changes that hit the limit. Above 0.3, updates are too greedy."),
        Metric("spread", "Randomness", "Width of the bell curves. Falls as the driver becomes sure of itself."),
    )
    evaluate_every = 10

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.rollout = int(options["rollout"])
        self.discount = options["discount"]
        self.trust = options["trust"]
        self.clip = options["clip"]
        self.passes = int(options["passes"])
        self.curiosity = options["curiosity"]
        self.race = workshop.build_race(int(options["cars"]))
        self.actor = GaussianDriver(FEATURES, options["spread"]).to(self.device)
        self.critic = build_network(FEATURES, 1).to(self.device)
        self.parameters = [*self.actor.parameters(), *self.critic.parameters()]
        self.optimizer = torch.optim.Adam(self.parameters, lr=options["learning_rate"])

    def _expect(self, observations: Tensor) -> Tensor:
        return self.critic(observations).squeeze(-1)

    @torch.no_grad()
    def collect(self) -> Rollout:
        """Steps 1 and 2: drive with the current actor, then compute the advantages."""
        diary = []
        earned = []  # rewards as the world gave them, for the chart
        for _ in range(self.rollout):
            observations = self.race.observe()
            curve = self.actor(observations)
            raw = curve.mean + curve.stddev * torch.randn(curve.mean.shape, generator=self.random, device=self.device)
            result = self.race.step(torch.tanh(raw))

            # Running out of time is not the driver's fault: add what the critic expects would have followed.
            reward = result.reward
            earned.append(reward.mean())
            if result.timed_out.any():
                reward = reward + self.discount * self._expect(self.race.observe()) * result.timed_out
            diary.append(
                (observations, raw, curve.log_prob(raw).sum(-1), self._expect(observations), reward, result.ended)
            )
            self.race.restart(result.ended)
        self.steps_driven += self.rollout * self.race.cars

        observations, raw, log_probability, values, rewards, ended = (
            torch.stack(column) for column in zip(*diary, strict=True)
        )
        last_value = self._expect(self.race.observe())
        advantage = advantages(rewards, values, ended, last_value, self.discount, self.trust)
        self.judgement = advantage
        return Rollout(
            observations=observations.flatten(0, 1),
            raw_actions=raw.flatten(0, 1),
            log_probability=log_probability.flatten(),
            advantage=((advantage - advantage.mean()) / (advantage.std() + 1e-8)).flatten(),
            returns=(advantage + values).flatten(),
            mean_reward=float(torch.stack(earned).mean()),
        )

    def _learn(self, data: Rollout, rows: Tensor) -> tuple[Tensor, Tensor]:
        """Steps 3 and 4 on one batch. Returns the critic's error and the share of clipped changes."""
        curve = self.actor(data.observations[rows])
        log_probability = curve.log_prob(data.raw_actions[rows]).sum(-1)
        # How much more likely is this action now than when it was taken? 1 = unchanged.
        ratio = (log_probability - data.log_probability[rows]).exp()
        advantage = data.advantage[rows]
        # Taking the smaller of both removes any gain from moving further than the clip range.
        clipped_ratio = ratio.clamp(1 - self.clip, 1 + self.clip)
        actor_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage).mean()

        critic_loss = (self._expect(data.observations[rows]) - data.returns[rows]).square().mean()
        loss = actor_loss + CRITIC_WEIGHT * critic_loss - self.curiosity * curve.entropy().sum(-1).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters, MAX_GRADIENT)
        self.optimizer.step()
        return critic_loss.detach(), ((ratio - 1).abs() > self.clip).float().mean()

    def train_step(self) -> dict[str, float]:
        """Collect once, learn several times from shuffled batches."""
        data = self.collect()
        results = []
        for _ in range(self.passes):
            order = torch.randperm(len(data.returns), generator=self.random, device=self.device)
            results += [torch.stack(self._learn(data, rows)) for rows in order.split(BATCH)]
        critic_loss, clipped = torch.stack(results).mean(0).tolist()
        with torch.no_grad():
            missed = (data.returns - self._expect(data.observations)).var() / data.returns.var().clamp_min(1e-8)
        return {
            "reward": data.mean_reward,
            "critic_loss": critic_loss,
            "explained": float(1 - missed),
            "clipped": clipped,
            "spread": float(self.actor.log_spread.detach().exp().mean()),
        }

    @torch.no_grad()
    def act(self, observations: Tensor) -> Tensor:
        """The middle of the actor's bell curves."""
        return self.actor.drive(observations)

    @torch.no_grad()
    def values(self, observations: Tensor) -> Tensor:
        """What the critic expects."""
        return self._expect(observations)

    @torch.no_grad()
    def inspect(self, observation: Tensor) -> Inspection:
        """Show the actor network, its certainty and the critic's opinion."""
        steering, throttle = self.act(observation[None])[0].tolist()
        layers, weights = look_inside(self.actor.network, observation)
        layers[-1] = [steering, throttle]
        value = float(self._expect(observation[None])[0])
        spread = self.actor.log_spread.exp().tolist()
        return Inspection(
            action=(steering, throttle),
            explanation=[
                f"The critic expects {value:.1f} more points from here.",
                f"While training, the actor varies steering by ±{spread[0]:.2f} and throttle by ±{spread[1]:.2f}.",
            ],
            layers=layers,
            weights=weights,
            value=value,
        )

    def export_state(self) -> dict[str, Tensor]:
        """The weights of both networks."""
        actor = {f"actor.{name}": weight for name, weight in self.actor.state_dict().items()}
        return actor | {f"critic.{name}": weight for name, weight in self.critic.state_dict().items()}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore both networks. The optimizer starts fresh."""
        for name, network in (("actor.", self.actor), ("critic.", self.critic)):
            network.load_state_dict({key.removeprefix(name): w for key, w in state.items() if key.startswith(name)})
