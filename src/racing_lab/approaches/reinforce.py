"""Approach: REINFORCE, the simplest policy gradient.

    1. drive with some randomness and write everything down
    2. for every action, add up the rewards that came after it (the "return")
    3. make actions with an above-average return more likely and the others less likely

The loss in step 3 is  -log(probability of the action) * how much better than average it was.
PPO starts from the same idea and fixes its two problems: noisy returns and steps that are too large.
"""

from __future__ import annotations

import torch
from torch import Tensor

from racing_lab.approaches.base import Approach, Inspection, Metric, Setting, Workshop
from racing_lab.approaches.networks import GaussianDriver, look_inside
from racing_lab.world.sensors import FEATURES

__all__ = ["Reinforce"]


def returns_to_go(rewards: Tensor, ended: Tensor, discount: float) -> Tensor:
    """Sum of the rewards after each step, where later rewards count less. Shapes [steps, cars].

    Runs backwards through time: return now = reward now + discount * return of the next step.
    A crash or restart cuts the chain, because the next step belongs to a new attempt.
    """
    returns = torch.zeros_like(rewards)
    future = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        future = rewards[t] + discount * future * ~ended[t]
        returns[t] = future
    return returns


class Reinforce(Approach):
    """Policy gradient without a critic."""

    settings = (
        Setting("cars", "Cars", 192, 16, 1024, "Cars that gather experience at the same time."),
        Setting("rollout", "Steps per update", 128, 16, 400, "How long the cars drive before the network learns."),
        Setting("learning_rate", "Learning rate", 0.003, 0.00001, 0.1, "Size of one step downhill."),
        Setting("discount", "Discount", 0.97, 0.5, 0.999, "How much later rewards count. 0.97 looks about 3 s ahead."),
        Setting("spread", "Start spread", 0.6, 0.05, 2.0, "How random the actions are at the beginning."),
    )
    metrics = (
        Metric("reward", "Reward per step", "Average reward while trying things out. Should rise."),
        Metric("policy_loss", "Policy loss", "Not an error measure. It jumps around zero and need not fall."),
        Metric("noise", "Noise of returns", "Spread of the returns. High means good and bad luck hide the signal."),
        Metric("spread", "Randomness", "Width of the bell curves. Falls as the driver becomes sure of itself."),
    )
    evaluate_every = 10

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.rollout = int(options["rollout"])
        self.discount = options["discount"]
        self.race = workshop.build_race(int(options["cars"]))
        self.driver = GaussianDriver(FEATURES, options["spread"]).to(self.device)
        self.optimizer = torch.optim.Adam(self.driver.parameters(), lr=options["learning_rate"])

    @torch.no_grad()
    def _collect(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Step 1: drive and write down observations, raw actions, rewards and attempt ends."""
        diary = []
        for _ in range(self.rollout):
            observations = self.race.observe()
            curve = self.driver(observations)
            raw = curve.mean + curve.stddev * torch.randn(curve.mean.shape, generator=self.random, device=self.device)
            result = self.race.step(torch.tanh(raw))
            diary.append((observations, raw, result.reward, result.ended))
            self.race.restart(result.ended)
        self.steps_driven += self.rollout * self.race.cars
        observations, raw, rewards, ended = (torch.stack(column) for column in zip(*diary, strict=True))
        return observations, raw, rewards, ended

    def train_step(self) -> dict[str, float]:
        """Collect experience, judge it, take one step uphill, throw the experience away."""
        observations, raw, rewards, ended = self._collect()

        # Step 2. Subtracting the average per time step makes it "better or worse than the other cars".
        returns = returns_to_go(rewards, ended, self.discount)
        judgement = (returns - returns.mean(1, keepdim=True)) / (returns.std() + 1e-8)

        self.judgement = judgement

        # Step 3. PyTorch minimises, so the minus sign turns "more likely" into "lower loss".
        log_probability = self.driver(observations).log_prob(raw).sum(-1)
        loss = -(log_probability * judgement).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.driver.parameters(), 1.0)
        self.optimizer.step()
        return {
            "reward": float(rewards.mean()),
            "policy_loss": float(loss.detach()),
            "noise": float(returns.std()),
            "spread": float(self.driver.log_spread.detach().exp().mean()),
        }

    @torch.no_grad()
    def act(self, observations: Tensor) -> Tensor:
        """The middle of the bell curves."""
        return self.driver.drive(observations)

    def inspect(self, observation: Tensor) -> Inspection:
        """Show the network and how sure it is."""
        steering, throttle = self.act(observation[None])[0].tolist()
        layers, weights = look_inside(self.driver.network, observation)
        layers[-1] = [steering, throttle]
        spread = self.driver.log_spread.exp().tolist()
        return Inspection(
            action=(steering, throttle),
            explanation=[f"While training, it varies steering by ±{spread[0]:.2f} and throttle by ±{spread[1]:.2f}."],
            layers=layers,
            weights=weights,
        )

    def export_state(self) -> dict[str, Tensor]:
        """The network's weights."""
        return dict(self.driver.state_dict())

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore the network's weights. The optimizer starts fresh."""
        self.driver.load_state_dict(state)
