"""Approach: SAC (soft actor-critic). Steers freely like PPO, but remembers old experience like DQN.

PPO throws its experience away after every update. SAC keeps it and learns from each moment many times:

    actor        answers with a bell curve for steering and throttle, like in PPO
    two critics  estimate Q: how much reward follows if I do this action here?
    memory       old experiences, drawn at random, like in DQN

    1. drive one step with random actions drawn from the actor's curve, and remember it
    2. critics: move Q towards "reward now + Q of what the actor would do next"
    3. actor: move towards actions that the critics like
    4. go back to 1

"Soft" means that randomness is worth something too. The actor is paid for every bit of it, so it keeps trying
several good ways instead of settling on the first one. The price is called temperature and adjusts itself.

Two critics, because a single one is soon too optimistic. The lower of both opinions counts.

From the papers by Haarnoja et al., "Soft Actor-Critic" and "Soft Actor-Critic Algorithms and Applications" (2018).
"""

from __future__ import annotations

import copy
import math

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from racing_lab.approaches.base import LOOKS_BACK, Approach, Inspection, Metric, Setting, Workshop
from racing_lab.approaches.dqn import ReplayMemory
from racing_lab.approaches.networks import build_network, look_inside
from racing_lab.world.sensors import standardize

__all__ = ["Sac", "log_probability"]

ACTIONS = 2
BATCH = 256  # experiences per gradient step
DRIVE_STEPS = 32  # steps per update
NARROWEST, WIDEST = -5.0, 1.0  # limits for the logarithm of the bell curve's width


def log_probability(curve: Normal, raw: Tensor) -> Tensor:
    """How likely the action tanh(raw) is, as a logarithm, for steering and throttle together.

    tanh squeezes the bell curve into -1..1. Where it squeezes most, at the edges, the probability piles up. The
    second part corrects for that. It is log(1 - tanh(raw)²), written so that large numbers do not break it.
    """
    squeeze = 2 * (math.log(2) - raw - nn.functional.softplus(-2 * raw))
    return (curve.log_prob(raw) - squeeze).sum(-1)


class Critics(nn.Module):
    """Two separate networks that both estimate Q for an observation and an action."""

    def __init__(self, inputs: int):
        super().__init__()
        # Without the first layer, which would also rescale the actions. They already are between -1 and 1.
        self.first, self.second = (build_network(inputs + ACTIONS, 1)[1:] for _ in range(2))

    def forward(self, observations: Tensor, actions: Tensor) -> Tensor:
        """Both opinions [2, rows]."""
        seen = torch.cat((standardize(observations), actions), dim=-1)
        return torch.stack((self.first(seen), self.second(seen))).squeeze(-1)


class Sac(Approach):
    """SAC with two critics, slowly following target critics and an automatic temperature."""

    settings = (
        Setting("cars", "Cars", 64, 8, 1024, "Cars that gather experience at the same time."),
        Setting("learning_rate", "Learning rate", 0.002, 0.00001, 0.05, "Size of one step downhill."),
        Setting("discount", "Discount", 0.98, 0.5, 0.999, "How much later rewards count. 0.98 looks about 5 s ahead."),
        Setting("memory", "Replay memory", 100_000, 1000, 500_000, "How many experiences are remembered."),
        Setting(
            "reuse", "Lessons per step", 2, 1, 8, "Gradient steps after each driven step. More learns more from less."
        ),
        Setting("follow", "Target follow rate", 0.01, 0.001, 1.0, "How fast the target critics follow. 1 = no copy."),
        Setting(
            "randomness", "Wanted randomness", -2.0, -8.0, 1.0, "The entropy to aim for. Higher keeps trying more."
        ),
        LOOKS_BACK,
    )
    metrics = (
        Metric("reward", "Reward per step", "Average reward while trying things out. Should rise."),
        Metric("critic_loss", "Critic error", "Gap between Q and its target. May rise, because targets keep moving."),
        Metric("q", "Average Q", "Reward the critics expect. If it grows without limit, learning is unstable."),
        Metric("spread", "Randomness", "Average width of the bell curves. Each situation has its own."),
        Metric(
            "temperature", "Temperature", "What randomness is worth. Falls while the actor is more random than wanted."
        ),
        Metric("memory", "Memory filled", "Share of the replay memory in use."),
    )
    evaluate_every = 10

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.discount = options["discount"]
        self.follow = options["follow"]
        self.reuse = int(options["reuse"])
        self.randomness = options["randomness"]
        self.race = workshop.build_race(int(options["cars"]))
        self.actor = build_network(self.inputs, 2 * ACTIONS).to(self.device)  # middle and width of both curves
        self.critics = Critics(self.inputs).to(self.device)
        self.targets = copy.deepcopy(self.critics)
        self.log_temperature = torch.tensor(math.log(0.1), device=self.device, requires_grad=True)
        rate = options["learning_rate"]
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=rate)
        self.temperature_optimizer = torch.optim.Adam([self.log_temperature], lr=rate)
        self.memory = ReplayMemory(
            max(int(options["memory"]), self.race.cars), self.inputs, self.device, torch.zeros(ACTIONS)
        )

    def _curve(self, observations: Tensor) -> Normal:
        """The actor's bell curves. Unlike in PPO, their width depends on the situation."""
        middle, log_spread = self.actor(observations).chunk(2, dim=-1)
        return Normal(middle, log_spread.clamp(NARROWEST, WIDEST).exp(), validate_args=False)

    def _try(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        """Draw an action from the curve. Returns it with the logarithm of its probability."""
        curve = self._curve(observations)
        # Written as "middle + spread * chance", so that a gradient can flow through the action into the actor.
        raw = curve.mean + curve.stddev * torch.randn(curve.mean.shape, generator=self.random, device=self.device)
        return torch.tanh(raw), log_probability(curve, raw)

    def _goal(self, reward: Tensor, next_observations: Tensor, crashed: Tensor) -> Tensor:
        """What Q should have been: the reward plus the value of going on, including the worth of randomness."""
        action, log_p = self._try(next_observations)
        future = self.targets(next_observations, action).amin(0) - self.log_temperature.exp() * log_p
        return reward + self.discount * future * ~crashed

    @torch.no_grad()
    def _drive(self) -> tuple[Tensor, Tensor]:
        """Step 1 with every car. Returns the rewards and how much better than expected each action was."""
        observations = self.race.observe()
        action, _ = self._try(observations)
        result = self.race.step(action)
        next_observations = self.race.observe()
        self.memory.add(observations, action, result.reward, next_observations, result.crashed)
        self.race.restart(result.ended)
        surprise = self._goal(result.reward, next_observations, result.crashed)
        return result.reward, surprise - self.critics(observations, action).amin(0)

    def _learn(self) -> Tensor:
        """Steps 2 and 3 on random memories. Returns the critics' error, the average Q and the average spread."""
        observations, action, reward, next_observations, crashed = self.memory.sample(BATCH, self.random)

        with torch.no_grad():
            goal = self._goal(reward, next_observations, crashed)
        q = self.critics(observations, action)
        critic_loss = (q - goal).square().mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # The gradient runs from Q back through the action into the actor: "steer a bit more left, that is worth more".
        tried, log_p = self._try(observations)
        temperature = self.log_temperature.exp().detach()
        actor_loss = (temperature * log_p - self.critics(observations, tried).amin(0)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Less random than wanted? Then randomness becomes more valuable, and the other way round.
        temperature_loss = -self.log_temperature * (log_p.detach().mean() + self.randomness)
        self.temperature_optimizer.zero_grad()
        temperature_loss.backward()
        self.temperature_optimizer.step()

        with torch.no_grad():
            for slow, fast in zip(self.targets.parameters(), self.critics.parameters(), strict=True):
                slow += self.follow * (fast - slow)
            return torch.stack((critic_loss, q.mean(), self._curve(observations).stddev.mean()))

    def train_step(self) -> dict[str, float]:
        """Alternate between driving and learning."""
        rewards, surprises, results = [], [], []
        for _ in range(DRIVE_STEPS):
            reward, surprise = self._drive()
            rewards.append(reward.mean())
            surprises.append(surprise)
            results += [self._learn() for _ in range(self.reuse)]
        self.judgement = torch.stack(surprises)
        self.steps_driven += DRIVE_STEPS * self.race.cars
        critic_loss, q, spread = torch.stack(results).mean(0).tolist()
        return {
            "reward": float(torch.stack(rewards).mean()),
            "critic_loss": critic_loss,
            "q": q,
            "spread": spread,
            "temperature": float(self.log_temperature.detach().exp()),
            "memory": self.memory.filled / self.memory.capacity,
        }

    @torch.no_grad()
    def act(self, observations: Tensor) -> Tensor:
        """The middle of the actor's bell curves."""
        return torch.tanh(self._curve(observations).mean)

    @torch.no_grad()
    def values(self, observations: Tensor) -> Tensor:
        """What the more careful critic expects from the actor's favourite action."""
        return self.critics(observations, self.act(observations)).amin(0)

    @torch.no_grad()
    def inspect(self, observation: Tensor) -> Inspection:
        """Show the actor network, how sure it is here, and what both critics think."""
        steering, throttle = self.act(observation[None])[0].tolist()
        one, other = self.critics(observation[None], self.act(observation[None])).flatten().tolist()
        spread = self._curve(observation[None]).stddev[0].tolist()
        layers, weights = look_inside(self.actor, observation)
        layers[-1], weights[-1] = [steering, throttle], weights[-1][:ACTIONS]  # the widths are not drawn
        return Inspection(
            action=(steering, throttle),
            explanation=[
                f"The two critics expect {one:.1f} and {other:.1f} more points from here. The lower one counts.",
                f"While training, it would vary steering here by ±{spread[0]:.2f} and throttle by ±{spread[1]:.2f}.",
            ],
            layers=layers,
            weights=weights,
            value=min(one, other),
        )

    def export_state(self) -> dict[str, Tensor]:
        """The weights of the actor and both critics."""
        actor = {f"actor.{name}": weight for name, weight in self.actor.state_dict().items()}
        return actor | {f"critics.{name}": weight for name, weight in self.critics.state_dict().items()}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore actor and critics, and copy the critics to the targets. Memory and optimizers start fresh."""
        for name, network in (("actor.", self.actor), ("critics.", self.critics), ("critics.", self.targets)):
            network.load_state_dict({key.removeprefix(name): w for key, w in state.items() if key.startswith(name)})
