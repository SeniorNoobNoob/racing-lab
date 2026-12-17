"""Approach: evolution. Breed neural networks like animals, with no gradients at all.

    1. create many random drivers
    2. let them all drive and add up their rewards
    3. keep the best few (the elite)
    4. fill up the population with slightly changed copies of the elite
    5. go back to 2

A driver's "genes" are simply all weights of its network in one long list.
"""

from __future__ import annotations

import torch
from torch import Tensor

from racing_lab.approaches.base import LOOKS_BACK, Approach, Inspection, Metric, Setting, Workshop
from racing_lab.world.sensors import standardize

__all__ = ["Evolution"]

HIDDEN = 16
ACTIONS = 2


def unpack(genes: Tensor, inputs: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Cut the list of genes [drivers, genes] into the weights and biases of a two-layer network."""
    drivers = len(genes)
    sizes = (inputs * HIDDEN, HIDDEN, HIDDEN * ACTIONS, ACTIONS)
    first, first_bias, second, second_bias = genes.split(sizes, dim=1)
    return first.view(drivers, HIDDEN, inputs), first_bias, second.view(drivers, ACTIONS, HIDDEN), second_bias


def think(genes: Tensor, observations: Tensor) -> tuple[Tensor, Tensor]:
    """Run each driver's own network on its own observations. Returns the actions and the hidden neurons.

    Shapes: genes [drivers, genes], observations [drivers, cars per driver, inputs].
    """
    first, first_bias, second, second_bias = unpack(genes, observations.shape[-1])
    hidden = torch.tanh(standardize(observations) @ first.transpose(1, 2) + first_bias[:, None])
    return torch.tanh(hidden @ second.transpose(1, 2) + second_bias[:, None]), hidden


class Evolution(Approach):
    """A genetic algorithm with elite selection and random mutation."""

    settings = (
        Setting(
            "population", "Population", 96, 16, 512, "Drivers per generation. More finds more, but costs more.", True
        ),
        Setting("elite", "Elite", 12, 2, 64, "How many of the best drivers survive and have children."),
        Setting("mutation", "Mutation", 0.2, 0.005, 1.0, "How far a child's weights move away from its parent's."),
        Setting("laps", "Cars per driver", 4, 1, 16, "Attempts per driver. One lucky start should not decide."),
        Setting("duration", "Steps per generation", 250, 50, 400, "How long every generation drives (10 = 1 second)."),
        LOOKS_BACK,
    )
    metrics = (
        Metric("best_score", "Best driver", "Reward of the best driver of this generation. Should rise."),
        Metric("mean_score", "Average driver", "Average reward. Far below the best means mutations often do harm."),
        Metric("diversity", "Diversity", "How different the drivers' genes are. Near zero, evolution is stuck."),
    )
    evaluate_every = 2

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.population = int(options["population"])
        self.elite = min(int(options["elite"]), self.population // 2)
        self.mutation = options["mutation"]
        self.cars_each = int(options["laps"])
        self.duration = int(options["duration"])
        self.race = workshop.build_race(self.population * self.cars_each)
        self.gene_count = (self.inputs + 1) * HIDDEN + (HIDDEN + 1) * ACTIONS  # weights and biases of both layers
        self.genes = 0.5 * self._noise(self.population)
        self.champion = self.genes[0]

    def _noise(self, count: int) -> Tensor:
        return torch.randn(count, self.gene_count, generator=self.random, device=self.device)

    def _drive_generation(self) -> Tensor:
        """Let every driver race and return its total reward, averaged over its cars [population]."""
        race = self.race
        race.restart(torch.ones(race.cars, dtype=torch.bool, device=self.device))
        driving = torch.ones(race.cars, device=self.device)  # turns 0 after a crash, so nothing counts any more
        score = torch.zeros(race.cars, device=self.device)
        for _ in range(self.duration):
            # The first cars belong to driver 0, the next ones to driver 1 and so on. Neighbouring cars are on
            # different tracks, so no driver is judged by a single one.
            seen = race.observe().view(self.population, self.cars_each, self.inputs)
            actions, _ = think(self.genes, seen)
            result = race.step(actions.reshape(-1, ACTIONS) * driving[:, None])
            score += result.reward * driving
            self.steps_driven += int(driving.sum())
            driving = driving * ~result.crashed
        return race.even_out(score).view(self.population, self.cars_each).mean(1)

    def train_step(self) -> dict[str, float]:
        """One generation: drive, select, multiply."""
        score = self._drive_generation()

        # Selection: the best drivers stay exactly as they are.
        ranking = score.argsort(descending=True)
        elite = self.genes[ranking[: self.elite]]
        self.champion = elite[0].clone()

        # For the explanation view: above zero means good enough for the elite.
        border = score[ranking[self.elite - 1 : self.elite + 1]].mean()
        self.judgement = (score - border).repeat_interleave(self.cars_each).expand(self.duration, -1)

        # Multiplication: every child copies a random elite driver with small random changes.
        children = self.population - self.elite
        parent = torch.randint(self.elite, (children,), generator=self.random, device=self.device)
        mutated = elite[parent] + self.mutation * self._noise(children)
        diversity = self.genes.std(0).mean()
        self.genes = torch.cat((elite, mutated))
        return {
            "best_score": float(score.max()),
            "mean_score": float(score.mean()),
            "diversity": float(diversity),
        }

    def act(self, observations: Tensor) -> Tensor:
        """Let the best driver of the last generation drive."""
        return think(self.champion[None], observations[None])[0][0]

    def inspect(self, observation: Tensor) -> Inspection:
        """Show the champion's network."""
        actions, hidden = think(self.champion[None], observation[None, None])
        first, _, second, _ = unpack(self.champion[None], self.inputs)
        steering, throttle = actions[0, 0].tolist()
        return Inspection(
            action=(steering, throttle),
            explanation=["This is the champion of the last generation. Nobody computed these weights, they survived."],
            layers=[observation.tolist(), hidden[0, 0].tolist(), [steering, throttle]],
            weights=[first[0].tolist(), second[0].tolist()],
        )

    def export_state(self) -> dict[str, Tensor]:
        """The champion and the whole population."""
        return {"champion": self.champion, "genes": self.genes}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore champion and population."""
        self.champion = state["champion"].to(self.device)
        self.genes = state["genes"].to(self.device)
