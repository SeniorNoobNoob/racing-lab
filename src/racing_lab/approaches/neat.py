"""Approach: NEAT, NeuroEvolution of Augmenting Topologies. Evolution that also invents the network itself.

Plain evolution (evolution.py) changes the weights of a network that a person has drawn. NEAT starts with the
smallest network possible, every input wired straight to the outputs, and lets mutations add to it:

    1. create many tiny networks with random weights
    2. let them all drive and add up their rewards
    3. sort them into species, so that similar networks compete with each other
    4. give every species children according to its average score
    5. a child mixes the genes of two parents, then mutates: new weights, sometimes a new connection or neuron
    6. go back to 2

Why species? A new neuron usually makes a driver worse at first. Against the whole population it would lose at
once. Inside a small species of similar networks it has time to become useful.

From the paper by Stanley and Miikkulainen, "Evolving Neural Networks through Augmenting Topologies" (2002).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from random import Random

import torch
from torch import Tensor

from racing_lab.approaches.base import LOOKS_BACK, Approach, Inspection, Metric, Setting, Workshop
from racing_lab.world.sensors import standardize

__all__ = ["Neat"]

# Inputs have negative numbers. Then come the two outputs, 0 and 1, and everything that evolution adds.
ACTIONS = 2
FIRST_NEW = ACTIONS
# Input -1 is always 1, so a neuron can be active even if it sees nothing. The others are the observation.

PARENTS = 0.25  # share of a species that may have children
TWO_PARENTS = 0.75  # share of the children that have two parents instead of one
STAY_OFF = 0.75  # chance that a connection stays off if it is off in one of the parents
PATIENCE = 15  # generations a species may go without a new best score before it dies out


# ---- Genes ----


@dataclass(frozen=True)
class Gene:
    """One connection between two neurons. Switched-off genes are kept, they may come back in a child."""

    weight: float
    enabled: bool = True


# A genome lists all connections of one network: (from neuron, to neuron) -> gene. The pair plays the role of the
# paper's "innovation number": equal pairs in two networks are the same invention, so the genes can be compared.
Pair = tuple[int, int]
Genome = dict[Pair, Gene]


def is_output(neuron: int) -> bool:
    """Whether this neuron is the steering or the throttle."""
    return 0 <= neuron < ACTIONS


def layers_of(genome: Genome) -> dict[int, int]:
    """Put every neuron one layer behind the last neuron it listens to. Inputs are layer 0, outputs come last."""
    neurons = {*range(ACTIONS), *(neuron for pair in genome for neuron in pair)}
    layer = {neuron: 0 if neuron < 0 else 1 for neuron in sorted(neurons)}
    moved = True
    while moved:  # ends because connections never form a loop
        moved = False
        for (source, target), gene in genome.items():
            if gene.enabled and layer[target] <= layer[source]:
                layer[target] = layer[source] + 1
                moved = True
    last = 1 + max(depth for neuron, depth in layer.items() if not is_output(neuron))
    return layer | dict.fromkeys(range(ACTIONS), last)


def leads_to(genome: Genome, start: int, goal: int) -> bool:
    """Whether a signal from `start` can reach `goal`, counting switched-off connections too."""
    waiting, seen = [start], set()
    while waiting:
        neuron = waiting.pop()
        if neuron == goal:
            return True
        if neuron not in seen:
            seen.add(neuron)
            waiting += [target for source, target in genome if source == neuron]
    return False


def difference(one: Genome, other: Genome) -> float:
    """How unlike two networks are: the share of connections only one has, plus the average gap of shared weights."""
    shared = one.keys() & other.keys()
    gap = sum(abs(one[pair].weight - other[pair].weight) for pair in shared) / max(1, len(shared))
    return len(one.keys() ^ other.keys()) / max(len(one), len(other)) + gap


# ---- From genes to a driving network ----


@dataclass(frozen=True)
class Networks:
    """Many networks of different shapes in one tensor, so that all of them can think at the same time."""

    weights: Tensor  # [drivers, from neuron, to neuron], 0 where there is no connection
    passes: int  # layers of the deepest network, not counting the inputs


def build_networks(genomes: list[Genome], device: torch.device) -> Networks:
    """Write the enabled genes of every genome into a table. Smaller networks leave the rest of theirs empty."""
    layers = [layers_of(genome) for genome in genomes]
    places, weights = [], []
    for driver, (genome, layer) in enumerate(zip(genomes, layers, strict=True)):
        row = {neuron: i for i, neuron in enumerate(layer)}  # neuron numbers have gaps, rows do not
        for (source, target), gene in genome.items():
            if gene.enabled:
                places.append((driver, row[source], row[target]))
                weights.append(gene.weight)
    size = max(len(layer) for layer in layers)
    table = torch.zeros(len(genomes), size, size, device=device)
    table[tuple(torch.tensor(places, device=device).T)] = torch.tensor(weights, device=device)
    return Networks(table, max(max(layer.values()) for layer in layers))


def think(networks: Networks, observations: Tensor) -> Tensor:
    """Run each driver's own network on its own observations. Returns the signal of every neuron.

    Shapes: observations [drivers, cars per driver, inputs], result [drivers, cars per driver, neurons].
    Every pass moves the signals one layer further. After as many passes as there are layers, all have arrived.
    """
    drivers, cars, _ = observations.shape
    always_one = torch.ones(drivers, cars, 1, device=observations.device)
    inputs = torch.cat((standardize(observations), always_one), dim=2)
    others = torch.zeros(drivers, cars, networks.weights.shape[1] - inputs.shape[2], device=observations.device)
    for _ in range(networks.passes):
        others = torch.tanh(torch.cat((inputs, others), dim=2) @ networks.weights[:, :, inputs.shape[2] :])
    return torch.cat((inputs, others), dim=2)


def decide(networks: Networks, observations: Tensor) -> Tensor:
    """Steering and throttle only, the two signals right behind the inputs [drivers, cars per driver, 2]."""
    first = observations.shape[2] + 1
    return think(networks, observations)[:, :, first : first + ACTIONS]


# ---- Evolution ----


@dataclass
class Species:
    """A group of similar networks. They share their success and only have children with each other."""

    example: Genome  # whoever is similar enough to this one belongs to the species
    members: list[int] = field(default_factory=list)  # places in the population, best first after a drive
    best_score: float = -math.inf
    waiting: int = 0  # generations since the last new best score


class Neat(Approach):
    """Evolves weights and wiring together, protected by species."""

    settings = (
        Setting("population", "Population", 96, 16, 512, "Drivers per generation. More finds more, but costs more."),
        Setting("species", "Species", 8, 1, 32, "Most groups at a time. With 1, new ideas get no protection."),
        Setting("mutation", "Mutation", 0.2, 0.005, 1.0, "How far a child's weights move away from its parents'."),
        Setting("new_connection", "New connection", 0.2, 0.0, 1.0, "Chance that a child gets one more connection."),
        Setting("new_neuron", "New neuron", 0.1, 0.0, 1.0, "Chance that a child gets one more neuron."),
        Setting("laps", "Cars per driver", 4, 1, 16, "Attempts per driver. One lucky start should not decide."),
        Setting("duration", "Steps per generation", 250, 50, 400, "How long every generation drives (10 = 1 second)."),
        LOOKS_BACK,
    )
    metrics = (
        Metric("best_score", "Best driver", "Reward of the best driver of this generation. Should rise."),
        Metric("mean_score", "Average driver", "Average reward. Far below the best means mutations often do harm."),
        Metric(
            "species", "Species", "Groups of similar networks that are still alive, at most as many as you allowed."
        ),
        Metric("neurons", "Added neurons", "Neurons evolution has added to the best driver. It starts with none."),
        Metric(
            "connections",
            "Connections",
            "Active connections of the best driver. It starts with every input wired to both outputs.",
        ),
    )
    evaluate_every = 2

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        options = workshop.settings
        self.population = int(options["population"])
        self.species_limit = int(options["species"])
        self.mutation = options["mutation"]
        self.new_connection = options["new_connection"]
        self.new_neuron = options["new_neuron"]
        self.cars_each = int(options["laps"])
        self.duration = int(options["duration"])
        self.race = workshop.build_race(self.population * self.cars_each)
        self.chance = Random(workshop.seed)
        self.next_neuron = FIRST_NEW
        self.neuron_for: dict[Pair, int] = {}  # which neuron was put into which connection, the same for everybody
        self.species: list[Species] = []
        self.tolerance = 1.0  # difference up to which two networks belong to the same species; adjusts itself
        self.genomes = [self._first_genome() for _ in range(self.population)]
        self._crown(self.genomes[0])

    def _first_genome(self) -> Genome:
        sources = range(-self.inputs - 1, 0)
        return {(source, target): Gene(self.chance.gauss(0, 0.5)) for source in sources for target in range(ACTIONS)}

    def _crown(self, genome: Genome) -> None:
        self.champion = genome
        self.champion_network = build_networks([genome], self.device)

    def train_step(self) -> dict[str, float]:
        """One generation: drive, sort into species, multiply."""
        score = self._drive_generation()
        self._sort_into_species(score)
        best = max(range(self.population), key=score.__getitem__)
        self._crown(self.genomes[best])

        # A species without progress dies out, except the one with the best driver.
        alive = [s for s in self.species if s.waiting < PATIENCE or best in s.members]
        self.species = alive
        self.genomes = self._next_generation(alive, score)
        return {
            "best_score": score[best],
            "mean_score": sum(score) / len(score),
            "species": len(alive),
            "neurons": sum(neuron >= FIRST_NEW for neuron in layers_of(self.champion)),
            "connections": sum(gene.enabled for gene in self.champion.values()),
        }

    def _drive_generation(self) -> list[float]:
        """Let every driver race and return its total reward, averaged over its cars."""
        race, networks = self.race, build_networks(self.genomes, self.device)
        race.restart(torch.ones(race.cars, dtype=torch.bool, device=self.device))
        driving = torch.ones(race.cars, device=self.device)  # turns 0 after a crash, so nothing counts any more
        score = torch.zeros(race.cars, device=self.device)
        for _ in range(self.duration):
            # The first cars belong to driver 0, the next ones to driver 1 and so on.
            seen = race.observe().view(self.population, self.cars_each, self.inputs)
            actions = decide(networks, seen).reshape(-1, ACTIONS)
            result = race.step(actions * driving[:, None])
            score += result.reward * driving
            self.steps_driven += int(driving.sum())
            driving = driving * ~result.crashed
        return race.even_out(score).view(self.population, self.cars_each).mean(1).tolist()

    def _sort_into_species(self, score: list[float]) -> None:
        """Every network joins the most similar species. If none is similar enough and there is room, it starts one."""
        for species in self.species:
            species.members = []
        for driver, genome in enumerate(self.genomes):
            distance = [difference(genome, species.example) for species in self.species]
            nearest = min(distance, default=math.inf)
            if nearest > self.tolerance and len(self.species) < self.species_limit:
                self.species.append(Species(example=genome, members=[driver]))
            else:
                self.species[distance.index(nearest)].members.append(driver)
        self.species = [s for s in self.species if s.members]

        for species in self.species:
            species.example = self.genomes[self.chance.choice(species.members)]
            species.members.sort(key=score.__getitem__, reverse=True)
            best = score[species.members[0]]
            species.waiting = 0 if best > species.best_score else species.waiting + 1
            species.best_score = max(best, species.best_score)

        # No room left? Be more tolerant next time. Still room? Look more closely.
        self.tolerance *= 1.1 if len(self.species) == self.species_limit else 1 / 1.1

    def _next_generation(self, alive: list[Species], score: list[float]) -> list[Genome]:
        """The best of every species stays as it is. All other places go to children."""
        # Fitness sharing: the average counts, not the sum, so a species gains nothing from being large.
        worst = min(score)
        strength = [sum(score[m] - worst for m in s.members) / len(s.members) + 1e-6 for s in alive]
        champions = [self.genomes[s.members[0]] for s in alive]
        families = self.chance.choices(alive, weights=strength, k=self.population - len(alive))
        children = [self._child(species) for species in families]

        # For the explanation view: above zero means good enough to have children.
        verdict = torch.full((self.population,), -1.0, device=self.device)
        for species in alive:
            verdict[self._parents(species)] = 1.0
        self.judgement = verdict.repeat_interleave(self.cars_each).expand(self.duration, -1)
        return champions + children

    def _parents(self, species: Species) -> list[int]:
        return species.members[: math.ceil(PARENTS * len(species.members))]

    def _child(self, species: Species) -> Genome:
        parents = self._parents(species)
        child = self.genomes[self.chance.choice(parents)]
        if self.chance.random() < TWO_PARENTS:
            better, other = sorted(self.chance.choices(range(len(parents)), k=2))  # parents are listed best first
            child = self._cross(self.genomes[parents[better]], self.genomes[parents[other]])
        child = {
            pair: Gene(gene.weight + self.chance.gauss(0, self.mutation), gene.enabled) for pair, gene in child.items()
        }
        if self.chance.random() < self.new_connection:
            self._add_connection(child)
        if self.chance.random() < self.new_neuron:
            self._add_neuron(child)
        return child

    def _cross(self, better: Genome, other: Genome) -> Genome:
        """Mix two parents. Shared connections come from either one, all others from the better parent."""
        child = {}
        for pair, gene in better.items():
            twin = other.get(pair, gene)
            is_on = (gene.enabled and twin.enabled) or self.chance.random() > STAY_OFF
            child[pair] = Gene(self.chance.choice((gene, twin)).weight, is_on)
        return child

    def _add_connection(self, genome: Genome) -> None:
        """Connect two neurons that were not connected. If that would close a loop, nothing happens this time."""
        neurons = list(layers_of(genome))
        source = self.chance.choice([n for n in neurons if not is_output(n)])
        target = self.chance.choice([n for n in neurons if n >= 0])
        if (source, target) not in genome and not leads_to(genome, target, source):
            genome[source, target] = Gene(self.chance.gauss(0, 0.5))

    def _add_neuron(self, genome: Genome) -> None:
        """Put a neuron into the middle of a connection. The weights are chosen so that little changes at first."""
        neurons = layers_of(genome)
        free = [p for p, gene in genome.items() if gene.enabled and self.neuron_for.get(p) not in neurons]
        if not free:
            return
        source, target = pair = self.chance.choice(free)
        if pair not in self.neuron_for:
            self.neuron_for[pair] = self.next_neuron
            self.next_neuron += 1
        new = self.neuron_for[pair]
        genome[source, new] = Gene(1.0)
        genome[new, target] = Gene(genome[pair].weight)
        genome[pair] = Gene(genome[pair].weight, enabled=False)

    # ---- The finished driver ----

    def act(self, observations: Tensor) -> Tensor:
        """Let the best driver of the last generation drive."""
        return decide(self.champion_network, observations[None])[0]

    def inspect(self, observation: Tensor) -> Inspection:
        """Show the champion's network the way evolution has wired it."""
        layer = layers_of(self.champion)
        signal = dict(zip(layer, think(self.champion_network, observation[None, None])[0, 0].tolist(), strict=True))
        order = sorted(layer, key=layer.__getitem__)  # input layer first
        place = {neuron: i for i, neuron in enumerate(order)}
        links = [(place[a], place[b], gene.weight) for (a, b), gene in self.champion.items() if gene.enabled]
        added = sum(neuron >= FIRST_NEW for neuron in layer)
        return Inspection(
            action=(signal[0], signal[1]),
            explanation=[
                "This is the champion of the last generation. Nobody designed this network.",
                f"Evolution has added {added} neurons so far. {len(links)} connections are active.",
            ],
            layers=[[signal[n] for n in order if layer[n] == depth] for depth in range(max(layer.values()) + 1)],
            links=links,
        )

    def export_state(self) -> dict[str, Tensor]:
        """The champion as a table with one row per gene: from, to, weight, enabled."""
        rows = [(*pair, gene.weight, gene.enabled) for pair, gene in self.champion.items()]
        return {"champion": torch.tensor(rows, dtype=torch.float32)}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore the champion. Further training starts with a population of its copies."""
        rows = state["champion"].tolist()
        self._crown({(int(a), int(b)): Gene(weight, bool(enabled)) for a, b, weight, enabled in rows})
        self.genomes = [self.champion] * self.population
        self.next_neuron = max(FIRST_NEW, 1 + max(layers_of(self.champion)))
        self.neuron_for, self.species = {}, []
