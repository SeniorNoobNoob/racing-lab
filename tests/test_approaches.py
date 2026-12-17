"""Every approach keeps the shared contract, and the formulas inside do what their comments say."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from racing_lab.approaches.dqn import ReplayMemory
from racing_lab.approaches.neat import Gene, build_networks, difference, layers_of, leads_to, think
from racing_lab.approaches.ppo import advantages
from racing_lab.approaches.reinforce import returns_to_go
from racing_lab.approaches.sac import log_probability
from racing_lab.imitation.forest import grow_tree
from racing_lab.imitation.network import Network
from racing_lab.registry import APPROACHES
from racing_lab.training.evaluate import evaluate
from racing_lab.training.trainer import Trainer, build_approach
from racing_lab.world.levels import LEVELS
from racing_lab.world.sensors import FEATURES, standardize


@pytest.mark.parametrize("name", APPROACHES)
def test_one_update_reports_exactly_the_described_metrics(name, small_config):
    approach = build_approach(small_config(name), torch.device("cpu"))

    metrics = approach.train_step()

    assert set(metrics) == {metric.key for metric in approach.metrics}
    assert all(np.isfinite(value) for value in metrics.values())
    assert approach.steps_driven > 0


@pytest.mark.parametrize("name", APPROACHES)
def test_actions_are_valid_and_explained(name, small_config):
    approach = build_approach(small_config(name), torch.device("cpu"))
    approach.train_step()
    observations = torch.rand(5, FEATURES)

    actions = approach.act(observations)
    inspection = approach.inspect(observations[0])

    assert actions.shape == (5, 2)
    assert actions.abs().max() <= 1
    assert inspection.action == pytest.approx(actions[0].tolist(), abs=1e-4)
    assert inspection.explanation


@pytest.mark.parametrize("name", APPROACHES)
def test_saved_knowledge_drives_the_same_after_loading(name, small_config):
    trained = build_approach(small_config(name), torch.device("cpu"))
    trained.train_step()
    state = {key: value.detach().clone() for key, value in trained.export_state().items()}

    fresh = build_approach(small_config(name), torch.device("cpu"))
    fresh.import_state(state)

    observations = torch.rand(20, FEATURES)
    torch.testing.assert_close(fresh.act(observations), trained.act(observations))


def test_same_seed_repeats_the_same_training(small_config):
    runs = [Trainer(small_config("ppo")) for _ in range(2)]

    first, second = ([trainer.advance().metrics for _ in range(2)] for trainer in runs)

    assert first == second


@pytest.mark.parametrize("name", ["linear", "neighbors", "forest", "network"])
def test_imitation_learns_the_oval(name, small_config):
    trainer = Trainer(small_config(name, cars=64))

    for _ in range(40):
        trainer.advance()

    assert evaluate(trainer.approach, LEVELS[1]).known.finished == 1


def test_ppo_learns_the_oval(small_config):
    trainer = Trainer(small_config("ppo", cars=256, rollout=32))

    before = trainer.first_test().known.progress
    for _ in range(30):
        trainer.advance()

    assert before < 0.5
    assert evaluate(trainer.approach, LEVELS[1]).known.progress > 0.95


def test_handwritten_backpropagation_matches_pytorch():
    random = np.random.default_rng(0)
    network = Network((4, 6, 5, 2), random)
    inputs, answers = random.random((7, 4)).astype(np.float32), random.random((7, 2)).astype(np.float32)

    ours = network.backward(network.forward(inputs), answers)

    weights = [torch.tensor(w, requires_grad=True) for w in network.weights]
    biases = [torch.tensor(b, requires_grad=True) for b in network.biases]
    signal = torch.tensor(inputs)
    for i, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
        signal = signal @ weight + bias
        signal = signal if i == 2 else torch.tanh(signal)
    torch.nn.functional.mse_loss(signal, torch.tensor(answers)).backward()
    for mine, theirs in zip(ours, weights + biases, strict=True):
        np.testing.assert_allclose(mine, theirs.grad.numpy(), atol=1e-6)


def test_returns_count_later_rewards_less_and_stop_at_a_crash():
    rewards = torch.tensor([[1.0], [1.0], [1.0]])
    ended = torch.tensor([[False], [True], [False]])

    returns = returns_to_go(rewards, ended, discount=0.5)

    assert returns.flatten().tolist() == [1.5, 1.0, 1.0]


def test_advantage_is_zero_when_the_critic_is_right():
    rewards = torch.tensor([[1.0], [1.0]])
    values = torch.tensor([[1.75], [1.5]])  # 1 + 0.5 * 1.5 and 1 + 0.5 * 1

    result = advantages(rewards, values, torch.zeros(2, 1, dtype=torch.bool), torch.tensor([1.0]), 0.5, 0.95)

    assert result.flatten().tolist() == [0.0, 0.0]


def test_advantage_does_not_look_past_a_crash():
    rewards, values = torch.tensor([[0.0]]), torch.tensor([[0.0]])

    result = advantages(rewards, values, torch.tensor([[True]]), torch.tensor([100.0]), 0.99, 0.95)

    assert result.item() == 0


def test_full_replay_memory_forgets_the_oldest():
    memory = ReplayMemory(4, FEATURES, torch.device("cpu"))
    for reward in (1.0, 2.0, 3.0):
        seen = torch.zeros(2, FEATURES)
        memory.add(seen, torch.zeros(2, dtype=torch.long), torch.full((2,), reward), seen, torch.zeros(2).bool())

    assert memory.filled == 4
    assert sorted(memory.columns[2].tolist()) == [2.0, 2.0, 3.0, 3.0]


def test_tree_finds_a_simple_rule():
    random = np.random.default_rng(1)
    seen = random.random((500, FEATURES)).astype(np.float32)
    shown = np.stack([np.where(seen[:, 2] < 0.5, 1.0, -1.0)] * 2, axis=1)

    tree = grow_tree(seen, shown, depth=8, random=random)

    assert np.mean((tree.predict(seen) - shown) ** 2) < 0.05


def test_tree_survives_identical_examples():
    seen, shown = np.ones((50, FEATURES), dtype=np.float32), np.ones((50, 2), dtype=np.float32)

    tree = grow_tree(seen, shown, depth=5, random=np.random.default_rng(1))

    assert tree.predict(seen).tolist() == shown.tolist()


@pytest.fixture
def grown_neat(small_config):
    """NEAT after a few generations with so many mutations that every kind of network appears."""
    approach = build_approach(small_config("neat", new_neuron=0.9, new_connection=0.9), torch.device("cpu"))
    for _ in range(6):
        approach.train_step()
    return approach


def test_neat_networks_think_like_their_genes_say(grown_neat):
    """Compare the fast tensor version with following the connections one by one."""
    observation = torch.rand(FEATURES)
    signals = think(build_networks(grown_neat.genomes, torch.device("cpu")), observation.expand(16, 1, -1))

    for genome, signal in zip(grown_neat.genomes, signals[:, 0], strict=True):
        layer = layers_of(genome)
        assert all(layer[a] < layer[b] for (a, b), gene in genome.items() if gene.enabled)
        expected = dict(enumerate([*standardize(observation).tolist(), 1.0], start=-FEATURES - 1))
        for neuron in sorted(set(layer) - set(expected), key=layer.__getitem__):
            arriving = [g.weight * expected[a] for (a, b), g in genome.items() if b == neuron and g.enabled]
            expected[neuron] = np.tanh(sum(arriving))
        assert signal[: len(layer)].tolist() == pytest.approx([expected[neuron] for neuron in layer], abs=1e-4)


def test_neat_never_builds_a_loop(grown_neat):
    for genome in grown_neat.genomes:
        assert not any(leads_to(genome, target, source) for source, target in genome)


def test_neat_saves_and_shows_a_grown_network(grown_neat, small_config):
    fresh = build_approach(small_config("neat"), torch.device("cpu"))
    fresh.import_state(grown_neat.export_state())
    observations = torch.rand(20, FEATURES)

    inspection = fresh.inspect(observations[0])

    torch.testing.assert_close(fresh.act(observations), grown_neat.act(observations))
    layer_of = [depth for depth, layer in enumerate(inspection.layers) for _ in layer]
    assert len(inspection.layers) > 2
    assert all(layer_of[source] < layer_of[target] for source, target, _ in inspection.links)


def test_neat_gives_the_same_split_the_same_neuron(small_config):
    approach = build_approach(small_config("neat"), torch.device("cpu"))
    one, other = ({(-1, 0): Gene(0.5)} for _ in range(2))

    approach._add_neuron(one)
    approach._add_neuron(other)

    assert one == other
    assert one[-1, 0] == Gene(0.5, enabled=False)
    assert difference(one, other) == 0


def test_neat_keeps_to_the_species_limit(small_config):
    approach = build_approach(small_config("neat", species=3, new_neuron=0.9), torch.device("cpu"))

    counts = [approach.train_step()["species"] for _ in range(6)]

    assert max(counts) <= 3
    assert sorted(m for s in approach.species for m in s.members) == list(range(approach.population))


def test_neat_survives_a_generation_where_all_score_the_same(small_config):
    approach = build_approach(small_config("neat"), torch.device("cpu"))
    score = [1.0] * approach.population
    approach._sort_into_species(score)

    assert len(approach._next_generation(approach.species, score)) == approach.population


def test_neat_learns_the_oval(small_config):
    trainer = Trainer(small_config("neat", population=64, laps=2, duration=150))

    before = trainer.first_test().known.progress
    for _ in range(15):
        trainer.advance()

    assert before < 0.5
    assert evaluate(trainer.approach, LEVELS[1]).known.progress > 0.95


@pytest.mark.parametrize("name", [n for n, a in APPROACHES.items() if any(s.key == "looks_back" for s in a.settings)])
def test_drivers_with_a_memory_learn_drive_and_explain(name, small_config):
    approach = build_approach(small_config(name, level=5, looks_back=2), torch.device("cpu"))

    approach.train_step()

    assert approach.race.observe().shape[1] == approach.inputs == 3 * FEATURES
    assert approach.inspect(torch.rand(approach.inputs)).explanation
    assert evaluate(approach, LEVELS[5]).known.progress >= 0


def test_sac_probability_of_squeezed_actions_matches_pytorch():
    curve = torch.distributions.Normal(torch.tensor([[0.3, -1.0]]), torch.tensor([[0.5, 1.5]]))
    raw = torch.tensor([[0.8, -2.0]])
    squeezed = torch.distributions.TransformedDistribution(curve, [torch.distributions.TanhTransform()])

    torch.testing.assert_close(log_probability(curve, raw), squeezed.log_prob(torch.tanh(raw)).sum(-1))


def test_sac_learns_the_oval(small_config):
    trainer = Trainer(small_config("sac", cars=64, memory=50_000))

    before = trainer.first_test().known.progress
    for _ in range(60):
        trainer.advance()

    assert before < 0.5
    assert evaluate(trainer.approach, LEVELS[1]).known.progress > 0.95
