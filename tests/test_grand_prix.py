"""Saved drivers race each other and can be trained further."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from racing_lab.registry import APPROACHES
from racing_lab.training.config import ConfigError
from racing_lab.training.grand_prix import race_drivers
from racing_lab.training.runs import RunRecorder, RunStore
from racing_lab.training.trainer import Trainer, build_approach
from racing_lab.world.levels import LEVELS


def saved(store, config):
    """Train for one update and return the name of the run."""
    trainer = Trainer(config)
    folder = store.new_folder(config)
    RunRecorder(folder, trainer).update(trainer.advance(always_test=True))
    return folder.name


@pytest.mark.parametrize("contact", [True, False])
def test_the_better_driver_wins_and_every_heat_counts(small_config, contact):
    good = build_approach(small_config("rules"), torch.device("cpu"))
    lost = build_approach(small_config("ppo", looks_back=1), torch.device("cpu"))  # has never trained

    race = race_drivers([lost, good], LEVELS[1], laps=1, contact=contact)

    assert [result["driver"] for result in race["results"]] == [1, 0]
    assert race["results"][0]["wins"] == race["results"][0]["finished"] == 2
    assert all(len(frame) == 2 for frame in race["frames"])


@pytest.mark.parametrize("name", APPROACHES)
def test_every_saved_driver_can_be_trained_further_on_another_level(tmp_path, small_config, name):
    store = RunStore(tmp_path)
    run = saved(store, small_config(name))
    config = replace(small_config(name, level=7), start_from=run)

    trainer = Trainer(config, knowledge=store.knowledge_for(config))

    observations = torch.rand(8, trainer.approach.inputs)
    torch.testing.assert_close(trainer.approach.act(observations), store.driver(run)[1].act(observations))
    for _ in range(2):
        trainer.advance()


def test_a_saved_driver_keeps_its_shape_and_approach(tmp_path, small_config):
    store = RunStore(tmp_path)
    run = saved(store, small_config("ppo"))

    with pytest.raises(ConfigError, match="Looks back"):
        store.knowledge_for(replace(small_config("ppo", looks_back=1), start_from=run))
    with pytest.raises(ConfigError, match="own approach"):
        store.knowledge_for(replace(small_config("sac"), start_from=run))
