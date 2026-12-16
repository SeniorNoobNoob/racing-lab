"""Configuration, saved runs, the coach, the analysis tools and the live session."""

from __future__ import annotations

import queue
from typing import Any

import pytest
import torch

from racing_lab.analysis.policy_map import LANES, policy_map
from racing_lab.analysis.situations import find_situations, k_means, principal_components
from racing_lab.cli import train
from racing_lab.training.coach import advise
from racing_lab.training.config import ConfigError, RunConfig
from racing_lab.training.live import LiveSession, SessionError
from racing_lab.training.runs import RunError, RunStore
from racing_lab.training.trainer import Trainer, build_approach
from racing_lab.world.levels import LEVELS
from racing_lab.world.track import STATIONS


def score(finished: float = 0.0, crashed: float = 1.0, progress: float = 0.5) -> dict[str, Any]:
    return {"finished": finished, "crashed": crashed, "progress": progress, "best_lap": None, "mean_lap": None}


def evaluation(known: dict[str, Any], unseen: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"update": 10, "steps": 1000, "seconds": 1.0, "known": known, "unseen": unseen}


@pytest.mark.parametrize(
    "bad",
    [
        {"approach": "magic"},
        {"approach": "ppo", "level": 7},
        {"approach": "ppo", "reward": "money"},
        {"approach": "ppo", "seed": -1},
        {"approach": "ppo", "settings": {"learning_rate": 99}},
        {"approach": "ppo", "settings": {"learning_rate": float("nan")}},
        {"approach": "ppo", "settings": {"unknown": 1}},
        {"approach": "ppo", "settings": {"cars": "many"}},
    ],
)
def test_bad_configuration_is_refused(bad):
    with pytest.raises(ConfigError):
        RunConfig.checked(bad)


def test_missing_settings_get_their_defaults():
    config = RunConfig.checked({"approach": "ppo", "settings": {"cars": 32}})

    assert config.settings["cars"] == 32
    assert config.settings["clip"] == 0.2


def test_run_without_browser_is_saved_and_can_be_loaded(tmp_path, small_config):
    store = RunStore(tmp_path)
    config = small_config("ppo")
    folder = store.new_folder(config)

    train(config, folder, minutes=0.005, device="cpu")

    [run] = store.list()
    assert run["config"] == config.as_dict()
    assert store.replays(run["id"], 0)[0]["points"]
    build_approach(config, torch.device("cpu")).import_state(store.model(run["id"]))


@pytest.mark.parametrize("name", ["../secret", "", "missing", "a/b"])
def test_run_names_cannot_leave_the_folder(tmp_path, name):
    with pytest.raises(RunError):
        RunStore(tmp_path / "runs").load(name)


def test_damaged_run_does_not_hide_the_others(tmp_path):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "run.json").write_text("{", "utf-8")

    assert RunStore(tmp_path).list() == []


def test_exploding_numbers_end_the_training_with_advice(small_config):
    trainer = Trainer(small_config("ppo"))
    trainer.approach.train_step = lambda: {"reward": float("nan")}

    with pytest.raises(FloatingPointError, match="learning rate"):
        trainer.advance()


def titles(history: list[dict[str, Any]], evaluations: list[dict[str, Any]]) -> set[str]:
    return {hint.title for hint in advise(history, evaluations)}


def test_coach_recognizes_parked_cars():
    assert "Parked" in titles([], [evaluation(score(crashed=0, progress=0.01))])


def test_coach_recognizes_overfitting():
    rows = [{"update": i, "training_error": 0.01, "validation_error": 0.05} for i in range(20)]

    assert "Overfitting" in titles(rows, [evaluation(score())])


def test_coach_recognizes_a_learning_rate_that_is_too_high(small_config):
    trainer = Trainer(small_config("linear", learning_rate=3.0))
    rows = [trainer.advance().row() for _ in range(20)]

    assert "Exploded" in titles(rows, [evaluation(score())])


def test_coach_compares_known_and_unseen_tracks():
    good, bad = score(finished=1, crashed=0, progress=1), score(progress=0.4)

    assert "Does not generalize yet" in titles([], [evaluation(good, bad)])
    assert "Generalizes" in titles([], [evaluation(good, good)])


def test_coach_notices_forgetting():
    assert "Got worse" in titles([], [evaluation(score(progress=0.9)), evaluation(score(progress=0.2))])


def test_k_means_separates_two_clouds():
    random = torch.Generator().manual_seed(0)
    points = torch.cat((torch.randn(50, 3, generator=random), torch.randn(50, 3, generator=random) + 20))

    group, _ = k_means(points, 2, random)

    assert len(group[:50].unique()) == len(group[50:].unique()) == 1
    assert group[0] != group[-1]


def test_principal_components_find_the_long_direction():
    random = torch.Generator().manual_seed(0)
    points = torch.randn(500, 3, generator=random) * torch.tensor([0.1, 10.0, 0.1])

    directions, share = principal_components(points)

    assert abs(float(directions[0, 1])) > 0.99
    assert float(share[0]) > 0.99


def test_analysis_describes_the_driver(small_config):
    approach = build_approach(small_config("ppo"), torch.device("cpu"))

    spots = policy_map(approach, LEVELS[4], speed=10)
    situations = find_situations(approach, LEVELS[4])

    assert len(spots["steering"]) == len(spots["values"]) == STATIONS * LANES
    assert sum(group["share"] for group in situations["groups"]) == pytest.approx(1, abs=0.01)


# ---- Live session ----


@pytest.fixture
def session(tmp_path):
    session = LiveSession(RunStore(tmp_path))
    yield session
    session.end()


def wait_for(listener: queue.Queue, kind: str, condition=lambda message: True) -> dict[str, Any]:
    while True:
        message = listener.get(timeout=20)
        if message["kind"] == kind and condition(message):
            return message


def is_paused(message: dict[str, Any]) -> bool:
    return message["status"]["state"] == "paused"


def test_live_training_can_be_watched_paused_and_stepped(session, small_config):
    listener = session.listen()
    session.start(small_config("ppo"))
    wait_for(listener, "update")
    wait_for(listener, "film")

    session.control("pause")
    wait_for(listener, "status", is_paused)
    before = session.ask(lambda trainer: trainer.updates)
    session.control("step")
    wait_for(listener, "status", is_paused)

    assert session.ask(lambda trainer: trainer.updates) == before + 1


def test_late_listener_gets_the_whole_story(session, small_config):
    early = session.listen()
    session.start(small_config("q_table"))
    wait_for(early, "update", lambda m: m["row"]["update"] >= 3)

    snapshot = session.listen().get(timeout=5)

    assert snapshot["config"]["approach"] == "q_table"
    assert len(snapshot["history"]) >= 3
    assert snapshot["evaluations"]


def test_questions_without_a_training_are_refused(session):
    with pytest.raises(SessionError):
        session.ask(lambda trainer: None)
    with pytest.raises(SessionError):
        session.control("pause")


def test_forgotten_training_pauses_by_itself(session, small_config):
    listener = session.listen()

    session.start(small_config("rules"))

    status = wait_for(listener, "status", is_paused)
    assert "by itself" in status["status"]["message"]


def test_exploding_training_is_reported_not_hidden(session, small_config):
    listener = session.listen()

    session.start(small_config("network", learning_rate=2.0, momentum=0.99))

    status = wait_for(listener, "status", lambda m: m["status"]["state"] == "failed")
    assert "learning rate" in status["status"]["message"]
