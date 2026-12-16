"""Shared helpers: a small config so that tests train for a moment instead of a minute."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from racing_lab.registry import APPROACHES
from racing_lab.training.config import RunConfig

SMALL = {"cars": 16, "population": 16, "laps": 1, "elite": 4, "duration": 50, "rollout": 16, "memory": 2000, "trees": 3}


@pytest.fixture(autouse=True)
def _few_threads() -> None:
    torch.set_num_threads(2)


@pytest.fixture
def small_config() -> Callable[..., RunConfig]:
    """Build a config with few cars: small_config("ppo", level=3)."""

    def build(approach: str, level: int = 1, reward: str = "progress", **settings: Any) -> RunConfig:
        known = {s.key for s in APPROACHES[approach].settings}
        small = {key: value for key, value in SMALL.items() if key in known}
        return RunConfig.checked(
            {"approach": approach, "level": level, "reward": reward, "seed": 3, "settings": small | settings}
        )

    return build
