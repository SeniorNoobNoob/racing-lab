"""What a training run needs to know. Checked once here, so the rest of the code can trust it."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from racing_lab.registry import APPROACHES
from racing_lab.world.levels import LEVELS
from racing_lab.world.rewards import REWARDS

__all__ = ["ConfigError", "RunConfig"]


class ConfigError(ValueError):
    """The requested configuration does not make sense. The message says what to change."""


@dataclass(frozen=True)
class RunConfig:
    """One training run: who learns what, with which settings."""

    approach: str
    level: int
    reward: str
    seed: int
    settings: dict[str, float]
    start_from: str | None = None  # a saved run whose driver is trained further

    @classmethod
    def checked(cls, data: dict[str, Any]) -> RunConfig:
        """Build a config from untrusted input. Missing settings get their defaults; bad values raise ConfigError."""
        approach = data.get("approach")
        if approach not in APPROACHES:
            raise ConfigError(f"Unknown approach. Choose one of: {', '.join(APPROACHES)}.")
        if data.get("level", 1) not in LEVELS:
            raise ConfigError(f"Unknown level. Choose 1 to {max(LEVELS)}.")
        if data.get("reward", "progress") not in REWARDS:
            raise ConfigError(f"Unknown reward. Choose one of: {', '.join(REWARDS)}.")
        seed = data.get("seed", 1)
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**31:
            raise ConfigError("The seed must be a whole number from 0 to 2147483647.")
        start_from = data.get("start_from")
        if start_from is not None and not isinstance(start_from, str):
            raise ConfigError("The run to start from must be a name.")
        return cls(
            approach=approach,
            level=data.get("level", 1),
            reward=data.get("reward", "progress"),
            seed=seed,
            settings=_checked_settings(approach, data.get("settings") or {}),
            start_from=start_from,
        )

    def as_dict(self) -> dict[str, Any]:
        """Plain values for JSON."""
        return asdict(self)


def _checked_settings(approach: str, given: Any) -> dict[str, float]:
    known = {setting.key: setting for setting in APPROACHES[approach].settings}
    if not isinstance(given, dict):
        raise ConfigError("Settings must be a list of names and numbers.")
    unknown = set(given) - set(known)
    if unknown:
        raise ConfigError(f"Unknown setting for {approach}: {', '.join(sorted(unknown))}.")
    result: dict[str, float] = {}
    for key, setting in known.items():
        value = given.get(key, setting.default)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ConfigError(f"{setting.label} must be a number.")
        if not setting.minimum <= value <= setting.maximum:
            raise ConfigError(f"{setting.label} must be between {setting.minimum} and {setting.maximum}.")
        result[key] = int(value) if setting.is_whole else float(value)
    return result
