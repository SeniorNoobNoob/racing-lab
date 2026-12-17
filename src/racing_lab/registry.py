"""The list of all approaches, in the order in which they are best learned."""

from __future__ import annotations

from racing_lab.approaches.base import Approach
from racing_lab.approaches.dqn import Dqn
from racing_lab.approaches.evolution import Evolution
from racing_lab.approaches.neat import Neat
from racing_lab.approaches.ppo import Ppo
from racing_lab.approaches.q_table import QTable
from racing_lab.approaches.reinforce import Reinforce
from racing_lab.approaches.rules import Rules
from racing_lab.approaches.sac import Sac
from racing_lab.imitation.forest import ForestImitator
from racing_lab.imitation.linear import LinearImitator
from racing_lab.imitation.neighbors import NeighborImitator
from racing_lab.imitation.network import NetworkImitator

__all__ = ["APPROACHES"]

APPROACHES: dict[str, type[Approach]] = {
    "rules": Rules,
    "linear": LinearImitator,
    "neighbors": NeighborImitator,
    "forest": ForestImitator,
    "network": NetworkImitator,
    "evolution": Evolution,
    "neat": Neat,
    "q_table": QTable,
    "dqn": Dqn,
    "reinforce": Reinforce,
    "ppo": Ppo,
    "sac": Sac,
}
