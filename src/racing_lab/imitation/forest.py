"""Approach: random forest. Many decision trees, each a game of "20 questions", vote together.

How one tree grows:

    1. try questions like "is the distance ahead below 12 m?" for several sensors and thresholds
    2. keep the question that separates the examples into the two most uniform groups
    3. do the same again inside each group, until it is deep enough or too small
    4. every final group (leaf) answers with the average of its examples

One deep tree learns its examples by heart (overfitting). In a forest every tree sees other random examples
and other sensors, so their individual mistakes average out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from racing_lab.approaches.base import Inspection, Setting, Workshop
from racing_lab.imitation.imitator import Imitator
from racing_lab.world.car import TOP_SPEED
from racing_lab.world.sensors import CHANGE_SCALE, FEATURES, MIDDLE, SENSOR_RANGE, feature_name

__all__ = ["ForestImitator", "Tree", "grow_tree"]

QUESTIONS_PER_SENSOR = 24  # thresholds tried per sensor
SMALLEST_LEAF = 4  # examples; smaller groups are not split any further
SENSORS_PER_QUESTION = 5  # random sensors considered for each question


@dataclass
class Tree:
    """A grown tree as a table with one row per node."""

    nodes: np.ndarray  # [nodes, 6]: sensor (-1 for a leaf), threshold, left node, right node, steering, throttle

    def leaf_of(self, seen: np.ndarray) -> np.ndarray:
        """Let every row answer the questions from the top until it reaches a leaf."""
        node = np.zeros(len(seen), dtype=int)
        while True:
            sensor = self.nodes[node, 0].astype(int)
            asking = sensor >= 0
            if not asking.any():
                return node
            goes_left = seen[np.arange(len(seen)), sensor] < self.nodes[node, 1]
            following = np.where(goes_left, self.nodes[node, 2], self.nodes[node, 3]).astype(int)
            node = np.where(asking, following, node)

    def predict(self, seen: np.ndarray) -> np.ndarray:
        """The average answer stored in each row's leaf."""
        return self.nodes[self.leaf_of(seen), 4:]


def _best_question(seen: np.ndarray, shown: np.ndarray, sensors: np.ndarray) -> tuple[int, np.float32] | None:
    """The sensor and threshold that make both groups as uniform as possible."""
    best, best_error = None, np.inf
    for sensor in sensors:
        order = np.argsort(seen[:, sensor])
        values, answers = seen[order, sensor], shown[order]
        cuts = np.unique(np.linspace(1, len(values) - 1, QUESTIONS_PER_SENSOR).astype(int))
        cuts = cuts[values[cuts] > values[cuts - 1]]  # a threshold must lie between two different values
        if len(cuts) == 0:
            continue
        # Squared error of a group around its own average = sum of squares - (sum)² / size.
        # Only the second part depends on the cut, and running totals give it for all cuts at once.
        running = answers.cumsum(0)
        left, total = running[cuts - 1], running[-1]
        error = -((left**2).sum(1) / cuts + ((total - left) ** 2).sum(1) / (len(values) - cuts))
        winner = error.argmin()
        if error[winner] < best_error:
            best_error = error[winner]
            best = int(sensor), values[cuts[winner]]  # the first value of the right group, so neither group is empty
    return best


def grow_tree(seen: np.ndarray, shown: np.ndarray, depth: int, random: np.random.Generator) -> Tree:
    """Grow one tree from the top down."""
    nodes = [[-1.0, 0.0, 0, 0, *shown.mean(0)]]
    unfinished = [(0, np.arange(len(seen)), 0)]  # node number, its examples, its depth
    while unfinished:
        node, rows, level = unfinished.pop()
        if level >= depth or len(rows) < 2 * SMALLEST_LEAF:
            continue
        sensors = random.choice(seen.shape[1], SENSORS_PER_QUESTION, replace=False)
        question = _best_question(seen[rows], shown[rows], sensors)
        if question is None:
            continue
        sensor, threshold = question
        goes_left = seen[rows, sensor] < threshold
        nodes[node][:4] = [sensor, threshold, len(nodes), len(nodes) + 1]
        for group in (rows[goes_left], rows[~goes_left]):
            unfinished.append((len(nodes), group, level + 1))
            nodes.append([-1.0, 0.0, 0, 0, *shown[group].mean(0)])
    return Tree(np.array(nodes, dtype=np.float32))


class ForestImitator(Imitator):
    """Random forest regression. Every update grows one more tree."""

    settings = (
        *Imitator.settings,
        Setting("trees", "Trees", 30, 1, 100, "Size of the forest. After that, new trees replace the oldest."),
        Setting("depth", "Depth", 10, 1, 20, "Questions in a row. Try 1 tree with depth 20 to see overfitting."),
    )

    def __init__(self, workshop: Workshop):
        super().__init__(workshop)
        self.max_trees = int(workshop.settings["trees"])
        self.depth = int(workshop.settings["depth"])
        self.trees: list[Tree] = []

    def fit(self) -> None:
        """Grow a tree on a random draw of the examples, in which some appear twice and some never."""
        rows = self.shuffle.integers(len(self.seen), size=min(len(self.seen), 12_000))
        self.trees.append(grow_tree(self.seen[rows], self.shown[rows], self.depth, self.shuffle))
        self.trees = self.trees[-self.max_trees :]

    def predict(self, seen: np.ndarray) -> np.ndarray:
        """Average over all trees."""
        if not self.trees:
            return np.zeros((len(seen), 2), dtype=np.float32)
        return np.mean([tree.predict(seen) for tree in self.trees], axis=0)

    def inspect(self, observation: Tensor) -> Inspection:
        """Follow the questions of the newest tree."""
        steering, throttle = self.act(observation[None])[0].tolist()
        explanation = [f"{len(self.trees)} trees vote. These are the questions of the newest one:"]
        seen = observation.cpu().numpy()
        nodes = self.trees[-1].nodes if self.trees else np.array([[-1, 0, 0, 0, 0, 0]])
        node = 0
        while nodes[node, 0] >= 0:
            sensor, threshold = int(nodes[node, 0]), nodes[node, 1]
            is_speed = sensor % FEATURES == FEATURES - 1
            scale, unit = (TOP_SPEED, "m/s") if is_speed else (SENSOR_RANGE, "m")
            answer = seen[sensor] < threshold
            if sensor >= FEATURES:  # a change since an earlier moment, see Race.observe
                threshold = (threshold - MIDDLE) / CHANGE_SCALE
            explanation.append(
                f"{feature_name(sensor)} below {threshold * scale:.1f} {unit}? {'Yes' if answer else 'No'}"
            )
            node = int(nodes[node, 2] if answer else nodes[node, 3])
        explanation.append(f"Its answer: steer {nodes[node, 4]:+.2f}, throttle {nodes[node, 5]:+.2f}")
        return Inspection(action=(steering, throttle), explanation=explanation)

    def export_state(self) -> dict[str, Tensor]:
        """One table per tree."""
        return {f"tree{i}": torch.from_numpy(tree.nodes) for i, tree in enumerate(self.trees)}

    def import_state(self, state: dict[str, Tensor]) -> None:
        """Restore all trees."""
        self.trees = [Tree(state[f"tree{i}"].numpy()) for i in range(len(state))]
