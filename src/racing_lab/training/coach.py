"""The coach looks at the numbers and says in words what they mean. Simple rules, no learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["Hint", "advise"]

PATIENCE = 30  # updates before standing still counts as a problem and not as a beginning
WINDOW = 10  # updates that are averaged, because single updates are noisy


@dataclass(frozen=True)
class Hint:
    """One observation. `tone` is "good", "warning" or "info"."""

    tone: str
    title: str
    text: str


def advise(history: list[dict[str, Any]], evaluations: list[dict[str, Any]], is_fresh: bool = True) -> list[Hint]:
    """Everything worth saying about the run so far, most important first."""
    return _about_driving(evaluations, is_fresh) + (_about_learning(history) if history else [])


def _about_driving(evaluations: list[dict[str, Any]], is_fresh: bool) -> list[Hint]:
    if not evaluations:
        return []
    last, known = evaluations[-1], evaluations[-1]["known"]
    hints = []
    if last["update"] == 0:
        if is_fresh:
            return [Hint("info", "Untrained", "This is the driver before it has learned anything.")]
        return [Hint("info", "Trained before", "This is what the saved driver can do here without further training.")]
    if known["progress"] < 0.05 and known["crashed"] < 0.5 and last["update"] >= PATIENCE:
        hints.append(
            Hint("warning", "Parked", "The cars barely move and do not crash. Does the reward really ask for driving?")
        )
    elif known["finished"] == 1:
        first = next(e for e in evaluations if e["known"]["finished"] == 1)
        hints.append(
            Hint(
                "good",
                "Every car finishes",
                f"First reached after {first['steps']:,} simulated steps. From here on it is about lap time.",
            )
        )
    elif known["finished"] > 0:
        hints.append(Hint("info", "Some cars finish", f"{known['finished']:.0%} of the test drives complete the lap."))
    elif known["crashed"] > 0.5:
        hints.append(
            Hint("info", "Still crashing", f"On average the cars get {known['progress']:.0%} of the way round.")
        )
    if last["unseen"]:
        gap = known["progress"] - last["unseen"]["progress"]
        if gap > 0.15:
            hints.append(
                Hint(
                    "warning",
                    "Does not generalize yet",
                    f"On unknown tracks it gets {gap:.0%} of a lap less far than on the training tracks.",
                )
            )
        elif known["finished"] > 0.5:
            hints.append(Hint("good", "Generalizes", "It drives about as well on tracks it has never seen."))
    best = max(e["known"]["progress"] for e in evaluations)
    if known["progress"] < best - 0.3:
        hints.append(
            Hint(
                "warning",
                "Got worse",
                f"It once reached {best:.0%} of the lap and now {known['progress']:.0%}. Trial-and-error learners "
                "can forget: their own driving decides what data they see. A lower learning rate often helps.",
            )
        )
    return hints


def _about_learning(history: list[dict[str, Any]]) -> list[Hint]:
    recent = history[-WINDOW:]

    def mean(key: str) -> float | None:
        values = [row[key] for row in recent if key in row]
        return sum(values) / len(values) if values else None

    hints = []
    training, validation = mean("training_error"), mean("validation_error")
    if training is not None and training > 100:
        hints.append(Hint("warning", "Exploded", "The error grows without limit. Lower the learning rate."))
    elif training is not None and validation is not None:
        if validation > 1.5 * training and validation - training > 0.01:
            hints.append(
                Hint(
                    "warning",
                    "Overfitting",
                    f"The error on unknown examples is {validation / max(training, 1e-9):.1f} times as high as on "
                    "known ones. More data or a simpler model helps.",
                )
            )
        elif training > 0.1 and len(history) > 20:
            hints.append(
                Hint("warning", "Underfitting", "Even the known examples are answered badly. The model is too simple.")
            )
    clipped = mean("clipped")
    if clipped is not None and clipped > 0.35:
        hints.append(
            Hint(
                "warning",
                "Steps too large",
                f"{clipped:.0%} of the changes hit the clip limit. Lower the learning rate.",
            )
        )
    explained = mean("explained")
    if explained is not None and len(history) > 20 and explained < 0.3:
        hints.append(
            Hint("warning", "Weak critic", "The critic can hardly predict the reward, so its advice is noisy.")
        )
    exploration = mean("exploration")
    if exploration is not None and exploration > 0.5:
        hints.append(
            Hint("info", "Exploring", f"{exploration:.0%} of the actions are random. Bad driving is expected now.")
        )
    diversity = mean("diversity")
    if diversity is not None and diversity < 0.05:
        hints.append(Hint("warning", "Inbreeding", "All drivers are nearly the same. More mutation brings new ideas."))
    q = mean("q")
    if q is not None and q > 25:
        hints.append(Hint("warning", "Overconfident", "The expected reward is higher than any drive can earn."))
    return hints
