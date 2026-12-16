"""Texts of the app. One TOML file per approach, so explanations can be edited without touching code."""

from __future__ import annotations

import tomllib
from importlib import resources
from typing import Any

from racing_lab.registry import APPROACHES

__all__ = ["glossary", "lesson", "source_code"]


def _read(name: str) -> dict[str, Any]:
    return tomllib.loads((resources.files("racing_lab") / "lessons" / name).read_text("utf-8"))


def lesson(approach: str) -> dict[str, Any]:
    """Everything the app says about one approach, with links to the matching video chapters."""
    text = _read(f"{approach}.toml")
    video = _read("chapters.toml")
    chapters = []
    for number in text["chapters"]:
        chapter = video["chapters"][str(number)]
        chapters.append(
            {"number": number, "title": chapter["title"], "url": f"{video['video']}&t={chapter['second']}s"}
        )
    return text | {"id": approach, "idea": " ".join(text["idea"].split()), "chapters": chapters}


def glossary() -> list[dict[str, str]]:
    """Terms and their meaning."""
    return _read("glossary.toml")["term"]


def source_code(approach: str) -> dict[str, str]:
    """The file that implements an approach, to be read inside the app."""
    if approach not in APPROACHES:
        raise KeyError(approach)
    path = _read(f"{approach}.toml")["source"]
    return {"path": f"src/racing_lab/{path}", "code": (resources.files("racing_lab") / path).read_text("utf-8")}
