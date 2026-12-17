"""The command line.

racing-lab                                    open the web app
racing-lab train ppo --level 3 --minutes 2    train without a browser
racing-lab exam RUN_ID                        drive a saved model on all levels
"""  # noqa: D205, D415

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path
from typing import Any

import torch

from racing_lab.registry import APPROACHES
from racing_lab.server.app import create_server
from racing_lab.training.config import ConfigError, RunConfig
from racing_lab.training.evaluate import Score, evaluate
from racing_lab.training.runs import RunError, RunRecorder, RunStore
from racing_lab.training.trainer import Trainer
from racing_lab.world.levels import LEVELS
from racing_lab.world.rewards import REWARDS

__all__ = ["main", "train"]

THREADS = 4  # measured: more threads do not make these small networks faster (docs/DECISIONS.md)


def _describe(score: Score) -> str:
    lap = f"best lap {score.best_lap:5.1f} s" if score.best_lap else "no full lap    "
    return f"{score.progress:5.0%} of the lap | {score.finished:4.0%} finish | {lap}"


def train(config: RunConfig, folder: Path, minutes: float, device: str) -> None:
    """Train for a fixed time without a browser and save the run to `folder`. Used by the cloud job, too."""
    _train(RunRecorder(folder, Trainer(config, torch.device(device))), minutes)


def _train(recorder: RunRecorder, minutes: float) -> None:
    trainer, end = recorder.trainer, recorder.trainer.seconds + minutes * 60
    evaluation = trainer.first_test()
    recorder.test_drive(evaluation)
    print(f"{'before':>12} | {_describe(evaluation.known)}", flush=True)
    while trainer.seconds < end:
        update = trainer.advance()
        recorder.update(update)
        if update.evaluation:
            print(f"{update.steps:12,} | {_describe(update.evaluation.known)}", flush=True)
    recorder.test_drive(evaluate(trainer.approach, trainer.level, trainer.updates, trainer.seconds))
    print(f"Saved to {recorder.folder}")


def _exam(store: RunStore, run_id: str) -> None:
    config, approach = store.driver(run_id)
    print(f"{config.approach}, trained on level {config.level}")
    for level in LEVELS.values():
        result = evaluate(approach, level)
        print(f"  {level.number} {level.name:17} | {_describe(result.known)}")
        if result.unseen:
            print(f"  {'':2}{'(unseen tracks)':17} | {_describe(result.unseen)}")


def _serve(store: RunStore, port: int, open_browser: bool) -> None:
    server, session = create_server(port, store)
    url = f"http://{server.server_address[0]}:{server.server_address[1]}"
    print(f"Racing Lab is running at {url} (Ctrl+C ends it)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        session.end()
        server.server_close()


def _setting(text: str) -> tuple[str, float]:
    key, _, value = text.partition("=")
    try:
        return key, float(value) if "." in value or "e" in value else int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use the form name=number, for example cars=128") from None


def _default_runs() -> Path:
    """The project's own runs folder, no matter from where the program is started (PyCharm uses the file's folder)."""
    project = Path(__file__).resolve().parents[2]
    return (project if (project / "pyproject.toml").is_file() else Path.cwd()) / "runs"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="racing-lab", description="Watch twelve approaches learn to race.")
    parser.add_argument("--runs", type=Path, default=_default_runs(), help="folder for saved runs")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    commands = parser.add_subparsers(dest="command")

    training = commands.add_parser("train", help="train without a browser")
    training.add_argument("approach", choices=APPROACHES)
    training.add_argument("--level", type=int, choices=LEVELS, default=1)
    training.add_argument("--reward", choices=REWARDS, default="progress")
    training.add_argument("--seed", type=int, default=1)
    training.add_argument("--from", dest="start_from", metavar="RUN_ID", help="train this saved driver further")
    training.add_argument("--minutes", type=float, default=1.0)
    training.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    training.add_argument("--set", type=_setting, action="append", default=[], metavar="NAME=NUMBER")

    exam = commands.add_parser("exam", help="drive a saved model on all levels")
    exam.add_argument("run", help="folder name inside the runs folder")
    return parser


def main(arguments: list[str] | None = None) -> None:
    """Entry point of the `racing-lab` command."""
    parser = _parser()
    options: Any = parser.parse_args(arguments)
    torch.set_num_threads(THREADS)
    store = RunStore(options.runs)
    try:
        if options.command == "train":
            config = RunConfig.checked(
                {
                    "approach": options.approach,
                    "level": options.level,
                    "reward": options.reward,
                    "seed": options.seed,
                    "settings": dict(options.set),
                    "start_from": options.start_from,
                }
            )
            _train(store.open(config, torch.device(options.device)), options.minutes)
        elif options.command == "exam":
            _exam(store, options.run)
        else:
            _serve(store, options.port, not options.no_browser)
    except (ConfigError, RunError, FloatingPointError) as error:
        raise SystemExit(f"Error: {error}") from None
