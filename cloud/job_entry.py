"""Runs inside the SageMaker container: one normal training without a browser.

SageMaker passes every hyperparameter as `--name value` and uploads whatever lies in SM_MODEL_DIR at the end.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

from racing_lab.cli import train
from racing_lab.training.config import RunConfig


def main() -> None:
    """Read the job's parameters and train."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="RunConfig as base64-encoded JSON")
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    options = parser.parse_args()
    config = RunConfig.checked(json.loads(base64.urlsafe_b64decode(options.config)))
    train(config, Path(os.environ["SM_MODEL_DIR"]), options.minutes, options.device)


if __name__ == "__main__":
    main()
