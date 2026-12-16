"""Run one training on AWS SageMaker. Costs money, so it only starts when you clearly say so.

    uv run launch.py preview ppo --level 6 --minutes 10    show what would happen, contact nobody
    uv run launch.py submit  ppo --level 6 --minutes 10    start one PAID job, after you typed its name
    uv run launch.py fetch   JOB_NAME                      wait for a job and copy its result to ../runs

Nothing else in this repository can start a job: the app and the lab never import this folder.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from settings import CloudSettings, SettingsError

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "src" / "racing_lab"
RUNS = HERE.parent / "runs"
OVERHEAD = 900  # seconds on top of the training time for starting up and the last test drive
POLL = 15  # seconds between two looks at a running job
JOB_NAME = re.compile(r"racing-lab-[a-z0-9-]{1,50}")
RESULT_FILE = re.compile(r"(?:\./)?(run\.json|model\.pt|replay-\d+\.json)")


def parse(arguments: list[str] | None = None) -> argparse.Namespace:
    """The command line. `submit` must be spelled out; there is no default command."""
    parser = argparse.ArgumentParser(description="Optional AWS SageMaker runs. Only `submit` costs money.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("preview", "show the job without contacting AWS"), ("submit", "start one PAID job")):
        command = commands.add_parser(name, help=text)
        command.add_argument("approach")
        command.add_argument("--level", type=int, default=6)
        command.add_argument("--reward", default="progress")
        command.add_argument("--seed", type=int, default=1)
        command.add_argument("--minutes", type=float, default=10)
        command.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
        command.add_argument("--set", action="append", default=[], metavar="NAME=NUMBER")
    fetch = commands.add_parser("fetch", help="wait for a job and download its result")
    fetch.add_argument("job")
    options = parser.parse_args(arguments)
    if options.command == "fetch" and not JOB_NAME.fullmatch(options.job):
        parser.error("use the job name that `submit` printed")
    if options.command != "fetch" and not 0 < options.minutes <= 120:
        parser.error("--minutes must be between 0 and 120")
    return options


def describe(options: argparse.Namespace, settings: CloudSettings | None) -> dict[str, Any]:
    """Everything that defines the job, for the preview and for the real thing."""
    chosen = dict(pair.split("=", 1) for pair in options.set)
    config = {
        "approach": options.approach,
        "level": options.level,
        "reward": options.reward,
        "seed": options.seed,
        "settings": {k: float(v) if "." in v or "e" in v else int(v) for k, v in chosen.items()},
    }
    # Base64, because quotes and braces do not reliably survive SageMaker's way to the container's command line.
    encoded = base64.urlsafe_b64encode(json.dumps(config).encode()).decode()
    return {
        "name": f"racing-lab-{options.approach.replace('_', '-')}-l{options.level}-{uuid4().hex[:8]}",
        "region": settings.region if settings else "(from cloud/.env)",
        "instance": settings.instance if settings else "(from cloud/.env)",
        "stops_at_latest_after": f"{int(options.minutes * 60) + OVERHEAD} s",
        "config": config,
        "hyperparameters": {"config": encoded, "minutes": options.minutes, "device": options.device},
    }


def is_confirmed(name: str) -> bool:
    """Ask a person to type the job name. Without a terminal the answer is always no."""
    if not sys.stdin.isatty():
        print("Nothing was started: a paid job needs somebody at the keyboard to confirm it.")
        return False
    return input(f"This starts a PAID AWS job. Type {name} to start it: ").strip() == name


def stage(folder: Path) -> None:
    """Copy only the lab's code and the entry file. No .env, no runs, no git history."""
    ignore = shutil.ignore_patterns("__pycache__", "static", "runs")
    shutil.copytree(SOURCE, folder / "racing_lab", ignore=ignore)
    shutil.copyfile(HERE / "job_entry.py", folder / "job_entry.py")


def session(settings: CloudSettings) -> Any:
    """An AWS session with the login from cloud/.env."""
    import boto3

    return boto3.Session(region_name=settings.region, **settings.login)


def submit(job: dict[str, Any], settings: CloudSettings, minutes: float) -> None:
    """Upload the code and start exactly one job. Returns without waiting for it."""
    import sagemaker
    from sagemaker.pytorch import PyTorch

    root = f"s3://{settings.bucket}/racing-lab"
    with tempfile.TemporaryDirectory() as folder:
        stage(Path(folder))
        estimator = PyTorch(
            entry_point="job_entry.py",
            source_dir=folder,
            role=settings.role_arn,
            image_uri=settings.image,
            instance_count=1,
            instance_type=settings.instance,
            output_path=f"{root}/output",
            code_location=f"{root}/code",
            hyperparameters=job["hyperparameters"],
            max_run=int(minutes * 60) + OVERHEAD,
            sagemaker_session=sagemaker.Session(boto_session=session(settings), default_bucket=settings.bucket),
        )
        estimator.fit(job_name=job["name"], wait=False)


def fetch(name: str, settings: CloudSettings) -> Path:
    """Wait until the job is done and unpack its result next to the local runs."""
    aws = session(settings)
    sagemaker_client = aws.client("sagemaker")
    last = ""
    while True:
        job = sagemaker_client.describe_training_job(TrainingJobName=name)
        status = job["TrainingJobStatus"]
        if status != last:
            print(status, flush=True)
            last = status
        if status in ("Failed", "Stopped"):
            raise SystemExit(f"The job ended without a result: {job.get('FailureReason', status)}")
        if status == "Completed":
            break
        time.sleep(POLL)
    bucket, key = job["ModelArtifacts"]["S3ModelArtifacts"].removeprefix("s3://").split("/", 1)
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "model.tar.gz"
        aws.client("s3").download_file(bucket, key, str(archive))
        return unpack(archive, RUNS / name)


def unpack(archive: Path, target: Path) -> Path:
    """Take only the files a run consists of. Anything else in the archive is ignored."""
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as content:
        for member in content:
            match = RESULT_FILE.fullmatch(member.name)
            source = content.extractfile(member) if match and member.isfile() else None
            if match and source:
                with source, (target / match[1]).open("wb") as copy:
                    shutil.copyfileobj(source, copy)
    if not (target / "run.json").is_file():
        raise SystemExit("The archive contains no run. Look at the job's logs in the SageMaker console.")
    return target


def main(arguments: list[str] | None = None) -> None:
    """Run one command."""
    options = parse(arguments)
    if options.command == "preview":
        print(json.dumps(describe(options, None), indent=2))
        print("Preview only. Nothing was sent to AWS.")
        return
    settings = CloudSettings.from_file(HERE / ".env")
    if options.command == "fetch":
        print(f"Saved to {fetch(options.job, settings)}. Open the Compare page to see it.")
        return
    job = describe(options, settings)
    print(json.dumps(job, indent=2))
    if not is_confirmed(job["name"]):
        raise SystemExit("Not started.")
    submit(job, settings, options.minutes)
    print(f"Started. Closing this window does not stop it.\nGet the result: uv run launch.py fetch {job['name']}")


if __name__ == "__main__":
    try:
        main()
    except SettingsError as error:
        raise SystemExit(f"Error: {error}") from None
