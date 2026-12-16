"""Reads cloud/.env once into a typed, read-only object. Nothing else looks at credentials."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

__all__ = ["CloudSettings", "SettingsError"]

REGION = "eu-north-1"
INSTANCE = "ml.g4dn.xlarge"
# Amazon's own PyTorch container, the same one Circle Dot used.
IMAGE = "763104351884.dkr.ecr.eu-north-1.amazonaws.com/pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker"
ROLE = re.compile(r"arn:aws:iam::\d{12}:role/[\w+=,.@/-]+")
BUCKET = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")


class SettingsError(ValueError):
    """Something in cloud/.env is missing or wrong. The message never contains a value."""


@dataclass(frozen=True)
class CloudSettings:
    """Where and as whom a job runs."""

    role_arn: str
    bucket: str
    region: str
    instance: str
    image: str
    login: dict[str, str] = field(repr=False)  # arguments for boto3.Session; repr=False keeps keys out of logs

    @classmethod
    def from_file(cls, path: Path) -> CloudSettings:
        """Read and check the file. Raises SettingsError with instructions."""
        if not path.is_file():
            raise SettingsError("cloud/.env is missing. Copy cloud/.env.example and fill it in.")
        values = {k: (v or "").strip() for k, v in dotenv_values(path, interpolate=False).items()}
        if not ROLE.fullmatch(values.get("ROLE_ARN", "")):
            raise SettingsError("ROLE_ARN in cloud/.env must be a SageMaker role ARN.")
        if not BUCKET.fullmatch(values.get("BUCKET", "")):
            raise SettingsError("BUCKET in cloud/.env must be a plain S3 bucket name.")
        return cls(
            role_arn=values["ROLE_ARN"],
            bucket=values["BUCKET"],
            region=values.get("REGION") or REGION,
            instance=values.get("INSTANCE") or INSTANCE,
            image=values.get("IMAGE") or IMAGE,
            login=_login(values),
        )


def _login(values: dict[str, str]) -> dict[str, str]:
    profile = values.get("AWS_PROFILE")
    key, secret = values.get("AWS_ACCESS_KEY_ID"), values.get("AWS_SECRET_ACCESS_KEY")
    token = values.get("AWS_SESSION_TOKEN")
    if profile and (key or secret or token):
        raise SettingsError("Use either AWS_PROFILE or keys in cloud/.env, not both.")
    if bool(key) != bool(secret) or (token and not key):
        raise SettingsError("AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY belong together.")
    if profile:
        return {"profile_name": profile}
    if key and secret:
        login = {"aws_access_key_id": key, "aws_secret_access_key": secret}
        return login | ({"aws_session_token": token} if token else {})
    return {}
