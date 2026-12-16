"""The safety catches of the cloud part. These tests never contact AWS."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

import launch
import pytest
from settings import CloudSettings, SettingsError

GOOD = "ROLE_ARN=arn:aws:iam::123456789012:role/Test\nBUCKET=my-bucket\n"


def settings_from(folder: Path, text: str) -> CloudSettings:
    (folder / ".env").write_text(text, "utf-8")
    return CloudSettings.from_file(folder / ".env")


@pytest.fixture
def no_aws(monkeypatch):
    def refuse(*_):
        raise AssertionError("AWS must not be contacted")

    monkeypatch.setattr(launch, "submit", refuse)
    monkeypatch.setattr(launch, "session", refuse)


def test_job_receives_the_chosen_configuration():
    job = launch.describe(launch.parse(["preview", "q_table", "--level", "3", "--set", "cars=64"]), None)

    received = json.loads(base64.urlsafe_b64decode(job["hyperparameters"]["config"]))

    assert received == job["config"]
    assert received["settings"] == {"cars": 64}
    assert launch.JOB_NAME.fullmatch(job["name"])


def test_there_is_no_default_command(no_aws):
    with pytest.raises(SystemExit):
        launch.main([])


def test_preview_contacts_nobody(no_aws, capsys):
    launch.main(["preview", "ppo"])

    assert "Nothing was sent" in capsys.readouterr().out


@pytest.mark.parametrize("answer", ["", "y", "yes"])
def test_submit_needs_the_exact_job_name(no_aws, monkeypatch, tmp_path, answer):
    (tmp_path / ".env").write_text(GOOD, "utf-8")
    monkeypatch.setattr(launch, "HERE", tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: answer)

    with pytest.raises(SystemExit, match="Not started"):
        launch.main(["submit", "ppo"])


def test_submit_without_a_person_is_refused(no_aws, monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(GOOD, "utf-8")
    monkeypatch.setattr(launch, "HERE", tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    with pytest.raises(SystemExit, match="Not started"):
        launch.main(["submit", "ppo"])


def test_upload_contains_only_code(tmp_path, monkeypatch):
    source = tmp_path / "source"
    launch.shutil.copytree(launch.SOURCE, source, ignore=launch.shutil.ignore_patterns("runs"))
    (source / "runs" / "some-run").mkdir(parents=True)
    (source / "runs" / "some-run" / "model.pt").write_bytes(b"")
    monkeypatch.setattr(launch, "SOURCE", source)

    tmp_path = tmp_path / "upload"
    tmp_path.mkdir()
    launch.stage(tmp_path)

    files = {path.name for path in tmp_path.rglob("*") if path.is_file()}
    assert {"job_entry.py", "trainer.py", "ppo.toml"} <= files
    assert not any(name.startswith(".env") or name.endswith((".pt", ".pyc")) for name in files)


def test_archive_cannot_write_outside_the_run_folder(tmp_path):
    archive = tmp_path / "model.tar.gz"
    with tarfile.open(archive, "w:gz") as content:
        for name in ("run.json", "../evil.json", "/tmp/evil.json", "sub/run.json", "evil.sh"):
            info = tarfile.TarInfo(name)
            info.size = 2
            content.addfile(info, io.BytesIO(b"{}"))

    launch.unpack(archive, tmp_path / "run")

    assert [path.name for path in (tmp_path / "run").iterdir()] == ["run.json"]
    assert not (tmp_path / "evil.json").exists()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "ROLE_ARN=wrong\nBUCKET=my-bucket\n",
        GOOD + "AWS_ACCESS_KEY_ID=abc\n",
        GOOD + "AWS_PROFILE=me\nAWS_ACCESS_KEY_ID=abc\nAWS_SECRET_ACCESS_KEY=secret\n",
    ],
)
def test_incomplete_settings_are_refused(tmp_path, text):
    with pytest.raises(SettingsError):
        settings_from(tmp_path, text)


def test_keys_do_not_appear_when_settings_are_printed(tmp_path):
    settings = settings_from(tmp_path, GOOD + "AWS_ACCESS_KEY_ID=abc\nAWS_SECRET_ACCESS_KEY=topsecret\n")

    assert settings.login["aws_secret_access_key"] == "topsecret"
    assert "topsecret" not in repr(settings)
