"""The web app end to end over real HTTP on a free port: the main path and the refusals."""

from __future__ import annotations

import http.client
import json
import threading
from typing import Any

import pytest

from racing_lab.registry import APPROACHES
from racing_lab.server.app import create_server
from racing_lab.training.runs import RunStore
from racing_lab.world.levels import LEVELS

LOCAL = {"X-Racing-Lab": "1"}


@pytest.fixture
def port(tmp_path):
    server, session = create_server(0, RunStore(tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    session.end()
    server.shutdown()
    server.server_close()


def request(port: int, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    content = None if body is None else json.dumps(body)
    connection.request(method, path, content, headers or {})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    is_json = response.headers["Content-Type"] == "application/json"
    return response.status, json.loads(data) if is_json else data, response.headers


def test_page_and_its_parts_are_served_with_a_strict_policy(port):
    for path in ("/", "/app.css?v=1", "/js/main.js", "/icon.svg"):
        status, content, headers = request(port, "GET", path)
        assert status == 200
        assert content
        assert "script-src 'self'" in headers["Content-Security-Policy"]
        assert "unsafe" not in headers["Content-Security-Policy"]


def test_catalog_describes_every_approach(port):
    _, catalog, _ = request(port, "GET", "/api/catalog")

    assert [a["id"] for a in catalog["approaches"]] == list(APPROACHES)
    assert all(a["chapters"] and a["steps"] and a["experiments"] for a in catalog["approaches"])
    assert len(catalog["levels"]) == len(LEVELS)


@pytest.mark.parametrize("approach", APPROACHES)
def test_source_of_every_approach_can_be_read(port, approach):
    status, source, _ = request(port, "GET", f"/api/source/{approach}")

    assert status == 200
    assert "class " in source["code"]


def test_training_can_be_started_and_questioned(port):
    config = {"approach": "ppo", "level": 2, "settings": {"cars": 16, "rollout": 8}}

    assert request(port, "POST", "/api/start", config, LOCAL)[0] == 200
    status, inspection, _ = request(port, "POST", "/api/inspect", {"observation": [0.5] * 10}, LOCAL)
    assert status == 200
    assert len(inspection["layers"]) == 4
    assert request(port, "POST", "/api/policy-map", {"speed": 5}, LOCAL)[0] == 200
    assert request(port, "POST", "/api/explain", {}, LOCAL)[0] == 200
    assert request(port, "POST", "/api/track", {"track": 0, "unseen": False}, LOCAL)[0] == 200
    status, levels, _ = request(port, "POST", "/api/all-levels", {}, LOCAL)
    assert [row["level"] for row in levels] == list(LEVELS)


@pytest.mark.parametrize(
    ("path", "body", "headers", "expected"),
    [
        ("/api/race", {"runs": ["only-one"]}, LOCAL, 400),
        ("/api/camp", {"approaches": ["ppo"], "minutes": 1, "steps": 5}, LOCAL, 400),
        ("/api/camp", {"approaches": ["magic"], "minutes": 1}, LOCAL, 400),
        ("/api/race", {"runs": ["no", "such-run"]}, LOCAL, 404),
        ("/api/race", {"runs": ["a", "b"], "track": 99}, LOCAL, 400),
        ("/api/start", {"approach": "ppo"}, {}, 403),
        ("/api/start", {"approach": "ppo"}, LOCAL | {"Host": "evil.example"}, 403),
        ("/api/start", {"approach": "magic"}, LOCAL, 400),
        ("/api/start", ["not an object"], LOCAL, 400),
        ("/api/start", {"text": "x" * 70_000}, LOCAL, 413),
        ("/api/inspect", {"observation": [5]}, LOCAL, 400),
        ("/api/control", {"action": "pause"}, LOCAL, 409),
        ("/api/explain", {}, LOCAL, 409),
        ("/api/pace", {"pace": "warp"}, LOCAL, 409),
        ("/api/track", {"track": "first"}, LOCAL, 400),
        ("/api/nothing", {}, LOCAL, 404),
    ],
)
def test_wrong_requests_are_refused(port, path, body, headers, expected):
    status, answer, _ = request(port, "POST", path, body, headers)

    assert status == expected
    assert answer["error"]


@pytest.mark.parametrize("path", ["/../cli.py", "/js/../../cli.py", "/api/runs/..%2f..", "/api/source/base"])
def test_other_files_cannot_be_read(port, path):
    assert request(port, "GET", path)[0] == 404
