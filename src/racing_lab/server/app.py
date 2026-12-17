"""The HTTP server. Only reachable from this computer.

GET  /api/catalog                         levels, approaches, texts
GET  /api/events                          live stream: show, updates, test drives (server-sent events)
GET  /api/source/<approach>               the code that implements an approach
GET  /api/runs, /api/runs/<id>            saved runs
GET  /api/runs/<id>/replays/<update>      recorded test drives
POST /api/start, /api/control, /api/pace  control the training
POST /api/explain                         do one update and tell its story
POST /api/track                           choose the track of the live show
POST /api/race                            let saved drivers race each other, on one course or on all
GET  /api/records                         fastest lap of every course
GET  /api/camp                            how far the training camp is
POST /api/camp, /api/camp/stop            train several approaches with the same budget
POST /api/inspect, /api/policy-map, /api/situations, /api/all-levels   ask the current driver
"""  # noqa: D205, D415

from __future__ import annotations

import json
import queue
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any

import torch

from racing_lab.analysis.policy_map import policy_map
from racing_lab.analysis.situations import find_situations
from racing_lab.approaches.base import LOOKS_BACK
from racing_lab.lessons import source_code
from racing_lab.registry import APPROACHES
from racing_lab.server.catalog import catalog
from racing_lab.training.camp import Budget, Camp
from racing_lab.training.config import ConfigError, RunConfig
from racing_lab.training.evaluate import evaluate
from racing_lab.training.grand_prix import MOST_DRIVERS, MOST_LAPS, championship, race_drivers
from racing_lab.training.live import LiveSession, SessionError
from racing_lab.training.runs import RunError, RunStore
from racing_lab.world.car import TOP_SPEED
from racing_lab.world.levels import LEVELS

__all__ = ["create_server"]

HOST = "127.0.0.1"
MAX_BODY = 64 * 1024  # bytes
HEARTBEAT = 10.0  # seconds between two signs of life on a quiet stream
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}
CONTENT_SECURITY_POLICY = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'"


class BadRequestError(ValueError):
    """The request is malformed. The message says how."""


def _static_files() -> dict[str, tuple[str, bytes]]:
    """Read all files of the web page once. Only these can ever be requested, so no path can escape."""
    files = {}
    root = resources.files("racing_lab") / "static"
    for folder, prefix in ((root, "/"), (root / "js", "/js/")):
        for file in folder.iterdir():
            ending = "." + file.name.rsplit(".", 1)[-1]
            if file.is_file() and ending in CONTENT_TYPES:
                files[prefix + file.name] = (CONTENT_TYPES[ending], file.read_bytes())
    files["/"] = files["/index.html"]
    return files


def _number(body: dict[str, Any], key: str, default: float) -> float:
    value = body.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise BadRequestError(f"“{key}” must be a number.")
    return float(value)


class Api:
    """One method per request. Gets checked JSON, returns plain data."""

    def __init__(self, session: LiveSession, store: RunStore):
        self.session = session
        self.store = store
        self.catalog = catalog()
        self.camp = Camp(store)

    def get(self, path: str) -> Any:
        """Answer a GET request or raise LookupError."""
        match path.strip("/").split("/")[1:]:
            case ["catalog"]:
                return self.catalog
            case ["source", approach]:
                return source_code(approach)
            case ["runs"]:
                return self.store.list()
            case ["records"]:
                return self.store.records()
            case ["camp"]:
                return self.camp.status()
            case ["runs", run_id]:
                return self.store.load(run_id)
            case ["runs", run_id, "replays", update] if update.isdecimal():
                return self.store.replays(run_id, int(update))
        raise LookupError("There is nothing at this address.")

    def post(self, path: str, body: dict[str, Any]) -> Any:
        """Answer a POST request or raise LookupError."""
        actions: dict[str, Callable[[dict[str, Any]], Any]] = {
            "/api/start": self._start,
            "/api/camp": self._start_camp,
            "/api/camp/stop": lambda b: self.camp.stop(),
            "/api/control": self._control,
            "/api/pace": lambda b: self.session.set_pace(str(b.get("pace"))),
            "/api/explain": lambda b: self.session.explain_update(),
            "/api/track": self._track,
            "/api/race": self._race,
            "/api/inspect": self._inspect,
            "/api/policy-map": self._policy_map,
            "/api/situations": lambda b: self.session.ask(lambda t: find_situations(t.approach, t.level)),
            "/api/all-levels": lambda b: self.session.ask(self._all_levels),
        }
        if path not in actions:
            raise LookupError("There is nothing at this address.")
        return actions[path](body)

    def _start(self, body: dict[str, Any]) -> None:
        config = RunConfig.checked(body)
        self._refuse_during_camp()
        self.session.start(config)

    def _refuse_during_camp(self) -> None:
        if self.camp.is_running:  # both would take computing time from each other, and the camp would not be fair
            raise SessionError("A training camp is running on the Race page. Wait for it or stop it first.")

    def _control(self, body: dict[str, Any]) -> None:
        action = str(body.get("action"))
        if action == "resume":
            self._refuse_during_camp()
        self.session.control(action)

    def _start_camp(self, body: dict[str, Any]) -> None:
        approaches = body.get("approaches")
        if not isinstance(approaches, list) or not 1 <= len(approaches) <= len(APPROACHES):
            raise BadRequestError("Choose who should be trained.")
        shared = {key: body[key] for key in ("level", "reward", "seed") if key in body}
        looks_back = int(_number(body, LOOKS_BACK.key, 0))
        configs = []
        for approach in approaches:
            config = RunConfig.checked({"approach": approach, **shared})  # also refuses unknown approaches
            has_memory = LOOKS_BACK in APPROACHES[approach].settings
            configs.append(
                RunConfig.checked(config.as_dict() | {"settings": {LOOKS_BACK.key: looks_back}})
                if has_memory
                else config
            )
        minutes, steps = _number(body, "minutes", 0), _number(body, "steps", 0)
        if (minutes > 0) == (steps > 0) or not 0 <= minutes <= 120 or not 0 <= steps <= 1e8:
            raise BadRequestError("Give either minutes (up to 120) or steps (up to 100 million) as the budget.")
        if self.session.is_running:
            self.session.control("pause")
        self.camp.start(configs, Budget(seconds=minutes * 60 or None, steps=int(steps) or None))

    def _inspect(self, body: dict[str, Any]) -> Any:
        values = body.get("observation")
        if not isinstance(values, list) or not all(isinstance(v, (int, float)) and -3 <= v <= 4 for v in values):
            raise BadRequestError("An observation is a list of numbers from 0 to 1, for changes from -3 to 4.")
        try:
            return self.session.inspect(torch.tensor(values, dtype=torch.float32))
        except ValueError as error:
            raise BadRequestError(str(error)) from None

    def _track(self, body: dict[str, Any]) -> None:
        track, unseen = body.get("track"), body.get("unseen")
        if type(track) is not int or type(unseen) is not bool or track < 0:
            raise BadRequestError("A track has a number and is unseen or not.")
        self.session.choose_track(track, unseen)

    def _race(self, body: dict[str, Any]) -> Any:
        runs, track, laps = body.get("runs"), body.get("track", 0), body.get("laps", 2)
        unseen, contact = body.get("unseen", False), body.get("contact", True)
        if not isinstance(runs, list) or not all(isinstance(run, str) for run in runs):
            raise BadRequestError("Say which saved runs should race.")
        if not 2 <= len(runs) <= MOST_DRIVERS:
            raise BadRequestError(f"A race needs 2 to {MOST_DRIVERS} drivers.")
        if type(laps) is not int or not 1 <= laps <= MOST_LAPS:
            raise BadRequestError(f"A race has 1 to {MOST_LAPS} laps.")
        if type(unseen) is not bool or type(contact) is not bool:
            raise BadRequestError("“unseen” and “contact” are true or false.")
        if body.get("level") == "all":
            return championship([self.store.driver(run)[1] for run in runs], laps, contact)
        number = body.get("level", 1)
        level = LEVELS.get(number) if type(number) is int else None
        tracks = () if level is None else level.unseen_tracks if unseen else level.tracks
        if type(track) is not int or not 0 <= track < len(tracks):
            raise BadRequestError("There is no such track.")
        race = race_drivers([self.store.driver(run)[1] for run in runs], level, track, unseen, laps, contact)
        course = {"level": number, "track": track, "unseen": unseen}
        return {"heats": race["heats"], "laps": laps, "results": race["results"], "races": [course | race]}

    def _policy_map(self, body: dict[str, Any]) -> Any:
        speed = _number(body, "speed", TOP_SPEED / 2)
        return self.session.ask(lambda t: policy_map(t.approach, t.level, speed))

    @staticmethod
    def _all_levels(trainer: Any) -> list[dict[str, Any]]:
        """Send the current driver to every level, also those it was not trained on."""
        results = []
        for level in LEVELS.values():
            summary = evaluate(trainer.approach, level).summary()
            results.append({"level": level.number, "name": level.name, **summary})
        return results


class Handler(BaseHTTPRequestHandler):
    """Parses requests, checks where they come from, sends answers."""

    api: Api
    files: dict[str, tuple[str, bytes]]
    protocol_version = "HTTP/1.1"
    timeout = 30  # seconds a silent browser may block a thread

    def log_message(self, format: str, *args: Any) -> None:
        """Stay quiet. The terminal is for training messages and bugs."""

    def do_GET(self) -> None:  # noqa: N802 (name is given by http.server)
        """Static files, data and the live stream."""
        path = self.path.split("?", 1)[0]
        if not self._is_local():
            return
        if path in self.files:
            kind, content = self.files[path]
            self._answer(HTTPStatus.OK, kind, content)
        elif path == "/api/events":
            self._stream()
        else:
            self._json(lambda: self.api.get(path))

    def do_POST(self) -> None:  # noqa: N802
        """Control and questions."""
        if not self._is_local():
            return
        # Other websites cannot set this header without permission, so they cannot start trainings here.
        if self.headers.get("X-Racing-Lab") != "1":
            self.close_connection = True
            self._answer_json(HTTPStatus.FORBIDDEN, {"error": "The header X-Racing-Lab is missing."})
            return
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or int(size) > MAX_BODY:
            self.close_connection = True
            self._answer_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "The request is too large."})
            return
        raw = self.rfile.read(int(size))
        self._json(lambda: self.api.post(self.path, self._parsed(raw)))

    def _is_local(self) -> bool:
        """Refuse requests that reached this computer under another name (DNS rebinding)."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost"):
            return True
        self.close_connection = True
        self._answer_json(HTTPStatus.FORBIDDEN, {"error": "Only local requests are allowed."})
        return False

    @staticmethod
    def _parsed(raw: bytes) -> dict[str, Any]:
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            raise BadRequestError("The request is not valid JSON.") from None
        if not isinstance(body, dict):
            raise BadRequestError("The request must be a JSON object.")
        return body

    def _json(self, work: Callable[[], Any]) -> None:
        try:
            status, data = HTTPStatus.OK, work()
        except (BadRequestError, ConfigError) as error:
            status, data = HTTPStatus.BAD_REQUEST, {"error": str(error)}
        except SessionError as error:
            status, data = HTTPStatus.CONFLICT, {"error": str(error)}
        except (RunError, LookupError) as error:
            status, data = HTTPStatus.NOT_FOUND, {"error": str(error)}
        self._answer_json(status, data)

    def _answer_json(self, status: HTTPStatus, data: Any) -> None:
        self._answer(status, "application/json", json.dumps(data, separators=(",", ":")).encode())

    def _answer(self, status: HTTPStatus, kind: str, content: bytes) -> None:
        self.send_response(status)
        self._common_headers(kind)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _common_headers(self, kind: str) -> None:
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")

    def _stream(self) -> None:
        """Server-sent events: the connection stays open and every message is one `data:` line."""
        self.send_response(HTTPStatus.OK)
        self._common_headers("text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        session = self.api.session
        listener = session.listen()
        try:
            while True:
                try:
                    message = listener.get(timeout=HEARTBEAT)
                except queue.Empty:
                    self.wfile.write(b": still here\n\n")
                    self.wfile.flush()
                    continue
                if message is None:
                    return
                self.wfile.write(b"data: " + json.dumps(message, separators=(",", ":")).encode() + b"\n\n")
                self.wfile.flush()
        except OSError:
            pass  # the tab was closed, which is the normal end of a stream
        finally:
            session.leave(listener)


class _Server(ThreadingHTTPServer):
    daemon_threads = True  # open live streams must not keep the program running after Ctrl+C


def create_server(port: int, store: RunStore) -> tuple[ThreadingHTTPServer, LiveSession]:
    """A ready server and its session. Port 0 picks a free one."""
    session = LiveSession(store)
    handler = type("LabHandler", (Handler,), {"api": Api(session, store), "files": _static_files()})
    return _Server((HOST, port), handler), session
