"""The live session behind the web app: one training that runs in the background and can be controlled.

Only the training thread ever touches the model. Other threads put their wishes ("inspect this situation") on a
list, and the training thread answers them between two updates. That way nobody reads a half-updated network.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import asdict
from typing import Any

from racing_lab.training.coach import advise
from racing_lab.training.config import RunConfig
from racing_lab.training.runs import RunRecorder, RunStore
from racing_lab.training.trainer import Trainer, Update
from racing_lab.world.race import Film

__all__ = ["LiveSession", "SessionError"]

FILM_PAUSE = 1.0  # seconds between two films sent to the browser
ANSWER_TIMEOUT = 20.0  # seconds a question may wait for the current update to end
LISTENER_BACKLOG = 400  # messages kept for a slow browser before it is disconnected


class SessionError(RuntimeError):
    """The request does not fit the current state, for example a question when nothing was started."""


class LiveSession:
    """At most one training at a time. Every browser tab sees the same one."""

    def __init__(self, store: RunStore):
        self.store = store
        self._listeners: list[queue.Queue[dict[str, Any] | None]] = []
        self._lock = threading.Lock()  # guards the listeners and the recorded messages below
        self._wishes: queue.Queue[tuple[Callable[[Trainer], Any], Future[Any]]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._state = "idle"
        self._message = ""
        self._updates_wanted = 0  # the training pauses when this many updates are done
        self._is_single_step = False  # whether somebody pressed "One update"
        self._delay = 0.0  # seconds to wait after each update, for watching in slow motion
        self._recorder: RunRecorder | None = None
        self._replays: dict[str, Any] | None = None

    # ---- Messages to the browser ----

    def listen(self) -> queue.Queue[dict[str, Any] | None]:
        """Subscribe. The first message describes everything that happened so far; None means disconnected."""
        listener: queue.Queue[dict[str, Any] | None] = queue.Queue()
        with self._lock:
            listener.put(self._snapshot())
            self._listeners.append(listener)
        return listener

    def leave(self, listener: queue.Queue[dict[str, Any] | None]) -> None:
        """Unsubscribe."""
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _send(self, kind: str, **data: Any) -> None:
        with self._lock:
            self._send_locked(kind, **data)

    def _send_locked(self, kind: str, **data: Any) -> None:
        for listener in list(self._listeners):
            if listener.qsize() > LISTENER_BACKLOG:
                self._listeners.remove(listener)
                listener.put(None)  # the browser reconnects and gets a fresh snapshot
            else:
                listener.put({"kind": kind, **data})

    def _status(self) -> dict[str, Any]:
        return {"state": self._state, "message": self._message, "delay": self._delay}

    def _snapshot(self) -> dict[str, Any]:
        recorder = self._recorder
        return {
            "kind": "snapshot",
            "status": self._status(),
            "run": recorder.folder.name if recorder else None,
            "config": recorder.trainer.config.as_dict() if recorder else None,
            "history": list(recorder.history) if recorder else [],
            "evaluations": list(recorder.evaluations) if recorder else [],
            "replays": self._replays,
            "hints": self._hints(),
        }

    def _hints(self) -> list[dict[str, str]]:
        if not self._recorder:
            return []
        return [asdict(hint) for hint in advise(self._recorder.history, self._recorder.evaluations)]

    def _set_state(self, state: str, message: str = "") -> None:
        with self._lock:
            self._state, self._message = state, message
            self._send_locked("status", status=self._status())

    # ---- Control, called by the web server ----

    def start(self, config: RunConfig) -> None:
        """End the current training, if any, and start a new one."""
        self.end()
        trainer = Trainer(config)
        recorder = RunRecorder(self.store.new_folder(config), trainer)
        with self._lock:
            self._recorder, self._replays = recorder, None
            self._updates_wanted = trainer.approach.pause_after
            self._state, self._message = "running", ""
            self._send_locked(**self._snapshot())
        self._is_single_step = False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(trainer, recorder), name="training", daemon=True)
        self._thread.start()

    def control(self, action: str) -> None:
        """`pause`, `resume`, or `step` for exactly one update."""
        if not self._recorder or self._state not in ("running", "paused"):
            raise SessionError("Nothing is training. Press Start first.")
        trainer = self._recorder.trainer
        if action == "pause":
            self._set_state("paused")
        elif action == "resume":
            self._is_single_step = False
            self._updates_wanted = trainer.updates + trainer.approach.pause_after
            self._set_state("running")
        elif action == "step":
            self._is_single_step = True
            self._updates_wanted = trainer.updates + 1
            self._set_state("running")
        else:
            raise SessionError("Unknown action.")

    def set_delay(self, seconds: float) -> None:
        """Wait this long after every update, from 0 (full speed) to 3 seconds."""
        self._delay = min(max(seconds, 0.0), 3.0)
        self._send("status", status=self._status())

    def ask(self, question: Callable[[Trainer], Any]) -> Any:
        """Let the training thread answer a question about its model and return the answer."""
        if not self._thread or not self._thread.is_alive():
            raise SessionError("There is no driver to ask yet. Press Start first.")
        answer: Future[Any] = Future()
        self._wishes.put((question, answer))
        try:
            return answer.result(ANSWER_TIMEOUT)
        except TimeoutError:
            answer.cancel()
            raise SessionError("The training is busy. Try again in a moment.") from None

    def end(self) -> None:
        """Stop the training thread and wait for it."""
        self._stop.set()
        if self._thread:
            self._thread.join()
            self._thread = None

    # ---- The training thread ----

    def _run(self, trainer: Trainer, recorder: RunRecorder) -> None:
        try:
            self._publish_test(recorder, trainer.first_test())
            self._loop(trainer, recorder)
        except FloatingPointError as error:  # exploded numbers are a lesson, not a bug
            self._set_state("failed", str(error))
        except Exception:
            self._set_state("failed", "The training stopped because of a bug. Details are in the terminal.")
            raise
        finally:
            self._refuse_wishes()

    def _loop(self, trainer: Trainer, recorder: RunRecorder) -> None:
        film = Film(cars=96 if len(trainer.level.tracks) > 1 else 48, max_frames=120)
        trainer.approach.race.film = film
        last_film = 0.0
        while not self._stop.is_set():
            self._answer_wishes(trainer)
            if self._state == "paused":
                continue
            single = self._is_single_step
            # A single step always ends with a test drive, otherwise there would be nothing new to see.
            update = trainer.advance(always_test=single)
            self._publish(recorder, update)

            now = time.monotonic()
            if film.frames and (now - last_film >= FILM_PAUSE or single):
                last_film = now
                self._send("film", frames=film.develop(), update=update.number)
            elif len(film.frames) >= film.max_frames:
                film.develop()  # nobody will see these, make room for newer ones

            if trainer.updates >= self._updates_wanted and self._state == "running":
                self._set_state("paused", "" if single else "Paused by itself. Press Resume to train longer.")
            if self._delay:
                self._stop.wait(self._delay)

    def _publish(self, recorder: RunRecorder, update: Update) -> None:
        with self._lock:
            recorder.history.append(update.row())
            self._send_locked("update", row=recorder.history[-1])
        if update.evaluation:
            self._publish_test(recorder, update.evaluation)

    def _publish_test(self, recorder: RunRecorder, evaluation: Any) -> None:
        replays = {"update": evaluation.update, "replays": [asdict(replay) for replay in evaluation.replays]}
        with self._lock:
            recorder.test_drive(evaluation)
            self._replays = replays
            self._send_locked("evaluation", evaluation=recorder.evaluations[-1], replays=replays, hints=self._hints())

    def _answer_wishes(self, trainer: Trainer) -> None:
        """Answer everything on the list. While paused, wait a moment for something to arrive."""
        wait = 0.05 if self._state == "paused" else None
        while True:
            try:
                question, answer = self._wishes.get(block=wait is not None, timeout=wait)
            except queue.Empty:
                return
            wait = None
            if not answer.set_running_or_notify_cancel():
                continue
            try:
                answer.set_result(question(trainer))
            except Exception as error:  # belongs to whoever asked, the training goes on
                answer.set_exception(error)

    def _refuse_wishes(self) -> None:
        while not self._wishes.empty():
            _, answer = self._wishes.get()
            if answer.set_running_or_notify_cancel():
                answer.set_exception(SessionError("The training has ended."))
