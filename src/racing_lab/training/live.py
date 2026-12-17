"""The live session behind the web app: one training that runs in the background and can be controlled.

What the browser shows is not the training itself but the live show (show.py), which drives with a copy.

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

from torch import Tensor

from racing_lab.training.coach import advise
from racing_lab.training.config import RunConfig
from racing_lab.training.runs import RunRecorder, RunStore, improve_records
from racing_lab.training.show import LiveShow
from racing_lab.training.story import tell_story
from racing_lab.training.trainer import Trainer, Update

__all__ = ["LiveSession", "SessionError"]

PACES = {"calm": 0.6, "fast": 0.2, "max": 0.0}  # seconds from one update to the next, at least
CLOSE_TESTS = 40  # first updates that each get a test drive at a watchable pace, for a detailed learning curve
KNOWLEDGE_PAUSE = 0.1  # seconds between two times the show gets new knowledge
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
        self._started = 0  # how many trainings there were, so that the page notices a new one
        self._updates_wanted = 0  # the training pauses when this many updates are done
        self._pace = "calm"
        self._show: LiveShow | None = None
        self._recorder: RunRecorder | None = None
        self._replays: dict[str, Any] | None = None
        self._records: dict[int, dict[str, Any]] = {}  # fastest laps of all runs, see RunStore.records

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
        return {"state": self._state, "message": self._message, "pace": self._pace}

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
            "records": self._records,
            "started": self._started,
        }

    def _hints(self) -> list[dict[str, str]]:
        if not self._recorder:
            return []
        recorder = self._recorder
        is_fresh = recorder.trainer.config.start_from is None
        return [asdict(hint) for hint in advise(recorder.history, recorder.evaluations, is_fresh)]

    def _set_state(self, state: str, message: str = "") -> None:
        with self._lock:
            self._state, self._message = state, message
            self._send_locked("status", status=self._status())

    # ---- Control, called by the web server ----

    def start(self, config: RunConfig) -> None:
        """End the current training, if any, and start a new one."""
        self.store.knowledge_for(config)  # before anything is stopped, because it may be refused
        self.end()
        recorder = self.store.open(config)
        trainer, config = recorder.trainer, recorder.trainer.config
        records = self.store.records()
        show = LiveShow(config, self._send, lambda: bool(self._listeners))
        with self._lock:
            self._recorder, self._replays, self._show = recorder, None, show
            self._records = records
            self._started += 1
            self._updates_wanted = trainer.updates + trainer.approach.pause_after
            self._state, self._message = "running", ""
            self._send_locked(**self._snapshot())
        self._stop.clear()
        show.learn(trainer.knowledge(), trainer.updates)
        show.start()
        self._thread = threading.Thread(target=self._run, args=(trainer, recorder, show), name="training", daemon=True)
        self._thread.start()

    def control(self, action: str) -> None:
        """`pause` or `resume` the learning. The show goes on in both cases."""
        if not self._recorder or self._state not in ("running", "paused"):
            raise SessionError("Nothing is training. Press Start first.")
        if action == "pause":
            self._set_state("paused")
        elif action == "resume":
            trainer = self._recorder.trainer
            self._updates_wanted = trainer.updates + trainer.approach.pause_after
            self._set_state("running")
        else:
            raise SessionError("Unknown action.")

    @property
    def is_running(self) -> bool:
        """Whether something is being trained right now."""
        return self._state == "running"

    def set_pace(self, pace: str) -> None:
        """How quickly updates follow each other: calm, fast or max."""
        if pace not in PACES:
            raise SessionError(f"Unknown pace. Choose one of: {', '.join(PACES)}.")
        self._pace = pace
        self._send("status", status=self._status())

    def choose_track(self, track: int, unseen: bool) -> None:
        """Move the show to another track of the level."""
        if not self._show:
            raise SessionError("Nothing is training. Press Start first.")
        try:
            self._show.choose_track(track, unseen)
        except IndexError:
            raise SessionError("This level has no such track.") from None

    def inspect(self, observation: Tensor) -> dict[str, Any]:
        """Explain what the driver on show would do with this observation."""
        if not self._show:
            raise SessionError("There is no driver to ask yet. Press Start first.")
        if len(observation) != self._show.inputs:
            raise ValueError(f"This driver's observations have {self._show.inputs} numbers.")
        return self._show.inspect(observation)

    def explain_update(self) -> dict[str, Any]:
        """Pause the learning, do exactly one update and return its story."""
        self.control("pause")
        recorder, show = self._recorder, self._show

        def tell(trainer: Trainer) -> dict[str, Any]:
            story, update = tell_story(trainer)
            self._publish(recorder, update)
            show.learn(trainer.knowledge(), update.number)
            return story

        return self.ask(tell)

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
        """Stop the training and the show, and wait for both."""
        self._stop.set()
        if self._show:
            self._show.end()
        if self._thread:
            self._thread.join()
            self._thread = None

    # ---- The training thread ----

    def _run(self, trainer: Trainer, recorder: RunRecorder, show: LiveShow) -> None:
        try:
            self._publish_test(recorder, trainer.first_test())
            self._loop(trainer, recorder, show)
        except FloatingPointError as error:  # exploded numbers are a lesson, not a bug
            self._set_state("failed", str(error))
        except Exception:
            self._set_state("failed", "The training stopped because of a bug. Details are in the terminal.")
            raise
        finally:
            self._refuse_wishes()

    def _loop(self, trainer: Trainer, recorder: RunRecorder, show: LiveShow) -> None:
        next_update = last_knowledge = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if self._state == "paused" or now < next_update:
                self._answer_wishes(trainer, wait=0.05 if self._state == "paused" else min(0.05, next_update - now))
                continue
            self._answer_wishes(trainer, wait=0.0)
            next_update = time.monotonic() + PACES[self._pace]
            is_watchable = self._pace != "max" and trainer.updates < CLOSE_TESTS
            self._publish(recorder, trainer.advance(always_test=is_watchable))

            is_done = trainer.updates >= self._updates_wanted
            if is_done or time.monotonic() - last_knowledge >= KNOWLEDGE_PAUSE:
                last_knowledge = time.monotonic()
                show.learn(trainer.knowledge(), trainer.updates)
            if is_done and self._state == "running":
                self._set_state("paused", "Learning paused by itself after many updates. Resume to go on.")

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
            newest = recorder.evaluations[-1]
            improve_records(self._records, newest, recorder.trainer.config, recorder.folder.name)
            self._send_locked(
                "evaluation", evaluation=newest, replays=replays, hints=self._hints(), records=self._records
            )

    def _answer_wishes(self, trainer: Trainer, wait: float) -> None:
        """Answer everything on the list. If it is empty, wait up to `wait` seconds for something to arrive."""
        while True:
            try:
                question, answer = self._wishes.get(block=wait > 0, timeout=wait or None)
            except queue.Empty:
                return
            wait = 0.0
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
