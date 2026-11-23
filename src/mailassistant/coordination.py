"""Admission and ordering for everything that changes stored data (letters, questions, feedback, recovery, reset).

Supported deployment: ONE server process. The locks below are in-process; running several server processes against the same data
directory would need durable claims instead (the action ledger and delivery queue already use them for their own rows).

* `admit()`: every operation registers here while it runs. A maintenance operation (a data reset) closes the gate first, so work that
  arrives afterwards is refused with `Busy` (HTTP 503, retry shortly) instead of racing the reset.
* `exclusive()`: closes the gate, optionally waits for the admitted work to drain, and only then lets the caller clear data. Because
  nothing is admitted while it holds, in-flight work cannot repopulate what was just cleared, and a reset never reports "empty"
  while a request is still writing.
* `document()`: one operation at a time per letter (corrections, scam marks and deletions of the same letter are applied in order).
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Iterator, Optional


class Busy(RuntimeError):
    """The system is being reset; the request was not started and nothing changed. Try again in a moment."""


class InFlight(RuntimeError):
    """A reset was asked for while work is running (and it did not finish in time when waiting was allowed)."""

    def __init__(self, active: int, timed_out: bool = False):
        super().__init__(f"{active} operation(s) still running")
        self.active, self.timed_out = active, timed_out


class Coordinator:
    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._active = 0
        self._closed: Optional[str] = None
        self._local = threading.local()
        self._docs: dict[str, list] = {}  # document id -> [lock, users]
        self._docs_guard = threading.Lock()

    @property
    def active(self) -> int:
        with self._cv:
            return self._active

    @property
    def closed(self) -> Optional[str]:
        return self._closed

    @contextmanager
    def admit(self, what: str = "operation") -> Iterator[None]:
        depth = getattr(self._local, "depth", 0)
        if depth:  # an operation calling another one (feedback -> cleanup) is already admitted
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth -= 1
            return
        with self._cv:
            if self._closed:
                raise Busy(f"{self._closed}; please try again in a moment")
            self._active += 1
        self._local.depth = 1
        try:
            yield
        finally:
            self._local.depth = 0
            with self._cv:
                self._active -= 1
                self._cv.notify_all()

    @contextmanager
    def exclusive(self, *, wait: bool, timeout: float, why: str = "a data reset is running") -> Iterator[None]:
        """Close the gate, then (when `wait`) let admitted work finish. Raises InFlight, with the gate reopened and nothing changed,
        if work is running and waiting was not allowed or took too long."""
        if getattr(self._local, "depth", 0):
            raise RuntimeError("a reset cannot be started from inside a running operation")
        with self._cv:
            if self._closed:
                raise Busy(f"{self._closed}; another maintenance operation is already running")
            if self._active and not wait:
                raise InFlight(self._active)
            self._closed = why  # closed before waiting: nothing new may start while the running work drains
            deadline = time.monotonic() + timeout
            while self._active:
                left = deadline - time.monotonic()
                if left <= 0:
                    self._closed = None
                    self._cv.notify_all()
                    raise InFlight(self._active, timed_out=True)
                self._cv.wait(left)
        try:
            yield
        finally:
            with self._cv:
                self._closed = None
                self._cv.notify_all()

    def effect(self, key: str):
        """Serialise one logical external effect, e.g. "the calendar entries of this person on this day", across documents."""
        return self.document("effect:" + key)

    @contextmanager
    def document(self, document_id: str) -> Iterator[None]:
        """Serialise operations on one letter. Re-entrant, so an operation may call another on the same letter."""
        with self._docs_guard:
            entry = self._docs.setdefault(document_id, [threading.RLock(), 0])
            entry[1] += 1
        try:
            with entry[0]:
                yield
        finally:
            with self._docs_guard:
                entry[1] -= 1
                if not entry[1]:
                    self._docs.pop(document_id, None)
