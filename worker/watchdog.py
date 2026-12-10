"""The worker's own safety net: shut the pod down if the app is gone or time is up.

The pod is created with ``restarts: {policy: NEVER, terminateOnExit: true}``, so when this
process exits, Runpod terminates the pod. That keeps the customer from paying for a pod nobody
uses even if the app crashed, lost its internet, or the PC was switched off.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)


def _hard_exit() -> None:
    logging.shutdown()
    os._exit(0)


class Watchdog:
    """Exit when ``deadline`` (unix time) passes, or after ``idle_s`` with no app connected.

    Before the first connection the idle limit is at least ``first_connect_s``: the app needs
    time to see the pod running and connect (and the first start can download models).
    """

    def __init__(
        self,
        deadline: float | None,
        idle_s: float,
        *,
        first_connect_s: float = 900.0,
        clock: Callable[[], float] = time.time,
        exit_fn: Callable[[], None] = _hard_exit,
        check_s: float = 5.0,
    ) -> None:
        self.deadline, self.idle_s = deadline, idle_s
        self.first_connect_s = first_connect_s
        self.clock, self.exit_fn, self.check_s = clock, exit_fn, check_s
        self._lock = threading.Lock()
        self._active = 0
        self._ever_connected = False
        self._idle_since = clock()
        self._stop = threading.Event()
        self.reason: str | None = None

    def connected(self) -> None:
        with self._lock:
            self._active += 1
            self._ever_connected = True

    def disconnected(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
            if self._active == 0:
                self._idle_since = self.clock()

    def check(self) -> str | None:
        """The reason to shut down now, or ``None``."""
        now = self.clock()
        if self.deadline is not None and now >= self.deadline:
            return "session time limit reached"
        with self._lock:
            if self._active:
                return None
            limit = self.idle_s if self._ever_connected else max(self.idle_s,
                                                                  self.first_connect_s)  # fmt: skip
            if now - self._idle_since >= limit:
                return "no app connected" if self._ever_connected else "the app never connected"
        return None

    def run(self) -> None:
        while not self._stop.wait(self.check_s):
            reason = self.check()
            if reason:
                self.reason = reason
                log.warning("shutting the pod down: %s", reason)
                self.exit_fn()
                return

    def start(self) -> Watchdog:
        threading.Thread(target=self.run, name="watchdog", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()
