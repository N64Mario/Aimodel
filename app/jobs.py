"""Run slow work (picture checks, voice import, trying a voice on a file) off the GUI thread."""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

log = logging.getLogger(__name__)


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str, str)


class _Job(QRunnable):
    def __init__(self, fn: Callable[[], Any], signals: _Signals) -> None:
        super().__init__()
        self.fn, self.signals = fn, signals

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as e:
            log.exception("background job failed")
            msg = (str(e).strip() or type(e).__name__).splitlines()[0]
            self.signals.failed.emit(msg, traceback.format_exc())
        else:
            self.signals.done.emit(result)


_alive: set[_Signals] = set()


def run(
    fn: Callable[[], Any],
    on_done: Callable[[Any], None],
    on_error: Callable[[str, str], None],
) -> None:
    """Call ``fn()`` on a worker thread; the callbacks run on the GUI thread."""
    sig = _Signals()
    _alive.add(sig)  # keep the QObject alive until the job reports back

    def finished(result: Any) -> None:
        _alive.discard(sig)
        on_done(result)

    def failed(msg: str, detail: str) -> None:
        _alive.discard(sig)
        on_error(msg, detail)

    sig.done.connect(finished)
    sig.failed.connect(failed)
    QThreadPool.globalInstance().start(_Job(fn, sig))
