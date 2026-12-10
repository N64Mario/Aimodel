"""One engine process (video or audio) as a Qt object: commands in, signals out.

The process is spawned on first use and kept for the app's lifetime (starting it costs ~1 s of
imports; a stop/start of the engine inside it is fast). If it dies, the GUI hears about it at
once (``error`` + state "error") and the next ``start`` spawns a fresh one.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from engine.service import protocol as p

log = logging.getLogger(__name__)

NAMES = {"video": "video engine", "audio": "voice engine"}


class EngineProcess(QObject):
    stateChanged = Signal(str, str)  # state, detail
    stats = Signal(dict)
    level = Signal(float, bool)  # dBFS, gate open
    error = Signal(str, str)  # message for the user, technical detail
    notice = Signal(str, str)  # level, message

    def __init__(
        self,
        kind: str,
        shm_names: dict[str, str],
        log_dir: str | None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.kind = kind
        self.shm_names = shm_names
        self.log_dir = log_dir
        self.state = "stopped"
        self.detail = ""
        self.last_stats: dict[str, Any] = {}
        self._proc: Any = None
        self._conn: Any = None
        self._closing = False
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._poll)

    # --- process ---------------------------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def _spawn(self) -> None:
        from engine.service.host import process_main

        ctx = mp.get_context("spawn")
        ours, theirs = ctx.Pipe()
        proc = ctx.Process(
            target=process_main,
            args=(self.kind, theirs, os.getpid(), self.log_dir, self.shm_names),
            name=f"aip-{self.kind}",
            daemon=True,
        )
        proc.start()
        theirs.close()
        self._proc, self._conn = proc, ours
        self._timer.start()
        log.info("%s process started (pid %s)", self.kind, proc.pid)

    def _send(self, msg: p.Msg) -> None:
        if not self.alive:
            self._spawn()
        try:
            self._conn.send(msg)
        except (OSError, BrokenPipeError):
            self._lost("could not reach the engine")

    # --- commands --------------------------------------------------------------------------

    def start(self, settings: dict[str, Any], cloud: dict[str, str] | None = None) -> None:
        """``cloud`` = ``{"url", "token"}`` to run the heavy part on a cloud GPU worker."""
        self._set_state("starting", "Starting…")
        msg = p.cmd(p.START, settings=settings)
        if cloud:
            msg["cloud"] = cloud
        self._send(msg)

    def stop(self) -> None:
        if self.alive and self.state not in ("stopped", "error"):
            self._send(p.cmd(p.STOP))

    def update(self, **fields: Any) -> None:
        if self.alive and self.state == "running":
            self._send(p.cmd(p.UPDATE, **fields))

    def recalibrate(self) -> None:
        if self.alive and self.state == "running":
            self._send(p.cmd(p.RECALIBRATE))

    def request_shutdown(self) -> None:
        """Ask the engine to stop and exit (returns at once; see ``shutdown``)."""
        self._closing = True
        self._timer.stop()
        proc = self._proc
        if proc is not None and proc.is_alive():
            with contextlib.suppress(OSError, BrokenPipeError):
                self._conn.send(p.cmd(p.SHUTDOWN))

    def shutdown(self, timeout_s: float = 6.0) -> None:
        """Stop the engine and end the process (forcefully if it doesn't end in time)."""
        if not self._closing:
            self.request_shutdown()
        proc = self._proc
        if proc is None:
            return
        proc.join(timeout_s)
        if proc.is_alive():
            log.warning("%s process did not exit: terminating", self.kind)
            proc.terminate()
            proc.join(2.0)
            if proc.is_alive():
                proc.kill()
        self._proc = None

    # --- events ----------------------------------------------------------------------------

    def _set_state(self, state: str, detail: str = "") -> None:
        if (state, detail) != (self.state, self.detail):
            self.state, self.detail = state, detail
            self.stateChanged.emit(state, detail)

    def _poll(self) -> None:
        conn = self._conn
        try:
            for _ in range(200):  # bounded: never starve the GUI
                if conn is None or not conn.poll():
                    break
                self._dispatch(conn.recv())
        except (EOFError, OSError):
            self._lost("the engine closed its connection")
            return
        if self._proc is not None and not self._proc.is_alive() and not self._closing:
            self._lost(f"exit code {self._proc.exitcode}")

    def _dispatch(self, msg: p.Msg) -> None:
        e = msg.get("evt")
        if e == p.EVT_STATE:
            self._set_state(msg["state"], msg.get("detail", ""))
        elif e == p.EVT_STATS:
            self.last_stats = msg
            self.stats.emit(msg)
        elif e == p.EVT_LEVEL:
            self.level.emit(float(msg["db"]), bool(msg.get("gate_open", True)))
        elif e == p.EVT_ERROR:
            self.error.emit(msg["message"], msg.get("detail", ""))
        elif e == p.EVT_NOTICE:
            self.notice.emit(msg.get("level", "info"), msg["message"])

    def _lost(self, why: str) -> None:
        if self._closing:
            return
        self._timer.stop()
        log.error("%s process lost: %s", self.kind, why)
        if self._proc is not None and self._proc.is_alive():
            self._proc.terminate()
        self._proc = self._conn = None
        name = NAMES.get(self.kind, self.kind)
        self.error.emit(f"The {name} stopped unexpectedly. Press Go live to start it again.", why)
        self._set_state("error", f"The {name} stopped unexpectedly")
