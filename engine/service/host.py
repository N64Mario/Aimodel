"""Main loop of an engine process: read commands from the pipe, run the service, watch the GUI.

The service object does the real work (``video.VideoService``, ``audio.AudioService``); this
loop only moves messages and keeps the process honest:

* a command that raises becomes an ``error`` event (the process keeps running);
* the process exits when the pipe closes or the GUI process is gone, so nothing keeps the
  camera, mic or GPU busy after the app quits or crashes;
* every exit path calls ``service.close()``.
"""

from __future__ import annotations

import logging
import os
import threading
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Protocol

import psutil

from engine.service import protocol as p

log = logging.getLogger(__name__)

Send = Callable[[p.Msg], None]


class Service(Protocol):
    def handle(self, msg: p.Msg) -> None: ...
    def tick(self) -> None:
        """Called about 20 times a second from the host loop (stats, level meter)."""
        ...

    def close(self) -> None: ...


def plain_error(e: BaseException) -> str:
    """A short message for the user (the traceback goes to the log and the ``detail`` field)."""
    text = str(e).strip() or type(e).__name__
    return text.splitlines()[0][:300]


class _Sender:
    """Thread-safe ``send`` that never raises (the GUI may already be gone)."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        self.lock = threading.Lock()
        self.broken = False

    def __call__(self, msg: p.Msg) -> None:
        if self.broken:
            return
        with self.lock:
            try:
                self.conn.send(msg)
            except (OSError, EOFError, BrokenPipeError):
                self.broken = True


def _setup_logging(log_dir: Path | None, name: str) -> None:
    if log_dir is None:
        return
    from common.config import LoggingConfig
    from common.log import setup_logging

    setup_logging(LoggingConfig(), log_dir, name)


def serve(
    conn: Connection,
    make_service: Callable[[Send], Service],
    *,
    parent_pid: int | None = None,
    tick_s: float = 0.05,
) -> None:
    """Run until ``shutdown``, a closed pipe or a vanished parent process."""
    send = _Sender(conn)
    service = make_service(send)
    parent = psutil.Process(parent_pid) if parent_pid else None
    next_parent_check = 0.0
    import time

    try:
        while not send.broken:
            try:
                if conn.poll(tick_s):
                    msg = conn.recv()
                    name = msg.get("cmd")
                    if name == p.SHUTDOWN:
                        break
                    if name == p.PING:
                        send(p.evt(p.EVT_PONG, t=msg.get("t")))
                        continue
                    try:
                        service.handle(msg)
                    except Exception as e:
                        log.exception("command %s failed", name)
                        send(p.evt(p.EVT_ERROR, message=plain_error(e),
                                   detail=traceback.format_exc()))  # fmt: skip
            except (EOFError, OSError):
                break  # GUI closed the pipe
            service.tick()
            now = time.monotonic()
            if parent is not None and now >= next_parent_check:
                next_parent_check = now + 1.0
                if not parent.is_running():
                    log.warning("GUI process is gone: engine exits")
                    break
    finally:
        try:
            service.close()
        finally:
            send(p.state("stopped", "engine closed"))


def process_main(
    kind: str,
    conn: Connection,
    parent_pid: int,
    log_dir: str | None,
    shm_names: dict[str, str],
) -> None:
    """Entry point of a spawned engine process (``kind`` = "video" or "audio")."""
    _setup_logging(Path(log_dir) if log_dir else None, f"engine-{kind}")
    log.info("%s engine started (pid %d)", kind, os.getpid())
    if kind == "video":
        from engine.service.video import VideoService

        serve(conn, lambda send: VideoService(send, shm_names), parent_pid=parent_pid)
    elif kind == "audio":
        from engine.service.audio import AudioService

        serve(conn, lambda send: AudioService(send, shm_names), parent_pid=parent_pid)
    else:
        raise ValueError(f"unknown engine kind {kind!r}")
    log.info("%s engine finished", kind)
