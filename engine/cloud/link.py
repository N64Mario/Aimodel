"""One WebSocket to the cloud worker, run on a background thread (callers stay synchronous).

Video uses "newest only": at most ``max_in_flight`` frames are on their way; a newer frame
replaces one that hasn't been sent yet, so a slow link adds no growing delay. Audio blocks are
all sent in order (bounded queue; if the link stalls, the oldest blocks are dropped).

If the connection drops, the link reconnects with back-off until ``close()``; ``state`` tells
the engine what is happening ("connecting", "ready", "reconnecting", "closed", "failed").
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from engine.cloud import protocol as p

log = logging.getLogger(__name__)

OnMedia = Callable[[int, int, float, memoryview], None]
OnControl = Callable[[dict[str, Any]], None]


class LinkFailed(RuntimeError):
    """The worker refused the session (wrong token, bad settings): no point retrying."""


class CloudLink:
    def __init__(
        self,
        url: str,
        token: str,
        role: str,
        settings: dict[str, Any],
        *,
        on_media: OnMedia,
        on_control: OnControl | None = None,
        files: dict[str, Path] | None = None,
        max_in_flight: int = 2,
        audio_queue: int = 64,
        ready_timeout_s: float = 300.0,
    ) -> None:
        self.url, self.token, self.role, self.settings = url, token, role, settings
        self.on_media, self.on_control = on_media, on_control
        self.max_in_flight = max_in_flight
        self.ready_timeout_s = ready_timeout_s
        self.files = dict(files or {})
        self._file_info = {k: p.file_info(v) for k, v in self.files.items()}
        self.state = "connecting"
        self.error: str | None = None
        self.ready_info: dict[str, Any] = {}
        self.connects = 0
        self._lock = threading.Lock()
        self._video_slot: bytes | None = None
        self._in_flight = 0
        self._audio: deque[bytes] = deque(maxlen=audio_queue)
        self._controls: deque[str] = deque(maxlen=32)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._closing = False
        self._thread = threading.Thread(target=self._thread_main, name=f"cloud-{role}",
                                        daemon=True)  # fmt: skip

    # --- called from the engine thread -----------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def send_video(self, seq: int, t_ms: float, jpeg: bytes) -> bool:
        """Queue a frame; returns False if it replaced/dropped one (link busy or not ready)."""
        if not self.ready:
            return False
        with self._lock:
            replaced = self._video_slot is not None
            self._video_slot = p.pack(p.VIDEO, seq, t_ms, jpeg)
        self._poke()
        return not replaced

    def send_audio(self, seq: int, t_ms: float, pcm: bytes) -> None:
        if not self.ready:
            return
        with self._lock:
            self._audio.append(p.pack(p.AUDIO, seq, t_ms, pcm))
        self._poke()

    def send_control(self, kind: str, **fields: Any) -> None:
        with self._lock:
            self._controls.append(p.control(kind, **fields))
        self._poke()

    def close(self, timeout_s: float = 3.0) -> None:
        self._closing = True
        self._poke()
        if self._thread.is_alive():
            self._thread.join(timeout_s)
        self.state = "closed" if self.state != "failed" else self.state

    def _poke(self) -> None:
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            with contextlib.suppress(RuntimeError):  # loop already closed
                loop.call_soon_threadsafe(wake.set)

    # --- link thread ---------------------------------------------------------------------------

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._main())
        except Exception as e:
            log.exception("cloud link crashed")
            self.error = str(e) or type(e).__name__
            self.state = "failed"

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        delay = 1.0
        while not self._closing:
            try:
                await self._session()
                delay = 1.0
            except LinkFailed as e:
                self.error, self.state = str(e), "failed"
                log.error("cloud %s link refused: %s", self.role, e)
                return
            except Exception as e:  # network trouble: retry
                self.error = str(e) or type(e).__name__
                log.warning("cloud %s link: %s (retrying in %.0f s)", self.role, self.error, delay)
            if self._closing:
                break
            self.state = "reconnecting"
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wait_closing(), delay)
            delay = min(delay * 2, 10.0)
        self.state = "closed"

    async def _wait_closing(self) -> None:
        assert self._wake is not None
        while not self._closing:
            self._wake.clear()
            await self._wake.wait()

    async def _session(self) -> None:
        from websockets.asyncio.client import connect

        async with connect(
            f"{self.url.rstrip('/')}/{self.role}",
            open_timeout=20,
            ping_interval=15,
            ping_timeout=20,
            max_size=16 * 1024 * 1024,
            compression=None,  # JPEG/PCM don't compress; saves CPU and delay
        ) as ws:
            self.connects += 1
            await ws.send(p.control(p.HELLO, token=self.token, role=self.role,
                                    settings=self.settings, files=self._file_info))  # fmt: skip
            # wait for READY (the worker loads models first: can take a few minutes)
            while True:
                raw = await asyncio.wait_for(ws.recv(), self.ready_timeout_s)
                if isinstance(raw, str):
                    msg = p.parse_control(raw)
                    if msg["type"] == p.ERROR:
                        raise LinkFailed(str(msg.get("message", "refused")))
                    if msg["type"] == p.READY:
                        self.ready_info = msg
                        break
                    if msg["type"] == p.NEED:
                        for key in msg.get("keys", []):
                            if key in self.files:
                                self.state = "uploading"
                                # in pieces: a voice can be 300 MB, more than one message may be
                                path = self.files[key]
                                info = await asyncio.to_thread(p.file_info, path)
                                await ws.send(p.control(p.FILE_START, key=key, **info))
                                with path.open("rb") as f:  # piece by piece, not all in memory
                                    while chunk := await asyncio.to_thread(f.read, p.CHUNK_BYTES):
                                        await ws.send(p.pack_file(key, chunk))
                                await ws.send(p.control(p.FILE_END, key=key))
                        continue
                    if self.on_control:
                        self.on_control(msg)
            with self._lock:
                self._in_flight, self._video_slot = 0, None
                self._audio.clear()
            self.state = "ready"
            log.info("cloud %s link ready (%s)", self.role, self.ready_info.get("device"))
            sender = asyncio.create_task(self._send_loop(ws))
            try:
                await self._recv_loop(ws)
            finally:
                sender.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await sender
            if self._closing:
                await ws.close()

    async def _recv_loop(self, ws: Any) -> None:
        async for raw in ws:
            if isinstance(raw, str):
                msg = p.parse_control(raw)
                if msg["type"] == p.ERROR:
                    raise LinkFailed(str(msg.get("message", "worker error")))
                if self.on_control:
                    self.on_control(msg)
                continue
            kind, seq, t_ms, payload = p.unpack(raw)
            if kind == p.VIDEO:
                with self._lock:
                    self._in_flight = max(0, self._in_flight - 1)
                self._poke()
            self.on_media(kind, seq, t_ms, payload)
            if self._closing:
                return

    async def _send_loop(self, ws: Any) -> None:
        assert self._wake is not None
        while not self._closing:
            self._wake.clear()
            out: list[bytes | str] = []
            with self._lock:
                out.extend(self._controls)
                self._controls.clear()
                out.extend(self._audio)
                self._audio.clear()
                if self._video_slot is not None and self._in_flight < self.max_in_flight:
                    out.append(self._video_slot)
                    self._video_slot = None
                    self._in_flight += 1
            for m in out:
                await ws.send(m)
            if not out:
                await self._wake.wait()
        await ws.close()
