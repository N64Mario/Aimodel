"""One WebSocket to the cloud worker, run on a background thread (callers stay synchronous).

Video uses "newest only": a newer frame replaces one that hasn't been sent yet, so a slow link
adds no growing delay. How many frames may be on their way at once follows the measured round
trip: enough to fill it at the camera's frame rate (a far data center takes ~0.4 s; with only 2
frames in flight, just ~5 new pictures a second came back, first real test 2026-12-12), never
fewer than ``max_in_flight`` nor more than ``max_window``. Audio blocks are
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

from common.timing import now_ms
from engine.cloud import protocol as p

LOST_MS = 2000.0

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
        max_window: int = 16,
        direct: str | None = None,
        cert: str | None = None,
        target_fps: float = 30.0,
        audio_queue: int = 64,
        ready_timeout_s: float = 300.0,
    ) -> None:
        self.url, self.token, self.role, self.settings = url, token, role, settings
        self.on_media, self.on_control = on_media, on_control
        self.max_in_flight = max_in_flight
        import os

        env_max = os.environ.get("AIP_CLOUD_MAX_WINDOW")  # for delay tests only
        self.max_window = int(env_max) if env_max else max_window
        self.max_in_flight = min(self.max_in_flight, self.max_window)
        self.target_fps = target_fps
        self.direct = direct if direct and cert else None
        """``wss://ip:port`` straight to the pod; on any trouble before READY, the proxy is used."""
        self._cert = cert
        self.route = "proxy"
        self._got_ready = False
        self._rtts: deque[float] = deque(maxlen=60)
        self._base_ms = float("inf")
        self.ready_timeout_s = ready_timeout_s
        self.files = dict(files or {})
        self._file_info = {k: p.file_info(v) for k, v in self.files.items()}
        self.state = "connecting"
        self.error: str | None = None
        self.ready_info: dict[str, Any] = {}
        self.connects = 0
        self._lock = threading.Lock()
        self._video_slot: bytes | None = None
        self._sent: deque[tuple[int, float]] = deque()
        """Frames on their way (number, time sent). A frame coming back also settles every older
        one: the worker keeps only the newest frame, so skipped ones never come back. Any still
        missing after ``LOST_MS`` count as lost (numbers can restart with the camera)."""
        self._audio: deque[bytes] = deque(maxlen=audio_queue)
        self._controls: deque[str] = deque(maxlen=32)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._closing = False
        self._thread = threading.Thread(target=self._thread_main, name=f"cloud-{role}",
                                        daemon=True)  # fmt: skip

    def window(self) -> int:
        """Frames allowed on their way: the fastest recent round trip (the network, without any
        queueing) times the frame rate, plus one."""
        if not self._rtts:
            return self.max_in_flight
        # the line's own delay: the fastest trip seen this session (queues only add to it)
        self._base_ms = min(self._base_ms, min(self._rtts))
        want = int(self._base_ms / 1000.0 * self.target_fps) + 1
        # pictures piling up (recent trips much slower than the line's own delay): send fewer,
        # never more; more would only lengthen the queue (Proton VPN test, 2026-12-12: the
        # round trip grew to 11 s with 16 in flight)
        last = sorted(list(self._rtts)[-10:])
        recent = last[len(last) // 2]
        if recent > 1.5 * self._base_ms + 50:
            return max(1, min(self.max_window, int(want * self._base_ms / recent)))
        return max(self.max_in_flight, min(self.max_window, want))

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
                if self.direct:
                    try:
                        await self._session(self.direct, self._cert)
                    except LinkFailed:
                        raise
                    except Exception as e:
                        if self._got_ready or self._closing:
                            raise
                        log.info("cloud %s: direct connection failed (%s), using the proxy",
                                 self.role, str(e) or type(e).__name__)  # fmt: skip
                        self.direct = None
                        continue
                else:
                    await self._session(self.url, None)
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

    async def _session(self, url: str, cert: str | None) -> None:
        from websockets.asyncio.client import connect

        self._got_ready = False
        extra: dict[str, Any] = {}
        if cert is not None:  # pass ssl only for the direct route: None breaks wss:// (proxy)
            from engine.cloud.tls import client_context

            extra["ssl"] = client_context(cert)
        async with connect(
            f"{url.rstrip('/')}/{self.role}",
            **extra,
            open_timeout=8 if cert is not None else 20,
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
                        self._got_ready = True
                        self.route = "direct" if cert is not None else "proxy"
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
                self._sent.clear()
                self._video_slot = None
                self._audio.clear()
            self.state = "ready"
            log.info("cloud %s link ready (%s, %s)", self.role, self.ready_info.get("device"),
                     self.route)  # fmt: skip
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
                    while self._sent and self._sent[0][0] <= seq:
                        self._sent.popleft()
                    self._rtts.append(now_ms() - t_ms)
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
                now = now_ms()
                while self._sent and now - self._sent[0][1] > LOST_MS:
                    self._sent.popleft()
                if self._video_slot is not None and len(self._sent) < self.window():
                    out.append(self._video_slot)
                    self._sent.append((p.unpack(self._video_slot)[1], now))
                    self._video_slot = None
            for m in out:
                await ws.send(m)
            if not out:
                await self._wake.wait()
        await ws.close()
