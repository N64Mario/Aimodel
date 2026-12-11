"""The app's side of voice training on a cloud GPU (no Qt; runs on its own thread).

Connects to the trainer's ``/train``, uploads the recordings once (pieces, sha256-checked),
then follows the progress. If the connection drops it reconnects (training goes on in the
meantime). When the voice comes back and checks out, it tells the trainer GOT, which lets the
pod shut down. ``state``: connecting, uploading, training, receiving, done, failed, closed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from engine.cloud import protocol as p

log = logging.getLogger(__name__)


class TrainRefused(RuntimeError):
    """The trainer said no (wrong token, training failed): retrying won't help."""


class TrainClient:
    def __init__(
        self,
        url: str,
        token: str,
        recordings: list[Path],
        epochs: int,
        out_dir: Path,
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        on_state: Callable[[str], None] | None = None,
    ) -> None:
        self.url, self.token, self.epochs = url, token, epochs
        self.out_dir = out_dir
        self.files = {f"rec_{i}": r for i, r in enumerate(recordings)}
        self.on_progress = on_progress or (lambda m: None)
        self.on_state = on_state or (lambda s: None)
        self.state = "connecting"
        self.error: str | None = None
        self.results: dict[str, Path] = {}
        self.connected = False
        self.last_progress: dict[str, Any] = {}
        self.uploaded = 0
        self.upload_total = sum(r.stat().st_size for r in recordings)
        self._info = {k: p.file_info(v) for k, v in self.files.items()}
        self._closing = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._thread = threading.Thread(target=self._main, name="train-client", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self, timeout_s: float = 3.0) -> None:
        self._closing = True
        loop, stop = self._loop, self._stop
        if loop is not None and stop is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(stop.set)
        if self._thread.is_alive():
            self._thread.join(timeout_s)

    @property
    def finished(self) -> bool:
        return self.state in ("done", "failed", "closed")

    def _set(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.on_state(state)

    def _main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as e:
            log.exception("train client crashed")
            self.error = str(e) or type(e).__name__
            self._set("failed")

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        delay = 2.0
        while not self._closing and not self.finished:
            try:
                await self._session()
                delay = 2.0
            except TrainRefused as e:
                self.error = str(e)
                self._set("failed")
                return
            except Exception as e:  # network trouble: training goes on, reconnect
                if self._closing:
                    break
                log.warning("train link: %s (retrying in %.0f s)", e or type(e).__name__, delay)
            if self.finished or self._closing:
                break
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), delay)
            delay = min(delay * 2, 20.0)
        if self._closing and not self.finished:
            self._set("closed")

    async def _session(self) -> None:
        from websockets.asyncio.client import connect

        async with connect(f"{self.url.rstrip('/')}/train", open_timeout=30, ping_interval=20,
                           ping_timeout=60, max_size=16 * 1024 * 1024,
                           compression=None) as ws:  # fmt: skip
            hello = p.control(p.HELLO, token=self.token, role="train",
                              settings={"epochs": self.epochs}, files=self._info)  # fmt: skip
            await ws.send(hello)
            receiving: p.FileReceiver | None = None
            key = ""
            closer = asyncio.create_task(self._stop_wait(ws))
            self.connected = True
            try:
                async for raw in ws:
                    if not isinstance(raw, str):
                        kind, _s, _t, payload = p.unpack(raw)
                        if kind == p.FILE and receiving is not None:
                            k, data = p.unpack_file(payload)
                            if k == key:
                                receiving.add(data)
                        continue
                    msg = p.parse_control(raw)
                    kind_s = msg["type"]
                    if kind_s == p.ERROR:
                        raise TrainRefused(str(msg.get("message", "refused")))
                    if kind_s == p.NEED:
                        self._set("uploading")
                        self.uploaded = 0
                        for k in msg.get("keys", []):
                            await self._upload(ws, k)
                    elif kind_s == p.PROGRESS:
                        if self.state not in ("receiving",):
                            self._set("training")
                        self.last_progress = msg
                        self.on_progress(msg)
                    elif kind_s == p.FILE_START:
                        self._set("receiving")
                        key = str(msg["key"])
                        if key not in ("pth", "index"):
                            raise TrainRefused(f"unexpected file {key!r}")
                        suffix = ".pth" if key == "pth" else ".index"
                        dest = self.out_dir / f"voice{suffix}"
                        receiving = p.FileReceiver(dest, int(msg["size"]), str(msg["sha256"]))
                    elif kind_s == p.FILE_END and receiving is not None:
                        self.results[key] = receiving.finish()
                        receiving = None
                    elif kind_s == p.DONE:
                        missing = [k for k in msg.get("files", []) if k not in self.results]
                        if missing or "pth" not in self.results:
                            raise ConnectionError(f"results incomplete: {missing}")
                        await ws.send(p.control(p.GOT))
                        self._set("done")
                        return
            finally:
                self.connected = False
                closer.cancel()
                if receiving is not None:
                    receiving.abort()

    async def _stop_wait(self, ws: Any) -> None:
        assert self._stop is not None
        await self._stop.wait()
        await ws.close()

    async def _upload(self, ws: Any, key: str) -> None:
        path = self.files.get(key)
        if path is None:
            raise TrainRefused(f"the trainer asked for an unknown file {key!r}")
        await ws.send(p.control(p.FILE_START, key=key, **self._info[key]))
        for chunk in p.file_chunks(path):
            await ws.send(p.pack_file(key, chunk))
            self.uploaded += len(chunk)
            self.on_progress({"step": "uploading", "pct": 0.0,
                              "uploaded": self.uploaded, "total": self.upload_total})  # fmt: skip
        await ws.send(p.control(p.FILE_END, key=key))
