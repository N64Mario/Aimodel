"""Voice training on the pod: ``python -m worker.train_server`` (trainer image, docs/CLOUD.md).

One job per pod. The app connects to ``/train`` with the session token, uploads the
recordings (in pieces, checked by sha256), and training starts. Progress is sent while the app
is connected; if the connection drops, training goes on and the app picks up again when it
reconnects. At the end the voice (``.pth`` + ``.index``) is sent back in pieces; when the app
says it got them (GOT), the worker exits and Runpod deletes the pod (``terminateOnExit``).
The watchdog still ends everything at the deadline or when no app is connected for too long.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import http
import logging
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from engine.cloud import protocol as p
from worker.train_pipeline import FakePipeline, RvcPipeline, TrainingFailed
from worker.watchdog import Watchdog

log = logging.getLogger(__name__)

KEY_RE = re.compile(r"^rec_\d{1,2}$")
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus", ".webm", ".mp4"}
MAX_UPLOAD = 2 * 1024**3
MIN_EPOCHS, MAX_EPOCHS = 10, 500


class TrainServer:
    def __init__(
        self,
        token: str,
        work: Path,
        *,
        watchdog: Watchdog | None = None,
        pipeline: Any = None,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        if not token:
            raise ValueError("refusing to run without a session token")
        self.token = token
        self.work = work
        self.uploads = work / "recordings"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.watchdog = watchdog
        self.pipeline = pipeline or RvcPipeline(work)
        self.on_finished = on_finished or (lambda: None)
        self.state = "waiting"  # waiting -> running -> done | failed
        self.last: dict[str, Any] = {"step": "waiting", "pct": 0.0}
        self.error: str | None = None
        self.results: dict[str, Path] = {}
        self.finished = asyncio.Event()
        self.recordings: dict[str, Path] = {}
        self._ws: Any = None
        self._task: asyncio.Task[None] | None = None

    # --- HTTP ---------------------------------------------------------------------------------

    def process_request(self, connection: Any, request: Any) -> Any:
        if request.path == "/health":
            return connection.respond(http.HTTPStatus.OK, "ok\n")
        if request.path != "/train":
            return connection.respond(http.HTTPStatus.NOT_FOUND, "not found\n")
        return None

    # --- one connection -----------------------------------------------------------------------

    async def handler(self, ws: Any) -> None:
        if self.watchdog:
            self.watchdog.connected()
        old, self._ws = self._ws, ws
        if old is not None:
            await old.close(1012, "replaced by a new connection")
        try:
            hello = p.parse_control(await asyncio.wait_for(ws.recv(), 30))
            if hello.get("type") != p.HELLO or not hmac.compare_digest(
                str(hello.get("token", "")), self.token
            ):
                await ws.send(p.control(p.ERROR, message="wrong session token"))
                return
            if self.state == "waiting":
                epochs = int((hello.get("settings") or {}).get("epochs", 200))
                if not MIN_EPOCHS <= epochs <= MAX_EPOCHS:
                    raise ValueError("bad number of training rounds")
                await self._receive_recordings(ws, hello.get("files") or {})
                self._start(epochs)
            await self._send(p.control(p.PROGRESS, **self.last))
            if self.state == "failed":
                await self._send(p.control(p.ERROR, message=self.error or "training failed"))
                return
            sender = asyncio.create_task(self._send_results_when_done(ws))
            try:
                async for raw in ws:
                    got = isinstance(raw, str) and p.parse_control(raw)["type"] == p.GOT
                    if got and self.state == "done":
                        log.info("the app has the voice: shutting down")
                        self.on_finished()
                        return
            finally:
                sender.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await sender
        except Exception as e:
            if not _is_closed(e):
                log.exception("train connection failed")
                text = (str(e).strip() or type(e).__name__).splitlines()[0][:300]
                with contextlib.suppress(Exception):
                    await ws.send(p.control(p.ERROR, message=text))
        finally:
            if self._ws is ws:
                self._ws = None
            if self.watchdog:
                self.watchdog.disconnected()

    async def _receive_recordings(self, ws: Any, wanted: dict[str, Any]) -> None:
        if not wanted:
            raise ValueError("no recordings")
        total = 0
        missing: dict[str, dict[str, Any]] = {}
        for key, info in wanted.items():
            if not KEY_RE.match(key):
                raise ValueError(f"unknown file {key!r}")
            sha = str(info["sha256"])
            if len(sha) != 64 or not all(c in "0123456789abcdef" for c in sha):
                raise ValueError("bad file checksum")
            ext = Path(str(info.get("name", ""))).suffix.lower()
            if ext not in AUDIO_EXT:
                raise ValueError(f"not an audio file: {info.get('name')}")
            total += int(info["size"])
            path = self.uploads / f"{sha}{ext}"
            self.recordings[key] = path
            if not path.exists():
                missing[key] = {**info, "path": path}
        if total > MAX_UPLOAD:
            raise ValueError("the recordings are too big (2 GB at most)")
        if missing:
            await ws.send(p.control(p.NEED, keys=sorted(missing)))
        current: p.FileReceiver | None = None
        current_key = ""
        while missing:
            raw = await asyncio.wait_for(ws.recv(), 300)
            if isinstance(raw, str):
                msg = p.parse_control(raw)
                if msg["type"] == p.FILE_START and msg.get("key") in missing:
                    info = missing[msg["key"]]
                    current_key = msg["key"]
                    current = p.FileReceiver(info["path"], int(info["size"]), str(info["sha256"]))
                elif (
                    msg["type"] == p.FILE_END
                    and current is not None
                    and msg.get("key") == current_key
                ):
                    current.finish()
                    log.info("received %s (%d bytes)", current_key, current.size)
                    del missing[current_key]
                    current = None
                continue
            kind, _s, _t, payload = p.unpack(raw)
            if kind == p.FILE and current is not None:
                key, data = p.unpack_file(payload)
                if key == current_key:
                    current.add(data)

    def _start(self, epochs: int) -> None:
        self.state = "running"
        self._task = asyncio.create_task(self._run(epochs))

    async def _run(self, epochs: int) -> None:
        try:
            self.results = await self.pipeline.run(list(self.recordings.values()), epochs,
                                                   self._report)  # fmt: skip
            self.state = "done"
        except TrainingFailed as e:
            self.state, self.error = "failed", str(e)
        except Exception as e:
            log.exception("training failed")
            self.state, self.error = "failed", f"Training failed ({type(e).__name__})."
        if self.state == "failed":
            log.error("training failed: %s", self.error)
            await self._send(p.control(p.ERROR, message=self.error or "training failed"))
        self.finished.set()

    async def _report(self, msg: dict[str, Any]) -> None:
        self.last = msg
        await self._send(p.control(p.PROGRESS, **msg))

    async def _send(self, msg: bytes | str) -> None:
        ws = self._ws
        if ws is not None:
            try:
                await ws.send(msg)
            except Exception as e:
                if not _is_closed(e):
                    log.warning("send failed: %s", e)

    async def _send_results_when_done(self, ws: Any) -> None:
        await self.finished.wait()
        if self.state != "done":
            return
        for key, path in self.results.items():
            info = p.file_info(path)
            await ws.send(p.control(p.FILE_START, key=key, **info))
            for chunk in p.file_chunks(path):
                await ws.send(p.pack_file(key, chunk))
            await ws.send(p.control(p.FILE_END, key=key))
        await ws.send(p.control(p.DONE, files=sorted(self.results)))


def _is_closed(e: BaseException) -> bool:
    from websockets.exceptions import ConnectionClosed

    return isinstance(e, ConnectionClosed)


async def serve_forever(server: TrainServer, host: str = "0.0.0.0", port: int = p.PORT) -> None:
    from websockets.asyncio.server import serve

    async with serve(
        server.handler, host, port,
        process_request=server.process_request,
        max_size=16 * 1024 * 1024,  # pieces are 4 MB
        compression=None,
        ping_interval=20, ping_timeout=60,
    ) as srv:  # fmt: skip
        log.info("trainer listening on %s:%d", host, port)
        await srv.serve_forever()


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")  # fmt: skip
    token = os.environ.get(p.TOKEN_ENV, "")
    if not token:
        log.error("%s is not set: refusing to start", p.TOKEN_ENV)
        return 2
    deadline = float(os.environ[p.DEADLINE_ENV]) if os.environ.get(p.DEADLINE_ENV) else None
    idle_s = float(os.environ.get(p.IDLE_ENV, "600"))
    work = Path(os.environ.get("AIP_TRAIN_DIR", "/workspace/train"))
    watchdog = Watchdog(deadline, idle_s).start()
    pipeline = FakePipeline(work) if os.environ.get("AIP_TRAIN_FAKE") else RvcPipeline(work)

    def finished() -> None:
        # give the last frames a moment to leave, then exit (Runpod deletes the pod)
        asyncio.get_running_loop().call_later(2.0, watchdog.exit_fn)

    server = TrainServer(token, work, watchdog=watchdog, pipeline=pipeline, on_finished=finished)
    try:
        asyncio.run(serve_forever(server))
    except Exception:
        log.exception("trainer crashed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
