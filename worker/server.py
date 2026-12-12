"""The worker's WebSocket server (runs on the pod; see docs/CLOUD.md).

``/video`` and ``/audio`` take one app connection each (a new one replaces the old: that is a
reconnect). ``/health`` answers plain HTTP 200 so the app can tell the worker is up.
Every connection must start with HELLO carrying the session token, else it is closed.
"""

from __future__ import annotations

import asyncio
import hmac
import http
import logging
import re
import shutil
import threading
from pathlib import Path
from typing import Any

from common.config import Settings
from engine.avatar.mouth import MouthMailbox
from engine.cloud import protocol as p
from worker.engines import AudioWorker, VideoEngine, VideoWorker, cloud_audio_config, video_key
from worker.watchdog import Watchdog

log = logging.getLogger(__name__)

# where uploaded files go in the settings
FILE_SETTINGS = {
    "character": "avatar.character_image",
    "background": "output.background_path",
    "voice": "audio.voice_model",
    "voice_index": "audio.voice_index",
    "voice_meta": "",  # the voice's .json info: placed next to the uploaded voice
}


MAX_UPLOAD = 2 * 1024**3
"""Largest file an app may upload (a voice model is a few hundred MB)."""
EXTRA_RE = re.compile(r"extra_[0-5]")
"""The character's extra photos (Pro), uploaded as extra_0 .. extra_5."""


def apply_files(settings: dict[str, Any], files: dict[str, Path]) -> dict[str, Any]:
    """Point the settings at the uploaded copies (the app's paths don't exist on the pod)."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in settings.items()}
    extras = sorted((k for k in files if EXTRA_RE.fullmatch(k)), key=lambda k: int(k[6:]))
    if extras or "extra_images" in out.get("avatar", {}):
        out.setdefault("avatar", {})["extra_images"] = [str(files[k]) for k in extras]
    for key, path in files.items():
        if EXTRA_RE.fullmatch(key) or not FILE_SETTINGS[key]:
            continue
        section, field = FILE_SETTINGS[key].split(".")
        out.setdefault(section, {})[field] = str(path)
    return out


def worker_settings(raw: dict[str, Any], files: dict[str, Path], data_dir: Path) -> Settings:
    """The app's settings, adjusted for the pod: its own data folder, the GPU, uploaded files."""
    s = apply_files(raw, files)
    s["data_dir"] = str(data_dir)
    s.setdefault("avatar", {})["device"] = "cuda"
    s.setdefault("audio", {})["rvc_device"] = "auto"
    s["output"] = {**s.get("output", {}), "virtual_camera": False, "ai_label": False}
    s["video"] = {**s.get("video", {}), "source": "camera", "file_path": None}
    return Settings(**s)


class WorkerServer:
    def __init__(self, token: str, data_dir: Path, watchdog: Watchdog | None = None) -> None:
        if not token:
            raise ValueError("refusing to run without a session token")
        self.token = token
        self.data_dir = data_dir
        self.uploads = data_dir / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.watchdog = watchdog
        self.mouth = MouthMailbox()
        self._video_engine: tuple[str, VideoEngine] | None = None
        self._voice: tuple[tuple[str, str, str], Any] | None = None
        self._build_lock = threading.Lock()
        self._current: dict[str, Any] = {}

    # --- HTTP -------------------------------------------------------------------------------

    def process_request(self, connection: Any, request: Any) -> Any:
        if request.path == "/health":
            return connection.respond(http.HTTPStatus.OK, "ok\n")
        if request.path not in ("/video", "/audio"):
            return connection.respond(http.HTTPStatus.NOT_FOUND, "not found\n")
        return None

    # --- one connection ---------------------------------------------------------------------------

    async def handler(self, ws: Any) -> None:
        role = ws.request.path.strip("/")
        if self.watchdog:
            self.watchdog.connected()
        old = self._current.get(role)
        if old is not None:
            await old.close(1012, "replaced by a new connection")
        self._current[role] = ws
        worker: Any = None
        try:
            hello = p.parse_control(await asyncio.wait_for(ws.recv(), 30))
            if hello.get("type") != p.HELLO or not hmac.compare_digest(
                str(hello.get("token", "")), self.token
            ):
                await ws.send(p.control(p.ERROR, message="wrong session token"))
                return
            files = await self._receive_files(ws, hello.get("files") or {})
            if "voice_meta" in files and "voice" in files:
                meta = files["voice"].with_suffix(".json")
                if not meta.exists():
                    shutil.copyfile(files["voice_meta"], meta)
            s = worker_settings(hello.get("settings") or {}, files, self.data_dir)
            loop = asyncio.get_running_loop()

            def send(msg: bytes | str) -> None:
                asyncio.run_coroutine_threadsafe(_safe_send(ws, msg), loop)

            if role == "video":
                key = video_key(s, {k: v.name for k, v in files.items()})
                engine = await asyncio.to_thread(self._video, s, key)
                worker = VideoWorker(engine, send)
                device = engine.device
            else:
                voice = await asyncio.to_thread(self._voice_for, s)
                worker = AudioWorker(s, send, self.mouth, voice)
                device = "cuda" if s.audio.voice_model else "none"
            await ws.send(p.control(p.READY, device=device))
            log.info("%s session ready on %s", role, device)
            async for raw in ws:
                if isinstance(raw, str):
                    msg = p.parse_control(raw)
                    if msg["type"] == p.UPDATE and role == "audio":
                        worker.update(msg)
                    elif msg["type"] == p.RECALIBRATE and role == "video":
                        worker.recalibrate()
                    continue
                kind, seq, t_ms, payload = p.unpack(raw)
                if kind == p.VIDEO and role == "video":
                    worker.feed(seq, t_ms, bytes(payload))
                elif kind == p.AUDIO and role == "audio":
                    worker.feed(seq, t_ms, payload)
        except Exception as e:
            if not _is_closed(e):
                log.exception("%s session failed", role)
                text = (str(e).strip() or type(e).__name__).splitlines()[0][:300]
                await _safe_send(ws, p.control(p.ERROR, message=text))
        finally:
            if worker is not None:
                await asyncio.to_thread(worker.close)
            if self._current.get(role) is ws:
                del self._current[role]
            if self.watchdog:
                self.watchdog.disconnected()

    async def _receive_files(self, ws: Any, wanted: dict[str, Any]) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        missing: dict[str, str] = {}
        for key, info in wanted.items():
            if key not in FILE_SETTINGS and not EXTRA_RE.fullmatch(key):
                raise ValueError(f"unknown file {key!r}")
            sha = str(info["sha256"])
            if not all(c in "0123456789abcdef" for c in sha) or len(sha) != 64:
                raise ValueError("bad file checksum")
            suffix = Path(str(info.get("name", ""))).suffix.lower()[:10]
            path = self.uploads / f"{sha}{suffix}"
            paths[key] = path
            if not path.exists():
                missing[key] = sha
        if missing:
            await ws.send(p.control(p.NEED, keys=sorted(missing)))
        # Files come in pieces (FILE_START, FILE pieces, FILE_END); an older app sends each file
        # as one FILE message.
        receiving: dict[str, p.FileReceiver] = {}
        try:
            while missing:
                raw = await asyncio.wait_for(ws.recv(), 600)
                if isinstance(raw, str):
                    msg = p.parse_control(raw)
                    key = str(msg.get("key", ""))
                    if key not in missing:
                        continue
                    if msg["type"] == p.FILE_START:
                        if (
                            str(msg.get("sha256")) != missing[key]
                            or int(msg.get("size", -1)) > MAX_UPLOAD
                        ):
                            raise ValueError(f"upload of {key} doesn't match")
                        receiving[key] = p.FileReceiver(paths[key], int(msg["size"]), missing[key])
                    elif msg["type"] == p.FILE_END and key in receiving:
                        rec = receiving.pop(key)
                        rec.finish()
                        del missing[key]
                        log.info("received %s (%d bytes)", key, rec.received)
                    continue
                kind, _seq, _t, payload = p.unpack(raw)
                if kind != p.FILE:
                    continue
                key, data = p.unpack_file(payload)
                if key not in missing:
                    continue
                if key in receiving:
                    receiving[key].add(data)
                    continue
                import hashlib

                if hashlib.sha256(data).hexdigest() != missing[key]:
                    raise ValueError(f"upload of {key} was damaged")
                tmp = paths[key].with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(paths[key])
                del missing[key]
                log.info("received %s (%d bytes)", key, len(data))
        finally:
            for rec in receiving.values():
                rec.abort()
        return paths

    def _video(self, s: Settings, key: str) -> VideoEngine:
        with self._build_lock:
            if self._video_engine is None or self._video_engine[0] != key:
                if self._video_engine is not None:
                    self._video_engine[1].close()
                    self._video_engine = None
                self._video_engine = (key, VideoEngine(s, self.mouth))
            return self._video_engine[1]

    def _voice_for(self, s: Settings) -> Any:
        from engine.voice.setup import load_voice, uses_voice_model, voice_key

        a = cloud_audio_config(s).audio
        if not uses_voice_model(a):
            return None
        with self._build_lock:
            key = voice_key(a, s.paths.voices)
            if self._voice is None or self._voice[0] != key:
                self._voice = None
                self._voice = (key, load_voice(a, s.paths.models, s.paths.voices))
            return self._voice[1]


async def _safe_send(ws: Any, msg: bytes | str) -> None:
    try:
        await ws.send(msg)
    except Exception as e:
        if not _is_closed(e):
            log.warning("send failed: %s", e)


def _is_closed(e: BaseException) -> bool:
    from websockets.exceptions import ConnectionClosed

    return isinstance(e, ConnectionClosed)


async def serve_forever(
    server: WorkerServer, host: str = "0.0.0.0", port: int = p.PORT, ssl: Any = None
) -> None:
    from websockets.asyncio.server import serve

    async with serve(
        server.handler, host, port, ssl=ssl,
        process_request=server.process_request,
        max_size=256 * 1024 * 1024,  # files come in 4 MB pieces; older apps send whole files
        compression=None,
        ping_interval=15, ping_timeout=30,
    ) as srv:  # fmt: skip
        log.info("worker listening on %s:%d%s", host, port, " (direct, TLS)" if ssl else "")
        await srv.serve_forever()
