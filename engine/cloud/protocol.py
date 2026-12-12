"""Messages between the app's engines and the cloud worker (one WebSocket per engine).

Text messages are JSON control messages (``{"type": ...}``). Binary messages are media:

    struct "<Bqd" = kind (1 byte), seq (int64), t_ms (float64)   then the payload

``t_ms`` is the sender's ``now_ms()`` when the item was captured; the worker sends it back
unchanged with the result, so the app can measure the full round trip on its own clock.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

HEADER = struct.Struct("<Bqd")
VIDEO = 1
"""Payload: one JPEG image."""
AUDIO = 2
"""Payload: 16-bit little-endian PCM, mono, at the session's sample rate."""
FILE = 3
"""Payload: file key (utf-8), a NUL byte, then the file's bytes (character picture, voice)."""

PORT = 8765
DIRECT_PORT = 8766
"""Direct TLS port (Runpod public IP), skipping the HTTPS proxy: less delay on long routes."""
TLS_CERT_ENV = "AIP_TLS_CERT"
TLS_KEY_ENV = "AIP_TLS_KEY"
"""The app makes a new certificate per session and passes it in; it trusts only that one."""
TOKEN_ENV = "AIP_TOKEN"
DEADLINE_ENV = "AIP_DEADLINE"
"""Unix time after which the worker shuts the pod down by itself."""
IDLE_ENV = "AIP_IDLE_S"
"""Seconds without any connected app before the worker shuts the pod down."""

# control message types
HELLO = "hello"
"""app -> worker, first message: ``{"type", "token", "role": "video"|"audio", "settings",
"files": {key: {"name", "sha256", "size"}}}``"""
NEED = "need"
"""worker -> app: ``{"type", "keys": [...]}`` files the worker doesn't have yet (by sha256)."""
READY = "ready"
"""worker -> app: the engine is built; ``{"type", "device", "detail"}``"""
UPDATE = "update"
"""app -> worker: live voice changes, same fields as the local ``update`` command."""
RECALIBRATE = "recalibrate"
STATS = "stats"
ERROR = "error"
"""worker -> app: ``{"type", "message"}``; the worker closes the socket after it."""


def pack(kind: int, seq: int, t_ms: float, payload: bytes) -> bytes:
    return HEADER.pack(kind, seq, t_ms) + payload


def unpack(msg: bytes) -> tuple[int, int, float, memoryview]:
    if len(msg) < HEADER.size:
        raise ValueError("media message too short")
    kind, seq, t_ms = HEADER.unpack_from(msg, 0)
    return int(kind), int(seq), float(t_ms), memoryview(msg)[HEADER.size :]


def pack_file(key: str, data: bytes) -> bytes:
    return pack(FILE, 0, 0.0, key.encode() + b"\0" + data)


def unpack_file(payload: memoryview) -> tuple[str, bytes]:
    raw = bytes(payload)
    key, sep, data = raw.partition(b"\0")
    if not sep:
        raise ValueError("bad file message")
    return key.decode(), data


def file_info(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"name": path.name, "sha256": h.hexdigest(), "size": path.stat().st_size}


def control(kind: str, **fields: Any) -> str:
    return json.dumps({"type": kind, **fields})


def parse_control(text: str) -> dict[str, Any]:
    msg = json.loads(text)
    if not isinstance(msg, dict) or "type" not in msg:
        raise ValueError("bad control message")
    return msg


F32 = npt.NDArray[np.float32]


def pcm16_encode(x: F32) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def pcm16_decode(b: bytes | memoryview) -> F32:
    return np.frombuffer(b, dtype="<i2").astype(np.float32) / 32767.0


def encode_jpeg(img: npt.NDArray[np.uint8], quality: int = 80) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return bytes(buf)


def decode_jpeg(b: bytes | memoryview) -> npt.NDArray[np.uint8]:
    import cv2

    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("JPEG decoding failed")
    return img  # type: ignore[no-any-return]


def fit_long_side(img: npt.NDArray[np.uint8], longest: int) -> npt.NDArray[np.uint8]:
    """Shrink so the longer side is at most ``longest`` (never enlarges)."""
    import cv2

    h, w = img.shape[:2]
    scale = longest / max(h, w)
    if scale >= 1.0:
        return img
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)  # type: ignore[no-any-return]


# --- voice training (role "train") -------------------------------------------------------------
# Big files (recordings up, the trained voice down) go in pieces, each file checked by sha256:
#   control FILE_START {key, name, size, sha256}, binary FILE pieces (pack_file), control FILE_END
CHUNK_BYTES = 4 * 1024 * 1024
FILE_START = "file_start"
FILE_END = "file_end"
PROGRESS = "progress"
"""worker -> app: ``{"type", "step", "pct", "epoch", "epochs", "eta_s", "detail"}``"""
DONE = "done"
"""worker -> app: every result file has been sent: ``{"type", "files": [key, ...]}``"""
GOT = "got"
"""app -> worker: results received and checked; the worker may now shut the pod down."""
START = "start"
"""app -> worker: all recordings are up; start training."""


def file_chunks(path: Path, chunk: int | None = None) -> Iterator[bytes]:
    chunk = chunk or CHUNK_BYTES
    with path.open("rb") as f:
        while data := f.read(chunk):
            yield data


class FileReceiver:
    """Collects one file sent in pieces into ``dest`` (written to ``dest.part`` first)."""

    def __init__(self, dest: Path, size: int, sha256: str) -> None:
        self.dest, self.size, self.sha256 = dest, int(size), str(sha256)
        self.part = dest.with_name(dest.name + ".part")
        self.part.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.part.open("wb")
        self._h = hashlib.sha256()
        self.received = 0

    def add(self, data: bytes) -> None:
        self.received += len(data)
        if self.received > self.size:
            self.abort()
            raise ValueError(f"{self.dest.name}: more data than announced")
        self._h.update(data)
        self._f.write(data)

    def finish(self) -> Path:
        self._f.close()
        if self.received != self.size or self._h.hexdigest() != self.sha256:
            self.part.unlink(missing_ok=True)
            raise ValueError(f"{self.dest.name} arrived damaged; it will be sent again")
        self.part.replace(self.dest)
        return self.dest

    def abort(self) -> None:
        self._f.close()
        self.part.unlink(missing_ok=True)
