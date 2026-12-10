"""Shared memory between the engine processes and the GUI (no copies through pipes).

``SharedFrame``: the newest preview frame. One writer (video engine), any number of readers
(GUI). A sequence counter makes it a seqlock: odd while the writer is copying, so a reader that
overlapped a write sees a changed or odd counter and simply tries again. There is one buffer and
nothing queues: readers always get the newest frame and memory never grows.

``SharedMouth``: the lip-sync value (mouth openness 0-1 + the time it was measured), written by
the audio engine and read by the video engine for each frame, like ``MouthMailbox``.

The creating side (the GUI) owns both blocks: it creates them before starting the engines and
unlinks them at exit; the engines only attach by name.
"""

from __future__ import annotations

import contextlib
import math
import struct
import sys
import time
from multiprocessing import shared_memory

import numpy as np
import numpy.typing as npt

from common.timing import now_ms


def _attach(name: str) -> shared_memory.SharedMemory:
    """Attach without registering with this process's resource tracker.

    On Linux (cloud worker), Python 3.11 would otherwise unlink the block when an *attaching*
    process exits, pulling it away from the owner. Windows has no tracker.
    """
    shm = shared_memory.SharedMemory(name=name, create=False)
    if sys.platform != "win32":
        from multiprocessing import resource_tracker

        with contextlib.suppress(Exception):
            resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
    return shm


def _buf(shm: shared_memory.SharedMemory) -> memoryview:
    buf = shm.buf
    if buf is None:
        raise ValueError("shared memory is closed")
    return buf


Image = npt.NDArray[np.uint8]

_FRAME_HEADER = struct.Struct("<qiiid")  # seq, width, height, channels, t_ms
_HEADER_SIZE = 64  # header padded to a cache line; pixels start here


class SharedFrame:
    """Newest BGR frame up to ``max_width`` x ``max_height`` (any size up to that)."""

    def __init__(self, name: str | None, max_width: int, max_height: int, create: bool) -> None:
        self.max_width, self.max_height = max_width, max_height
        size = _HEADER_SIZE + max_width * max_height * 3
        if create:
            self.shm = shared_memory.SharedMemory(create=True, size=size)
        else:
            assert name is not None
            self.shm = _attach(name)
        self.name = self.shm.name
        self.owner = create
        self._closed = False
        self._pixels: Image = np.ndarray(
            (max_width * max_height * 3,), np.uint8, _buf(self.shm), _HEADER_SIZE
        )
        if create:
            _FRAME_HEADER.pack_into(_buf(self.shm), 0, 0, 0, 0, 3, 0.0)
        self._last_seq = 0

    @classmethod
    def create(cls, max_width: int = 960, max_height: int = 960) -> SharedFrame:
        return cls(None, max_width, max_height, create=True)

    @classmethod
    def attach(cls, name: str, max_width: int = 960, max_height: int = 960) -> SharedFrame:
        return cls(name, max_width, max_height, create=False)

    def _seq(self) -> int:
        return int(struct.unpack_from("<q", _buf(self.shm), 0)[0])

    def write(self, img: Image) -> None:
        """Publish ``img`` (HxWx3 uint8, at most max_width x max_height)."""
        h, w = img.shape[:2]
        if w > self.max_width or h > self.max_height or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"frame {img.shape} does not fit {self.max_width}x{self.max_height}")
        seq = self._seq()
        struct.pack_into("<q", _buf(self.shm), 0, seq + 1)  # odd: writing
        n = h * w * 3
        self._pixels[:n] = np.ascontiguousarray(img, np.uint8).reshape(-1)
        _FRAME_HEADER.pack_into(_buf(self.shm), 0, seq + 1, w, h, 3, now_ms())
        struct.pack_into("<q", _buf(self.shm), 0, seq + 2)  # even: done

    def read(self, only_new: bool = True, retries: int = 20) -> tuple[Image, float] | None:
        """Copy of the newest frame and its time (``now_ms`` clock), or ``None``.

        ``None`` when there is no frame yet, or (``only_new``) the frame was already read.
        """
        for _ in range(retries):
            s1, w, h, _c, t_ms = _FRAME_HEADER.unpack_from(_buf(self.shm), 0)
            if s1 % 2:
                time.sleep(0.0005)
                continue
            if s1 == 0 or (only_new and s1 == self._last_seq):
                return None
            n = h * w * 3
            out = self._pixels[:n].copy().reshape(h, w, 3)
            if self._seq() == s1:
                self._last_seq = s1
                return out, float(t_ms)
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        del self._pixels  # the numpy view must go before the memory can close
        self.shm.close()
        if self.owner:
            with contextlib.suppress(FileNotFoundError):
                self.shm.unlink()


_MOUTH = struct.Struct("<qdd")  # seq, value, t_ms


class SharedMouth:
    """Lip-sync value across processes; ``openness(frame)`` matches ``MouthMailbox``."""

    def __init__(self, name: str | None, create: bool, max_age_ms: float = 150.0) -> None:
        if create:
            self.shm = shared_memory.SharedMemory(create=True, size=64)
        else:
            assert name is not None
            self.shm = _attach(name)
        self.name = self.shm.name
        self.owner = create
        self.max_age_ms = max_age_ms
        if create:
            _MOUTH.pack_into(_buf(self.shm), 0, 0, 0.0, -math.inf)

    @classmethod
    def create(cls) -> SharedMouth:
        return cls(None, create=True)

    @classmethod
    def attach(cls, name: str, max_age_ms: float = 150.0) -> SharedMouth:
        return cls(name, create=False, max_age_ms=max_age_ms)

    def publish(self, value: float, t_ms: float) -> None:
        seq = int(struct.unpack_from("<q", _buf(self.shm), 0)[0])
        struct.pack_into("<q", _buf(self.shm), 0, seq + 1)
        _MOUTH.pack_into(_buf(self.shm), 0, seq + 1, float(value), float(t_ms))
        struct.pack_into("<q", _buf(self.shm), 0, seq + 2)

    def latest(self) -> tuple[float, float] | None:
        """(value, t_ms) or ``None`` if nothing was published yet."""
        for _ in range(10):
            seq, value, t_ms = _MOUTH.unpack_from(_buf(self.shm), 0)
            if seq % 2:
                continue
            if int(struct.unpack_from("<q", _buf(self.shm), 0)[0]) == seq:
                return None if seq == 0 else (float(value), float(t_ms))
        return None

    def openness(self, frame: object) -> float | None:
        """Newest value, or ``None`` if older than ``max_age_ms`` at the frame's capture time."""
        got = self.latest()
        if got is None:
            return None
        value, t_ms = got
        t_frame = float(getattr(frame, "t_capture_ms", now_ms()))
        return None if t_frame - t_ms > self.max_age_ms else value

    def close(self) -> None:
        self.shm.close()
        if self.owner:
            with contextlib.suppress(FileNotFoundError):
                self.shm.unlink()
