"""Lock-protected mono audio ring buffer shared by the sound-card callbacks and the worker.

The writer never blocks or grows memory. If the reader falls behind, the oldest samples are
dropped: like video, live audio should always play the newest sound rather than build up delay.
"""

from __future__ import annotations

import threading

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]


class AudioRing:
    """Fixed-capacity float32 FIFO. ``write`` drops the oldest audio when full."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self._buf = np.zeros(capacity, np.float32)
        self._cap = capacity
        self._w = 0  # total samples ever written
        self._r = 0  # total samples ever read (or dropped)
        self._lock = threading.Lock()
        self.dropped = 0

    @property
    def capacity(self) -> int:
        return self._cap

    def available(self) -> int:
        """Samples waiting to be read."""
        with self._lock:
            return self._w - self._r

    def write(self, x: F32) -> int:
        """Append ``x``; returns how many old samples had to be dropped to make room."""
        n = len(x)
        if n == 0:
            return 0
        with self._lock:
            if n > self._cap:  # only the newest `cap` samples can ever be read
                self._r += n - self._cap
                self._w += n - self._cap
                x = x[-self._cap :]
                n = self._cap
            self._copy_in(x, self._w % self._cap)
            self._w += n
            over = self._w - self._r - self._cap
            if over > 0:
                self._r += over
                self.dropped += over
            return max(over, 0)

    def read_into(self, out: F32) -> int:
        """Fill ``out`` from the oldest samples; returns how many it got (rest is untouched)."""
        with self._lock:
            n = min(len(out), self._w - self._r)
            start = self._r % self._cap
            first = min(n, self._cap - start)
            out[:first] = self._buf[start : start + first]
            out[first:n] = self._buf[: n - first]
            self._r += n
            return n

    def trim(self, keep: int) -> int:
        """Drop the oldest samples so at most ``keep`` remain (caps the delay); returns dropped."""
        with self._lock:
            extra = self._w - self._r - max(keep, 0)
            if extra <= 0:
                return 0
            self._r += extra
            self.dropped += extra
            return extra

    def _copy_in(self, x: F32, start: int) -> None:
        first = min(len(x), self._cap - start)
        self._buf[start : start + first] = x[:first]
        self._buf[: len(x) - first] = x[first:]
