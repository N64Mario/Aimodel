"""Small audio processors that run on every block before (and later around) voice conversion.

A processor takes one mono float32 block and returns a block of the same length. It may change
the input in place. Processors keep their own state between blocks and must not allocate memory
that grows over time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]

_SILENCE_DB = -120.0


def rms_db(x: F32) -> float:
    """Loudness of a block in dBFS (RMS; full-scale sine ~ -3 dB, digital silence -120 dB)."""
    if len(x) == 0:
        return _SILENCE_DB
    ms = float(np.dot(x, x)) / len(x)
    return 10 * math.log10(ms) if ms > 1e-12 else _SILENCE_DB


class Processor(Protocol):
    def process(self, block: F32) -> F32:
        """Return the processed block (same length). May modify ``block`` in place."""
        ...


@dataclass(frozen=True)
class GateConfig:
    open_db: float = -50.0
    """Open when the block is louder than this (dBFS)."""
    hysteresis_db: float = 6.0
    """Close only when it drops this far below ``open_db``, so a word's tail doesn't flutter."""
    hold_ms: float = 150.0
    """Stay open this long after the voice drops (keeps quiet word endings)."""
    attack_ms: float = 5.0
    release_ms: float = 80.0


class NoiseGate:
    """Mutes the mic between words (room hiss, keyboard) with click-free gain ramps.

    The voice model turns any noise into "voice", so gating before it matters more than in a
    normal mic chain.
    """

    def __init__(self, cfg: GateConfig, sample_rate: int) -> None:
        self.cfg = cfg
        self.sr = sample_rate
        self.gain = 0.0
        self.is_open = False
        self._hold_left = 0
        self._ramp: F32 = np.zeros(0, np.float32)
        self._steps: F32 = np.zeros(0, np.float32)

    def process(self, block: F32) -> F32:
        n = len(block)
        if n == 0:
            return block
        c = self.cfg
        db = rms_db(block)
        if db >= c.open_db:
            self.is_open = True
            self._hold_left = int(c.hold_ms * self.sr / 1000)
        elif db < c.open_db - c.hysteresis_db:
            if self._hold_left > 0:
                self._hold_left -= n
            else:
                self.is_open = False
        target = 1.0 if self.is_open else 0.0
        ms = c.attack_ms if target > self.gain else c.release_ms
        step = n * 1000 / (self.sr * max(ms, 1e-3))  # gain change allowed in this block
        g1 = self.gain + float(np.clip(target - self.gain, -step, step))
        if self.gain == g1 == 1.0:
            return block
        if self.gain == g1 == 0.0:
            block[:] = 0.0
            return block
        if len(self._ramp) != n:  # block size is fixed in a running loop: allocates once
            self._steps = (np.arange(1, n + 1) / n).astype(np.float32)
            self._ramp = np.empty(n, np.float32)
        r = self._ramp
        np.multiply(self._steps, g1 - self.gain, out=r)
        r += self.gain
        block *= r
        self.gain = g1
        return block


class Gain:
    """Fixed output gain in dB (the voice model's output level differs from the mic's)."""

    def __init__(self, db: float) -> None:
        self.factor = float(10 ** (db / 20))

    def process(self, block: F32) -> F32:
        if self.factor != 1.0:
            block *= self.factor
        np.clip(block, -1.0, 1.0, out=block)
        return block


class Chain:
    """Runs processors in order."""

    def __init__(self, processors: list[Processor]) -> None:
        self.processors = processors

    def process(self, block: F32) -> F32:
        for p in self.processors:
            block = p.process(block)
        return block


class SyncDelay:
    """Holds the voice back so it reaches viewers together with the lips (cloud video arrives
    ~0.3-0.4 s after the cloud voice). The delay can change while running: each change is
    crossfaded over one block, so it doesn't click."""

    MAX_MS = 1000.0

    def __init__(self, sample_rate: int, delay_ms: float = 0.0) -> None:
        self.sr = sample_rate
        self._hist: F32 = np.zeros(int(sample_rate * self.MAX_MS / 1000) + 1, np.float32)
        self._cur = self._target = self._samples(delay_ms)

    def _samples(self, ms: float) -> int:
        return round(max(0.0, min(self.MAX_MS, float(ms))) * self.sr / 1000)

    @property
    def delay_ms(self) -> float:
        return self._target * 1000.0 / self.sr

    def set_delay_ms(self, ms: float) -> None:
        self._target = self._samples(ms)

    def _read(self, buf: F32, n: int, d: int) -> F32:
        end = len(buf) - d
        return buf[end - n : end]

    def process(self, block: F32) -> F32:
        n = len(block)
        if self._cur == 0 and self._target == 0:
            if n:
                self._hist = np.concatenate([self._hist[n:], block]).astype(np.float32)
            return block
        buf: F32 = np.concatenate([self._hist, block]).astype(np.float32, copy=False)
        out = self._read(buf, n, self._cur)
        if self._target != self._cur:
            new = self._read(buf, n, self._target)
            fade = np.linspace(0.0, 1.0, n, dtype=np.float32)
            out = (out * (1.0 - fade) + new * fade).astype(np.float32)
            self._cur = self._target
        self._hist = buf[n:]
        return out.astype(np.float32, copy=False)
