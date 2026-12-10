"""Feeds the processed voice into the avatar's lip-sync mailbox (Phase 3 hook)."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

from common.timing import now_ms
from engine.avatar.mouth import SAMPLE_RATE as METER_SR
from engine.avatar.mouth import VoiceMouthMeter

F32 = npt.NDArray[np.float32]


class MouthSink(Protocol):
    """Where the openness goes: ``MouthMailbox`` (same process) or ``SharedMouth``."""

    def publish(self, value: float, t_ms: float) -> None: ...


class MouthFeed:
    """``on_block`` callback: resample a block to 16 kHz, meter it, publish the newest value."""

    def __init__(self, mailbox: MouthSink, sample_rate: int, block_n: int) -> None:
        self.mailbox = mailbox
        self.meter = VoiceMouthMeter()
        n_out = max(1, round(block_n * METER_SR / sample_rate))
        # Fixed block size -> fixed sample positions, computed once (linear interpolation is
        # plenty for a loudness meter).
        self._src_x = np.arange(block_n, dtype=np.float64)
        self._dst_x = np.linspace(0, block_n - 1, n_out)
        self._block_n = block_n
        self.value = 0.0

    def __call__(self, block: F32) -> None:
        if len(block) != self._block_n:
            raise ValueError(f"expected {self._block_n} samples, got {len(block)}")
        small = np.interp(self._dst_x, self._src_x, block).astype(np.float32)
        vals = self.meter.push(small)
        if len(vals):
            self.value = float(vals[-1])
            self.mailbox.publish(self.value, now_ms())
