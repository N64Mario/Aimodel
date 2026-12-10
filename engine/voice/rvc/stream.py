"""Real-time RVC: a voice-loop ``Processor`` that converts fixed blocks with context + SOLA.

Per block (same scheme as RVC's realtime tool):

1. The newest block is appended to a rolling input window: ``context`` (lets the model hear the
   words around the block) + ``sola search`` + ``crossfade`` + ``block``.
2. The window is resampled to 16 kHz; pitch is tracked only for the new part (older pitch is kept
   in a cache, shifted along with the window).
3. The model converts the window but only returns its last ``sola + crossfade + block`` part.
4. SOLA: the start of that part is aligned (up to ``sola_search_ms``) to the tail kept from the
   previous block, then cross-faded into it, so block joins don't click or phase-cancel.
5. ``block`` samples go out; the next ``crossfade`` samples are kept for the next join.

Delay added on top of the block itself: ``crossfade + sola search`` (plus processing time).
All buffers are allocated once; nothing grows while streaming.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
from scipy.signal import resample_poly

from engine.voice.rvc.npdsp import FRAME_16K, VoiceParams

F32 = npt.NDArray[np.float32]
log = logging.getLogger(__name__)

_SILENT = 1e-4
"""Peak below this (after the noise gate) counts as silence: the model is skipped."""
_PITCH_REFRESH_FRAMES = 8
"""Recompute this many already-tracked frames too: the newest ones were at the window edge."""
_PITCH_CONTEXT_FRAMES = 16


class SegmentConverter(Protocol):
    """What the stream needs from a voice (``RvcVoice`` or a test fake)."""

    sample_rate: int

    def pitch(self, audio_16k: F32, threshold: float) -> F32: ...

    def convert_segment(
        self,
        audio_16k: F32,
        f0_hz: F32,
        return_frames: int,
        params: VoiceParams,
        index_from_frame: int = 0,
    ) -> F32: ...


@dataclass(frozen=True)
class StreamConfig:
    block_ms: int = 160
    context_ms: int = 800
    crossfade_ms: int = 40
    sola_search_ms: int = 10

    def __post_init__(self) -> None:
        for name in ("block_ms", "context_ms", "crossfade_ms", "sola_search_ms"):
            v = getattr(self, name)
            if v % 10 or v < (10 if name != "context_ms" else 0):
                raise ValueError(f"{name} must be a positive multiple of 10 ms (got {v})")
        if self.crossfade_ms > self.block_ms:
            raise ValueError("crossfade_ms must not be longer than block_ms")

    @property
    def added_delay_ms(self) -> int:
        return self.crossfade_ms + self.sola_search_ms


class RvcStream:
    """``process(block)`` -> converted block of the same length (mono float32 at ``sr``)."""

    def __init__(
        self, voice: SegmentConverter, params: VoiceParams, cfg: StreamConfig, sample_rate: int
    ) -> None:
        if sample_rate % 100:
            raise ValueError("sample rate must be a multiple of 100 Hz")
        self.voice, self.params, self.cfg, self.sr = voice, params, cfg, sample_rate
        ms = sample_rate // 1000 if sample_rate % 1000 == 0 else None
        if ms is None:
            raise ValueError("sample rate must be a whole number of kHz")
        self.block_n = cfg.block_ms * ms
        self.fade_n = cfg.crossfade_ms * ms
        self.search_n = cfg.sola_search_ms * ms
        self.win_n = (cfg.context_ms + cfg.sola_search_ms + cfg.crossfade_ms + cfg.block_ms) * ms
        self.win = np.zeros(self.win_n, np.float32)

        g = math.gcd(sample_rate, 16000)
        self._down = (16000 // g, sample_rate // g)
        g2 = math.gcd(voice.sample_rate, sample_rate)
        self._up = (sample_rate // g2, voice.sample_rate // g2)
        self.frames = self.win_n * 16000 // sample_rate // FRAME_16K
        self.block_frames = cfg.block_ms // 10
        self.return_frames = (cfg.block_ms + cfg.crossfade_ms + cfg.sola_search_ms) // 10
        self.f0 = np.zeros(self.frames + 1, np.float32)
        self._f0_primed = False

        t = np.linspace(0.0, 1.0, self.fade_n, dtype=np.float32)
        self.fade_in = (np.sin(0.5 * np.pi * t) ** 2).astype(np.float32)
        self.fade_out = (1.0 - self.fade_in).astype(np.float32)
        self.tail = np.zeros(self.fade_n, np.float32)
        self._ones = np.ones(self.fade_n, np.float32)
        self.silent_blocks = 0

    @property
    def added_delay_ms(self) -> int:
        return self.cfg.added_delay_ms

    def reset(self) -> None:
        self.win[:] = 0
        self.f0[:] = 0
        self.tail[:] = 0
        self._f0_primed = False

    def _update_pitch(self, audio_16k: F32) -> None:
        n = self.frames
        self.f0[:-self.block_frames] = self.f0[self.block_frames:]  # fmt: skip
        if not self._f0_primed:
            self.f0[:] = self.voice.pitch(audio_16k, self.params.f0_threshold)[: n + 1]
            self._f0_primed = True
            return
        k = min(n, self.block_frames + _PITCH_REFRESH_FRAMES)
        span = min(n, k + _PITCH_CONTEXT_FRAMES)
        f0_tail = self.voice.pitch(audio_16k[-span * FRAME_16K :], self.params.f0_threshold)
        # centered frames: tail frame j <-> window frame (n - span + j)
        self.f0[n - k : n] = f0_tail[span - k : span]

    def process(self, block: F32) -> F32:
        if len(block) != self.block_n:
            raise ValueError(f"RVC stream expects {self.block_n}-sample blocks, got {len(block)}")
        self.win[: -self.block_n] = self.win[self.block_n :]
        self.win[-self.block_n :] = block
        audio_16k = resample_poly(self.win, *self._down).astype(np.float32)

        if float(np.max(np.abs(block))) < _SILENT:
            # Gate closed: skip the model, fade out what was playing, keep pitch cache moving.
            self.silent_blocks += 1
            self.f0[: -self.block_frames] = self.f0[self.block_frames :]
            self.f0[-self.block_frames :] = 0
            out: F32 = np.zeros(self.block_n, np.float32)
            out[: self.fade_n] = self.tail * self.fade_out
            self.tail[:] = 0
            return out

        self._update_pitch(audio_16k)
        seg: npt.NDArray[np.float32] = self.voice.convert_segment(
            audio_16k,
            self.f0,
            self.return_frames,
            self.params,
            index_from_frame=self.frames - self.return_frames,
        )
        if self._up != (1, 1):
            seg = resample_poly(seg, *self._up).astype(np.float32)
        need = self.search_n + self.fade_n + self.block_n
        if len(seg) < need:
            seg = np.pad(seg, (need - len(seg), 0))
        seg = seg[-need:]

        offset = self._sola_offset(seg)
        aligned = seg[offset:]
        out = np.array(aligned[: self.block_n], np.float32)
        out[: self.fade_n] = out[: self.fade_n] * self.fade_in + self.tail * self.fade_out
        self.tail[:] = aligned[self.block_n : self.block_n + self.fade_n]
        return out

    def _sola_offset(self, seg: F32) -> int:
        if not self.tail.any() or self.search_n == 0:
            return 0
        head = seg[: self.search_n + self.fade_n]
        nom = np.correlate(head, self.tail, mode="valid")
        den = np.sqrt(np.convolve(head * head, self._ones, mode="valid") + 1e-8)
        return int(np.argmax(nom / den))
