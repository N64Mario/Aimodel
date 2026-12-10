"""Live voice loop: mic (or a file played in real time) -> processors -> output device.

Three threads, so a slow processing step can never make the sound card glitch:

* the input callback (sound card thread) only copies samples into ``in_ring``;
* the worker takes fixed blocks from ``in_ring``, runs the processor chain (noise gate now,
  RVC later) and puts the result into ``out_ring``;
* the output callback plays from ``out_ring``. It waits for a small jitter buffer before it
  starts, plays silence on an underrun, and the worker trims ``out_ring`` so delay can't build up.

Delay is measured per part (device buffers, block, processing, output queue) with
``common.timing`` and summed into an end-to-end estimate.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from common.timing import LatencyStats, LatencySummary, Stopwatch, now_ms
from engine.voice.dsp import Processor, rms_db
from engine.voice.ring import AudioRing

F32 = npt.NDArray[np.float32]
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoopConfig:
    sample_rate: int = 48000
    block_ms: int = 20
    """Worker block. RVC will want bigger blocks (~100-200 ms) for quality."""
    jitter_ms: int = 10
    """Output waits for this much extra audio before (re)starting, to ride out timing jitter."""
    max_queue_ms: int = 80
    """Output queue cap: older audio is dropped beyond this, so delay can't build up."""

    @property
    def block_n(self) -> int:
        return self.sample_rate * self.block_ms // 1000

    def ms_to_n(self, ms: float) -> int:
        return int(self.sample_rate * ms / 1000)


@dataclass
class LoopReport:
    seconds: float
    blocks: int
    process_ms: LatencySummary
    queue_ms: LatencySummary
    input_device_ms: float
    output_device_ms: float
    block_ms: float
    underruns: int
    input_dropped_ms: float
    output_dropped_ms: float
    input_level_db: float
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total_p50_ms(self) -> float:
        """Estimated mic-to-output delay (median)."""
        return (
            self.input_device_ms
            + self.block_ms
            + self.process_ms.p50
            + self.queue_ms.p50
            + self.output_device_ms
        )

    @property
    def total_p95_ms(self) -> float:
        return (
            self.input_device_ms
            + self.block_ms
            + self.process_ms.p95
            + self.queue_ms.p95
            + self.output_device_ms
        )

    def pretty(self) -> str:
        return "\n".join(
            [
                f"voice loop: {self.seconds:.1f} s, {self.blocks} blocks",
                f"  delay estimate  p50 {self.total_p50_ms:.0f} / p95 {self.total_p95_ms:.0f} ms",
                f"    input device  {self.input_device_ms:.1f} ms",
                f"    block         {self.block_ms:.1f} ms",
                f"    processing    p50 {self.process_ms.p50:.2f} / p95 {self.process_ms.p95:.2f}"
                f" ms",
                f"    output queue  p50 {self.queue_ms.p50:.1f} / p95 {self.queue_ms.p95:.1f} ms",
                f"    output device {self.output_device_ms:.1f} ms",
                f"  underruns {self.underruns}, dropped in {self.input_dropped_ms:.0f} ms / "
                f"out {self.output_dropped_ms:.0f} ms",
                f"  input level (last block) {self.input_level_db:.0f} dBFS",
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        d = {
            k: (vars(v) if isinstance(v, LatencySummary) else v)
            for k, v in vars(self).items()
            if k != "extra"
        }
        d["total_p50_ms"] = self.total_p50_ms
        d["total_p95_ms"] = self.total_p95_ms
        d.update(self.extra)
        return d


class VoiceCore:
    """Device-independent middle of the loop: rings, worker step, output pull, stats."""

    def __init__(
        self,
        cfg: LoopConfig,
        processor: Processor,
        on_block: Callable[[F32], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.processor = processor
        self.on_block = on_block
        """Called with every processed block (e.g. the lip-sync meter)."""
        cap = cfg.ms_to_n(1000)
        self.in_ring = AudioRing(cap)
        self.out_ring = AudioRing(cap)
        self._block = np.zeros(cfg.block_n, np.float32)
        self._jitter_n = cfg.ms_to_n(cfg.jitter_ms)
        self._max_n = cfg.ms_to_n(cfg.max_queue_ms)
        self._playing = False
        self.underruns = 0
        self.blocks = 0
        self.process_stats = LatencyStats(4096)
        self.queue_stats = LatencyStats(4096)
        self.input_level_db = -120.0
        self.data_ready = threading.Event()

    def push_input(self, samples: F32) -> None:
        """Sound-card / file thread: hand over new input samples."""
        self.in_ring.write(samples)
        if self.in_ring.available() >= self.cfg.block_n:
            self.data_ready.set()

    def step(self) -> bool:
        """Worker: process one block if a full one is waiting; returns True if it did."""
        if self.in_ring.available() < self.cfg.block_n:
            return False
        self.in_ring.read_into(self._block)
        self.input_level_db = rms_db(self._block)
        with Stopwatch(self.process_stats):
            out = self.processor.process(self._block)
        if self.on_block is not None:
            self.on_block(out)
        self.out_ring.write(out)
        self.out_ring.trim(self._max_n)
        self.blocks += 1
        return True

    def pull_output(self, out: F32) -> None:
        """Output callback: fill ``out`` with processed audio, or silence while (re)buffering."""
        avail = self.out_ring.available()
        self.queue_stats.add(avail * 1000 / self.cfg.sample_rate)
        if not self._playing and avail < len(out) + self._jitter_n:
            out[:] = 0.0
            return
        self._playing = True
        n = self.out_ring.read_into(out)
        if n < len(out):
            out[n:] = 0.0
            self.underruns += 1
            self._playing = False

    def run_worker(self, stop: threading.Event) -> None:
        while not stop.is_set():
            if not self.step():
                self.data_ready.wait(0.05)
                self.data_ready.clear()


class FileInput:
    """Plays an audio array into the core at real-time pace, like a microphone would."""

    def __init__(self, core: VoiceCore, audio: F32, *, loop: bool = True, chunk_ms: int = 10):
        self.core, self.audio, self.loop = core, audio, loop
        self.chunk_n = core.cfg.ms_to_n(chunk_ms)
        self.latency_ms = 0.0
        self.finished = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, stop: threading.Event) -> None:
        self._thread = threading.Thread(target=self._run, args=(stop,), daemon=True)
        self._thread.start()

    def _run(self, stop: threading.Event) -> None:
        sr = self.core.cfg.sample_rate
        pos, sent, t0 = 0, 0, now_ms()
        while not stop.is_set():
            if pos >= len(self.audio):
                if not self.loop or len(self.audio) == 0:
                    self.finished.set()
                    return
                pos = 0
            chunk = self.audio[pos : pos + self.chunk_n]
            self.core.push_input(chunk)
            pos += len(chunk)
            sent += len(chunk)
            wait_ms = t0 + sent * 1000 / sr - now_ms()
            if wait_ms > 0:
                stop.wait(wait_ms / 1000)

    def close(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class DeviceIO:
    """sounddevice input and/or output streams wired to a ``VoiceCore``."""

    def __init__(
        self,
        core: VoiceCore,
        *,
        input_device: int | None,
        output_device: int,
        host_api: str,
    ) -> None:
        import sounddevice as sd

        self.core = core
        self._sd = sd
        self.status_flags = 0
        extra = sd.WasapiSettings(auto_convert=True) if host_api == "wasapi" else None
        sr = core.cfg.sample_rate
        self.in_stream: Any = None
        if input_device is not None:
            in_ch = self._channels(input_device, "max_input_channels")
            self.in_stream = sd.InputStream(
                device=input_device,
                channels=in_ch,
                samplerate=sr,
                dtype="float32",
                latency="low",
                extra_settings=extra,
                callback=self._in_cb,
            )
        out_ch = self._channels(output_device, "max_output_channels")
        self._mono = np.zeros(sr, np.float32)  # max 1 s per callback; slices only, no growth
        self.out_stream = sd.OutputStream(
            device=output_device,
            channels=out_ch,
            samplerate=sr,
            dtype="float32",
            latency="low",
            extra_settings=extra,
            callback=self._out_cb,
        )

    def _channels(self, device: int, key: str) -> int:
        # WASAPI shared mode with auto_convert accepts mono on most devices, but not all: use the
        # device's own count (max 2) and mix/duplicate ourselves.
        return int(min(2, max(1, self._sd.query_devices(device)[key])))

    @property
    def input_latency_ms(self) -> float:
        return 0.0 if self.in_stream is None else float(self.in_stream.latency) * 1000

    @property
    def output_latency_ms(self) -> float:
        return float(self.out_stream.latency) * 1000

    def _in_cb(self, indata: Any, frames: int, _t: Any, status: Any) -> None:
        if status:
            self.status_flags += 1
        if indata.shape[1] == 1:
            self.core.push_input(indata[:, 0])
        else:
            self.core.push_input(indata.mean(axis=1, dtype=np.float32))

    def _out_cb(self, outdata: Any, frames: int, _t: Any, status: Any) -> None:
        if status:
            self.status_flags += 1
        mono = self._mono[:frames]
        self.core.pull_output(mono)
        outdata[:] = mono[:, None]

    def start(self) -> None:
        self.out_stream.start()
        if self.in_stream is not None:
            self.in_stream.start()

    def close(self) -> None:
        for s in (self.in_stream, self.out_stream):
            if s is not None:
                s.stop()
                s.close()


def run_live(
    core: VoiceCore,
    io: DeviceIO,
    *,
    file_input: FileInput | None = None,
    duration_s: float | None = None,
    on_stats: Callable[[LoopReport], None] | None = None,
    stats_every_s: float = 5.0,
) -> LoopReport:
    """Run until ``duration_s``, the file ends (no loop) or Ctrl+C; always closes the streams."""
    stop = threading.Event()
    worker = threading.Thread(target=core.run_worker, args=(stop,), daemon=True)
    t0 = now_ms()
    worker.start()
    try:
        io.start()
        if file_input is not None:
            file_input.start(stop)
        next_stats = t0 + stats_every_s * 1000
        while True:
            t = now_ms()
            if duration_s is not None and t - t0 >= duration_s * 1000:
                break
            if file_input is not None and file_input.finished.is_set():
                stop.wait(0.2)  # let the tail play out
                break
            if on_stats is not None and t >= next_stats:
                on_stats(make_report(core, io, (t - t0) / 1000))
                next_stats += stats_every_s * 1000
            stop.wait(0.05)
    finally:
        stop.set()
        core.data_ready.set()
        worker.join(timeout=1.0)
        if file_input is not None:
            file_input.close()
        io.close()
    return make_report(core, io, (now_ms() - t0) / 1000)


def make_report(core: VoiceCore, io: DeviceIO | None, seconds: float) -> LoopReport:
    sr = core.cfg.sample_rate
    return LoopReport(
        seconds=seconds,
        blocks=core.blocks,
        process_ms=core.process_stats.summary(),
        queue_ms=core.queue_stats.summary(),
        input_device_ms=io.input_latency_ms if io else 0.0,
        output_device_ms=io.output_latency_ms if io else 0.0,
        block_ms=float(core.cfg.block_ms),
        underruns=core.underruns,
        input_dropped_ms=core.in_ring.dropped * 1000 / sr,
        output_dropped_ms=core.out_ring.dropped * 1000 / sr,
        input_level_db=core.input_level_db,
        extra={"device_status_flags": io.status_flags if io else 0},
    )


def process_offline(audio: F32, cfg: LoopConfig, processor: Processor) -> tuple[F32, VoiceCore]:
    """Run the processor over a whole array block by block (no devices, no real-time pacing).

    Gives exactly what the live loop would send, minus device timing: used by tests and by
    ``aip voice process`` to listen to settings before going live.
    """
    core = VoiceCore(cfg, processor)
    n = cfg.block_n
    out = np.zeros(len(audio) // n * n, np.float32)
    for i in range(0, len(out), n):
        core.push_input(audio[i : i + n])
        core.step()
        core.out_ring.read_into(out[i : i + n])
    return out, core
