"""Audio engine service: mic (or a test sound file) -> noise gate -> voice -> virtual mic.

Runs inside the audio engine process. Also publishes the converted voice's mouth openness for
lip sync (shared memory, read by the video engine) and the mic level for the GUI's meter.

Live changes without a restart (``update``): voice pitch / accent strength / breath protection,
noise-gate threshold and output gain. Everything else (devices, voice file, delay settings)
needs a restart, which the GUI does by sending ``start`` again.
"""

from __future__ import annotations

import logging
import queue
import threading
import traceback
from typing import Any

from common.config import Settings
from common.timing import now_ms
from engine.service import protocol as p
from engine.service.host import Send, plain_error
from engine.service.shm import SharedMouth

log = logging.getLogger(__name__)

LEVEL_EVERY_MS = 66.0
STATS_EVERY_MS = 1000.0


class AudioSetupError(RuntimeError):
    """A start-up problem the user can fix (missing device, echo loop, missing voice file)."""


def _find(sd: Any, name: str | None, kind: str, host_api: str) -> Any:
    from engine.voice.devices import DeviceNotFound, find_device

    try:
        return find_device(sd.query_devices(), sd.query_hostapis(), name, kind, host_api)  # type: ignore[arg-type]
    except DeviceNotFound:
        if kind == "output" and name and "cable" in name.lower():
            raise AudioSetupError(
                "The virtual microphone (VB-Audio Virtual Cable) was not found. Install it from "
                "vb-audio.com/Cable, restart the PC, then try again."
            ) from None
        if kind == "input" and name is None:
            raise AudioSetupError(
                "No microphone found. Plug one in, or pick a test sound file in Setup."
            ) from None
        raise AudioSetupError(f'The {kind} device "{name}" was not found (unplugged?).') from None


def _friendly(e: BaseException) -> str:
    if isinstance(e, AudioSetupError):
        return str(e)
    if isinstance(e, FileNotFoundError):
        return f"File not found: {plain_error(e)}"
    return plain_error(e)


class AudioService:
    def __init__(self, send: Send, shm_names: dict[str, str]) -> None:
        self.send = send
        self.mouth = SharedMouth.attach(shm_names["mouth"]) if "mouth" in shm_names else None
        self.state: p.State = "stopped"
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._jobs: queue.Queue[tuple[Settings, threading.Event, dict[str, str] | None] | None] = (
            queue.Queue()
        )
        # One long-lived thread does all sound-device work: on Windows, PortAudio (WASAPI/COM)
        # only works from the thread that first used it, so a new thread per start would fail
        # to open the device the second time.
        self._thread = threading.Thread(target=self._loop, name="audio", daemon=True)
        self._thread.start()
        self._lock = threading.Lock()
        self.core: Any = None
        self.io: Any = None
        self.chain: Any = None
        self.remote: Any = None
        self._next_level = 0.0
        self._next_stats = 0.0
        self._t0 = 0.0
        self._voice: tuple[tuple[str, str, str], Any] | None = None
        """The loaded voice, kept between stop and start (loading takes 10-20 s)."""

    # --- commands -------------------------------------------------------------------------

    def handle(self, msg: p.Msg) -> None:
        name = msg["cmd"]
        if name == p.START:
            self.stop()
            self.start(Settings(**msg["settings"]), msg.get("cloud"))
        elif name == p.STOP:
            self.stop()
        elif name == p.UPDATE:
            self.update(msg)
        elif name == p.RECALIBRATE:
            pass
        else:
            raise ValueError(f"unknown command {name!r}")

    def _set_state(self, st: p.State, detail: str = "") -> None:
        self.state = st
        self.send(p.state(st, detail))

    def start(self, s: Settings, cloud: dict[str, str] | None = None) -> None:
        self._stop = threading.Event()
        self._idle.clear()
        self._set_state("starting", "Loading the voice…" if s.audio.voice_model else "Starting…")
        self._jobs.put((s, self._stop, cloud))

    def stop(self) -> None:
        if self._idle.is_set():
            return
        self._set_state("stopping")
        self._stop.set()
        if not self._idle.wait(timeout=15):
            log.warning("audio did not stop within 15 s")

    def _loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                self._run(*job)
            finally:
                self._idle.set()

    def update(self, msg: p.Msg) -> None:
        """Apply live changes to the running chain (ignored when stopped)."""
        from engine.voice.setup import apply_live_update

        with self._lock:
            chain = self.chain
        if chain is not None:
            apply_live_update(chain, {k: v for k, v in msg.items() if k != "cmd"})

    def tick(self) -> None:
        with self._lock:
            core, io, chain = self.core, self.io, self.chain
        remote = self.remote
        if core is None or chain is None or self.state != "running":
            return
        t = now_ms()
        if t >= self._next_level:
            self._next_level = t + LEVEL_EVERY_MS
            gate = next((g for g in chain.processors if hasattr(g, "is_open")), None)
            self.send(
                p.evt(
                    p.EVT_LEVEL,
                    db=core.input_level_db,
                    gate_open=bool(gate.is_open) if gate is not None else True,
                )
            )
        if t >= self._next_stats:
            self._next_stats = t + STATS_EVERY_MS
            from engine.voice.loop import make_report

            r = make_report(core, io, (t - self._t0) / 1000)
            block = max(r.block_ms, 1.0)
            self.send(
                p.evt(
                    p.EVT_STATS,
                    delay_p50=r.total_p50_ms,
                    delay_p95=r.total_p95_ms,
                    process_p95=r.process_ms.p95,
                    block_ms=r.block_ms,
                    load=r.process_ms.p95 / block,
                    underruns=r.underruns,
                    level_db=r.input_level_db,
                    cloud_ms=remote.rtt.summary().p50 if remote is not None else None,
                    cloud_buffer_ms=len(remote._buf) * r.block_ms if remote is not None else None,
                    sync_ms=_sync_ms(chain),
                    cloud_link=remote.link.state if remote is not None else None,
                    t=t,
                )
            )

    def close(self) -> None:
        self.stop()
        self._jobs.put(None)
        self._thread.join(timeout=2.0)
        if self.mouth is not None:
            self.mouth.close()

    # --- worker thread --------------------------------------------------------------------

    def _run(self, s: Settings, stop: threading.Event, cloud: dict[str, str] | None = None) -> None:
        import sounddevice as sd

        from engine.voice.devices import is_feedback_loop
        from engine.voice.fileio import read_audio
        from engine.voice.lipsync import MouthFeed
        from engine.voice.loop import DeviceIO, FileInput, VoiceCore
        from engine.voice.setup import (
            build_chain,
            load_voice,
            loop_config,
            uses_voice_model,
            voice_key,
        )

        a = s.audio
        io: Any = None
        file_in: Any = None
        worker: threading.Thread | None = None
        remote: Any = None
        failed = False
        try:
            out_dev = _find(sd, a.output_device, "output", a.host_api)
            in_dev = None
            if a.source == "mic":
                in_dev = _find(sd, a.input_device, "input", a.host_api)
                if is_feedback_loop(in_dev, out_dev):
                    raise AudioSetupError(
                        f'The microphone is set to "{in_dev.name}", which is the virtual cable '
                        "itself (echo loop). Pick your real microphone in Setup."
                    )
            elif a.file_path is None:
                raise AudioSetupError("Pick a test sound file in Setup, or switch to the mic.")
            voice = None
            if cloud and uses_voice_model(a):
                # the voice runs on the cloud GPU; gate and volume stay here
                from engine.cloud.remote import RemoteVoice, cloud_files, cloud_settings

                self._set_state("starting", "Connecting to the cloud GPU…")
                local = a.model_copy(update={"voice_model": None, "voice_index": None})
                prefill = max(2, -(-120 // local.block_ms))
                remote = self.remote = RemoteVoice(cloud["url"], cloud["token"], cloud_settings(s),
                                     prefill=prefill, max_blocks=prefill * 4,
                                     files=cloud_files(s, "audio"),
                                     direct=cloud.get("direct"),
                                     cert=cloud.get("cert"))  # fmt: skip
                chain = build_chain(local)
                chain.processors.insert(1 if local.gate else 0, remote)
                a = local
            else:
                if uses_voice_model(a):
                    key = voice_key(a, s.paths.voices)
                    if self._voice is None or self._voice[0] != key:
                        self._voice = None  # free the old one first (GPU memory)
                        self._voice = (key, load_voice(a, s.paths.models, s.paths.voices))
                    voice = self._voice[1]
                chain = build_chain(a, s.paths.models, s.paths.voices, voice)
            if stop.is_set():
                return
            lc = loop_config(a)
            if remote is not None and s.audio.sync_to_video:
                from engine.voice.dsp import SyncDelay

                chain.processors.append(SyncDelay(lc.sample_rate))  # set live by the app
            on_block = MouthFeed(self.mouth, lc.sample_rate, lc.block_n) if self.mouth else None
            core = VoiceCore(lc, chain, on_block=on_block)
            io = DeviceIO(core, input_device=None if in_dev is None else in_dev.index,
                          output_device=out_dev.index, host_api=a.host_api)  # fmt: skip
            if a.source == "file":
                assert a.file_path is not None
                file_in = FileInput(core, read_audio(a.file_path, lc.sample_rate), loop=True)
            worker = threading.Thread(target=core.run_worker, args=(stop,), name="voice-worker",
                                      daemon=True)  # fmt: skip
            worker.start()
            io.start()
            if file_in is not None:
                file_in.start(stop)
            with self._lock:
                self.core, self.io, self.chain = core, io, chain
            self._t0 = now_ms()
            self._next_stats = self._t0 + STATS_EVERY_MS
            src = "test file" if a.source == "file" else (in_dev.name if in_dev else "?")
            self._set_state("running", f"{src} -> {out_dev.name}")
            stop.wait()
        except Exception as e:
            failed = True
            log.exception("audio engine failed")
            self.send(p.evt(p.EVT_ERROR, message=_friendly(e), detail=traceback.format_exc()))
            self._set_state("error", _friendly(e))
        finally:
            stop.set()
            with self._lock:
                core = self.core
                self.core = self.io = self.chain = None
            if core is not None:
                core.data_ready.set()
            if worker is not None:
                worker.join(timeout=2.0)
            if file_in is not None:
                file_in.close()
            if io is not None:
                io.close()
            if remote is not None:
                self.remote = None
                remote.close()
            if not failed:
                self._set_state("stopped")


def _sync_ms(chain: Any) -> float | None:
    """How long the voice is held back to match the lips (``None`` = no delay stage)."""
    from engine.voice.dsp import SyncDelay

    return next((pr.delay_ms for pr in chain.processors if isinstance(pr, SyncDelay)), None)
