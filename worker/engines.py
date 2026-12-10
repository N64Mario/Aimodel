"""The engines on the pod: same `engine` code as the desktop, fed from the network.

``VideoWorker``: newest camera frame -> tracking -> character -> JPEG back.
``AudioWorker``: each mic block -> voice changer -> converted block back (1:1, so the app
gets a steady stream). Both also share one ``MouthMailbox``, so the converted voice drives
the character's lips on the pod, exactly like on the desktop.

Building an engine is slow (models load), so built engines are cached by their settings and
reused when the app reconnects.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from common.config import Settings
from common.timing import LatencyStats, now_ms
from engine.avatar.mouth import MouthMailbox
from engine.cloud import protocol as p
from engine.io.frames import Frame

log = logging.getLogger(__name__)

Send = Callable[[bytes | str], None]


def video_key(s: Settings, files: dict[str, str]) -> str:
    """What decides the built video engine (settings that need a rebuild + uploaded files)."""
    return json.dumps(
        [s.avatar.model_dump(mode="json"), s.tracking.model_dump(mode="json"),
         s.output.background_path is not None and str(s.output.background_path), files],
        sort_keys=True, default=str,
    )  # fmt: skip


class VideoEngine:
    """Tracker + renderer, built once and kept between connections."""

    def __init__(self, s: Settings, mouth: MouthMailbox) -> None:
        from engine.avatar.factory import make_renderer, renderer_device
        from engine.tracking.mediapipe_tracker import MediaPipeTracker

        self.renderer = make_renderer(s, mouth=mouth)
        needs = getattr(self.renderer, "needs", None)
        tracking = s.tracking.model_copy()
        if needs is not None:
            tracking.pose = tracking.pose and "pose" in needs
            tracking.hands = tracking.hands and "hands" in needs
        self.tracker = MediaPipeTracker(tracking, s.paths.models)
        self.device = renderer_device(self.renderer)
        self.lock = threading.Lock()  # one frame at a time

    def close(self) -> None:
        self.tracker.close()


class VideoWorker:
    def __init__(self, engine: VideoEngine, send: Send, quality: int = 80) -> None:
        self.engine, self.send, self.quality = engine, send, quality
        self._cond = threading.Condition()
        self._item: tuple[int, float, bytes] | None = None
        self._stop = False
        self.process_ms = LatencyStats(512)
        self.frames = 0
        self._thread = threading.Thread(target=self._run, name="video-worker", daemon=True)
        self._thread.start()

    def feed(self, seq: int, t_ms: float, jpeg: bytes) -> None:
        """Newest frame wins: an unprocessed older frame is simply replaced."""
        with self._cond:
            self._item = (seq, t_ms, jpeg)
            self._cond.notify()

    def recalibrate(self) -> None:
        rec = getattr(self.engine.renderer, "recalibrate", None)
        if rec is not None:
            rec()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._item is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                assert self._item is not None
                seq, t_ms, jpeg = self._item
                self._item = None
            try:
                t0 = now_ms()
                img = p.decode_jpeg(jpeg)
                frame = Frame(img, seq, now_ms())
                with self.engine.lock:
                    track = self.engine.tracker.process(frame)
                    out = self.engine.renderer.render(frame, track)
                self.send(p.pack(p.VIDEO, seq, t_ms, p.encode_jpeg(out, self.quality)))
                self.process_ms.add(now_ms() - t0)
                self.frames += 1
            except Exception:
                log.exception("video frame failed")

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self._thread.join(timeout=5)


def cloud_audio_config(s: Settings) -> Settings:
    """The pod does only the voice: noise gate and volume stay on the user's PC."""
    out = s.model_copy(deep=True)
    out.audio.gate = False
    out.audio.output_gain_db = 0.0
    out.audio.source = "mic"
    out.audio.file_path = None
    return out


class AudioWorker:
    def __init__(self, s: Settings, send: Send, mouth: MouthMailbox, voice: Any = None) -> None:
        from engine.voice.lipsync import MouthFeed
        from engine.voice.loop import VoiceCore
        from engine.voice.setup import build_chain, loop_config

        a = cloud_audio_config(s).audio
        self.send = send
        self.chain = build_chain(a, s.paths.models, s.paths.voices, voice)
        lc = loop_config(a)
        self.core = VoiceCore(lc, self.chain, on_block=MouthFeed(mouth, lc.sample_rate, lc.block_n))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self.core.run_worker, args=(self._stop,),
                                        name="voice-worker", daemon=True)  # fmt: skip
        self._thread.start()
        self._out = np.zeros(0, np.float32)

    def feed(self, seq: int, t_ms: float, pcm: bytes | memoryview) -> None:
        x = p.pcm16_decode(pcm)
        self.core.push_input(x)
        if len(self._out) != len(x):
            self._out = np.zeros(len(x), np.float32)
        self.core.pull_output(self._out)
        self.send(p.pack(p.AUDIO, seq, t_ms, p.pcm16_encode(self._out)))

    def update(self, msg: dict[str, Any]) -> None:
        from engine.voice.setup import apply_live_update

        apply_live_update(self.chain, {k: v for k, v in msg.items() if k != "type"})

    def close(self) -> None:
        self._stop.set()
        self.core.data_ready.set()
        self._thread.join(timeout=3)
