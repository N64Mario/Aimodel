"""The app's brain: settings + the two engine processes + "is it live".

Pages never talk to the engines directly; they change settings through ``change()`` and this
decides what happens: a live tweak (voice sliders), a restart of one engine (other settings
while live), or just a save (while stopped).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from app.cloud_control import CloudControl, gpu_order
from app.engine_process import EngineProcess
from app.settings_store import SettingsStore
from app.voice_training import TrainingControl
from engine.service.shm import SharedFrame, SharedMouth

log = logging.getLogger(__name__)

LIVE_AUDIO_FIELDS = {
    "audio.pitch_shift": ("voice", "pitch_shift"),
    "audio.index_rate": ("voice", "index_rate"),
    "audio.protect": ("voice", "protect"),
    "audio.gate_open_db": (None, "gate_open_db"),
    "audio.output_gain_db": (None, "output_gain_db"),
}
"""Settings the running voice engine takes without a restart -> (group, field) of ``update``."""

AUDIO_PREFIXES = ("audio.",)
VIDEO_PREFIXES = ("video.", "avatar.", "tracking.", "output.virtual_camera", "output.ai_label",
                  "output.softcam_dll", "output.background_path")  # fmt: skip


def affected(paths: list[str]) -> tuple[bool, bool, dict[str, Any]]:
    """(restart video?, restart audio?, live audio fields) for a set of changed settings."""
    video = any(p.startswith(VIDEO_PREFIXES) for p in paths)
    audio = any(p.startswith(AUDIO_PREFIXES) and p not in LIVE_AUDIO_FIELDS for p in paths)
    return video, audio, {p: LIVE_AUDIO_FIELDS[p] for p in paths if p in LIVE_AUDIO_FIELDS}


class Controller(QObject):
    liveChanged = Signal(bool)
    settingsChanged = Signal(list)  # changed paths
    message = Signal(str, str)  # level ("info" | "warning" | "error"), text
    problemReport = Signal(str, str)  # report zip path, what happened

    def __init__(self, store: SettingsStore, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.store = store
        self.frame = SharedFrame.create(960, 960)
        self.mouth = SharedMouth.create()
        log_dir = str(store.settings.paths.logs)
        self.video = EngineProcess("video", {"frame": self.frame.name, "mouth": self.mouth.name},
                                   log_dir, self)  # fmt: skip
        self.audio = EngineProcess("audio", {"mouth": self.mouth.name}, log_dir, self)
        self.live = False
        self.video_on = True
        self.voice_on = True
        self._pending_restart = {"video": False, "audio": False}
        self._restart_timer = QTimer(self)
        self._restart_timer.setSingleShot(True)
        self._restart_timer.setInterval(500)  # coalesce slider drags / quick clicks
        self._restart_timer.timeout.connect(self._do_restarts)
        for eng in (self.video, self.audio):
            eng.error.connect(lambda msg, _d, e=eng: self.message.emit("error", msg))
            eng.error.connect(lambda msg, detail, e=eng: self._engine_crashed(e, msg, detail))
            eng.notice.connect(lambda lvl, msg: self.message.emit(lvl, msg))
            eng.stats.connect(self._engine_stats)
        # cloud GPU ("Run on: Cloud GPU")
        self.cloud = CloudControl(store.settings.data_dir, self)
        self.cloud.stateChanged.connect(self._cloud_state)
        self.cloud.leftoversCleaned.connect(
            lambda ids: self.message.emit(
                "warning", f"A cloud GPU left running last time was stopped ({', '.join(ids)})."
            )
        )
        # training new voices on a cloud GPU (Voices page); shares the pod list for clean-up
        self.training = TrainingControl(
            store.settings.data_dir,
            self.cloud.registry,
            lambda: self.cloud.provider_factory(),
            self,
        )
        self._cloud: dict[str, str] | None = None  # {"url", "token"} once the worker is up
        self._link_ok_at = 0.0
        self._video_ms: float | None = None
        self._voice_ms: float | None = None
        self.sync_ms = 0.0
        """How long the voice is held back so it matches the lips (cloud only)."""
        self._sync_wants: list[float] = []
        self._link_timer = QTimer(self)
        self._link_timer.setInterval(1000)
        self._link_timer.timeout.connect(self._check_link)

    @property
    def settings(self) -> Any:
        return self.store.settings

    # --- settings ---------------------------------------------------------------------------

    def change(self, values: dict[str, Any]) -> bool:
        """Apply + save settings; returns False (and reports why) if a value is not allowed."""
        try:
            self.store.update(values)
        except ValueError as e:
            self.message.emit("error", str(e))
            return False
        self.store.save()
        paths = list(values)
        if self.live:
            video, audio, live_fields = affected(paths)
            if live_fields and self.voice_on:
                update: dict[str, Any] = {}
                for path, (group, field) in live_fields.items():
                    v = values[path]
                    if group:
                        update.setdefault(group, {})[field] = v
                    else:
                        update[field] = v
                self.audio.update(**update)
            self._pending_restart["video"] |= video and self.video_on
            self._pending_restart["audio"] |= audio and self.voice_on
            if video or audio:
                self._restart_timer.start()
        self.settingsChanged.emit(paths)
        return True

    def _do_restarts(self) -> None:
        if not self.live:
            return
        snap = self.store.snapshot()
        if self._pending_restart["video"]:
            self._start(self.video, snap)
        if self._pending_restart["audio"]:
            self._start(self.audio, snap)
        self._pending_restart = {"video": False, "audio": False}

    # --- live -------------------------------------------------------------------------------

    @property
    def on_cloud(self) -> bool:
        return bool(self.settings.cloud.enabled)

    def _start(self, eng: EngineProcess, snap: dict[str, Any]) -> None:
        if self.on_cloud and self._cloud is None:
            return  # waiting for the cloud GPU; started when it is ready
        eng.start(snap, self._cloud if self.on_cloud else None)

    def go_live(self) -> None:
        if not (self.video_on or self.voice_on):
            self.message.emit("warning", "Turn on the video or the voice first.")
            return
        if self.on_cloud:
            from cloud.provider import ProviderError

            try:
                self.cloud.start(self.settings.cloud, gpu_order(self.settings.cloud.gpu))
            except ProviderError as e:
                self.message.emit("error", str(e))
                return
            self._cloud = None
        else:
            snap = self.store.snapshot()
            if self.video_on:
                self.video.start(snap)
            if self.voice_on:
                self.audio.start(snap)
        self.live = True
        self.liveChanged.emit(True)

    def stop_live(self) -> None:
        self._restart_timer.stop()
        self._link_timer.stop()
        self.video.stop()
        self.audio.stop()
        if self.cloud.active:
            self.cloud.stop("stopped by you")
        self._cloud = None
        self._video_ms = self._voice_ms = None
        self.sync_ms = 0.0
        self._sync_wants = []
        self.live = False
        self.liveChanged.emit(False)

    # --- cloud --------------------------------------------------------------------------------

    def _cloud_state(self, state: str, data: dict[str, Any]) -> None:
        if state == "connected":
            first = self._cloud is None
            self._cloud = {
                k: str(data[k]) for k in ("url", "token", "direct", "cert") if data.get(k)
            }
            if first and self.live:
                self._link_ok_at = time.monotonic() + 30  # engines get time to connect
                self._link_timer.start()
                snap = self.store.snapshot()
                if self.video_on:
                    self._start(self.video, snap)
                if self.voice_on:
                    self._start(self.audio, snap)
        elif state == "warning":
            mins = max(1, round(float(data.get("seconds_left", 0)) / 60))
            self.message.emit("warning", f"The cloud GPU stops in about {mins} min "
                                         "(session time limit, Settings → Cloud).")  # fmt: skip
        elif state == "lost":
            self.message.emit("warning", "Lost the connection to the cloud GPU. Trying again…")
        elif state in ("ended", "failed"):
            cost = float(data.get("cost", 0.0))
            reason = str(data.get("reason", ""))
            if self.live:
                self.stop_live()
            if state == "failed":
                self.message.emit("error", f"Cloud GPU: {reason}")
            else:
                self.message.emit("info", f"Cloud GPU stopped ({reason}). Cost about ${cost:.2f}.")

    def _engine_stats(self, st: dict[str, Any]) -> None:
        # "connecting"/"uploading" = the worker is still loading: the link is alive
        if st.get("cloud_link") in ("ready", "connecting", "uploading"):
            self._link_ok_at = max(self._link_ok_at, time.monotonic())
        if self._cloud is None or st.get("cloud_link") != "ready" or not st.get("cloud_ms"):
            return
        if "fps" in st:  # video: the cloud round trip + the PC's own part
            self._video_ms = float(st["cloud_ms"]) + float(st.get("latency_p50") or 0.0)
        elif "delay_p50" in st:  # voice: round trip + the playback buffer + the PC's own part
            if st.get("sync_ms") is None:
                return  # no delay stage (turned off): nothing to set
            self.sync_ms = float(st["sync_ms"])  # what the engine really uses (0 after a restart)
            self._voice_ms = (float(st["cloud_ms"]) + float(st.get("cloud_buffer_ms") or 0.0)
                              + float(st.get("delay_p50") or 0.0))  # fmt: skip
        if self.video_on and self.voice_on and self.settings.audio.sync_to_video:
            want = sync_delay(self._video_ms, self._voice_ms)
            if want is None:
                return
            # the typical value over the last ~10 readings, changed only when clearly off:
            # every change is a (crossfaded) jump in the sound, so not for every wobble
            self._sync_wants = [*self._sync_wants[-9:], want]
            target = sorted(self._sync_wants)[len(self._sync_wants) // 2]
            if len(self._sync_wants) >= 3 and abs(target - self.sync_ms) >= SYNC_STEP_MS:
                self.sync_ms = target
                self.audio.update(sync_delay_ms=round(target))
                log.info("voice held back %.0f ms to match the lips", target)

    def _check_link(self) -> None:
        if self._cloud is not None and self.cloud.active:
            self.cloud.report_link(time.monotonic() - self._link_ok_at < 5.0)

    def set_video_on(self, on: bool) -> None:
        self.video_on = on
        if self.live:
            if on:
                self._start(self.video, self.store.snapshot())
            else:
                self.video.stop()
            if not (on or self.voice_on):
                self.stop_live()

    def set_voice_on(self, on: bool) -> None:
        self.voice_on = on
        if self.live:
            if on:
                self._start(self.audio, self.store.snapshot())
            else:
                self.audio.stop()
            if not (on or self.video_on):
                self.stop_live()

    def recalibrate(self) -> None:
        self.video.recalibrate()

    def _engine_crashed(self, eng: Any, msg: str, detail: str) -> None:
        """An engine process died: save a problem report the user can send."""
        if not (detail.startswith("exit code") or "closed its connection" in detail):
            return  # an ordinary error message, not a crash
        from app import crash

        report = crash.save_report(self.settings.data_dir, f"{msg} ({detail})")
        self.problemReport.emit(str(report), msg)

    def make_report(self, what: str = "Report made by the user") -> str:
        from app import crash

        return str(crash.save_report(self.settings.data_dir, what))

    def shutdown(self) -> None:
        """Called once when the app closes: engines end, shared memory is freed."""
        self._restart_timer.stop()
        self.video.request_shutdown()  # both at once, so quitting waits for the slower only
        self.audio.request_shutdown()
        self.video.shutdown()
        self.audio.shutdown()
        self._link_timer.stop()
        self.cloud.shutdown()  # waits until the cloud GPU is confirmed stopped
        self.training.shutdown()
        self.frame.close()
        self.mouth.close()


SYNC_STEP_MS = 60.0
"""The voice delay is changed only when it's this far off (smaller is hard to see)."""


def sync_delay(video_ms: float | None, voice_ms: float | None) -> float | None:
    """How long to hold the voice back so it reaches viewers with the lips (0-1000 ms)."""
    if video_ms is None or voice_ms is None:
        return None
    return max(0.0, min(1000.0, video_ms - voice_ms))
