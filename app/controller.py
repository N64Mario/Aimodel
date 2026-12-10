"""The app's brain: settings + the two engine processes + "is it live".

Pages never talk to the engines directly; they change settings through ``change()`` and this
decides what happens: a live tweak (voice sliders), a restart of one engine (other settings
while live), or just a save (while stopped).
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from app.engine_process import EngineProcess
from app.settings_store import SettingsStore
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
            eng.notice.connect(lambda lvl, msg: self.message.emit(lvl, msg))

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
            self.video.start(snap)
        if self._pending_restart["audio"]:
            self.audio.start(snap)
        self._pending_restart = {"video": False, "audio": False}

    # --- live -------------------------------------------------------------------------------

    def go_live(self) -> None:
        if not (self.video_on or self.voice_on):
            self.message.emit("warning", "Turn on the video or the voice first.")
            return
        snap = self.store.snapshot()
        if self.video_on:
            self.video.start(snap)
        if self.voice_on:
            self.audio.start(snap)
        self.live = True
        self.liveChanged.emit(True)

    def stop_live(self) -> None:
        self._restart_timer.stop()
        self.video.stop()
        self.audio.stop()
        self.live = False
        self.liveChanged.emit(False)

    def set_video_on(self, on: bool) -> None:
        self.video_on = on
        if self.live:
            if on:
                self.video.start(self.store.snapshot())
            else:
                self.video.stop()
            if not (on or self.voice_on):
                self.stop_live()

    def set_voice_on(self, on: bool) -> None:
        self.voice_on = on
        if self.live:
            if on:
                self.audio.start(self.store.snapshot())
            else:
                self.audio.stop()
            if not (on or self.video_on):
                self.stop_live()

    def recalibrate(self) -> None:
        self.video.recalibrate()

    def shutdown(self) -> None:
        """Called once when the app closes: engines end, shared memory is freed."""
        self._restart_timer.stop()
        self.video.request_shutdown()  # both at once, so quitting waits for the slower only
        self.audio.request_shutdown()
        self.video.shutdown()
        self.audio.shutdown()
        self.frame.close()
        self.mouth.close()
