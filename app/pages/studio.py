"""Studio: the live picture, Go live, quick switches and what is happening right now."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app import library
from app.controller import Controller
from app.widgets import Card, LevelMeter, PreviewView, StatusChip, Toggle, muted

NO_CHARACTER = "No character (tracking view)"
NO_VOICE = "No voice change"


class StudioPage(QWidget):
    def __init__(self, ctl: Controller, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.ctl = ctl
        root = QHBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(18)

        # --- left: picture + status --------------------------------------------------------
        left = QVBoxLayout()
        self.preview = PreviewView(ctl.frame)
        left.addWidget(self.preview, 1)
        chips = QHBoxLayout()
        self.chip_video = StatusChip("Video")
        self.chip_voice = StatusChip("Voice")
        self.chip_vcam = StatusChip("Virtual camera")
        self.chip_vmic = StatusChip("Virtual mic")
        self.chip_cloud = StatusChip("Cloud GPU")
        self.chip_cloud.setVisible(False)
        for c in (self.chip_video, self.chip_voice, self.chip_vcam, self.chip_vmic,
                  self.chip_cloud):  # fmt: skip
            chips.addWidget(c)
        chips.addStretch(1)
        left.addLayout(chips)
        self.stats_label = muted("")
        left.addWidget(self.stats_label)
        root.addLayout(left, 1)

        # --- right: controls ---------------------------------------------------------------
        side = QVBoxLayout()
        side.setSpacing(14)
        self.go = QPushButton("Go live")
        self.go.setObjectName("goLive")
        self.go.setCursor(Qt.CursorShape.PointingHandCursor)
        self.go.clicked.connect(self._toggle_live)
        side.addWidget(self.go)

        where = Card("Run on")
        self.run_on = QComboBox()
        self.run_on.addItem("This PC", False)
        self.run_on.addItem("Cloud GPU (paid by the minute)", True)
        self.run_on.activated.connect(
            lambda i: self.ctl.change({"cloud.enabled": bool(self.run_on.itemData(i))})
        )
        where.body.addWidget(self.run_on)
        self.cloud_note = muted("")
        where.body.addWidget(self.cloud_note)
        side.addWidget(where)

        what = Card("What to send")
        self.video_on = Toggle("Video (character)")
        self.video_on.setChecked(ctl.video_on)
        self.video_on.toggled.connect(ctl.set_video_on)
        self.voice_on = Toggle("Voice")
        self.voice_on.setChecked(ctl.voice_on)
        self.voice_on.toggled.connect(ctl.set_voice_on)
        what.body.addWidget(self.video_on)
        what.body.addWidget(self.voice_on)
        side.addWidget(what)

        pick = Card("Character and voice")
        self.character = QComboBox()
        self.character.activated.connect(self._character_picked)
        self.voice = QComboBox()
        self.voice.activated.connect(self._voice_picked)
        pick.body.addWidget(QLabel("Character"))
        pick.body.addWidget(self.character)
        pick.body.addWidget(QLabel("Voice"))
        pick.body.addWidget(self.voice)
        side.addWidget(pick)

        mic = Card("Microphone")
        self.meter = LevelMeter()
        self.mic_note = muted("Shows your voice level when live.")
        mic.body.addWidget(self.meter)
        mic.body.addWidget(self.mic_note)
        side.addWidget(mic)

        self.reset_face = QPushButton("Reset face")
        self.reset_face.setToolTip(
            "Look straight at the camera with a relaxed face, then press this: the character "
            "takes your current face as its resting face."
        )
        self.reset_face.clicked.connect(ctl.recalibrate)
        self.reset_face.setEnabled(False)
        side.addWidget(self.reset_face)
        self.label_note = muted("")
        side.addWidget(self.label_note)
        side.addStretch(1)
        holder = QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(300)
        root.addWidget(holder)

        # --- wiring --------------------------------------------------------------------------
        ctl.liveChanged.connect(self._live_changed)
        ctl.settingsChanged.connect(lambda _p: self.refresh())
        ctl.video.stateChanged.connect(self._video_state)
        ctl.audio.stateChanged.connect(self._audio_state)
        ctl.video.stats.connect(self._video_stats)
        ctl.audio.stats.connect(self._audio_stats)
        ctl.audio.level.connect(self.meter.set_level)
        ctl.cloud.stateChanged.connect(self._cloud_state)
        ctl.cloud.tick.connect(self._cloud_tick)
        self._vstats: dict[str, Any] = {}
        self._astats: dict[str, Any] = {}
        self.refresh()

    # --- pickers ---------------------------------------------------------------------------

    def refresh(self) -> None:
        s = self.ctl.settings
        self.character.clear()
        self.character.addItem(NO_CHARACTER, None)
        for f in library.characters(s.paths.characters):
            self.character.addItem(f.stem, str(f))
        cur = s.avatar.character_image if s.avatar.renderer == "liveportrait" else None
        idx = self.character.findData(str(cur)) if cur else 0
        self.character.setCurrentIndex(max(idx, 0))

        self.voice.clear()
        self.voice.addItem(NO_VOICE, None)
        for v in library.voices(s.paths.voices):
            self.voice.addItem(v.name, v.file_name)
        vm = s.audio.voice_model
        vidx = self.voice.findData(vm.name) if vm else 0
        self.voice.setCurrentIndex(max(vidx, 0))
        self.meter.threshold_db = s.audio.gate_open_db if s.audio.gate else None
        self.run_on.setCurrentIndex(1 if s.cloud.enabled else 0)
        if not self.ctl.live:
            self._note(
                f"Stops by itself after {s.cloud.max_session_minutes} min. "
                "Key and card: Settings → Cloud." if s.cloud.enabled else ""
            )  # fmt: skip
        self.label_note.setText(
            "An \"AI-generated\" tag is shown on the video (Settings)." if s.output.ai_label
            else "The \"AI-generated\" tag is off (Settings)."
        )  # fmt: skip

    def _character_picked(self, i: int) -> None:
        path = self.character.itemData(i)
        if path is None:
            self.ctl.change({"avatar.renderer": "debug"})
        else:
            self.ctl.change({"avatar.renderer": "liveportrait", "avatar.character_image": path})

    def _voice_picked(self, i: int) -> None:
        name = self.voice.itemData(i)
        self.ctl.change({"audio.voice_model": name, "audio.voice_index": None})

    # --- live state ----------------------------------------------------------------------------

    def _toggle_live(self) -> None:
        if self.ctl.live:
            self.ctl.stop_live()
        else:
            self.ctl.go_live()

    def _live_changed(self, live: bool) -> None:
        self.run_on.setEnabled(not live)
        if live and self.ctl.on_cloud:
            self.chip_cloud.setVisible(True)
            self.chip_cloud.set("starting", "renting…")
            self.preview.set_message(
                "Renting a cloud GPU… (the first start can take a few minutes)"
            )
        self.go.setText("Stop" if live else "Go live")
        self.go.setProperty("live", "true" if live else "false")
        self.go.style().unpolish(self.go)
        self.go.style().polish(self.go)
        if not live:
            self.meter.reset()
            self.preview.clear("Press Go live to start")
            self.stats_label.setText("")

    def _video_state(self, state: str, detail: str) -> None:
        text = {"running": "running", "starting": detail or "starting", "stopping": "stopping",
                "stopped": "off", "error": "problem"}.get(state, state)  # fmt: skip
        self.chip_video.set(state if state != "stopped" else "off", text, detail)
        self.reset_face.setEnabled(state == "running")
        if state == "starting":
            self.preview.set_message(detail or "Starting…")
        elif state == "error":
            self.preview.clear(detail or "The video engine has a problem")
            self.chip_vcam.set("off", "off")
        elif state == "stopped":
            self.chip_vcam.set("off", "off")

    def _audio_state(self, state: str, detail: str) -> None:
        text = {"running": "running", "starting": "starting", "stopping": "stopping",
                "stopped": "off", "error": "problem"}.get(state, state)  # fmt: skip
        self.chip_voice.set(state if state != "stopped" else "off", text, detail)
        if state == "running":
            self.chip_vmic.set("running", "on", detail)
            self.mic_note.setText(detail.replace(" -> ", " → "))
        else:
            self.chip_vmic.set("error" if state == "error" else "off",
                               "problem" if state == "error" else "off", detail)  # fmt: skip
            if state == "error":
                self.mic_note.setText(detail)
            elif state == "stopped":
                self.mic_note.setText("Shows your voice level when live.")

    # --- cloud ------------------------------------------------------------------------------------

    def _note(self, text: str) -> None:
        self.cloud_note.setText(text)
        self.cloud_note.setVisible(bool(text))

    def _cloud_state(self, state: str, data: dict[str, Any]) -> None:
        self.chip_cloud.setVisible(True)
        text = {"creating": ("starting", "renting…"), "booting": ("starting", "starting up…"),
                "connected": ("running", "connected"), "warning": ("running", "stopping soon"),
                "lost": ("error", "connection lost"), "stopping": ("starting", "stopping…"),
                "ended": ("off", "stopped"), "failed": ("error", "problem")}  # fmt: skip
        st, label = text.get(state, ("off", state))
        self.chip_cloud.set(st, label, str(data.get("reason", "")))
        if state == "booting":
            gpu = str(data.get("gpu", "")).replace("NVIDIA ", "").replace("GeForce ", "")
            wait = (
                "Usually 1 or 2 minutes (the first start with new storage takes longer)."
                if data.get("storage")
                else "The first start downloads the AI and can take up to 25 minutes."
            )
            self.preview.set_message(f"Starting the {gpu} in the cloud…\n{wait}")
            self._note(f"{gpu}: ${float(data.get('cost_hr', 0)):.2f}/hour")
        elif state in ("ended", "failed"):
            cost = float(data.get("cost", 0.0))
            self._note(f"Last session cost about ${cost:.2f}.")

    def _cloud_tick(self, cost: float, left_s: float) -> None:
        if left_s >= 0:
            self.chip_cloud.setToolTip(f"${cost:.2f} so far · {left_s / 60:.0f} min left")
            self._note(f"${cost:.2f} so far  ·  stops in {left_s / 60:.0f} min")

    def _video_stats(self, st: dict[str, Any]) -> None:
        self._vstats = st
        vcam = st.get("vcam", "off")
        if vcam == "on":
            used = st.get("vcam_connected")
            self.chip_vcam.set("running", "in use" if used else "on (no app using it yet)")
        else:
            self.chip_vcam.set(
                "error" if self.ctl.settings.output.virtual_camera else "off",
                "not installed" if "not installed" in vcam else "off",
                vcam,
            )
        self._show_stats()

    def _audio_stats(self, st: dict[str, Any]) -> None:
        self._astats = st
        self._show_stats()

    def _show_stats(self) -> None:
        s = self.ctl.settings
        lines = []
        v, a = self._vstats, self._astats
        if v and self.ctl.video.state == "running":
            delay = v["latency_p50"]
            delay_text = f"{delay / 1000:.1f} s" if delay >= 1000 else f"{delay:.0f} ms"
            parts = [f"Video {v['fps']:.0f} fps", f"delay {delay_text}"]
            if v.get("device") == "cloud" and v.get("cloud_ms"):
                parts.append(f"cloud round trip {v['cloud_ms']:.0f} ms")
            if v.get("device") == "cpu" and s.avatar.renderer == "liveportrait":
                parts.append("character on the processor: too slow, needs an NVIDIA RTX card")
            if s.tracking.face and v.get("face_pct", 100) < 50:
                parts.append("face often not found: face the camera, add light")
            lines.append("  ·  ".join(parts))
        if a and self.ctl.audio.state == "running":
            parts = [f"Voice delay {a['delay_p50']:.0f} ms"]
            if a.get("load", 0) > 0.9:
                parts.append("this PC is too slow for the voice: Settings → Voice delay")
            lines.append("  ·  ".join(parts))
        self.stats_label.setText("\n".join(lines))
