"""Setup: what goes in (camera / mic or test files) and what comes out (virtual camera / mic)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app import jobs, sysinfo
from app.controller import Controller
from app.widgets import Card, muted

VIDEO_FILTER = "Videos (*.mp4 *.mov *.mkv *.avi *.webm)"
AUDIO_FILTER = "Recordings (*.wav *.mp3 *.m4a *.flac *.ogg)"
SIZES = [
    ("Landscape 1280 x 720 (HD)", 1280, 720),
    ("Landscape 1920 x 1080 (Full HD)", 1920, 1080),
    ("Portrait 720 x 1280 (phone, TikTok)", 720, 1280),
    ("Portrait 1080 x 1920 (phone, Full HD)", 1080, 1920),
]


def _file_row(button: QPushButton, label: QLabel) -> QHBoxLayout:
    row = QHBoxLayout()
    row.addWidget(button)
    row.addWidget(label, 1)
    return row


class SetupPage(QWidget):
    def __init__(self, ctl: Controller, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.ctl = ctl
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("page")
        scroll.setWidget(body)
        root = QVBoxLayout(body)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)
        title = QLabel("Setup")
        title.setObjectName("h1")
        root.addWidget(title)
        grid = QGridLayout()
        grid.setSpacing(16)
        root.addLayout(grid)

        # --- camera ----------------------------------------------------------------------------
        cam = Card("Camera (what drives the character)")
        self.cam_group = QButtonGroup(self)
        self.cam_live = QRadioButton("Camera")
        self.cam_file = QRadioButton("Test video instead of a camera")
        self.cam_group.addButton(self.cam_live, 0)
        self.cam_group.addButton(self.cam_file, 1)
        self.cam_pick = QComboBox()
        self.cam_pick.activated.connect(self._camera_picked)
        self.video_btn = QPushButton("Pick video…")
        self.video_btn.clicked.connect(self._pick_video)
        self.video_label = muted("", wrap=False)
        cam.body.addWidget(self.cam_live)
        cam.body.addWidget(self.cam_pick)
        cam.body.addWidget(self.cam_file)
        cam.body.addLayout(_file_row(self.video_btn, self.video_label))
        self.cam_note = muted("")
        self.cam_note.setOpenExternalLinks(True)
        cam.body.addWidget(self.cam_note)
        self.cam_group.idClicked.connect(self._camera_mode)
        grid.addWidget(cam, 0, 0)

        # --- microphone ------------------------------------------------------------------------
        mic = Card("Microphone (what drives the voice)")
        self.mic_group = QButtonGroup(self)
        self.mic_live = QRadioButton("Microphone")
        self.mic_file = QRadioButton("Test recording instead of a microphone")
        self.mic_group.addButton(self.mic_live, 0)
        self.mic_group.addButton(self.mic_file, 1)
        self.mic_pick = QComboBox()
        self.mic_pick.activated.connect(self._mic_picked)
        self.sound_btn = QPushButton("Pick recording…")
        self.sound_btn.clicked.connect(self._pick_sound)
        self.sound_label = muted("", wrap=False)
        mic.body.addWidget(self.mic_live)
        mic.body.addWidget(self.mic_pick)
        mic.body.addWidget(self.mic_file)
        mic.body.addLayout(_file_row(self.sound_btn, self.sound_label))
        self.mic_note = muted("")
        mic.body.addWidget(self.mic_note)
        self.mic_group.idClicked.connect(self._mic_mode)
        grid.addWidget(mic, 0, 1)

        # --- virtual camera -------------------------------------------------------------------
        vcam = Card("Virtual camera (the character in Zoom, OBS, TikTok Live Studio…)")
        self.vcam_status = QLabel()
        self.vcam_status.setWordWrap(True)
        vcam.body.addWidget(self.vcam_status)
        vrow = QHBoxLayout()
        self.vcam_install = QPushButton("Install virtual camera")
        self.vcam_install.clicked.connect(self._install_vcam)
        vrow.addWidget(self.vcam_install)
        vrow.addStretch(1)
        vcam.body.addLayout(vrow)
        vcam.body.addWidget(muted(
            "In the other app, choose the camera called \"DirectShow Softcam\"."
        ))  # fmt: skip
        grid.addWidget(vcam, 1, 0)

        # --- virtual mic -----------------------------------------------------------------------
        vmic = Card("Virtual microphone (the voice in other apps)")
        self.vmic_status = QLabel()
        self.vmic_status.setWordWrap(True)
        vmic.body.addWidget(self.vmic_status)
        vmic.body.addWidget(QLabel("Send the voice to"))
        self.out_pick = QComboBox()
        self.out_pick.activated.connect(self._output_picked)
        vmic.body.addWidget(self.out_pick)
        mrow = QHBoxLayout()
        self.get_cable = QPushButton("Get VB-Cable (free)…")
        self.get_cable.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(sysinfo.VB_CABLE_URL)))
        mrow.addWidget(self.get_cable)
        mrow.addStretch(1)
        vmic.body.addLayout(mrow)
        vmic.body.addWidget(muted(
            "In the other app, choose the microphone called \"CABLE Output\"."
        ))  # fmt: skip
        grid.addWidget(vmic, 1, 1)

        # --- picture size ------------------------------------------------------------------------
        size = Card("Picture size")
        self.size_pick = QComboBox()
        for label, w, h in SIZES:
            self.size_pick.addItem(label, f"{w}x{h}")
        self.size_pick.activated.connect(self._size_picked)
        self.fps_pick = QComboBox()
        for f in (24, 25, 30):
            self.fps_pick.addItem(f"{f} frames per second", f)
        self.fps_pick.activated.connect(
            lambda i: self.ctl.change({"video.fps": self.fps_pick.itemData(i)})
        )
        size.body.addWidget(self.size_pick)
        size.body.addWidget(self.fps_pick)
        size.body.addWidget(muted("Portrait is for phone-style live streams."))
        grid.addWidget(size, 2, 0)

        recheck = QPushButton("Check again")
        recheck.setToolTip("Look again for cameras, microphones and drivers (after plugging in).")
        recheck.clicked.connect(self.refresh)
        rrow = QHBoxLayout()
        rrow.addWidget(recheck)
        rrow.addStretch(1)
        root.addLayout(rrow)
        root.addStretch(1)
        ctl.settingsChanged.connect(lambda _p: self._show_settings())
        # a camera plugged in or out (or a laptop camera switched on) shows up by itself
        try:
            from PySide6.QtMultimedia import QMediaDevices

            self._media = QMediaDevices(self)
            self._media.videoInputsChanged.connect(self.refresh)
        except ImportError:  # pragma: no cover - QtMultimedia missing
            pass
        self.refresh()

    # --- refresh ------------------------------------------------------------------------------

    def refresh(self) -> None:
        self._cams = sysinfo.cameras()
        self._follow_camera()
        self._devs = sysinfo.sound_devices()
        self._vcam = sysinfo.virtual_camera(self.ctl.settings.output.softcam_dll,
                                            self.ctl.settings.data_dir)  # fmt: skip
        self._show_settings()

    def _show_settings(self) -> None:
        s = self.ctl.settings
        v, a = s.video, s.audio

        self.cam_pick.clear()
        for c in self._cams:
            self.cam_pick.addItem(c.name, c.index)
        if not self._cams:
            self.cam_pick.addItem("No camera found", None)
        else:
            chosen = sysinfo.find_camera(self._cams, v.camera_name, v.camera_index)
            i = self.cam_pick.findData(chosen.index if chosen else v.camera_index)
            self.cam_pick.setCurrentIndex(max(i, 0))
        (self.cam_file if v.source == "file" else self.cam_live).setChecked(True)
        self.cam_pick.setEnabled(v.source == "camera" and bool(self._cams))
        self.video_btn.setEnabled(v.source == "file")
        self.video_label.setText(v.file_path.name if v.file_path else "no video picked")
        blocked = sysinfo.camera_blocked()
        if blocked and v.source == "camera":
            note = ("Windows is blocking the camera for desktop apps. Open "
                    f'<a href="{sysinfo.CAMERA_PRIVACY_URL}">Camera privacy settings</a> and turn '
                    "on \"Let desktop apps access your camera\".")  # fmt: skip
        elif self._cams or v.source == "file":
            note = ""
        else:
            note = ("No camera found. Plug one in (it shows up here by itself), or use a test "
                    "video. A laptop camera may have a privacy switch or shutter.")  # fmt: skip
        self.cam_note.setText(note)

        mics = [d for d in self._devs if d.is_input and not d.is_virtual_cable]
        self.mic_pick.clear()
        self.mic_pick.addItem("Windows default microphone", None)
        for d in mics:
            self.mic_pick.addItem(d.name, d.name)
        if a.input_device:
            i = self.mic_pick.findData(a.input_device)
            if i < 0:
                self.mic_pick.addItem(f"{a.input_device} (not found)", a.input_device)
                i = self.mic_pick.count() - 1
            self.mic_pick.setCurrentIndex(i)
        (self.mic_file if a.source == "file" else self.mic_live).setChecked(True)
        self.mic_pick.setEnabled(a.source == "mic")
        self.sound_btn.setEnabled(a.source == "file")
        self.sound_label.setText(a.file_path.name if a.file_path else "no recording picked")
        self.mic_note.setText(
            "" if mics or a.source == "file"
            else "No microphone found. Plug one in and press Check again, or use a test recording."
        )  # fmt: skip

        outs = [d for d in self._devs if not d.is_input]
        self.out_pick.clear()
        for d in outs:
            self.out_pick.addItem(d.name, d.name)
        cur = a.output_device or ""
        i = next((k for k, d in enumerate(outs) if d.name.lower().startswith(cur.lower())), -1)
        if i < 0 and cur:
            self.out_pick.addItem(f"{cur} (not found)", cur)
            i = self.out_pick.count() - 1
        self.out_pick.setCurrentIndex(max(i, 0))
        cable = sysinfo.vb_cable_installed(self._devs)
        self.vmic_status.setText(
            "✔ VB-Cable is installed." if cable
            else "✖ VB-Cable is not installed. Install it, restart the PC, then press Check again."
        )  # fmt: skip
        self.get_cable.setVisible(not cable)

        vc = self._vcam
        if vc.registered:
            self.vcam_status.setText("✔ The virtual camera is installed.")
        elif vc.dll is None:
            self.vcam_status.setText(
                "✖ The virtual camera files are missing from this copy of the app."
            )
        else:
            self.vcam_status.setText("✖ The virtual camera is not installed yet.")
        self.vcam_install.setVisible(not vc.registered)
        self.vcam_install.setEnabled(vc.dll is not None and vc.installer is not None)

        key = f"{v.output_width}x{v.output_height}"
        i = self.size_pick.findData(key)
        if i < 0:
            self.size_pick.addItem(f"{v.output_width} x {v.output_height}", key)
            i = self.size_pick.count() - 1
        self.size_pick.setCurrentIndex(i)
        j = self.fps_pick.findData(v.fps)
        if j < 0:
            self.fps_pick.addItem(f"{v.fps} frames per second", v.fps)
            j = self.fps_pick.count() - 1
        self.fps_pick.setCurrentIndex(j)

    def _follow_camera(self) -> None:
        """Keep the chosen camera when cameras are plugged in or out (their positions shift)."""
        v = self.ctl.settings.video
        if v.source != "camera" or not self._cams:
            return
        cam = sysinfo.find_camera(self._cams, v.camera_name, v.camera_index)
        if cam is not None and (cam.index != v.camera_index or cam.name != v.camera_name):
            self.ctl.change({"video.camera_index": cam.index, "video.camera_name": cam.name})

    # --- actions ------------------------------------------------------------------------------

    def _camera_mode(self, i: int) -> None:
        if i == 1 and self.ctl.settings.video.file_path is None:
            if not self._pick_video():
                self._show_settings()
            return
        self.ctl.change({"video.source": "file" if i == 1 else "camera"})

    def _camera_picked(self, i: int) -> None:
        idx = self.cam_pick.itemData(i)
        if idx is not None:
            name = self.cam_pick.itemText(i)
            self.ctl.change({"video.camera_index": idx, "video.camera_name": name,
                             "video.source": "camera"})  # fmt: skip

    def _pick_video(self) -> bool:
        f, _ = QFileDialog.getOpenFileName(self, "Pick a test video", "", VIDEO_FILTER)
        if not f:
            return False
        return self.ctl.change({"video.file_path": f, "video.source": "file"})

    def _mic_mode(self, i: int) -> None:
        if i == 1 and self.ctl.settings.audio.file_path is None:
            if not self._pick_sound():
                self._show_settings()
            return
        self.ctl.change({"audio.source": "file" if i == 1 else "mic"})

    def _mic_picked(self, i: int) -> None:
        self.ctl.change({"audio.input_device": self.mic_pick.itemData(i), "audio.source": "mic"})

    def _pick_sound(self) -> bool:
        f, _ = QFileDialog.getOpenFileName(self, "Pick a test recording", "", AUDIO_FILTER)
        if not f:
            return False
        return self.ctl.change({"audio.file_path": f, "audio.source": "file"})

    def _output_picked(self, i: int) -> None:
        name = self.out_pick.itemData(i)
        if name and sysinfo.VB_CABLE_OUTPUT.lower() not in name.lower():
            ok = QMessageBox.question(
                self, "Not the virtual microphone",
                f"\"{name}\" is a normal speaker, so other apps won't hear the voice as a "
                "microphone (good only for listening yourself). Use it anyway?",
            )  # fmt: skip
            if ok != QMessageBox.StandardButton.Yes:
                self._show_settings()
                return
        self.ctl.change({"audio.output_device": name})

    def _size_picked(self, i: int) -> None:
        w, h = (int(n) for n in self.size_pick.itemData(i).split("x"))
        self.ctl.change({"video.output_width": w, "video.output_height": h})

    def _install_vcam(self) -> None:
        ok = QMessageBox.question(
            self, "Install virtual camera",
            "Windows will ask for permission (administrator) to add the virtual camera. "
            "Continue?",
        )  # fmt: skip
        if ok != QMessageBox.StandardButton.Yes:
            return
        self.vcam_install.setEnabled(False)
        self.vcam_status.setText("Installing… answer the Windows permission window.")
        vc = self._vcam

        def done(code: Any) -> None:
            self.refresh()
            if not self._vcam.registered:
                QMessageBox.warning(
                    self, "Not installed", f"The virtual camera was not installed (code {code})."
                )

        def failed(msg: str, _d: str) -> None:
            self.refresh()
            QMessageBox.warning(self, "Not installed", msg)

        jobs.run(lambda: sysinfo.register_virtual_camera(vc), done, failed)
