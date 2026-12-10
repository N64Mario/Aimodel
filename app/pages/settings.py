"""Settings: processing devices, voice delay vs quality, AI label, lip sync, folders, About."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
from typing import Any

from PySide6.QtCore import QUrl, qVersion
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app import sysinfo
from app.controller import Controller
from app.widgets import Card, Toggle, muted

VOICE_DELAY = [
    # label, rvc_block_ms, rvc_context_ms
    ("Shortest delay (needs a strong graphics card)", 160, 800),
    ("Balanced", 250, 600),
    ("Smoothest (for slower PCs)", 400, 400),
]
AVATAR_DEVICES = [("Automatic (NVIDIA if possible)", "cuda"), ("Processor only (slow)", "cpu")]
VOICE_DEVICES = [
    ("Automatic", "auto"),
    ("NVIDIA graphics card", "cuda"),
    ("Any graphics card (DirectX)", "dml"),
    ("Processor only (slow)", "cpu"),
]

THIRD_PARTY = """\
This app uses these open-source parts (licence in brackets):
• Qt for Python / PySide6 (LGPL-3.0) — see below
• MediaPipe (Apache-2.0), OpenCV (Apache-2.0)
• LivePortrait (MIT), RVC voice conversion parts (MIT), RMVPE (MIT)
• ONNX Runtime (MIT), PyTorch (BSD-3), NumPy / SciPy (BSD-3), faiss (MIT)
• softcam virtual camera (MIT), sounddevice / PortAudio (MIT)
• psutil (BSD-3), pydantic (MIT), PyYAML (MIT), keyring (MIT)
VB-Audio Virtual Cable is a separate program by VB-Audio, installed by you."""

LGPL_NOTICE = """\
Qt for Python (PySide6) is used under the GNU Lesser General Public License v3 (LGPL-3.0). \
It is linked dynamically: the Qt and PySide6 library files ship as separate files in the \
app folder, and you may replace them with your own compatible build. The Qt source code is \
available from https://download.qt.io/ and the licence text from \
https://www.gnu.org/licenses/lgpl-3.0.html."""


def app_version() -> str:
    try:
        return metadata.version("ai-presenter")
    except metadata.PackageNotFoundError:
        return "dev"


class SettingsPage(QWidget):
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
        title = QLabel("Settings")
        title.setObjectName("h1")
        root.addWidget(title)
        grid = QGridLayout()
        grid.setSpacing(16)
        root.addLayout(grid)

        proc = Card("Processing")
        form = QFormLayout()
        self.avatar_dev = QComboBox()
        for label, v in AVATAR_DEVICES:
            self.avatar_dev.addItem(label, v)
        self.avatar_dev.activated.connect(
            lambda i: self.ctl.change({"avatar.device": self.avatar_dev.itemData(i)})
        )
        self.voice_dev = QComboBox()
        for label, v in VOICE_DEVICES:
            self.voice_dev.addItem(label, v)
        self.voice_dev.activated.connect(
            lambda i: self.ctl.change({"audio.rvc_device": self.voice_dev.itemData(i)})
        )
        form.addRow("Character runs on", self.avatar_dev)
        form.addRow("Voice runs on", self.voice_dev)
        proc.body.addLayout(form)
        self.gpu_label = muted("")
        proc.body.addWidget(self.gpu_label)
        grid.addWidget(proc, 0, 0)

        voice = Card("Voice delay")
        self.delay = QComboBox()
        for label, b, c in VOICE_DELAY:
            self.delay.addItem(label, f"{b},{c}")
        self.delay.activated.connect(self._delay_picked)
        voice.body.addWidget(self.delay)
        voice.body.addWidget(muted(
            "A shorter delay needs a faster PC. If the voice crackles or the Studio says it is "
            "too slow, pick a smoother option."
        ))  # fmt: skip
        grid.addWidget(voice, 0, 1)

        look = Card("Video")
        self.ai_label = Toggle('Show an "AI-generated" tag on the video')
        self.ai_label.toggled.connect(lambda on: self.ctl.change({"output.ai_label": on}))
        look.body.addWidget(self.ai_label)
        look.body.addWidget(muted(
            "TikTok, YouTube, Instagram and Facebook ask you to label realistic AI people. "
            "Keep this on unless you label the stream another way."
        ))  # fmt: skip
        self.lip_sync = Toggle("Move the mouth with the voice (lip sync)")
        self.lip_sync.toggled.connect(
            lambda on: self.ctl.change({"avatar.lip_sync": "blend" if on else "off"})
        )
        look.body.addWidget(self.lip_sync)
        look.body.addWidget(muted("Helps when the voice is changed: the mouth follows it."))
        self.vcam_on = Toggle("Send the video to the virtual camera")
        self.vcam_on.toggled.connect(lambda on: self.ctl.change({"output.virtual_camera": on}))
        look.body.addWidget(self.vcam_on)
        grid.addWidget(look, 1, 0)

        files = Card("Files")
        data_dir = ctl.settings.data_dir
        files.body.addWidget(muted(f"Your characters, voices and settings are in:\n{data_dir}"))
        row = QHBoxLayout()
        open_data = QPushButton("Open data folder")
        open_data.clicked.connect(lambda: self._open(data_dir))
        open_logs = QPushButton("Open log files")
        open_logs.clicked.connect(lambda: self._open(self.ctl.settings.paths.logs))
        row.addWidget(open_data)
        row.addWidget(open_logs)
        row.addStretch(1)
        files.body.addLayout(row)
        files.body.addWidget(muted(
            "Logs help support find problems. They never contain your keys or passwords."
        ))  # fmt: skip
        grid.addWidget(files, 1, 1)

        about = Card("About")
        about.body.addWidget(QLabel(f"AI Presenter {app_version()}  ·  Qt {qVersion()}"))
        tp = muted(THIRD_PARTY)
        about.body.addWidget(tp)
        lg = muted(LGPL_NOTICE)
        lg.setOpenExternalLinks(True)
        about.body.addWidget(lg)
        root.addWidget(about)
        root.addStretch(1)

        ctl.settingsChanged.connect(lambda _p: self.refresh())
        self.refresh()
        self.gpu_label.setText(sysinfo.gpu_summary())

    def refresh(self) -> None:
        s = self.ctl.settings

        def select(box: QComboBox, value: Any) -> None:
            i = box.findData(value)
            box.setCurrentIndex(max(i, 0))

        select(self.avatar_dev, "cpu" if s.avatar.device == "cpu" else "cuda")
        select(self.voice_dev, s.audio.rvc_device)
        cur = f"{s.audio.rvc_block_ms},{s.audio.rvc_context_ms}"
        i = self.delay.findData(cur)
        if i < 0:
            self.delay.addItem(f"Custom ({s.audio.rvc_block_ms} ms blocks)", cur)
            i = self.delay.count() - 1
        self.delay.setCurrentIndex(i)
        for box, on in ((self.ai_label, s.output.ai_label),
                        (self.lip_sync, s.avatar.lip_sync != "off"),
                        (self.vcam_on, s.output.virtual_camera)):  # fmt: skip
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)

    def _delay_picked(self, i: int) -> None:
        b, c = (int(n) for n in self.delay.itemData(i).split(","))
        self.ctl.change({"audio.rvc_block_ms": b, "audio.rvc_context_ms": c})

    @staticmethod
    def _open(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
