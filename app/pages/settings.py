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
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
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
        guide = QPushButton("Getting-started guide")
        guide.clicked.connect(self._guide)
        row.addWidget(guide)
        report = QPushButton("Make a problem report")
        report.clicked.connect(self._make_report)
        row.addWidget(open_data)
        row.addWidget(open_logs)
        row.addWidget(report)
        row.addStretch(1)
        files.body.addLayout(row)
        files.body.addWidget(muted(
            "Logs help support find problems. They never contain your keys or passwords."
        ))  # fmt: skip
        grid.addWidget(files, 1, 1)

        grid.addWidget(self._cloud_card(), 2, 0, 1, 2)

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
        self._show_key()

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
        self.max_minutes.setValue(s.cloud.max_session_minutes)
        self._show_storage()
        if self.gpu.count() == 0:
            self.gpu.addItem(s.cloud.gpu or 'Press "Check prices"', s.cloud.gpu)
        for box, on in ((self.ai_label, s.output.ai_label),
                        (self.lip_sync, s.avatar.lip_sync != "off"),
                        (self.vcam_on, s.output.virtual_camera)):  # fmt: skip
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)

    # --- cloud --------------------------------------------------------------------------------

    def _cloud_card(self) -> Card:
        card = Card("Cloud GPU (Runpod)")
        card.body.addWidget(muted(
            "No strong graphics card? Rent one by the minute with your own Runpod account: "
            "pick \"Cloud GPU\" in the Studio, or train a voice on the Voices page. You pay "
            "Runpod directly (about $0.70 an hour for an RTX 4090). The app always stops the "
            "GPU when you press Stop or close the app, and by itself at the time limit below."
        ))  # fmt: skip
        steps = QLabel(
            "<b>First time?</b> 1. Make an account on "
            '<a href="https://www.runpod.io/">runpod.io</a> and add credit ($10 is plenty to '
            "start). 2. Open "
            '<a href="https://console.runpod.io/user/settings">Settings → API Keys</a>, press '
            "Create API Key, give it <b>Read/Write</b> access, and copy it. 3. Paste it below "
            "and press Save key, then Test key. (It is an <b>API key</b>, not an SSH key.)"
        )
        steps.setWordWrap(True)
        steps.setOpenExternalLinks(True)
        card.body.addWidget(steps)
        self.key_state = QLabel("")
        card.body.addWidget(self.key_state)
        row = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("Paste your Runpod API key here")
        save = QPushButton("Save key")
        save.clicked.connect(self._save_key)
        self.test_btn = QPushButton("Test key")
        self.test_btn.clicked.connect(self._test_key)
        remove = QPushButton("Remove key")
        remove.clicked.connect(self._remove_key)
        row.addWidget(self.key_edit, 1)
        row.addWidget(save)
        row.addWidget(self.test_btn)
        row.addWidget(remove)
        card.body.addLayout(row)
        self.key_result = QLabel("")
        self.key_result.setWordWrap(True)
        card.body.addWidget(self.key_result)
        card.body.addWidget(muted(
            "The key stays on this PC in the Windows credential store, never in files or logs. "
            "Each person uses their own key and pays for their own use."
        ))  # fmt: skip
        self.ctl.cloud.keyTested.connect(self._key_tested)
        form = QFormLayout()
        gpu_row = QHBoxLayout()
        self.gpu = QComboBox()
        self.gpu.activated.connect(lambda i: self.ctl.change({"cloud.gpu": self.gpu.itemData(i)}))
        self.check_prices = QPushButton("Check prices")
        self.check_prices.clicked.connect(self._load_plans)
        gpu_row.addWidget(self.gpu, 1)
        gpu_row.addWidget(self.check_prices)
        form.addRow("Graphics card", gpu_row)
        self.max_minutes = QSpinBox()
        self.max_minutes.setRange(10, 240)
        self.max_minutes.setSingleStep(5)
        self.max_minutes.setSuffix(" min")
        self.max_minutes.setMaximumWidth(120)
        self.max_minutes.editingFinished.connect(
            lambda: self.ctl.change({"cloud.max_session_minutes": self.max_minutes.value()})
        )
        form.addRow("Stop by itself after", self.max_minutes)
        card.body.addLayout(form)
        self.plans_note = muted("")
        card.body.addWidget(self.plans_note)
        self.ctl.cloud.plansReady.connect(self._plans_ready)
        # storage: keeps the AI installed on Runpod so later starts take a minute or two
        from cloud import storage

        card.body.addWidget(QLabel("<b>Fast starts</b>"))
        card.body.addWidget(muted(
            "Without storage, every start downloads the AI to the rented GPU (15 to 25 minutes, "
            "and you pay for that time). With storage, the AI stays installed on Runpod: the "
            "first start sets it up, later starts take about 1 or 2 minutes. Storage costs about "
            f"${storage.monthly_cost():.2f} a month on your Runpod account, used or not."
        ))  # fmt: skip
        srow = QHBoxLayout()
        self.storage_state = QLabel("")
        self.storage_state.setWordWrap(True)
        self.storage_btn = QPushButton("")
        self.storage_btn.clicked.connect(self._storage_clicked)
        srow.addWidget(self.storage_state, 1)
        srow.addWidget(self.storage_btn)
        card.body.addLayout(srow)
        self.ctl.cloud.storageDone.connect(self._storage_done)
        return card

    def _show_storage(self, busy: str = "") -> None:
        c = self.ctl.settings.cloud
        on = bool(c.storage_volume_id)
        self.storage_state.setText(
            busy or (f"Storage is on ({c.storage_data_center})." if on else "Storage is off.")
        )
        self.storage_btn.setText("Remove storage" if on else "Set up storage")
        self.storage_btn.setEnabled(not busy)

    def _storage_clicked(self) -> None:
        c = self.ctl.settings.cloud
        if c.storage_volume_id:
            ok = QMessageBox.question(
                self, "Remove storage",
                "Delete the storage on Runpod? The AI installed there is deleted (it can be set "
                "up again later), and starts go back to 15 to 25 minutes.",
            )  # fmt: skip
            if ok != QMessageBox.StandardButton.Yes:
                return
            self._show_storage("Removing…")
            self.ctl.cloud.remove_storage(c.storage_volume_id)
        else:
            self._show_storage("Setting up…")
            self.ctl.cloud.set_up_storage()

    def _storage_done(self, volume_id: str, data_center: str, error: str) -> None:
        if not error:
            self.ctl.change({"cloud.storage_volume_id": volume_id or None,
                             "cloud.storage_data_center": data_center or None})  # fmt: skip
            self.ctl.message.emit("info", "Storage is ready: the next start sets it up."
                                  if volume_id else "Storage removed.")  # fmt: skip
        else:
            self.ctl.message.emit("error", f"Storage: {error}")
        self._show_storage()

    def _save_key(self) -> None:
        from cloud.keys import set_runpod_key

        key = self.key_edit.text().strip()
        self.key_edit.clear()
        if not key:
            self.ctl.message.emit("warning", "Paste the key in the box first.")
            return
        try:
            set_runpod_key(key)
        except Exception as e:
            self.ctl.message.emit("error", f"Could not save the key: {type(e).__name__}")
            return
        self.ctl.message.emit("info", "Runpod key saved.")
        self._show_key()
        self._test_key()
        self._load_plans()

    def _remove_key(self) -> None:
        from cloud.keys import delete_runpod_key

        delete_runpod_key()
        self._show_key()
        self.ctl.message.emit("info", "Runpod key removed from this PC.")

    def _guide(self) -> None:
        from app.first_run import FirstRunWizard

        FirstRunWizard(self.ctl, self.window()).exec()

    def _make_report(self) -> None:
        from pathlib import Path as _P

        report = _P(self.ctl.make_report())
        win = self.window()
        if hasattr(win, "show_problem"):
            win.show_problem(report, "You made a problem report.", "Problem report")

    def _test_key(self) -> None:
        self.key_result.setText("Testing the key…")
        self.test_btn.setEnabled(False)
        self.ctl.cloud.test_key()

    def _key_tested(self, ok: bool, msg: str) -> None:
        self.test_btn.setEnabled(True)
        self.key_result.setText(("✔ " if ok else "✖ ") + msg)

    def _show_key(self) -> None:
        from cloud.keys import get_runpod_key, masked

        key = get_runpod_key()
        self.key_state.setText(f"Runpod key: {masked(key)}")
        self.check_prices.setEnabled(bool(key))
        self.test_btn.setEnabled(bool(key))
        if not key:
            self.key_result.setText("")

    def _load_plans(self) -> None:
        self.plans_note.setText("Checking prices…")
        self.check_prices.setEnabled(False)
        self.ctl.cloud.load_plans()

    def _plans_ready(self, plans: list[Any], error: str) -> None:
        self.check_prices.setEnabled(True)
        if error:
            self.plans_note.setText(error)
            return
        cur = self.ctl.settings.cloud.gpu
        self.gpu.clear()
        for pl in plans:
            state = "" if pl.available else "  ·  sold out now"
            self.gpu.addItem(f"{pl.name}  ·  {pl.vram_gb} GB  ·  ${pl.price_hr:.2f}/hour{state}",
                             pl.id)  # fmt: skip
        i = self.gpu.findData(cur)
        self.gpu.setCurrentIndex(max(i, 0))
        if plans and (cur is None or i < 0):
            self.ctl.change({"cloud.gpu": self.gpu.itemData(max(i, 0))})
        self.plans_note.setText(
            "Prices from Runpod just now. If your card is sold out, the next one is used."
            if plans else "Runpod has none of the suitable cards right now. Try later."
        )  # fmt: skip

    def _delay_picked(self, i: int) -> None:
        b, c = (int(n) for n in self.delay.itemData(i).split(","))
        self.ctl.change({"audio.rvc_block_ms": b, "audio.rvc_context_ms": c})

    @staticmethod
    def _open(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
