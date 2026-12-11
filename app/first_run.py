"""First-start guide: six short steps, then the Studio (Phase 9; docs/PACKAGING.md).

1 Welcome  2 Graphics card (this PC or a Runpod key)  3 AI files download  4 Camera + microphone
5 Virtual camera + virtual microphone  6 Done. Every step can be skipped and changed later on the
Setup and Settings screens. Shown once (a marker file in the data folder); Settings can show it
again.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
    QWizard,
    QWizardPage,
)

from app import jobs, sysinfo
from app.controller import Controller

log = logging.getLogger(__name__)

MARKER = "first_run_done"
VB_CABLE_URL = "https://vb-audio.com/Cable/"
LOCAL_MODELS = (
    "face_landmarker", "selfie_multiclass", "hand_landmarker", "pose_landmarker_full",
    "lp_appearance_feature_extractor", "lp_motion_extractor", "lp_warping_module",
    "lp_spade_generator", "lp_stitching_retargeting", "rvc_hubert_base", "rvc_rmvpe",
)  # fmt: skip
CLOUD_MODELS = ("face_landmarker", "selfie_multiclass", "rvc_hubert_base", "rvc_rmvpe")
"""On a cloud GPU the heavy video models run there; voice import + character checks stay here."""


def needed(data_dir: Path) -> bool:
    return not (data_dir / MARKER).exists()


def mark_done(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / MARKER).write_text("1")


def _text(t: str) -> QLabel:
    lab = QLabel(t)
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.TextFormat.RichText)
    lab.setOpenExternalLinks(True)
    return lab


class WelcomePage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Welcome to AI Presenter")
        lay = QVBoxLayout(self)
        lay.addWidget(_text(
            "AI Presenter turns your webcam and microphone into a live AI character with a "
            "changed voice, for OBS, TikTok Live, YouTube, Zoom and others.<br><br>"
            "This guide takes about 5 minutes. Every choice can be changed later on the "
            "<b>Setup</b> and <b>Settings</b> screens.<br><br>"
            "<i>Only use faces and voices that are yours, or that you have permission to use.</i>"
        ))  # fmt: skip
        lay.addStretch(1)


class GpuPage(QWizardPage):
    def __init__(self, ctl: Controller) -> None:
        super().__init__()
        self.ctl = ctl
        self.setTitle("Where should the AI run?")
        lay = QVBoxLayout(self)
        from common.system_info import query_gpus, recommend_mode

        try:
            mode, why = recommend_mode(query_gpus())
        except Exception:
            mode, why = "cloud", "No NVIDIA graphics card found."
        lay.addWidget(_text(f"Graphics card: <b>{sysinfo.gpu_summary()}</b>. {why}"))
        self.local = QRadioButton("On this PC's graphics card (free)")
        self.cloud = QRadioButton("On a rented cloud GPU (Runpod, about $0.70 an hour, "
                                  "billed to your own Runpod account)")  # fmt: skip
        grp = QButtonGroup(self)
        grp.addButton(self.local)
        grp.addButton(self.cloud)
        (self.local if mode == "local" else self.cloud).setChecked(True)
        lay.addWidget(self.local)
        lay.addWidget(self.cloud)
        self.key_box = QWidget()
        kl = QVBoxLayout(self.key_box)
        kl.setContentsMargins(24, 4, 0, 0)
        kl.addWidget(_text(
            '1. Make an account on <a href="https://www.runpod.io/">runpod.io</a> and add '
            'credit. 2. Open <a href="https://console.runpod.io/user/settings">Settings → '
            "API Keys</a>, create a key with <b>Read/Write</b> access and copy it. "
            "3. Paste it here (an <b>API key</b>, not an SSH key). You can also do this later "
            "in Settings."
        ))  # fmt: skip
        row = QHBoxLayout()
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("Paste your Runpod API key")
        self.test = QPushButton("Save and test")
        self.test.clicked.connect(self._save_and_test)
        row.addWidget(self.key, 1)
        row.addWidget(self.test)
        kl.addLayout(row)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        kl.addWidget(self.result)
        lay.addWidget(self.key_box)
        lay.addStretch(1)
        self.cloud.toggled.connect(self.key_box.setVisible)
        self.key_box.setVisible(self.cloud.isChecked())
        ctl.cloud.keyTested.connect(self._tested)

    def _save_and_test(self) -> None:
        from cloud.keys import set_runpod_key

        key = self.key.text().strip()
        self.key.clear()
        if not key:
            self.result.setText("Paste the key first.")
            return
        try:
            set_runpod_key(key)
        except Exception as e:
            self.result.setText(f"Could not save the key: {type(e).__name__}")
            return
        self.result.setText("Testing the key…")
        self.ctl.cloud.test_key()

    def _tested(self, ok: bool, msg: str) -> None:
        self.result.setText(("✔ " if ok else "✖ ") + msg)

    def validatePage(self) -> bool:
        self.ctl.change({"cloud.enabled": self.cloud.isChecked()})
        return True

    def models(self) -> tuple[str, ...]:
        return CLOUD_MODELS if self.cloud.isChecked() else LOCAL_MODELS


class _Progress(QObject):
    step = Signal(str, float)  # model name, 0..1 overall
    finished = Signal(str)  # "" = ok, else the problem


class ModelsPage(QWizardPage):
    def __init__(self, ctl: Controller, gpu: GpuPage) -> None:
        super().__init__()
        self.ctl, self.gpu = ctl, gpu
        self.setTitle("Getting the AI files")
        lay = QVBoxLayout(self)
        lay.addWidget(_text("AI Presenter needs a few model files (each one is checked after "
                            "download). This happens once."))  # fmt: skip
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        lay.addWidget(self.bar)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.retry = QPushButton("Try again")
        self.retry.clicked.connect(self._start)
        self.retry.setVisible(False)
        lay.addWidget(self.retry, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addStretch(1)
        self._done = False
        self._running = False
        self._sig = _Progress()
        self._sig.step.connect(self._step, Qt.ConnectionType.QueuedConnection)
        self._sig.finished.connect(self._finished, Qt.ConnectionType.QueuedConnection)

    def initializePage(self) -> None:
        if not self._done:
            self._start()

    def isComplete(self) -> bool:
        return self._done

    def _start(self) -> None:
        if self._running:
            return
        self._running = True
        self.retry.setVisible(False)
        names = self.gpu.models()
        models_dir = self.ctl.settings.paths.models

        def work() -> None:
            from engine.models import ensure_model

            try:
                for i, name in enumerate(names):

                    def prog(done: int, total: int | None, i: int = i, name: str = name) -> None:
                        part = done / total if total else 0.5
                        self._sig.step.emit(name, (i + min(part, 1.0)) / len(names))

                    self._sig.step.emit(name, i / len(names))
                    ensure_model(name, models_dir, timeout_s=600, on_progress=prog)
                self._sig.finished.emit("")
            except Exception as e:
                log.exception("model download failed")
                self._sig.finished.emit(str(e) or type(e).__name__)

        threading.Thread(target=work, name="first-run-models", daemon=True).start()

    def _step(self, name: str, frac: float) -> None:
        self.bar.setValue(int(frac * 1000))
        self.status.setText(f"Downloading {name.replace('_', ' ')}…")

    def _finished(self, problem: str) -> None:
        self._running = False
        if problem:
            self.status.setText(f"The download stopped: {problem}. Check the internet "
                                "connection and press Try again.")  # fmt: skip
            self.retry.setVisible(True)
            return
        self._done = True
        self.bar.setValue(1000)
        self.status.setText("✔ All AI files are ready.")
        self.completeChanged.emit()


class DevicesPage(QWizardPage):
    def __init__(self, ctl: Controller) -> None:
        super().__init__()
        self.ctl = ctl
        self.setTitle("Camera and microphone")
        lay = QVBoxLayout(self)
        lay.addWidget(_text("Pick the camera that films you and the microphone you speak into. "
                            "No camera or microphone right now? Pick later on the Setup screen "
                            "(you can also use a video or sound file there)."))  # fmt: skip
        form = QFormLayout()
        self.cam = QComboBox()
        self.mic = QComboBox()
        form.addRow("Camera", self.cam)
        form.addRow("Microphone", self.mic)
        lay.addLayout(form)
        self.blocked = _text("")
        self.blocked.setOpenExternalLinks(True)
        self.blocked.hide()
        lay.addWidget(self.blocked)
        lay.addStretch(1)

    def initializePage(self) -> None:
        self.cam.clear()
        self.mic.clear()
        try:
            cams = sysinfo.cameras()
            mics = sysinfo.microphones()
        except Exception:
            log.exception("listing devices failed")
            cams, mics = [], []
        for c in cams:
            self.cam.addItem(c.name, c.index)
        self._cam_blocked = sysinfo.camera_blocked()
        if self._cam_blocked:
            self.blocked.setText("Windows is blocking the camera for desktop apps. Open "
                                 f'<a href="{sysinfo.CAMERA_PRIVACY_URL}">Camera privacy settings'
                                 '</a>, turn on "Let desktop apps access your camera", then come '
                                 "back here.")  # fmt: skip
            self.blocked.show()
        self.cam.addItem("I'll pick later", None)
        self.mic.addItem("Windows default microphone", "")
        for m in mics:
            self.mic.addItem(m.name, m.name)
        self.mic.addItem("I'll pick later", None)

    def validatePage(self) -> bool:
        changes: dict[str, Any] = {}
        cam = self.cam.currentData()
        if cam is not None:
            changes.update({"video.camera_index": cam, "video.camera_name": self.cam.currentText(),
                            "video.source": "camera"})  # fmt: skip
        mic = self.mic.currentData()
        if mic is not None:
            changes.update({"audio.input_device": mic or None, "audio.source": "mic"})
        if changes:
            self.ctl.change(changes)
        return True


class OutputsPage(QWizardPage):
    def __init__(self, ctl: Controller) -> None:
        super().__init__()
        self.ctl = ctl
        self.setTitle("Let other apps see and hear the AI")
        lay = QVBoxLayout(self)
        lay.addWidget(_text("<b>Virtual camera</b>: OBS, Zoom and others pick "
                            "\"DirectShow Softcam\" as their camera."))  # fmt: skip
        row = QHBoxLayout()
        self.vcam_state = QLabel("")
        self.vcam_btn = QPushButton("Install virtual camera")
        self.vcam_btn.clicked.connect(self._install)
        row.addWidget(self.vcam_state, 1)
        row.addWidget(self.vcam_btn)
        lay.addLayout(row)
        lay.addSpacing(10)
        lay.addWidget(_text(
            "<b>Virtual microphone</b>: install the free "
            f'<a href="{VB_CABLE_URL}">VB-Audio Virtual Cable</a> (one-time, then restart the '
            'PC). Other apps then pick "CABLE Output" as their microphone.'
        ))  # fmt: skip
        self.cable_state = QLabel("")
        lay.addWidget(self.cable_state)
        lay.addStretch(1)

    def initializePage(self) -> None:
        self._refresh()

    def _refresh(self) -> None:
        s = self.ctl.settings
        self._vc: sysinfo.VirtualCamera | None
        try:
            self._vc = sysinfo.virtual_camera(s.output.softcam_dll, s.data_dir)
            cable = sysinfo.vb_cable_installed()
        except Exception:
            log.exception("checking outputs failed")
            self._vc, cable = None, False
        vc = self._vc
        if vc is not None and vc.registered:
            self.vcam_state.setText("✔ Installed")
            self.vcam_btn.setVisible(False)
        elif vc is None or vc.installer is None:
            self.vcam_state.setText("The virtual camera files are missing from this copy.")
            self.vcam_btn.setVisible(False)
        else:
            self.vcam_state.setText("Not installed yet (Windows asks for permission once).")
            self.vcam_btn.setVisible(True)
        self.cable_state.setText("✔ VB-Cable found" if cable else "VB-Cable not found yet.")

    def _install(self) -> None:
        vc = self._vc
        if vc is None:
            return
        self.vcam_btn.setEnabled(False)
        self.vcam_state.setText("Installing… answer the Windows permission window.")

        def done(_code: Any) -> None:
            self.vcam_btn.setEnabled(True)
            self._refresh()

        def failed(msg: str, _d: str) -> None:
            self.vcam_btn.setEnabled(True)
            self.vcam_state.setText(f"Not installed: {msg}")

        jobs.run(lambda: sysinfo.register_virtual_camera(vc), done, failed)


class DonePage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("All set")
        lay = QVBoxLayout(self)
        lay.addWidget(_text(
            "Next:<br>• <b>Characters</b>: add a clear, front-facing photo of your character."
            "<br>• <b>Voices</b>: import a voice, or train your own from recordings."
            "<br>• <b>Studio</b>: press <b>Go live</b>.<br><br>"
            "The user guide is in the Start menu (\"AI Presenter user guide\"). If something "
            "goes wrong, Settings → <b>Make a problem report</b> saves a report you can send."
        ))  # fmt: skip
        lay.addStretch(1)


class FirstRunWizard(QWizard):
    def __init__(self, ctl: Controller, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctl = ctl
        self.setWindowTitle("AI Presenter: getting started")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setMinimumSize(640, 460)
        self.gpu = GpuPage(ctl)
        self.models = ModelsPage(ctl, self.gpu)
        for page in (WelcomePage(), self.gpu, self.models, DevicesPage(ctl), OutputsPage(ctl),
                     DonePage()):  # fmt: skip
            self.addPage(page)
        self.setButtonText(QWizard.WizardButton.FinishButton, "Open the Studio")

    def done(self, result: int) -> None:
        mark_done(self.ctl.settings.data_dir)  # also when skipped: Settings can show it again
        super().done(result)
