"""Main window + entry point (``aip app`` or ``python -m app``)."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app import theme
from app.controller import Controller
from app.pages.characters import CharactersPage
from app.pages.settings import SettingsPage
from app.pages.setup import SetupPage
from app.pages.studio import StudioPage
from app.pages.voices import VoicesPage
from app.settings_store import SettingsStore

log = logging.getLogger(__name__)
APP_NAME = "AI Presenter"


class MainWindow(QMainWindow):
    def __init__(self, ctl: Controller) -> None:
        super().__init__()
        self.ctl = ctl
        self.setWindowTitle(APP_NAME)
        self.resize(1360, 820)
        self.setMinimumSize(1000, 640)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        nav = QWidget()
        nav.setObjectName("nav")
        nav.setFixedWidth(190)
        nav_lay = QVBoxLayout(nav)
        nav_lay.setContentsMargins(8, 4, 8, 12)
        nav_lay.setSpacing(4)
        name = QLabel(APP_NAME)
        name.setObjectName("appName")
        nav_lay.addWidget(name)
        self.stack = QStackedWidget()
        self.pages: dict[str, QWidget] = {
            "Studio": StudioPage(ctl),
            "Characters": CharactersPage(ctl),
            "Voices": VoicesPage(ctl),
            "Setup": SetupPage(ctl),
            "Settings": SettingsPage(ctl),
        }
        self.nav_group = QButtonGroup(self)
        for i, (title, page) in enumerate(self.pages.items()):
            b = QPushButton(title)
            b.setObjectName("navButton")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.nav_group.addButton(b, i)
            nav_lay.addWidget(b)
            self.stack.addWidget(page)
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, lambda i=i: self.show_page(i))
        self.nav_group.idClicked.connect(self.show_page)
        nav_lay.addStretch(1)
        self.live_badge = QLabel("● LIVE")
        self.live_badge.setStyleSheet(f"color: {theme.LIVE}; font-weight: 700; padding: 8px 18px;")
        self.live_badge.hide()
        nav_lay.addWidget(self.live_badge)
        lay.addWidget(nav)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.show_page(0)

        ctl.message.connect(self.show_message)
        ctl.problemReport.connect(lambda path, what: self.show_problem(Path(path), what))
        ctl.liveChanged.connect(self.live_badge.setVisible)
        if ctl.store.problem:
            QTimer.singleShot(0, lambda: self.show_message("warning", ctl.store.problem or ""))

    def show_page(self, i: int) -> None:
        self.stack.setCurrentIndex(i)
        btn = self.nav_group.button(i)
        if btn is not None:
            btn.setChecked(True)
        page = self.stack.currentWidget()
        refresh = getattr(page, "refresh", None)
        if callable(refresh) and not isinstance(page, StudioPage):
            refresh()

    def show_message(self, level: str, text: str) -> None:
        colour = {"error": theme.BAD, "warning": theme.WARN}.get(level, theme.MUTED)
        self.statusBar().setStyleSheet(f"color: {colour};")
        self.statusBar().showMessage(text, 0 if level == "error" else 8000)
        if level == "error":
            log.warning("shown to user: %s", text)

    def show_problem(self, report: Path, what: str, title: str = "Something went wrong") -> None:
        """Tell the user a problem report was saved, and how to send it."""
        from PySide6.QtWidgets import QApplication as _App

        from app import crash

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(title)
        box.setText(
            f"{what}\n\nA problem report was saved. It has no keys, voices or faces in it. "
            "Please send it to support (WhatsApp or email) so we can fix this."
        )
        open_btn = box.addButton("Open report folder", QMessageBox.ButtonRole.ActionRole)
        copy_btn = box.addButton("Copy for WhatsApp/email", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is open_btn:
            crash.open_folder(report)
        elif box.clickedButton() is copy_btn:
            _App.clipboard().setText(crash.short_text(report))
            self.show_message("info", "Copied. Paste it into WhatsApp or an email.")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.ctl.training.busy:
            ok = QMessageBox.question(
                self, "Quit",
                "A new voice is still being trained on a cloud GPU. Quitting stops the training "
                "and the GPU (what was paid so far is not refunded). Quit anyway?",
            )  # fmt: skip
            if ok != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if self.ctl.live:
            text = "You are live. Stop and quit?"
            if self.ctl.cloud.active:
                text = "You are live on a cloud GPU. Stop it and quit?"
            ok = QMessageBox.question(self, "Quit", text)
            if ok != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self.ctl.stop_live()
        event.accept()


def run(argv: Sequence[str] | None = None) -> int:
    from common.log import setup_logging

    store = SettingsStore.default()
    store.settings.paths.ensure()
    setup_logging(store.settings.logging, store.settings.paths.logs, "app")
    log.info("starting %s", APP_NAME)
    from app import crash

    data_dir = store.settings.data_dir
    hard_crash = crash.previous_crash(data_dir)
    earlier: Path | None = None
    if hard_crash:
        earlier = crash.save_report(data_dir, "The app closed suddenly last time", hard_crash)
    window: list[MainWindow] = []
    crash.install(
        data_dir,
        lambda report, what: window[0].show_problem(report, what) if window else None,
    )
    QApplication.setApplicationName(APP_NAME)
    app = QApplication.instance() or QApplication(list(argv or sys.argv))
    assert isinstance(app, QApplication)
    app.setStyleSheet(theme.QSS)
    icon = Path(__file__).resolve().parent / "assets" / "app.png"
    if icon.exists():
        from PySide6.QtGui import QIcon

        app.setWindowIcon(QIcon(str(icon)))
    ctl = Controller(store)
    win = MainWindow(ctl)
    window.append(win)
    win.show()
    if earlier is not None:
        win.show_problem(earlier, "AI Presenter closed suddenly last time.", "Last time")
    from app import first_run

    if first_run.needed(data_dir) and not os.environ.get("AIP_SKIP_FIRST_RUN"):
        first_run.FirstRunWizard(ctl, win).exec()
    ctl.cloud.cleanup_async()  # a cloud GPU left running by a crash is stopped now
    try:
        code = app.exec()
    finally:
        ctl.shutdown()
    crash.uninstall()
    log.info("%s closed", APP_NAME)
    return code
