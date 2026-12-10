"""Small reusable widgets: preview, mic meter, status chip, labelled slider, card."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app import theme
from engine.service.shm import SharedFrame


class Card(QFrame):
    def __init__(self, title: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(16, 14, 16, 16)
        self.body.setSpacing(10)
        if title:
            h = QLabel(title)
            h.setObjectName("h2")
            self.body.addWidget(h)


def muted(text: str, wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("muted")
    lab.setWordWrap(wrap)
    return lab


class PreviewView(QWidget):
    """Shows the newest frame from the video engine (polled from shared memory ~60x/s).

    Never queues: if the GUI is slower than the engine, frames are skipped, not delayed.
    """

    def __init__(self, frame: SharedFrame, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.frame = frame
        self._img: QImage | None = None
        self._buf: np.ndarray[Any, np.dtype[np.uint8]] | None = None
        self.message = "Press Go live to start"
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

    def clear(self, message: str) -> None:
        self._img = None
        self.message = message
        self.update()

    def set_message(self, message: str) -> None:
        self.message = message
        if self._img is None:
            self.update()

    def _poll(self) -> None:
        if not self.isVisible():
            return
        got = self.frame.read()
        if got is None:
            return
        bgr, _t = got
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        self._buf = rgb  # keep the memory alive while the QImage uses it
        h, w = rgb.shape[:2]
        self._img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0e0e10"))
        if self._img is None:
            p.setPen(QColor(theme.MUTED))
            f = QFont(self.font())
            f.setPointSizeF(11.0)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            p.end()
            return
        iw, ih = self._img.width(), self._img.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = iw * scale, ih * scale
        target = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(target, self._img)
        p.end()


class LevelMeter(QWidget):
    """Mic level bar, -60..0 dBFS; dims when the noise gate is closed."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.db = -90.0
        self.gate_open = False
        self.threshold_db: float | None = None
        self.setFixedHeight(10)
        self.setMinimumWidth(120)

    def set_level(self, db: float, gate_open: bool) -> None:
        # fast attack, slow release so it is readable
        self.db = db if db > self.db else max(db, self.db - 3.0)
        self.gate_open = gate_open
        self.update()

    def reset(self) -> None:
        self.db, self.gate_open = -90.0, False
        self.update()

    @staticmethod
    def _x(db: float, width: int) -> float:
        return max(0.0, min(1.0, (db + 60.0) / 60.0)) * width

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.LINE))
        p.drawRoundedRect(r, 4, 4)
        w = self._x(self.db, self.width())
        colour = theme.GOOD if self.gate_open else theme.MUTED
        if self.db > -3:
            colour = theme.BAD
        p.setBrush(QColor(colour))
        p.drawRoundedRect(QRectF(0, 0, w, self.height()), 4, 4)
        if self.threshold_db is not None:
            x = self._x(self.threshold_db, self.width())
            p.setPen(QPen(QColor(theme.TEXT), 2))
            p.drawLine(int(x), 0, int(x), self.height())
        p.end()


class StatusChip(QWidget):
    """A coloured dot + a short label, e.g. "● Virtual camera: on"."""

    def __init__(self, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.label = label
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 12, 4)
        lay.setSpacing(6)
        self.dot = QLabel("●")
        self.text = QLabel(label)
        lay.addWidget(self.dot)
        lay.addWidget(self.text)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(f"StatusChip {{ background: {theme.RAISED}; border-radius: 12px; }}")
        self.set("off", "off")

    def set(self, state: str, text: str, tooltip: str = "") -> None:
        colour = theme.STATE_COLOURS.get(state, theme.MUTED)
        self.dot.setStyleSheet(f"color: {colour};")
        self.text.setText(f"{self.label}: {text}")
        self.setToolTip(tooltip)


class LabeledSlider(QWidget):
    """Slider with a name on the left and the value (with unit) on the right.

    ``valueChanged`` fires while dragging; ``committed`` once on release (or per arrow key).
    """

    valueChanged = Signal(float)
    committed = Signal(float)

    def __init__(
        self,
        name: str,
        lo: float,
        hi: float,
        step: float,
        value: float,
        fmt: str = "{:.2f}",
        tooltip: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.lo, self.step, self.fmt = lo, step, fmt
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.name = QLabel(name)
        self.name.setMinimumWidth(130)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, round((hi - lo) / step))
        self.value_label = QLabel()
        self.value_label.setMinimumWidth(64)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.name)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.value_label)
        if tooltip:
            self.setToolTip(tooltip)
        self.set_value(value)
        self.slider.valueChanged.connect(self._changed)
        self.slider.sliderReleased.connect(lambda: self.committed.emit(self.value()))
        self.slider.actionTriggered.connect(self._action)

    def value(self) -> float:
        return round(self.lo + self.slider.value() * self.step, 6)

    def set_value(self, v: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round((v - self.lo) / self.step))
        self.slider.blockSignals(False)
        self.value_label.setText(self.fmt.format(self.value()))

    def _changed(self, _: int) -> None:
        self.value_label.setText(self.fmt.format(self.value()))
        self.valueChanged.emit(self.value())

    def _action(self, action: int) -> None:
        # keyboard / page clicks have no "release": commit right after the move
        if not self.slider.isSliderDown():
            QTimer.singleShot(0, lambda: self.committed.emit(self.value()))


class Toggle(QCheckBox):
    """On/off switch: a pill with a sliding knob, then the label."""

    _W, _H = 36, 20

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(self._H + 4)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        return QSize(self._W + 10 + fm.horizontalAdvance(self.text()) + 4, self._H + 4)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = (self.height() - self._H) / 2
        on, enabled = self.isChecked(), self.isEnabled()
        track = QColor(theme.ACCENT if on else theme.LINE)
        if not enabled:
            track.setAlpha(90)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(0, y, self._W, self._H), self._H / 2, self._H / 2)
        knob = QColor("#ffffff" if enabled else "#8a8a94")
        p.setBrush(knob)
        d = self._H - 6
        x = self._W - d - 3 if on else 3
        p.drawEllipse(QRectF(x, y + 3, d, d))
        p.setPen(QColor(theme.TEXT if enabled else theme.MUTED))
        text_rect = self.rect().adjusted(self._W + 10, 0, 0, 0)
        p.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                   self.text())  # fmt: skip
        p.end()
