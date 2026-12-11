"""Draw the app icon (app/assets/app.ico + app.png). Run: uv run python installer/make_icon.py"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter

OUT = Path(__file__).resolve().parents[1] / "app" / "assets"


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    g = QLinearGradient(0, 0, size, size)
    g.setColorAt(0, QColor("#4FC3F7"))
    g.setColorAt(1, QColor("#5B5BD6"))
    p.setBrush(g)
    p.setPen(Qt.PenStyle.NoPen)
    r = size * 0.22
    p.drawRoundedRect(QRectF(0, 0, size, size), r, r)
    p.setPen(QColor("white"))
    f = QFont("Segoe UI", 1, QFont.Weight.Bold)
    f.setPixelSize(int(size * 0.46))
    p.setFont(f)
    p.drawText(QRectF(0, -size * 0.02, size, size), Qt.AlignmentFlag.AlignCenter, "AI")
    p.setBrush(QColor("#FF5252"))
    p.setPen(Qt.PenStyle.NoPen)
    d = size * 0.17
    p.drawEllipse(QRectF(size * 0.74, size * 0.09, d, d))  # the "live" dot
    p.end()
    return img


def main() -> int:
    _app = QGuiApplication(sys.argv)
    OUT.mkdir(parents=True, exist_ok=True)
    big = draw(256)
    big.save(str(OUT / "app.png"))
    if not big.save(str(OUT / "app.ico")):
        print("ICO writer missing", file=sys.stderr)
        return 1
    print(OUT / "app.ico")
    return 0


if __name__ == "__main__":
    sys.exit(main())
