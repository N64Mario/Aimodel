"""One dark theme for the whole app (a studio tool: the picture is the bright thing on screen)."""

from __future__ import annotations

BG = "#17171a"
PANEL = "#202024"
RAISED = "#2a2a30"
LINE = "#34343c"
TEXT = "#ececf1"
MUTED = "#a0a0ab"
ACCENT = "#6d8cff"
LIVE = "#e5484d"
GOOD = "#3fb27f"
WARN = "#e8a33d"
BAD = "#e5484d"

STATE_COLOURS = {
    "running": GOOD,
    "starting": WARN,
    "stopping": WARN,
    "stopped": MUTED,
    "error": BAD,
    "off": MUTED,
}

QSS = f"""
* {{ font-family: "Segoe UI", "Inter", sans-serif; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QWidget#page, QStackedWidget {{ background: {BG}; }}
QWidget#nav {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
QPushButton#navButton {{
    text-align: left; padding: 10px 18px; border: none; border-radius: 8px;
    background: transparent; color: {MUTED}; font-size: 10.5pt;
}}
QPushButton#navButton:hover {{ background: {RAISED}; color: {TEXT}; }}
QPushButton#navButton:checked {{ background: {RAISED}; color: {TEXT}; font-weight: 600; }}
QLabel#appName {{ font-size: 12pt; font-weight: 700; padding: 14px 18px 10px 18px; }}
QLabel#h1 {{ font-size: 16pt; font-weight: 600; }}
QLabel#h2 {{ font-size: 11.5pt; font-weight: 600; }}
QLabel#muted, QLabel[muted="true"] {{ color: {MUTED}; }}
QLabel#warning {{ color: {WARN}; }}
QLabel#error {{ color: {BAD}; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}
QPushButton {{
    background: {RAISED}; border: 1px solid {LINE}; border-radius: 7px; padding: 6px 14px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:disabled {{ color: #6a6a74; border-color: {LINE}; }}
QPushButton#primary {{
    background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600;
}}
QPushButton#primary:hover {{ background: #7f9bff; }}
QPushButton#goLive {{
    background: {LIVE}; border: none; color: white; font-size: 12pt; font-weight: 700;
    padding: 10px 26px; border-radius: 9px;
}}
QPushButton#goLive:hover {{ background: #ef5d62; }}
QPushButton#goLive[live="true"] {{ background: {RAISED}; border: 1px solid {LIVE}; color: {LIVE}; }}
QPushButton#danger:hover {{ border-color: {BAD}; color: {BAD}; }}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 5px 8px;
    selection-background-color: {ACCENT};
}}
QComboBox:hover, QLineEdit:focus, QSpinBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {LINE}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border-radius: 4px; border: 1px solid {MUTED}; background: {RAISED};
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QRadioButton {{ spacing: 8px; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; background: {TEXT};
}}
QListWidget {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; padding: 6px; }}
QListWidget::item {{ border-radius: 8px; padding: 6px; }}
QListWidget::item:selected {{ background: {RAISED}; border: 1px solid {ACCENT}; }}
QListWidget::item:hover {{ background: {RAISED}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ border: none; background: {BG}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QStatusBar {{ background: {PANEL}; border-top: 1px solid {LINE}; color: {MUTED}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px; }}
QProgressBar {{
    background: {RAISED}; border: none; border-radius: 4px; height: 8px; text-align: center;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QPlainTextEdit {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px;
    font-family: Consolas, monospace; font-size: 9pt; }}
"""
