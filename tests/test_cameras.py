"""Finding the user's camera (built-in laptop camera, USB webcams) and keeping the right one."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from app import sysinfo
from app.sysinfo import Camera, find_camera

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

LAPTOP = "Integrated Camera"
USB = "Logitech BRIO"


def test_found_by_name_after_the_order_changed() -> None:
    # chosen when only the laptop camera was there; then a USB webcam was plugged in first
    now = [Camera(0, USB), Camera(1, LAPTOP)]
    assert find_camera(now, LAPTOP, 0) == Camera(1, LAPTOP)


def test_by_position_when_the_name_is_unknown() -> None:
    cams = [Camera(0, LAPTOP), Camera(1, USB)]
    assert find_camera(cams, None, 1) == Camera(1, USB)
    assert find_camera(cams, "Unplugged cam", 1) == Camera(1, USB)


def test_first_camera_when_nothing_matches() -> None:
    assert find_camera([Camera(2, LAPTOP)], None, 0) == Camera(2, LAPTOP)
    assert find_camera([], LAPTOP, 0) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows privacy settings")
def test_blocked_camera_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    import winreg

    values = {"HKCU-NonPackaged": "Deny"}

    class Key:
        def __init__(self, name: str) -> None:
            self.name = name

        def __enter__(self) -> Key:
            if self.name not in values:
                raise OSError("no key")
            return self

        def __exit__(self, *a: object) -> None:
            return None

    def open_key(hive: Any, key: str) -> Key:
        where = "HKLM" if hive == winreg.HKEY_LOCAL_MACHINE else "HKCU"
        return Key(f"{where}-NonPackaged" if key.endswith("NonPackaged") else where)

    monkeypatch.setattr(winreg, "OpenKey", open_key)
    monkeypatch.setattr(winreg, "QueryValueEx", lambda k, _n: (values[k.name], 1))
    assert sysinfo.camera_blocked()
    values["HKCU-NonPackaged"] = "Allow"
    assert not sysinfo.camera_blocked()


def test_setup_page_follows_the_camera_when_another_is_plugged_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from app.controller import Controller
    from app.pages.setup import SetupPage
    from app.settings_store import SettingsStore

    app = QApplication.instance() or QApplication([])
    base = tmp_path / "default.yaml"
    base.write_text(yaml.safe_dump({"data_dir": str(tmp_path / "data")}))
    st = SettingsStore([base], tmp_path / "data" / "config.yaml")
    st.settings.paths.ensure()
    ctl = Controller(st)
    cams = [Camera(0, LAPTOP)]
    monkeypatch.setattr(sysinfo, "cameras", lambda: list(cams))
    monkeypatch.setattr(sysinfo, "camera_blocked", lambda: False)
    try:
        page = SetupPage(ctl)
        page._camera_picked(0)
        assert (ctl.settings.video.camera_index, ctl.settings.video.camera_name) == (0, LAPTOP)
        cams[:] = [Camera(0, USB), Camera(1, LAPTOP)]  # a webcam is plugged in
        page.refresh()
        app.processEvents()
        assert (ctl.settings.video.camera_index, ctl.settings.video.camera_name) == (1, LAPTOP)
        assert page.cam_pick.currentText() == LAPTOP
        monkeypatch.setattr(sysinfo, "camera_blocked", lambda: True)
        page.refresh()
        assert "Camera privacy settings" in page.cam_note.text()
    finally:
        ctl.shutdown()
