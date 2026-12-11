"""First-start guide (Phase 9): builds, downloads with progress, saves the choices."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def qapp() -> Any:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _ctl(tmp_path: Path) -> Any:
    from app.controller import Controller
    from app.settings_store import SettingsStore

    base = tmp_path / "default.yaml"
    base.write_text(yaml.safe_dump({"data_dir": str(tmp_path / "data")}))
    st = SettingsStore([base], tmp_path / "data" / "config.yaml")
    st.settings.paths.ensure()
    return Controller(st)


def _pump(qapp: Any, cond: Any, timeout: float = 10) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_guide_runs_once_and_saves_choices(
    tmp_path: Path, qapp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import first_run, sysinfo

    calls: list[str] = []
    fail = {"once": True}

    def fake_ensure(name: str, models_dir: Path, **kw: Any) -> Path:
        if name == "rvc_rmvpe" and fail["once"]:
            fail["once"] = False
            raise OSError("network down")
        kw["on_progress"](50, 100)
        calls.append(name)
        return models_dir / name

    monkeypatch.setattr("engine.models.ensure_model", fake_ensure)
    monkeypatch.setattr(sysinfo, "cameras", lambda: [sysinfo.Camera(0, "Webcam")])
    monkeypatch.setattr(sysinfo, "microphones",
                        lambda: [sysinfo.SoundDevice(1, "Headset mic", True, False)])  # fmt: skip
    ctl = _ctl(tmp_path)
    data = ctl.settings.data_dir
    try:
        assert first_run.needed(data)
        w = first_run.FirstRunWizard(ctl)
        w.show()
        w.gpu.cloud.setChecked(True)  # cloud: only the small files are needed here
        w.next()  # welcome -> gpu
        w.next()  # gpu -> models (download starts)
        assert ctl.settings.cloud.enabled
        models = w.models
        assert _pump(qapp, lambda: models.retry.isVisible())  # first try fails...
        assert "network down" in models.status.text() and not models.isComplete()
        models.retry.click()  # ...and Try again finishes it
        assert _pump(qapp, models.isComplete)
        assert calls[-len(first_run.CLOUD_MODELS) :] == list(first_run.CLOUD_MODELS)
        w.next()  # -> devices
        devices = w.currentPage()
        devices.cam.setCurrentIndex(0)
        devices.mic.setCurrentIndex(1)
        w.next()  # -> outputs
        assert ctl.settings.video.camera_index == 0
        assert ctl.settings.video.camera_name == "Webcam"
        assert ctl.settings.audio.input_device == "Headset mic"
        w.next()  # -> done
        w.accept()
        assert not first_run.needed(data)
    finally:
        ctl.shutdown()


def test_local_mode_downloads_the_video_models_too() -> None:
    from app import first_run

    assert set(first_run.CLOUD_MODELS) < set(first_run.LOCAL_MODELS)
    assert "lp_spade_generator" in first_run.LOCAL_MODELS


def test_model_download_reports_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import io

    from engine import models

    payload = b"x" * (3 << 20)
    spec = models.MODELS["face_landmarker"]
    monkeypatch.setitem(models.MODELS, "face_landmarker", type(spec)(
        spec.name, spec.filename, "http://example.invalid/m",
        hashlib.sha256(payload).hexdigest(), spec.license,
    ))  # fmt: skip

    class Resp(io.BytesIO):
        headers: ClassVar[dict[str, str]] = {"Content-Length": str(len(payload))}

        def __enter__(self) -> Resp:
            return self

        def __exit__(self, *a: object) -> None:
            return None

    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: Resp(payload))
    seen: list[tuple[int, int | None]] = []
    path = models.ensure_model("face_landmarker", tmp_path,
                               on_progress=lambda d, t: seen.append((d, t)))  # fmt: skip
    assert path.read_bytes() == payload
    assert seen[-1] == (len(payload), len(payload)) and len(seen) == 3
