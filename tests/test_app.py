"""Desktop app (Phase 5): settings store, libraries, controller rules, screens, engine process."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from app import library
from app.settings_store import SettingsStore, diff

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _store(tmp_path: Path, base: dict[str, Any] | None = None) -> SettingsStore:
    base_file = tmp_path / "default.yaml"
    base_file.write_text(yaml.safe_dump({"data_dir": str(tmp_path / "data"), **(base or {})}))
    return SettingsStore([base_file], tmp_path / "data" / "config.yaml")


# --- settings -------------------------------------------------------------------------------


def test_diff_keeps_only_changed_leaves() -> None:
    base = {"a": 1, "b": {"c": 2, "d": 3}, "e": None}
    assert diff({"a": 1, "b": {"c": 2, "d": 4}, "e": None}, base) == {"b": {"d": 4}}
    assert diff(base, base) == {}


def test_settings_store_saves_only_changes_and_reloads(tmp_path: Path) -> None:
    st = _store(tmp_path)
    st.update({"audio.pitch_shift": 4.0, "video.output_width": 720, "video.output_height": 1280})
    st.save()
    saved = yaml.safe_load(st.user_file.read_text(encoding="utf-8"))
    assert saved == {
        "audio": {"pitch_shift": 4.0},
        "video": {"output_width": 720, "output_height": 1280},
    }
    again = _store(tmp_path)
    assert again.settings.audio.pitch_shift == 4.0
    assert again.settings.video.output_height == 1280
    assert again.problem is None


def test_settings_store_rejects_bad_values_all_or_nothing(tmp_path: Path) -> None:
    st = _store(tmp_path)
    with pytest.raises(ValueError, match="pitch_shift"):
        st.update({"audio.gate_open_db": -40.0, "audio.pitch_shift": 99})
    assert st.settings.audio.gate_open_db == -50.0  # first change rolled back too
    assert st.changes() == {}


def test_linked_settings_change_together_in_any_order(tmp_path: Path) -> None:
    st = _store(tmp_path)
    st.update({"audio.source": "file", "audio.file_path": str(tmp_path / "a.wav")})
    assert st.settings.audio.source == "file"
    with pytest.raises(ValueError, match="file_path is required"):
        st.update({"video.source": "file"})  # no video file yet
    with pytest.raises(ValueError, match="unknown setting"):
        st.update({"audio.nope": 1})


def test_settings_store_survives_a_broken_file(tmp_path: Path) -> None:
    user = tmp_path / "data" / "config.yaml"
    user.parent.mkdir(parents=True)
    user.write_text("audio:\n  pitch_shift: 500\n", encoding="utf-8")
    st = _store(tmp_path)
    assert st.problem and "reset" in st.problem
    assert st.settings.audio.pitch_shift == 0.0
    assert user.with_suffix(".broken.yaml").exists() and not user.exists()


# --- libraries ------------------------------------------------------------------------------


def test_library_add_list_and_remove_pictures(tmp_path: Path) -> None:
    src = tmp_path / "My Photo!.PNG"
    src.write_bytes(b"x")
    folder = tmp_path / "characters"
    a = library.add_image(folder, src)
    b = library.add_image(folder, src)
    assert a.name == "My Photo.png" and b.name == "My Photo (2).png"
    assert set(library.characters(folder)) == {a, b}
    library.save_check(a, [{"code": "x", "message": "m", "blocking": False}])
    assert library.load_check(a) == [{"code": "x", "message": "m", "blocking": False}]
    library.remove_file(folder, a)
    assert not a.exists() and not a.with_suffix(".check.json").exists()
    with pytest.raises(ValueError):
        library.remove_file(folder, src)  # outside the library: refused
    with pytest.raises(ValueError):
        library.add_image(folder, tmp_path / "notes.txt")


def test_library_voices_prefer_the_imported_onnx(tmp_path: Path) -> None:
    v = tmp_path / "voices"
    v.mkdir()
    for f in ("owner.pth", "owner.onnx", "owner.index", "other.pth"):
        (v / f).write_bytes(b"x")
    (v / "owner.json").write_text(json.dumps({"name": "Owner"}))
    got = library.voices(v)
    assert [(e.name, e.kind, e.has_index) for e in got] == [
        ("other", "pth", False),
        ("Owner", "onnx", True),
    ]
    library.remove_voice(v, got[1])
    assert sorted(p.name for p in v.iterdir()) == ["other.pth"]


def test_find_index_for_a_pth(tmp_path: Path) -> None:
    pth = tmp_path / "Singer.pth"
    pth.write_bytes(b"x")
    assert library.find_index_for(pth) is None
    (tmp_path / "added_IVF256_Flat_nprobe_1_Singer_v2.index").write_bytes(b"x")
    assert library.find_index_for(pth) is not None


# --- controller rules -----------------------------------------------------------------------


def test_which_changes_restart_which_engine() -> None:
    from app.controller import affected

    assert affected(["audio.pitch_shift"]) == (
        False,
        False,
        {"audio.pitch_shift": ("voice", "pitch_shift")},
    )
    assert affected(["audio.voice_model"])[:2] == (False, True)
    assert affected(["avatar.character_image"])[:2] == (True, False)
    assert affected(["output.ai_label", "audio.input_device"])[:2] == (True, True)


# --- screens (Qt, no window shown) -------------------------------------------------------------


@pytest.fixture
def qapp() -> Any:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_all_screens_build_and_switch(tmp_path: Path, qapp: Any) -> None:
    from app.controller import Controller
    from app.main import MainWindow

    st = _store(tmp_path)
    st.settings.paths.ensure()
    ctl = Controller(st)
    try:
        win = MainWindow(ctl)
        for i in range(len(win.pages)):
            win.show_page(i)
            qapp.processEvents()
        studio = win.pages["Studio"]
        assert studio.character.count() == 1  # "No character" only
        assert studio.voice.count() == 1
        # a setting changed on one screen shows up on the others
        ctl.change({"audio.pitch_shift": 3.0})
        assert win.pages["Voices"].pitch.value() == 3.0
        assert yaml.safe_load(st.user_file.read_text())["audio"]["pitch_shift"] == 3.0
        # a bad value is refused with a message, not saved
        msgs: list[tuple[str, str]] = []
        ctl.message.connect(lambda lvl, text: msgs.append((lvl, text)))
        assert not ctl.change({"video.fps": 500})
        assert msgs and msgs[0][0] == "error"
        win.close()
    finally:
        ctl.shutdown()


def _make_video(path: Path, frames: int = 60) -> None:
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (320, 240))
    for i in range(frames):
        img = np.zeros((240, 320, 3), np.uint8)
        cv2.circle(img, (40 + i * 4, 120), 20, (0, 255, 0), -1)
        w.write(img)
    w.release()


def _wait(qapp: Any, cond: Any, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.mark.slow
def test_video_engine_process_end_to_end(tmp_path: Path, qapp: Any) -> None:
    """Real spawned engine: test video -> (no tracking models needed) -> preview frames."""
    pytest.importorskip("cv2")
    from app.controller import Controller

    video = tmp_path / "test.mp4"
    _make_video(video)
    st = _store(tmp_path, {
        "video": {"source": "file", "file_path": str(video)},
        "tracking": {"face": False, "pose": False, "hands": False},
        "output": {"virtual_camera": False},
    })  # fmt: skip
    st.settings.paths.ensure()
    ctl = Controller(st)
    ctl.voice_on = False
    states: list[str] = []
    ctl.video.stateChanged.connect(lambda s, _d: states.append(s))
    try:
        ctl.go_live()
        assert _wait(qapp, lambda: ctl.frame.read(only_new=False) is not None, 60), states
        img, _ = ctl.frame.read(only_new=False) or (None, 0)
        assert img is not None and img.shape == (540, 960, 3)
        assert _wait(qapp, lambda: bool(ctl.video.last_stats), 10)
        assert ctl.video.last_stats["fps"] > 0
        ctl.stop_live()
        assert _wait(qapp, lambda: ctl.video.state == "stopped", 20), states
        assert "running" in states
    finally:
        ctl.shutdown()
    assert not ctl.video.alive


def _cloud_ctl(tmp_path: Path) -> tuple[Any, Any, list[tuple[str, Any]]]:
    from app.controller import Controller
    from cloud.fake import FakeProvider

    st = _store(tmp_path, {"cloud": {"enabled": True, "gpu": "NVIDIA GeForce RTX 4090"}})
    st.settings.paths.ensure()
    ctl = Controller(st)
    fake = FakeProvider()
    ctl.cloud.provider_factory = lambda: fake
    ctl.cloud.session_options = {"poll_s": 0.01, "tick_s": 0.01, "status_every_s": 0.05,
                                 "sleep": lambda s: None}  # fmt: skip
    started: list[tuple[str, Any]] = []
    ctl.video.start = lambda snap, cloud=None: started.append(("video", cloud))  # type: ignore[method-assign]
    ctl.audio.start = lambda snap, cloud=None: started.append(("audio", cloud))  # type: ignore[method-assign]
    return ctl, fake, started


def test_cloud_go_live_rents_then_starts_engines_then_stops(tmp_path: Path, qapp: Any) -> None:
    ctl, fake, started = _cloud_ctl(tmp_path)
    msgs: list[tuple[str, str]] = []
    ctl.message.connect(lambda lvl, text: msgs.append((lvl, text)))
    try:
        ctl.go_live()
        assert ctl.live and started == []  # engines wait for the GPU
        assert _wait(qapp, lambda: len(started) == 2, 10)
        cloud = started[0][1]
        assert cloud["url"].startswith("wss://pod1-8765") and len(cloud["token"]) >= 32
        assert fake.running() == ["pod1"]
        ctl.stop_live()
        assert _wait(qapp, lambda: not ctl.cloud.active, 10)
        assert fake.running() == []
        assert _wait(qapp, lambda: any("Cost about $" in t for _l, t in msgs), 5), msgs
    finally:
        ctl.shutdown()


def test_closing_the_app_stops_the_cloud_gpu(tmp_path: Path, qapp: Any) -> None:
    ctl, fake, started = _cloud_ctl(tmp_path)
    ctl.go_live()
    assert _wait(qapp, lambda: len(started) == 2, 10)
    ctl.shutdown()  # no stop_live first: like the window being closed
    assert fake.running() == []
    assert ctl.cloud.registry.ids() == []


def test_cloud_without_key_says_so(tmp_path: Path, qapp: Any) -> None:
    from cloud.provider import ProviderError

    ctl, _fake, _started = _cloud_ctl(tmp_path)

    def no_key() -> Any:
        raise ProviderError("No Runpod API key. Add it in Settings → Cloud.", "auth")

    ctl.cloud.provider_factory = no_key
    msgs: list[tuple[str, str]] = []
    ctl.message.connect(lambda lvl, text: msgs.append((lvl, text)))
    try:
        ctl.go_live()
        assert not ctl.live
        assert msgs and msgs[0][0] == "error" and "key" in msgs[0][1]
    finally:
        ctl.shutdown()


def test_voice_follows_the_cloud_video_delay(tmp_path: Path, qapp: Any) -> None:
    from app.controller import Controller

    st = _store(tmp_path)
    st.settings.paths.ensure()
    ctl = Controller(st)
    sent: list[dict[str, Any]] = []
    ctl.audio.update = lambda **f: sent.append(f)  # type: ignore[method-assign]
    try:
        ctl._cloud = {"url": "wss://x", "token": "t"}
        ctl._engine_stats({"fps": 30, "cloud_ms": 390.0, "latency_p50": 40.0,
                           "cloud_link": "ready"})  # fmt: skip
        assert not sent  # the voice's delay isn't known yet
        voice = {"delay_p50": 70.0, "cloud_ms": 60.0, "cloud_buffer_ms": 60.0, "sync_ms": 0.0,
                 "cloud_link": "ready"}  # fmt: skip
        ctl._engine_stats(voice)
        ctl._engine_stats(voice)
        assert not sent  # one or two readings aren't enough to judge
        ctl._engine_stats(voice)
        assert sent == [{"sync_delay_ms": 240}]  # 430 - 190
        for wobble in (20.0, 60.0, 0.0, 50.0):  # the voice's delay wobbles a little
            ctl._engine_stats({**voice, "sync_ms": 240.0, "cloud_buffer_ms": 60.0 + wobble})
        assert len(sent) == 1  # small wobbles are left alone
        for _ in range(6):
            ctl._engine_stats({**voice, "sync_ms": 0.0})  # the voice engine restarted
        assert sent[-1] == {"sync_delay_ms": 240}
        ctl.stop_live()
        assert ctl.sync_ms == 0.0 and ctl._video_ms is None
    finally:
        ctl.shutdown()
