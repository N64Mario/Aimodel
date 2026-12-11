"""Engine services (Phase 5): shared memory, AI label, process host loop, video service run."""

from __future__ import annotations

import threading
import time
from multiprocessing import Pipe
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from engine.service import protocol as p
from engine.service.host import serve
from engine.service.shm import SharedFrame, SharedMouth


def test_shared_frame_gives_only_the_newest_frame_once() -> None:
    owner = SharedFrame.create(64, 64)
    reader = SharedFrame.attach(owner.name, 64, 64)
    try:
        assert reader.read() is None  # nothing yet
        a = np.full((30, 40, 3), 7, np.uint8)
        b = np.full((20, 60, 3), 9, np.uint8)
        owner.write(a)
        owner.write(b)  # a is overwritten, never queued
        got = reader.read()
        assert got is not None
        img, _t = got
        assert img.shape == (20, 60, 3) and int(img[0, 0, 0]) == 9
        assert reader.read() is None  # already read
        assert reader.read(only_new=False) is not None
        with pytest.raises(ValueError):
            owner.write(np.zeros((65, 10, 3), np.uint8))
    finally:
        reader.close()
        owner.close()


def test_shared_frame_reader_never_sees_a_torn_frame() -> None:
    owner = SharedFrame.create(256, 256)
    reader = SharedFrame.attach(owner.name, 256, 256)
    stop = threading.Event()

    def writer() -> None:
        v = 0
        while not stop.is_set():
            v = (v + 1) % 250
            owner.write(np.full((256, 256, 3), v, np.uint8))
            time.sleep(0.0002)  # let the reader in on slow machines (CI); tearing is still tested

    t = threading.Thread(target=writer)
    t.start()
    try:
        seen = 0
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            got = reader.read()
            if got is not None:
                img, _ = got
                assert img.min() == img.max()  # one write, not a mix of two
                seen += 1
        assert seen > 10
    finally:
        stop.set()
        t.join()
        reader.close()
        owner.close()


def test_shared_mouth_matches_the_mailbox_contract() -> None:
    owner = SharedMouth.create()
    reader = SharedMouth.attach(owner.name, max_age_ms=100)

    class F:
        t_capture_ms = 1000.0

    try:
        assert reader.openness(F()) is None
        owner.publish(0.7, 950.0)
        assert reader.openness(F()) == pytest.approx(0.7)
        owner.publish(0.2, 850.0)  # older than 100 ms at the frame's time
        assert reader.openness(F()) is None
    finally:
        reader.close()
        owner.close()


def test_ai_label_is_drawn_on_a_copy_in_the_corner() -> None:
    pytest.importorskip("cv2")
    from engine.output.label import AiLabel

    img = np.full((720, 1280, 3), 200, np.uint8)
    out = AiLabel().apply(img)
    assert out is not img and int(img.min()) == 200  # input untouched
    corner = out[600:, 1000:]
    assert corner.min() < 150 and corner.max() >= 200  # dark pill + white text
    assert np.array_equal(out[:300, :600], img[:300, :600])  # face area untouched
    tiny = np.zeros((20, 20, 3), np.uint8)
    assert AiLabel().apply(tiny).shape == tiny.shape


class _FakeService:
    def __init__(self, send: Any) -> None:
        self.send = send
        self.handled: list[str] = []
        self.closed = False

    def handle(self, msg: p.Msg) -> None:
        self.handled.append(msg["cmd"])
        if msg["cmd"] == "boom":
            raise RuntimeError("camera exploded\nsecond line")
        self.send(p.state("running"))

    def tick(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def _events(conn: Any, until: str, timeout: float = 5.0) -> list[p.Msg]:
    out: list[p.Msg] = []
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if conn.poll(0.05):
            m = conn.recv()
            out.append(m)
            if m.get("evt") == until or m.get("state") == until:
                return out
    raise AssertionError(f"no {until!r} in {out}")


def test_host_reports_errors_and_closes_the_service_on_shutdown() -> None:
    gui, engine = Pipe()
    svc: list[_FakeService] = []

    def make(send: Any) -> _FakeService:
        svc.append(_FakeService(send))
        return svc[0]

    t = threading.Thread(target=serve, args=(engine, make), kwargs={"tick_s": 0.01})
    t.start()
    gui.send(p.cmd(p.PING, t=0))
    _events(gui, p.EVT_PONG)
    gui.send(p.cmd("start"))
    _events(gui, "running")
    gui.send(p.cmd("boom"))
    err = _events(gui, p.EVT_ERROR)[-1]
    assert err["message"] == "camera exploded" and "Traceback" in err["detail"]
    gui.send(p.cmd(p.PING, t=1))
    assert _events(gui, p.EVT_PONG)[-1]["t"] == 1
    gui.send(p.cmd(p.SHUTDOWN))
    t.join(timeout=5)
    assert not t.is_alive() and svc[0].closed


def test_host_exits_when_the_gui_closes_the_pipe() -> None:
    gui, engine = Pipe()
    svc: list[_FakeService] = []
    t = threading.Thread(
        target=serve, args=(engine, lambda send: svc.append(_FakeService(send)) or svc[0]),
        kwargs={"tick_s": 0.01},
    )  # fmt: skip
    t.start()
    gui.send(p.cmd(p.PING, t=0))
    _events(gui, p.EVT_PONG)
    gui.close()
    t.join(timeout=5)
    assert not t.is_alive() and svc[0].closed


def test_preview_size_keeps_the_aspect() -> None:
    from engine.service.video import preview_size

    assert preview_size(1280, 720) == (960, 540)
    assert preview_size(1080, 1920) == (540, 960)
    assert preview_size(640, 360) == (640, 360)


def _make_video(path: Path, frames: int = 40) -> None:
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (320, 240))
    for i in range(frames):
        img = np.zeros((240, 320, 3), np.uint8)
        cv2.circle(img, (40 + i * 5, 120), 20, (0, 255, 0), -1)
        w.write(img)
    w.release()


class _NoTracker:
    def __init__(self, *_: Any) -> None:
        pass

    def process(self, frame: Any) -> Any:
        from engine.tracking.types import TrackingResult

        h, w = frame.image.shape[:2]
        return TrackingResult(t_ms=frame.t_capture_ms, frame_index=frame.index, width=w, height=h)

    def close(self) -> None:
        pass


def test_video_service_runs_a_test_video_into_the_preview(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    from common.config import Settings
    from engine.service.video import VideoService

    video = tmp_path / "test.mp4"
    _make_video(video)
    frame = SharedFrame.create(960, 960)
    sent: list[p.Msg] = []
    svc = VideoService(sent.append, {"frame": frame.name}, make_tracker=_NoTracker)
    s = Settings(
        data_dir=tmp_path,
        video={"source": "file", "file_path": str(video), "output_width": 640,
               "output_height": 360},
        output={"virtual_camera": False},
    )  # fmt: skip
    try:
        svc.handle(p.cmd(p.START, settings=s.model_dump(mode="json")))
        got = None
        end = time.monotonic() + 10
        while got is None and time.monotonic() < end:
            got = frame.read()
            time.sleep(0.02)
        assert got is not None
        img, _ = got
        assert img.shape == (360, 640, 3)
        corner = img[300:, 480:]
        assert corner.max() > 150  # the "AI-generated" tag is on the output
        end = time.monotonic() + 5
        while not any(m.get("evt") == p.EVT_STATS for m in sent) and time.monotonic() < end:
            time.sleep(0.05)
        stats = next(m for m in sent if m.get("evt") == p.EVT_STATS)
        assert stats["fps"] > 0 and stats["vcam"] == "off"
        svc.handle(p.cmd(p.STOP))
        assert sent[-1] == p.state("stopped")
    finally:
        svc.close()
        frame.close()


def test_video_service_reports_a_missing_file_in_plain_words(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    from common.config import Settings
    from engine.service.video import VideoService

    frame = SharedFrame.create(960, 960)
    sent: list[p.Msg] = []
    svc = VideoService(sent.append, {"frame": frame.name}, make_tracker=_NoTracker)
    s = Settings(data_dir=tmp_path, video={"source": "file", "file_path": str(tmp_path / "x.mp4")},
                 output={"virtual_camera": False})  # fmt: skip
    try:
        svc.handle(p.cmd(p.START, settings=s.model_dump(mode="json")))
        end = time.monotonic() + 5
        while not any(m.get("evt") == p.EVT_ERROR for m in sent) and time.monotonic() < end:
            time.sleep(0.05)
        err = next(m for m in sent if m.get("evt") == p.EVT_ERROR)
        assert err["message"].startswith("File not found")
        assert any(m.get("state") == "error" for m in sent)
    finally:
        svc.close()
        frame.close()


class _FakeSd:
    """sounddevice look-alike with one WASAPI host and the given devices."""

    def __init__(self, devices: list[dict[str, Any]], default_in: int = -1) -> None:
        self.devices = devices
        self.default_in = default_in

    def query_devices(self) -> list[dict[str, Any]]:
        return self.devices

    def query_hostapis(self) -> list[dict[str, Any]]:
        return [{"name": "Windows WASAPI", "default_input_device": self.default_in,
                 "default_output_device": 0}]  # fmt: skip


def _dev(name: str, ins: int, outs: int) -> dict[str, Any]:
    return {"name": name, "hostapi": 0, "max_input_channels": ins, "max_output_channels": outs,
            "default_samplerate": 48000.0}  # fmt: skip


def test_audio_device_problems_are_explained() -> None:
    from engine.service.audio import AudioSetupError, _find

    sd = _FakeSd([_dev("Speakers", 0, 2)])
    with pytest.raises(AudioSetupError, match="VB-Audio Virtual Cable"):
        _find(sd, "CABLE Input", "output", "wasapi")
    with pytest.raises(AudioSetupError, match="No microphone found"):
        _find(sd, None, "input", "wasapi")
    with pytest.raises(AudioSetupError, match='"Yeti" was not found'):
        _find(sd, "Yeti", "input", "wasapi")
    ok = _FakeSd([_dev("CABLE Input (VB-Audio Virtual Cable)", 0, 2)])
    assert _find(ok, "CABLE Input", "output", "wasapi").index == 0


def test_audio_live_update_changes_voice_gate_and_gain_without_restart() -> None:
    pytest.importorskip("scipy")
    from engine.service.audio import AudioService
    from engine.voice.dsp import Chain, Gain, GateConfig, NoiseGate
    from engine.voice.rvc.npdsp import VoiceParams
    from engine.voice.rvc.stream import RvcStream, StreamConfig

    class Voice:
        sample_rate = 48000

    stream = RvcStream(Voice(), VoiceParams(), StreamConfig(), 48000)  # type: ignore[arg-type]
    gate, gain = NoiseGate(GateConfig(), 48000), Gain(0.0)
    svc = AudioService(lambda m: None, {})
    svc.chain = Chain([gate, stream, gain])
    svc.update(p.cmd(p.UPDATE, voice={"pitch_shift": 5, "protect": 0.2, "bogus": 1},
                     gate_open_db=-40, output_gain_db=6))  # fmt: skip
    assert stream.params.pitch_shift == 5 and stream.params.protect == pytest.approx(0.2)
    assert stream.params.index_rate == 0.5  # untouched
    assert gate.cfg.open_db == -40
    assert gain.factor == pytest.approx(10 ** (6 / 20))
    svc.chain = None
    svc.update(p.cmd(p.UPDATE, voice={"pitch_shift": 1}))  # stopped: ignored, no error


def test_audio_work_always_runs_on_the_same_thread() -> None:
    """Windows audio (PortAudio/WASAPI) breaks if each start uses a new thread."""
    from common.config import Settings
    from engine.service.audio import AudioService

    svc = AudioService(lambda m: None, {})
    threads: list[int] = []

    def fake_run(s: Any, stop: threading.Event, cloud: Any = None) -> None:
        threads.append(threading.get_ident())
        stop.wait(5)

    svc._run = fake_run  # type: ignore[method-assign]
    try:
        for _ in range(3):
            svc.start(Settings())
            time.sleep(0.05)
            svc.stop()
        assert len(threads) == 3 and len(set(threads)) == 1
        assert threads[0] != threading.get_ident()
    finally:
        svc.close()
    assert not svc._thread.is_alive()
