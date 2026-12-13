"""Cloud link (Phase 6): real worker server on localhost + real client link, no pod."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("websockets")
pytest.importorskip("cv2")

from engine.cloud import protocol as p
from engine.cloud.link import CloudLink
from engine.cloud.remote import RemoteRenderer, RemoteVoice
from engine.io.frames import Frame
from engine.tracking.types import TrackingResult
from worker.server import WorkerServer, apply_files, serve_forever
from worker.watchdog import Watchdog

TOKEN = "test-token-123"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[tuple[str, WorkerServer]]:
    port = _free_port()
    server = WorkerServer(TOKEN, tmp_path / "pod")
    loop = asyncio.new_event_loop()
    task: list[Any] = []

    def run() -> None:
        asyncio.set_event_loop(loop)
        task.append(loop.create_task(serve_forever(server, "127.0.0.1", port)))
        with contextlib.suppress(asyncio.CancelledError):
            loop.run_until_complete(task[0])

    t = threading.Thread(target=run, daemon=True)
    t.start()
    for _ in range(100):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    yield f"ws://127.0.0.1:{port}", server
    loop.call_soon_threadsafe(task[0].cancel)
    t.join(timeout=5)


def _settings(tmp_path: Path) -> dict[str, Any]:
    from common.config import Settings

    s = Settings(
        data_dir=tmp_path / "app",
        tracking={"face": False, "pose": False, "hands": False},
        audio={"gate": False},
    )
    return s.model_dump(mode="json")


def _wait(cond: Any, timeout: float = 20) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _frame(i: int) -> Frame:
    img = np.zeros((360, 640, 3), np.uint8)
    img[:, : 10 * (i + 1)] = 200
    return Frame(img, i, time.perf_counter_ns() / 1e6)


def test_protocol_round_trips() -> None:
    m = p.pack(p.VIDEO, 7, 123.5, b"abc")
    assert p.unpack(m)[:3] == (p.VIDEO, 7, 123.5) and bytes(p.unpack(m)[3]) == b"abc"
    key, data = p.unpack_file(p.unpack(p.pack_file("voice", b"\x00\x01"))[3])
    assert (key, data) == ("voice", b"\x00\x01")
    x = np.linspace(-1, 1, 960, dtype=np.float32)
    assert np.allclose(p.pcm16_decode(p.pcm16_encode(x)), x, atol=1e-4)
    big = np.zeros((1080, 1920, 3), np.uint8)
    assert p.fit_long_side(big, 640).shape == (360, 640, 3)


def test_video_round_trip_through_the_worker(worker: Any, tmp_path: Path) -> None:
    url, _ = worker
    r = RemoteRenderer(url, TOKEN, _settings(tmp_path), (640, 360))
    try:
        track = TrackingResult(t_ms=0, frame_index=0, width=640, height=360)
        first = r.render(_frame(0), track)
        assert first.shape == (360, 640, 3)  # placeholder while connecting
        assert _wait(lambda: r.link.ready), r.link.error
        got = 0
        for i in range(40):
            r.render(_frame(i), track)
            time.sleep(0.03)
            got = r.frames_back
        assert _wait(lambda: r.frames_back > 0)
        out = r.render(_frame(41), track)
        assert out.shape[2] == 3 and out.mean() > 0  # a real picture came back
        assert got > 5
        p50, _p95 = r.latency_ms()
        assert 0 < p50 < 2000
    finally:
        r.close()


def test_voice_round_trip_is_steady(worker: Any, tmp_path: Path) -> None:
    url, _ = worker
    v = RemoteVoice(url, TOKEN, _settings(tmp_path), prefill=2)
    try:
        assert _wait(lambda: v.link.ready), v.link.error
        tone = (0.3 * np.sin(np.arange(960) / 10)).astype(np.float32)
        outs = []
        for _ in range(100):
            outs.append(v.process(tone))
            time.sleep(0.02)  # real-time pace: 20 ms blocks
        assert all(o.shape == tone.shape for o in outs)
        assert max(float(np.abs(o).max()) for o in outs) > 0.1  # the voice came back
        v.update(voice={"pitch_shift": 3})  # forwarded, no crash
    finally:
        v.close()


def test_wrong_token_is_refused(worker: Any, tmp_path: Path) -> None:
    url, _ = worker
    got: list[Any] = []
    link = CloudLink(url, "wrong", "video", _settings(tmp_path),
                     on_media=lambda *a: got.append(a))  # fmt: skip
    link.start()
    try:
        assert _wait(lambda: link.state == "failed")
        assert "token" in (link.error or "")
    finally:
        link.close()


def test_files_are_uploaded_once_and_checked(worker: Any, tmp_path: Path) -> None:
    url, server = worker
    pic = tmp_path / "me.png"
    import cv2

    cv2.imwrite(str(pic), np.full((64, 64, 3), 128, np.uint8))
    s = _settings(tmp_path)
    for attempt in range(2):
        link = CloudLink(url, TOKEN, "audio", s, on_media=lambda *a: None,
                         files={"background": pic})  # fmt: skip
        link.start()
        try:
            assert _wait(lambda link=link: link.ready), link.error  # type: ignore[misc]
        finally:
            link.close()
        stored = list(server.uploads.iterdir())
        assert len(stored) == 1 and stored[0].suffix == ".png", attempt


def test_apply_files_points_settings_at_uploads() -> None:
    out = apply_files({"avatar": {"renderer": "liveportrait"}},
                      {"character": Path("/x/abc.png"), "voice": Path("/x/v.onnx")})  # fmt: skip
    assert out["avatar"] == {"renderer": "liveportrait", "character_image": str(Path("/x/abc.png"))}
    assert out["audio"]["voice_model"] == str(Path("/x/v.onnx"))


def test_watchdog_rules() -> None:
    now = [1000.0]
    exited: list[bool] = []
    w = Watchdog(deadline=2000.0, idle_s=60, first_connect_s=300, clock=lambda: now[0],
                 exit_fn=lambda: exited.append(True))  # fmt: skip
    now[0] = 1200
    assert w.check() is None  # still waiting for the first connection
    now[0] = 1301
    assert w.check() == "the app never connected"
    w.connected()
    assert w.check() is None
    now[0] = 1900
    assert w.check() is None  # connected: never idle
    w.disconnected()
    now[0] = 1950
    assert w.check() is None
    now[0] = 1961
    assert w.check() == "no app connected"
    w.connected()
    now[0] = 2000
    assert w.check() == "session time limit reached"


def test_engines_run_through_the_cloud(worker: Any, tmp_path: Path) -> None:
    """The real VideoService in cloud mode: camera file -> worker -> preview, no local model."""
    from common.config import Settings
    from engine.service import protocol as sp
    from engine.service.shm import SharedFrame
    from engine.service.video import VideoService

    url, _ = worker
    clip = tmp_path / "clip.mp4"
    import cv2

    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for i in range(60):
        vw.write(np.full((240, 320, 3), i * 4, np.uint8))
    vw.release()
    s = Settings(data_dir=tmp_path / "app", video={"source": "file", "file_path": clip},
                 output={"virtual_camera": False},
                 tracking={"face": False, "pose": False, "hands": False})  # fmt: skip
    frame = SharedFrame.create(960, 960)
    events: list[dict[str, Any]] = []
    svc = VideoService(events.append, {"frame": frame.name})
    try:
        svc.handle({"cmd": sp.START, "settings": s.model_dump(mode="json"),
                    "cloud": {"url": url, "token": TOKEN}})  # fmt: skip

        def cloud_frames() -> bool:
            st = [e for e in events if e.get("evt") == sp.EVT_STATS]
            return bool(st) and st[-1].get("cloud_link") == "ready" and st[-1]["frames"] > 5

        assert _wait(cloud_frames, 30), [e for e in events if e.get("evt") != sp.EVT_STATS][-5:]
        stats = [e for e in events if e.get("evt") == sp.EVT_STATS][-1]
        assert stats["device"] == "cloud"
    finally:
        svc.close()
        frame.close()


def test_big_files_go_in_pieces(worker: Any, tmp_path: Path, monkeypatch: Any) -> None:
    # A 311 MB voice was refused as one message (first storage test, 2026-12-12): files now go
    # in pieces. Small pieces here so a small file takes several.
    import hashlib

    from engine.cloud import protocol as p

    monkeypatch.setattr(p, "CHUNK_BYTES", 1000)
    url, server = worker
    import cv2

    big = tmp_path / "noise.png"  # a real picture, so the worker can use it
    cv2.imwrite(str(big), np.random.default_rng(1).integers(0, 255, (80, 80, 3), np.uint8))
    assert big.stat().st_size > 5000  # several pieces
    s = _settings(tmp_path)
    link = CloudLink(url, TOKEN, "audio", s, on_media=lambda *a: None, files={"background": big})
    link.start()
    try:
        assert _wait(lambda: link.ready), link.error
    finally:
        link.close()
    stored = [f for f in server.uploads.iterdir() if f.suffix == ".png"]
    assert len(stored) == 1
    assert (
        hashlib.sha256(stored[0].read_bytes()).hexdigest()
        == hashlib.sha256(big.read_bytes()).hexdigest()
    )
    assert not list(server.uploads.glob("*.part"))


def test_frames_in_flight_follow_the_round_trip() -> None:
    # 2 frames in flight over a 0.43 s round trip gave ~5 new pictures a second (2026-12-12)
    link = CloudLink("wss://x", TOKEN, "video", {}, on_media=lambda *a: None, target_fps=30)
    assert link.window() == 2  # nothing measured yet
    link._rtts.extend([450.0, 431.0, 520.0])  # the fastest is the network itself
    assert link.window() == 13  # 0.431 s x 30 fps + 1: the round trip stays full
    link._rtts.clear()
    link._rtts.extend([20.0, 25.0])  # a near data center
    assert link.window() == 2
    link._rtts.clear()
    link._base_ms = float("inf")
    link._rtts.append(3000.0)
    assert link.window() == 16  # capped


def test_fewer_frames_go_when_they_pile_up() -> None:
    # Proton VPN test (2026-12-12): with 16 in flight the round trip grew to 11 s. When recent
    # trips are far slower than the line's own delay, the window must shrink, not grow.
    link = CloudLink("wss://x", TOKEN, "video", {}, on_media=lambda *a: None, target_fps=30)
    link._rtts.extend([300.0] * 10)
    assert link.window() == 10  # 0.3 s x 30 + 1
    link._rtts.extend([1200.0] * 10)  # piling up
    assert link.window() == 2  # 10 x 300 / 1200
    link._rtts.extend([5000.0] * 10)
    assert link.window() == 1
    link._rtts.extend([310.0] * 10)  # drained: back to normal
    assert link.window() == 10


def test_frames_the_worker_skipped_dont_block_the_link(worker: Any, tmp_path: Path) -> None:
    # Frames sent far faster than the worker renders: it keeps only the newest and skips the
    # rest, which never come back. With a wide window they must not count as "on their way"
    # for ever, or the video would freeze (they're settled when a newer frame comes back).
    url, _ = worker
    r = RemoteRenderer(url, TOKEN, _settings(tmp_path), (640, 360))
    try:
        track = TrackingResult(t_ms=0, frame_index=0, width=640, height=360)
        assert _wait(lambda: r.link.ready), r.link.error
        r.link._rtts.extend([1000.0] * 5)  # as if far away: window = 16
        assert r.link.window() == 16
        for i in range(300):  # a burst, no pause: most are skipped by the worker
            r.render(_frame(i), track)
        assert _wait(lambda: len(r.link._sent) < 16)  # skipped frames settled, link not stuck
        before = r.frames_back
        for i in range(300, 330):
            r.render(_frame(i), track)
            time.sleep(0.03)
        assert _wait(lambda: r.frames_back > before + 5)  # pictures keep coming
    finally:
        r.close()


def test_cloud_sends_pictures_back_smaller_and_the_pc_enlarges_them(
    worker: Any, tmp_path: Path
) -> None:
    from common.config import Settings
    from engine.cloud.remote import cloud_settings

    s = Settings(data_dir=tmp_path)
    s.video.output_width, s.video.output_height = 1920, 1080
    v = cloud_settings(s)["video"]
    assert (v["output_width"], v["output_height"]) == (1280, 720)
    s.video.output_width, s.video.output_height = 1280, 720
    assert cloud_settings(s)["video"]["output_height"] == 720  # already small: unchanged

    url, _ = worker
    r = RemoteRenderer(url, TOKEN, _settings(tmp_path), (1920, 1080))  # worker sends 640x360
    try:
        track = TrackingResult(t_ms=0, frame_index=0, width=640, height=360)
        assert _wait(lambda: r.link.ready), r.link.error
        for i in range(20):
            r.render(_frame(i), track)
            time.sleep(0.03)
        assert _wait(lambda: r.frames_back > 0)
        out = r.render(_frame(21), track)
        assert out.shape == (1080, 1920, 3) and out.mean() > 0
    finally:
        r.close()


def test_a_picture_of_another_shape_is_not_stretched(worker: Any, tmp_path: Path) -> None:
    # The cloud can send a portrait picture (the character's own shape); stretching it to
    # 16:9 widened the character (owner, 2026-12-12). It must be fitted with bars instead.
    from engine.cloud import protocol as p

    url, _ = worker
    r = RemoteRenderer(url, TOKEN, _settings(tmp_path), (1920, 1080))
    try:
        portrait = np.full((768, 512, 3), 200, np.uint8)
        r._on_media(p.VIDEO, 1, 0.0, memoryview(p.encode_jpeg(portrait, 90)))
        track = TrackingResult(t_ms=0, frame_index=0, width=640, height=360)
        out = r.render(_frame(0), track)
        assert out.shape == (1080, 1920, 3)
        assert out[:, :300].max() < 10 and out[:, -300:].max() < 10  # black bars at the sides
        assert out[540, 960].min() > 150  # the picture itself in the middle, 720 wide
        assert out[540, 960 - 350].min() > 150 and out[540, 960 + 350].min() > 150
    finally:
        r.close()


@pytest.fixture
def direct_worker(tmp_path: Path) -> Iterator[tuple[str, str, WorkerServer]]:
    """A worker on TLS with a fresh certificate, like the pod's direct port."""
    from engine.cloud.tls import make_cert, server_context

    cert, key = make_cert()
    port = _free_port()
    server = WorkerServer(TOKEN, tmp_path / "pod")
    ctx = server_context(cert, key, tmp_path / "tls")
    loop = asyncio.new_event_loop()
    task: list[Any] = []

    def run() -> None:
        asyncio.set_event_loop(loop)
        task.append(loop.create_task(serve_forever(server, "127.0.0.1", port, ssl=ctx)))
        with contextlib.suppress(asyncio.CancelledError):
            loop.run_until_complete(task[0])

    t = threading.Thread(target=run, daemon=True)
    t.start()
    for _ in range(100):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    yield f"wss://127.0.0.1:{port}", cert, server
    loop.call_soon_threadsafe(task[0].cancel)
    t.join(timeout=5)


def test_direct_connection_is_used_and_encrypted(direct_worker: Any, tmp_path: Path) -> None:
    direct, cert, _ = direct_worker
    r = RemoteRenderer(
        "ws://127.0.0.1:9", TOKEN, _settings(tmp_path), (640, 360), direct=direct, cert=cert
    )  # fmt: skip  (proxy address is dead on purpose)
    try:
        track = TrackingResult(t_ms=0, frame_index=0, width=640, height=360)
        assert _wait(lambda: r.link.ready), r.link.error
        assert r.link.route == "direct"
        for i in range(20):
            r.render(_frame(i), track)
            time.sleep(0.03)
        assert _wait(lambda: r.frames_back > 0)
    finally:
        r.close()


def test_a_worker_with_another_certificate_is_not_trusted(
    direct_worker: Any, worker: Any, tmp_path: Path
) -> None:
    # someone in between with their own certificate: the app must refuse it and use the proxy
    from engine.cloud.tls import make_cert

    direct, _cert, _ = direct_worker
    proxy, _ = worker
    other, _key = make_cert()
    link = CloudLink(proxy, TOKEN, "video", _settings(tmp_path), on_media=lambda *a: None,
                     direct=direct, cert=other)  # fmt: skip
    link.start()
    try:
        assert _wait(lambda: link.ready), link.error
        assert link.route == "proxy" and link.direct is None
    finally:
        link.close()


def test_no_direct_address_means_the_proxy(worker: Any, tmp_path: Path) -> None:
    url, _ = worker
    link = CloudLink(
        url,
        TOKEN,
        "audio",
        _settings(tmp_path),
        on_media=lambda *a: None,
        direct="wss://127.0.0.1:9",
        cert=None,
    )  # fmt: skip  (no certificate)
    link.start()
    try:
        assert _wait(lambda: link.ready), link.error
        assert link.route == "proxy"
    finally:
        link.close()


def test_the_proxy_route_passes_no_ssl_argument(monkeypatch: Any, tmp_path: Path) -> None:
    # ssl=None with a wss:// proxy address made websockets refuse every connection (first
    # direct-route test, 2026-12-12); only the direct route passes its own context.
    import websockets.asyncio.client as wc

    seen: list[dict[str, Any]] = []

    def fake_connect(url: str, **kw: Any) -> Any:
        seen.append(kw)
        raise OSError("stop here")

    monkeypatch.setattr(wc, "connect", fake_connect)
    link = CloudLink("wss://pod-8765.proxy.example", TOKEN, "video", {}, on_media=lambda *a: None)
    with pytest.raises(OSError):
        asyncio.run(link._session(link.url, None))
    assert "ssl" not in seen[0]


class _IdleLink:
    ready, state, route, error = False, "ready", "direct", None

    def send_video(self, *a: Any) -> bool:
        return True

    def window(self) -> int:
        return 2

    def close(self) -> None:
        pass


def test_pictures_are_shown_at_a_steady_delay() -> None:
    # pictures come back unevenly (one late, two together); each is shown when its filmed
    # time + a steady delay comes, so motion keeps the camera's own rhythm
    from common.timing import now_ms
    from engine.cloud import protocol as p

    r = RemoteRenderer("x", TOKEN, {}, (64, 64), link=_IdleLink())  # type: ignore[arg-type]
    track = TrackingResult(t_ms=0, frame_index=0, width=64, height=64)
    r._recent.extend([300.0] * 20)
    now = now_ms()

    def pic(level: int, filmed: float) -> None:
        img = np.full((64, 64, 3), level, np.uint8)
        with r._lock:
            r._pending.append((filmed, p.encode_jpeg(img, 95)))

    pic(60, now - 400)  # its moment has passed
    pic(120, now - 320)  # passed too: the newer of the two is shown
    pic(240, now - 100)  # filmed 0.1 s ago: waits ~0.2 s
    out = r.render(_frame(0), track)
    assert abs(int(out.mean()) - 120) < 8
    assert 290 < r.playout_ms() < 310
    assert len(r._pending) == 1  # the newest still waits for its moment
    assert r.latency_ms()[0] >= 290  # the voice is held back to this
    time.sleep(0.25)
    out = r.render(_frame(1), track)
    assert abs(int(out.mean()) - 240) < 8


def test_smoothing_can_be_turned_off() -> None:
    from engine.cloud import protocol as p

    r = RemoteRenderer("x", TOKEN, {}, (64, 64), link=_IdleLink(), smooth=False)  # type: ignore[arg-type]
    track = TrackingResult(t_ms=0, frame_index=0, width=64, height=64)
    r._on_media(p.VIDEO, 1, 0.0, memoryview(p.encode_jpeg(np.full((64, 64, 3), 200, np.uint8), 95)))
    assert abs(int(r.render(_frame(0), track).mean()) - 200) < 8


def test_pc_only_settings_are_not_sent_to_the_pod(tmp_path: Path) -> None:
    # a pod built before "sync_to_video" refused the whole session (2026-12-12)
    from common.config import Settings
    from engine.cloud.remote import cloud_settings

    data = cloud_settings(Settings(data_dir=tmp_path))
    assert "sync_to_video" not in data["audio"]
    Settings(**data)  # still valid settings for the pod
