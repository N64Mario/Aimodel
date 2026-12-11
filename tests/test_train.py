"""Voice training on a cloud GPU: the real trainer server + client on localhost, fake training."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("websockets")

from engine.cloud import protocol as p
from engine.cloud.train_client import TrainClient
from worker.train_pipeline import FakePipeline, write_filelist
from worker.train_server import TrainServer, serve_forever

TOKEN = "train-token-123"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Trainer:
    def __init__(self, tmp: Path, step_s: float = 0.05) -> None:
        self.port = _free_port()
        self.finished = threading.Event()
        self.loop = asyncio.new_event_loop()
        self.server: TrainServer | None = None
        self.work = tmp / "pod"
        self.step_s = step_s
        self.task: Any = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.port)) == 0:
                    break
            time.sleep(0.05)
        self.url = f"ws://127.0.0.1:{self.port}"

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.server = TrainServer(TOKEN, self.work, pipeline=FakePipeline(self.work, self.step_s),
                                  on_finished=self.finished.set)  # fmt: skip
        self.task = self.loop.create_task(serve_forever(self.server, "127.0.0.1", self.port))
        with contextlib.suppress(asyncio.CancelledError):
            self.loop.run_until_complete(self.task)

    def stop(self) -> None:
        def cancel_all() -> None:
            for task in asyncio.all_tasks(self.loop):
                task.cancel()

        self.loop.call_soon_threadsafe(cancel_all)
        self.thread.join(timeout=5)


@pytest.fixture
def trainer(tmp_path: Path) -> Iterator[Trainer]:
    t = Trainer(tmp_path)
    yield t
    t.stop()


def _recording(tmp: Path, name: str = "me.wav", size: int = 9 * 1024 * 1024) -> Path:
    f = tmp / name
    f.write_bytes(bytes(range(256)) * (size // 256))
    return f


def _wait(cond: Any, timeout: float = 20) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_training_round_trip(trainer: Trainer, tmp_path: Path) -> None:
    recs = [_recording(tmp_path), _recording(tmp_path, "more.mp3", 1000)]
    seen: list[dict[str, Any]] = []
    c = TrainClient(trainer.url, TOKEN, recs, 20, tmp_path / "out", on_progress=seen.append)
    c.start()
    try:
        assert _wait(lambda: c.finished), c.error
        assert c.state == "done", c.error
        assert set(c.results) == {"pth", "index"}
        assert c.results["index"].stat().st_size == 5 * 1024 * 1024  # more than one piece
        assert _wait(trainer.finished.is_set, 5)  # GOT arrived: the pod may now shut down
        steps = [m["step"] for m in seen]
        assert "uploading" in steps and "training" in steps
        epochs = [m["epoch"] for m in seen if m.get("step") == "training" and m.get("epoch")]
        assert epochs[-1] == 20
        pcts = [m["pct"] for m in seen if m["step"] not in ("uploading",)]
        assert pcts == sorted(pcts)  # progress only goes forward
        stored = list((trainer.work / "recordings").iterdir())
        assert len(stored) == 2  # kept by checksum, with their file types
    finally:
        c.close()


def test_wrong_token_is_refused(trainer: Trainer, tmp_path: Path) -> None:
    c = TrainClient(trainer.url, "nope", [_recording(tmp_path)], 20, tmp_path / "out")
    c.start()
    try:
        assert _wait(lambda: c.finished)
        assert c.state == "failed" and "token" in (c.error or "")
        assert trainer.server is not None and trainer.server.state == "waiting"
    finally:
        c.close()


def test_failed_training_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIP_TRAIN_FAKE_FAIL", "1")
    t = Trainer(tmp_path)
    c = TrainClient(t.url, TOKEN, [_recording(tmp_path)], 20, tmp_path / "out")
    c.start()
    try:
        assert _wait(lambda: c.finished)
        assert c.state == "failed" and "Not enough usable speech" in (c.error or "")
    finally:
        c.close()
        t.stop()


def test_reconnect_mid_training_picks_up_and_needs_no_new_upload(tmp_path: Path) -> None:
    t = Trainer(tmp_path, step_s=0.4)  # slow enough to cut the line mid-training
    recs = [_recording(tmp_path)]
    c1 = TrainClient(t.url, TOKEN, recs, 20, tmp_path / "out1")
    c1.start()
    try:
        assert _wait(lambda: c1.state == "training")
        c1.close()  # like the app losing its internet
        assert t.server is not None
        assert _wait(lambda: t.server is not None and t.server._ws is None)
        assert t.server.state == "running"  # training goes on without the app
        seen: list[dict[str, Any]] = []
        c2 = TrainClient(t.url, TOKEN, recs, 20, tmp_path / "out2", on_progress=seen.append)
        c2.start()
        assert _wait(lambda: c2.finished, 30), c2.error
        assert c2.state == "done"
        assert not any(m["step"] == "uploading" for m in seen)  # recordings were already there
        assert c2.results["pth"].exists()
        c2.close()
    finally:
        c1.close()
        t.stop()


def test_bad_requests_are_refused(trainer: Trainer, tmp_path: Path) -> None:
    doc = tmp_path / "notes.txt"
    doc.write_text("not audio")
    c = TrainClient(trainer.url, TOKEN, [doc], 20, tmp_path / "out")
    c.start()
    try:
        assert _wait(lambda: c.finished)
        assert c.state == "failed" and "not an audio file" in (c.error or "")
    finally:
        c.close()
    c = TrainClient(trainer.url, TOKEN, [_recording(tmp_path)], 5000, tmp_path / "out")
    c.start()
    try:
        assert _wait(lambda: c.finished)
        assert c.state == "failed" and "rounds" in (c.error or "")
    finally:
        c.close()


def test_damaged_piece_is_caught(tmp_path: Path) -> None:
    f = tmp_path / "x.bin"
    r = p.FileReceiver(f, 4, "0" * 64)
    r.add(b"abcd")
    with pytest.raises(ValueError, match="damaged"):
        r.finish()
    assert not f.exists() and not r.part.exists()


def test_filelist_uses_only_complete_clips(tmp_path: Path) -> None:
    exp, rvc = tmp_path / "exp", tmp_path / "rvc"
    layout = {"0_gt_wavs": ["a.wav", "b.wav"], "3_feature768": ["a.npy", "b.npy"],
              "2a_f0": ["a.wav.npy", "b.wav.npy"], "2b-f0nsf": ["a.wav.npy"]}  # fmt: skip
    for sub, names in layout.items():
        (exp / sub).mkdir(parents=True)
        for n in names:
            (exp / sub / n).write_bytes(b"")
    (rvc / "configs" / "v2").mkdir(parents=True)
    (rvc / "configs" / "v2" / "48k.json").write_text('{"train": {"epochs": 1}}')
    assert write_filelist(exp, rvc) == 1  # "b" lacks one file
    rows = (exp / "filelist.txt").read_text().splitlines()
    assert len(rows) == 3 and sum("mute" in r for r in rows) == 2


# --- the app's training control: pretend Runpod + the real trainer on this PC -------------------


@pytest.fixture
def qapp() -> Any:
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _control(
    tmp_path: Path, trainer: Trainer, **fake_kw: Any
) -> tuple[Any, Any, list[tuple[str, dict[str, Any]]]]:
    from dataclasses import replace as dc_replace

    from app.voice_training import TrainingControl
    from cloud.fake import FakeProvider
    from cloud.provider import PodInfo, PodSpec
    from cloud.session import PodRegistry

    class LocalPods(FakeProvider):
        def create(self, spec: PodSpec) -> PodInfo:
            pod = super().create(spec)
            assert trainer.server is not None
            trainer.server.token = spec.env[p.TOKEN_ENV]  # like Runpod passing the env var
            pod = dc_replace(pod, url=trainer.url)
            self.pods[pod.id] = pod
            return pod

    fake = LocalPods(**fake_kw)
    tc = TrainingControl(tmp_path / "app", PodRegistry(tmp_path / "app" / "pods.json"),
                         lambda: fake)  # fmt: skip
    tc.session_options = {"poll_s": 0.02, "tick_s": 0.05, "sleep": lambda s: None}
    seen: list[tuple[str, dict[str, Any]]] = []
    tc.status.connect(lambda ph, d: seen.append((ph, dict(d))))
    return tc, fake, seen


def _pump(qapp: Any, cond: Any, timeout: float = 30) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_app_trains_imports_and_always_stops_the_gpu(tmp_path: Path, qapp: Any) -> None:
    from app.voice_training import QUALITIES
    from common.config import CloudConfig

    t = Trainer(tmp_path, step_s=0.25)  # ~5 s of rounds: the app's 0.5 s checks see them
    tc, fake, seen = _control(tmp_path, t)
    imported: list[tuple[str, Path, Path | None]] = []

    def importer(job: Any, pth: Path, index: Path | None) -> Path:
        imported.append((job.name, pth, index))
        return tmp_path / "voices" / f"{job.name}.onnx"

    tc.importer = importer
    try:
        tc.start(CloudConfig(), ["NVIDIA GeForce RTX 4090"], "aisha", [_recording(tmp_path)],
                 QUALITIES[0], 90)  # fmt: skip
        assert _pump(qapp, lambda: tc.phase in ("ready", "failed")), seen[-3:]
        assert tc.phase == "ready", seen[-3:]
        phases = [ph for ph, _ in seen]
        for ph in ("renting", "starting", "uploading", "training", "importing", "ready"):
            assert ph in phases
        assert imported and imported[0][0] == "aisha" and imported[0][1].exists()
        assert fake.running() == []  # the GPU was stopped
        assert tc.registry.ids() == []
        spec = fake.specs[0]
        assert spec.image == CloudConfig().train_image
        assert p.DEADLINE_ENV in spec.env and spec.stop_at  # the safety nets are set
        assert spec.env[p.IDLE_ENV] == "600"
        assert not tc.busy
    finally:
        tc.shutdown(wait_s=5)
        t.stop()


def test_app_cancel_stops_the_gpu(tmp_path: Path, qapp: Any) -> None:
    from app.voice_training import QUALITIES
    from common.config import CloudConfig

    t = Trainer(tmp_path, step_s=0.5)
    tc, fake, _seen = _control(tmp_path, t)
    tc.importer = lambda *a: tmp_path / "x"
    try:
        tc.start(CloudConfig(), ["NVIDIA GeForce RTX 4090"], "v", [_recording(tmp_path)],
                 QUALITIES[0], 90)  # fmt: skip
        assert _pump(qapp, lambda: tc.phase == "training")
        tc.cancel()
        assert _pump(qapp, lambda: tc.phase in ("cancelled", "failed"))
        assert tc.phase == "cancelled"
        assert fake.running() == []
    finally:
        tc.shutdown(wait_s=5)
        t.stop()


def test_app_reports_a_failed_training_and_stops_the_gpu(
    tmp_path: Path, qapp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.voice_training import QUALITIES
    from common.config import CloudConfig

    monkeypatch.setenv("AIP_TRAIN_FAKE_FAIL", "1")
    t = Trainer(tmp_path)
    tc, fake, seen = _control(tmp_path, t)
    try:
        tc.start(CloudConfig(), ["NVIDIA GeForce RTX 4090"], "v", [_recording(tmp_path)],
                 QUALITIES[0], 90)  # fmt: skip
        assert _pump(qapp, lambda: tc.phase in ("ready", "failed", "cancelled"))
        assert tc.phase == "failed"
        assert "Not enough usable speech" in seen[-1][1]["reason"]
        assert fake.running() == []
    finally:
        tc.shutdown(wait_s=5)
        t.stop()


def test_plan_checks_the_recordings(tmp_path: Path) -> None:
    import wave

    from app.voice_training import QUALITIES, plan

    def wav(name: str, minutes: float) -> Path:
        f = tmp_path / name
        with wave.open(str(f), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\0\0" * int(8000 * 60 * minutes))
        return f

    best = QUALITIES[1]
    assert "at least" in plan([wav("a.wav", 1)], best).problem
    pl = plan([wav("b.wav", 5)], best)
    assert not pl.problem and "10-30" in pl.advice
    pl = plan([wav("c.wav", 20), wav("d.wav", 10)], best)
    assert not pl.problem and not pl.advice and abs(pl.minutes - 30) < 0.1
    assert 60 <= pl.limit_minutes <= 240 and pl.cost_guess < 3
    assert "more than needed" in plan([wav("e.wav", 61)], best).problem
    unknown = tmp_path / "f.m4a"
    unknown.write_bytes(b"not really audio")
    assert plan([unknown], best).unknown == 1  # checked on the GPU instead
