"""Train a new voice on a rented cloud GPU, from the Voices page (docs/CLOUD.md, "Training").

``TrainingControl`` rents the pod with the same ``CloudSession`` as live cloud mode (same
always-stop safety nets, same pod registry), then ``TrainClient`` uploads the recordings and
follows the progress. When the voice is back on this PC the pod is stopped, and the voice is
imported into My Voices like a hand-imported one. Slow work runs off the Qt thread.
"""

from __future__ import annotations

import atexit
import logging
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from cloud.session import CloudSession, PodRegistry
from common.config import CloudConfig
from engine.cloud.train_client import TrainClient

log = logging.getLogger(__name__)

AUDIO_FILTER = "Audio (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.wma *.opus *.webm *.mp4)"
MIN_MINUTES, GOOD_MINUTES, MAX_MINUTES = 3.0, 10.0, 60.0
SETUP_MIN = 12.0
"""Pod start + image pull + slicing/pitch/features, roughly (RTX 4090)."""
SEC_PER_EPOCH_PER_AUDIO_MIN = 0.36
"""RTX 4090, measured: 35.8 min of speech -> ~12.6 s per epoch."""
PRICE_HR_GUESS = 0.70


@dataclass(frozen=True)
class Quality:
    key: str
    label: str
    epochs: int


QUALITIES = (Quality("quick", "Quick", 100), Quality("best", "Best", 200))


def audio_minutes(path: Path) -> float | None:
    """Length of a recording in minutes, or None if it can't be read here (checked on the GPU)."""
    try:
        import soundfile as sf  # type: ignore[import-untyped,unused-ignore]

        info = sf.info(str(path))
        if info.frames > 0 and info.samplerate > 0:
            return float(info.frames / info.samplerate / 60.0)
    except Exception:
        pass
    probe = shutil.which("ffprobe")
    if probe:
        try:
            out = subprocess.run(
                [probe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                 str(path)], capture_output=True, text=True, timeout=30, check=True,
            ).stdout.strip()  # fmt: skip
            return float(out) / 60.0
        except Exception:
            pass
    return None


@dataclass(frozen=True)
class Plan:
    minutes: float
    unknown: int
    """recordings whose length could not be read on this PC"""
    train_minutes: float
    limit_minutes: int
    cost_guess: float
    problem: str = ""
    advice: str = ""


def plan(files: list[Path], quality: Quality) -> Plan:
    """Check the recordings and estimate time, the safety time limit and cost."""
    lengths = [audio_minutes(f) for f in files]
    known = sum(x for x in lengths if x is not None)
    unknown = sum(1 for x in lengths if x is None)
    size_mb = sum(f.stat().st_size for f in files) / 1e6
    est_audio = known if not unknown else max(known, known + unknown * 10.0)
    work = SETUP_MIN + quality.epochs * SEC_PER_EPOCH_PER_AUDIO_MIN * est_audio / 60.0 + 5.0
    limit = int(min(240, max(60, work * 1.6 + 20)))
    cost = work / 60.0 * PRICE_HR_GUESS
    problem = advice = ""
    if not files:
        problem = "Add at least one recording."
    elif size_mb > 2000:
        problem = "The recordings are too big (2 GB at most)."
    elif not unknown and known < MIN_MINUTES:
        problem = (f"Only {known:.1f} minutes of audio. Add more: at least {MIN_MINUTES:.0f} "
                   f"minutes are needed, {GOOD_MINUTES:.0f}-30 minutes sound best.")  # fmt: skip
    elif known > MAX_MINUTES:
        problem = f"{known:.0f} minutes is more than needed: use up to {MAX_MINUTES:.0f} minutes."
    elif not unknown and known < GOOD_MINUTES:
        advice = (f"{known:.1f} minutes works, but {GOOD_MINUTES:.0f}-30 minutes of clear speech "
                  "gives a more natural voice.")  # fmt: skip
    return Plan(known, unknown, work, limit, cost, problem, advice)


def training_config(cfg: CloudConfig, limit_minutes: int) -> CloudConfig:
    """Live-mode settings, changed for a training job: longer limit, and patience while the
    connection is down (training carries on without the app; the pod's watchdog still ends it
    if the app never comes back)."""
    return cfg.model_copy(update={
        "max_session_minutes": int(limit_minutes),
        "warn_before_stop_minutes": 10,
        "connection_lost_grace_seconds": 600,
    })  # fmt: skip


@dataclass
class Job:
    name: str
    files: list[Path]
    quality: Quality
    out_dir: Path


class TrainingControl(QObject):
    """One training job at a time. Signals arrive on the Qt thread."""

    status = Signal(str, dict)
    """phase, data. phases: renting, starting, uploading, training, receiving, importing,
    ready (data: voice file), failed (data: reason, unconfirmed?), cancelled."""
    tick = Signal(float, float)  # cost so far (USD), seconds left
    _ev = Signal(str, dict)

    def __init__(self, data_dir: Path, registry: PodRegistry, provider_factory: Any,
                 parent: QObject | None = None) -> None:  # fmt: skip
        super().__init__(parent)
        self.data_dir = data_dir
        self.registry = registry
        self.provider_factory = provider_factory
        self.session: CloudSession | None = None
        self.client: TrainClient | None = None
        self.job: Job | None = None
        self.phase = "idle"
        self.progress: dict[str, Any] = {}
        self.session_options: dict[str, Any] = {}  # tests: faster polling
        self.importer: Any = None
        """``(job, pth, index) -> Path`` that adds the voice to My Voices (set by the page)."""
        self._ended_reason = ""
        self._ev.connect(self._on_ev, Qt.ConnectionType.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._poll)
        atexit.register(self._atexit)

    @property
    def busy(self) -> bool:
        return self.phase not in ("idle", "ready", "failed", "cancelled")

    def start(self, cfg: CloudConfig, gpu_ids: list[str], name: str, files: list[Path],
              quality: Quality, limit_minutes: int) -> None:  # fmt: skip
        """Raises ``ProviderError`` right away if there is no usable key."""
        if self.busy:
            raise RuntimeError("a voice is already being trained")
        provider = self.provider_factory()
        tcfg = training_config(cfg, limit_minutes)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.job = Job(name, list(files), quality, self.data_dir / "training" / stamp)
        self.client = None
        self.progress = {}
        self._ended_reason = ""
        self.session = CloudSession(
            provider, tcfg, image=cfg.train_image, gpu_ids=gpu_ids, registry=self.registry,
            on_event=lambda state, data: self._ev.emit("session:" + state, dict(data)),
            **self.session_options,
        )  # fmt: skip
        self._phase("renting")
        self.session.start()
        self._timer.start()

    def cancel(self, reason: str = "cancelled by you") -> None:
        if self.client is not None:
            self.client.close(timeout_s=0.5)
        if self.session is not None and self.session.running:
            self._ended_reason = reason
            self.session.stop(reason)
        elif self.busy:
            self._phase("cancelled", reason=reason)

    def shutdown(self, wait_s: float = 45.0) -> None:
        self._timer.stop()
        if self.client is not None:
            self.client.close(timeout_s=1.0)
        s = self.session
        if s is not None and s.running:
            log.info("closing: stopping the training GPU")
            s.stop("the app was closed", wait_s=wait_s)

    def _atexit(self) -> None:
        s = self.session
        if s is not None and s.running:
            s.stop("the app was closed", wait_s=45.0)

    # --- events -------------------------------------------------------------------------------

    def _phase(self, phase: str, **data: Any) -> None:
        self.phase = phase
        self.status.emit(phase, data)

    def _on_ev(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "session:booting":
            self._phase("starting", **data)
        elif kind == "session:connected" and self.client is None and self.job is not None:
            j = self.job
            self.client = TrainClient(data["url"], data["token"], j.files, j.quality.epochs,
                                      j.out_dir)  # fmt: skip
            self.client.start()
            self._phase("uploading")
        elif kind in ("session:ended", "session:failed"):
            self._session_over(kind == "session:failed", data)
        elif kind == "imported":
            self._phase("ready", voice=data["voice"], cost=data.get("cost", 0.0))
        elif kind == "import_failed":
            self._phase("failed", reason=f"The voice was trained but could not be added: "
                                         f"{data['reason']}")  # fmt: skip

    def _session_over(self, failed: bool, data: dict[str, Any]) -> None:
        self._timer.stop()
        c, j = self.client, self.job
        if c is not None:
            c.close(timeout_s=0.5)
        cost = float(data.get("cost", 0.0))
        if data.get("unconfirmed"):
            self._phase("failed", reason=data.get("reason", ""), unconfirmed=data["unconfirmed"])
            return
        if c is not None and c.state == "done" and j is not None and "pth" in c.results:
            self._phase("importing", cost=cost)
            pth, index = c.results["pth"], c.results.get("index")

            def job() -> None:
                try:
                    voice = self.importer(j, pth, index)
                    self._ev.emit("imported", {"voice": str(voice), "cost": cost})
                except Exception as e:
                    log.exception("importing the trained voice failed")
                    self._ev.emit("import_failed", {"reason": str(e) or type(e).__name__})

            threading.Thread(target=job, name="train-import", daemon=True).start()
            return
        if self._ended_reason.startswith("cancelled"):
            self._phase("cancelled", cost=cost)
            return
        reason = (c.error if c is not None and c.error else None) or data.get("reason") or "ended"
        self._phase("failed", reason=_plain(str(reason)), cost=cost)

    def _poll(self) -> None:
        s, c = self.session, self.client
        if s is None:
            return
        left = s.time_left_s()
        self.tick.emit(s.cost(), -1.0 if left is None else max(0.0, left))
        if c is None:
            return
        s.link_status(c.connected or c.finished)
        if c.state == "uploading" and self.phase != "uploading":
            self._phase("uploading")
        if c.state in ("training", "receiving") and self.phase != c.state:
            self._phase(c.state)
        if c.state == "uploading" and c.upload_total:
            self.status.emit("uploading", {"pct": 100.0 * c.uploaded / c.upload_total})
        elif c.state == "training" and self._last_progress(c):
            self.status.emit("training", dict(self.progress))
        if c.state == "done" and s.running and not self._ended_reason:
            self._ended_reason = "voice received"
            s.stop("voice received")
        elif c.state == "failed" and s.running and not self._ended_reason:
            self._ended_reason = "training failed"
            s.stop(c.error or "training failed")

    def _last_progress(self, c: TrainClient) -> bool:
        p = getattr(c, "last_progress", None)
        if p and p is not self.progress:
            self.progress = p
            return True
        return False


def _plain(reason: str) -> str:
    if "wrong session token" in reason:
        return "The cloud GPU refused the connection. Please try again."
    return reason
