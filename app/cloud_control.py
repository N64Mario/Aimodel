"""Cloud GPU for the app: rent, watch, and ALWAYS stop (docs/CLOUD.md).

Owns at most one ``CloudSession``. Everything slow (Runpod calls) runs on background threads;
their results come back to the Qt thread through queued signals, so pages never block.
The pod is stopped when the user stops, when the app closes (also via ``atexit``), and by the
session's own limits; pods left over from a crash are cleaned up at the next start.
"""

from __future__ import annotations

import atexit
import logging
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from cloud.provider import GpuPlan, ProviderError
from cloud.session import CloudSession, PodRegistry, check_key, cleanup_leftovers
from common.config import CloudConfig

log = logging.getLogger(__name__)


def make_provider() -> Any:
    from cloud.keys import get_runpod_key
    from cloud.runpod import RunpodProvider

    return RunpodProvider(get_runpod_key() or "")


class CloudControl(QObject):
    stateChanged = Signal(str, dict)  # session state, data (reason, cost, url, …)
    tick = Signal(float, float)  # cost so far (USD), seconds left
    plansReady = Signal(list, str)  # [GpuPlan], error text ("" = ok)
    leftoversCleaned = Signal(list)  # pod ids terminated at start-up
    keyTested = Signal(bool, str)  # works?, plain message
    storageDone = Signal(str, str, str)  # volume id ("" = none), data center, error ("" = ok)
    _storage = Signal(str, str, str)
    _key = Signal(bool, str)
    _event = Signal(str, dict)
    _plans = Signal(list, str)
    _leftovers = Signal(list)

    def __init__(self, data_dir: Path, parent: QObject | None = None,
                 provider_factory: Any = make_provider) -> None:  # fmt: skip
        super().__init__(parent)
        self.registry = PodRegistry(data_dir / "cloud_pods.json")
        self.provider_factory = provider_factory
        self.session: CloudSession | None = None
        self.session_options: dict[str, Any] = {}  # tests: faster polling
        self._event.connect(self._on_event, Qt.ConnectionType.QueuedConnection)
        self._plans.connect(self.plansReady, Qt.ConnectionType.QueuedConnection)
        self._leftovers.connect(self.leftoversCleaned, Qt.ConnectionType.QueuedConnection)
        self._key.connect(self.keyTested, Qt.ConnectionType.QueuedConnection)
        self._storage.connect(self.storageDone, Qt.ConnectionType.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        atexit.register(self._atexit)

    # --- session ----------------------------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.session is not None and self.session.running

    def start(self, cfg: CloudConfig, gpu_ids: list[str]) -> None:
        """Rent a GPU; raises ``ProviderError`` right away if there is no usable key."""
        if self.active:
            return
        provider = self.provider_factory()
        self.session = CloudSession(
            provider, cfg, image=cfg.image, gpu_ids=gpu_ids, registry=self.registry,
            storage=(
                (cfg.storage_volume_id, cfg.storage_data_center, cfg.lite_image)
                if cfg.storage_volume_id and cfg.storage_data_center else None
            ),
            on_event=lambda state, data: self._event.emit(state, dict(data)),
            **self.session_options,
        )  # fmt: skip
        self.session.start()
        self._timer.start()

    def stop(self, reason: str = "stopped by you") -> None:
        if self.session is not None:
            self.session.stop(reason)

    def report_link(self, ok: bool) -> None:
        if self.session is not None:
            self.session.link_status(ok)

    def shutdown(self, wait_s: float = 45.0) -> None:
        """App is closing: stop the pod and wait until Runpod confirms it is gone."""
        self._timer.stop()
        s = self.session
        if s is not None and s.running:
            log.info("closing: stopping the cloud GPU")
            s.stop("the app was closed", wait_s=wait_s)

    def _atexit(self) -> None:
        s = self.session
        if s is not None and s.running:
            s.stop("the app was closed", wait_s=45.0)

    def _on_event(self, state: str, data: dict[str, Any]) -> None:
        if state in ("ended", "failed"):
            self._timer.stop()
        self.stateChanged.emit(state, data)

    def _tick(self) -> None:
        s = self.session
        if s is None:
            return
        left = s.time_left_s()
        self.tick.emit(s.cost(), -1.0 if left is None else max(0.0, left))

    # --- background jobs ----------------------------------------------------------------------

    def load_plans(self) -> None:
        def job() -> None:
            try:
                plans: list[GpuPlan] = self.provider_factory().plans()
                self._plans.emit(plans, "")
            except ProviderError as e:
                self._plans.emit([], str(e))
            except Exception as e:
                log.exception("loading GPU prices failed")
                self._plans.emit([], f"Could not load prices: {e}")

        threading.Thread(target=job, name="cloud-plans", daemon=True).start()

    def set_up_storage(self) -> None:
        """Create the Runpod storage that keeps the AI installed (fast starts)."""

        def job() -> None:
            from cloud import storage

            try:
                vid, dc = storage.set_up(self.provider_factory())
                self._storage.emit(vid, dc, "")
            except Exception as e:
                log.exception("storage set-up failed")
                self._storage.emit("", "", str(e) or type(e).__name__)

        threading.Thread(target=job, name="cloud-storage", daemon=True).start()

    def remove_storage(self, volume_id: str) -> None:
        def job() -> None:
            from cloud import storage

            try:
                storage.remove(self.provider_factory(), volume_id)
                self._storage.emit("", "", "")
            except Exception as e:
                log.exception("storage removal failed")
                self._storage.emit(volume_id, "", str(e) or type(e).__name__)

        threading.Thread(target=job, name="cloud-storage", daemon=True).start()

    def test_key(self) -> None:
        def job() -> None:
            try:
                ok, msg = check_key(self.provider_factory())
            except ProviderError as e:
                ok, msg = False, str(e)
            except Exception as e:
                log.exception("key test failed")
                ok, msg = False, f"Could not test the key: {type(e).__name__}"
            self._key.emit(ok, msg)

        threading.Thread(target=job, name="cloud-key-test", daemon=True).start()

    def cleanup_async(self) -> None:
        """Terminate our pods left over from a crash (needs a saved key; quiet otherwise)."""

        def job() -> None:
            try:
                done = cleanup_leftovers(self.provider_factory(), self.registry)
            except ProviderError as e:
                if self.registry.ids():
                    log.warning("leftover cloud pods not checked: %s", e)
                return
            except Exception:
                log.exception("leftover cleanup failed")
                return
            if done:
                self._leftovers.emit(done)

        threading.Thread(target=job, name="cloud-cleanup", daemon=True).start()


def gpu_order(preferred: str | None) -> list[str]:
    """The user's GPU first, then the other suitable ones (used if it is sold out)."""
    from cloud.runpod import SUITABLE_GPUS

    rest = [g for g in SUITABLE_GPUS if g != preferred]
    return [preferred, *rest] if preferred else rest
