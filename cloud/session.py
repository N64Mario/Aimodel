"""One cloud session: create the pod, wait for the worker, watch it, and ALWAYS terminate it.

States (docs/ARCHITECTURE.md §5):
    creating -> booting -> connected -> (warning) -> stopping -> ended
                                     \\-> lost -> connected | stopping
    any error -> stopping -> failed

Every path ends in ``_terminate_confirmed()``: the pod is deleted and a follow-up ``get``
shows it gone. If that can't be confirmed (no internet), the pod stays in the
``PodRegistry`` file and ``cleanup_leftovers`` deals with it at the next app start; the
worker's watchdog and Runpod's ``stopAt`` are the last two nets.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cloud.provider import POD_PREFIX, GpuProvider, PodInfo, PodSpec, ProviderError
from common.config import CloudConfig
from engine.cloud import protocol as p

log = logging.getLogger(__name__)

OnEvent = Callable[[str, dict[str, Any]], None]


class PodRegistry:
    """Pods this app created and hasn't confirmed terminated (survives crashes)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {"pods": []}
        except (OSError, ValueError):
            return {"pods": []}

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, pod_id: str, name: str) -> None:
        with self._lock:
            data = self._read()
            data["pods"] = [x for x in data["pods"] if x.get("id") != pod_id]
            data["pods"].append({"id": pod_id, "name": name, "t": time.time()})
            self._write(data)

    def remove(self, pod_id: str) -> None:
        with self._lock:
            data = self._read()
            data["pods"] = [x for x in data["pods"] if x.get("id") != pod_id]
            self._write(data)

    def ids(self) -> list[str]:
        with self._lock:
            return [str(x["id"]) for x in self._read()["pods"] if x.get("id")]


def terminate_confirmed(
    provider: GpuProvider,
    pod_id: str,
    *,
    attempts: int = 8,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Delete the pod and check it is gone. Retries through network trouble."""
    for i in range(attempts):
        try:
            provider.terminate(pod_id)
            try:
                if provider.get(pod_id).gone:
                    return True
            except ProviderError as e:
                if e.kind == "not_found":
                    return True
                raise
        except ProviderError as e:
            if e.kind == "auth":
                log.error("terminate %s: %s", pod_id, e)
                return False  # retrying won't help; the registry keeps it for later
            log.warning("terminate %s attempt %d: %s", pod_id, i + 1, e)
        sleep(min(2.0 * (i + 1), 15.0))
    return False


def cleanup_leftovers(provider: GpuProvider, registry: PodRegistry) -> list[str]:
    """Terminate pods left over from a crash: ours by registry or by name. Returns their ids."""
    known = set(registry.ids())
    done = []
    for pod in provider.list_pods():
        ours = pod.id in known or pod.name.startswith(POD_PREFIX)
        if not ours:
            continue
        if pod.gone or terminate_confirmed(provider, pod.id):
            registry.remove(pod.id)
            if not pod.gone:
                done.append(pod.id)
                log.warning("terminated a leftover cloud pod %s", pod.id)
        known.discard(pod.id)
    for pid in known:  # in the registry but not listed: already gone
        registry.remove(pid)
    return done


def check_key(provider: GpuProvider) -> tuple[bool, str]:
    """Try a saved key without spending money: read the GPU list and the account's pods."""
    try:
        plans = provider.plans()
        provider.list_pods()
    except ProviderError as e:
        if e.kind == "auth":
            return False, ("Runpod didn't accept this key, or it can't see pods. Make a new key "
                           "with Read/Write access to Pods.")  # fmt: skip
        return False, str(e)
    free = sum(1 for pl in plans if pl.available)
    return True, (f"The key can read your account: {free} suitable graphics card types are "
                  "available right now. Renting a GPU also needs write access: if Go live says "
                  "the key wasn't accepted, make a key with Read/Write access.")  # fmt: skip


def rfc3339(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class CloudSession:
    def __init__(
        self,
        provider: GpuProvider,
        cfg: CloudConfig,
        *,
        image: str,
        gpu_ids: list[str],
        storage: tuple[str, str, str] | None = None,
        registry: PodRegistry,
        on_event: OnEvent | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        poll_s: float = 3.0,
        boot_timeout_s: float = 1500.0,
        status_every_s: float = 20.0,
        tick_s: float = 1.0,
    ) -> None:
        if not gpu_ids:
            raise ValueError("no GPU chosen")
        self.provider, self.cfg, self.image, self.gpu_ids = provider, cfg, image, gpu_ids
        self.storage = storage
        """(volume id, data center, small image) or None."""
        self.used_storage = False
        self.registry = registry
        self.on_event = on_event or (lambda kind, data: None)
        self.clock, self.wall, self.sleep = clock, wall, sleep
        self.poll_s, self.boot_timeout_s, self.status_every_s = (
            poll_s,
            boot_timeout_s,
            status_every_s,
        )
        self.tick_s = tick_s
        self.token = secrets.token_urlsafe(32)
        self.name = POD_PREFIX + secrets.token_hex(4)
        self.state = "idle"
        self.reason = ""
        self.pod: PodInfo | None = None
        self.created_at: float | None = None
        self.ended_at: float | None = None
        self.confirmed_stopped = False
        self._stop = threading.Event()
        self._stop_reason = ""
        self._link_ok_at: float | None = None
        self._link_ok = True
        self._warned = False
        self._thread: threading.Thread | None = None

    def __repr__(self) -> str:  # never show the token
        return f"CloudSession({self.name}, state={self.state})"

    # --- public -----------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="cloud-session", daemon=True)
        self._thread.start()

    def stop(self, reason: str = "stopped by you", wait_s: float | None = None) -> None:
        if not self._stop.is_set():
            self._stop_reason = reason
            self._stop.set()
        if wait_s is not None and self._thread is not None:
            self._thread.join(wait_s)

    def link_status(self, ok: bool) -> None:
        """Called by the app about once a second: are the engines connected to the worker?"""
        now = self.clock()
        if ok:
            self._link_ok_at = now
        self._link_ok = ok

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def cost(self) -> float:
        if self.pod is None or self.created_at is None:
            return 0.0
        end = self.ended_at if self.ended_at is not None else self.clock()
        return self.pod.cost_hr * max(0.0, end - self.created_at) / 3600.0

    def time_left_s(self) -> float | None:
        if self.created_at is None:
            return None
        return self.cfg.max_session_minutes * 60 - (self.clock() - self.created_at)

    # --- worker thread ----------------------------------------------------------------------

    def _connect_info(self) -> dict[str, Any]:
        assert self.pod is not None
        info: dict[str, Any] = {"url": self.pod.url, "token": self.token}
        if self.pod.direct_url and getattr(self, "cert_pem", None):
            info["direct"], info["cert"] = self.pod.direct_url, self.cert_pem
        return info

    def _set(self, state: str, **data: Any) -> None:
        self.state = state
        try:
            self.on_event(state, data)
        except Exception:  # an app bug must never stop the pod from being terminated
            log.exception("cloud event handler failed (%s)", state)

    def _run(self) -> None:
        try:
            self._create()
            if not self._stop.is_set():
                self._boot()
            if not self._stop.is_set():
                self._watch()
            self.reason = self._stop_reason or "ended"
        except Exception as e:
            log.exception("cloud session failed")
            self.reason = str(e) or type(e).__name__
            self._set("stopping", reason=self.reason, error=True)
            self._finish(failed=True)
            return
        self._set("stopping", reason=self.reason)
        self._finish(failed=False)

    def _create(self) -> None:
        self._set("creating")
        deadline = self.wall() + self.cfg.max_session_minutes * 60 + 120
        from engine.cloud.tls import make_cert

        self.cert_pem, key_pem = make_cert()
        env = {
            p.TLS_CERT_ENV: self.cert_pem,
            p.TLS_KEY_ENV: key_pem,
            p.TOKEN_ENV: self.token,
            p.DEADLINE_ENV: str(int(deadline)),
            p.IDLE_ENV: str(self.cfg.connection_lost_grace_seconds),
        }
        registry = self.provider.find_registry(self.cfg.registry_name)
        last: ProviderError | None = None
        # with storage: the small image in the storage's data center first, then the full image
        # anywhere (the storage's data center may have no suitable GPU free)
        attempts: list[tuple[str, PodSpec]] = []
        if self.storage is not None:
            vol, dc, lite = self.storage
            attempts += [(gpu, PodSpec(self.name, lite, gpu, {**env, "AIP_VOLUME": "/workspace"},
                                       p.PORT, stop_at=rfc3339(deadline + 600),
                                       registry=registry, data_centers=[dc], volume_id=vol,
                                       tcp_ports=[p.DIRECT_PORT]))
                         for gpu in self.gpu_ids]  # fmt: skip
        attempts += [(gpu, PodSpec(self.name, self.image, gpu, env, p.PORT,
                                   stop_at=rfc3339(deadline + 600), registry=registry,
                                   tcp_ports=[p.DIRECT_PORT]))
                     for gpu in self.gpu_ids]  # fmt: skip
        for gpu, spec in attempts:
            if self._stop.is_set():
                return
            try:
                pod = self.provider.create(spec)
            except ProviderError as e:
                if e.kind == "no_capacity":
                    last = e
                    log.info("%s sold out%s, trying the next option", gpu,
                             " at the storage" if spec.volume_id else "")  # fmt: skip
                    continue
                raise
            # from here on this pod costs money: remember it before anything else can fail
            self.pod = pod
            self.created_at = self.clock()
            self.registry.add(pod.id, pod.name)
            self.used_storage = spec.volume_id is not None
            self._set("booting", gpu=gpu, cost_hr=pod.cost_hr, storage=self.used_storage)
            return
        raise last or ProviderError("No GPU available right now.", "no_capacity")

    def _boot(self) -> None:
        assert self.pod is not None
        # never past the user's own limit (it counts from renting: start-up time is paid too)
        cap = self.cfg.max_session_minutes * 60 - 60
        end = self.clock() + max(60.0, min(self.boot_timeout_s, cap))
        while not self._stop.is_set():
            pod = self.provider.get(self.pod.id)
            self.pod = pod
            if pod.status in ("EXITED", "ERROR", "TERMINATED"):
                raise ProviderError(f"The cloud GPU stopped while starting ({pod.status}).")
            if pod.status == "RUNNING" and self.provider.health(pod):
                self._link_ok_at = self.clock()
                self._set("connected", **self._connect_info())
                return
            if self.clock() > end:
                if cap < self.boot_timeout_s:
                    raise ProviderError(
                        "The cloud GPU didn't finish starting within your time limit "
                        f"({self.cfg.max_session_minutes} min). A first start can take up to "
                        "20 minutes: raise the limit in Settings → Cloud GPU and try again."
                    )
                raise ProviderError("The cloud GPU took too long to start.")
            self._stop.wait(self.poll_s)

    def _watch(self) -> None:
        assert self.pod is not None
        next_status = self.clock() + self.status_every_s
        lost = False
        while not self._stop.wait(self.tick_s):
            now = self.clock()
            left = self.time_left_s() or 0.0
            if left <= 0:
                self._stop_reason = "time limit reached"
                return
            if not self._warned and left <= self.cfg.warn_before_stop_minutes * 60:
                self._warned = True
                self._set("warning", seconds_left=left)
            since_ok = now - (self._link_ok_at or now)
            if not self._link_ok and since_ok > 3 and not lost:
                lost = True
                self._set("lost")
            elif self._link_ok and lost:
                lost = False
                self._set("connected", **self._connect_info())
            if lost and since_ok > self.cfg.connection_lost_grace_seconds:
                self._stop_reason = "connection to the cloud GPU lost"
                return
            if now >= next_status:
                next_status = now + self.status_every_s
                try:
                    pod = self.provider.get(self.pod.id)
                except ProviderError as e:
                    if e.kind == "not_found":
                        self._stop_reason = "the cloud GPU was stopped by Runpod"
                        return
                    log.warning("pod status check failed: %s", e)
                    continue
                if pod.status != "RUNNING":
                    self._stop_reason = f"the cloud GPU stopped ({pod.status})"
                    return

    def _finish(self, failed: bool) -> None:
        pod = self.pod
        self.ended_at = self.clock()
        if pod is None:
            self.confirmed_stopped = True
            self._set("failed" if failed else "ended", reason=self.reason, cost=0.0)
            return
        ok = terminate_confirmed(self.provider, pod.id, sleep=self.sleep)
        self.confirmed_stopped = ok
        if ok:
            self.registry.remove(pod.id)
            self._set("failed" if failed else "ended", reason=self.reason, cost=self.cost())
        else:
            self.reason = (
                f"Could not confirm the cloud GPU stopped. Open runpod.io → Pods and terminate "
                f"pod {pod.id} if it is still there. (The app will also try again next start.)"
            )
            self._set("failed", reason=self.reason, cost=self.cost(), unconfirmed=pod.id)
