"""In-memory GPU provider for tests: pods, prices and every kind of failure on demand."""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field, replace

from cloud.provider import GpuPlan, PodInfo, PodSpec, ProviderError


@dataclass
class FakeProvider:
    plan_list: list[GpuPlan] = field(default_factory=lambda: [
        GpuPlan("NVIDIA GeForce RTX 4090", "RTX 4090", 24, 0.69, "HIGH"),
        GpuPlan("NVIDIA L40S", "L40S", 48, 0.86, "LOW"),
    ])  # fmt: skip
    sold_out: set[str] = field(default_factory=set)
    sold_out_storage: bool = False
    """No GPU free in the storage's data center (pods with a volume are refused)."""
    create_error: ProviderError | None = None
    boot_polls: int = 2
    """``get`` returns STARTING this many times before RUNNING."""
    healthy_after: int = 1
    get_errors: int = 0
    """The next N ``get`` calls fail with a network error."""
    terminate_errors: int = 0
    """The next N ``terminate`` calls fail with a network error."""
    terminate_never_works: bool = False
    registries: dict[str, str] = field(default_factory=dict)
    """Saved registry logins: name -> id."""
    pods: dict[str, PodInfo] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)
    specs: list[PodSpec] = field(default_factory=list)
    _polls: dict[str, int] = field(default_factory=dict)
    _health: dict[str, int] = field(default_factory=dict)
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def plans(self) -> list[GpuPlan]:
        return list(self.plan_list)

    def create(self, spec: PodSpec) -> PodInfo:
        with self._lock:
            self.calls.append(f"create {spec.gpu_id}")
            if self.create_error is not None:
                raise self.create_error
            if spec.gpu_id in self.sold_out or (self.sold_out_storage and spec.volume_id):
                raise ProviderError("sold out", "no_capacity")
            self.specs.append(spec)
            price = next((pl.price_hr for pl in self.plan_list if pl.id == spec.gpu_id), 1.0)
            pid = f"pod{next(self._ids)}"
            direct = "wss://10.0.0.1:40123" if spec.tcp_ports else None
            pod = PodInfo(pid, spec.name, "PROVISIONING", price, f"wss://{pid}-{spec.port}.test",
                          direct_url=direct)  # fmt: skip
            self.pods[pid] = pod
            return pod

    def get(self, pod_id: str) -> PodInfo:
        with self._lock:
            self.calls.append(f"get {pod_id}")
            if self.get_errors > 0:
                self.get_errors -= 1
                raise ProviderError("network down", "network", retry=True)
            pod = self.pods.get(pod_id)
            if pod is None:
                raise ProviderError("no such pod", "not_found")
            if pod.status in ("PROVISIONING", "STARTING"):
                n = self._polls.get(pod_id, 0) + 1
                self._polls[pod_id] = n
                pod = replace(pod, status="RUNNING" if n > self.boot_polls else "STARTING")
                self.pods[pod_id] = pod
            return pod

    def terminate(self, pod_id: str) -> None:
        with self._lock:
            self.calls.append(f"terminate {pod_id}")
            if self.terminate_never_works:
                raise ProviderError("network down", "network", retry=True)
            if self.terminate_errors > 0:
                self.terminate_errors -= 1
                raise ProviderError("network down", "network", retry=True)
            if pod_id in self.pods:
                self.pods[pod_id] = replace(self.pods[pod_id], status="TERMINATED")

    def list_pods(self) -> list[PodInfo]:
        with self._lock:
            return list(self.pods.values())

    def find_registry(self, name: str) -> str | None:
        return next((i for n, i in self.registries.items() if n.lower() == name.lower()), None)

    def health(self, pod: PodInfo) -> bool:
        with self._lock:
            n = self._health.get(pod.id, 0) + 1
            self._health[pod.id] = n
            return n > self.healthy_after

    # test helpers
    def running(self) -> list[str]:
        return [p.id for p in self.pods.values() if p.status != "TERMINATED"]

    def kill(self, pod_id: str, status: str = "EXITED") -> None:
        with self._lock:
            self.pods[pod_id] = replace(self.pods[pod_id], status=status)  # type: ignore[arg-type]
