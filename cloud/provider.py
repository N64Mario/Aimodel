"""GPU cloud provider interface (Runpod now, others later) and its data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

PodStatus = Literal["PROVISIONING", "STARTING", "RUNNING", "EXITED", "ERROR", "TERMINATED"]
POD_PREFIX = "aip-presenter-"
"""Every pod the app makes is named like this, so crash recovery never touches other pods."""


@dataclass(frozen=True)
class GpuPlan:
    id: str
    """Provider's GPU type id (Runpod: e.g. "NVIDIA GeForce RTX 4090")."""
    name: str
    vram_gb: int
    price_hr: float
    """USD per hour for one GPU."""
    availability: str = "UNKNOWN"
    """NONE | LOW | MEDIUM | HIGH | UNKNOWN"""

    @property
    def available(self) -> bool:
        return self.availability in ("LOW", "MEDIUM", "HIGH", "UNKNOWN")


@dataclass(frozen=True)
class PodSpec:
    name: str
    image: str
    gpu_id: str
    env: dict[str, str]
    port: int
    disk_gb: int = 40
    stop_at: str | None = None
    """RFC 3339 time at which the provider stops the pod by itself (last safety net)."""
    args: str | None = None
    registry: str | None = None
    """Provider's id of a saved registry login, for a private image."""
    data_centers: list[str] = field(default_factory=list)
    volume_id: str | None = None
    """Runpod network volume to mount (must be in the pod's data center)."""
    volume_path: str = "/workspace"
    tcp_ports: list[int] = field(default_factory=list)
    """Extra ports exposed straight on the pod's public IP (no proxy)."""


@dataclass(frozen=True)
class PodInfo:
    id: str
    name: str
    status: PodStatus
    cost_hr: float
    url: str | None = None
    """Base WebSocket URL of the worker (``wss://...``), once known."""
    direct_url: str | None = None
    """``wss://ip:port`` straight to the pod (public IP + TCP port), if the provider gives one."""

    @property
    def gone(self) -> bool:
        return self.status == "TERMINATED"


class ProviderError(RuntimeError):
    """Something the provider said no to, in words for the user.

    ``kind``: "auth" (bad key), "no_capacity" (GPU sold out), "not_found", "rate_limit",
    "network", "other". ``retry`` says whether trying again later can help.
    """

    def __init__(self, message: str, kind: str = "other", retry: bool = False) -> None:
        super().__init__(message)
        self.kind, self.retry = kind, retry


class GpuProvider(Protocol):
    def plans(self) -> list[GpuPlan]: ...
    def create(self, spec: PodSpec) -> PodInfo: ...
    def get(self, pod_id: str) -> PodInfo:
        """Raises ``ProviderError(kind="not_found")`` if the pod no longer exists."""
        ...

    def terminate(self, pod_id: str) -> None:
        """Delete the pod. Not finding it counts as success."""
        ...

    def list_pods(self) -> list[PodInfo]: ...
    def find_registry(self, name: str) -> str | None:
        """Id of the saved registry login called ``name`` (case ignored), or ``None``."""
        ...

    def health(self, pod: PodInfo) -> bool:
        """True once the worker inside the pod answers."""
        ...
