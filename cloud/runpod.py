"""Runpod REST API v2 (https://api.runpod.io/v2), standard library only.

Docs used (read 2026-12-10): api-reference-v2 create/get/list/terminate pod, catalog/gpus,
pods/configuration/expose-ports. REST v1 was retired on 2026-11-15.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from cloud.provider import GpuPlan, PodInfo, PodSpec, ProviderError

log = logging.getLogger(__name__)

API = "https://api.runpod.io/v2"
# GPUs that can run the character in real time (enough VRAM and speed), cheapest first in UI.
SUITABLE_GPUS = (
    "NVIDIA GeForce RTX 4090",
    "NVIDIA GeForce RTX 5090",
    "NVIDIA L40S",
    "NVIDIA RTX 6000 Ada Generation",
    "NVIDIA GeForce RTX 3090",
    "NVIDIA L4",
)

Transport = Callable[
    [str, str, dict[str, str], bytes | None, float], tuple[int, dict[str, str], bytes]
]
"""(method, url, headers, body, timeout) -> (status, headers, body)."""


USER_AGENT = "AIPresenter/0.1 (+https://github.com/N64Mario/Aimodel)"


def urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float
) -> tuple[int, dict[str, str], bytes]:
    # Runpod's proxy (Cloudflare) refuses urllib's default "Python-urllib" agent with error 1010,
    # so the health check never saw the worker start (first real test, 2026-12-11).
    headers = {"User-Agent": USER_AGENT, **headers}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read() or b""


def proxy_url(pod_id: str, port: int) -> str:
    """Runpod's HTTPS proxy for a pod port, as a WebSocket URL."""
    return f"wss://{pod_id}-{port}.proxy.runpod.net"


class RunpodProvider:
    def __init__(
        self,
        api_key: str,
        *,
        transport: Transport = urllib_transport,
        timeout_s: float = 20.0,
        retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ProviderError("No Runpod API key. Add it in Settings → Cloud.", "auth")
        self._key = api_key
        self.transport, self.timeout_s, self.retries, self.sleep = (
            transport, timeout_s, retries, sleep,
        )  # fmt: skip

    def __repr__(self) -> str:  # never show the key
        return "RunpodProvider(api_key=***)"

    # --- HTTP -------------------------------------------------------------------------------

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None,
              ok: tuple[int, ...] = (200,)) -> Any:  # fmt: skip
        headers = {"Authorization": f"Bearer {self._key}", "Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        url = API + path
        last: ProviderError | None = None
        for attempt in range(self.retries + 1):
            try:
                status, hdrs, raw = self.transport(method, url, headers, data, self.timeout_s)
            except (OSError, TimeoutError) as e:
                last = ProviderError(f"Can't reach Runpod ({e}). Check the internet connection.",
                                     "network", retry=True)  # fmt: skip
            else:
                if status in ok:
                    return json.loads(raw) if raw else None
                last = _error(status, hdrs, raw)
                if status == 429:
                    wait = float(_header(hdrs, "Retry-After") or 2**attempt)
                    if attempt < self.retries:
                        self.sleep(min(wait, 30.0))
                    continue
            if not last.retry or attempt == self.retries:
                break
            self.sleep(min(2.0**attempt, 10.0))
        assert last is not None
        raise last

    # --- provider API -----------------------------------------------------------------------

    def plans(self) -> list[GpuPlan]:
        q = urllib.parse.urlencode({"include": "AVAILABILITY", "product": "POD", "cloud": "SECURE"})
        data = self._call("GET", f"/catalog/gpus?{q}")
        plans = []
        for g in data.get("gpus", []):
            gid = str(g.get("id", ""))
            if gid not in SUITABLE_GPUS:
                continue
            price = (g.get("price") or {}).get("secure")
            if price is None:
                continue
            avail = str(g.get("availability") or "UNKNOWN")
            name = str(g.get("name") or gid)
            plans.append(GpuPlan(gid, name, int(g.get("memory") or 0), float(price), avail))
        return sorted(plans, key=lambda pl: (not pl.available, pl.price_hr))

    def create(self, spec: PodSpec) -> PodInfo:
        body: dict[str, Any] = {
            "name": spec.name,
            "image": spec.image,
            "gpu": {"id": spec.gpu_id, "count": 1},
            "cloud": "SECURE",
            "disk": spec.disk_gb,
            "ports": [f"{spec.port}/http", *(f"{t}/tcp" for t in spec.tcp_ports)],
            "env": spec.env,
            # if the worker exits for any reason, Runpod deletes the pod (no restarts, no bill)
            "restarts": {"policy": "NEVER", "terminateOnExit": True},
        }
        if spec.stop_at:
            body["stopAt"] = spec.stop_at
        if spec.args:
            body["args"] = spec.args
        if spec.registry:
            body["registry"] = spec.registry
        if spec.data_centers:
            body["dataCenterIds"] = spec.data_centers
        if spec.volume_id:
            body["mounts"] = {"network": [{"volumeId": spec.volume_id, "path": spec.volume_path}]}
        return self._pod(self._call("POST", "/pods", body, ok=(200, 201)), spec.port)

    # --- storage (network volumes) -------------------------------------------------------------

    def data_centers(self) -> list[dict[str, Any]]:
        data = self._call("GET", "/catalog/datacenters?include=GPU_AVAILABILITY")
        return list((data or {}).get("dataCenters") or [])

    def volumes(self) -> list[dict[str, Any]]:
        return list((self._call("GET", "/network-volumes") or {}).get("networkVolumes") or [])

    def create_volume(self, name: str, size_gb: int, data_center: str) -> dict[str, Any]:
        body = {"name": name, "size": size_gb, "dataCenter": data_center, "type": "STANDARD"}
        return dict(self._call("POST", "/network-volumes", body, ok=(200, 201)))

    def delete_volume(self, volume_id: str) -> None:
        self._call("DELETE", f"/network-volumes/{urllib.parse.quote(volume_id)}",
                   ok=(200, 202, 204))  # fmt: skip

    def get(self, pod_id: str) -> PodInfo:
        return self._pod(self._call("GET", f"/pods/{urllib.parse.quote(pod_id)}"))

    def terminate(self, pod_id: str) -> None:
        try:
            self._call("DELETE", f"/pods/{urllib.parse.quote(pod_id)}", ok=(200, 202, 204))
        except ProviderError as e:
            if e.kind != "not_found":
                raise

    def list_pods(self) -> list[PodInfo]:
        out: list[PodInfo] = []
        cursor: str | None = None
        for _ in range(50):
            q = "" if cursor is None else "?" + urllib.parse.urlencode({"cursor": cursor})
            data = self._call("GET", f"/pods{q}")
            out.extend(self._pod(d) for d in data.get("pods", []))
            page = data.get("pagination") or {}
            cursor = page.get("nextCursor")
            if not page.get("hasNextPage") or not cursor:
                break
        return out

    def find_registry(self, name: str) -> str | None:
        try:
            data = self._call("GET", "/registries")
        except ProviderError as e:
            if e.kind in ("auth", "not_found"):
                return None  # key without secrets:read, or none saved: try the image as public
            raise
        for r in data.get("registries", []):
            if str(r.get("name", "")).lower() == name.lower():
                return str(r["id"])
        return None

    def health(self, pod: PodInfo) -> bool:
        if pod.url is None:
            return False
        url = pod.url.replace("wss://", "https://", 1).replace("ws://", "http://", 1) + "/health"
        try:
            status, _h, _b = self.transport("GET", url, {}, None, 10.0)
        except (OSError, TimeoutError):
            return False
        return status == 200

    def _pod(self, d: dict[str, Any], port: int | None = None) -> PodInfo:
        pid = str(d.get("id", ""))
        ports = d.get("ports") or []
        if port is None:
            port = next((int(str(x).split("/")[0]) for x in ports if str(x).endswith("/http")),
                        None)  # fmt: skip
        direct = None
        tcp = next((str(x).split("/")[0] for x in ports if str(x).endswith("/tcp")), None)
        # v2: live mapping in runtime.ports[] {private, public, type, ip} (GET /pods/{id} only)
        for rp in (d.get("runtime") or {}).get("ports") or []:
            if tcp and str(rp.get("private")) == tcp and rp.get("public") and rp.get("ip"):
                direct = f"wss://{rp['ip']}:{int(rp['public'])}"
        return PodInfo(
            direct_url=direct,
            id=pid,
            name=str(d.get("name", "")),
            status=str(d.get("status", "PROVISIONING")),  # type: ignore[arg-type]
            cost_hr=float(d.get("cost") or 0.0),
            url=proxy_url(pid, port) if pid and port else None,
        )


def _header(h: dict[str, str], name: str) -> str | None:
    return next((v for k, v in h.items() if k.lower() == name.lower()), None)


def _error(status: int, headers: dict[str, str], raw: bytes) -> ProviderError:
    """Runpod problem+json -> a message a user can act on (never includes the key)."""
    detail = ""
    try:
        body = json.loads(raw) if raw else {}
        detail = str(body.get("detail") or body.get("title") or "")
    except ValueError:
        detail = raw[:200].decode(errors="replace")
    low = detail.lower()
    if status in (401, 403):
        return ProviderError("Runpod didn't accept the API key. Check it in Settings → Cloud "
                             "(it needs read and write access to pods).", "auth")  # fmt: skip
    if status == 404:
        return ProviderError("Runpod has no such pod.", "not_found")
    if status == 429:
        return ProviderError("Runpod is busy (too many requests).", "rate_limit", retry=True)
    if status == 400 and any(w in low for w in ("capacity", "available", "no gpu", "stock")):
        return ProviderError("That GPU is sold out right now. Pick another one.", "no_capacity")
    if status == 402 or "balance" in low or "insufficient" in low:
        return ProviderError("Your Runpod balance is too low. Add credit on runpod.io.", "other")
    if status >= 500:
        return ProviderError(f"Runpod had a problem ({status}). Try again in a minute.", "network",
                             retry=True)  # fmt: skip
    return ProviderError(f"Runpod said: {detail or status}", "other")
