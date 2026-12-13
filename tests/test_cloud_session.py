"""Cloud session (Phase 6): the pod is ALWAYS terminated, on every path. No network used."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from cloud.fake import FakeProvider
from cloud.provider import POD_PREFIX, PodInfo, ProviderError
from cloud.runpod import RunpodProvider, proxy_url
from cloud.session import CloudSession, PodRegistry, cleanup_leftovers, terminate_confirmed
from common.config import CloudConfig
from engine.cloud import protocol as p


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _session(provider: FakeProvider, tmp_path: Path, **kw: Any) -> tuple[CloudSession, list[str]]:
    events: list[str] = []
    cfg = kw.pop("cfg", CloudConfig(max_session_minutes=10, warn_before_stop_minutes=2,
                                    connection_lost_grace_seconds=10))  # fmt: skip
    s = CloudSession(
        provider, cfg,
        image="ghcr.io/example/worker:1",
        gpu_ids=kw.pop("gpu_ids", ["NVIDIA GeForce RTX 4090", "NVIDIA L40S"]),
        registry=PodRegistry(tmp_path / "cloud_pods.json"),
        on_event=lambda kind, data: events.append(kind),
        sleep=lambda s: None,
        poll_s=0.01, status_every_s=0.05, tick_s=0.01,
        **kw,
    )  # fmt: skip
    return s, events


def _wait(cond: Any, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _ended(s: CloudSession) -> bool:
    return s.state in ("ended", "failed") and not s.running


def test_normal_session_connects_then_stops(tmp_path: Path) -> None:
    fake = FakeProvider()
    s, events = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: s.state == "connected")
    assert fake.running() == ["pod1"]
    assert s.registry.ids() == ["pod1"]  # remembered while it costs money
    s.stop(wait_s=5)
    assert _ended(s) and s.state == "ended" and s.confirmed_stopped
    assert fake.running() == []
    assert s.registry.ids() == []
    assert events[:3] == ["creating", "booting", "connected"] and events[-1] == "ended"


def test_pod_spec_carries_every_safety_net(tmp_path: Path) -> None:
    fake = FakeProvider()
    wall = 1_800_000_000.0
    s, _ = _session(fake, tmp_path, wall=lambda: wall)
    s.start()
    assert _wait(lambda: s.state == "connected")
    s.stop(wait_s=5)
    spec = fake.specs[0]
    assert spec.name.startswith(POD_PREFIX)
    assert spec.env[p.TOKEN_ENV] == s.token and len(s.token) >= 32
    deadline = int(spec.env[p.DEADLINE_ENV])
    assert deadline == int(wall + 10 * 60 + 120)
    assert spec.env[p.IDLE_ENV] == "10"
    assert spec.stop_at is not None and spec.stop_at.endswith("Z")
    assert s.token not in repr(s)


def test_saved_registry_login_is_used_for_the_image(tmp_path: Path) -> None:
    fake = FakeProvider(registries={"GHCR": "reg42"})
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: s.state == "connected")
    s.stop(wait_s=5)
    assert fake.specs[0].registry == "reg42"


def test_runpod_registry_lookup() -> None:
    rp, _ = _rp(
        [(200, {"registries": [{"id": "r1", "name": "other"}, {"id": "r2", "name": "ghcr"}]})]
    )
    assert rp.find_registry("GHCR") == "r2"
    rp, _ = _rp([(403, {"title": "Forbidden"})])
    assert rp.find_registry("ghcr") is None  # key can't read logins: try the image as public


def test_sold_out_gpu_falls_back_to_the_next(tmp_path: Path) -> None:
    fake = FakeProvider(sold_out={"NVIDIA GeForce RTX 4090"})
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: s.state == "connected")
    assert fake.specs[0].gpu_id == "NVIDIA L40S"
    s.stop(wait_s=5)
    assert fake.running() == []


def test_everything_sold_out_fails_without_a_pod(tmp_path: Path) -> None:
    fake = FakeProvider(sold_out={"NVIDIA GeForce RTX 4090", "NVIDIA L40S"})
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: _ended(s))
    assert s.state == "failed" and "sold out" in s.reason
    assert fake.pods == {} and s.cost() == 0.0


def test_bad_key_fails_cleanly(tmp_path: Path) -> None:
    fake = FakeProvider(create_error=ProviderError("bad key", "auth"))
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: _ended(s))
    assert s.state == "failed" and fake.pods == {}


def test_stop_while_booting_still_terminates(tmp_path: Path) -> None:
    fake = FakeProvider(boot_polls=10**9)  # never finishes starting
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: s.state == "booting")
    s.stop(wait_s=5)
    assert _ended(s) and fake.running() == []


def test_pod_dying_while_booting_is_terminated(tmp_path: Path) -> None:
    fake = FakeProvider(boot_polls=10**9)
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: s.state == "booting")
    fake.kill("pod1", "ERROR")
    assert _wait(lambda: _ended(s))
    assert s.state == "failed" and fake.running() == []


def test_boot_timeout_terminates(tmp_path: Path) -> None:
    clock = Clock()
    fake = FakeProvider(boot_polls=10**9)
    s, _ = _session(fake, tmp_path, clock=clock, boot_timeout_s=60)
    s.start()
    assert _wait(lambda: s.state == "booting")
    clock.t += 61
    assert _wait(lambda: _ended(s))
    assert s.state == "failed" and "too long" in s.reason and fake.running() == []


def test_start_up_never_runs_past_the_users_time_limit(tmp_path: Path) -> None:
    # a first start can take ~20 min; with a 10-minute limit the app stops at the limit and
    # says to raise it (start-up time is paid too)
    clock = Clock()
    fake = FakeProvider(boot_polls=10**9)
    s, _ = _session(fake, tmp_path, clock=clock)  # default 1500 s start-up time
    s.start()
    assert _wait(lambda: s.state == "booting")
    clock.t += 9 * 60 + 1
    assert _wait(lambda: _ended(s))
    assert s.state == "failed" and "time limit (10 min)" in s.reason and fake.running() == []


def test_time_limit_warns_then_stops(tmp_path: Path) -> None:
    clock = Clock()
    fake = FakeProvider()
    s, events = _session(fake, tmp_path, clock=clock)
    s.start()
    assert _wait(lambda: s.state == "connected")
    s.link_status(True)
    clock.t += 8.5 * 60  # 1.5 min left: inside the 2 min warning
    assert _wait(lambda: "warning" in events)
    clock.t += 2 * 60
    assert _wait(lambda: _ended(s))
    assert s.state == "ended" and s.reason == "time limit reached" and fake.running() == []
    assert s.cost() == pytest.approx(0.69 * 10.5 / 60, rel=0.01)


def test_lost_connection_stops_after_grace(tmp_path: Path) -> None:
    clock = Clock()
    fake = FakeProvider()
    s, _ = _session(fake, tmp_path, clock=clock)
    s.start()
    assert _wait(lambda: s.state == "connected")
    s.link_status(True)
    s.link_status(False)
    clock.t += 5
    assert _wait(lambda: s.state == "lost")
    s.link_status(True)  # came back
    assert _wait(lambda: s.state == "connected")
    s.link_status(False)
    clock.t += 11
    assert _wait(lambda: _ended(s))
    assert "lost" in s.reason and fake.running() == []


def test_pod_stopped_by_provider_ends_session(tmp_path: Path) -> None:
    fake = FakeProvider()
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: s.state == "connected")
    s.link_status(True)
    fake.kill("pod1")
    assert _wait(lambda: _ended(s))
    assert "stopped" in s.reason and fake.running() == []


def test_crash_inside_the_session_still_terminates(tmp_path: Path) -> None:
    class Buggy(FakeProvider):
        def health(self, pod: PodInfo) -> bool:
            raise RuntimeError("unexpected bug")

    fake = Buggy()
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: _ended(s))
    assert s.state == "failed" and fake.running() == []


def test_broken_event_handler_cannot_skip_the_stop(tmp_path: Path) -> None:
    fake = FakeProvider()
    s, _ = _session(fake, tmp_path)

    def boom(state: str, data: dict[str, Any]) -> None:
        raise RuntimeError("app bug")

    s.on_event = boom
    s.start()
    assert _wait(lambda: s.state == "connected")
    s.stop(wait_s=5)
    assert s.state == "ended" and fake.running() == []


def test_terminate_retries_through_network_trouble(tmp_path: Path) -> None:
    fake = FakeProvider(terminate_errors=3)
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: s.state == "connected")
    s.stop(wait_s=5)
    assert s.state == "ended" and fake.running() == []
    assert sum(c.startswith("terminate") for c in fake.calls) == 4


def test_unconfirmed_stop_is_reported_and_remembered(tmp_path: Path) -> None:
    fake = FakeProvider()
    s, _ = _session(fake, tmp_path)
    s.start()
    assert _wait(lambda: s.state == "connected")
    fake.terminate_never_works = True
    s.stop(wait_s=5)
    assert s.state == "failed" and not s.confirmed_stopped
    assert "pod1" in s.reason  # tells the user exactly which pod to check
    assert s.registry.ids() == ["pod1"]  # next app start will try again
    fake.terminate_never_works = False
    assert cleanup_leftovers(fake, s.registry) == ["pod1"]
    assert fake.running() == [] and s.registry.ids() == []


def test_cleanup_only_touches_our_pods(tmp_path: Path) -> None:
    fake = FakeProvider()
    fake.pods["mine"] = PodInfo("mine", POD_PREFIX + "abcd", "RUNNING", 0.69)
    fake.pods["users"] = PodInfo("users", "my-own-training-pod", "RUNNING", 2.0)
    fake.pods["noted"] = PodInfo("noted", "renamed", "RUNNING", 0.69)
    reg = PodRegistry(tmp_path / "cloud_pods.json")
    reg.add("noted", "renamed")
    reg.add("vanished", POD_PREFIX + "zz")
    done = cleanup_leftovers(fake, reg)
    assert sorted(done) == ["mine", "noted"]
    assert fake.running() == ["users"]
    assert reg.ids() == []


def test_registry_survives_a_broken_file(tmp_path: Path) -> None:
    path = tmp_path / "cloud_pods.json"
    path.write_text("{not json", encoding="utf-8")
    reg = PodRegistry(path)
    assert reg.ids() == []
    reg.add("a", "n")
    assert json.loads(path.read_text(encoding="utf-8"))["pods"][0]["id"] == "a"


def test_terminate_confirmed_gives_up_on_bad_key() -> None:
    class AuthFail(FakeProvider):
        def terminate(self, pod_id: str) -> None:
            raise ProviderError("bad key", "auth")

    assert terminate_confirmed(AuthFail(), "x", sleep=lambda s: None) is False


# --- Runpod REST client (fake transport) ------------------------------------------------------


class Transport:
    def __init__(self, replies: list[tuple[int, Any]]) -> None:
        self.replies = replies
        self.calls: list[tuple[str, str, dict[str, str], Any]] = []

    def __call__(self, method: str, url: str, headers: dict[str, str], body: bytes | None,
                 timeout: float) -> tuple[int, dict[str, str], bytes]:  # fmt: skip
        self.calls.append((method, url, headers, json.loads(body) if body else None))
        status, data = self.replies.pop(0)
        if isinstance(data, Exception):
            raise data
        raw = b"" if data is None else json.dumps(data).encode()
        return status, {"Retry-After": "1"} if status == 429 else {}, raw


def _rp(replies: list[tuple[int, Any]]) -> tuple[RunpodProvider, Transport]:
    t = Transport(replies)
    return RunpodProvider("rpa_SECRETKEY123456", transport=t, sleep=lambda s: None), t


def test_runpod_create_sends_safe_spec() -> None:
    from cloud.provider import PodSpec

    rp, t = _rp([(201, {"id": "abc", "name": "aip-presenter-1", "status": "PROVISIONING",
                        "cost": 0.69})])  # fmt: skip
    pod = rp.create(PodSpec("aip-presenter-1", "img:1", "NVIDIA GeForce RTX 4090",
                            {"AIP_TOKEN": "t"}, 8765, stop_at="2030-01-01T00:00:00Z"))  # fmt: skip
    method, url, headers, body = t.calls[0]
    assert (method, url) == ("POST", "https://api.runpod.io/v2/pods")
    assert headers["Authorization"] == "Bearer rpa_SECRETKEY123456"
    assert body["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert body["ports"] == ["8765/http"] and body["stopAt"] == "2030-01-01T00:00:00Z"
    assert "mounts" not in body  # no volume: a stopped pod costs nothing
    assert pod.url == proxy_url("abc", 8765) == "wss://abc-8765.proxy.runpod.net"
    assert "SECRET" not in repr(rp)


def test_runpod_errors_become_plain_messages() -> None:
    rp, _ = _rp([(401, {"title": "Unauthorized"})])
    with pytest.raises(ProviderError) as e:
        rp.list_pods()
    assert e.value.kind == "auth" and "SECRET" not in str(e.value)
    rp, _ = _rp([(400, {"detail": "No GPU capacity available for this type"})])
    with pytest.raises(ProviderError) as e:
        rp.get("x")
    assert e.value.kind == "no_capacity"


def test_runpod_retries_busy_and_network_errors() -> None:
    rp, t = _rp([(429, None), (503, None), (0, OSError("reset")),
                 (200, {"id": "a", "name": "n", "status": "RUNNING", "cost": 1})])  # fmt: skip
    assert rp.get("a").status == "RUNNING"
    assert len(t.calls) == 4


def test_runpod_terminate_treats_missing_as_done() -> None:
    rp, _ = _rp([(404, {"title": "Not Found"})])
    rp.terminate("gone")  # no error


def test_runpod_plans_and_pages() -> None:
    rp, _ = _rp([(200, {"gpus": [
        {"id": "NVIDIA GeForce RTX 4090", "name": "RTX 4090", "memory": 24,
         "price": {"secure": 0.69}, "availability": "HIGH"},
        {"id": "NVIDIA L40S", "name": "L40S", "memory": 48,
         "price": {"secure": 0.86}, "availability": "NONE"},
        {"id": "NVIDIA GeForce GTX 1080", "name": "1080", "memory": 8, "price": {"secure": 0.1}},
    ]})])  # fmt: skip
    plans = rp.plans()
    assert [pl.name for pl in plans] == ["RTX 4090", "L40S"]  # unsuitable GPU left out
    assert not plans[1].available
    rp, t = _rp([
        (200, {"pods": [{"id": "a"}], "pagination": {"hasNextPage": True, "nextCursor": "c2"}}),
        (200, {"pods": [{"id": "b"}], "pagination": {"hasNextPage": False}}),
    ])  # fmt: skip
    assert [x.id for x in rp.list_pods()] == ["a", "b"]
    assert "cursor=c2" in t.calls[1][1]


def test_missing_key_is_a_clear_error() -> None:
    with pytest.raises(ProviderError) as e:
        RunpodProvider("")
    assert e.value.kind == "auth"


def test_key_check_says_plainly_whether_the_key_works() -> None:
    from cloud.session import check_key

    ok, msg = check_key(FakeProvider())
    assert ok and "can read" in msg and "Read/Write" in msg  # reading can't prove write access

    class NoAccess(FakeProvider):
        def list_pods(self) -> list[Any]:
            raise ProviderError("bad key", "auth")

    ok, msg = check_key(NoAccess())
    assert not ok and "Read/Write" in msg


def test_web_requests_name_the_app() -> None:
    # Runpod's proxy (Cloudflare) blocks "Python-urllib" with error 1010 (first real test)
    import http.server
    import threading

    from cloud.runpod import USER_AGENT, urllib_transport

    seen: list[str] = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.headers.get("User-Agent", ""))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a: object) -> None:
            return None

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        status, _h, body = urllib_transport("GET", f"http://127.0.0.1:{srv.server_port}/health",
                                            {}, None, 5.0)  # fmt: skip
    finally:
        srv.shutdown()
    assert (status, body) == (200, b"ok")
    assert seen == [USER_AGENT] and "urllib" not in seen[0].lower()


def test_storage_is_tried_first_then_the_full_image_anywhere(tmp_path: Path) -> None:
    fake = FakeProvider()
    s, _ = _session(fake, tmp_path, storage=("vol1", "EU-RO-1", "img:lite"))
    s.start()
    assert _wait(lambda: s.state in ("booting", "connected"))
    spec = fake.specs[0]
    assert (spec.image, spec.volume_id, spec.data_centers) == ("img:lite", "vol1", ["EU-RO-1"])
    assert spec.env["AIP_VOLUME"] == "/workspace" and s.used_storage
    s.stop("test")
    assert _wait(lambda: _ended(s))

    # the storage's data center sold out: the normal image, any data center
    fake2 = FakeProvider(sold_out_storage=True)
    s2, _ = _session(fake2, tmp_path, storage=("vol1", "EU-RO-1", "img:lite"))
    s2.start()
    assert _wait(lambda: s2.state in ("booting", "connected"))
    spec = fake2.specs[0]
    assert spec.volume_id is None and spec.image == "ghcr.io/example/worker:1"
    assert not s2.used_storage
    s2.stop("test")
    assert _wait(lambda: _ended(s2))


def test_runpod_pod_body_mounts_the_storage() -> None:
    import json

    from cloud.provider import PodSpec
    from cloud.runpod import RunpodProvider

    sent: list[dict[str, Any]] = []

    def transport(method: str, url: str, h: dict[str, str], body: bytes | None,
                  t: float) -> tuple[int, dict[str, str], bytes]:  # fmt: skip
        sent.append(json.loads(body or b"{}"))
        return 201, {}, json.dumps({"id": "p1", "name": "n", "status": "PROVISIONING",
                                    "cost": 1.0}).encode()  # fmt: skip

    RunpodProvider("k", transport=transport).create(
        PodSpec("n", "img", "gpu", {}, 8765, data_centers=["EU-RO-1"], volume_id="vol1")
    )
    assert sent[0]["mounts"] == {"network": [{"volumeId": "vol1", "path": "/workspace"}]}
    assert sent[0]["dataCenterIds"] == ["EU-RO-1"]


def test_storage_picks_a_data_center_with_volumes_and_good_gpus() -> None:
    from cloud.storage import monthly_cost, pick_data_center

    dcs = [
        {
            "id": "A",
            "networkVolumeTypes": [],
            "gpuAvailability": [{"id": "NVIDIA GeForce RTX 4090", "availability": "HIGH"}],
        },
        {
            "id": "B",
            "networkVolumeTypes": ["STANDARD"],
            "gpuAvailability": [{"id": "NVIDIA L4", "availability": "MEDIUM"}],
        },
        {
            "id": "C",
            "networkVolumeTypes": ["STANDARD"],
            "gpuAvailability": [
                {"id": "NVIDIA GeForce RTX 4090", "availability": "LOW"},
                {"id": "NVIDIA GeForce RTX 5090", "availability": "LOW"},
            ],
        },
        {
            "id": "D",
            "networkVolumeTypes": ["STANDARD"],
            "gpuAvailability": [{"id": "Some other GPU", "availability": "HIGH"}],
        },
    ]
    assert pick_data_center(dcs) == "C"
    assert pick_data_center(dcs[:1]) is None
    assert monthly_cost() == 1.4


def test_session_asks_for_a_direct_port_and_hands_over_its_certificate(tmp_path: Path) -> None:
    fake = FakeProvider()
    got: dict[str, Any] = {}
    s, _ = _session(fake, tmp_path)
    s.on_event = lambda kind, data: got.update(data) if kind == "connected" else None
    s.start()
    try:
        assert _wait(lambda: s.state == "connected")
        spec = fake.specs[0]
        assert spec.tcp_ports == [8766]
        assert "BEGIN CERTIFICATE" in spec.env["AIP_TLS_CERT"]
        assert "PRIVATE KEY" in spec.env["AIP_TLS_KEY"]
        assert got["direct"] == "wss://10.0.0.1:40123"
        assert got["cert"] == spec.env["AIP_TLS_CERT"]  # the app trusts only this one
        assert "PRIVATE KEY" not in got["cert"]
    finally:
        s.stop(wait_s=5)


def test_runpod_exposes_the_direct_port_and_reads_the_public_address() -> None:
    from cloud.provider import PodSpec

    rp, t = _rp([(201, {"id": "abc", "status": "PROVISIONING", "cost": 0.69,
                        "ports": ["8765/http", "8766/tcp"]}),
                 (200, {"id": "abc", "status": "RUNNING", "cost": 0.69,
                        "ports": ["8765/http", "8766/tcp"],
                        "runtime": {"uptime": 9, "ports": [
                            {"private": 8765, "public": None, "type": "http", "ip": None},
                            {"private": 8766, "public": 40123, "type": "tcp",
                             "ip": "203.0.113.7"}]}})])  # fmt: skip
    pod = rp.create(PodSpec("aip-presenter-1", "img:1", "gpu", {}, 8765, tcp_ports=[8766]))
    assert t.calls[0][3]["ports"] == ["8765/http", "8766/tcp"]
    assert pod.direct_url is None  # no address yet while starting
    pod = rp.get("abc")
    assert pod.direct_url == "wss://203.0.113.7:40123"
    assert pod.url == "wss://abc-8765.proxy.runpod.net"
