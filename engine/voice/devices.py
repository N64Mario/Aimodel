"""Find sound devices by name on one host API (WASAPI by default, never MME).

The matching works on plain dicts shaped like ``sounddevice.query_devices()`` output, so it can be
tested without sound hardware.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

_HOST_API_NAMES = {"wasapi": "Windows WASAPI", "asio": "ASIO"}


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    host_api: str
    max_in: int
    max_out: int
    default_sr: float


class DeviceNotFound(LookupError):
    pass


def host_api_index(host_apis: Sequence[Mapping[str, Any]], host_api: str) -> int:
    """Index of the host API (``wasapi`` / ``asio``) in ``sounddevice.query_hostapis()``."""
    want = _HOST_API_NAMES.get(host_api, host_api).lower()
    for i, api in enumerate(host_apis):
        if str(api["name"]).lower() == want:
            return i
    names = ", ".join(str(a["name"]) for a in host_apis)
    raise DeviceNotFound(f"host API {host_api!r} not available (have: {names})")


def list_devices(
    devices: Sequence[Mapping[str, Any]], host_apis: Sequence[Mapping[str, Any]]
) -> list[Device]:
    return [
        Device(
            index=i,
            name=str(d["name"]),
            host_api=str(host_apis[int(d["hostapi"])]["name"]),
            max_in=int(d["max_input_channels"]),
            max_out=int(d["max_output_channels"]),
            default_sr=float(d["default_samplerate"]),
        )
        for i, d in enumerate(devices)
    ]


def is_feedback_loop(input_dev: Device, output_dev: Device) -> bool:
    """True if we would record the virtual cable we are playing into (endless echo).

    Happens when Windows' default recording device is "CABLE Output" and there is no real mic.
    """
    return "vb-audio" in input_dev.name.lower() and "vb-audio" in output_dev.name.lower()


def find_device(
    devices: Sequence[Mapping[str, Any]],
    host_apis: Sequence[Mapping[str, Any]],
    name: str | None,
    kind: Literal["input", "output"],
    host_api: str = "wasapi",
) -> Device:
    """Device whose name contains ``name`` (case-insensitive) on ``host_api``.

    ``None`` = that host API's default device. An exact name match wins over a substring match,
    so "CABLE Input" doesn't pick "CABLE Input 16ch" by accident.
    """
    api_i = host_api_index(host_apis, host_api)
    api = host_apis[api_i]
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"
    all_devs = list_devices(devices, host_apis)
    if name is None:
        idx = int(api[f"default_{kind}_device"])
        if idx < 0:
            raise DeviceNotFound(f"no default {kind} device on {api['name']}")
        return all_devs[idx]
    cands = [
        all_devs[i]
        for i, d in enumerate(devices)
        if int(d["hostapi"]) == api_i
        and int(d[channels_key]) > 0
        and name.lower() in str(d["name"]).lower()
    ]
    if not cands:
        raise DeviceNotFound(f"no {kind} device matching {name!r} on {api['name']}")
    for c in cands:
        if c.name.lower() == name.lower() or c.name.lower().startswith(name.lower() + " ("):
            return c
    return cands[0]
