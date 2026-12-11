"""Runpod network volume ("storage") that keeps the AI installed between sessions.

Without it every pod pulls the 9 GB worker image, which took 12 to over 25 minutes in the real
tests (2026-12-11). With it a small starter image installs the AI onto the volume once
(worker/start_from_volume.sh); later starts take a minute or two. Storage costs about $0.07 per
GB a month (Runpod standard network volume, docs read 2026-12-11), so 20 GB is about $1.40.

A volume lives in one data center, and a pod that uses it must run there; when that data
center has no suitable GPU free, the session falls back to the full image anywhere.
"""

from __future__ import annotations

from typing import Any

from cloud.runpod import SUITABLE_GPUS, RunpodProvider

NAME = "aip-presenter-storage"
SIZE_GB = 20
PRICE_GB_MONTH = 0.07
_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
_PREFERRED = ("NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5090")


def monthly_cost() -> float:
    return round(SIZE_GB * PRICE_GB_MONTH, 2)


def pick_data_center(data_centers: list[dict[str, Any]]) -> str | None:
    """The data center that offers network volumes and has the most suitable GPUs free."""
    best: tuple[float, str] | None = None
    for dc in data_centers:
        if "STANDARD" not in (dc.get("networkVolumeTypes") or []):
            continue
        score = 0.0
        for g in dc.get("gpuAvailability") or []:
            rank = _RANK.get(str(g.get("availability")), 0)
            if g.get("id") in _PREFERRED:
                score += 2 * rank
            elif g.get("id") in SUITABLE_GPUS:
                score += rank
        if score > 0 and (best is None or score > best[0]):
            best = (score, str(dc["id"]))
    return best[1] if best else None


def set_up(provider: RunpodProvider) -> tuple[str, str]:
    """Create the storage (or find the one made before). Returns (volume id, data center)."""
    for v in provider.volumes():
        if v.get("name") == NAME:
            return str(v["id"]), str(v["dataCenter"])
    dc = pick_data_center(provider.data_centers())
    if dc is None:
        raise RuntimeError("Runpod has no data center with storage and a suitable GPU right now.")
    v = provider.create_volume(NAME, SIZE_GB, dc)
    return str(v["id"]), str(v.get("dataCenter") or dc)


def remove(provider: RunpodProvider, volume_id: str) -> None:
    provider.delete_volume(volume_id)
