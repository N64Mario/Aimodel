"""What this PC has: cameras, sound devices, VB-Cable, the virtual camera (softcam), GPUs."""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

VB_CABLE_URL = "https://vb-audio.com/Cable/"
VB_CABLE_OUTPUT = "CABLE Input"
"""The playback side of VB-Cable; apps then pick "CABLE Output" as their microphone."""
# DirectShow "video input device" category: every registered webcam / virtual camera is listed
# under it with a FriendlyName.
_VIDEO_INPUT_CATEGORY = r"CLSID\{860BB310-5D01-11d0-BD3B-00A0C911CE86}\Instance"


@dataclass(frozen=True)
class Camera:
    index: int
    """Index OpenCV opens (Windows lists cameras in the same order for Qt and OpenCV)."""
    name: str


def cameras() -> list[Camera]:
    """Real cameras (our own virtual camera is left out: it can't be its own input)."""
    try:
        from PySide6.QtMultimedia import QMediaDevices
    except ImportError:  # pragma: no cover - QtMultimedia missing
        return []
    out = []
    for i, dev in enumerate(QMediaDevices.videoInputs()):
        name = dev.description()
        if "softcam" not in name.lower():
            out.append(Camera(i, name))
    return out


@dataclass(frozen=True)
class SoundDevice:
    index: int
    name: str
    is_input: bool
    is_virtual_cable: bool


def sound_devices() -> list[SoundDevice]:
    """WASAPI devices (the host API the voice engine uses)."""
    try:
        import sounddevice as sd

        from engine.voice.devices import list_devices

        devs = list_devices(sd.query_devices(), sd.query_hostapis())
    except Exception:
        log.exception("listing sound devices failed")
        return []
    out = []
    for d in devs:
        if d.host_api != "Windows WASAPI":
            continue
        cable = "vb-audio" in d.name.lower()
        if d.max_in > 0:
            out.append(SoundDevice(d.index, d.name, True, cable))
        if d.max_out > 0:
            out.append(SoundDevice(d.index, d.name, False, cable))
    return out


def microphones() -> list[SoundDevice]:
    return [d for d in sound_devices() if d.is_input and not d.is_virtual_cable]


def outputs() -> list[SoundDevice]:
    return [d for d in sound_devices() if not d.is_input]


def vb_cable_installed(devs: list[SoundDevice] | None = None) -> bool:
    devs = sound_devices() if devs is None else devs
    return any(not d.is_input and d.name.lower().startswith(VB_CABLE_OUTPUT.lower()) for d in devs)


# --- virtual camera (softcam) ------------------------------------------------------------


@dataclass(frozen=True)
class VirtualCamera:
    dll: Path | None
    installer: Path | None
    registered: bool

    @property
    def status(self) -> str:
        if self.registered:
            return "installed"
        if self.dll is None:
            return "missing"
        return "not registered"


def find_camera(cams: list[Camera], name: str | None, index: int) -> Camera | None:
    """The chosen camera in today's list: by name (positions shift when cameras are plugged in
    or out), else by position, else the first camera."""
    if name:
        for c in cams:
            if c.name == name:
                return c
    for c in cams:
        if c.index == index:
            return c
    return cams[0] if cams else None


def camera_blocked() -> bool:
    """True when Windows privacy settings stop desktop apps from using the camera (common on
    laptops: Settings → Privacy & security → Camera)."""
    if sys.platform != "win32":
        return False
    import winreg

    base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
    for hive, key in ((winreg.HKEY_LOCAL_MACHINE, base), (winreg.HKEY_CURRENT_USER, base),
                      (winreg.HKEY_CURRENT_USER, base + r"\NonPackaged")):  # fmt: skip
        try:
            with winreg.OpenKey(hive, key) as k:
                if str(winreg.QueryValueEx(k, "Value")[0]).lower() == "deny":
                    return True
        except OSError:
            continue
    return False


CAMERA_PRIVACY_URL = "ms-settings:privacy-webcam"


def registered_cameras() -> list[str]:
    """FriendlyNames of all DirectShow video inputs (webcams + virtual cameras)."""
    if sys.platform != "win32":
        return []
    import winreg

    names = []
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, _VIDEO_INPUT_CATEGORY) as root:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                try:
                    with winreg.OpenKey(root, sub) as k:
                        names.append(str(winreg.QueryValueEx(k, "FriendlyName")[0]))
                except OSError:
                    continue
    except OSError:
        return []
    return names


def virtual_camera(softcam_dll: Path | None, data_dir: Path) -> VirtualCamera:
    from engine.output.video import find_softcam_dll

    dll = find_softcam_dll(softcam_dll, data_dir)
    installer = None
    if dll is not None:
        cand = dll.with_name("softcam_installer.exe")
        installer = cand if cand.exists() else None
    registered = any("softcam" in n.lower() for n in registered_cameras())
    return VirtualCamera(dll, installer, registered)


def register_virtual_camera(vc: VirtualCamera) -> int:
    """Register softcam with Windows (asks the user for admin rights). Returns the exit code."""
    if vc.dll is None or vc.installer is None:
        raise FileNotFoundError("softcam.dll / softcam_installer.exe not found")
    ps = (
        f"$p = Start-Process -FilePath '{vc.installer}' -ArgumentList 'register','\"{vc.dll}\"' "
        "-Verb RunAs -Wait -PassThru; exit $p.ExitCode"
    )
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        capture_output=True, text=True, timeout=300,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )  # fmt: skip
    if r.returncode != 0:
        log.warning("softcam register: %s %s", r.returncode, r.stderr.strip()[:300])
    return r.returncode


def gpu_summary() -> str:
    """One line about the graphics card(s), for the Settings screen."""
    try:
        from common.system_info import query_gpus

        gpus = query_gpus()
    except Exception:
        gpus = []
    if not gpus:
        return "No NVIDIA graphics card found"
    return ", ".join(f"{g.name} ({g.vram_total_mb / 1024:.0f} GB)" for g in gpus)
