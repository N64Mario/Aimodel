"""Run by the uninstaller: remove the virtual camera if this copy of the app registered it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DLL = HERE / "third_party" / "softcam" / "softcam.dll"
TOOL = DLL.with_name("softcam_installer.exe")


def main() -> int:
    sys.path.insert(0, str(HERE))
    from app.sysinfo import registered_cameras

    if not TOOL.exists() or not any("softcam" in n.lower() for n in registered_cameras()):
        return 0
    ps = (f"$p = Start-Process -FilePath '{TOOL}' -ArgumentList 'unregister','\"{DLL}\"' "
          "-Verb RunAs -Wait -PassThru; exit $p.ExitCode")  # fmt: skip
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                          creationflags=0x08000000, check=False).returncode  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
