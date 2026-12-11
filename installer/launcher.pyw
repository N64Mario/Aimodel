"""Start AI Presenter from the desktop icon (installed copy; docs/PACKAGING.md).

The installer is small: it brings the app's code, uv and a Python, but not the big AI parts
(torch, PySide6, …, about 4 GB). On the first start, and after an update that changes them, this
window downloads them once with uv (checked against uv.lock), then opens the app.
Standard library + tkinter only: it runs before anything else is installed.
"""

from __future__ import annotations

import hashlib
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTRAS = ("app", "voice", "tracking", "avatar", "cloud")
MARKER = HERE / ".venv" / ".aip-installed"
NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW: no black console boxes


def uv_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "UV_PYTHON_INSTALL_DIR": str(HERE / "python"),
        "UV_CACHE_DIR": os.environ.get("AIP_UV_CACHE_DIR") or str(HERE / "uv-cache"),
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_LINK_MODE": "copy",
        "UV_NO_CONFIG": "1",
    })  # fmt: skip
    return env


def wanted() -> str:
    """What should be installed: changes when uv.lock or the feature list changes."""
    h = hashlib.sha256((HERE / "uv.lock").read_bytes())
    h.update(",".join(EXTRAS).encode())
    return h.hexdigest()


def up_to_date() -> bool:
    try:
        return MARKER.read_text().strip() == wanted()
    except OSError:
        return False


def sync_command() -> list[str]:
    cmd = [str(HERE / "uv.exe"), "sync", "--frozen", "--no-dev", "--project", str(HERE)]
    for e in EXTRAS:
        cmd += ["--extra", e]
    return cmd


def run_sync(lines: queue.Queue[str | None]) -> int:
    proc = subprocess.Popen(
        sync_command(), cwd=HERE, env=uv_env(), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        creationflags=NO_WINDOW,
    )  # fmt: skip
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.put(line.rstrip())
    code = proc.wait()
    if code == 0:
        MARKER.write_text(wanted())
        if os.environ.get("AIP_UV_CACHE_DIR"):  # a shared cache (tests): keep it
            lines.put(None)
            return code
        # the download cache is not needed once everything is installed (saves ~4 GB)
        subprocess.run([str(HERE / "uv.exe"), "cache", "clean"], env=uv_env(),
                       capture_output=True, creationflags=NO_WINDOW, check=False)  # fmt: skip
    lines.put(None)
    return code


def install_window() -> bool:
    """Show progress while the AI parts download. True when everything is installed."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("AI Presenter")
    root.geometry("560x220")
    root.resizable(False, False)
    first = not (HERE / ".venv" / "Lib" / "site-packages" / "PySide6").exists()
    head = ("Getting AI Presenter ready (only the first time)" if first
            else "Installing the update")  # fmt: skip
    tk.Label(root, text=head, font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=20, pady=(18, 4))
    tk.Label(root, text=("Downloading the AI parts, about 4 GB. With a normal internet "
                         "connection this takes 10–30 minutes. You can keep using your PC."),
             wraplength=520, justify="left", font=("Segoe UI", 10)).pack(anchor="w", padx=20)  # fmt: skip
    bar = ttk.Progressbar(root, mode="indeterminate", length=520)
    bar.pack(padx=20, pady=14)
    bar.start(12)
    status = tk.Label(root, text="Starting…", fg="#555", font=("Segoe UI", 9), anchor="w")
    status.pack(fill="x", padx=20)
    t0 = time.monotonic()
    lines: queue.Queue[str | None] = queue.Queue()
    result: dict[str, int] = {}
    tail: list[str] = []

    def work() -> None:
        try:
            result["code"] = run_sync(lines)
        except Exception as e:  # uv missing, disk full, …
            lines.put(f"error: {e}")
            lines.put(None)
            result["code"] = 1

    threading.Thread(target=work, daemon=True).start()

    def poll() -> None:
        done = False
        while True:
            try:
                line = lines.get_nowait()
            except queue.Empty:
                break
            if line is None:
                done = True
                break
            tail.append(line)
            del tail[:-20]
            mins = int((time.monotonic() - t0) // 60)
            status.config(text=f"{line[:90]}   ({mins} min)")
        if done:
            bar.stop()
            if result.get("code") == 0:
                root.destroy()
                return
            bar.pack_forget()
            status.config(fg="#b00020", text=(
                "The download did not finish. Check the internet connection and open "
                "AI Presenter again: it continues where it stopped."
            ))  # fmt: skip
            log = HERE / "install-error.log"
            log.write_text("\n".join(tail), encoding="utf-8")
            tk.Button(root, text="Close", command=root.destroy).pack(pady=8)
            return
        root.after(200, poll)

    def cancel() -> None:
        root.destroy()  # uv stops with us; the next start continues

    root.protocol("WM_DELETE_WINDOW", cancel)
    root.after(200, poll)
    root.mainloop()
    return result.get("code") == 0


def main() -> int:
    if not up_to_date() and not install_window():
        return 1
    pythonw = HERE / ".venv" / "Scripts" / "pythonw.exe"
    subprocess.Popen([str(pythonw), "-m", "app"], cwd=HERE, creationflags=NO_WINDOW)
    return 0


if __name__ == "__main__":
    sys.exit(main())
