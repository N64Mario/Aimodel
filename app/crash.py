"""Problem reports: saved on this PC, sent by the user (WhatsApp, email). No server.

A report is a zip in ``<data dir>/crash-reports/`` with what support needs and nothing private:
what went wrong (traceback), app/Windows/Python/GPU versions, the last lines of each log, and
the settings file. Never inside: API keys (logs are redacted again), voice recordings, voices,
character pictures, or the user's Windows account name (paths are shortened).

* Python errors on any thread: ``install()`` hooks ``sys.excepthook``/``threading.excepthook``.
* Hard crashes (native code): ``faulthandler`` writes ``logs/fatal.log``; at the next start
  ``previous_crash()`` turns it into a report.
* An engine process that dies: the controller calls ``save_report`` with its exit code.
"""

from __future__ import annotations

import datetime as dt
import faulthandler
import logging
import os
import platform
import re
import sys
import threading
import traceback
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import IO

from common.log import redact

log = logging.getLogger(__name__)

LOG_TAIL_LINES = 400
KEEP_REPORTS = 10
_fatal_file: IO[str] | None = None


def app_version() -> str:
    try:
        from importlib.metadata import version

        return version("ai-presenter")
    except Exception:
        return "dev"


def scrub(text: str) -> str:
    """Remove keys (again) and the Windows account name from paths."""
    text = redact(text)
    home = str(Path.home())
    if len(home) > 3:
        text = text.replace(home, "~").replace(home.replace("\\", "/"), "~")
    return re.sub(r"(?i)([A-Z]:[\\/]Users[\\/])[^\\/\s\"']+", r"\1<user>", text)


def _tail(path: Path, lines: int = LOG_TAIL_LINES) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(data[-lines:])


def summary(what: str, detail: str = "") -> str:
    gpus = "unknown"
    try:
        from common.system_info import query_gpus

        found = query_gpus(timeout_s=3.0)
        gpus = ", ".join(f"{g.name} ({g.vram_total_mb} MB)" for g in found) or "no NVIDIA GPU"
    except Exception:
        pass
    lines = [
        "AI Presenter problem report",
        f"Time: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"App version: {app_version()}",
        f"Windows: {platform.platform()}",
        f"Python: {platform.python_version()}",
        f"Graphics card: {gpus}",
        "",
        f"What happened: {what}",
    ]
    if detail:
        lines += ["", detail.strip()]
    return scrub("\n".join(lines))


def save_report(data_dir: Path, what: str, detail: str = "") -> Path:
    """Write a report zip and return its path. Never raises (a crash must not crash)."""
    folder = data_dir / "crash-reports"
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"report-{stamp}.zip"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("summary.txt", summary(what, detail))
            for f in sorted((data_dir / "logs").glob("*.log")):
                text = _tail(f)
                if text:
                    z.writestr(f"logs/{f.name}", scrub(text))
            cfg = data_dir / "config.yaml"
            if cfg.exists():
                z.writestr("config.yaml", scrub(cfg.read_text(encoding="utf-8", errors="replace")))
        _prune(folder)
        log.error("problem report saved: %s (%s)", path.name, what)
    except Exception:
        log.exception("could not save a problem report")
    return path


def _prune(folder: Path) -> None:
    old = sorted(folder.glob("report-*.zip"))[:-KEEP_REPORTS]
    for f in old:
        f.unlink(missing_ok=True)


def short_text(report: Path) -> str:
    """The summary, for pasting into WhatsApp or an email."""
    try:
        with zipfile.ZipFile(report) as z:
            text = z.read("summary.txt").decode("utf-8", errors="replace")
    except Exception:
        return f"AI Presenter problem report: {report.name}"
    lines = text.splitlines()
    return "\n".join(lines[:40]) + ("\n…" if len(lines) > 40 else "")


# --- hooks ----------------------------------------------------------------------------------

OnCrash = Callable[[Path, str], None]


def install(data_dir: Path, on_crash: OnCrash | None = None) -> None:
    """Catch unhandled errors from now on. ``on_crash(report, what)`` may show a message."""
    global _fatal_file
    logs = data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    try:
        _fatal_file = (logs / "fatal.log").open("w", encoding="utf-8")
        faulthandler.enable(_fatal_file, all_threads=True)
    except OSError:
        log.warning("hard-crash catcher not available")

    def handle(kind: type[BaseException], exc: BaseException, tb: TracebackType | None) -> None:
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, exc, tb)
            return
        detail = "".join(traceback.format_exception(kind, exc, tb))
        log.error("unhandled error:\n%s", detail)
        what = f"{kind.__name__}: {exc}"
        report = save_report(data_dir, what, detail)
        if on_crash is not None:
            try:
                on_crash(report, what)
            except Exception:
                log.exception("crash message failed")

    sys.excepthook = handle

    def thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None:
            handle(args.exc_type, args.exc_value, args.exc_traceback)

    threading.excepthook = thread_hook


def previous_crash(data_dir: Path) -> str | None:
    """If the last run ended in a hard crash, the text faulthandler left (call before install)."""
    f = data_dir / "logs" / "fatal.log"
    try:
        text = f.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text:
        return None
    # On Windows faulthandler also logs exceptions that Windows handles itself (they don't end
    # the app). Only report when something else is in the file.
    found = re.findall(r"Windows fatal exception: (.+)", text)
    if found and all(f.strip().lower().removeprefix("code ") in HARMLESS_CODES for f in found):
        return None
    return text


HARMLESS_CODES = {
    "0x8001010d",  # RPC_E_CANTCALLOUT_ININPUTSYNCCALL: COM call refused during window messages
    "0x406d1388",  # a debugger thread-name notice
    "0x40010006",  # OutputDebugString
    "0x4001000a",  # OutputDebugString (wide)
}


def uninstall() -> None:
    """Normal exit: an empty fatal.log means "no hard crash" at the next start."""
    global _fatal_file
    if _fatal_file is not None:
        faulthandler.disable()
        # The app is ending normally, so nothing logged on the way was fatal.
        try:
            _fatal_file.seek(0)
            _fatal_file.truncate()
        except (OSError, ValueError):
            pass
        _fatal_file.close()
        _fatal_file = None


def open_folder(path: Path) -> None:
    target = path if path.is_dir() else path.parent
    if sys.platform == "win32":
        os.startfile(target)  # type: ignore[attr-defined,unused-ignore]
