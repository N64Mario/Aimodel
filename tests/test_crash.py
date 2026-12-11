"""Problem reports: what goes in (and what never does)."""

from __future__ import annotations

import sys
import threading
import zipfile
from pathlib import Path

from app import crash


def _data(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    (d / "logs").mkdir(parents=True)
    home = str(Path.home())
    (d / "logs" / "app.log").write_text(
        "\n".join(f"line {i}" for i in range(1000))
        + f"\nkey rpa_ABCDEFGHIJKLMNOPQRSTUV used\nopened {home}\\Videos\\me.mp4\n",
        encoding="utf-8",
    )
    (d / "config.yaml").write_text("audio:\n  file_path: C:\\Users\\aisha\\me.mp3\n")
    (d / "voices").mkdir()
    (d / "voices" / "owner.onnx").write_bytes(b"voice")
    (d / "characters").mkdir()
    (d / "characters" / "character.png").write_bytes(b"face")
    return d


def test_report_has_what_support_needs_and_nothing_private(tmp_path: Path) -> None:
    d = _data(tmp_path)
    report = crash.save_report(d, "ValueError: boom", "Traceback ...\nValueError: boom")
    assert report.exists() and report.parent.name == "crash-reports"
    with zipfile.ZipFile(report) as z:
        names = set(z.namelist())
        assert names == {"summary.txt", "logs/app.log", "config.yaml"}  # no voices or faces
        text = "\n".join(z.read(n).decode() for n in names)
    assert "ValueError: boom" in text and "App version" in text
    assert "rpa_ABCDEFGHIJKLMNOPQRSTUV" not in text  # keys removed
    assert str(Path.home()) not in text and "aisha" not in text  # no account names
    assert "line 999" in text and "line 10\n" not in text  # only the end of long logs
    assert "ValueError: boom" in crash.short_text(report)


def test_only_the_newest_reports_are_kept(tmp_path: Path) -> None:
    d = _data(tmp_path)
    folder = d / "crash-reports"
    folder.mkdir()
    for i in range(15):
        (folder / f"report-20260101-0000{i:02d}.zip").write_bytes(b"x")
    crash.save_report(d, "again")
    assert len(list(folder.glob("report-*.zip"))) == crash.KEEP_REPORTS


def test_unhandled_errors_on_any_thread_make_a_report(tmp_path: Path) -> None:
    d = _data(tmp_path)
    seen: list[tuple[Path, str]] = []
    old_hook, old_thread_hook = sys.excepthook, threading.excepthook
    try:
        crash.install(d, lambda report, what: seen.append((report, what)))
        try:
            raise RuntimeError("main thread broke")
        except RuntimeError as e:
            sys.excepthook(type(e), e, e.__traceback__)

        def boom() -> None:
            raise KeyError("worker thread broke")

        t = threading.Thread(target=boom)
        t.start()
        t.join()
    finally:
        crash.uninstall()
        sys.excepthook, threading.excepthook = old_hook, old_thread_hook
    assert [w for _, w in seen] == ["RuntimeError: main thread broke",
                                    "KeyError: 'worker thread broke'"]  # fmt: skip
    assert all(r.exists() for r, _ in seen)


def test_hard_crash_is_found_at_the_next_start(tmp_path: Path) -> None:
    d = _data(tmp_path)
    assert crash.previous_crash(d) is None
    (d / "logs" / "fatal.log").write_text("Windows fatal exception: access violation\n")
    assert "access violation" in (crash.previous_crash(d) or "")
    crash.install(d)  # a new run starts with an empty file
    crash.uninstall()
    assert crash.previous_crash(d) is None


def test_harmless_windows_notices_are_not_a_crash(tmp_path: Path) -> None:
    from app import crash

    logs = tmp_path / "logs"
    logs.mkdir()
    # seen 2026-12-11: logged while the app closed normally
    (logs / "fatal.log").write_text(
        "Windows fatal exception: code 0x8001010d\n\nCurrent thread 0x00004dc4 (most recent "
        'call first):\n  File "app\\\\main.py", line 197 in run\n',
        encoding="utf-8",
    )
    assert crash.previous_crash(tmp_path) is None
    (logs / "fatal.log").write_text(
        "Windows fatal exception: code 0x8001010d\n...\nWindows fatal exception: access "
        "violation\n...",
        encoding="utf-8",
    )
    assert crash.previous_crash(tmp_path) is not None  # a real crash still counts


def test_normal_exit_leaves_no_crash_behind(tmp_path: Path) -> None:
    from app import crash

    crash.install(tmp_path)
    assert crash._fatal_file is not None
    crash._fatal_file.write("Windows fatal exception: code 0xc0000005\n")  # logged, then survived
    crash._fatal_file.flush()
    crash.uninstall()
    assert crash.previous_crash(tmp_path) is None
