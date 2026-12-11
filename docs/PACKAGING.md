# Packaging (Phase 9)

Clients install with **AI-Presenter-Setup-<version>.exe**: a small installer, no admin rights,
desktop and Start-menu icons. The user guide for clients is [USER_GUIDE.md](USER_GUIDE.md).

## How it fits together

| Piece | What it does |
|---|---|
| `installer/AIPresenter.iss` | Inno Setup 6 script. Per-user install to `%LOCALAPPDATA%\Programs\AI Presenter`. Ships the app's code, `uv.exe` and softcam (~33 MB). |
| `installer/prepare.cmd` | Run during install: uv downloads a private Python 3.11 and makes an empty `.venv` (~15 s). |
| `installer/launcher.pyw` | The desktop icon (run by `.venv\Scripts\pythonw.exe`, standard library + tkinter only). On the first start, and after an update that changes `uv.lock`, it shows a progress window and runs `uv sync --frozen` for the extras `app voice tracking avatar cloud` (~4 GB: torch, PySide6, …). A marker (`.venv\.aip-installed` = hash of `uv.lock` + extras) makes later starts instant. Then it clears uv's download cache (saves ~4 GB) and opens `python -m app`. |
| `app/first_run.py` | Getting-started guide, shown once: where the AI runs (this PC or a Runpod key), the AI model files (with progress; only the small ones for cloud mode), camera and microphone, virtual camera and VB-Cable. Settings → Getting-started guide shows it again. |
| `app/crash.py` | Problem reports saved in `<data dir>\crash-reports` (see below). |
| `installer/uninstall_vcam.py` | Run by the uninstaller: removes the virtual camera if this copy registered it. |
| `installer/build.ps1` | Stages the files (`installer/stage`), downloads the pinned `uv.exe` (checksum checked), runs `iscc`. `-StageOnly` skips Inno Setup. |
| `.github/workflows/installer.yml` | Builds softcam, installs Inno Setup and makes the installer on a tag `installer-v*`. |

The user's characters, voices and settings live in `%LOCALAPPDATA%\AIPresenter` and are kept on
uninstall and update.

## Decisions (2026-12-11, owner)

- **Small installer + download on the first start** (chosen over a ~5 GB offline installer):
  quick to share, and updates download only what changed.
- **No Nuitka for now** (PLAN.md §2 planned Nuitka + Inno Setup). The app runs from its own
  Python with uv. Code protection with Nuitka belongs with licences (Phase 8) and can replace
  the Python files later without changing the installer's shape. PySide6 (LGPL) stays
  replaceable either way.
- **Crash reports stay on the PC**; the user sends them (WhatsApp/email). No server.
- **Encryption** of trained voices/characters: `common/protect.py` (AES-256-GCM, decrypted only in
  memory) is ready and tested, but switched on with licences in Phase 8. A key stored on the
  same PC would protect very little.

## Problem reports

A zip with `summary.txt` (what happened, app/Windows/Python/GPU versions, the traceback), the last
400 lines of each log and `config.yaml`. Keys are removed again (logs are already redacted) and
the Windows account name is replaced by `<user>`. Voices, recordings and character pictures are
never included. Made on: unhandled errors (any thread), an engine process dying, a hard crash
found at the next start (`faulthandler` → `logs/fatal.log`), or Settings → Make a problem
report. The newest 10 are kept.

## Tested (2026-12-11, this PC)

Staged install in a test folder: Python set up in 15 s; the first start installed the AI parts
(from the local uv cache: ~10 min of copying; a real download takes longer) and opened the app;
the second start opened it in 0.2 s. The Inno Setup build itself runs in GitHub Actions.

## Not yet

- The virtual camera shows as "DirectShow Softcam" in other apps; renaming it needs a patched
  softcam build.
- Code signing (Windows SmartScreen warns about unsigned installers): needs a certificate.
- Phase 8: licences, Nuitka, switching encryption on.
