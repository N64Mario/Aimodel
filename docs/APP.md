# Desktop app (Phase 5)

The PySide6 app the customer uses. It drives the real engine; nothing in it is a mock.

## Processes

```mermaid
flowchart LR
    GUI["GUI process (app/)<br/>PySide6 windows"]
    VE["Video engine process<br/>engine.service.video"]
    AE["Audio engine process<br/>engine.service.audio"]
    GUI -- "commands (Pipe)" --> VE
    GUI -- "commands (Pipe)" --> AE
    VE -- "state, stats, errors (Pipe)" --> GUI
    AE -- "state, stats, level (Pipe)" --> GUI
    VE -- "preview frames<br/>(shared memory)" --> GUI
    AE -- "mouth openness<br/>(shared memory)" --> VE
```

- The engines are started with `multiprocessing` (spawn) and import only `engine` + `common`,
  never Qt, so the same code runs headless in the cloud worker (Phase 6).
- **Commands** (GUI -> engine): `start {settings}`, `stop`, `update {...}` (live changes that
  need no restart, e.g. voice pitch), `recalibrate`, `shutdown`.
- **Events** (engine -> GUI): `state` (`stopped | starting | running | error`), `stats`
  (about once a second), `level` (mic meter, ~15/s), `log` (warnings for the status bar).
- **Preview frames**: one shared-memory buffer with a sequence counter (seqlock). The video
  engine writes the newest frame; the GUI copies the newest one 30 times a second. Nothing
  queues, so the preview can never lag behind or grow memory.
- **Lip sync**: the audio engine writes mouth openness + time into a 16-byte shared block; the
  video engine reads the newest value per frame (same contract as `MouthMailbox`).
- **Safety**: an engine exits by itself when the GUI process disappears (pipe closed or parent
  gone), so no hidden process keeps the camera, the mic or the GPU busy. The GUI notices an
  engine that crashed and shows the error with a restart button.

## Screens

| Screen | What the user does there |
|---|---|
| **Studio** (home) | Big live preview. One **Go live** button (video + voice), separate video / voice switches, status chips (camera, character, virtual camera, voice, virtual mic), fps and delay, mic level, "Reset face" (recalibrate), quick character and voice pickers. |
| **Characters** | "My Characters" grid; add a picture (copied into the library and checked: one clear face, size, angle), pick one, delete. Background: original / colour / picture. |
| **Voices** | "My Voices" list; import an RVC `.pth` (+ `.index`) as a fast `.onnx` voice; "no voice change"; pitch / accent strength / breath protection sliders (live); saved presets; **Try on a file** (convert a recording and play it back, no mic needed). |
| **Setup** | Camera (or a test video file), microphone (or a test sound file), virtual mic output (VB-Cable found or not, with the link), virtual camera status and **Install virtual camera** (softcam, needs one admin OK), output size (landscape 1280x720 / 1920x1080, portrait 720x1280 / 1080x1920 for TikTok), frame rate. |
| **Settings** | Where the avatar and voice run (auto / NVIDIA / DirectX GPU / CPU), voice delay vs quality, "AI-generated" label, data folder, logs, About + licences (LGPL notice for Qt). |

Cloud (Phase 6), training (Phase 7) and licence (Phase 8) screens are added by those phases.

## Settings

The engine reads the same `Settings` as the CLI. The app saves only what the user changed
(the difference from the shipped defaults) into `<data dir>/config.yaml`, so a later app
version can change a default without being overridden by an old copy. A group of changes is
checked together (e.g. "test recording" + which file), all or nothing. An unreadable saved
file is moved to `config.broken.yaml` and the app starts with defaults and says so.

While live, a change goes where it is needed:

- voice pitch / accent strength / breath protection, noise-gate level, output volume: sent to
  the running voice engine, heard at once (no restart);
- any other voice setting: the voice engine restarts (the loaded voice is kept if it is the
  same file and device, so this takes well under a second);
- video, character, tracking, virtual camera, AI tag: the video engine restarts.

Restarts wait 0.5 s so a slider drag or quick clicks cause one restart, not many.

## Things learned while building it

- **Windows audio is tied to one thread.** PortAudio (WASAPI) only works from the thread that
  first used it. Each "Go live" used to start a new thread, and the second one could not open
  the device. The voice engine now has one long-lived audio thread (test:
  `test_audio_work_always_runs_on_the_same_thread`).
- **Loading a voice on DirectML takes ~12 s** (preparing three networks on the GPU) on the
  GTX 750 Ti. The voice engine keeps the loaded voice, so Stop -> Go live again takes 0.2 s.
  The ONNX path no longer imports PyTorch (saved 5 s).
- **Every spawned-process entry point needs the `if __name__ == "__main__"` guard** on Windows
  (`app/__main__.py`, the `aip` launcher). Without it the engine crashes at start; the app
  reports "The voice engine stopped unexpectedly" and recovers on the next Go live.

## AI tag

`output.ai_label` (on by default) draws a small "AI-generated" pill in the bottom-right corner
of everything sent out (virtual camera and preview), sized from the frame's shorter side.
TikTok, YouTube and Meta ask creators to label realistic AI people. Code:
`engine/output/label.py`, used by `VideoPipeline(label=...)` (CLI too).

## Code map

- `engine/service/` (no Qt): `protocol.py` (messages), `shm.py` (frame + mouth shared memory),
  `video.py` / `audio.py` (the engines as start/stop services), `host.py` (process main loop).
- Shared with the CLI: `engine/avatar/factory.py` (`make_renderer`),
  `engine/output/video.py` (`open_virtual_camera`), `engine/output/label.py` (AI tag),
  `engine/voice/rvc/export.py` (`import_voice`, records the user's consent),
  `engine/voice/setup.py` (`load_voice` / `voice_key` for reusing a loaded voice).
- `app/`: `main.py` (window + entry: `aip app` or `python -m app`), `controller.py` (settings
  + both engines + live/restart rules), `engine_process.py` (Qt wrapper around one engine
  process), `settings_store.py`, `library.py` (characters, voices, backgrounds), `sysinfo.py`
  (cameras, sound devices, VB-Cable, softcam), `tasks.py` (picture check, voice import, try a
  voice, all Qt-free), `jobs.py` (runs them off the GUI thread), `theme.py`, `widgets.py`,
  `pages/` (one file per screen).
- Tests: `tests/test_service.py` (shared memory, host loop, video service on a test video,
  audio live updates, audio thread), `tests/test_app.py` (settings, libraries, restart rules,
  all screens offscreen, and a real spawned video engine end to end).
