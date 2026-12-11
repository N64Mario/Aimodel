# Progress log (read this first when resuming)

Last updated: 2026-12-10

## Where we are

| Phase | Status |
|---|---|
| 0 Project setup | ✅ done (commit 50c435d) |
| 1 Tracking + virtual camera | ✅ done (commit b43ab8e). softcam DLL not built yet (no compiler on the laptop) |
| 2 Voice changer | ✅ code done on branch `phase2-voice-rvc` (2026-12-10): live loop, RVC engine, RunPod training (owner's voice trained, owner: "Audios are good"), `.pth` -> ONNX import, CUDA/DirectML/CPU, presets, measured latency. **Only open: live mic test** (owner has no headset yet) |
| 3 Avatar v1 (head + shoulders) | 🔨 on branch `phase3-avatar`: LivePortrait engine works; **27 fps on an RTX 4090** (2026-10-22, see below). Background fix + lip-sync hook done and checked on a 4090; identity check done. The three look fixes (brow wrinkles, resting smile, sharpness) were already done in October (`brow_raise_max`, `neutral_window_s`, `face_sharpen`). **Next:** speed check on an 8 GB card (RTX 5050 class) |
| 4 Full body + hands | ⏸ on hold (owner chose Phase 5 first). `tools/runpod_wan_setup.sh` is ready for the Wan-Animate-2 test on a rented H100 |
| 5 Desktop app | 🔨 on branch `phase5-app` (PR #2): all five screens work against the real engines, and the full chain was checked in the app on the owner's PC (tracking, character, virtual camera, voice), see "Phase 5" below. **Open:** a real webcam + mic test, and speed on an NVIDIA RTX card |
| 6 Cloud | 🔨 on branch `phase6-cloud` (2026-12-10): Runpod pods with a WebSocket link (no UDP on pods, so no WebRTC), four "always stop" safety nets, cost + time left in the Studio, Settings → Cloud card. All tested locally with a real worker on this PC and a fake Runpod. **Open:** build the worker image, first paid test on Runpod (owner's key). See `docs/CLOUD.md` |
| 7–9 | not started |

## Phase 5: desktop app (2026-12-10, Claude 1, branch `phase5-app`)

Design and code map: `docs/APP.md`. Run it: `uv run aip app` (or `python -m app`).

Built:
- Engine processes (`engine/service/`): video and voice each run in their own process, started
  by the app, talking over a pipe; the preview comes back through shared memory (newest frame
  only), lip sync goes voice -> video through shared memory too. An engine that crashes is
  reported in plain words and restarted on the next Go live; engines exit if the app dies.
- Screens: **Studio** (preview, Go live/Stop, video/voice switches, character + voice pickers,
  mic meter, Reset face, status chips, fps/delay), **Characters** (library with picture check,
  background original/colour/picture), **Voices** (library, import `.pth` with a consent tick
  box, live sliders, presets, try a voice on a recording and play it), **Setup** (camera or test
  video, mic or test recording, VB-Cable check + link, virtual camera status + Install button,
  landscape/portrait sizes, fps), **Settings** (devices, voice delay, AI tag, lip sync,
  folders, About with the LGPL notice).
- "AI-generated" tag on the outgoing video (`output.ai_label`, on by default), CLI too.

Checked on the owner's PC (GTX 750 Ti, no webcam/mic):
- 192 tests pass (+2 skipped), including a real spawned video engine end to end and all
  screens built offscreen. ruff + mypy (now also over `app/`) clean.
- Live voice in the app process: test recording -> owner voice (DirectML, 400 ms blocks) ->
  CABLE Input, 0 dropouts after warm-up, load 0.6-0.8, pitch changed live with no restart.
  First start 17 s (12 s is DirectML preparing the networks), **second start 0.2 s**.
- Studio live with a portrait test video: 30 fps preview with the AI tag, voice running.

Second round (owner OK'd the downloads and the virtual camera install):
- MediaPipe + LivePortrait models downloaded (checksums OK). softcam v1.8.1 built by the
  "Build softcam" workflow (fixed: it now builds only the DLL target plus the installer from
  `examples/softcam_installer`; the test projects needed googletest from NuGet) and
  **registered on this PC** with the app's own Install code (one admin prompt). Windows lists
  "DirectShow Softcam".
- In the app with a test video: tracking found the face in 100 % of frames (~11 fps on this
  CPU); the virtual camera was read back like Zoom/OBS would and showed exactly the app's
  output with the AI tag.
- Character (`samples/character.png`, LivePortrait) animated from the test video in the app
  and sent to the virtual camera while the voice ran. On this CPU: ~23 s per frame (the GTX
  750 Ti can't run PyTorch CUDA), so the app now warns in plain words that the character
  needs an NVIDIA RTX card. On a 4090 it measured 27 fps in Phase 3.
- Quitting now asks both engines to close at the same time.

Bugs found and fixed while testing: Windows audio needs one long-lived thread (second Go live
failed to open the device); linked settings were checked one by one (picking a test recording
failed); start-up flicker of the status; PyTorch was imported on the ONNX voice path.

## Phase 3 notes
- The laptop's GTX 1050 is not supported by PyTorch cu128, so the avatar runs on the CPU there (8 s/frame, for checking quality only).
- SSH key for RunPod: `~/.ssh/aip_runpod` (the owner pastes the .pub into RunPod → Settings → SSH Public Keys).
- RunPod test: the owner deploys an RTX 4090 pod and gives Claude the SSH command; Claude copies the code + samples and runs `bash tools/runpod_bench.sh 60` (self-stop after 60 min). Then make sure the pod is TERMINATED.
- `samples/character.png` (1330×1182) passes the quality check; one tip: the hair touches the top edge.

### RunPod RTX 4090 speed test (2026-10-22, results in `results/runpod-2026-10-22/`, not in git)
- Bug found and fixed: `pick_device` refused the 4090 (sm_89) because the cu128 build lists sm_86, not
  sm_89, so the avatar ran on the CPU (0.1 fps). Fix: `build_runs_on()` (same major + lower minor, or
  PTX) with tests. This matters for the owner's RTX 5050 too.
- The pod image also needed `libegl1 libgles2` for MediaPipe (added to `tools/runpod_bench.sh`).
- Real-time result: **10.3 fps, delay p50 110 ms / p95 139 ms**, face found 100%, GPU memory only
  ~1.1 GB (peak 1.8 GB on the card) -> it will fit an 8 GB card easily.
- Per frame: tracking ~42 ms (MediaPipe on the pod's CPU) + render ~52 ms (motion 17, warp_decode 25,
  compose 10). They run one after the other, so ~95 ms -> ~10 fps.
- `--compile` (torch.compile) is NOT usable: Triton hits the 4090's shared-memory limit and the first
  frame took 3 minutes. Drop it; use TensorRT/FP16 instead.
- Quality (avatar.mp4): natural expressions and mouth, sharp face; the face shape drifts a little
  between frames (identity stability to improve).
- Next speed steps, expected to reach 25-30 fps: (1) track frame N+1 while rendering frame N
  (parallel), (2) FP16/TensorRT for warp_decode + motion, (3) compose on the GPU.

### Speed work 1 (2026-10-22, not measured on a GPU yet)
- Tracking and rendering now overlap (`video.overlap_stages`, default on; `--no-overlap` to compare):
  frame N+1 is tracked while frame N renders; hand-over keeps only the newest result.
- A renderer declares the tracking it needs (`needs`); the LivePortrait avatar only needs the face,
  so pose + hands are off for now (laptop: tracking 42 -> 18 ms). Phase 4 turns them back on.
- `Composer`: only the face area is composited and copied off the GPU; tests prove the pixels are
  identical to the full-canvas version.
- `tools/runpod_bench.sh`: the torch.compile step is replaced by a 30 s `--no-overlap` comparison.
- RunPod re-run: overlap alone was SLOWER (12.3 vs 13.0 fps serial): the render launches thousands
  of small GPU kernels per frame, so its CPU work fought the tracking thread for Python's GIL.

### Speed work 2: CUDA graph (2026-10-22, RTX 4090)
- `LivePortraitNet.warp_decode` records warping + generator as one CUDA graph (`avatar.cuda_graphs`,
  default on; `--no-cuda-graphs` to compare). Falls back to normal mode if recording fails.
  Two vendored helpers now create their tensors on the GPU (no CPU->GPU copy, needed for recording).
- Same output: max pixel difference 0.000 vs normal mode (`tests/test_lp_cuda_graph.py`, GPU test).
- **Result: 27.2 fps, delay p50 71 ms / p95 89 ms** with overlap (17.7 fps without overlap). The
  file source is 30 fps, so this is close to every frame. Results: `results/runpod-2026-10-22c/`.
- Per frame now: tracking ~20 ms (CPU) in parallel with render ~34 ms (motion 12 + GPU work ~22).
- TensorRT is not needed for the 4090. Still to check: an 8 GB RTX 5050-class card.

### Background fix (2026-10-22, CPU-checked)
- With background replacement, the old background showed through where the head moved. Now the
  character is first put on a hidden key green, animated on it, and the green is keyed out every
  frame (`key_out` in the renderer). Warns if the character wears strong green.
- `stretch_matte`: the segmenter never reached 0 on the background; its 1st/99th percentiles are
  now mapped to 0/1, so the old background no longer shows through faintly.
- Tools: `tools/render_frames.py` (render chosen/hardest frames side by side, works on the CPU),
  `tools/identity_metrics.py` (face-shape drift of a video: ratios that don't change when talking).

### Lip-sync hook (2026-10-22, CPU-checked)
- `engine/avatar/mouth.py`: `VoiceMouthMeter` turns voice audio into mouth openness 0-1 every
  10 ms (speech-band loudness between an adaptive noise floor and the recent peak, fast open,
  slower close). `MouthMailbox` is where the voice engine (Phase 2) will publish it.
  `FileMouthTrack` uses a test video's own audio (via ffmpeg, dev only).
- The renderer moves the lips with LivePortrait's lip-retargeting network: tracked opening pulled
  toward the voice (`avatar.lip_sync`, `lip_sync_strength` 0.6, `lip_sync_max_ratio` 0.4,
  `lip_sync_offset_ms`). Silence closes an open mouth only half as strongly (a silent laugh
  stays open). Default **off** until the voice engine exists.
- Try it: `uv run aip track --file samples	alk.mp4 --character samples\character.png --lip-sync`
  (`--lip-strength 1` = voice only). Check single frames: `tools/render_frames.py ... --mouth 1.0`.
- CPU check: voice 1.0 opens a closed mouth naturally (teeth visible); silence half-closes an
  open one.
- RunPod RTX 4090 (2026-10-22, `results/runpod-2026-10-22d/`, not in git): lip-sync costs ~1 ms
  (27.0 vs 28.0 fps real time). How well the avatar's lips follow the voice (correlation of lip
  opening with voice loudness, all 1800 frames): off 0.13, strength 0.6 -> 0.48, strength 1.0 ->
  0.64. Lips trail the voice by ~50 ms (smoothing); fine live, where the voice engine adds delay.
  `compare_lipsync.mp4` (driver | off | 0.6 | 1.0, with sound) and `compare_bg.mp4` (green
  background, clean edges while the head moves) are for the owner to watch.
- Bug fixed: recording a file with overlap on (`--fast --record`) skipped about half the frames,
  so recorded videos were shorter than their sound. The hand-over now waits instead of dropping
  when the source is a file decoded as fast as possible (`_TrackedSlot(lossless=True)`).
- Finding: in `samples/talk.mp4` the lips follow the sound only weakly (correlation ~0.2, broad
  peak at +300 ms), so it is a poor clip for tuning timing. A clip of the owner talking into
  their webcam would be better.

### Identity stability check (2026-10-22, RTX 4090, `results/runpod-2026-10-22e/`, not in git)
- At rest the render matches the still within 1-2% (nose -2%): the generator itself keeps the face.
- `identity_metrics.py --driver` compares the avatar's shape change with the driver's frame by
  frame. Most of the measured change is the avatar copying the user's expressions and head tilt
  (eye-to-mouth follows the driver at 0.87-0.91). Fixed offsets while talking: eye-to-mouth +9%
  (the character's resting smile disappears: the driver's calibration frame was smiling),
  nose -4.5%.
- Tried an "identity lock" (hold back the expression change on LivePortrait's outline keypoints
  0,3,4,5,7,8,9,10, as in its expression-friendly mode): average spread 3.34% -> 3.16%, own
  drift 2.69% -> 2.76%, no visible difference in the side-by-side video. **Removed** (no value).
  `expression_strength` 0.8: spread 2.89%, but only because she moves less.
- Seen in the videos and worth fixing next instead: strong brow raises put forehead wrinkles on
  the character (looks older); the resting smile is lost; the face is softer than the still.
- This pod: real time 29.7 fps (the source's own 30 fps), delay p50 36 ms / p95 38 ms.

### Fix 1: forehead wrinkles (2026-10-28, CPU-checked)
- Owner picked fix (1). Expression keypoint 2 y (and a little kp 1 y) follows the brow height
  (r = -0.76 vs MediaPipe). `limit_brow_raise` in `motion.py` softly caps brow raises against the
  calibration expression (tanh knee, `avatar.brow_raise_max` 0.015, `--brow-max`, 0 = off).
  Frowns are not touched. Tests in `tests/test_lp_motion.py`.
- `tools/render_frames.py --brow-compare` renders driver | no limit | with limit
  (`results/brow-check/`, frames 120, 906, 1359): at 1359 the wrinkles are gone, and the rest of
  the expression is unchanged.
- Next: fix (2) resting smile, then (3) sharpness, then the 8 GB card speed check.

### Fix 2: resting smile (2026-10-28, CPU-checked)
- Cause measured: in `talk.mp4` frame 0 (the calibration frame) the user smiles (MediaPipe smile
  0.73; calm quiet frames ~0.25), so every calmer face pulled the character's smile below her
  still.
- `NeutralExpression` (`motion.py`): head pose still calibrates on frame 0, but for
  `avatar.neutral_window_s` (5 s, `--neutral-window`, 0 = off) the **mouth keypoints only**
  (13, 14, 16, 17, 19, 20, the ones LivePortrait's smile/lip editors move) of the expression
  baseline move to the calmest face seen (`calm_score` = smile + jaw open), easing over 300 ms.
- First try moved the whole expression baseline: smile came back, but she frowned/squinted on
  calm frames and her face shape changed. Mouth-only fixed both.
- `tools/render_frames.py --neutral-compare`: driver | frame-0 baseline | settled
  (`results/smile-check2/`, frames 231, 852, 1307).
- Next (done below): fix (3) sharpness, then the 8 GB card speed check. A full-video GPU run should confirm
  fixes 1 + 2 together (identity_metrics eye-to-mouth offset was +9%).

### Fix 3: sharpness (2026-10-28, CPU-checked)
- Measured (Laplacian variance inside the face, same face at rest): still 210, render 42 (5x
  softer). Causes: the generator works from a 256 copy of the face, and its 512 output is
  enlarged to ~735 canvas px for samples/character.png.
- `Composer(sharpen=...)` / `avatar.face_sharpen` 0.8 (`--sharpen`, 0 = off = old pixels
  exactly): unsharp mask (sigma 1 px in 512 space) on the face, then bicubic paste.
  Scores: bicubic alone 68, + sharpen 0.6 -> 151, 0.8 -> ~190, 1.0 -> 225.
  No halos or seams seen (`results/sharp-check/`). Cost on the GPU not measured yet (2 small
  convolutions on 512x512, expected < 1 ms).
- Next: one RunPod run on the full video to confirm fixes 1-3 together (speed + identity_metrics),
  then the 8 GB (RTX 5050 class) speed check. If more detail is wanted later: a face
  restoration model with a commercial licence (not CodeFormer).

### RunPod check of fixes 1-3 (2026-10-28, RTX 4090, `results/runpod-2026-10-28/`, not in git)
- `tools/runpod_bench.sh` step 5 now records the video with the fixes off too, runs
  identity_metrics on both and makes `compare_fixes.mp4` (driver | before | after, with sound).
- Real time: **26.1 fps**, delay p50 66 / p95 87 ms (was 27.2 fps on another 4090 pod; pods
  differ in CPU). Profile: compose 5.3 ms incl. sharpening, warp_decode 18.7, motion 15.7.
  GPU memory: PyTorch peak 1.1 GB, card peak 2.1 GB.
- Face shape vs the still (avg off by), fixes off -> on: eye-to-mouth +9.2/+9.5% -> +2.4/+2.5%
  (resting smile back), nose -4.6% -> -2.2%, cheek +1.2% -> +0.2%, jaw -2.4% -> -2.0%.
  Own drift about the same (2.59% -> 2.71%), jitter the same (0.33%).
- Pod: Claude could not stop/terminate it (blocked by the permission guard): the owner
  terminates it in the RunPod web page. Self-stop timer was set to 60 min.
- Next: the 8 GB card (RTX 5050 class) speed check, then Phase 4.

### Phase 4 research (2026-10-28)
- Owner moved the 8 GB check to later. Model + licence research is in `docs/PHASE4_RESEARCH.md`.
  No real-time + commercial-OK upper-body/hands model exists today. Next: RunPod test of
  Wan-Animate-2 distilled (Apache 2.0), watch for Wan-Animate-2-Lite weights.
- 2026-12-09 (Claude 2, Telegram task #3): Lite weights still not released. Wrote the list of
  what the team must send (pictures, new waist-up video with hands in frame, RunPod OK, GUAVA
  yes/no) in `docs/PHASE4_RESEARCH.md` -> "What the team must provide". Waiting on it.
- 2026-12-09 (Claude 2, task #4): TeamBot now also accepts videos, GIFs, video notes, audio and
  voice clips (before: only photos/files). Limit: one file per message, 20 MB. Files stay in
  `teambot/runtime/` (gitignored); bigger material needs a link. Bot must be restarted to pick it up.
- 2026-12-09 (Claude 2, task #5): got the front-view reference photo. Checked it against the list
  and drafted the caption (`docs/PHASE4_RESEARCH.md` -> "Received so far"). Fine for Phase 3;
  for Phase 4 still need a waist-up version with hands visible, 3-5 extras, rights confirmation.
- 2026-12-09 (Claude 2, task #6): got the full-body reference photo (864x1152). Same character,
  hands visible but down at the hips, face small. Counts as an extra picture; main waist-up
  picture with hands at chest height, a hands close-up and rights confirmation still needed.
- 2026-12-09 (Claude 2, task #7): got the left-side (three-quarter) reference photo. Same
  character, waist-up, face sharp, but hands clasped (fingers overlap). Counts as an extra
  picture. Still need: main front waist-up with open hands at chest height, hands close-up,
  right-side match, rights confirmation.
- 2026-12-09 (Claude 2, task #8): got the right-side (near-profile) reference photo, 1056x938.
  Same character, waist-up, face sharp, one open hand at the ear. Counts as an extra picture;
  left + right side pair is now done. Still need: main front waist-up with both hands open at
  chest height, hands close-up, rights confirmation.
- 2026-12-09 (Claude 2, task #9): got the looking-down reference photo, 1056x938. Same
  character, waist-up, front-on, head down, both hands holding a mug at chest height. Counts as
  an extra (3 extras now: left, right, down). Still need: main front waist-up with both hands
  open and empty at chest height, eyes to camera; hands close-up; rights confirmation.
- 2026-12-09 (Claude 2, task #10): got the "looking up, hands" photo, 1056x938. Same
  character, waist-up, front-on, eyes to camera, both hands open palms up near chest height.
  Head is only slightly raised, so it is not a real looking-up view, but it is the main front
  picture we were missing. Still need: hands close-up, rights confirmation. Optional: a real
  looking-up picture.
- 2026-12-09 (Claude 2, task #11): got the hands close-up, about 1152x864. Same sweater, jeans
  and room; right palm and back of left hand, all ten fingers sharp and apart, no face. This is
  the hands close-up we were missing: picture set is now main + 4 extras (left, right, down,
  hands). Still need: rights confirmation. Optional: a real looking-up picture.
- 2026-12-09 (Claude 2, task #13): Leo says the pictures are AI-made. Logged in
  `docs/PHASE4_RESEARCH.md`. To close the rights item still need: which AI tool + plan (its
  terms must allow commercial use), and confirmation it was not based on a real person.
  OK for internal tests now.
- 2026-12-09 (Claude 2, task #14): Leo says the pictures are for testing only, not for the
  product. Rights item closed for tests (shipped character must be re-made with a
  commercial-OK tool later). Picture set is enough; no more pictures needed. Next blocker: the
  driving video (30-60 s, waist-up, 16:9, hands in frame) + RunPod OK + GUAVA yes/no.
- 2026-12-09 (Claude 2, task #17): Leo asked to save files in a PC folder instead of Telegram.
  Yes: big files (driving video) go by hand into `samples/phase4/` (git-ignored, no size
  limit), e.g. `driving.mp4`, then tell Claude the name. Copied the 7 received pictures there.
- 2026-12-09 (Claude 2, task #18): got a driving video candidate, saved as
  `samples/phase4/driving.mp4` (5 MB). From the file header: 84 s, 1080x1920 portrait (9:16,
  not the 16:9 we asked for), H.265/HEVC, with audio. Could not look at the frames: no ffmpeg
  on the PC and running Python needs a permission OK on the PC that the bot can't get.
  Open: do hands stay in frame; file name looks like someone's social-media post, so for
  tests only, and confirm it is OK to use. Portrait is workable (crop/pad), 84 s can be trimmed.
- 2026-12-09 (Claude 2, task #19): Team: "use what is available, we just need to run tests".
  Decided: `samples/phase4/driving.mp4` is the driving video as-is (tests only, never shipped);
  the 7 pictures are the character set. GUAVA skipped (needs a paid SMPL-X licence). Phase 4
  inputs are complete. Next: RunPod test of Wan-Animate-2 distilled (plan step 1 in
  `docs/PHASE4_RESEARCH.md`), using driving.mp4 instead of talk.mp4. Needs the owner to rent
  the pod (it costs money) and terminate it after.
- 2026-12-10 (Claude 2, task #21): Leo asked what exactly the voice changer needs. Answered
  from the list below: VB-Cable installed, one RVC v2 `.pth` (+ `.index` if any) with rights,
  or instead 10-30 min of clean solo speech of a consenting voice to train one. Reminded that
  voice is scheduled last (owner decision); the items can still be gathered early.
- 2026-12-10 (Claude 2, task #23): Leo asked to check if VB-Cable is installed. Could not
  check: every way to list the PC's sound devices (PowerShell Get-PnpDevice, pnputil, Python
  sounddevice) needs a permission OK on the PC that the bot can't get. Asked Leo to check by
  hand (Sound settings: "CABLE Input" under Output, "CABLE Output" under Input).
- 2026-12-10 (Claude 2, task #24): Leo asked to check access. Only the project folder is in
  scope (by rule). Works: read/write/delete files in the project, git status/fetch/commit/
  push to `claude2`, `python --version` (3.12, not 3.11). Blocked (needs an OK on the PC the
  bot can't give): running Python code, `nvidia-smi` (GPU), `ffmpeg`, chained shell commands.
  Not found: `uv` (not installed or not on PATH). So no tests, lint or GPU work from the bot.
  Fix: owner adds allow rules for `uv`, `python`, `nvidia-smi`, `ffmpeg` in the project's
  Claude Code settings, and installs `uv` + `ffmpeg`.
- 2026-12-10 (Claude 2, task #25): Leo says the software is installed. Re-checked from the bot:
  `uv` and `ffmpeg` still not found on the bot's PATH (likely the bot was started before the
  install, so it needs a restart to see them); `nvidia-smi` exists but still needs a
  permission OK; no project `.claude/settings.json` allow rules yet. Next: restart the bot,
  add allow rules (owner's call, not added by the bot itself), then Claude runs `uv sync` +
  tests, checks the GPU, and looks at `driving.mp4` frames with ffmpeg.
- 2026-12-10 (Claude 2, task #26): Re-checked. `nvidia-smi` now runs: GPU is a GeForce GTX
  750 Ti, 2 GB VRAM (1.3 GB already in use), driver 560.94, CUDA 12.6. That card is far too
  weak for the local AI video/voice models, so heavy inference must run on the cloud worker
  (Phase 4 path); this PC is fine for app/UI dev and tests only. `uv` and `ffmpeg` still not
  found (also not as `python -m uv`); no project `.claude/settings.json`; Python code still
  needs a permission OK, so VB-Cable still can't be checked from the bot.
- 2026-12-10 (Claude 2, task #27): Leo confirmed RunPod for the Phase 4 Wan-Animate-2 test.
  Checked what is missing (details in `docs/PHASE4_RESEARCH.md` -> "RunPod test: what is
  missing"). Model facts (HF, 2026-12-10): distilled weights 45.9 GB, Apache 2.0, no preprocessing
  of the driving video, diffusers `WanAnimate2Pipeline`, no VRAM minimum stated (examples use
  A800s) -> rent 1x H100 80 GB, volume disk 150 GB. Lite still not released. Missing on our side:
  a `tools/runpod_wan_test.sh` script (to write next). Missing from the owner: RunPod credit for
  H100 (~2-3 USD/h, 1-2 h), spending limit, SSH public key in RunPod, and a way to get files to
  the pod (`ssh`/`scp` from the bot still needs a permission OK, also checked now), plus
  terminating the pod by hand afterwards.
- 2026-12-10 (Claude 2, task #28): Leo: "focus on the voice first". This changes the earlier
  order (voice last); Phase 2 now comes before the Phase 4 RunPod test. Voice code status:
  `engine/voice/` is still empty. Phase 2 plan, in order: (1) mic/file -> output audio loop
  with `sounddevice` + latency timing, (2) noise gate + pitch shift, (3) RVC v2 inference
  (ContentVec + RMVPE, ONNX) incl. `.pth` -> ONNX import, (4) VB-Cable output + presets,
  (5) feed `MouthMailbox` for lip-sync. Blocked on: VB-Cable installed? (check by hand), one
  RVC v2 `.pth` (+ `.index`) with rights, or 10-30 min of clean solo speech of a consenting
  voice to train one; `uv` on the bot's PATH + allow rules so Claude can run tests. This PC's
  GTX 750 Ti (2 GB) can run RVC only slowly (CPU/DirectML); real speed check on the RTX 5050
  or a RunPod GPU.
- 2026-12-10 (Claude 2, tasks #29-30): Team: VB-Cable installed; a consenting speaker is
  recording 10-30 min of clean speech (to train our own RVC model); `uv`/`ffmpeg`/`python`
  now usable by the bot (allow rules in `teambot/config.json`; `python -c` blocked on purpose).
  **Phase 2 step 1 done** (`engine/voice/`, tests `tests/test_voice.py`, 20 tests):
  `AudioRing` (drop-oldest), `NoiseGate` (hysteresis, hold, click-free ramps) + `Gain`,
  WASAPI device finder (exact name beats "CABLE In 16ch"), `VoiceCore` (input callback ->
  worker thread -> output callback, jitter buffer, queue cap, underrun count, delay stats),
  `MouthFeed` (processed voice -> avatar `MouthMailbox`, not wired into `aip track` yet).
  CLI: `aip voice devices`, `aip voice process IN OUT.wav`, `aip voice run [--file F]
  [--input MIC] [--report J]`. New config: `audio.jitter_ms`, `max_queue_ms`, `gate*`,
  `output_gain_db`.
- Live check on this PC (driving.mp4 audio -> CABLE Input, 12 s): delay estimate p50 72 /
  p95 82 ms (block 20 + output queue 30 + device 22 ms; processing 0.06 ms), 1 underrun at
  start, nothing dropped. Not yet an acoustic end-to-end measurement.
- Found: this PC has **no microphone**: the only WASAPI input is "CABLE Output", which is also
  Windows' default recording device. `aip voice run` now refuses that echo loop with a clear
  message. A real mic test needs a mic plugged in (or run on the owner's laptop).
- A second Claude session worked on the same files at the same time (task #29 given twice);
  coordinated by message, it stopped and Claude 2 committed. Avoid giving one task to two bots.
- Next (Phase 2 step 3, RVC): ContentVec + RMVPE ONNX download/verify, RVC v2 `.pth` -> ONNX
  import, `RvcProcessor` with bigger blocks + crossfade, then train our model from the
  recording (needs a GPU: RunPod) and measure quality + delay. Step 2 (pitch) comes with RVC.
- 2026-12-10 (Claude 2, task #31): Leo offered to send the speech recording in Telegram. Yes,
  but: the bot limit is 20 MB per file and each file needs its own `/task` caption (one job per
  file), and Telegram "voice messages" are heavily compressed (bad for training). Asked for:
  send it as a file (paperclip -> File), WAV/FLAC best, MP3 320k ok; split into parts under
  20 MB (WAV 48 kHz mono ~5.5 MB/min -> ~3 min parts; FLAC ~6 min; MP3 320k ~8 min). Easier for
  10-30 min: copy the files by hand into `samples/voice/` (new, git-ignored) and tell Claude.
  Recording wish list: one speaker only, quiet room, no music/echo/effects, normal talking
  (some varied pitch/emotion is good), 44.1 or 48 kHz, no clipping, plus a note that the
  speaker agrees to the voice being used to train the product voice.
- 2026-12-10 (Claude 2, task #32): Leo sent `audio.mp3` (84 s, MP3 128k, 44.1 kHz stereo,
  quiet: mean -35.6 dB, peak -13 dB). Its metadata shows it is the sound of a **public TikTok
  video by a third party**, not our consenting speaker. **Not used, not copied to
  `samples/voice/`**: training a commercial voice on a stranger's voice breaks the "no
  real-person voice clones" / consent rule, and 84 s is far below the 10-30 min needed anyway.
  Still waiting for the real recording (own speaker + written consent, see task #31 list).
- 2026-12-10 (Claude 2, task #33): Leo says the TikTok clip is his own. Consent can be fixed
  with a short written OK from the speaker (the file's account tag doesn't match, so we need it
  in writing, kept with the owner). Even then the clip can't train a usable RVC model: 84 s vs
  10-30 min needed, MP3 128k re-encoded by TikTok, very quiet (-35 dB mean). Training also can't
  start yet: RVC (step 3) isn't built and training needs a RunPod GPU. Asked for a fresh 10-30
  min recording (task #31 list) + written consent. Clip still not copied or used.
- 2026-12-10 (Claude 2, task #34): Leo sent `me_teaching.mp3`, but it was over the bot's 20 MB
  limit, so it never arrived (not in `samples/voice/` either). Nothing checked. Asked him to copy
  it by hand into `samples/voice/` or split it into parts under 20 MB (MP3 320k ~8 min each),
  plus the written consent from task #33.
- 2026-12-10 (Claude 2, task #35): Ch Truth put the audio in a "Team work" folder on the
  desktop. Not opened: Claude may only work inside the project folder. Asked for the file to be
  copied into `samples/voice/` in the project (folder doesn't exist yet; create it).
- 2026-12-10 (Claude 2, task #36): Told the audio is in the project's `tools/` folder. It isn't:
  `tools/` holds only the 4 tracked scripts, and no new audio/video file or file over 5 MB
  is anywhere in the project (besides old task files). Maybe copied into another copy of the
  repo or not finished. Asked to check and copy again.
- 2026-12-10 (Claude 2, task #37): Asked which folder was checked: `H:\Projects\Aimodel\tools`.
  Re-checked: still only the 4 scripts, no `samples/voice/` yet.
- 2026-12-10 (Claude 2, task #38): `tools/me_teaching.mp3` arrived (86 MB, copied 16:29).
  Checked with ffprobe/ffmpeg: 35.8 min, MP3 320k, 48 kHz, stereo but L/R identical (side
  -81 dB, so really mono). Loudness -28 LUFS / mean -31 dB, peak -5.6 dB (quiet, normalize
  before training), LRA 2.8 LU (steady). Pauses drop below -55 dB (clean, maybe noise-
  suppressed); spectrogram shows clear speech harmonics, no music or second voice seen; only
  a very faint low tone near ~240 Hz in pauses (~-90 dB, harmless). Verdict: **good enough
  for RVC training** (above the 10-30 min target). Not listened to by ear, so one-speaker is
  assumed. Still needed: written consent from the speaker (task #33). The file sits untracked
  in `tools/` (moving it was not approved in this run); it must go to `samples/voice/`
  (git-ignored) and never be committed. Spectrogram PNGs in `samples/voice/_check/`.
  Next: RVC step 3 + RunPod training job.
- 2026-12-10 (Claude 2, task #39): Leo asked again if the file can be used. Same file as #38
  (86,028,095 bytes, 16:29), so same verdict: yes, quality is good for RVC training. Still
  needed: written consent from the speaker, and the file moved to `samples/voice/`.
- 2026-12-10 (Claude 2, task #40): Leo: "Bro, I am speechless." No request in it; nothing
  changed. Replied asking what he wants next (consent, move file, start RVC training setup).
- 2026-12-10 (Claude 2, task #41): Leo asked Claude to move the file. `samples/voice/` exists and
  is git-ignored, but the `mv tools/me_teaching.mp3 samples/voice/` command was blocked by the
  permission settings (needs approval, nobody to approve). File still in `tools/`. Needs the
  move allowed for Claude 2, or a manual move.
- 2026-12-10 (Claude 2, task #42): Ch Truth copied the file to `samples/voice/me_teaching.mp3`
  (git-ignored). Checked it is byte-identical to the `tools/` copy (cmp), then deleted the
  duplicate in `tools/`, so the working tree is clean. Still needed before training: written
  consent from the speaker. Next: RVC step 3 + RunPod training job.
- 2026-12-10 (Claude 2, task #43): Ch Truth: "OK". Acknowledgement only; not taken as the
  speaker's written consent. Nothing changed. Asked whether to start building RVC step 3.
- 2026-12-10 (Claude 2, task #44): Ch Truth: "this is just testing". Decision: for internal
  tests with the team's own recording, no extra paperwork is asked for; written consent is only
  needed before any voice model ships in the product. Made the training file
  `samples/voice/me_teaching_train.wav` (git-ignored): mono 48 kHz 16-bit, 60 Hz high-pass,
  loudnorm to -20 LUFS (mean -23.4 dB, peak -2.0 dB), 35.8 min, 206 MB. Next: RVC step 3
  (inference in `engine/voice/`) + a RunPod training script (pod must stop on every exit path).

## Phase 2 step 3: RVC engine (2026-12-10, Claude 1 on the owner's PC, branch `phase2-voice-rvc`)

- **Consent:** the owner (Ch Truth) confirmed on 2026-12-10 that `samples/voice/me_teaching.mp3` is
  **their own voice** and they agree to train a voice model from it.
- `engine/voice/rvc/`: `infer_pack/` = RVC WebUI **2.2.231006** model code (MIT, imports made
  relative, otherwise unchanged) + only the RMVPE network classes. Our own code around it:
  - `hubert.py`: ContentVec/HuBERT-base re-implemented with fairseq's parameter names, so
    `hubert_base.pt` loads **without fairseq** (which doesn't install on Python 3.11).
    `ckpt.py` loads that fairseq pickle with a restricted unpickler (no foreign code runs).
  - `pitch.py`: RMVPE without librosa (own HTK mel filterbank, Slaney norm). A 220 Hz tone reads
    220.1 Hz; the owner's speech: 75% voiced, median 189 Hz.
  - `voice.py`: loads a `.pth` (+ `.index`), `convert_segment` = RVC's `Pipeline.vc` (index blend,
    protect, pitch shift) but returns an exact frame count.
  - `stream.py`: real-time `Processor` for the voice loop: context window + SOLA crossfade (RVC
    realtime scheme), pitch cache so only new audio is pitch-tracked, model skipped when the
    gate is closed. Added delay = crossfade + SOLA search (40 + 10 ms) on top of the block.
- Config `audio.voice_model / voice_index / pitch_shift / index_rate / protect / rvc_block_ms
  (160) / rvc_context_ms (800) / rvc_crossfade_ms (40) / rvc_device`. With a voice model the loop
  block = `rvc_block_ms`. CLI: `aip voice process|run --model X.pth [--index X.index] [--pitch N]`.
- Shared models in `engine/models.py`: `rvc_hubert_base`, `rvc_rmvpe` (HF `lj1995/VoiceConversionWebUI`
  revision e6d0c1a, SHA-256 pinned, MIT).
- CPU check on this PC (i7-3770, untrained dummy voice from `tools/rvc_dummy_voice.py`): the whole
  chain runs; 160 ms block takes ~1.3 s on this CPU (11x too slow for live, as expected; a GPU is
  needed). Tests: `tests/test_rvc.py` (stream joins are sample-exact with an echo voice, silence
  skip, config, weight-norm baking, safe loader).
- Dev setup used here: `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`,
  `scipy faiss-cpu soundfile`, then `uv run --no-sync ...` (a normal `uv sync --extra voice`
  pulls the CUDA build). Models in `data/` (`AIP_DATA_DIR=H:\Projects\Aimodel\data`).

### Training on RunPod: `tools/runpod_train_voice.sh NAME WAV [EPOCHS=200] [AUTO_STOP_MIN=240]`
- Rent an RTX 4090 (docs/RUNPOD_GUIDE.md), copy the repo + `samples/voice/me_teaching_train.wav`
  to the pod, then e.g. `STOP_WHEN_DONE=1 bash tools/runpod_train_voice.sh owner samples/voice/me_teaching_train.wav`.
- Steps: RVC 2.2 slicing + RMVPE f0 (its own scripts, Python 3.10 env), **features with our HuBERT**
  (`tools/rvc_extract_features.py`, so training and live use read speech identically),
  `tools/rvc_check_parity.py` (our RMVPE vs RVC's; our HuBERT vs fairseq if it installs),
  RVC `train.py` (48k v2, pretrained f0G48k/f0D48k, SHA-256 checked), `tools/rvc_make_index.py`,
  then our engine on the GPU: real-time factor for 160 and 100 ms blocks + demo WAVs.
- Results in `results/voice-NAME/` (not in git; `.pth` never in git). Expected ~1.5-2 h on a 4090.

### First training run (2026-12-10, RunPod RTX 4090, ~1 h 05 min incl. setup)
- 35.8 min of the owner's speech -> 555 clips; 200 epochs at ~12.6 s each (~42 min).
- Parity: our RMVPE vs RVC's: voicing agreement 100%, median 0.8 cents; our HuBERT vs fairseq:
  min cosine 0.99998.
- Index: 98,631 vectors, IVF2529 (311 MB). Model `owner.pth` 57.6 MB. Both in
  `results/voice-owner/` on the owner's PC (not in git).
- Live speed on the 4090 (our engine, fp16): **160 ms block: p50 53 ms, p95 83 ms -> RTF 0.52, OK.**
  100 ms block: p95 84 ms -> RTF 0.84, too slow (per-block overhead dominates). Default stays 160.
- Pod stopped by `runpodctl stop pod` after copying results (checksums matched).
- Next: owner listens to the demos; then speed on an 8 GB card, ONNX/TensorRT to cut block
  overhead (target 100 ms), live mic test into VB-Cable.

### Phase 2 step 4: ONNX voices (2026-12-10)
- The owner listened to the RunPod demos: **"Audios are good"**.
- `aip voice import X.pth --index X.index [--name N]` -> My Voices: `N.onnx` (+ `N.index`,
  `N.json`). First import also exports the shared encoders to `models/rvc/hubert_base_v2.onnx`
  and `rmvpe.onnx`. Use with `--model N.onnx` / `audio.voice_model: N.onnx` (the `.index` next to
  it is picked up automatically). The ONNX path (`onnx_voice.py` + `npdsp.py`) needs **no
  PyTorch**; `.pth` still works through PyTorch.
- `export.py`: torch.onnx dynamo export, opset 18, any input length. Fixes needed and their tests:
  RVC's relative attention uses `int()`/`max()` on lengths (froze the graph to one length) ->
  symbolic versions swapped in while exporting; weight norm baked into fixed weights at load
  (`_bake_weight_norm`, also speeds up the PyTorch path); DirectML rejects Reshape `allowzero=1`
  and an explicit all-zero ConvTranspose `output_padding` -> both removed (no-ops here).
- Parity on the owner's voice (CPU): HuBERT min cosine 1.0, numpy mel vs torch max diff 0.0003,
  pitch voicing 100% / max 0.002 cents, output log-mel distance torch-vs-ONNX 0.282 = the same
  as torch-vs-torch with another noise seed (0.283).
- Speed on this PC (i7-3770 + **GTX 750 Ti 2 GB, 2014**), p50 per block:
  PyTorch CPU 1269 ms (160 ms block) -> ONNX CPU 757 ms -> ONNX DirectML 256 ms.
  DirectML 160 ms block + 400 ms context: 160 ms (RTF ~1.0, borderline);
  **400 ms block + 400 ms context: 234 ms, RTF p95 0.64 = live works on this old card** with
  ~0.45 s delay (fine for testing only). A modern GPU is the real target (4090: 53 ms per 160 ms).
- Packaging note: `onnxruntime-gpu` (CUDA) and `onnxruntime-directml` are separate wheels that
  both install the `onnxruntime` module; the dev PC uses DirectML. Which build(s) the .exe ships
  (NVIDIA-only vs any GPU) is still open.
- Next: live mic test (owner has no mic plugged in yet), presets (Phase 2 list), measure on an
  8 GB RTX card, fp16 ONNX for NVIDIA.

### Phase 2 step 5: presets (2026-12-10)
- `engine/voice/presets.py`: named JSON files in `My Voices/presets/` holding the sound settings
  (voice, index, pitch, index rate, protect); devices/latency stay in the config.
- CLI: `aip voice preset save NAME --model X.onnx [--pitch N]`, `preset list`, `preset delete`,
  and `--preset NAME` on `voice process` / `voice run` (single options still override).

### Train a voice from the app (2026-12-11, branch `voice-training`)
- Voices → "Train a new voice…": pick recordings, name, Quick/Best, permission box; the app
  rents a Runpod GPU, uploads, shows progress/cost/time left, downloads the voice, stops the
  GPU and imports + selects the voice. Details and safety nets: docs/CLOUD.md "Training".
- New: `app/voice_training.py`, `engine/cloud/train_client.py`, `worker/train_server.py`,
  `worker/train_pipeline.py`, `worker/Dockerfile.train`, `.github/workflows/trainer-image.yml`,
  `tests/test_train.py` (11 tests). 238 tests pass, ruff + mypy clean.
- Not yet run for real: needs the trainer image built and the owner's Runpod key.

### Phase 9 packaging + Phase 7 encryption (2026-12-11, branch `phase9-packaging`)
- Owner's choices: small installer + download on first start; crash reports stay on the PC
  (user sends them); encryption built now, switched on with licences (Phase 8); "Pro mode" =
  multi-photo character (prototype + offline quality check first).
- Installer (`installer/`, docs/PACKAGING.md): Inno Setup, per-user, 33 MB; Python set up at
  install; `launcher.pyw` downloads the AI parts with a progress window on the first start.
  Tested end to end in a test folder on this PC. Built in GitHub Actions (`installer.yml`).
- Getting-started guide (`app/first_run.py`), problem reports (`app/crash.py`), user guide
  (docs/USER_GUIDE.md), app icon, warning when quitting during a voice training.
- `common/protect.py`: AES-256-GCM locked model files, decrypted in memory only (not in use yet).
- 254 tests pass, ruff + mypy (Windows and Linux) clean.

### Phase 7 "Pro mode": multi-photo character (2026-12-11, branch `multi-photo`)
- Offline check first (tools/multi_photo_test.py, owner saw the pictures and a 3-second video):
  swapping whole pictures jumped and showed a seam. The fix keeps the main photo's head pose,
  place and size, lines the extra face up with the main one (landmarks) and blends only the
  face; switching fades over 0.33 s, and only when another photo is 8 degrees closer.
- engine/avatar/liveportrait/multi_photo.py; settings avatar.extra_images / extra_fade_s /
  extra_margin_deg; Characters page "Extra photos (Pro)" (up to 6, kept in `<name>.extras/`);
  uploaded to the cloud worker as extra_0..5 (needs a new worker image, worker-v5).
- Cost: while an extra photo shows, the face networks run twice per frame plus two face-landmark
  passes on 256 px crops. To measure on a real GPU.

## Waiting on the owner

1. ~~Install VB-Audio Virtual Cable~~ done 2026-12-10 (CABLE Input/Output OK).
2. ~~Voice to train~~ done: `samples/voice/me_teaching.mp3` (owner's own voice, consent above).
   Next: the owner rents the RunPod GPU for the training run.
3. ~~Virtual camera~~ done 2026-12-10 (built by the workflow, registered on this PC).
4. ~~Model downloads~~ done 2026-12-10.
5. A webcam + mic (or headset) for the real live test.
6. Cloud (Phase 6): OK to build the worker image (GitHub workflow) and to spend ~$1 on the
   first Runpod test; the owner enters their Runpod API key in the app themselves.

## Decisions already made (don't re-ask)

- ~~Voice (Phase 2) is done LAST~~ (owner, 2026-10-22). **Changed 2026-12-10 (Leo, task #28):
  voice first**, then the Phase 4 RunPod test.

- The owner wants the **complete product at the best quality**, all phases through the .exe
  installer. Priorities: avatar quality (hands, expressions, stable identity), then low delay.
- **Commercial-use licenses only.** Banned: InsightFace, pyvirtualcam, CodeFormer, FLUX.1-dev,
  XPose. **Check the PersonaLive + TalkingPose licenses before Phase 4.**
- softcam instead of pyvirtualcam. Nuitka + Inno Setup for packaging. 3-process model
  (GUI / video / audio). Python 3.11 via uv.
- VB-Cable: the user installs it (no bundling) for now.
- Realistic upper body + hands: cloud-first; local 8 GB is a later goal.
- The owner's laptop: GTX 1050 4 GB (too weak for the avatar). Avatar tests run on rented
  **RunPod** GPUs. Always give simple step-by-step rental instructions and make sure the pod
  shuts down (docs/RUNPOD_GUIDE.md). The owner's target PC: Core Ultra 7 155H + RTX 5050 8 GB.
- After each phase: explain in simple words what was built, how to test it, and what's next.
- The owner talks casually ("bro") and prefers short, simple explanations.
- The owner has a friend with their own Claude Code subscription who may join as a teammate
  via GitHub (issues/PRs as the communication channel, TEAM rules in CLAUDE.md).

## Key facts from Phase 1

- Sample video: `samples/talk.mp4` (60 s, 1080×1920 portrait, 30 fps, with audio; git-ignored).
  Hands are mostly out of frame in it.
- Laptop results: 23 fps, delay p95 78 ms, 10-minute soak stable (+0.4 MB/min).
- Run: `uv run aip track --file samples\talk.mp4 --output-size 720x1280`
