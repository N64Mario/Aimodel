# Cloud mode (Phase 6)

For people whose PC can't run the character (no NVIDIA RTX card), the app rents a GPU pod
on **the customer's own Runpod account** for the length of a stream. The camera and mic go up,
the character video and changed voice come back, and the rest of the app works as usual
(preview, virtual camera, VB-Cable, lip sync, the AI tag).

## How the pieces fit

```
App (GUI)                          Runpod (customer's account)
  cloud/session.py  --REST v2-->   create pod / get / terminate     (api.runpod.io/v2)
  video engine  ==WebSocket==>     worker /video: tracking + character (same engine code)
  audio engine  ==WebSocket==>     worker /audio: voice changer        (same engine code)
                    wss://{pod}-8765.proxy.runpod.net
```

- The local engines keep the camera, mic, preview, virtual camera and VB-Cable. In cloud mode
  only the middle step is swapped: `engine/cloud/remote.py` has a `RemoteRenderer` (sends
  the camera frame, shows the newest frame that came back) and a `RemoteVoice` processor (sends
  each audio block, plays what came back through a small jitter buffer).
- The worker (`worker/`) runs the same `engine` code on the pod: the tracker and renderer per
  video frame, and `VoiceCore` for audio.

## Why WebSocket and not WebRTC (change from PLAN.md)

Runpod pods **do not support UDP** ("Pods do not support UDP connections", Runpod docs,
expose-ports). WebRTC would need a TURN relay over TCP on the pod, so the media would ride on
TCP anyway, with more moving parts. A WebSocket through Runpod's HTTPS proxy:

- needs no public IP or port mapping, works on every pod,
- is encrypted (Cloudflare TLS) with a real certificate,
- and keeps the "newest frame only" rule easy: at most 2 frames in flight, older ones dropped.

The transport is behind one small class (`engine/cloud/link.py`), so WebRTC can be added later
without touching the rest.

Video is JPEG per frame (camera frames sent at most 640 px on the long side; results at the
output size). Audio is 16-bit PCM, 48 kHz mono (96 kB/s each way). H.264 for video is a later
bandwidth improvement.

## Security

- The Runpod API key is stored in the Windows credential store (`keyring`), entered by the user
  in Settings. Never in config files or logs.
- Each session makes a random token. The pod gets it as an env var (visible only in the
  customer's own account); every WebSocket must present it in its first message, else it is
  closed.

## "Pods must always stop": the safety nets

Every path ends with the pod **terminated and confirmed** (Runpod `DELETE /v2/pods/{id}`, then
`GET` shows `TERMINATED` or 404). Four layers, so one failing is not enough to leave a pod
running:

1. **The app** terminates the pod on Stop, on any error, at the time limit, when the link is
   lost longer than the grace period, and when the app quits (also from `atexit`). Terminate is
   retried with back-off and then confirmed.
2. **Crash recovery**: the pod id is written to `<data dir>/cloud_pods.json` before the pod is
   created; at the next app start, any pod listed there or named `aip-presenter-*` that is not
   terminated is terminated (the user's other pods are never touched).
3. **The worker's own watchdog**: if no app is connected for the grace period, or the session
   deadline passes, the worker exits. The pod is created with
   `restarts: {policy: NEVER, terminateOnExit: true}`, so Runpod terminates it.
4. **Runpod's `stopAt`**: every pod is created with `stopAt` = deadline + 10 minutes, so Runpod
   stops it on its own even if everything above failed. The pod has no volume, so a stopped pod
   costs nothing (Runpod bills stopped pods only for volume disk).

## Cost

The cost counter is Runpod's hourly price for the pod (`cost` on the pod) times the time since
the pod was created (billing starts at creation, not when the stream starts), shown live in
the Studio together with the time left.

## Code map

- `cloud/provider.py` (plans, pod info, `GpuProvider` interface, errors),
  `cloud/runpod.py` (Runpod REST v2, standard library only), `cloud/session.py` (state machine,
  watchdog, cost, `PodRegistry`, `cleanup_leftovers`), `cloud/keys.py` (Windows credential
  store), `cloud/fake.py` (in-memory provider for tests).
- `engine/cloud/` (no Qt): `protocol.py` (messages, file uploads), `link.py` (WebSocket client
  thread, newest-frame sending, reconnect), `remote.py` (`RemoteRenderer`, `RemoteVoice`,
  `NullTracker`, which user files to upload).
- `worker/` (runs on the pod): `server.py` (WebSocket server, token check, uploads, engine
  cache), `engines.py` (video + voice on the pod, shared lip-sync mailbox), `watchdog.py`,
  `__main__.py`, `prefetch.py` (models baked into the image), `Dockerfile`.
- App: `app/cloud_control.py` (one session, Qt-safe signals, `atexit`, leftover cleanup),
  `app/controller.py` (Go live on the cloud: rent → wait → start engines with `{url, token}`),
  Settings → "Cloud GPU (Runpod)" card, Studio → "Run on" + cloud chip with cost / time left.

## Files the pod needs

The character picture, the background picture and the voice (+ its `.index` and `.json`) are
on the user's PC. The link sends their sha256 in HELLO; the worker answers NEED for the ones it
doesn't have, the link uploads them, and the worker checks the sha256 before using them. They
are kept by checksum for the life of the pod, so reconnects don't upload again. Nothing is kept
after the pod ends (no volume).

## Voice in cloud mode

Noise gate and output volume stay on the PC; only the voice model runs on the pod. Mic blocks
(20 ms) go up as PCM16, the worker answers each block with one converted block (1:1), and a
small jitter buffer (~120 ms) on the PC evens out the network. Live voice sliders are forwarded
(only the voice fields, so the volume is never applied twice). The pod's voice also drives the
character's lip sync there (one shared mouth mailbox), exactly like on the desktop.

## Tests (no money spent)

- `tests/test_cloud_link.py`: a real worker server on localhost + real client links: video and
  voice round trips, wrong token refused, uploads once + checksum, watchdog rules, and the real
  `VideoService` running in cloud mode end to end.
- `tests/test_cloud_session.py`: "always stop": normal stop, sold-out fallback, bad key, stop
  while booting, pod dying, boot timeout, time limit (+ warning), lost connection, Runpod
  stopping the pod, crashes inside the session, a broken event handler, network trouble while
  terminating, an unconfirmed stop (reported with the pod id + cleaned up next start), and that
  cleanup never touches the user's other pods. Runpod REST client against a fake transport.
- `tests/test_app.py`: Go live on the cloud rents first, then starts the engines with the
  link; Stop and closing the app both terminate the pod; no key gives a clear message.

## Clients use their own Runpod key

Each client pastes their own Runpod **API key** (not an SSH key) in Settings → Cloud GPU, with
first-time steps on the card, and presses Test key (`cloud.session.check_key`: reads the GPU
list and the account's pods, no money spent). Decision 2026-12-11: both images
(`aimodel-worker`, `aimodel-trainer`) are made **public** on GHCR, so clients need no registry
login; `find_registry` finds none and the pod pulls the public image. The images hold code
only, no keys or personal data.

## Training a new voice (Voices → "Train a new voice…")

The owner picks recordings of one person (10–30 min ideal, 3 min minimum, 60 max), names the
voice, ticks the permission box and presses Start training. The app rents a GPU with the same
`CloudSession` as live mode, so every safety net above applies, with these changes
(`app/voice_training.py`, `training_config`):

- Image `cloud.train_image` = `ghcr.io/n64mario/aimodel-trainer` (`worker/Dockerfile.train`,
  built by `.github/workflows/trainer-image.yml` on a `trainer-v*` tag). Same registry login.
- Time limit from the estimate (1.6 × expected + 20 min, 60–240 min). Runpod `stopAt` = limit
  + 12 min as before.
- The connection may drop for up to 10 min: training carries on, the app reconnects and picks
  up the progress (no new upload). The pod's watchdog ends everything if the app never returns.
- Recordings go up in 4 MB pieces, each file checked by SHA-256 (`FILE_START`/`FILE`/`FILE_END`);
  the voice (`.pth` + `.index`) comes back the same way. Then the app sends `GOT`, the trainer
  exits, Runpod deletes the pod, and the app also terminates it and confirms. No volume: the
  recordings are gone with the pod.
- On the pod (`worker/train_server.py`, `worker/train_pipeline.py`): exactly the steps of
  `tools/runpod_train_voice.sh` (RVC 2.2.231006 slicing, RMVPE pitch, our HuBERT features,
  48k v2 training from the pretrained f0G48k/f0D48k, faiss index). Every model file is
  SHA-256-checked when the image is built.
- Back on the PC the voice is imported like a hand-imported `.pth` (ONNX conversion) and
  selected. The downloaded files stay in `data/training/<time>/` (personal data, not in git).
- Quality: Quick = 100 rounds, Best = 200 rounds (what trained the owner's voice).
  Estimate on an RTX 4090: ~12 min setup + 0.36 s per round per minute of audio.

Tests (`tests/test_train.py`, no money): the real trainer server on localhost with a pretend
training step; upload/download in pieces, damaged pieces, wrong token, bad files, reconnect
mid-training without a new upload, a failed training, cancel, and the app flow from renting to
"ready" with a pretend Runpod, checking the GPU is always stopped.

## Not done yet (needs the owner)

1. **Build the worker image**: run the "Build cloud worker image" workflow on GitHub (it
   pushes `ghcr.io/n64mario/aimodel-worker`). The image is private by default: either make it
   public or add a GitHub token under Runpod → Settings → Container Registry Auth (then the
   pod needs `containerRegistryAuthId`, not wired yet).
2. **Build the trainer image** (push a `trainer-v*` tag) and run the first real training
   from the app (~$0.70 for 35 min of audio on an RTX 4090).
3. **First real test on Runpod** (about $0.50–1): the owner pastes their Runpod API key in
   Settings → Cloud, picks a card, chooses Run on → Cloud GPU and presses Go live. Check: the
   WebSocket works through Runpod's HTTPS proxy (not documented by Runpod), the delay, the cost
   shown vs the Runpod bill, and that the pod is gone afterwards on runpod.io.
