# AI Presenter

Desktop app that turns a creator's **webcam + microphone** into a **live AI presenter**: an AI
character that copies your face, body and hands in real time, with a real-time voice changer.
The output appears as a virtual camera + virtual microphone for OBS, TikTok Live Studio,
YouTube, Zoom, Discord and others.

Two run modes:

- **Local**: everything runs on your own NVIDIA GPU (target: RTX 5050 8 GB).
- **Cloud (bring your own GPU)**: the app rents a GPU on *your* RunPod account, streams through
  it, and always shuts it down at the end.

> Status: **Phases 1, 2, 3, 5 and 6 done** (tracking, voice changer, face avatar, desktop app,
> cloud GPU mode). Phase 4 (full body) is on hold. Progress: [docs/PROGRESS.md](docs/PROGRESS.md).
> See [docs/PLAN.md](docs/PLAN.md) for the roadmap and
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how the parts fit together.

## Run the app (Windows)

You need **Windows**, [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/) (uv
installs the right Python by itself). In PowerShell:

**First time only**

```powershell
git clone https://github.com/N64Mario/Aimodel.git
cd Aimodel
uv sync --extra app --extra voice --extra tracking --extra avatar --extra cloud
uv run aip models download
```

`uv sync` installs everything the app needs (a few GB because of the AI parts, so the first time
takes a while). `aip models download` downloads the AI model files and checks each one.

**Open the app (every time)**

```powershell
cd Aimodel
uv run aip app
```

**Get the latest changes later**

```powershell
git pull
uv sync --extra app --extra voice --extra tracking --extra avatar --extra cloud
```

**Set up inside the app**

- **Setup**: pick the camera and microphone, and press **Install virtual camera** so Zoom,
  OBS and others can see the presenter (Windows asks for one admin OK).
- For the changed voice in other apps, install the free
  [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (the Setup screen shows the link too).
- **No strong NVIDIA graphics card?** Settings → Cloud GPU: paste your own Runpod **API key**
  (not an SSH key), press **Test key**, then pick **Cloud GPU** in the Studio. Details:
  [docs/CLOUD.md](docs/CLOUD.md).
- **Voices**: voice recordings and trained voices are personal data and are **not** in git.
  Train your own with **Voices → Train a new voice…**, or import a `.pth` voice someone sends
  you with **Import a voice**.

More about each screen: [docs/APP.md](docs/APP.md).

## Repository layout

| Folder | What it is |
|---|---|
| `common/` | Config, logging, paths, timing, hardware detection, `aip` CLI |
| `engine/` | Real-time core: input → tracking → avatar / voice → output |
| `app/` | PySide6 desktop app |
| `worker/` | Cloud worker that runs inside the RunPod pod |
| `cloud/` | GPU provider integration (RunPod, later Vast.ai), cost counter, auto-shutdown |
| `license_server/` | FastAPI + PostgreSQL license backend |
| `training/` | Character and voice training pipelines |
| `config/` | `default.yaml` (in git) and `local.yaml` (your overrides, git-ignored) |
| `tests/` | Tests for everything that doesn't need a GPU |
| `docs/` | Plan, architecture, licenses, guides |

## Developer setup (Windows)

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 automatically).

```powershell
git clone https://github.com/N64Mario/Aimodel.git
cd Aimodel
uv sync                 # create .venv with Python 3.11 + dev tools
uv run pytest           # run the tests
uv run aip doctor       # check your GPU and recommended mode
uv run aip config show  # print the resolved config
```

Feature groups are installed when a phase needs them, e.g. `uv sync --extra tracking`.

## Configuration

Values come from `config/default.yaml`, then `config/local.yaml`, then
`%LOCALAPPDATA%\AIPresenter\config.yaml`, and finally environment variables:

```powershell
$env:AIP_VIDEO__SOURCE = "file"
$env:AIP_VIDEO__FILE_PATH = "samples/talk.mp4"
uv run aip config show
```

Unknown keys are rejected, so typos fail loudly. **Secrets never go in config files.** API keys
and license keys are stored in the Windows credential store.

## Quality checks

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

GPU tests are marked `@pytest.mark.gpu` and skipped by default. Run them on a GPU machine with
`uv run pytest -m gpu`.

## License

Proprietary. Third-party components and their licenses: see [docs/PLAN.md](docs/PLAN.md#3-license-table-commercial-use).
