# Cloud worker image (docs/CLOUD.md). Build from the repo root:
#   docker build -f worker/Dockerfile -t ghcr.io/n64mario/aimodel-worker:latest .
# Built by .github/workflows/worker-image.yml (run by hand). Linux x86-64 + NVIDIA GPU.
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libportaudio2 ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    AIP_DATA_DIR=/opt/aip PYTHONUNBUFFERED=1
# dependencies first (cached layer), then the code
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project \
      --extra worker --extra tracking --extra voice --extra avatar
COPY aip ./aip
COPY common ./common
COPY engine ./engine
COPY worker ./worker
RUN uv sync --frozen --no-dev --extra worker --extra tracking --extra voice --extra avatar \
 && uv run --no-sync python -c "import websockets, worker.server" \
 && uv run --no-sync python -m worker.prefetch

EXPOSE 8765
# No restarts: when this process ends, Runpod terminates the pod (terminateOnExit).
CMD ["uv", "run", "--no-sync", "python", "-m", "worker"]
