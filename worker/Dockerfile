# Cloud worker image (docs/CLOUD.md). Build from the repo root:
#   docker build -f worker/Dockerfile -t ghcr.io/n64mario/aimodel-worker:latest .
# Built by .github/workflows/worker-image.yml (run by hand). Linux x86-64 + NVIDIA GPU.
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libegl1 libgles2 libglib2.0-0 libportaudio2 ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    AIP_DATA_DIR=/opt/aip PYTHONUNBUFFERED=1
# Dependencies first, then the code. They're split into several layers, biggest apart (CUDA
# libraries, torch, the rest), so Runpod downloads them in parallel; the workflow also
# compresses them with zstd, which unpacks several times faster than gzip. One 9 GB layer took
# a fresh Runpod GPU over 15 minutes to start (2026-12-11).
COPY pyproject.toml uv.lock README.md ./
ARG EXTRAS="--extra worker --extra tracking --extra voice --extra avatar"
ARG TORCH_INDEX="--extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match"
RUN uv venv /app/.venv \
 && uv export --frozen --no-dev --no-emit-project --no-hashes $EXTRAS -o /tmp/req.txt
RUN grep -E '^nvidia-(cudnn|cublas|cusparselt)' /tmp/req.txt > /tmp/big.txt \
 && uv pip install --python /app/.venv --no-deps $TORCH_INDEX -r /tmp/big.txt
RUN grep -E '^nvidia-' /tmp/req.txt | grep -vE '^nvidia-(cudnn|cublas|cusparselt)' > /tmp/cuda.txt \
 && uv pip install --python /app/.venv --no-deps $TORCH_INDEX -r /tmp/cuda.txt
RUN grep -E '^(torch|triton)==' /tmp/req.txt > /tmp/torch.txt \
 && uv pip install --python /app/.venv --no-deps $TORCH_INDEX -r /tmp/torch.txt
RUN uv sync --frozen --no-dev --no-install-project $EXTRAS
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
