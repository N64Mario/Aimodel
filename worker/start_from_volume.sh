#!/bin/sh
# Start the worker from an install kept on the Runpod network volume (see Dockerfile.lite).
# The install is keyed by the lock file and the Python version, so a new app version installs
# afresh once and the old install is removed. A half-finished install (pod stopped midway) has
# no .ready mark and is redone.
set -eu
VOL="${AIP_VOLUME:-/workspace}"
if [ ! -d "$VOL" ] || [ ! -w "$VOL" ]; then
  echo "[start] no storage at $VOL: installing on this pod only (slow)"
  VOL=/opt/aip-local
fi
PY=$(python3 -c 'import sys; print(f"py{sys.version_info[0]}{sys.version_info[1]}")')
KEY=$(cat /app/uv.lock /app/pyproject.toml | sha256sum | cut -c1-16)-$PY
ENV_DIR="$VOL/aip/env-$KEY"
EXTRAS="--extra worker --extra tracking --extra voice --extra avatar"
export AIP_DATA_DIR="$VOL/aip/data"
export UV_PROJECT_ENVIRONMENT="$ENV_DIR"
export UV_CACHE_DIR=/tmp/uv-cache
mkdir -p "$VOL/aip" "$AIP_DATA_DIR"
cd /app
if [ ! -f "$ENV_DIR/.ready" ]; then
  echo "[start] installing the AI on the storage (one time, a few minutes)"
  rm -rf "$ENV_DIR"
  # shellcheck disable=SC2086
  uv sync --frozen --no-dev $EXTRAS
  uv run --no-sync python -c "import websockets, worker.server"
  touch "$ENV_DIR/.ready"
  for d in "$VOL"/aip/env-*; do
    [ "$d" = "$ENV_DIR" ] || rm -rf "$d"
  done
  rm -rf "$UV_CACHE_DIR"
fi
echo "[start] checking models"
uv run --no-sync python -m worker.prefetch
echo "[start] starting the worker"
exec uv run --no-sync python -m worker
