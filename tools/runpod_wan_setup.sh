#!/usr/bin/env bash
# Phase 4 test, step 1: prepare a RunPod GPU for Wan-Animate-2 (distilled, Apache 2.0).
#
#   bash tools/runpod_wan_setup.sh [AUTO_STOP_MINUTES]
#
# Installs diffusers (from git: WanAnimate2Pipeline is new), downloads the weights to the volume
# (/workspace/wan2, ~46 GB, kept if the pod is only stopped), and prints the pipeline's call
# signature so the run script (tools/wan_animate_test.py) uses the right argument names.
# Safety first: the pod stops itself after AUTO_STOP_MINUTES (default 180).
set -euo pipefail
AUTO_STOP_MIN="${1:-180}"
MODEL=Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers
WEIGHTS=/workspace/wan2
ENV=/workspace/wanenv

if [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null; then
  nohup bash -c "sleep $((AUTO_STOP_MIN * 60)); runpodctl stop pod $RUNPOD_POD_ID" \
    >/tmp/autostop.log 2>&1 &
  echo ">>> Safety timer: this pod stops itself in ${AUTO_STOP_MIN} minutes."
fi

echo ">>> 1/4 System packages"
apt-get update -qq
apt-get install -y -qq ffmpeg git >/dev/null
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH" UV_LINK_MODE=copy

echo ">>> 2/4 Python env (torch cu128 + diffusers from git)"
if [[ ! -x "$ENV/bin/python" ]]; then
  uv venv -q -p 3.11 "$ENV"
  uv pip install -q -p "$ENV" torch torchvision --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q -p "$ENV" "git+https://github.com/huggingface/diffusers" transformers \
    accelerate ftfy sentencepiece imageio imageio-ffmpeg opencv-python-headless \
    "huggingface_hub[hf_xet]" peft
fi
PY="$ENV/bin/python"

echo ">>> 3/4 Weights -> $WEIGHTS (about 46 GB; resumes if interrupted)"
"$ENV/bin/hf" download "$MODEL" --local-dir "$WEIGHTS" >/workspace/wan_download.log 2>&1
du -sh "$WEIGHTS"

echo ">>> 4/4 Pipeline signature"
"$PY" - <<'PYEOF'
import inspect, json
import diffusers
print("diffusers", diffusers.__version__)
cls = getattr(diffusers, "WanAnimate2Pipeline", None)
if cls is None:
    print("WanAnimate2Pipeline NOT in this diffusers; model_index says:")
    print(json.load(open("/workspace/wan2/model_index.json")))
else:
    print(inspect.signature(cls.__call__))
    doc = inspect.getdoc(cls.__call__) or ""
    print(doc[:6000])
PYEOF
echo ">>> Setup done."
