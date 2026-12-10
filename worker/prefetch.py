"""Download every model into the image at build time, so a pod starts fast: ``python -m
worker.prefetch``. Uses the same checked downloads as the desktop app (sha256 verified)."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("prefetch")
    from engine.models import MODELS, ensure_model

    models = Path(os.environ.get("AIP_DATA_DIR", "/opt/aip")) / "models"
    for name in MODELS:
        log.info("model %s", name)
        ensure_model(name, models, timeout_s=1800)
    from engine.voice.rvc.export import ensure_encoders_onnx

    ensure_encoders_onnx(models, "v2")  # voices are v2; v1 ones are fetched on first use
    return 0


if __name__ == "__main__":
    sys.exit(main())
