"""Write an untrained RVC v2 48 kHz voice file (random weights) for plumbing tests.

The output sounds like noise; it only proves loading, pitch, streaming and timing work before a
real voice is trained. Usage: uv run python tools/rvc_dummy_voice.py out.pth [--tiny]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from engine.voice.rvc.infer_pack.models import SynthesizerTrnMs768NSFsid

# configs/v2/48k.json of RVC 2.2, in the order RVC saves "config" in a voice file.
CONFIG_48K = [1025, 36, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11],
              [[1, 3, 5], [1, 3, 5], [1, 3, 5]], [12, 10, 2, 2], 512, [24, 20, 4, 4],
              109, 256, 48000]  # fmt: skip
TINY_48K = [1025, 36, 16, 16, 32, 2, 1, 3, 0, "1", [3], [[1, 3, 5]], [12, 10, 2, 2], 16,
            [24, 20, 4, 4], 1, 8, 48000]  # fmt: skip


def make(path: Path, tiny: bool = False) -> None:
    cfg = list(TINY_48K if tiny else CONFIG_48K)
    torch.manual_seed(0)
    net = SynthesizerTrnMs768NSFsid(*cfg, is_half=False)
    weight = {k: v for k, v in net.state_dict().items() if not k.startswith("enc_q.")}
    torch.save({"weight": weight, "config": cfg, "info": "dummy", "sr": "48k", "f0": 1,
                "version": "v2"}, path)  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    make(Path(a.out), a.tiny)
    print(f"wrote {a.out}")
