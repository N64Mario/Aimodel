"""Train an RVC v2 48 kHz voice on the pod: the same steps as tools/runpod_train_voice.sh.

RVC WebUI 2.2.231006's own scripts (slice, pitch, train) run in their Python 3.10 env, except
the feature step, which uses our HuBERT loader (tools/rvc_extract_features.py) so training and
live conversion read speech the same way. Paths come from env vars set by trainer/Dockerfile.

``FakePipeline`` (``AIP_TRAIN_FAKE=1``) runs the same reporting in seconds, for tests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

NAME = "voice"  # internal name; the app names the voice when it imports it
SAVE_EVERY = 25
EPOCH_RE = re.compile(r"Epoch:\s*(\d+)")
# share of the whole job for each step (training gets the rest, by epoch)
STEPS = {"slicing": (0, 4), "pitch": (4, 9), "features": (9, 14), "training": (14, 96),
         "index": (96, 100)}  # fmt: skip

Report = Callable[[dict[str, object]], Awaitable[None]]


class TrainingFailed(RuntimeError):
    """A step failed; the message is shown to the user."""


@dataclass
class Paths:
    rvc: Path = field(default_factory=lambda: Path(os.environ.get("AIP_RVC", "/opt/rvc")))
    py: Path = field(
        default_factory=lambda: Path(os.environ.get("AIP_RVC_PY", "/opt/rvcenv/bin/python"))
    )
    repo: Path = field(default_factory=lambda: Path(os.environ.get("AIP_REPO", "/app")))
    hubert: Path = field(default_factory=lambda: Path(os.environ.get(
        "AIP_HUBERT", "/opt/rvc/assets/hubert/hubert_base.pt")))  # fmt: skip


def progress(step: str, frac: float = 0.0, **extra: object) -> dict[str, object]:
    a, b = STEPS[step]
    return {"step": step, "pct": round(a + (b - a) * max(0.0, min(1.0, frac)), 1), **extra}


async def _run(argv: list[str], cwd: Path, env: dict[str, str] | None = None,
               on_line: Callable[[str], Awaitable[None]] | None = None,
               log_file: Path | None = None) -> int:  # fmt: skip
    proc = await asyncio.create_subprocess_exec(
        *argv, cwd=str(cwd), env={**os.environ, **(env or {})},
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )  # fmt: skip
    assert proc.stdout is not None
    tail: list[str] = []
    out = log_file.open("a", encoding="utf-8") if log_file else None
    try:
        async for raw in proc.stdout:
            line = raw.decode(errors="replace").rstrip()
            tail = [*tail[-30:], line]
            if out:
                out.write(line + "\n")
            if on_line:
                await on_line(line)
    finally:
        if out:
            out.close()
    code = await proc.wait()
    if code != 0:
        log.warning("%s exited %s; last lines:\n%s", argv[1] if len(argv) > 1 else argv[0], code,
                    "\n".join(tail[-10:]))  # fmt: skip
    return code


class RvcPipeline:
    def __init__(self, work: Path, paths: Paths | None = None) -> None:
        self.work = work
        self.p = paths or Paths()

    async def run(self, recordings: list[Path], epochs: int, report: Report) -> dict[str, Path]:
        p, name = self.p, NAME
        exp = p.rvc / "logs" / name
        data = self.work / "data"
        out = self.work / "out"
        logf = self.work / "train.log"
        for d in (exp, data, out):
            d.mkdir(parents=True, exist_ok=True)
        for r in recordings:
            link = data / r.name
            if not link.exists():
                link.symlink_to(r)
        ncpu = str(os.cpu_count() or 4)

        await report(progress("slicing"))
        await _run([str(p.py), "infer/modules/train/preprocess.py", str(data), "48000", ncpu,
                    str(exp), "False", "3.7"], p.rvc, log_file=logf)  # fmt: skip
        clips = len(list((exp / "0_gt_wavs").glob("*.wav")))
        if clips < 10:
            raise TrainingFailed(
                "Not enough usable speech in the recordings (too short or silent)."
            )

        await report(progress("pitch", detail=f"{clips} clips"))
        code = await _run([str(p.py), "infer/modules/train/extract/extract_f0_rmvpe.py", "1", "0",
                           "0", str(exp), "True"], p.rvc, log_file=logf)  # fmt: skip
        if code != 0:
            raise TrainingFailed("The pitch step failed.")

        await report(progress("features"))
        code = await _run([str(p.py), str(p.repo / "tools" / "rvc_extract_features.py"), str(exp),
                           str(p.hubert), "v2"], p.rvc, env={"PYTHONPATH": str(p.repo)},
                          log_file=logf)  # fmt: skip
        if code != 0:
            raise TrainingFailed("The speech-feature step failed.")
        write_filelist(exp, p.rvc)

        bs = await _batch_size(p)
        t0 = time.monotonic()
        last = [0]

        async def on_line(line: str) -> None:
            m = EPOCH_RE.search(line)
            if m and int(m.group(1)) > last[0]:
                last[0] = int(m.group(1))
                done = min(last[0], epochs)
                per = (time.monotonic() - t0) / max(done, 1)
                await report(progress("training", done / epochs, epoch=done, epochs=epochs,
                                      eta_s=round(per * (epochs - done) + 60)))  # fmt: skip

        await report(progress("training", 0.0, epoch=0, epochs=epochs))
        # RVC's train.py ends with exit code 2333333 even when all went well: check the file.
        await _run([str(p.py), "infer/modules/train/train.py", "-e", name, "-sr", "48k", "-f0", "1",
                    "-bs", str(bs), "-g", "0", "-te", str(epochs), "-se", str(SAVE_EVERY),
                    "-pg", "assets/pretrained_v2/f0G48k.pth",
                    "-pd", "assets/pretrained_v2/f0D48k.pth",
                    "-l", "1", "-c", "0", "-sw", "1", "-v", "v2"],
                   p.rvc, on_line=on_line, log_file=logf)  # fmt: skip
        pth = p.rvc / "assets" / "weights" / f"{name}.pth"
        if not pth.exists():
            raise TrainingFailed("Training stopped before the voice was saved.")

        await report(progress("index"))
        index = out / f"{name}.index"
        code = await _run([str(p.py), str(p.repo / "tools" / "rvc_make_index.py"), str(exp),
                           str(index)], p.rvc, env={"PYTHONPATH": str(p.repo)},
                          log_file=logf)  # fmt: skip
        files = {"pth": pth}
        if code == 0 and index.exists():
            files["index"] = index  # optional: the voice works without it
        await report({"step": "sending", "pct": 100.0})
        return files


def write_filelist(exp: Path, rvc: Path) -> int:
    """RVC's training list (every clip that has all three feature files) + 2 silence clips."""
    names = {n.stem for n in (exp / "0_gt_wavs").iterdir()}
    for sub in ("3_feature768", "2a_f0", "2b-f0nsf"):
        names &= {n.name.split(".")[0] for n in (exp / sub).iterdir()}
    rows = [f"{exp}/0_gt_wavs/{n}.wav|{exp}/3_feature768/{n}.npy|{exp}/2a_f0/{n}.wav.npy|"
            f"{exp}/2b-f0nsf/{n}.wav.npy|0" for n in sorted(names)]  # fmt: skip
    mute = rvc / "logs" / "mute"
    rows += [f"{mute}/0_gt_wavs/mute48k.wav|{mute}/3_feature768/mute.npy|{mute}/2a_f0/mute.wav.npy|"
             f"{mute}/2b-f0nsf/mute.wav.npy|0"] * 2  # fmt: skip
    random.shuffle(rows)
    (exp / "filelist.txt").write_text("\n".join(rows))
    cfg = json.loads((rvc / "configs" / "v2" / "48k.json").read_text())
    (exp / "config.json").write_text(json.dumps(cfg, indent=4, sort_keys=True))
    return len(rows) - 2


async def _batch_size(p: Paths) -> int:
    proc = await asyncio.create_subprocess_exec(
        str(p.py), "-c",
        "import torch;m=torch.cuda.get_device_properties(0).total_memory/2**30;"
        "print(12 if m>20 else 8 if m>11 else 4)",
        stdout=asyncio.subprocess.PIPE,
    )  # fmt: skip
    out, _ = await proc.communicate()
    try:
        return int(out.decode().strip())
    except ValueError:
        return 4


class FakePipeline:
    """Same reporting, a few seconds, tiny result files (tests; ``AIP_TRAIN_FAKE=1``)."""

    def __init__(self, work: Path, step_s: float = 0.05) -> None:
        self.work, self.step_s = work, step_s

    async def run(self, recordings: list[Path], epochs: int, report: Report) -> dict[str, Path]:
        if os.environ.get("AIP_TRAIN_FAKE_FAIL"):
            await report(progress("slicing"))
            raise TrainingFailed(
                "Not enough usable speech in the recordings (too short or silent)."
            )
        for step in ("slicing", "pitch", "features"):
            await report(progress(step))
            await asyncio.sleep(self.step_s)
        for e in range(1, epochs + 1):
            await report(progress("training", e / epochs, epoch=e, epochs=epochs, eta_s=epochs - e))
            await asyncio.sleep(self.step_s / 5)
        await report(progress("index"))
        out = self.work / "out"
        out.mkdir(parents=True, exist_ok=True)
        size = sum(r.stat().st_size for r in recordings)
        (out / "voice.pth").write_bytes(b"fake pth " * 1000 + str(size).encode())
        (out / "voice.index").write_bytes(os.urandom(5 * 1024 * 1024))  # > one chunk
        await report({"step": "sending", "pct": 100.0})
        return {"pth": out / "voice.pth", "index": out / "voice.index"}
