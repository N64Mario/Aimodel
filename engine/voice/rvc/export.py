"""Export an RVC voice and the shared encoders (HuBERT, RMVPE) to ONNX.

Needs PyTorch (import time only). The app then runs the ``.onnx`` files with ONNX Runtime on
NVIDIA (CUDA), any DirectX 12 GPU (DirectML) or the CPU, see ``onnx_voice.py``.

All graphs take any input length. RVC's relative-position attention converts lengths with
``int()``/``max()``, which would freeze the exported graph to the example length; while
exporting it is swapped for the same maths written for symbolic lengths (valid for inputs longer
than the attention window, which every real call is: ``MIN_FRAMES``).
"""

from __future__ import annotations

import contextlib
import logging
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import onnx
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from engine.voice.rvc.onnx_voice import encoder_paths
from engine.voice.rvc.voice import SynthInfo, load_synth

log = logging.getLogger(__name__)

OPSET = 18
FORMAT = "aip-rvc-1"
"""Written into each voice ``.onnx`` (metadata ``format``) so the app knows how to drive it."""
MIN_FRAMES = 32
"""Shortest synthesizer input (10 ms frames) the exported voice accepts."""


# --- symbolic-length versions of RVC's MultiHeadAttention helpers --------------------------


def _get_relative_embeddings(self: Any, relative_embeddings: Tensor, length: Any) -> Tensor:
    # length > window_size + 1 always here: pad, no slice (2*w+1 + 2*(L-w-1) = 2L-1 rows).
    pad = length - (self.window_size + 1)
    return F.pad(relative_embeddings, [0, 0, pad, pad, 0, 0])


def _relative_position_to_absolute_position(self: Any, x: Tensor) -> Tensor:
    batch, heads, length, _ = x.size()
    x = F.pad(x, [0, 1, 0, 0, 0, 0, 0, 0])
    x_flat = x.reshape(batch, heads, length * 2 * length)
    x_flat = F.pad(x_flat, [0, length - 1, 0, 0, 0, 0])
    return x_flat.reshape(batch, heads, length + 1, 2 * length - 1)[:, :, :length, length - 1 :]


def _absolute_position_to_relative_position(self: Any, x: Tensor) -> Tensor:
    batch, heads, length, _ = x.size()
    x = F.pad(x, [0, length - 1, 0, 0, 0, 0, 0, 0])
    x_flat = x.reshape(batch, heads, length * length + length * (length - 1))
    x_flat = F.pad(x_flat, [length, 0, 0, 0, 0, 0])
    return x_flat.reshape(batch, heads, length, 2 * length)[:, :, :, 1:]


@contextlib.contextmanager
def _export_friendly_attention() -> Iterator[None]:
    from engine.voice.rvc.infer_pack.attentions import MultiHeadAttention as MHA

    names = (
        "_get_relative_embeddings",
        "_relative_position_to_absolute_position",
        "_absolute_position_to_relative_position",
    )
    saved = {n: getattr(MHA, n) for n in names}
    new = (
        _get_relative_embeddings,
        _relative_position_to_absolute_position,
        _absolute_position_to_relative_position,
    )
    try:
        for n, f in zip(names, new, strict=True):
            setattr(MHA, n, f)
        yield
    finally:
        for n, f in saved.items():
            setattr(MHA, n, f)


# --- graphs -------------------------------------------------------------------------------


class _SynthGraph(nn.Module):
    """features (+ pitch) -> audio for the frames from ``skip`` on (the rest is context).

    Same as ``RvcVoice._synthesize``; the speaker embedding is fixed to speaker 0.
    """

    def __init__(self, net: Any, has_f0: bool) -> None:
        super().__init__()
        self.net: Any = net
        self.has_f0 = has_f0
        with torch.no_grad():
            g = net.emb_g(torch.tensor([0])).unsqueeze(-1)
        self.register_buffer("g", g)

    def forward(
        self, feats: Tensor, lengths: Tensor, pitch: Tensor, pitchf: Tensor, skip: Tensor
    ) -> Tensor:
        net = self.net
        m_p, logs_p, x_mask = net.enc_p(feats, pitch if self.has_f0 else None, lengths)
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask
        z_p, x_mask = z_p[:, :, skip:], x_mask[:, :, skip:]
        z = net.flow(z_p, x_mask, g=self.g, reverse=True)
        if self.has_f0:
            return net.dec(z * x_mask, pitchf[:, skip:], g=self.g)  # type: ignore[no-any-return]
        return net.dec(z * x_mask, g=self.g)  # type: ignore[no-any-return]


class _HubertGraph(nn.Module):
    def __init__(self, hubert: nn.Module, version: str) -> None:
        super().__init__()
        self.hubert: Any = hubert
        self.version = version

    def forward(self, audio: Tensor) -> Tensor:
        return self.hubert.features(audio, self.version)  # type: ignore[no-any-return]


def make_dml_friendly(proto: onnx.ModelProto) -> int:
    """Remove two attributes DirectML mishandles; both are no-ops in these graphs.

    - Reshape ``allowzero=1`` (the exporter always sets it): only matters when a target shape
      holds a 0, and no tensor here has a zero-length dimension.
    - ConvTranspose ``output_padding`` of all zeros (the default): DirectML rejects it written
      out explicitly ("The parameter is incorrect").

    Returns the number of nodes changed.
    """

    def drop(a: onnx.AttributeProto, op: str) -> bool:
        if op == "Reshape":
            return a.name == "allowzero" and a.i == 1
        if op == "ConvTranspose":
            return a.name == "output_padding" and not any(a.ints)
        return False

    changed = 0
    for node in proto.graph.node:
        keep = [a for a in node.attribute if not drop(a, node.op_type)]
        if len(keep) != len(node.attribute):
            del node.attribute[:]
            node.attribute.extend(keep)
            changed += 1
    return changed


def _export(
    model: nn.Module, args: tuple[Tensor, ...], out: Path, names: list[str], output: str,
    dynamic: dict[str, dict[int, Any] | None], meta: dict[str, str],
) -> None:  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.onnx")
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(
                model.eval(), args, str(tmp), dynamo=True, opset_version=OPSET,
                external_data=False, input_names=names, output_names=[output],
                dynamic_shapes=dynamic, verbose=False,
            )  # fmt: skip
        except Exception as e:
            # Some torch versions (e.g. 2.11) can't trace RMVPE's bidirectional GRU with
            # torch.export; the older TorchScript exporter handles it fine.
            log.warning("new ONNX exporter failed (%s); using the classic one", type(e).__name__)
            axes = {n: {ax: f"{n}_{ax}" for ax in d} for n, d in dynamic.items() if d}
            torch.onnx.export(
                model.eval(), args, str(tmp), dynamo=False, opset_version=OPSET,
                input_names=names, output_names=[output], dynamic_axes=axes,
            )  # fmt: skip
    proto = onnx.load(str(tmp))
    make_dml_friendly(proto)
    for k, v in meta.items():
        proto.metadata_props.add(key=k, value=v)
    onnx.save(proto, str(out))
    tmp.unlink(missing_ok=True)


def export_voice(model_path: Path, out: Path) -> SynthInfo:
    """``.pth`` voice -> ``.onnx`` (float32). Returns what the voice is."""
    from torch.export import Dim

    net, info = load_synth(model_path, half=False)
    graph = _SynthGraph(net, info.has_f0)
    p = 96
    args = (
        torch.randn(1, p, info.feat_dim),
        torch.tensor([p]),
        torch.randint(1, 255, (1, p)),
        torch.rand(1, p) * 200 + 80,
        torch.tensor(p - 16),
    )
    frames = Dim("frames", min=MIN_FRAMES, max=6000)
    dyn: dict[str, dict[int, Any] | None] = {
        "feats": {1: frames}, "lengths": None, "pitch": {1: frames}, "pitchf": {1: frames},
        "skip": None,
    }  # fmt: skip
    meta = {
        "format": FORMAT, "version": info.version, "f0": str(int(info.has_f0)),
        "sample_rate": str(info.sample_rate), "source": model_path.name,
    }  # fmt: skip
    with _export_friendly_attention():
        _export(graph, args, out, ["feats", "lengths", "pitch", "pitchf", "skip"], "audio",
                dyn, meta)  # fmt: skip
    log.info("exported %s -> %s", model_path.name, out)
    return info


def export_hubert(pt_path: Path, out: Path, version: str = "v2") -> None:
    from torch.export import Dim

    from engine.voice.rvc.hubert import load_hubert

    graph = _HubertGraph(load_hubert(pt_path, "cpu").float(), version)
    samples = Dim("samples", min=4000, max=16000 * 60)
    _export(graph, (torch.randn(1, 16000) * 0.1,), out, ["audio"], "feats",
            {"audio": {1: samples}}, {"format": FORMAT, "version": version})  # fmt: skip


def export_rmvpe(pt_path: Path, out: Path) -> None:
    from torch.export import Dim

    from engine.voice.rvc.infer_pack.rmvpe_net import E2E

    net = E2E(4, 1, (2, 2))
    net.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    # The network wants a multiple of 32 frames: export the length as 32 * blocks.
    blocks = Dim("blocks", min=1, max=200)
    _export(net, (torch.randn(1, 128, 64),), out, ["mel"], "salience",
            {"mel": {2: 32 * blocks}}, {"format": FORMAT})  # fmt: skip


def ensure_encoders_onnx(models_dir: Path, version: str = "v2") -> tuple[Path, Path]:
    """Export HuBERT and RMVPE once (downloads the pinned ``.pt`` files if needed)."""
    from engine.models import ensure_model

    hub, rmv = encoder_paths(models_dir, version)
    if not hub.exists():
        export_hubert(ensure_model("rvc_hubert_base", models_dir, timeout_s=600), hub, version)
    if not rmv.exists():
        export_rmvpe(ensure_model("rvc_rmvpe", models_dir, timeout_s=600), rmv)
    return hub, rmv


def import_voice(
    pth: Path,
    voices_dir: Path,
    models_dir: Path,
    *,
    name: str | None = None,
    index: Path | None = None,
    replace: bool = False,
    consent: bool = False,
) -> Path:
    """RVC ``.pth`` (+ ``.index``) -> My Voices: ``NAME.onnx`` + ``NAME.index`` + ``NAME.json``.

    Also exports the shared encoders the first time. ``consent`` records that the user
    confirmed they may use this voice (their own, or the speaker agreed). Returns the ``.onnx``.
    """
    import datetime as dt
    import json
    import shutil

    if not pth.exists():
        raise FileNotFoundError(pth)
    name = name or pth.stem
    voices_dir.mkdir(parents=True, exist_ok=True)
    out = voices_dir / f"{name}.onnx"
    if out.exists() and not replace:
        raise FileExistsError(f"a voice called {name!r} already exists")
    info = export_voice(pth, out)
    index_out = None
    if index is not None:
        index_out = voices_dir / f"{name}.index"
        shutil.copyfile(index, index_out)
    else:
        (voices_dir / f"{name}.index").unlink(missing_ok=True)  # don't keep a stale one
    meta = {
        "name": name, "version": info.version, "f0": info.has_f0,
        "sample_rate": info.sample_rate, "source": pth.name,
        "index": None if index_out is None else index_out.name,
        "imported": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "consent_confirmed": consent,
    }  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ensure_encoders_onnx(models_dir, info.version)
    return out
