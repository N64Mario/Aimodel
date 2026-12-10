"""Loading old RVC / fairseq checkpoints safely.

``hubert_base.pt`` pickles fairseq and omegaconf objects next to its weights, so PyTorch's safe
``weights_only`` loader refuses it, and the normal loader would need fairseq installed. Here a
restricted unpickler builds real objects only for torch, numpy and plain Python containers;
anything else (fairseq config, dictionaries) becomes an inert placeholder that runs no code.
The file is also pinned by SHA-256 in ``engine/models.py``.
"""

from __future__ import annotations

import pickle
import types
from pathlib import Path
from typing import Any

import torch

_ALLOWED_ROOTS = ("torch", "collections", "numpy", "_codecs")
_ALLOWED_BUILTINS = {"dict", "list", "tuple", "set", "frozenset", "int", "float", "str", "bytes",
                     "bool", "complex", "slice", "bytearray"}  # fmt: skip


class _Placeholder:
    """Stands in for a class we refuse to import; keeps its pickled state as plain data."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args

    def __setstate__(self, state: Any) -> None:
        self.state = state


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        root = module.split(".")[0]
        if root in _ALLOWED_ROOTS:
            return super().find_class(module, name)
        if module == "builtins" and name in _ALLOWED_BUILTINS:
            return super().find_class(module, name)
        return _Placeholder


_pickle_module = types.ModuleType("aip_restricted_pickle")
_pickle_module.Unpickler = _RestrictedUnpickler  # type: ignore[attr-defined]
_pickle_module.load = pickle.load  # type: ignore[attr-defined]
_pickle_module.__dict__["loads"] = pickle.loads


def load_legacy_checkpoint(path: Path) -> dict[str, Any]:
    """Load a fairseq-era checkpoint without importing fairseq or running foreign code."""
    ck = torch.load(path, map_location="cpu", pickle_module=_pickle_module, weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"{path}: not a checkpoint dict")
    return ck


def load_weights(path: Path) -> dict[str, Any]:
    """Load a plain RVC voice file (``.pth``): weights + config only, safe loader."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict):
        raise ValueError(f"{path}: not an RVC voice file")
    return ck
