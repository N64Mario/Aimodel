"""Locked model files (encryption ready for Phase 8)."""

from __future__ import annotations

from pathlib import Path

import pytest

from common import protect as pr


def _keys(*keys: bytes) -> pr.KeyLookup:
    table = {pr.key_id(k): k for k in keys}
    return table.get


def test_lock_and_read_back_in_memory(tmp_path: Path) -> None:
    key = pr.new_key()
    voice = tmp_path / "aisha.onnx"
    voice.write_bytes(b"voice weights " * 1000)
    locked = pr.lock_file(voice, key, "voice", remove_original=True)
    assert not voice.exists() and pr.is_locked(locked)
    assert b"voice weights" not in locked.read_bytes()  # really scrambled on disk
    assert pr.read_model(locked, _keys(key), "voice") == b"voice weights " * 1000


def test_plain_files_still_load(tmp_path: Path) -> None:
    f = tmp_path / "plain.onnx"
    f.write_bytes(b"plain")
    assert pr.read_model(f, None, "voice") == b"plain"


@pytest.mark.parametrize("case", ["wrong key", "no key", "changed byte", "renamed", "other use"])
def test_every_kind_of_tampering_is_refused(tmp_path: Path, case: str) -> None:
    key = pr.new_key()
    f = tmp_path / "v.onnx"
    f.write_bytes(b"secret model")
    locked = pr.lock_file(f, key, "voice")
    keys, purpose = _keys(key), "voice"
    if case == "wrong key":
        other = pr.new_key()
        keys = lambda kid: other  # noqa: E731
    elif case == "no key":
        keys = _keys()
    elif case == "changed byte":
        b = bytearray(locked.read_bytes())
        b[-5] ^= 1
        locked.write_bytes(bytes(b))
    elif case == "renamed":
        locked = locked.rename(tmp_path / "w.onnx.locked")
    else:
        purpose = "character"
    with pytest.raises(pr.LockedFileError):
        pr.read_model(locked, keys, purpose)


def test_locked_file_without_protection_set_up_is_refused(tmp_path: Path) -> None:
    f = tmp_path / "v.onnx"
    f.write_bytes(b"x")
    with pytest.raises(pr.LockedFileError, match="not set up"):
        pr.read_model(pr.lock_file(f, pr.new_key(), "voice"), None, "voice")
