"""Locked model files (Phase 7 code, switched on with licences in Phase 8; docs/PLAN.md §2).

Trained voices and characters can be stored encrypted (AES-256-GCM) and are only ever
decrypted into memory, never written back to disk in the clear. In Phase 8 the key comes from
the licence server after a licence check; until then nothing in the app encrypts by default
(``protection.enabled`` is off), so this module is ready and tested but not in use.

File format (little to parse, easy to version):

    b"AIPLOCK1" | key id (16 bytes) | nonce (12 bytes) | ciphertext + 16-byte GCM tag

The file's purpose and name are bound in as associated data, so a locked voice can't be
renamed into a character, and any change to the bytes is detected.

Honest limit: no protection running on the customer's own PC is unbreakable. This raises the
cost of copying; it does not make copying impossible.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

MAGIC = b"AIPLOCK1"
SUFFIX = ".locked"
KEY_BYTES = 32
_NONCE = 12
_KID = 16
_HEADER = len(MAGIC) + _KID + _NONCE

KeyLookup = Callable[[bytes], bytes | None]
"""key id -> 32-byte key, or None if this PC doesn't have it (e.g. licence not active)."""


class LockedFileError(ValueError):
    """The file is damaged, was changed, or the key is wrong or missing."""


def new_key() -> bytes:
    return os.urandom(KEY_BYTES)


def key_id(key: bytes) -> bytes:
    """Public name of a key (safe to store next to the file; reveals nothing about the key)."""
    return hashlib.sha256(b"aip-key-id" + key).digest()[:_KID]


def _aad(purpose: str, name: str) -> bytes:
    return f"{purpose}\0{name}".encode()


def lock_bytes(data: bytes, key: bytes, purpose: str, name: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if len(key) != KEY_BYTES:
        raise ValueError("key must be 32 bytes")
    nonce = os.urandom(_NONCE)
    return MAGIC + key_id(key) + nonce + AESGCM(key).encrypt(nonce, data, _aad(purpose, name))


def unlock_bytes(blob: bytes, keys: KeyLookup, purpose: str, name: str) -> bytes:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if len(blob) < _HEADER + 16 or not blob.startswith(MAGIC):
        raise LockedFileError("not a locked file")
    kid = blob[len(MAGIC) : len(MAGIC) + _KID]
    nonce = blob[len(MAGIC) + _KID : _HEADER]
    key = keys(kid)
    if key is None:
        raise LockedFileError("this PC has no key for the file (is the licence active?)")
    try:
        return AESGCM(key).decrypt(nonce, blob[_HEADER:], _aad(purpose, name))
    except InvalidTag:
        raise LockedFileError("the file was changed or damaged, or the key is wrong") from None


def is_locked(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def lock_file(src: Path, key: bytes, purpose: str, *, remove_original: bool = False) -> Path:
    """Write ``src`` + ``.locked``; the associated name is the original file name."""
    dst = src.with_name(src.name + SUFFIX)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(lock_bytes(src.read_bytes(), key, purpose, src.name))
    tmp.replace(dst)
    if remove_original:
        src.unlink()
    return dst


def read_model(path: Path, keys: KeyLookup | None, purpose: str) -> bytes:
    """Bytes of a model file, locked or not (locked ones are decrypted in memory only)."""
    blob = path.read_bytes()
    if not blob.startswith(MAGIC):
        return blob
    if keys is None:
        raise LockedFileError("this file is locked and protection is not set up on this PC")
    name = path.name[: -len(SUFFIX)] if path.name.endswith(SUFFIX) else path.name
    return unlock_bytes(blob, keys, purpose, name)
