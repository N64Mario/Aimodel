"""The Runpod API key in the Windows credential store (never in files or logs)."""

from __future__ import annotations

import contextlib
import logging

log = logging.getLogger(__name__)

SERVICE = "AI Presenter"
RUNPOD = "runpod_api_key"


def get_runpod_key() -> str | None:
    import keyring

    try:
        return keyring.get_password(SERVICE, RUNPOD)
    except Exception:  # no keychain backend: behave as "not set"
        log.exception("reading the keychain failed")
        return None


def set_runpod_key(key: str) -> None:
    import keyring

    key = key.strip()
    if not key:
        raise ValueError("The key is empty.")
    keyring.set_password(SERVICE, RUNPOD, key)


def delete_runpod_key() -> None:
    import keyring
    from keyring.errors import PasswordDeleteError

    with contextlib.suppress(PasswordDeleteError):
        keyring.delete_password(SERVICE, RUNPOD)


def masked(key: str | None) -> str:
    """For showing that a key is saved, e.g. "rpa_…3F9Q" (never the whole key)."""
    if not key:
        return "not set"
    return f"{key[:4]}…{key[-4:]}" if len(key) > 12 else "saved"
