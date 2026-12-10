"""The app's settings: shipped defaults + what the user changed, saved as a small YAML diff.

Only values that differ from the shipped defaults go into ``<data dir>/config.yaml``, so a newer
app version can change a default without an old saved copy hiding it. No secrets here: keys go
to the OS keychain (``keyring``), never into this file.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from common.config import Settings, deep_merge, load_settings, read_yaml

log = logging.getLogger(__name__)


def diff(current: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """The parts of ``current`` that differ from ``base`` (nested dicts compared per key)."""
    out: dict[str, Any] = {}
    for k, v in current.items():
        b = base.get(k)
        if isinstance(v, dict) and isinstance(b, dict):
            sub = diff(v, b)
            if sub:
                out[k] = sub
        elif v != b:
            out[k] = v
    return out


class SettingsStore:
    """Holds the live ``Settings`` and writes the user's changes to ``user_file``."""

    def __init__(self, base_files: Iterable[Path], user_file: Path) -> None:
        self.base_files = [Path(f) for f in base_files]
        self.user_file = user_file
        self.base = load_settings(self.base_files)
        self.problem: str | None = None
        """Set when the saved file was unreadable and the defaults were used instead."""
        user: dict[str, Any] = {}
        if user_file.exists():
            try:
                user = read_yaml(user_file)
                self.settings = Settings(**deep_merge(self.base.model_dump(mode="json"), user))
            except (ValidationError, ValueError, yaml.YAMLError) as e:
                self.problem = f"Saved settings could not be read and were reset ({e})"
                log.warning(self.problem)
                broken = user_file.with_suffix(".broken.yaml")
                os.replace(user_file, broken)
                self.settings = self.base.model_copy(deep=True)
        else:
            self.settings = self.base.model_copy(deep=True)

    @classmethod
    def default(cls) -> SettingsStore:
        from common.config import default_config_files

        files = default_config_files()
        user = files[-1]  # <data dir>/config.yaml
        return cls(files[:-1], user)

    def get(self, path: str) -> Any:
        obj: Any = self.settings
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj

    def set(self, path: str, value: Any) -> None:
        """``set("audio.pitch_shift", 4)``; raises ``ValueError`` with a readable message."""
        self.update({path: value})

    def update(self, values: dict[str, Any]) -> None:
        """Set several values, checked together (so linked fields can change at once).

        All or nothing: on a bad value nothing changes and ``ValueError`` says what is wrong.
        """
        data = self.settings.model_dump(mode="json")
        for path, value in values.items():
            *parents, last = path.split(".")
            node = data
            for part in parents:
                if not isinstance(node.get(part), dict):
                    raise ValueError(f"{path}: unknown setting")
                node = node[part]
            if last not in node:
                raise ValueError(f"{path}: unknown setting")
            node[last] = str(value) if isinstance(value, Path) else value
        try:
            self.settings = Settings(**data)
        except ValidationError as e:
            errs = e.errors()
            loc = errs[0]["loc"] if errs else ()
            where = ".".join(str(x) for x in loc) or next(iter(values))
            msg = (errs[0]["msg"] if errs else str(e)).removeprefix("Value error, ")
            raise ValueError(f"{where}: {msg}") from None

    def changes(self) -> dict[str, Any]:
        return diff(self.settings.model_dump(mode="json"), self.base.model_dump(mode="json"))

    def save(self) -> None:
        self.user_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.user_file.with_suffix(".tmp")
        text = "# AI Presenter: your changes to the default settings (written by the app)\n"
        text += yaml.safe_dump(self.changes(), sort_keys=True, allow_unicode=True)
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.user_file)  # never a half-written file

    def snapshot(self) -> dict[str, Any]:
        """Everything an engine process needs, as plain data."""
        return self.settings.model_dump(mode="json")
