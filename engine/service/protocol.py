"""Messages between the GUI and the engine processes (plain dicts, so they pickle cheaply).

Commands (GUI -> engine) have a ``cmd`` key, events (engine -> GUI) an ``evt`` key.
"""

from __future__ import annotations

from typing import Any, Literal

State = Literal["stopped", "starting", "running", "stopping", "error"]
Msg = dict[str, Any]

# commands
START = "start"
"""``{"cmd": "start", "settings": Settings.model_dump(mode="json")}``"""
STOP = "stop"
UPDATE = "update"
"""Live change without a restart, e.g. ``{"cmd": "update", "voice": {"pitch_shift": 4}}``."""
RECALIBRATE = "recalibrate"
SHUTDOWN = "shutdown"
PING = "ping"

# events
EVT_STATE = "state"
"""``{"evt": "state", "state": State, "detail": str}``"""
EVT_STATS = "stats"
EVT_LEVEL = "level"
"""``{"evt": "level", "db": float, "gate_open": bool}`` (mic meter, ~15 per second)."""
EVT_ERROR = "error"
"""``{"evt": "error", "message": plain words for the user, "detail": traceback}``"""
EVT_NOTICE = "notice"
"""``{"evt": "notice", "level": "info" | "warning", "message": str}`` (status bar)."""
EVT_PONG = "pong"


def cmd(name: str, **fields: Any) -> Msg:
    return {"cmd": name, **fields}


def evt(name: str, **fields: Any) -> Msg:
    return {"evt": name, **fields}


def state(s: State, detail: str = "") -> Msg:
    return evt(EVT_STATE, state=s, detail=detail)
