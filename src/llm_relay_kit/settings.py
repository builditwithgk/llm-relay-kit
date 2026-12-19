"""API keys saved from the dashboard, so nobody has to set environment variables.

The keys live in one file in llm-relay-kit's own folder (``~/.llm-relay-kit/keys.json``),
readable only by you where the system allows it. A key set in the environment always wins:
it is never replaced from here, and the dashboard says where each key comes from.

A key is saved only under the variable name the catalog gives, or, for a provider the user
added, under one built from its name (see ``custom``). The dashboard never sends a variable
name, so it cannot be used to set anything else.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import MutableMapping
from pathlib import Path

from . import catalog

FILE_NAME = "keys.json"
PREFERENCES_NAME = "preferences.json"
PORT_ENV = "LLM_RELAY_KIT_PORT"
DEFAULT_PORT = 4141
#: Below 1024 a port needs administrator rights on most systems.
MIN_PORT = 1024
MAX_PORT = 65535
MIN_KEY_LENGTH = 8
MAX_KEY_LENGTH = 512
#: Letters, digits and the punctuation API keys use. No spaces or line breaks, so a pasted
#: key can never add a header to a request.
_KEY_PATTERN = re.compile(r"[A-Za-z0-9_\-.:~+/=]+")

#: Variables this process filled in from the file (and so may change or remove again).
_injected: set[str] = set()


class InvalidKey(ValueError):
    """The key cannot be saved. The message is safe to show to the user."""


class InvalidPort(ValueError):
    """Not a usable port. The message is safe to show to the user."""


def path() -> Path:
    return catalog.home() / FILE_NAME


def _read() -> dict[str, str]:
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str) and v}


def _write(keys: dict[str, str]) -> None:
    _write_json(path(), keys)


def _write_json(target: Path, data: dict) -> None:
    """Replace a file in one step, so a crash never leaves half of it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=".settings-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
        try:
            os.chmod(name, 0o600)  # a no-op on Windows, where your user folder is private
        except OSError:
            pass
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def check_key(value: object) -> str:
    """The key, cleaned up, or InvalidKey saying what is wrong with it."""
    if not isinstance(value, str):
        raise InvalidKey("The key must be text.")
    value = value.strip()
    if len(value) < MIN_KEY_LENGTH:
        raise InvalidKey("That looks too short to be an API key.")
    if len(value) > MAX_KEY_LENGTH:
        raise InvalidKey("That is too long to be an API key.")
    if not _KEY_PATTERN.fullmatch(value):
        raise InvalidKey("An API key has no spaces and only letters, digits and - _ . : ~ + / =")
    return value


def apply(environ: MutableMapping[str, str] | None = None) -> None:
    """Make the saved keys visible to this process, without overriding the environment."""
    environ = os.environ if environ is None else environ
    for name, value in _read().items():
        if not environ.get(name) or name in _injected:
            environ[name] = value
            _injected.add(name)


def save(name: str, value: str, environ: MutableMapping[str, str] | None = None) -> None:
    environ = os.environ if environ is None else environ
    keys = _read()
    keys[name] = value
    _write(keys)
    environ[name] = value
    _injected.add(name)


def remove(name: str, environ: MutableMapping[str, str] | None = None) -> None:
    environ = os.environ if environ is None else environ
    keys = _read()
    if keys.pop(name, None) is not None:
        _write(keys)
    if name in _injected:
        environ.pop(name, None)
        _injected.discard(name)


def source(name: str, environ: MutableMapping[str, str] | None = None) -> str | None:
    """Where a key comes from: "saved" (this file), "environment", or None if it is not set."""
    environ = os.environ if environ is None else environ
    if not environ.get(name):
        return None
    return "saved" if name in _injected and name in _read() else "environment"


def kept(name: str, environ: MutableMapping[str, str] | None = None) -> bool:
    """True if the key in use is also in the file, so it will still be there next time."""
    environ = os.environ if environ is None else environ
    return bool(environ.get(name)) and _read().get(name) == environ[name]


def hint(name: str, environ: MutableMapping[str, str] | None = None) -> str | None:
    """The end of a key, enough to recognise it by. Never more."""
    environ = os.environ if environ is None else environ
    value = environ.get(name)
    if not value:
        return None
    return f"…{value[-4:]}" if len(value) >= 16 else "…"


# ------------------------------------------------------------------------------- port


def preferences_path() -> Path:
    return catalog.home() / PREFERENCES_NAME


def _preferences() -> dict:
    try:
        data = json.loads(preferences_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def check_port(value: object) -> int:
    """The port as a number, or InvalidPort saying what a port is."""
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int) or not MIN_PORT <= value <= MAX_PORT:
        raise InvalidPort(f"A port is a whole number from {MIN_PORT} to {MAX_PORT}.")
    return value


def saved_port() -> int | None:
    """The port chosen on the dashboard, if there is one."""
    try:
        return check_port(_preferences().get("port"))
    except InvalidPort:
        return None


def save_port(port: int | None) -> None:
    """Remember the port for next time. ``None`` goes back to the default."""
    preferences = _preferences()
    if port is None:
        preferences.pop("port", None)
    else:
        preferences["port"] = check_port(port)
    _write_json(preferences_path(), preferences)


def choose_port(flag: int | None = None, environ: MutableMapping[str, str] | None = None) -> int:
    """The port to listen on: the --port flag, else the environment, else the saved one."""
    if flag is not None:
        return flag
    environ = os.environ if environ is None else environ
    if environ.get(PORT_ENV):
        try:
            return check_port(environ[PORT_ENV])
        except InvalidPort:
            raise InvalidPort(
                f"{PORT_ENV} must be a whole number from {MIN_PORT} to {MAX_PORT}."
            ) from None
    return saved_port() or DEFAULT_PORT
