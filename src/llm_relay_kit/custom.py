"""Providers the user added on the dashboard.

Any service that speaks the OpenAI format can be added: its name, address and model names
are kept in ``providers.json`` in llm-relay-kit's own folder, and its key (if it has one)
with the other keys. They are tried after the built-in free providers, so adding one never
changes what already works.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from . import catalog, settings
from .config import DEFAULT_ALIAS, Config, Provider, Target

FILE_NAME = "providers.json"
MAX_PROVIDERS = 10
MAX_MODELS = 20
MAX_LISTED_MODELS = 500
LIST_TIMEOUT_SECONDS = 15
#: Only these may be reached without encryption: the traffic never leaves this computer.
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{1,29}")
_MODEL_PATTERN = re.compile(r"[A-Za-z0-9_\-.:/@+]{1,200}")


class Invalid(ValueError):
    """What was typed cannot be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class Custom:
    name: str
    base_url: str
    models: tuple[str, ...]

    @property
    def key_env(self) -> str:
        """The name its key is kept under. Only this module decides it."""
        return f"LLM_RELAY_KIT_CUSTOM_{self.name.upper().replace('-', '_')}_API_KEY"


def path() -> Path:
    return catalog.home() / FILE_NAME


# ------------------------------------------------------------------------- what is allowed


def check_name(value: object) -> str:
    if not isinstance(value, str) or not _NAME_PATTERN.fullmatch(value.strip().lower()):
        raise Invalid("A name is 2 to 30 letters, digits or hyphens, for example: cerebras")
    return value.strip().lower()


def check_url(value: object, *, gateway_port: int | None = None) -> str:
    """An address that is safe to send a key and prompts to."""
    if not isinstance(value, str):
        raise Invalid("Enter the provider's API address.")
    value = value.strip().rstrip("/")
    if not value or len(value) > 300 or any(c.isspace() or not c.isprintable() for c in value):
        raise Invalid("Enter the provider's API address, without spaces.")
    try:
        parts = urlsplit(value)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise Invalid("That is not a valid web address.") from None
    local = host in LOCAL_HOSTS
    if not host or parts.scheme not in ("https", "http") or (parts.scheme == "http" and not local):
        raise Invalid("The address must start with https:// (http:// only for your own computer).")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise Invalid("The address must not contain a user name, password, ? or #.")
    if local and port is not None and port == gateway_port:
        raise Invalid("That is this gateway's own address.")
    return value


def check_models(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, list):
        raise Invalid("Give at least one model name.")
    names = [m.strip() for m in value if isinstance(m, str) and m.strip()]
    names = list(dict.fromkeys(names))
    if not names:
        raise Invalid("Give at least one model name.")
    if len(names) > MAX_MODELS:
        raise Invalid(f"Pick at most {MAX_MODELS} models.")
    if not all(_MODEL_PATTERN.fullmatch(m) for m in names):
        raise Invalid("A model name has no spaces or unusual characters.")
    return tuple(names)


# ------------------------------------------------------------------------------- the file


def load() -> dict[str, Custom]:
    """The saved providers. An entry that no longer passes the checks is left out."""
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    found = {}
    for name, entry in data.items():
        try:
            if check_name(name) != name or not isinstance(entry, dict):
                continue
            found[name] = Custom(
                name, check_url(entry.get("base_url")), check_models(entry.get("models"))
            )
        except Invalid:
            continue
    return found


def _write(providers: Mapping[str, Custom]) -> None:
    data = {p.name: {"base_url": p.base_url, "models": list(p.models)} for p in providers.values()}
    settings._write_json(path(), data)


def save(provider: Custom, key: str | None) -> None:
    providers = load()
    if provider.name not in providers and len(providers) >= MAX_PROVIDERS:
        raise Invalid(f"You can add at most {MAX_PROVIDERS} providers.")
    if key:
        settings.save(provider.key_env, key)
    providers[provider.name] = provider
    _write(providers)


def remove(name: str) -> bool:
    """Forget a provider and its key. False if there was none by that name."""
    providers = load()
    gone = providers.pop(name, None)
    if gone is None:
        return False
    _write(providers)
    settings.remove(gone.key_env)
    return True


# ------------------------------------------------------------------------------ using them


def add_providers(config: Config, env: Mapping[str, str]) -> None:
    """Add the saved providers to the config. A name the config already has wins."""
    for name, custom in load().items():
        if name not in config.providers:
            config.providers[name] = Provider(
                base_url=custom.base_url,
                api_key_env=custom.key_env if env.get(custom.key_env) else None,
            )


def add_targets(config: Config) -> None:
    """Put their models at the end of the automatic order."""
    extra = [
        Target(provider=name, model=model)
        for name, custom in load().items()
        if name in config.providers and config.providers[name].base_url == custom.base_url
        for model in custom.models
    ]
    if extra:
        existing = config.models.get(DEFAULT_ALIAS, [])
        config.models[DEFAULT_ALIAS] = existing + [t for t in extra if t not in existing]


async def list_models(base_url: str, key: str | None) -> list[str]:
    """Ask the address which models it offers. Invalid says why it could not."""
    headers = {"authorization": f"Bearer {key}"} if key else {}
    try:
        # Redirects are not followed: the key must only go to the address that was typed.
        async with httpx.AsyncClient(timeout=LIST_TIMEOUT_SECONDS) as client:
            response = await client.get(f"{base_url}/models", headers=headers)
    except (httpx.HTTPError, httpx.InvalidURL):
        raise Invalid("Could not reach that address.") from None
    if response.status_code in (401, 403):
        raise Invalid("The key was refused.")
    if response.status_code == 404:
        raise Invalid("No model list at that address. It usually ends in /v1.")
    if 300 <= response.status_code < 400:
        raise Invalid("That address redirects somewhere else. Enter the final address.")
    if response.status_code != 200:
        raise Invalid(f"The address answered with error {response.status_code}.")
    try:
        body = response.json()
        items = body["data"] if isinstance(body, dict) else body
        ids = [item["id"] for item in items]
    except (ValueError, KeyError, TypeError):
        raise Invalid("It did not answer like an OpenAI-compatible API.") from None
    ids = [i for i in ids if isinstance(i, str) and _MODEL_PATTERN.fullmatch(i)]
    if not ids:
        raise Invalid("It lists no models. Type the model names yourself.")
    return sorted(set(ids))[:MAX_LISTED_MODELS]
