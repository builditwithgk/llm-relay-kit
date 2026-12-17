"""What llm-relay-kit knows about free providers, kept apart from the code.

Free tiers change every few weeks. The list of providers, their usual limits and the kind
of model worth asking for lives in ``catalog.json``. A copy ships with the package, and a
newer copy is fetched from the project's repository when one exists, so users get fixes
without upgrading. If the fetch fails for any reason, the copy on disk is used.
"""

from __future__ import annotations

import json
import os
from importlib import resources
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import Limits

CATALOG_URL = (
    "https://raw.githubusercontent.com/builditwithgk/llm-relay-kit/main/"
    "src/llm_relay_kit/catalog.json"
)
HOME_ENV = "LLM_RELAY_KIT_HOME"
URL_ENV = "LLM_RELAY_KIT_CATALOG_URL"
NO_UPDATE_ENV = "LLM_RELAY_KIT_NO_UPDATE"
CACHE_NAME = "catalog.json"
REFRESH_TIMEOUT_SECONDS = 3.0
MAX_CATALOG_BYTES = 256 * 1024


class CatalogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order: int = 50
    base_url: str
    key_env: str | None = None
    signup: str = ""
    #: A local server: used only if it answers, and never reported as missing a key.
    local: bool = False
    #: Only free models (OpenRouter lists paid ones too).
    free_only: bool = False
    limits: Limits | None = None
    timeout_seconds: float = Field(default=60, gt=0)
    #: Parts of model names worth asking for, best first.
    prefer: list[str] = []
    #: Used when the provider's model list cannot be read.
    fallback: list[str] = []
    #: How many models to use from this provider.
    take: int = Field(default=1, ge=1)


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    providers: dict[str, CatalogEntry]


def home() -> Path:
    """Where llm-relay-kit keeps its own files when no config file says otherwise."""
    return Path(os.environ.get(HOME_ENV) or Path.home() / ".llm-relay-kit")


def builtin() -> Catalog:
    text = resources.files("llm_relay_kit").joinpath("catalog.json").read_text(encoding="utf-8")
    return Catalog.model_validate_json(text)


def _read(path: Path) -> Catalog | None:
    try:
        return Catalog.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None


def load(directory: Path | None = None) -> Catalog:
    """The newest catalog available: the one in the package, or a newer one fetched earlier."""
    packaged = builtin()
    cached = _read((directory or home()) / CACHE_NAME)
    return cached if cached and cached.version > packaged.version else packaged


def refresh(directory: Path | None = None, url: str | None = None) -> str | None:
    """Fetch a newer catalog if there is one. Returns its version, or None. Never raises."""
    if os.environ.get(NO_UPDATE_ENV):
        return None
    directory = directory or home()
    try:
        response = httpx.get(
            url or os.environ.get(URL_ENV) or CATALOG_URL,
            timeout=REFRESH_TIMEOUT_SECONDS,
            follow_redirects=True,
        )
        response.raise_for_status()
        if len(response.content) > MAX_CATALOG_BYTES:
            return None
        fetched = Catalog.model_validate(json.loads(response.content))
        if fetched.version <= load(directory).version:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        (directory / CACHE_NAME).write_text(response.text, encoding="utf-8")
        return fetched.version
    except (httpx.HTTPError, OSError, ValueError):
        return None
