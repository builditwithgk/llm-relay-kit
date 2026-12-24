"""Loading and validating llm-relay-kit.yaml."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

DEFAULT_CONFIG_NAME = "llm-relay-kit.yaml"
DEFAULT_DATABASE_NAME = "llm-relay-kit.db"

#: The model name the automatic setup offers, and what to type as the API key. The key is
#: never checked: it only has to be something, because every agent insists on one.
DEFAULT_ALIAS = "coding-with-llm-relay-kit"
PLACEHOLDER_API_KEY = "api-key-llm-relay-kit"
#: What the automatic model was called before, so agents set up back then keep working.
OLD_DEFAULT_ALIAS = "coding"

#: Special ``base_url`` that points at the fake provider built into the gateway.
DEMO_BASE_URL = "demo"


class ConfigError(Exception):
    """A problem with the config file, worded for the person who has to fix it."""


class Limits(BaseModel):
    """A provider's quota. Leave out whatever doesn't apply."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requests_per_minute: int | None = Field(default=None, gt=0)
    requests_per_day: int | None = Field(default=None, gt=0)
    tokens_per_minute: int | None = Field(default=None, gt=0)
    tokens_per_day: int | None = Field(default=None, gt=0)
    #: Largest request (prompt, in tokens) worth sending to this provider or model.
    max_request_tokens: int | None = Field(default=None, gt=0)


class Provider(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    api_key_env: str | None = None
    #: Extra headers, as header name -> environment variable holding the value.
    headers_env: dict[str, str] = {}
    #: Leave this provider out, instead of refusing to start, if its variables are not set.
    skip_if_no_key: bool = False
    timeout_seconds: float = Field(default=60, gt=0)
    limits: Limits | None = None

    def required_env(self) -> list[str]:
        names = [self.api_key_env] if self.api_key_env else []
        return names + list(self.headers_env.values())

    @field_validator("base_url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        if value != DEMO_BASE_URL and not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://, or be 'demo'")
        return value.rstrip("/")

    def api_key(self, env: Mapping[str, str] = os.environ) -> str | None:
        return env.get(self.api_key_env) if self.api_key_env else None


class Target(BaseModel):
    """One place a request can be sent: a configured provider and a model on it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str
    limits: Limits | None = Field(default=None, repr=False)

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


class Price(BaseModel):
    """USD per million tokens."""

    model_config = ConfigDict(extra="forbid")

    input: float = Field(ge=0)
    output: float = Field(ge=0)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: dict[str, Provider] = {}
    #: Work out providers and models from the API keys that are set. See auto.py.
    auto: bool = False
    models: dict[str, list[Target]] = {}
    prices: dict[str, Price] = {}
    cooldown_seconds: float = Field(default=30, ge=0)
    #: The most output a client may ask for. Agents ask for more than free models allow.
    max_output_tokens: int = Field(default=16384, gt=0)
    #: How long a conversation stays on the model that is answering it. 0 turns this off.
    sticky_minutes: float = Field(default=30, ge=0)
    database: str = DEFAULT_DATABASE_NAME
    #: Providers left out because their keys are not set. Filled in by load_config.
    skipped: dict[str, list[str]] = Field(default={}, exclude=True)
    #: Providers that were added automatically, and things the user should be told about.
    auto_providers: list[str] = Field(default=[], exclude=True)
    notes: list[str] = Field(default=[], exclude=True)
    #: Every suitable model each provider offers, and how many to use. See heal.py.
    _bench: dict[str, tuple[int, list[Target], int]] = PrivateAttr(default_factory=dict)
    #: True when the automatic model's list was made here, so it may be rebuilt.
    _managed: bool = PrivateAttr(default=False)

    @model_validator(mode="before")
    @classmethod
    def _single_provider_shorthand(cls, data: Any) -> Any:
        if isinstance(data, dict) and "provider" in data and "providers" not in data:
            data = dict(data)
            data["providers"] = {"default": data.pop("provider")}
        return data

    @model_validator(mode="after")
    def _check_references(self) -> Config:
        if not self.providers and not self.auto:
            raise ValueError("providers: list at least one provider, or set auto: true")
        for name in self.providers:
            if not name or "/" in name:
                raise ValueError(f"provider name {name!r} must be non-empty and contain no '/'")
        for alias, targets in self.models.items():
            if not targets:
                raise ValueError(f"model alias {alias!r} needs at least one target")
            for target in targets:
                if target.provider not in self.providers and not self.auto:
                    raise ValueError(
                        f"model alias {alias!r} uses provider {target.provider!r}, "
                        "which is not listed under providers"
                    )
        seen: dict[str, Limits] = {}
        for targets in self.models.values():
            for target in targets:
                if target.limits and seen.setdefault(str(target), target.limits) != target.limits:
                    raise ValueError(f"{target} is given different limits in different aliases")
        return self

    def target_limits(self) -> dict[Target, Limits]:
        """Limits per provider/model, gathered from every alias that sets them."""
        found: dict[Target, Limits] = {}
        benches = [bench for _, bench, _ in self._bench.values()]
        for targets in [*benches, *self.models.values()]:
            for target in targets:
                if target.limits:
                    found[Target(provider=target.provider, model=target.model)] = target.limits
        return found

    def resolve(self, model: str) -> list[Target] | None:
        """The targets to try for the model name a client sent, or None if unknown."""
        if model in self.models:
            return list(self.models[model])
        if model == OLD_DEFAULT_ALIAS and DEFAULT_ALIAS in self.models:
            return list(self.models[DEFAULT_ALIAS])
        provider, slash, rest = model.partition("/")
        if slash and rest and provider in self.providers:
            return [Target(provider=provider, model=rest)]
        if len(self.providers) == 1:
            return [Target(provider=next(iter(self.providers)), model=model)]
        return None


def load_config(path: Path, env: Mapping[str, str] = os.environ) -> Config:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"{path} not found. Create one with: llm-relay-kit init") from None

    try:
        config = Config.model_validate(yaml.safe_load(text) or {})
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML:\n{exc}") from None
    except ValidationError as exc:
        problems = "\n".join(
            f"  {'.'.join(map(str, e['loc'])) or '(top level)'}: {e['msg']}" for e in exc.errors()
        )
        raise ConfigError(f"{path} has problems:\n{problems}") from None

    missing = {
        name: [v for v in provider.required_env() if not env.get(v)]
        for name, provider in config.providers.items()
    }
    for name, variables in missing.items():
        if not variables:
            continue
        if not config.providers[name].skip_if_no_key:
            raise ConfigError(
                f"{path} reads a provider key from the environment variable {variables[0]}, "
                "but it is not set."
            )
        del config.providers[name]
        config.skipped[name] = variables
    if config.auto:
        from . import auto, catalog  # imported here: both modules import this one

        auto.add_catalog_providers(config, catalog.load(), env)
    if not config.providers:
        wanted = ", ".join(v for variables in config.skipped.values() for v in variables)
        raise ConfigError(f"No provider in {path} has its key set. Set at least one of: {wanted}")
    for alias, targets in list(config.models.items()):
        usable = [t for t in targets if t.provider in config.providers]
        if usable:
            config.models[alias] = usable
        else:
            del config.models[alias]

    database = Path(config.database)
    if not database.is_absolute():
        config.database = str(path.resolve().parent / database)
    return config
