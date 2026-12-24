"""Setting up without a config file: from the API keys in the environment.

Which providers to use comes from the catalog and which keys are set. Which models to use
comes from asking each provider what it offers right now, so a retired or renamed model
does not need anyone to edit a file.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from . import heal
from .catalog import Catalog, CatalogEntry
from .config import DEFAULT_ALIAS, OLD_DEFAULT_ALIAS, Config, Limits, Provider, Target

ALIAS = DEFAULT_ALIAS
LIST_TIMEOUT_SECONDS = 8.0
LOCAL_TIMEOUT_SECONDS = 1.5
#: Coding agents send long prompts, so a model needs room for them.
MIN_CONTEXT_TOKENS = 64_000
#: The most models kept in reserve for one provider.
MAX_BENCH = 12
#: Models that are not for chat or code, or are too specialised to rely on.
_AVOID = re.compile(
    r"embed|tts|image|audio|speech|whisper|rerank|guard|safety|moderat|transcri|vision|live"
    r"|pii|reward|ocr|starcoder|detector|video|cosmos"
    r"|(^|[-_/.])vl([-_/.:]|$)"
)


@dataclass
class ModelInfo:
    id: str
    context: int | None = None
    tools: bool | None = None  # None: the provider does not say


def add_catalog_providers(config: Config, catalog: Catalog, env: Mapping[str, str]) -> None:
    """Add every catalog provider whose key is set, unless the config already names it."""
    for name, entry in sorted(catalog.providers.items(), key=lambda item: item[1].order):
        if name in config.providers:
            continue
        if entry.key_env and not env.get(entry.key_env):
            config.skipped[name] = [entry.key_env]
            continue
        config.providers[name] = Provider(
            base_url=entry.base_url,
            api_key_env=entry.key_env,
            timeout_seconds=entry.timeout_seconds,
            limits=entry.limits,
        )
        config.auto_providers.append(name)


def choose_models(entry: CatalogEntry, models: list[ModelInfo]) -> list[ModelInfo]:
    """The best few models on offer."""
    return rank_models(entry, models)[: entry.take]


def rank_models(entry: CatalogEntry, models: list[ModelInfo]) -> list[ModelInfo]:
    """Every suitable model on offer, best guess first.

    The catalog's names only decide what is tried first: when they go out of date, the other
    models are still here.
    """
    usable = [m for m in models if not m.id.startswith("~") and not _AVOID.search(m.id.lower())]
    if entry.free_only:
        usable = [
            m
            for m in usable
            if m.id.endswith(":free")
            and m.tools is not False
            and (m.context is None or m.context >= MIN_CONTEXT_TOKENS)
        ]
    by_pattern = [
        sorted((m for m in usable if pattern.lower() in m.id.lower()), key=lambda m: len(m.id))
        for pattern in entry.prefer
    ]
    ranked: list[ModelInfo] = []
    # One model per pattern first, so two picks are not two versions of the same model.
    for matches in by_pattern:
        ranked += [m for m in matches[:1] if m not in ranked]
    for matches in by_pattern:
        ranked += [m for m in matches if m not in ranked]
    others = [
        m
        for m in usable
        if m not in ranked
        and m.tools is not False
        and (m.context is None or m.context >= MIN_CONTEXT_TOKENS)
    ]
    return ranked + sorted(others, key=lambda m: (-(m.context or 0), m.id))


def parse_models(payload: Any) -> list[ModelInfo]:
    models = []
    for item in (payload.get("data") if isinstance(payload, dict) else None) or []:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        context = item.get("context_length")
        params = item.get("supported_parameters")
        models.append(
            ModelInfo(
                id=item["id"].removeprefix("models/"),  # Gemini lists "models/<name>"
                context=context if isinstance(context, int) else None,
                tools=("tools" in params) if isinstance(params, list) else None,
            )
        )
    return models


@dataclass
class Listing:
    name: str
    models: list[ModelInfo] | None  # None: could not be read
    note: str = ""
    #: If the list could not be read, is it fair to guess the provider's usual model?
    may_guess: bool = False


async def _models_of(client: httpx.AsyncClient, name: str, entry: CatalogEntry) -> Listing:
    try:
        response = await client.get("/models")
    except httpx.HTTPError:
        note = "" if entry.local else f"{name}: could not reach it to list models."
        return Listing(name, None, note, may_guess=not entry.local)
    if response.status_code in (400, 401, 403):  # some providers answer 400 to a bad key
        return Listing(name, None, f"{name}: the key was refused. Check {entry.key_env}.")
    if not response.is_success:
        note = f"{name}: could not list models (HTTP {response.status_code})."
        return Listing(name, None, note, may_guess=response.status_code >= 500)
    try:
        return Listing(name, parse_models(response.json()))
    except ValueError:
        return Listing(name, None, f"{name}: its model list was not readable.", may_guess=True)


async def discover(config: Config, catalog: Catalog, env: Mapping[str, str]) -> None:
    """Fill in the ``coding`` alias with what the providers offer right now."""
    names = list(config.auto_providers)
    clients = {}
    for name in names:
        provider, entry = config.providers[name], catalog.providers[name]
        key = provider.api_key(env)
        clients[name] = httpx.AsyncClient(
            base_url=provider.base_url,
            headers={"authorization": f"Bearer {key}"} if key else {},
            timeout=LOCAL_TIMEOUT_SECONDS if entry.local else LIST_TIMEOUT_SECONDS,
        )
    try:
        results = await asyncio.gather(
            *(_models_of(clients[n], n, catalog.providers[n]) for n in names)
        )
    finally:
        await asyncio.gather(*(c.aclose() for c in clients.values()))

    targets: list[Target] = []
    health = heal.Health()
    for listing in results:
        name, entry = listing.name, catalog.providers[listing.name]
        if listing.note:
            config.notes.append(listing.note)
        if listing.models is not None:
            picked = rank_models(entry, listing.models)[:MAX_BENCH]
            if not picked:
                config.notes.append(
                    f"{name}: none of the models it offers look right for coding. "
                    "Run: llm-relay-kit update"
                )
        elif listing.may_guess:
            picked = [ModelInfo(id=m) for m in entry.fallback]  # its usual model, unconfirmed
        else:
            picked = []
        if not picked:
            del config.providers[name]
            continue
        bench = [
            Target(
                provider=name,
                model=model.id,
                limits=Limits(max_request_tokens=int(model.context * 0.9))
                if model.context
                else None,
            )
            for model in picked
        ]
        if entry.local:  # testing a local model would load it into memory
            targets += bench[: entry.take]
        else:
            if listing.models is None:  # the catalog's own suggestion is trusted as it is
                named = len(bench)
            else:  # rank_models puts these first
                named = sum(any(p.lower() in t.model.lower() for p in entry.prefer) for t in bench)
            config._bench[name] = (entry.take, bench, named)
    config.auto_providers[:] = [n for n in config.auto_providers if n in config.providers]
    own_list = ALIAS in config.models or OLD_DEFAULT_ALIAS in config.models
    if not own_list and config._bench:
        config.models[ALIAS] = targets  # the local ones: assemble puts the tested ones first
        config._managed = True
        heal.assemble(config, health)
        if not config.models[ALIAS]:
            del config.models[ALIAS]
    if ALIAS not in config.models:
        if OLD_DEFAULT_ALIAS in config.models:  # their own choice, from before the rename
            config.models[ALIAS] = list(config.models[OLD_DEFAULT_ALIAS])
        elif targets:
            config.models[ALIAS] = targets
            config._managed = True
