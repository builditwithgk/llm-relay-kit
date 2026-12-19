"""The dashboard: usage numbers, and a place to add API keys.

Everything here answers to this computer only (the gateway refuses other host names). The
pages that change something also refuse requests that do not come from the dashboard
itself, so a web page you happen to visit cannot change your keys.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from importlib import resources
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from sqlalchemy import Engine

from . import catalog, custom, settings, stats
from .config import Config, Target
from .router import Cooldowns

log = logging.getLogger("llm_relay_kit")

NO_STORE = {"cache-control": "no-store"}
#: The page loads nothing from anywhere else, and may talk only to the gateway itself.
PAGE_HEADERS = {
    **NO_STORE,
    "content-security-policy": (
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}


def _json(data: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status, NO_STORE)


def _problem(status: int, message: str) -> JSONResponse:
    return _json({"error": message}, status)


def add_routes(
    app: FastAPI,
    *,
    config: Callable[[], Config],
    cooldowns: Cooldowns,
    port: int,
    reload: Callable[[], Config] | None,
    apply: Callable[[Config], Awaitable[None]],
) -> None:
    lock = asyncio.Lock()
    origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    def own_request(request: Request) -> bool:
        """True unless a browser says this request came from another web page."""
        if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
            return False
        return request.headers.get("origin", next(iter(origins))) in origins

    async def changes(
        request: Request, *, needs_reload: bool = True
    ) -> tuple[dict[str, Any] | None, Response | None]:
        """The JSON body of a request that changes something, or the reason it is refused."""
        if needs_reload and reload is None:
            return None, _problem(501, "This gateway was not started in a way that allows it.")
        if not own_request(request):
            return None, _problem(403, "This can only be done from the dashboard itself.")
        media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if media_type != "application/json":
            return None, _problem(415, "Send the request as application/json.")
        try:
            body = await request.json()
        except ValueError:
            return None, _problem(400, "The request body is not valid JSON.")
        if not isinstance(body, dict):
            return None, _problem(400, "The request body must be a JSON object.")
        return body, None

    async def reload_now() -> Config:
        assert reload is not None
        async with lock:
            new = await asyncio.to_thread(reload)
            cooldowns.reset()
            await apply(new)
            return new

    # ---------------------------------------------------------------- what the page shows

    def models_in_use() -> dict[str, list[dict[str, Any]]]:
        current, ledger = config(), app.state.ledger
        found: dict[str, list[dict[str, Any]]] = {}
        for alias, targets in current.models.items():
            entries = []
            for target in targets:
                plain = Target(provider=target.provider, model=target.model)
                resting = cooldowns.remaining(plain)
                waiting = ledger.wait_seconds(plain)
                state = "resting" if resting else "quota_used" if waiting else "ready"
                entries.append(
                    {"target": str(target), "state": state, "seconds": resting or waiting}
                )
            found[alias] = entries
        return found

    def quota() -> list[dict[str, Any]]:
        ledger = app.state.ledger
        found = []
        for rule in ledger.rules():
            used = ledger.used(rule)
            found.append(
                {
                    "scope": rule.scope,
                    "name": rule.name,
                    "tokens": rule.counts_tokens,
                    "used": used,
                    "limit": rule.limit,
                    "left": max(rule.limit - used, 0),
                }
            )
        return found

    def providers() -> list[dict[str, Any]]:
        current = config()
        known = catalog.load().providers
        found = []
        added = custom.load()
        for name, entry in sorted(known.items(), key=lambda item: item[1].order):
            if name in added and name not in current.auto_providers:
                continue  # shown below as the user's own
            targets = [t for ts in current.models.values() for t in ts if t.provider == name]
            notes = [n.split(": ", 1)[1] for n in current.notes if n.startswith(f"{name}: ")]
            found.append(
                {
                    "name": name,
                    "local": entry.local,
                    "signup": entry.signup,
                    "key_variable": entry.key_env,
                    "key_source": settings.source(entry.key_env) if entry.key_env else None,
                    "key_hint": settings.hint(entry.key_env) if entry.key_env else None,
                    "in_use": name in current.providers,
                    "models": sorted({t.model for t in targets}),
                    "note": notes[0] if notes else None,
                    "editable": reload is not None and bool(entry.key_env),
                    "kept": bool(entry.key_env) and settings.kept(entry.key_env),
                }
            )
        # Providers named in the user's own config file are shown, but not edited here.
        for name in current.providers:
            if name not in known and name not in added:
                found.append(
                    {
                        "name": name,
                        "local": False,
                        "signup": "",
                        "key_variable": current.providers[name].api_key_env,
                        "key_source": "config file",
                        "key_hint": None,
                        "in_use": True,
                        "models": sorted(
                            {
                                t.model
                                for ts in current.models.values()
                                for t in ts
                                if t.provider == name
                            }
                        ),
                        "note": None,
                        "editable": False,
                    }
                )
        for name, own in added.items():
            if name in current.auto_providers:
                continue
            found.append(
                {
                    "name": name,
                    "custom": True,
                    "local": False,
                    "signup": "",
                    "base_url": own.base_url,
                    "key_variable": None,
                    "key_source": "added",
                    "key_hint": settings.hint(own.key_env),
                    "in_use": name in current.providers,
                    "models": list(own.models),
                    "note": None,
                    "editable": False,
                    "removable": reload is not None,
                }
            )
        return found

    def engine() -> Engine:
        return app.state.engine

    @app.get("/dashboard")
    async def page() -> Response:
        html = resources.files("llm_relay_kit").joinpath("dashboard.html").read_text("utf-8")
        return HTMLResponse(html, headers=PAGE_HEADERS)

    @app.get("/dashboard/data")
    async def data(hours: int = 24) -> Response:
        # Counters and rests are read here, on the event loop that changes them. Only the
        # database query goes to a thread.
        live = {"models": models_in_use(), "quota": quota()}
        numbers = await asyncio.to_thread(stats.collect, engine(), hours)
        chosen = {
            "running": port,
            "saved": settings.saved_port(),
            "default": settings.DEFAULT_PORT,
            "environment": os.environ.get(settings.PORT_ENV) or None,
        }
        return _json(
            {
                **numbers,
                **live,
                "providers": providers(),
                "can_edit": reload is not None,
                # Adding a provider only makes sense when the gateway chooses the order.
                "can_add": reload is not None and config().auto,
                "port": chosen,
            }
        )

    @app.post("/dashboard/port")
    async def set_port(request: Request) -> Response:
        """Choose the port for the next start. The running gateway keeps its port."""
        body, refused = await changes(request, needs_reload=False)
        if refused is not None:
            return refused
        value = (body or {}).get("port")  # null goes back to the default
        try:
            chosen = None if value is None else settings.check_port(value)
            settings.save_port(chosen)
        except settings.InvalidPort as exc:
            return _problem(400, str(exc))
        except OSError:
            log.exception("could not save the port")
            return _problem(500, "The port could not be saved to your user folder.")
        following = chosen or settings.DEFAULT_PORT
        return _json(
            {
                "saved": chosen,
                "next": following,
                "running": port,
                "restart_needed": following != port,
            }
        )

    # ------------------------------------------------------------------ changing the keys

    def outcome_of(name: str, new: Config) -> dict[str, Any]:
        status = next(p for p in providers() if p["name"] == name)
        if new.providers.get(name) is not None and status["models"]:
            shown = ", ".join(status["models"])
            message = f"Working. It will use: {shown}"
        elif status["note"]:
            message = status["note"]
        else:
            message = "Saved, but no model from this provider was chosen."
        return {"provider": status, "message": message, "working": name in new.providers}

    async def named_provider(body: dict[str, Any]) -> tuple[str, Any] | Response:
        name = body.get("provider")
        entry = catalog.load().providers.get(name) if isinstance(name, str) else None
        if entry is None or not entry.key_env:
            return _problem(400, "That provider does not take an API key.")
        return name, entry

    @app.post("/dashboard/keys")
    async def save_key(request: Request) -> Response:
        body, refused = await changes(request)
        if refused is not None:
            return refused
        chosen = await named_provider(body or {})
        if isinstance(chosen, Response):
            return chosen
        name, entry = chosen
        if settings.source(entry.key_env) == "environment":
            return _problem(
                409,
                f"{entry.key_env} is set in your environment, which takes priority. "
                "Remove it there, or keep using it.",
            )
        try:
            key = settings.check_key((body or {}).get("key"))
            settings.save(entry.key_env, key)
        except settings.InvalidKey as exc:
            return _problem(400, str(exc))
        except OSError:
            log.exception("could not save the key for %s", name)
            return _problem(500, "The key could not be saved to your user folder.")
        try:
            new = await reload_now()
        except Exception as exc:
            # Only the kind of error is logged: its text could contain something private.
            log.error("could not reload after saving the key for %s (%s)", name, type(exc).__name__)
            return _problem(502, "The key was saved, but the providers could not be reloaded.")
        return _json(outcome_of(name, new))

    @app.post("/dashboard/keys/keep")
    async def keep_key(request: Request) -> Response:
        """Save a key that came from the environment, so it outlasts the terminal."""
        body, refused = await changes(request)
        if refused is not None:
            return refused
        chosen = await named_provider(body or {})
        if isinstance(chosen, Response):
            return chosen
        name, entry = chosen
        try:
            # Read here: the page only names the provider, and never sees the key.
            value = os.environ.get(entry.key_env)
            if not value:
                return _problem(404, "There is no key to keep for this provider.")
            settings.save(entry.key_env, settings.check_key(value))
        except settings.InvalidKey as exc:
            return _problem(400, str(exc))
        except OSError:
            log.exception("could not save the key for %s", name)
            return _problem(500, "The key could not be saved to your user folder.")
        return _json({"message": "Saved. It will be there the next time you start the gateway."})

    @app.post("/dashboard/keys/remove")
    async def remove_key(request: Request) -> Response:
        body, refused = await changes(request)
        if refused is not None:
            return refused
        chosen = await named_provider(body or {})
        if isinstance(chosen, Response):
            return chosen
        name, entry = chosen
        if settings.source(entry.key_env) == "environment":
            return _problem(409, f"{entry.key_env} is set in your environment, not saved here.")
        try:
            settings.remove(entry.key_env)
        except OSError:
            log.exception("could not remove the key for %s", name)
            return _problem(500, "The key could not be removed from your user folder.")
        try:
            new = await reload_now()
        except Exception as exc:
            log.error(
                "could not reload after removing the key for %s (%s)", name, type(exc).__name__
            )
            return _problem(502, "The key was removed, but the providers could not be reloaded.")
        return _json(
            {
                "provider": next(p for p in providers() if p["name"] == name),
                "message": "Key removed.",
                "working": name in new.providers,
            }
        )

    # ------------------------------------------------------------- providers the user adds

    def typed_address_and_key(body: dict[str, Any]) -> tuple[str, str | None]:
        base_url = custom.check_url(body.get("base_url"), gateway_port=port)
        key = body.get("key")
        return base_url, settings.check_key(key) if key not in (None, "") else None

    @app.post("/dashboard/providers/models")
    async def provider_models(request: Request) -> Response:
        """Which models an address offers. Nothing is saved."""
        body, refused = await changes(request)
        if refused is not None:
            return refused
        try:
            base_url, key = typed_address_and_key(body or {})
            return _json({"models": await custom.list_models(base_url, key)})
        except (custom.Invalid, settings.InvalidKey) as exc:
            return _problem(400, str(exc))

    @app.post("/dashboard/providers")
    async def add_provider(request: Request) -> Response:
        body, refused = await changes(request)
        if refused is not None:
            return refused
        body = body or {}
        if not config().auto:
            return _problem(409, "You are using your own config file. Add the provider there.")
        try:
            name = custom.check_name(body.get("name"))
            if name in catalog.load().providers:
                return _problem(409, f"{name} is built in. Paste its key in its own box above.")
            if name in config().providers or name in custom.load():
                return _problem(409, f"There is already a provider called {name}.")
            base_url, key = typed_address_and_key(body)
            provider = custom.Custom(name, base_url, custom.check_models(body.get("models")))
            if body.get("accept_cost") is not True:
                return _problem(400, "Tick the box to confirm you know this provider may charge.")
            custom.save(provider, key)
        except (custom.Invalid, settings.InvalidKey) as exc:
            return _problem(400, str(exc))
        except OSError:
            log.exception("could not save the provider")
            return _problem(500, "The provider could not be saved to your user folder.")
        try:
            await reload_now()
        except Exception as exc:
            log.error("could not reload after adding a provider (%s)", type(exc).__name__)
            return _problem(502, "The provider was saved, but the providers could not be reloaded.")
        return _json({"message": f"Added {name}. It is tried after the others."})

    @app.post("/dashboard/providers/remove")
    async def remove_provider(request: Request) -> Response:
        body, refused = await changes(request)
        if refused is not None:
            return refused
        name = (body or {}).get("name")
        try:
            if not isinstance(name, str) or not custom.remove(name):
                return _problem(404, "You have not added a provider by that name.")
        except OSError:
            log.exception("could not remove the provider")
            return _problem(500, "The provider could not be removed from your user folder.")
        try:
            await reload_now()
        except Exception as exc:
            log.error("could not reload after removing a provider (%s)", type(exc).__name__)
            return _problem(502, "The provider was removed, but the reload failed.")
        return _json({"message": f"Removed {name}."})

    @app.post("/dashboard/refresh")
    async def refresh(request: Request) -> Response:
        """Ask every provider again which models it offers."""
        _, refused = await changes(request)
        if refused is not None:
            return refused
        try:
            await reload_now()
        except Exception as exc:
            log.error("could not reload the providers (%s)", type(exc).__name__)
            return _problem(502, "The providers could not be reloaded.")
        return _json({"providers": providers(), "models": models_in_use()})
