"""Adding a provider of your own on the dashboard."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from test_dashboard import post
from test_gateway import free_port, running

from llm_relay_kit import custom, settings
from llm_relay_kit.app import create_app
from llm_relay_kit.cli import _load, main
from llm_relay_kit.config import DEFAULT_ALIAS, ConfigError

KEY = "sk-own-provider-test-0123456789"
NO_FILE = argparse.Namespace(config=None)


@pytest.fixture(autouse=True)
def alone(monkeypatch, tmp_path):
    """No saved keys from other tests, no local Ollama, and no config file in sight."""
    settings._injected.clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("llm_relay_kit.cli.add_catalog_providers", lambda *args: None)
    # Recorded by monkeypatch, so a key set during a test is removed again afterwards.
    name = custom.Custom("mine", "", ()).key_env
    monkeypatch.setenv(name, "x")
    monkeypatch.delenv(name)


class Upstream:
    """A provider that speaks the OpenAI format, and remembers what it was sent."""

    def __init__(self):
        self.authorizations: list[str | None] = []
        self.list_status = 200
        self.models = ["small-1", "big-2"]
        self.listing: object = None

    def app(self) -> FastAPI:
        app = FastAPI()

        @app.get("/v1/models")
        async def models(request: Request):
            self.authorizations.append(request.headers.get("authorization"))
            if self.list_status == 302:
                return RedirectResponse("/elsewhere", 302)
            if self.list_status != 200:
                return JSONResponse({"error": f"secret detail {KEY}"}, self.list_status)
            if self.listing is not None:
                return JSONResponse(self.listing)
            return {"data": [{"id": m} for m in self.models]}

        @app.post("/v1/chat/completions")
        async def chat(request: Request):
            self.authorizations.append(request.headers.get("authorization"))
            body = await request.json()
            return {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "from mine"},
                        "finish_reason": "stop",
                    }
                ],
            }

        return app


@contextmanager
def gateway(reload=True):
    """An automatic setup with no provider yet, as after a fresh install."""
    upstream = Upstream()
    ports = free_port(), free_port()

    def load():
        return _load(NO_FILE, discover_models=True, allow_empty=True)

    with running(upstream.app(), ports[0]):
        app = create_app(load(), ports[1], load if reload else None)
        with running(app, ports[1]) as url:
            yield SimpleNamespace(
                url=url, port=ports[1], upstream=upstream, base=f"http://127.0.0.1:{ports[0]}/v1"
            )


def form(g, **changes):
    body = {
        "name": "mine",
        "base_url": g.base,
        "key": KEY,
        "models": ["small-1"],
        "accept_cost": True,
    }
    return {**body, **changes}


def chat(url):
    body = {"model": DEFAULT_ALIAS, "messages": [{"role": "user", "content": "hi"}]}
    return httpx.post(f"{url}/v1/chat/completions", json=body, timeout=10)


def card(url, name="mine"):
    d = httpx.get(f"{url}/dashboard/data", timeout=10).json()
    return next((p for p in d["providers"] if p["name"] == name), None)


# ------------------------------------------------------------------------------ the journey


def test_adding_a_provider_makes_it_work_without_a_restart():
    with gateway() as g:
        before = chat(g.url)
        listed = post(g.url, "/dashboard/providers/models", {"base_url": g.base, "key": KEY})
        added = post(g.url, "/dashboard/providers", form(g))
        after = chat(g.url)
        shown = card(g.url)
        page_data = httpx.get(f"{g.url}/dashboard/data", timeout=10).text
    assert before.status_code == 503
    assert listed.json() == {"models": ["big-2", "small-1"]}
    assert added.status_code == 200 and "Added mine" in added.json()["message"]
    assert after.status_code == 200
    assert after.json()["choices"][0]["message"]["content"] == "from mine"
    assert g.upstream.authorizations[-1] == f"Bearer {KEY}"
    assert shown["custom"] and shown["in_use"] and shown["removable"]
    assert shown["models"] == ["small-1"] and shown["key_hint"] == "…6789"
    for text in (listed.text, added.text, page_data):
        assert KEY not in text


def test_it_is_still_there_after_a_restart():
    with gateway() as g:
        post(g.url, "/dashboard/providers", form(g))
        base = g.base
    settings._injected.clear()
    config = _load(NO_FILE, discover_models=True, allow_empty=False)
    assert config.providers["mine"].base_url == base
    assert [str(t) for t in config.models[DEFAULT_ALIAS]] == ["mine/small-1"]


def test_removing_it_forgets_the_key_too():
    with gateway() as g:
        post(g.url, "/dashboard/providers", form(g))
        removed = post(g.url, "/dashboard/providers/remove", {"name": "mine"})
        after = chat(g.url)
        again = post(g.url, "/dashboard/providers/remove", {"name": "mine"})
    assert removed.status_code == 200 and after.status_code == 503
    assert again.status_code == 404
    assert custom.load() == {}
    assert KEY not in settings.path().read_text(encoding="utf-8")


def test_a_provider_without_a_key_sends_none():
    with gateway() as g:
        post(g.url, "/dashboard/providers", form(g, key=""))
        assert chat(g.url).status_code == 200
    assert g.upstream.authorizations[-1] is None


# -------------------------------------------------------------------------- where it goes


def test_it_is_tried_after_the_others_and_a_list_of_your_own_is_left_alone(tmp_path):
    custom.save(custom.Custom("mine", "https://example.test/v1", ("small-1",)), None)
    file = tmp_path / "llm-relay-kit.yaml"
    providers = "auto: true\nproviders:\n  first:\n    base_url: https://first.test/v1\n"
    file.write_text(providers, encoding="utf-8")
    config = _load(NO_FILE, discover_models=False, allow_empty=True)
    assert [str(t) for t in config.models[DEFAULT_ALIAS]] == ["mine/small-1"]

    own = providers + f"models:\n  {DEFAULT_ALIAS}:\n    - {{provider: first, model: m}}\n"
    file.write_text(own, encoding="utf-8")
    config = _load(NO_FILE, discover_models=False, allow_empty=True)
    assert [str(t) for t in config.models[DEFAULT_ALIAS]] == ["first/m"]
    assert "mine" in config.providers  # still reachable as mine/<model>


def test_a_config_file_without_auto_is_not_touched(tmp_path):
    custom.save(custom.Custom("mine", "https://example.test/v1", ("small-1",)), None)
    (tmp_path / "llm-relay-kit.yaml").write_text("provider:\n  base_url: demo\n", "utf-8")
    config = _load(NO_FILE, discover_models=False)
    assert "mine" not in config.providers


def test_with_nothing_added_and_no_key_it_still_says_what_to_do():
    with pytest.raises(ConfigError):
        _load(NO_FILE, discover_models=True)


# --------------------------------------------------------------------------- what is refused


@pytest.mark.parametrize(
    "address",
    [
        "http://example.com/v1",
        "http://192.168.1.10/v1",
        "ftp://example.com",
        "example.com/v1",
        "https://",
        "https://user:pass@example.com/v1",
        "https://example.com/v1?key=1",
        "https://example.com/v1#x",
        "https://exa mple.com/v1",
        "https://example.com:99999/v1",
        "http://localhost.evil.example/v1",
        "",
        None,
        42,
    ],
)
def test_unsafe_addresses_are_refused(address):
    with pytest.raises(custom.Invalid):
        custom.check_url(address)


@pytest.mark.parametrize(
    "address",
    ["https://api.example.com/v1/", "http://localhost:8000/v1", "http://[::1]:8000/v1"],
)
def test_safe_addresses_are_accepted(address):
    assert custom.check_url(address) == address.rstrip("/")


def test_the_gateway_cannot_be_its_own_provider():
    with pytest.raises(custom.Invalid, match="own address"):
        custom.check_url("http://127.0.0.1:4141/v1", gateway_port=4141)


@pytest.mark.parametrize(
    "changes, status, words",
    [
        ({"name": "Bad Name!"}, 400, "letters, digits"),
        ({"name": "groq"}, 409, "built in"),
        ({"base_url": "http://example.com/v1"}, 400, "https://"),
        ({"key": "has spaces in it"}, 400, "no spaces"),
        ({"models": []}, 400, "at least one model"),
        ({"models": ["a model"]}, 400, "no spaces"),
        ({"models": [f"m{i}" for i in range(21)]}, 400, "at most 20"),
        ({"accept_cost": False}, 400, "may charge"),
        ({"accept_cost": "yes"}, 400, "may charge"),
    ],
)
def test_a_bad_form_saves_nothing(changes, status, words):
    with gateway() as g:
        reply = post(g.url, "/dashboard/providers", form(g, **changes))
    assert reply.status_code == status and words in reply.json()["error"]
    assert not custom.path().exists() and not settings.path().exists()


def test_the_same_name_cannot_be_added_twice():
    with gateway() as g:
        post(g.url, "/dashboard/providers", form(g))
        again = post(g.url, "/dashboard/providers", form(g, base_url="https://other.test/v1"))
    assert again.status_code == 409
    assert custom.load()["mine"].base_url == g.base


@pytest.mark.parametrize(
    "path", ["/dashboard/providers", "/dashboard/providers/models", "/dashboard/providers/remove"]
)
def test_another_web_page_cannot_use_these(path):
    with gateway() as g:
        other = post(g.url, path, form(g), origin="https://evil.example")
        cross = post(g.url, path, form(g), **{"sec-fetch-site": "cross-site"})
        plain = httpx.post(f"{g.url}{path}", content="x", headers={"content-type": "text/plain"})
    assert (other.status_code, cross.status_code, plain.status_code) == (403, 403, 415)
    assert g.upstream.authorizations == []  # nothing was sent anywhere
    assert not custom.path().exists()


def test_a_gateway_that_cannot_reload_refuses():
    with gateway(reload=False) as g:
        assert post(g.url, "/dashboard/providers", form(g)).status_code == 501


@pytest.mark.parametrize(
    "status, words",
    [(401, "refused"), (404, "ends in /v1"), (500, "error 500"), (302, "redirects")],
)
def test_a_list_that_cannot_be_fetched_says_why_and_leaks_nothing(status, words):
    with gateway() as g:
        g.upstream.list_status = status
        reply = post(g.url, "/dashboard/providers/models", {"base_url": g.base, "key": KEY})
    assert reply.status_code == 400 and words in reply.json()["error"]
    assert KEY not in reply.text and "secret detail" not in reply.text
    assert len(g.upstream.authorizations) == 1  # a redirect is not followed with the key


@pytest.mark.parametrize("listing", [{"nope": 1}, {"data": "text"}, "text", {"data": []}])
def test_an_answer_that_is_not_a_model_list_is_explained(listing):
    with gateway() as g:
        g.upstream.listing = listing
        reply = post(g.url, "/dashboard/providers/models", {"base_url": g.base})
    assert reply.status_code == 400 and "error" in reply.json()


def test_an_address_nobody_answers_is_explained():
    with gateway() as g:
        gone = f"http://127.0.0.1:{free_port()}/v1"
        reply = post(g.url, "/dashboard/providers/models", {"base_url": gone})
    assert reply.json()["error"] == "Could not reach that address."


def test_a_damaged_file_is_ignored_not_fatal():
    custom.path().parent.mkdir(parents=True, exist_ok=True)
    for text in ("{ not json", "[1]", json.dumps({"x y": {}, "ok": {"base_url": "ftp://a"}})):
        custom.path().write_text(text, encoding="utf-8")
        assert custom.load() == {}


def test_check_includes_an_added_provider(capsys):
    with gateway() as g:
        post(g.url, "/dashboard/providers", form(g))
        assert main(["check"]) == 0
    assert "mine/small-1" in capsys.readouterr().out


# ------------------------------------------------------------- keeping a key from a terminal


def test_a_key_from_the_terminal_can_be_kept(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    with gateway() as g:
        before = card(g.url, "groq")
        reply = post(g.url, "/dashboard/keys/keep", {"provider": "groq"})
        after = card(g.url, "groq")
    assert before["key_source"] == "environment" and not before["kept"]
    assert reply.status_code == 200 and KEY not in reply.text
    assert after["kept"]
    assert json.loads(settings.path().read_text("utf-8")) == {"GROQ_API_KEY": KEY}

    # A new terminal, with nothing set, still has the key.
    settings._injected.clear()
    env: dict[str, str] = {}
    settings.apply(env)
    assert env["GROQ_API_KEY"] == KEY


def test_only_a_catalog_key_that_exists_can_be_kept(monkeypatch):
    monkeypatch.setenv("PATH_LIKE_SECRET", KEY)
    with gateway() as g:
        none = post(g.url, "/dashboard/keys/keep", {"provider": "groq"})
        unknown = post(g.url, "/dashboard/keys/keep", {"provider": "PATH_LIKE_SECRET"})
        foreign = post(
            g.url, "/dashboard/keys/keep", {"provider": "groq"}, origin="https://evil.example"
        )
    assert (none.status_code, unknown.status_code, foreign.status_code) == (404, 400, 403)
    assert not settings.path().exists()
