"""Setup without a config file: providers from the keys, models from what they offer now."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from test_agents import Script
from test_gateway import free_port, running

from llm_relay_kit import catalog
from llm_relay_kit.app import create_app
from llm_relay_kit.auto import ALIAS, ModelInfo, choose_models, parse_models
from llm_relay_kit.catalog import Catalog, CatalogEntry
from llm_relay_kit.cli import _load, main
from llm_relay_kit.config import ConfigError, load_config

# ---------------------------------------------------------------- choosing models


def entry(**kwargs) -> CatalogEntry:
    return CatalogEntry(base_url="http://x.test/v1", **kwargs)


def ids(models):
    return [m.id for m in models]


def test_the_preferred_model_is_chosen_from_what_is_on_offer():
    models = [ModelInfo("a-small"), ModelInfo("a-big"), ModelInfo("other")]
    assert ids(choose_models(entry(prefer=["big", "small"]), models)) == ["a-big"]


def test_a_model_the_provider_no_longer_lists_is_never_chosen():
    models = [ModelInfo("gemini-3.8-flash")]
    chosen = choose_models(entry(prefer=["gemini-2.5-flash", "gemini-3.8-flash"]), models)
    assert ids(chosen) == ["gemini-3.8-flash"]


def test_two_picks_are_two_different_models_not_two_versions_of_one():
    models = [ModelInfo("glm-5"), ModelInfo("glm-5-turbo"), ModelInfo("kimi-3")]
    chosen = choose_models(entry(prefer=["glm", "kimi"], take=2), models)
    assert ids(chosen) == ["glm-5", "kimi-3"]


@pytest.mark.parametrize(
    "unwanted",
    ["acme-embed-1b", "acme-tts", "acme-image-gen", "acme-guard-8b", "acme-vl-30b", "acme-live"],
)
def test_models_that_are_not_for_coding_are_left_out(unwanted):
    assert choose_models(entry(prefer=["acme"], take=3), [ModelInfo(unwanted)]) == []


def test_free_only_keeps_free_models_with_tools_and_room():
    models = [
        ModelInfo("paid-model", context=200_000, tools=True),
        ModelInfo("a:free", context=200_000, tools=True),
        ModelInfo("b:free", context=200_000, tools=False),
        ModelInfo("c:free", context=8_000, tools=True),
        ModelInfo("~alias:free", context=200_000, tools=True),
        ModelInfo("d:free", context=None, tools=None),
    ]
    chosen = choose_models(entry(free_only=True, take=5), models)
    assert ids(chosen) == ["a:free", "d:free"]


def test_free_only_falls_back_to_the_biggest_when_nothing_is_preferred():
    models = [ModelInfo("x:free", context=100_000), ModelInfo("y:free", context=900_000)]
    assert ids(choose_models(entry(free_only=True, prefer=["nothing"]), models)) == ["y:free"]


def test_nothing_on_offer_means_nothing_chosen():
    assert choose_models(entry(prefer=["x"]), []) == []
    # A name nobody has heard of is still worth testing.
    assert ids(choose_models(entry(prefer=["x"]), [ModelInfo("unrelated")])) == ["unrelated"]


def test_model_lists_are_read_as_providers_send_them():
    models = parse_models(
        {
            "data": [
                {"id": "models/gemini-3.8-flash"},
                {"id": "x:free", "context_length": 128000, "supported_parameters": ["tools"]},
                {"nonsense": True},
                "junk",
            ]
        }
    )
    assert models == [
        ModelInfo("gemini-3.8-flash"),
        ModelInfo("x:free", context=128000, tools=True),
    ]
    assert parse_models("not a dict") == [] and parse_models({"data": None}) == []


# --------------------------------------------------------------------- the catalog


def test_the_packaged_catalog_is_valid_and_complete():
    packaged = catalog.builtin()
    assert {"nvidia", "openrouter", "gemini", "groq", "ollama"} <= set(packaged.providers)
    for name, item in packaged.providers.items():
        assert item.local or (item.key_env and item.signup), name
        assert item.local or item.fallback, name


def serve_catalog(version: str, status: int = 200, size: int = 0):
    document = Catalog(version=version, providers={"p": entry(key_env="P_KEY")})
    body = document.model_dump_json() + " " * size
    app = FastAPI()

    @app.get("/catalog.json")
    def give():
        return PlainTextResponse(body, status_code=status)

    return app


def test_a_newer_catalog_is_fetched_and_used(tmp_path, monkeypatch):
    monkeypatch.delenv(catalog.NO_UPDATE_ENV)
    port = free_port()
    with running(serve_catalog("9999-01-01"), port):
        assert catalog.refresh(url=f"http://127.0.0.1:{port}/catalog.json") == "9999-01-01"
    assert catalog.load().version == "9999-01-01"
    assert list(catalog.load().providers) == ["p"]


def test_an_older_catalog_is_ignored(monkeypatch):
    monkeypatch.delenv(catalog.NO_UPDATE_ENV)
    port = free_port()
    with running(serve_catalog("2000-01-01"), port):
        assert catalog.refresh(url=f"http://127.0.0.1:{port}/catalog.json") is None
    assert catalog.load().version == catalog.builtin().version


@pytest.mark.parametrize("trouble", ["down", "404", "garbage", "huge"])
def test_a_failed_fetch_changes_nothing_and_never_raises(monkeypatch, trouble):
    monkeypatch.delenv(catalog.NO_UPDATE_ENV)
    port = free_port()
    app = FastAPI()
    if trouble == "garbage":

        @app.get("/catalog.json")
        def garbage():
            return PlainTextResponse("not json")

    if trouble == "huge":
        app = serve_catalog("9999-01-01", size=catalog.MAX_CATALOG_BYTES + 1)
    url = f"http://127.0.0.1:{port}/catalog.json"
    if trouble == "down":
        assert catalog.refresh(url=url) is None
    else:
        with running(app, port):
            assert catalog.refresh(url=url) is None
    assert catalog.load().version == catalog.builtin().version


def test_updates_can_be_turned_off(monkeypatch):
    port = free_port()
    with running(serve_catalog("9999-01-01"), port):
        assert catalog.refresh(url=f"http://127.0.0.1:{port}/catalog.json") is None  # NO_UPDATE


def test_a_damaged_cache_file_falls_back_to_the_packaged_catalog():
    cache = catalog.home() / catalog.CACHE_NAME
    cache.parent.mkdir(parents=True)
    cache.write_text("{broken", encoding="utf-8")
    assert catalog.load().version == catalog.builtin().version


# ------------------------------------------------- a whole automatic setup, end to end


class World:
    """Two scripted providers and a local one, described by a test catalog."""

    def __init__(self, monkeypatch):
        self.alpha = Script("alpha", models=[{"id": "alpha-small"}, {"id": "alpha-big"}])
        self.beta = Script("beta", models=[{"id": "beta-main"}])
        self.local = Script("local", models=[{"id": "tiny-coder"}])
        self.ports = {n: free_port() for n in ("alpha", "beta", "local", "gateway")}
        self.monkeypatch = monkeypatch

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.ports[name]}/v1"

    def install_catalog(self, **overrides):
        def item(name, order, **extra):
            return CatalogEntry(
                order=order,
                base_url=self.url(name),
                key_env=f"{name.upper()}_KEY",
                signup=f"https://{name}.example/keys",
                limits={"requests_per_minute": 10},
                prefer=["big", "small"] if name == "alpha" else ["main"],
                fallback=[f"{name}-default"],
                **extra,
            )

        providers = {
            "alpha": item("alpha", 1),
            "beta": item("beta", 2),
            "local": CatalogEntry(
                order=90, base_url=self.url("local"), local=True, prefer=["coder"]
            ),
        }
        providers.update(overrides)
        document = Catalog(version="9999-test", providers=providers)
        cache = catalog.home() / catalog.CACHE_NAME
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(document.model_dump_json(), encoding="utf-8")

    def keys(self, *names):
        for name in names:
            self.monkeypatch.setenv(f"{name.upper()}_KEY", "test-key")

    def servers(self, local: bool = True):
        from contextlib import ExitStack

        stack = ExitStack()
        scripts = [("alpha", self.alpha), ("beta", self.beta)]
        for name, script in scripts + ([("local", self.local)] if local else []):
            stack.enter_context(running(script.app(), self.ports[name]))
        return stack

    def load(self):
        return _load(argparse.Namespace(config=None), discover_models=True)


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no llm-relay-kit.yaml here: automatic setup
    w = World(monkeypatch)
    w.install_catalog()
    return w


def test_no_keys_says_where_to_get_one(world):
    with pytest.raises(ConfigError) as problem:
        world.load()
    text = str(problem.value)
    assert "https://alpha.example/keys" in text and "ALPHA_KEY" in text
    assert "no key" in text


def test_the_coding_model_is_built_from_the_keys_and_the_live_lists(world):
    world.keys("alpha", "beta")
    with world.servers(local=False):
        config = world.load()
    assert [str(t) for t in config.models[ALIAS]] == ["alpha/alpha-big", "beta/beta-main"]
    assert config.providers["alpha"].limits.requests_per_minute == 10
    assert Path(config.database).parent == catalog.home()


def test_a_provider_without_a_key_is_left_out_and_reported(world):
    world.keys("alpha")
    with world.servers(local=False):
        config = world.load()
    assert [t.provider for t in config.models[ALIAS]] == ["alpha"]
    assert config.skipped == {"beta": ["BETA_KEY"]}


def test_a_model_that_disappears_from_the_list_is_replaced_without_any_edit(world):
    world.keys("alpha")
    world.alpha.models = [{"id": "alpha-small"}]  # alpha-big was retired
    with world.servers(local=False):
        config = world.load()
    assert [str(t) for t in config.models[ALIAS]] == ["alpha/alpha-small"]


def test_a_local_model_server_is_added_when_it_is_running(world):
    world.keys("alpha")
    with world.servers():
        config = world.load()
    assert [t.provider for t in config.models[ALIAS]] == ["alpha", "local"]
    assert config.models[ALIAS][1].model == "tiny-coder"


def test_a_local_model_server_that_is_not_running_is_quietly_left_out(world):
    world.keys("alpha")
    with running(world.alpha.app(), world.ports["alpha"]):
        config = world.load()
    assert [t.provider for t in config.models[ALIAS]] == ["alpha"]
    assert config.notes == []


def test_a_refused_key_is_reported_and_the_provider_left_out(world):
    world.keys("alpha", "beta")
    world.alpha.models_status = 401
    with world.servers():
        config = world.load()
    assert [t.provider for t in config.models[ALIAS]] == ["beta", "local"]
    assert any("alpha: the key was refused" in n and "ALPHA_KEY" in n for n in config.notes)


def test_a_provider_whose_list_cannot_be_reached_is_tried_with_its_usual_model(world):
    world.keys("alpha", "beta")
    with running(world.beta.app(), world.ports["beta"]):  # alpha is not running at all
        config = world.load()
    assert [str(t) for t in config.models[ALIAS]] == ["alpha/alpha-default", "beta/beta-main"]
    assert any("alpha: could not reach it" in n for n in config.notes)


def test_a_provider_with_nothing_suitable_is_reported_with_the_fix(world):
    world.keys("alpha", "beta")
    world.alpha.models = [{"id": "alpha-embed-1b"}]
    with world.servers():
        config = world.load()
    assert [t.provider for t in config.models[ALIAS]] == ["beta", "local"]
    assert any(
        "alpha: none of the models" in n and "llm-relay-kit update" in n for n in config.notes
    )


def test_if_nobody_has_a_usable_model_the_reasons_are_given(world):
    world.keys("alpha")
    world.alpha.models_status = 401
    with running(world.alpha.app(), world.ports["alpha"]):
        with pytest.raises(ConfigError, match="key was refused"):
            world.load()


def test_the_gateway_works_and_heals_itself_with_no_config_file(world):
    world.keys("alpha", "beta")
    with world.servers():
        config = world.load()
        with running(create_app(config, world.ports["gateway"]), world.ports["gateway"]) as url:
            world.alpha.status = 404  # alpha's model is retired today
            first = ask(url)
            world.alpha.status = 200
            second = ask(url, "another task")
    assert first.headers["x-relay-served-by"] == "beta/beta-main"
    # Not tried again, even though it is answering again: it was dropped for hours.
    assert second.headers["x-relay-served-by"] == "beta/beta-main"
    assert len(world.alpha.calls) == 1


def ask(url: str, text: str = "fix the bug") -> httpx.Response:
    return httpx.post(
        f"{url}/v1/chat/completions",
        json={"model": ALIAS, "messages": [{"role": "user", "content": text}]},
        timeout=10,
    )


def test_a_config_file_with_auto_true_adds_providers_and_keeps_its_own_models(world, tmp_path):
    world.keys("alpha")
    path = tmp_path / "mine.yaml"
    path.write_text(
        f"auto: true\nmodels:\n  coding:\n    - {{provider: alpha, model: my-choice}}\n"
        f"database: {(tmp_path / 'x.db').as_posix()}\n",
        encoding="utf-8",
    )
    with world.servers():
        config = _load(argparse.Namespace(config=str(path)), discover_models=True)
    assert [str(t) for t in config.models[ALIAS]] == ["alpha/my-choice"]


def test_an_explicit_config_file_is_left_alone(world, tmp_path):
    path = tmp_path / "explicit.yaml"
    path.write_text("provider:\n  base_url: demo\n", encoding="utf-8")
    config = _load(argparse.Namespace(config=str(path)), discover_models=True)
    assert list(config.providers) == ["default"] and config.auto_providers == []


def test_a_missing_explicit_config_file_is_an_error_not_an_automatic_setup(world):
    world.keys("alpha")
    with pytest.raises(ConfigError, match="not found"):
        _load(argparse.Namespace(config="nope.yaml"), discover_models=True)


# ----------------------------------------------------------------------- commands


def test_init_free_writes_a_file_that_needs_no_editing(tmp_path, capsys):
    path = tmp_path / "auto.yaml"
    assert main(["init", "--free", "--config", str(path)]) == 0
    assert "Nothing to edit" in capsys.readouterr().out
    assert load_config(path, env={"GROQ_API_KEY": "x"}).auto is True


def test_setup_lists_providers_and_the_agent_settings(capsys, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert main(["setup"]) == 0
    out = capsys.readouterr().out
    assert "groq" in out and "ready" in out and "GROQ_API_KEY is set" in out
    assert "https://build.nvidia.com" in out
    assert "OpenAI Compatible" in out and "http://127.0.0.1:4141/v1" in out and "coding" in out
    assert 'ANTHROPIC_BASE_URL = "http://127.0.0.1:4141"' in out
    assert "ANTHROPIC_MODEL" in out and "CLAUDE_CODE_MAX_CONTEXT_TOKENS" in out


def test_update_command_reports_either_way(capsys):
    assert main(["update"]) == 0
    assert "up to date" in capsys.readouterr().out


def test_quota_and_show_work_with_no_config_file(world, capsys):
    world.keys("alpha")
    assert main(["quota"]) == 0
    assert "alpha" in capsys.readouterr().out
    assert main(["show"]) == 1  # no receipts yet, but it found the right place to look


def test_the_catalog_file_is_plain_json_a_human_can_review():
    path = Path(catalog.__file__).with_name("catalog.json")
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == catalog.builtin().version
    assert asyncio  # imported for symmetry with the other async-facing tests
