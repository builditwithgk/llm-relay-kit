"""Free-quota tracking: the ledger on its own, then through a real gateway."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import pytest
from test_gateway import free_port, running

from llm_relay_kit.app import create_app
from llm_relay_kit.cli import main
from llm_relay_kit.config import Config, ConfigError, Target, load_config
from llm_relay_kit.quota import DAY, MINUTE, Ledger
from llm_relay_kit.receipts import open_database

A = Target(provider="a", model="m")


@pytest.fixture
def engine(tmp_path):
    engine = open_database(tmp_path / "quota.db")
    yield engine
    engine.dispose()


def config(provider_limits=None, target_limits=None) -> Config:
    target = {"provider": "a", "model": "m"}
    if target_limits:
        target["limits"] = target_limits
    provider = {"base_url": "demo"}
    if provider_limits:
        provider["limits"] = provider_limits
    return Config.model_validate({"providers": {"a": provider}, "models": {"x": [target]}})


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.parametrize(
    ("limit", "window"), [("requests_per_minute", MINUTE), ("requests_per_day", DAY)]
)
def test_request_limits_fill_and_free_up(engine, limit, window):
    clock = Clock()
    ledger = Ledger(config(target_limits={limit: 2}), engine, clock)
    assert ledger.try_reserve(A) and ledger.try_reserve(A)
    assert not ledger.try_reserve(A)
    assert ledger.wait_seconds(A) == window
    clock.now += window + 1
    assert ledger.try_reserve(A)


@pytest.mark.parametrize("limit", ["tokens_per_minute", "tokens_per_day"])
def test_token_limits(engine, limit):
    ledger = Ledger(config(target_limits={limit: 100}), engine, Clock())
    ledger.add_tokens(A, 99)
    assert ledger.wait_seconds(A) == 0
    ledger.add_tokens(A, 1)
    assert ledger.wait_seconds(A) > 0


def test_wait_is_until_the_oldest_request_leaves_the_window(engine):
    clock = Clock()
    ledger = Ledger(config(target_limits={"requests_per_minute": 2}), engine, clock)
    ledger.try_reserve(A)
    clock.now += 40
    ledger.try_reserve(A)
    assert ledger.wait_seconds(A) == 20


def test_provider_limit_is_shared_by_its_models(engine):
    ledger = Ledger(config(provider_limits={"requests_per_day": 1}), engine, Clock())
    assert ledger.try_reserve(A)
    assert not ledger.try_reserve(Target(provider="a", model="another"))


def test_counts_survive_a_restart(engine):
    clock = Clock()
    cfg = config(target_limits={"requests_per_day": 1})
    assert Ledger(cfg, engine, clock).try_reserve(A)
    assert not Ledger(cfg, engine, clock).try_reserve(A)


def test_old_counts_are_cleaned_up_on_startup(engine):
    clock = Clock()
    cfg = config(target_limits={"requests_per_day": 1})
    Ledger(cfg, engine, clock).try_reserve(A)
    clock.now += DAY + 1
    assert Ledger(cfg, engine, clock).try_reserve(A)


def test_same_target_cannot_have_two_different_limits():
    def target(n):
        return {"provider": "a", "model": "m", "limits": {"requests_per_day": n}}

    with pytest.raises(ValueError, match="different limits"):
        Config.model_validate(
            {
                "providers": {"a": {"base_url": "demo"}},
                "models": {"x": [target(1)], "y": [target(2)]},
            }
        )


# ------------------------------------------------------------- through the gateway


@contextmanager
def gateway(tmp_path, first_limits, second_limits=None) -> Iterator[str]:
    second = {"provider": "backup", "model": "fake-echo"}
    if second_limits:
        second["limits"] = second_limits
    cfg = Config.model_validate(
        {
            "providers": {"primary": {"base_url": "demo"}, "backup": {"base_url": "demo"}},
            "models": {
                "free": [
                    {"provider": "primary", "model": "fake-echo", "limits": first_limits},
                    second,
                ]
            },
            "database": str(tmp_path / "gateway.db"),
        }
    )
    port = free_port()
    with running(create_app(cfg, port), port) as url:
        yield url


def ask(url: str, model: str = "free", stream: bool = False) -> httpx.Response:
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream}
    return httpx.post(f"{url}/v1/chat/completions", json=body, timeout=10)


@pytest.mark.parametrize("stream", [False, True], ids=["normal", "stream"])
def test_moves_to_the_next_provider_at_the_limit(tmp_path, stream):
    with gateway(tmp_path, {"requests_per_day": 2}) as url:
        served = [ask(url, stream=stream).headers["x-relay-served-by"] for _ in range(4)]
    assert served == ["primary/fake-echo"] * 2 + ["backup/fake-echo"] * 2
    with sqlite3.connect(tmp_path / "gateway.db") as db:
        skipped = db.execute("select count(*) from attempts where outcome = 'skipped_quota'")
        assert skipped.fetchone() == (2,)
    db.close()


def test_everyone_at_the_limit_is_a_429_with_retry_after(tmp_path):
    with gateway(tmp_path, {"requests_per_minute": 1}, {"requests_per_minute": 1}) as url:
        assert ask(url).status_code == 200
        assert ask(url).status_code == 200
        response = ask(url)
    assert response.status_code == 429
    assert response.json()["error"]["type"] == "quota_exhausted"
    assert 1 <= int(response.headers["retry-after"]) <= 60


def test_naming_the_target_directly_does_not_get_around_its_limit(tmp_path):
    with gateway(tmp_path, {"requests_per_day": 1}) as url:
        assert ask(url, "primary/fake-echo").status_code == 200
        assert ask(url, "primary/fake-echo").status_code == 429


def test_reported_tokens_count_against_the_limit(tmp_path):
    # The request is about 10 tokens and the fake provider reports 2 used per answer,
    # so there is room for it twice and not a third time.
    with gateway(tmp_path, {"tokens_per_day": 13}) as url:
        served = [ask(url).headers["x-relay-served-by"] for _ in range(3)]
    assert served == ["primary/fake-echo"] * 2 + ["backup/fake-echo"]


# ------------------------------------------------------- free setup and quota command


@pytest.fixture
def free_config(tmp_path):
    path = tmp_path / "free.yaml"
    assert main(["init", "--free", "--config", str(path)]) == 0
    return path


def test_free_setup_works_with_just_one_key(free_config):
    loaded = load_config(free_config, env={"GROQ_API_KEY": "x"})
    assert list(loaded.providers) == ["groq"]
    assert [t.provider for t in loaded.models["coding"]] == ["groq"]
    assert set(loaded.skipped) == {"gemini", "openrouter", "nvidia"}


def test_free_setup_with_no_keys_says_which_to_set(free_config):
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        load_config(free_config, env={})


def test_header_variables_are_required(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(
        "provider:\n  base_url: https://x.test/v1\n  headers_env:\n    Modal-Key: MODAL_KEY\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="MODAL_KEY"):
        load_config(path, env={})


def test_headers_from_the_environment_reach_the_provider(monkeypatch):
    from llm_relay_kit.app import _client_for
    from llm_relay_kit.config import Provider

    monkeypatch.setenv("MODAL_KEY", "wk-test")
    provider = Provider(base_url="https://x.test/v1", headers_env={"Modal-Key": "MODAL_KEY"})
    assert _client_for(provider, 0).headers["modal-key"] == "wk-test"


def test_quota_command(free_config, capsys):
    loaded = load_config(free_config, env={"GROQ_API_KEY": "x"})
    engine = open_database(loaded.database)
    ledger = Ledger(loaded, engine)
    for _ in range(3):
        ledger.try_reserve(Target(provider="groq", model="openai/gpt-oss-120b"))
    engine.dispose()
    assert main(["quota", "--config", str(free_config)]) == 0
    out = capsys.readouterr().out
    assert "groq/openai/gpt-oss-120b" in out and "997 left" in out
