"""Aliases, failover, cooldowns and receipts, against a real gateway."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import openai
import pytest
from test_gateway import free_port, running

from llm_relay_kit.app import create_app
from llm_relay_kit.cli import main
from llm_relay_kit.config import Config, Target
from llm_relay_kit.receipts import describe, open_database
from llm_relay_kit.router import Cooldowns, event_state


def t(provider: str, model: str) -> dict[str, str]:
    return {"provider": provider, "model": model}


def backed_by(model: str) -> list[dict[str, str]]:
    return [t("primary", model), t("backup", "fake-echo")]


@dataclass
class Result:
    text: str
    database: str


def call(
    tmp_path: Path,
    targets: list[dict[str, str]],
    times: int = 1,
    stream: bool = False,
    model: str = "alias",
    error: type[Exception] | None = None,
    cooldown: float = 0,
    prices: dict | None = None,
) -> Result:
    """Start a gateway, send requests through the OpenAI SDK, stop it (which saves receipts)."""
    database = str(tmp_path / "receipts.db")
    port = free_port()
    config = Config.model_validate(
        {
            "providers": {
                "primary": {"base_url": "demo", "timeout_seconds": 1},
                "backup": {"base_url": "demo", "timeout_seconds": 1},
            },
            "models": {"alias": targets},
            "cooldown_seconds": cooldown,
            "prices": prices or {},
            "database": database,
        }
    )
    text = ""
    with running(create_app(config, port), port) as url:
        with openai.OpenAI(base_url=f"{url}/v1", api_key="unused", max_retries=0) as client:

            def once() -> str:
                reply = client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": "hi"}], stream=stream
                )
                if stream:
                    return "".join(c.choices[0].delta.content or "" for c in reply)
                return reply.choices[0].message.content

            for _ in range(times):
                if error:
                    with pytest.raises(error):
                        once()
                else:
                    text = once()
    return Result(text, database)


def rows(database: str, query: str) -> list[tuple]:
    connection = sqlite3.connect(database)
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


def attempts(database: str) -> list[tuple]:
    return rows(database, "select target, outcome from attempts order by rowid")


@pytest.mark.parametrize(
    ("model", "outcome"),
    [("fake-500", "http_500"), ("fake-429", "http_429"), ("fake-hang", "timeout")],
)
@pytest.mark.parametrize("stream", [False, True], ids=["normal", "stream"])
def test_fails_over_to_the_backup(tmp_path, model, outcome, stream):
    result = call(tmp_path, backed_by(model), stream=stream)
    assert result.text == "You said: hi"
    assert attempts(result.database) == [
        (f"primary/{model}", outcome),
        ("backup/fake-echo", "ok"),
    ]


def test_stream_that_dies_before_any_words_fails_over(tmp_path):
    result = call(tmp_path, backed_by("fake-drop-early"), stream=True)
    assert result.text == "You said: hi"
    assert attempts(result.database)[0] == ("primary/fake-drop-early", "stream_ended_early")


def test_stream_that_dies_after_the_first_word_does_not_fail_over(tmp_path):
    result = call(tmp_path, backed_by("fake-drop"), stream=True, error=openai.APIError)
    assert attempts(result.database) == [("primary/fake-drop", "ok")]
    assert rows(result.database, "select outcome from requests") == [("stream_interrupted",)]


def test_everyone_down_returns_the_last_error(tmp_path):
    result = call(
        tmp_path, [t("primary", "fake-500"), t("backup", "fake-429")], error=openai.RateLimitError
    )
    assert rows(result.database, "select outcome, status, served_by from requests") == [
        ("failed", 429, None)
    ]


def test_failing_target_is_skipped_while_it_cools_down(tmp_path):
    result = call(tmp_path, backed_by("fake-500"), times=2, cooldown=300)
    outcomes = sorted(outcome for _, outcome in attempts(result.database))
    assert outcomes == ["http_500", "ok", "ok", "skipped_cooldown"]


def test_targets_are_still_tried_when_all_are_cooling(tmp_path):
    targets = [t("primary", "fake-500"), t("backup", "fake-500")]
    result = call(tmp_path, targets, times=2, cooldown=300, error=openai.InternalServerError)
    assert [outcome for _, outcome in attempts(result.database)] == ["http_500"] * 4


def test_cooldown_expires():
    now = [100.0]
    cooldowns = Cooldowns(30, clock=lambda: now[0])
    target = Target(provider="a", model="b")
    cooldowns.start(target)
    assert cooldowns.active(target)
    now[0] += 31
    assert not cooldowns.active(target)


def test_provider_slash_model_goes_straight_there(tmp_path):
    result = call(tmp_path, backed_by("fake-500"), model="backup/fake-echo")
    assert attempts(result.database) == [("backup/fake-echo", "ok")]


def test_unknown_model_is_a_404(tmp_path):
    result = call(tmp_path, backed_by("fake-500"), model="nope", error=openai.NotFoundError)
    assert attempts(result.database) == []


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (b": keep-alive", "preamble"),
        (b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}', "preamble"),
        (b'data: {"choices":[{"delta":{"content":"Hi"}}]}', "content"),
        (b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}', "content"),
        (b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}', "content"),
        (b'data: {"error":{"message":"overloaded"}}', "error"),
        (b"data: [DONE]", "content"),
    ],
)
def test_what_counts_as_the_start_of_an_answer(event, expected):
    assert event_state(event) == expected


def test_tokens_and_cost_are_recorded(tmp_path):
    prices = {"backup/fake-echo": {"input": 2.0, "output": 4.0}}
    result = call(tmp_path, backed_by("fake-500"), prices=prices)
    [(tokens_in, tokens_out, cost)] = rows(
        result.database, "select input_tokens, output_tokens, cost_usd from requests"
    )
    assert (tokens_in, tokens_out) == (1, 1)
    assert cost == pytest.approx(6e-6)


def test_no_price_means_unpriced_not_free(tmp_path):
    result = call(tmp_path, backed_by("fake-500"))
    assert rows(result.database, "select cost_usd from requests") == [(None,)]
    engine = open_database(result.database)
    assert "Cost       unpriced" in describe(engine, None)
    engine.dispose()


def test_prompt_text_is_not_stored(tmp_path):
    result = call(tmp_path, backed_by("fake-500"))
    dump = str(rows(result.database, "select * from requests"))
    dump += str(rows(result.database, "select * from attempts"))
    assert "You said" not in dump and "'hi'" not in dump
    assert "fake server error" not in dump


def test_show_command(tmp_path, capsys):
    call(tmp_path, backed_by("fake-500"))
    config = tmp_path / "c.yaml"
    config.write_text(
        "provider:\n  base_url: https://x.test/v1\n  api_key_env: NOT_SET_ANYWHERE\n"
        "database: receipts.db\n",
        encoding="utf-8",
    )
    assert main(["show", "--config", str(config)]) == 0
    out = capsys.readouterr().out
    assert "Served by  backup/fake-echo" in out
    assert "1. primary/fake-500" in out and "http_500" in out
    assert main(["show", "req_missing", "--config", str(config)]) == 1


def test_show_before_any_request(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("provider:\n  base_url: demo\n", encoding="utf-8")
    assert main(["show", "--config", str(config)]) == 1
    assert "No receipts yet" in capsys.readouterr().err
