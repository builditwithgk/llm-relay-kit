"""Handling what real providers do: context errors, Retry-After, and `check`."""

from __future__ import annotations

import pytest
from test_agents import Script, setup
from test_gateway import free_port, running

from llm_relay_kit.cli import main
from llm_relay_kit.router import (
    MAX_RETRY_AFTER_SECONDS,
    is_context_overflow,
    is_tool_misfire,
    retry_after_seconds,
)

# ----------------------------------------------------------- context too long


@pytest.mark.parametrize(
    "text",
    [
        "This model's maximum context length is 8192 tokens",
        "Request too large: context_length_exceeded",
        "prompt is too long: 250000 tokens",
        "Please reduce the length of the messages",
    ],
)
def test_providers_context_errors_are_recognised(text):
    assert is_context_overflow(400, text.encode())


@pytest.mark.parametrize(
    ("status", "text"),
    [(400, "invalid tool schema"), (401, "context length"), (400, "")],
)
def test_other_errors_are_not_mistaken_for_it(status, text):
    assert not is_context_overflow(status, text.encode())


def test_a_conversation_too_long_for_one_model_goes_to_a_bigger_one(tmp_path):
    with setup(tmp_path, cooldown=300) as s:
        s.first.status = 400
        s.first.error_text = "maximum context length is 8192 tokens"
        assert s.ask("task A").headers["x-relay-served-by"] == "second/m"
        # No cooldown: the next, shorter, task goes back to the first model.
        s.first.status = 200
        assert s.ask("task B").headers["x-relay-served-by"] == "first/m"


def test_a_plain_400_is_still_returned_to_the_agent(tmp_path):
    with setup(tmp_path) as s:
        s.first.status = 400
        s.first.error_text = "invalid tool schema"
        response = s.ask()
        assert s.second.calls == []
    assert response.status_code == 400


# --------------------------------------------------- a model wrote a broken tool call


@pytest.mark.parametrize(
    "text",
    [
        "Failed to parse tool call arguments as JSON",
        '{"error": {"code": "tool_use_failed"}}',
        "Failed to call a function",
    ],
)
def test_a_broken_tool_call_is_recognised(text):
    assert is_tool_misfire(400, text.encode())
    assert not is_tool_misfire(401, text.encode())
    assert not is_tool_misfire(400, b"invalid tool schema")


def test_a_broken_tool_call_goes_to_another_model(tmp_path):
    with setup(tmp_path, cooldown=300) as s:
        s.first.status = 400
        s.first.error_text = "Failed to parse tool call arguments as JSON"
        assert s.ask("task A").headers["x-relay-served-by"] == "second/m"
        s.first.status = 200
        assert s.ask("task B").headers["x-relay-served-by"] == "first/m"


# ----------------------------------------------------------------- Retry-After


@pytest.mark.parametrize(
    ("value", "expected"),
    [("7", 7), ("0", 0), ("999999", MAX_RETRY_AFTER_SECONDS), ("soon", None), ("-5", None)],
)
def test_retry_after_is_read_safely(value, expected):
    assert retry_after_seconds({"retry-after": value}) == expected
    assert retry_after_seconds({}) is None


def test_a_provider_that_says_wait_is_left_alone_that_long(tmp_path):
    with setup(tmp_path, cooldown=0) as s:
        s.first.status = 429
        s.first.headers = {"retry-after": "300"}
        s.ask("task A")
        s.first.status = 200
        # The configured cooldown is 0, but the provider asked for 5 minutes.
        assert s.ask("task B").headers["x-relay-served-by"] == "second/m"
        assert len(s.first.calls) == 1


def test_without_retry_after_the_configured_cooldown_applies(tmp_path):
    with setup(tmp_path, cooldown=0) as s:
        s.first.status = 429
        s.ask("task A")
        s.first.status = 200
        assert s.ask("task B").headers["x-relay-served-by"] == "first/m"


# ----------------------------------------------------------------------- check


def write_config(tmp_path, first: Script, second: Script, ports) -> str:
    path = tmp_path / "check.yaml"
    path.write_text(
        f"""
providers:
  first: {{base_url: "http://127.0.0.1:{ports[0]}/v1", timeout_seconds: 5}}
  second: {{base_url: "http://127.0.0.1:{ports[1]}/v1", timeout_seconds: 5}}
models:
  coding:
    - {{provider: first, model: m}}
    - {{provider: second, model: m}}
database: {(tmp_path / "check.db").as_posix()}
""",
        encoding="utf-8",
    )
    return str(path)


def run_check(tmp_path, capsys, first: Script, second: Script, *flags: str):
    ports = free_port(), free_port()
    with running(first.app(), ports[0]), running(second.app(), ports[1]):
        code = main(["check", *flags, "--config", write_config(tmp_path, first, second, ports)])
    return code, capsys.readouterr().out


def test_check_reports_each_model(tmp_path, capsys):
    first, second = Script("a"), Script("b", status=404, error_text="model not found")
    code, out = run_check(tmp_path, capsys, first, second)
    assert code == 1
    assert "ok    first/m" in out
    assert "FAIL  second/m" in out and "HTTP 404: model not found" in out


def test_check_all_good_exits_zero(tmp_path, capsys):
    code, _ = run_check(tmp_path, capsys, Script("a"), Script("b"))
    assert code == 0


def test_check_tools(tmp_path, capsys):
    capable, incapable = Script("a", calls_tools=True), Script("b")
    code, out = run_check(tmp_path, capsys, capable, incapable, "--tools")
    assert code == 1
    assert "tool call works" in out
    assert "poor fit for an agent" in out
    assert capable.calls[0]["tools"]


def test_check_counts_against_quota(tmp_path, capsys):
    first = Script("a")
    ports = free_port(), free_port()
    config = write_config(tmp_path, first, Script("b"), ports)
    with open(config, "a", encoding="utf-8") as file:
        file.write("")
    text = (
        open(config, encoding="utf-8")
        .read()
        .replace(
            "{provider: first, model: m}",
            "{provider: first, model: m, limits: {requests_per_day: 1}}",
        )
    )
    open(config, "w", encoding="utf-8").write(text)
    with running(first.app(), ports[0]), running(Script("b").app(), ports[1]):
        main(["check", "--config", config])
        capsys.readouterr()
        main(["check", "--config", config])
    assert "its quota is used up" in capsys.readouterr().out
    assert len(first.calls) == 1


def test_serve_message_helper_shows_nothing_without_limits(tmp_path):
    from llm_relay_kit.config import Config
    from llm_relay_kit.quota import describe_usage
    from llm_relay_kit.receipts import open_database

    config = Config.model_validate(
        {
            "providers": {"a": {"base_url": "demo"}},
            "models": {"x": [{"provider": "a", "model": "m"}]},
        }
    )
    engine = open_database(tmp_path / "x.db")
    try:
        assert describe_usage(config, engine, show_empty=False) == ""
    finally:
        engine.dispose()
