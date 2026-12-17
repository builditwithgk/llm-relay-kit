"""A gateway that looks after itself: dead models, rejected keys, and learned limits."""

from __future__ import annotations

import logging

import pytest
from test_agents import setup

from llm_relay_kit.config import Target
from llm_relay_kit.router import (
    GONE_SECONDS,
    MAX_BACKOFF_SECONDS,
    Cooldowns,
    is_model_gone,
    limit_pause,
    parse_duration,
)

# ------------------------------------------------------------------- the pieces


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("7", 7),
        ("1.5s", 1.5),
        ("250ms", 0.25),
        ("6m0s", 360),
        ("1h2m3.5s", 3723.5),
        ("2m59.56s", 179.56),
    ],
)
def test_reset_times_are_read(text, seconds):
    assert parse_duration(text) == pytest.approx(seconds)


@pytest.mark.parametrize("text", ["", "soon", "5 parsecs", "s5"])
def test_nonsense_reset_times_are_ignored(text):
    assert parse_duration(text) is None


def test_headers_that_say_quota_is_empty():
    empty = {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "2m0s"}
    assert limit_pause(empty) == 120
    assert (
        limit_pause({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "1.5s"})
        == 1.5
    )


def test_the_longer_of_two_empty_quotas_wins():
    headers = {
        "x-ratelimit-remaining-requests": "0",
        "x-ratelimit-reset-requests": "10s",
        "x-ratelimit-remaining-tokens": "0",
        "x-ratelimit-reset-tokens": "40s",
    }
    assert limit_pause(headers) == 40


@pytest.mark.parametrize(
    "headers",
    [{}, {"x-ratelimit-remaining-requests": "12"}, {"x-ratelimit-remaining-requests": "many"}],
)
def test_headers_that_say_nothing_are_ignored(headers):
    assert limit_pause(headers) is None


def test_an_empty_quota_with_no_reset_time_waits_a_minute():
    assert limit_pause({"x-ratelimit-remaining-requests": "0"}) == 60


def test_a_target_that_keeps_failing_rests_longer_each_time():
    now = [0.0]
    cooldowns = Cooldowns(30, clock=lambda: now[0])
    target = Target(provider="a", model="m")
    waits = []
    for _ in range(4):
        cooldowns.start(target)
        waits.append(
            next(s for s in range(0, 4000) if not _active_after(cooldowns, now, s, target))
        )
    assert waits == [30, 60, 120, 240]


def _active_after(cooldowns, now, seconds, target):
    now[0] += seconds
    active = cooldowns.active(target)
    now[0] -= seconds
    return active


def test_backoff_has_a_ceiling_and_success_resets_it():
    now = [0.0]
    cooldowns = Cooldowns(30, clock=lambda: now[0])
    target = Target(provider="a", model="m")
    for _ in range(50):
        cooldowns.start(target)
    now[0] += MAX_BACKOFF_SECONDS + 1
    assert not cooldowns.active(target)
    cooldowns.clear(target)
    cooldowns.start(target)
    now[0] += 31
    assert not cooldowns.active(target)


@pytest.mark.parametrize(
    ("status", "body", "gone"),
    [
        (404, b"", True),
        (400, b"The model `x` does not exist", True),
        (400, b"model_not_found", True),
        (410, b"model no longer available", True),
        (400, b"invalid tool schema", False),
        (429, b"does not exist", False),
    ],
)
def test_recognising_a_retired_model(status, body, gone):
    assert is_model_gone(status, body) is gone


# -------------------------------------------------------------- through the gateway


def test_a_retired_model_is_left_alone_without_any_config_change(tmp_path, caplog):
    with setup(tmp_path, cooldown=0) as s:
        s.first.status = 404
        with caplog.at_level(logging.WARNING, logger="llm_relay_kit"):
            assert s.ask("task A").headers["x-relay-served-by"] == "second/m"
        s.first.status = 200
        # The configured cooldown is 0, but a retired model is not tried again for hours.
        assert s.ask("task B").headers["x-relay-served-by"] == "second/m"
        assert len(s.first.calls) == 1
    assert "first/m looks retired" in caplog.text
    assert GONE_SECONDS >= 3600


def test_a_400_saying_the_model_does_not_exist_moves_on(tmp_path):
    with setup(tmp_path) as s:
        s.first.status = 400
        s.first.error_text = "The model `x` does not exist"
        assert s.ask().headers["x-relay-served-by"] == "second/m"


@pytest.mark.parametrize("status", [401, 402, 403])
def test_a_refused_key_is_left_alone_and_the_reason_is_logged(tmp_path, caplog, status):
    with setup(tmp_path, cooldown=0) as s:
        s.first.status = status
        with caplog.at_level(logging.WARNING, logger="llm_relay_kit"):
            s.ask("task A")
        s.first.status = 200
        assert s.ask("task B").headers["x-relay-served-by"] == "second/m"
        assert len(s.first.calls) == 1
    assert "check the key or credit" in caplog.text


@pytest.mark.parametrize("stream", [False, True])
def test_a_provider_that_says_its_quota_is_empty_is_not_asked_again(tmp_path, stream):
    with setup(tmp_path, cooldown=0) as s:
        s.first.ok_headers = {
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": "5m0s",
        }
        assert s.ask("task A").headers["x-relay-served-by"] == "first/m"  # it did answer
        assert s.ask("task B").headers["x-relay-served-by"] == "second/m"
        assert len(s.first.calls) == 1


def test_a_429_with_only_reset_headers_still_rests_the_model(tmp_path):
    with setup(tmp_path, cooldown=0) as s:
        s.first.status = 429
        s.first.headers = {
            "x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "10m0s",
        }
        s.ask("task A")
        s.first.status = 200
        assert s.ask("task B").headers["x-relay-served-by"] == "second/m"


def test_a_provider_with_quota_left_keeps_being_used(tmp_path):
    with setup(tmp_path, cooldown=0) as s:
        s.first.ok_headers = {
            "x-ratelimit-remaining-requests": "40",
            "x-ratelimit-reset-requests": "5m0s",
        }
        assert s.ask("task A").headers["x-relay-served-by"] == "first/m"
        assert s.ask("task B").headers["x-relay-served-by"] == "first/m"
