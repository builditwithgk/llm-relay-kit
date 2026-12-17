"""The dashboard: its numbers, and adding API keys from the page."""

from __future__ import annotations

import re
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from test_agents import Script
from test_gateway import free_port, running

from llm_relay_kit import settings, stats
from llm_relay_kit.app import create_app
from llm_relay_kit.config import Config, Target
from llm_relay_kit.receipts import Receipt, ReceiptWriter, open_database
from llm_relay_kit.router import Attempt

KEY = "nvapi-test-0123456789abcdef"
JSON = {"content-type": "application/json"}
ASK = {"model": "coding", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture(autouse=True)
def clean_keys(monkeypatch):
    settings._injected.clear()
    # Recorded by monkeypatch, so a key set during a test is removed again afterwards.
    monkeypatch.setenv("NVIDIA_API_KEY", "x")
    monkeypatch.delenv("NVIDIA_API_KEY")


def config_for(ports, database, **extra):
    return Config.model_validate(
        {
            "providers": {
                "first": {"base_url": f"http://127.0.0.1:{ports[0]}/v1", "timeout_seconds": 5},
                "second": {"base_url": f"http://127.0.0.1:{ports[1]}/v1", "timeout_seconds": 5},
            },
            "models": {
                "coding": [
                    {"provider": "first", "model": "m"},
                    {"provider": "second", "model": "m"},
                ]
            },
            "database": str(database),
            **extra,
        }
    )


@contextmanager
def gateway(tmp_path, reload=None, **extra):
    first, second = Script("first"), Script("second")
    ports = free_port(), free_port(), free_port()
    config = config_for(ports, tmp_path / "dash.db", **extra)
    with running(first.app(), ports[0]), running(second.app(), ports[1]):
        with running(create_app(config, ports[2], reload), ports[2]) as url:
            yield SimpleNamespace(url=url, first=first, second=second, ports=ports)


def ask(url, **extra):
    return httpx.post(f"{url}/v1/chat/completions", json={**ASK, **extra}, timeout=10)


def data(url, until=lambda d: True, hours=24):
    """The dashboard numbers, once the receipts (written in the background) have caught up."""
    for _ in range(100):
        body = httpx.get(f"{url}/dashboard/data", params={"hours": hours}, timeout=10).json()
        if until(body):
            return body
        time.sleep(0.05)
    raise AssertionError(f"the dashboard never showed what was expected: {body['totals']}")


# ------------------------------------------------------------------------- the page


def test_the_page_loads_nothing_from_elsewhere(tmp_path):
    with gateway(tmp_path) as g:
        page = httpx.get(f"{g.url}/dashboard")
    assert page.status_code == 200 and "llm-relay-kit" in page.text
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
    assert "connect-src 'self'" in policy
    assert page.headers["cache-control"] == "no-store"
    # The only address in the page is the SVG namespace, which is a name and not a request.
    assert set(re.findall(r"https?://[^\s\"'`)]+", page.text)) == {"http://www.w3.org/2000/svg"}
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in page.text


# ----------------------------------------------------------------------- the numbers


def test_numbers_after_a_failover(tmp_path):
    with gateway(tmp_path, cooldown_seconds=30) as g:
        g.first.status = 500
        answers = [ask(g.url) for _ in range(3)]
        d = data(g.url, lambda d: d["totals"]["requests"] == 3)
    assert [a.status_code for a in answers] == [200, 200, 200]
    assert (
        d["totals"]["ok"] == 3 and d["totals"]["failed"] == 0 and d["totals"]["success_rate"] == 1
    )
    assert d["totals"]["switched"] == 3
    assert [m["target"] for m in d["by_model"]] == ["second/m"]
    assert d["by_model"][0]["requests"] == 3
    problems = {(p["target"], p["outcome"]): p["count"] for p in d["problems"]}
    assert problems == {("first/m", "http_500"): 1, ("first/m", "skipped_cooldown"): 2}
    newest = d["recent"][0]
    assert newest["served_by"] == "second/m" and newest["asked"] == "coding"
    assert [a["outcome"] for a in newest["attempts"]] == ["skipped_cooldown", "ok"]
    assert sum(b["ok"] for b in d["series"]) == 3 and d["series"][-1]["ok"] == 3


def test_a_resting_model_is_shown_as_resting(tmp_path):
    with gateway(tmp_path, cooldown_seconds=30) as g:
        g.first.status = 500
        ask(g.url)
        states = {m["target"]: m for m in data(g.url)["models"]["coding"]}
    assert states["first/m"]["state"] == "resting" and 1 <= states["first/m"]["seconds"] <= 30
    assert states["second/m"]["state"] == "ready"


def test_quota_is_shown_with_what_is_left(tmp_path):
    config = Config.model_validate(
        {
            "providers": {
                "first": {
                    "base_url": "http://127.0.0.1:1/v1",
                    "limits": {"requests_per_minute": 5},
                }
            },
            "models": {"coding": [{"provider": "first", "model": "m"}]},
            "database": str(tmp_path / "q.db"),
        }
    )
    port = free_port()
    with running(create_app(config, port), port) as url:
        q = data(url)["quota"]
    assert q == [
        {
            "scope": "first",
            "name": "requests per minute",
            "tokens": False,
            "used": 0,
            "limit": 5,
            "left": 5,
        }
    ]


def test_the_time_range_is_limited(tmp_path):
    with gateway(tmp_path) as g:
        assert httpx.get(f"{g.url}/dashboard/data", params={"hours": 99999}).json()["hours"] == 168
        assert httpx.get(f"{g.url}/dashboard/data", params={"hours": 0}).json()["hours"] == 1
        assert httpx.get(f"{g.url}/dashboard/data", params={"hours": "x"}).status_code == 422


def test_stats_put_requests_in_the_right_slot(tmp_path):
    engine = open_database(tmp_path / "s.db")
    writer = ReceiptWriter(engine)
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)

    def receipt(minutes_ago, outcome="ok", served="a/m", tokens=(100, 10)):
        writer.add(
            Receipt(
                id=f"req_{minutes_ago}_{outcome}",
                requested_model="coding",
                stream=False,
                outcome=outcome,
                status=200 if outcome == "ok" else 502,
                duration_ms=40,
                attempts=[Attempt(Target(provider="a", model="m"), outcome, 40)],
                served_by=served if outcome == "ok" else None,
                input_tokens=tokens[0],
                output_tokens=tokens[1],
                created_at=now - timedelta(minutes=minutes_ago),
            )
        )

    receipt(5)
    receipt(4, "failed")
    receipt(90)
    receipt(60 * 30)  # outside a 24 hour window
    writer.close()
    engine = open_database(tmp_path / "s.db")
    result = stats.collect(engine, 24, now)
    engine.dispose()
    assert result["totals"]["requests"] == 3
    assert (result["totals"]["ok"], result["totals"]["failed"]) == (2, 1)
    assert result["totals"]["input_tokens"] == 300
    assert result["totals"]["success_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["bucket_minutes"] == 60 and len(result["series"]) == 24
    assert result["series"][-1] == {"ok": 1, "failed": 1, "tokens": 220}
    assert result["series"][-2] == {"ok": 1, "failed": 0, "tokens": 110}
    assert [r["id"] for r in result["recent"]] == ["req_4_failed", "req_5_ok", "req_90_ok"]
    assert result["recent"][0]["at"].endswith("Z")


# --------------------------------------------------------------- nothing set up yet


def test_with_no_provider_everything_points_at_the_dashboard(tmp_path):
    config = Config(auto=True, database=str(tmp_path / "e.db"))
    port = free_port()
    with running(create_app(config, port), port) as url:
        chat = httpx.post(f"{url}/v1/chat/completions", json=ASK)
        messages = httpx.post(
            f"{url}/v1/messages", json={"model": "x", "max_tokens": 5, "messages": []}
        )
        models = httpx.get(f"{url}/v1/models").json()
        d = data(url)
    assert chat.status_code == 503 and "/dashboard" in chat.json()["error"]["message"]
    assert messages.status_code == 503 and "/dashboard" in messages.json()["error"]["message"]
    assert models == {"object": "list", "data": []}
    assert d["models"] == {} and d["totals"]["requests"] == 0
    names = [p["name"] for p in d["providers"]]
    assert "nvidia" in names and all(not p["in_use"] for p in d["providers"])


# ------------------------------------------------------------------------ saving keys


def reloader(ports, tmp_path, seen):
    """Pretends nvidia has a key now: it turns into a working provider."""

    def reload():
        seen.append(True)
        return Config.model_validate(
            {
                "providers": {"nvidia": {"base_url": f"http://127.0.0.1:{ports[0]}/v1"}},
                "models": {"coding": [{"provider": "nvidia", "model": "m"}]},
                "database": str(tmp_path / "dash.db"),
            }
        )

    return reload


def post(url, path, body=None, **headers):
    return httpx.post(f"{url}{path}", json=body or {}, headers=headers, timeout=10)


def test_a_key_saved_on_the_page_is_used_without_a_restart(tmp_path):
    seen: list[bool] = []
    ports = free_port(), free_port(), free_port()
    first = Script("first")
    config = config_for(ports, tmp_path / "dash.db")
    with running(first.app(), ports[0]), running(Script("second").app(), ports[1]):
        app = create_app(config, ports[2], reloader(ports, tmp_path, seen))
        with running(app, ports[2]) as url:
            before = ask(url).headers["x-relay-served-by"]
            reply = post(url, "/dashboard/keys", {"provider": "nvidia", "key": f"  {KEY}  "})
            after = ask(url)
            shown = httpx.get(f"{url}/dashboard/data").text
            provider = next(
                p
                for p in httpx.get(f"{url}/dashboard/data").json()["providers"]
                if p["name"] == "nvidia"
            )
    assert before == "first/m"
    assert reply.status_code == 200 and reply.json()["working"] is True
    assert "m" in reply.json()["message"] and len(seen) == 1
    assert after.headers["x-relay-served-by"] == "nvidia/m"  # the new providers are in use
    assert provider["key_source"] == "saved" and provider["in_use"] is True
    # The key is saved for next time, and never sent back, whole or in part.
    assert settings.path().read_text(encoding="utf-8").count(KEY) == 1
    assert KEY not in shown and KEY not in reply.text and KEY[:12] not in shown
    assert provider["key_hint"] == f"…{KEY[-4:]}"


def test_a_key_from_the_environment_is_not_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "from-the-environment-0000")
    with gateway(tmp_path, reload=lambda: None) as g:
        reply = post(g.url, "/dashboard/keys", {"provider": "nvidia", "key": KEY})
        removed = post(g.url, "/dashboard/keys/remove", {"provider": "nvidia"})
        shown = next(p for p in data(g.url)["providers"] if p["name"] == "nvidia")
    assert reply.status_code == 409 and "environment" in reply.json()["error"]
    assert removed.status_code == 409
    assert shown["key_source"] == "environment"
    assert not settings.path().exists()


def test_removing_a_saved_key(tmp_path):
    seen: list[bool] = []
    ports = free_port(), free_port(), free_port()
    config = config_for(ports, tmp_path / "dash.db")
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        with running(
            create_app(config, ports[2], reloader(ports, tmp_path, seen)), ports[2]
        ) as url:
            post(url, "/dashboard/keys", {"provider": "nvidia", "key": KEY})
            reply = post(url, "/dashboard/keys/remove", {"provider": "nvidia"})
            shown = next(p for p in data(url)["providers"] if p["name"] == "nvidia")
    assert reply.status_code == 200 and reply.json()["message"] == "Key removed."
    assert shown["key_source"] is None
    assert KEY not in settings.path().read_text(encoding="utf-8")
    assert len(seen) == 2


def test_only_the_dashboard_itself_may_change_anything(tmp_path):
    seen: list[bool] = []
    ports = free_port(), free_port(), free_port()
    config = config_for(ports, tmp_path / "dash.db")
    body = {"provider": "nvidia", "key": KEY}
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        with running(
            create_app(config, ports[2], reloader(ports, tmp_path, seen)), ports[2]
        ) as url:
            cross_site = post(url, "/dashboard/keys", body, **{"sec-fetch-site": "cross-site"})
            other_origin = post(url, "/dashboard/keys", body, origin="https://evil.example")
            plain = httpx.post(
                f"{url}/dashboard/keys", content=str(body), headers={"content-type": "text/plain"}
            )
            bad_json = httpx.post(f"{url}/dashboard/keys", content="{", headers=JSON)
            not_object = httpx.post(f"{url}/dashboard/keys", content="[1]", headers=JSON)
            own = post(
                url, "/dashboard/keys", body, origin=url, **{"sec-fetch-site": "same-origin"}
            )
    assert cross_site.status_code == 403 and other_origin.status_code == 403
    assert (
        plain.status_code == 415 and bad_json.status_code == 400 and not_object.status_code == 400
    )
    assert own.status_code == 200
    assert len(seen) == 1  # nothing else got as far as saving or reloading


@pytest.mark.parametrize(
    "body",
    [
        {"provider": "nowhere", "key": KEY},
        {"provider": "ollama", "key": KEY},  # a local server has no key
        {"provider": ["nvidia"], "key": KEY},
        {"key": KEY},
    ],
)
def test_unknown_providers_are_refused(tmp_path, body):
    with gateway(tmp_path, reload=lambda: None) as g:
        reply = post(g.url, "/dashboard/keys", body)
    assert reply.status_code == 400 and not settings.path().exists()


@pytest.mark.parametrize(
    "key",
    [
        "",
        "short",
        "has a space inside it 123",
        "line\nbreak-123456",
        "x" * 600,
        12345678,
        None,
        "ключ-ключ-ключ",
    ],
)
def test_keys_that_cannot_be_keys_are_refused(tmp_path, key):
    with gateway(tmp_path, reload=lambda: None) as g:
        reply = post(g.url, "/dashboard/keys", {"provider": "nvidia", "key": key})
    assert reply.status_code == 400 and not settings.path().exists()


def test_changing_keys_is_off_when_the_gateway_cannot_reload(tmp_path):
    with gateway(tmp_path) as g:  # started with no way to rebuild its providers
        reply = post(g.url, "/dashboard/keys", {"provider": "nvidia", "key": KEY})
        d = data(g.url)
    assert reply.status_code == 501 and d["can_edit"] is False
    assert all(not p["editable"] for p in d["providers"])


def test_a_failed_reload_is_reported_and_the_gateway_keeps_working(tmp_path):
    def broken():
        raise RuntimeError("secret detail " + KEY)

    with gateway(tmp_path, reload=broken) as g:
        reply = post(g.url, "/dashboard/keys", {"provider": "nvidia", "key": KEY})
        still = ask(g.url)
    assert reply.status_code == 502 and KEY not in reply.text and "secret detail" not in reply.text
    assert still.status_code == 200 and still.headers["x-relay-served-by"] == "first/m"


# ---------------------------------------------------------------------- the key file


def test_check_key_accepts_real_looking_keys():
    for key in (
        "gsk_abcdefghijklmnop",
        "AIzaSyA-bcdefghijk_lmnop",
        "sk-or-v1-0123456789abcdef",
        "a" * 512,
    ):
        assert settings.check_key(key) == key
    assert settings.check_key("  padded-key-123456  ") == "padded-key-123456"


def test_saved_keys_fill_in_only_what_the_environment_lacks():
    settings._write(
        {"GROQ_API_KEY": "saved-groq-key-123", "GEMINI_API_KEY": "saved-gemini-key-123"}
    )
    environment: dict[str, str] = {"GEMINI_API_KEY": "typed-in-terminal-123"}
    settings.apply(environment)
    assert environment == {
        "GEMINI_API_KEY": "typed-in-terminal-123",
        "GROQ_API_KEY": "saved-groq-key-123",
    }
    assert settings.source("GEMINI_API_KEY", environment) == "environment"
    assert settings.source("GROQ_API_KEY", environment) == "saved"
    assert settings.source("NVIDIA_API_KEY", environment) is None
    assert settings.hint("GROQ_API_KEY", environment) == "…-123"
    settings.remove("GROQ_API_KEY", environment)
    assert "GROQ_API_KEY" not in environment


def test_hint_shows_at_most_the_last_four_characters():
    assert settings.hint("K", {"K": "abcdefghijklmnopqrstuvwxyz"}) == "…wxyz"
    assert settings.hint("K", {"K": "short-key"}) == "…"
    assert settings.hint("K", {}) is None


def test_a_damaged_key_file_is_ignored(tmp_path):
    settings.path().parent.mkdir(parents=True, exist_ok=True)
    for text in ("not json", "[1, 2]", '{"GROQ_API_KEY": 5}', ""):
        settings.path().write_text(text, encoding="utf-8")
        environment: dict[str, str] = {}
        settings.apply(environment)
        assert environment == {}
    settings.save("GROQ_API_KEY", "saved-groq-key-123", {})
    assert "saved-groq-key-123" in settings.path().read_text(encoding="utf-8")
