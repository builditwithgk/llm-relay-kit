"""The port can be changed, and the placeholder key and model name are the ones we recommend."""

from __future__ import annotations

import socket

import httpx
import pytest
from test_agents import Script
from test_dashboard import JSON, config_for, post
from test_gateway import free_port, running

from llm_relay_kit import settings
from llm_relay_kit.app import create_app
from llm_relay_kit.cli import main
from llm_relay_kit.config import DEFAULT_ALIAS, OLD_DEFAULT_ALIAS, PLACEHOLDER_API_KEY, Config


@pytest.fixture(autouse=True)
def no_port_in_environment(monkeypatch):
    monkeypatch.delenv(settings.PORT_ENV, raising=False)


# -------------------------------------------------------------------- what is a port


@pytest.mark.parametrize(
    "value, expected",
    [(4141, 4141), ("5000", 5000), (" 8080 ", 8080), (1024, 1024), (65535, 65535)],
)
def test_a_usable_port_is_accepted(value, expected):
    assert settings.check_port(value) == expected


@pytest.mark.parametrize(
    "value", [0, 80, 1023, 65536, -1, "abc", "", "12.5", None, True, 4141.0, [4141]]
)
def test_anything_else_is_refused_with_an_explanation(value):
    with pytest.raises(settings.InvalidPort, match="whole number from 1024 to 65535"):
        settings.check_port(value)


# ------------------------------------------------------------------ which port wins


def test_the_default_port_is_4141_when_nothing_is_chosen():
    assert settings.choose_port() == settings.DEFAULT_PORT == 4141


def test_a_port_saved_on_the_dashboard_is_used_next_time():
    settings.save_port(5151)
    assert settings.saved_port() == 5151 and settings.choose_port() == 5151


def test_the_environment_beats_the_saved_port_and_the_flag_beats_both(monkeypatch):
    settings.save_port(5151)
    monkeypatch.setenv(settings.PORT_ENV, "6161")
    assert settings.choose_port() == 6161
    assert settings.choose_port(7171) == 7171


def test_a_bad_environment_value_says_which_variable_is_wrong(monkeypatch):
    monkeypatch.setenv(settings.PORT_ENV, "nope")
    with pytest.raises(settings.InvalidPort, match=settings.PORT_ENV):
        settings.choose_port()


def test_saving_none_goes_back_to_the_default():
    settings.save_port(5151)
    settings.save_port(None)
    assert settings.saved_port() is None and settings.choose_port() == 4141


def test_a_damaged_preferences_file_is_ignored_not_fatal():
    path = settings.preferences_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    for text in ("{ not json", "[1, 2]", '{"port": "x"}', '{"port": 80}'):
        path.write_text(text, encoding="utf-8")
        assert settings.saved_port() is None
        assert settings.choose_port() == 4141


def test_saving_a_port_keeps_the_keys_file_apart():
    settings.save_port(5151)
    assert settings.preferences_path() != settings.path()
    assert not settings.path().exists()


# ------------------------------------------------------------- from the dashboard page


def with_gateway(tmp_path):
    ports = free_port(), free_port(), free_port()
    config = config_for(ports, tmp_path / "p.db")
    return ports, config


def test_the_page_can_save_a_port_without_any_provider_reload(tmp_path):
    ports, config = with_gateway(tmp_path)
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        # No reload callable: keys cannot be changed, but the port still can.
        with running(create_app(config, ports[2]), ports[2]) as url:
            reply = post(url, "/dashboard/port", {"port": 5252})
            shown = httpx.get(f"{url}/dashboard/data", timeout=10).json()["port"]
    assert reply.status_code == 200
    assert reply.json() == {
        "saved": 5252,
        "next": 5252,
        "running": ports[2],
        "restart_needed": True,
    }
    assert settings.saved_port() == 5252
    assert shown["running"] == ports[2] and shown["saved"] == 5252 and shown["default"] == 4141


def test_choosing_the_port_already_running_needs_no_restart(tmp_path):
    ports, config = with_gateway(tmp_path)
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        with running(create_app(config, ports[2]), ports[2]) as url:
            reply = post(url, "/dashboard/port", {"port": ports[2]})
    assert reply.json()["restart_needed"] is False


def test_null_returns_to_the_default_port(tmp_path):
    settings.save_port(5252)
    ports, config = with_gateway(tmp_path)
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        with running(create_app(config, ports[2]), ports[2]) as url:
            reply = post(url, "/dashboard/port", {"port": None})
    assert reply.json()["saved"] is None and reply.json()["next"] == 4141
    assert settings.saved_port() is None


@pytest.mark.parametrize("bad", [80, 99999, "abc", 12.5, True, [1], {}])
def test_a_bad_port_is_refused_and_nothing_is_saved(tmp_path, bad):
    ports, config = with_gateway(tmp_path)
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        with running(create_app(config, ports[2]), ports[2]) as url:
            reply = post(url, "/dashboard/port", {"port": bad})
    assert reply.status_code == 400
    assert "whole number from 1024 to 65535" in reply.text
    assert settings.saved_port() is None


def test_another_web_page_cannot_change_the_port(tmp_path):
    ports, config = with_gateway(tmp_path)
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        with running(create_app(config, ports[2]), ports[2]) as url:
            cross_site = post(
                url, "/dashboard/port", {"port": 5252}, **{"sec-fetch-site": "cross-site"}
            )
            other_origin = post(
                url, "/dashboard/port", {"port": 5252}, origin="https://evil.example"
            )
            wrong_type = httpx.post(
                f"{url}/dashboard/port", content="5252", headers={"content-type": "text/plain"}
            )
            right = httpx.post(
                f"{url}/dashboard/port", json={"port": 5252}, headers=JSON, timeout=10
            )
    assert cross_site.status_code == 403 and other_origin.status_code == 403
    assert wrong_type.status_code in (400, 415)
    assert right.status_code == 200


def test_the_environment_variable_is_shown_on_the_page(tmp_path, monkeypatch):
    monkeypatch.setenv(settings.PORT_ENV, "6262")
    ports, config = with_gateway(tmp_path)
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        with running(create_app(config, ports[2]), ports[2]) as url:
            shown = httpx.get(f"{url}/dashboard/data", timeout=10).json()["port"]
    assert shown["environment"] == "6262"


# ----------------------------------------------------------------- the serve command


def busy_port():
    held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    held.bind(("127.0.0.1", 0))
    held.listen()
    return held, held.getsockname()[1]


def test_serve_says_so_when_the_port_is_taken(capsys):
    held, port = busy_port()
    try:
        assert main(["serve", "--port", str(port)]) == 1
    finally:
        held.close()
    err = capsys.readouterr().err
    assert f"Port {port} is already in use" in err and "--port" in err


def test_serve_uses_the_saved_port_and_reports_when_it_is_taken(capsys):
    held, port = busy_port()
    try:
        settings.save_port(port) if port >= 1024 else pytest.skip("OS gave a low port")
        assert main(["serve"]) == 1
    finally:
        held.close()
    assert f"Port {port} is already in use" in capsys.readouterr().err


def test_serve_names_a_bad_environment_variable(capsys, monkeypatch):
    monkeypatch.setenv(settings.PORT_ENV, "banana")
    assert main(["serve"]) == 1
    assert settings.PORT_ENV in capsys.readouterr().err


def test_setup_prints_the_chosen_port(capsys):
    settings.save_port(5353)
    assert main(["setup"]) == 0
    out = capsys.readouterr().out
    assert (
        "http://127.0.0.1:5353/v1" in out and 'ANTHROPIC_BASE_URL = "http://127.0.0.1:5353"' in out
    )
    assert main(["setup", "--port", "5454"]) == 0
    assert "http://127.0.0.1:5454/v1" in capsys.readouterr().out


# ------------------------------------------------------------ the recommended names


def test_the_recommended_names_are_the_ones_the_user_asked_for():
    assert PLACEHOLDER_API_KEY == "api-key-llm-relay-kit"
    assert DEFAULT_ALIAS == "coding-with-llm-relay-kit"
    assert OLD_DEFAULT_ALIAS == "coding"


def test_setup_shows_the_new_key_and_model_name(capsys):
    assert main(["setup"]) == 0
    out = capsys.readouterr().out
    assert PLACEHOLDER_API_KEY in out and DEFAULT_ALIAS in out
    assert f'ANTHROPIC_AUTH_TOKEN = "{PLACEHOLDER_API_KEY}"' in out
    assert f'ANTHROPIC_MODEL = "{DEFAULT_ALIAS}"' in out
    assert "unused" not in out


def test_the_setup_page_offers_the_new_names(tmp_path):
    ports, config = with_gateway(tmp_path)
    with running(Script("first").app(), ports[0]), running(Script("second").app(), ports[1]):
        with running(create_app(config, ports[2]), ports[2]) as url:
            page = httpx.get(f"{url}/dashboard").text
    assert PLACEHOLDER_API_KEY in page and DEFAULT_ALIAS in page and "unused" not in page


def automatic(tmp_path, ports, **models):
    return Config.model_validate(
        {
            # Two providers, so that a name nobody knows is refused instead of being passed on.
            "providers": {
                "first": {"base_url": f"http://127.0.0.1:{ports[0]}/v1"},
                "spare": {"base_url": f"http://127.0.0.1:{ports[0]}/v1"},
            },
            "models": models or {DEFAULT_ALIAS: [{"provider": "first", "model": "m"}]},
            "database": str(tmp_path / "n.db"),
        }
    )


def chat(url, model):
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    return httpx.post(f"{url}/v1/chat/completions", json=body, timeout=10)


def test_agents_set_up_with_the_old_name_keep_working(tmp_path):
    ports = free_port(), free_port()
    with running(Script("first").app(), ports[0]):
        with running(create_app(automatic(tmp_path, ports), ports[1]), ports[1]) as url:
            new = chat(url, DEFAULT_ALIAS)
            old = chat(url, OLD_DEFAULT_ALIAS)
            unknown = chat(url, "something-else")
    assert new.status_code == 200 and old.status_code == 200
    assert unknown.status_code == 404


def test_the_old_name_works_for_claude_code_too(tmp_path):
    ports = free_port(), free_port()
    body = {
        "model": OLD_DEFAULT_ALIAS,
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "hi"}],
    }
    with running(Script("first").app(), ports[0]):
        with running(create_app(automatic(tmp_path, ports), ports[1]), ports[1]) as url:
            reply = httpx.post(f"{url}/v1/messages", json=body, timeout=10)
    assert reply.status_code == 200 and reply.json()["type"] == "message"


def test_a_models_of_their_own_named_coding_is_not_hidden_by_the_old_name(tmp_path):
    """A hand-written config that already has its own "coding" must keep meaning that."""
    ports = free_port(), free_port()
    own = {
        OLD_DEFAULT_ALIAS: [{"provider": "first", "model": "mine"}],
        DEFAULT_ALIAS: [{"provider": "first", "model": "other"}],
    }
    config = automatic(tmp_path, ports, **own)
    assert [str(t) for t in config.resolve(OLD_DEFAULT_ALIAS)] == ["first/mine"]
    assert [str(t) for t in config.resolve(DEFAULT_ALIAS)] == ["first/other"]
