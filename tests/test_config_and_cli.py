"""Config validation and the init command."""

from __future__ import annotations

import pytest
from test_gateway import free_port

from llm_relay_kit.cli import main
from llm_relay_kit.config import ConfigError, load_config


def write(tmp_path, text: str):
    path = tmp_path / "llm-relay-kit.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_config(tmp_path):
    path = write(tmp_path, "provider:\n  base_url: http://localhost:11434/v1/\n")
    assert load_config(path, env={}).providers["default"].base_url == "http://localhost:11434/v1"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "provider"),
        ("provider:\n  base_url: ftp://nope\n", "must start with http"),
        ("provider:\n  base_url: demo\n  typo: 1\n", "typo"),
        ("provider:\n  base_url: demo\n  timeout_seconds: 0\n", "timeout_seconds"),
        ("provider: [unclosed\n", "not valid YAML"),
        (
            "provider:\n  base_url: demo\nmodels:\n  a:\n    - {provider: ghost, model: x}\n",
            "not listed under providers",
        ),
        ("provider:\n  base_url: demo\nmodels:\n  a: []\n", "at least one target"),
    ],
)
def test_bad_config_names_the_problem(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, text), env={})


def test_missing_key_variable_names_the_variable(tmp_path):
    path = write(tmp_path, "provider:\n  base_url: https://x.test/v1\n  api_key_env: MY_KEY\n")
    with pytest.raises(ConfigError, match="MY_KEY"):
        load_config(path, env={})


def test_missing_file_suggests_init(tmp_path):
    with pytest.raises(ConfigError, match="llm-relay-kit init"):
        load_config(tmp_path / "nope.yaml", env={})


def test_init_demo_writes_a_config_that_loads(tmp_path):
    path = tmp_path / "c.yaml"
    assert main(["init", "--demo", "--config", str(path)]) == 0
    assert "primary-down" in load_config(path, env={}).models


def test_init_never_overwrites(tmp_path):
    path = write(tmp_path, "keep me")
    assert main(["init", "--config", str(path)]) == 1
    assert path.read_text(encoding="utf-8") == "keep me"


def test_serve_with_a_bad_config_exits_cleanly(tmp_path, capsys):
    assert main(["serve", "--port", str(free_port()), "--config", str(tmp_path / "nope.yaml")]) == 1
    assert "not found" in capsys.readouterr().err
