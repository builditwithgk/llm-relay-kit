"""Command line: init, serve, show, quota, check, setup and update."""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import socket
import sys
from pathlib import Path

import uvicorn

from . import __version__, custom, settings
from . import catalog as catalog_module
from .app import create_app
from .auto import ALIAS, add_catalog_providers, discover
from .check import run_check
from .config import (
    DEFAULT_CONFIG_NAME,
    DEFAULT_DATABASE_NAME,
    OLD_DEFAULT_ALIAS,
    PLACEHOLDER_API_KEY,
    Config,
    ConfigError,
    load_config,
)
from .quota import describe_usage
from .receipts import describe, open_database

HOST = "127.0.0.1"
DEFAULT_PORT = settings.DEFAULT_PORT
PORT_HELP = f"default: {DEFAULT_PORT}, or the port chosen on the dashboard"
CONFIG_HELP = f"default: {DEFAULT_CONFIG_NAME}, or automatic setup if there is none"

DEMO_CONFIG = """\
# llm-relay-kit demo config. Both providers are the fake one built into the gateway,
# so you need no API key and no internet. Ask for one of the aliases below as the model.
providers:
  primary:
    base_url: demo
    timeout_seconds: 2
  backup:
    base_url: demo
    timeout_seconds: 2

models:
  healthy:            # the first provider answers
    - {provider: primary, model: fake-echo}
  primary-down:       # the first provider returns a 500, the second answers
    - {provider: primary, model: fake-500}
    - {provider: backup, model: fake-echo}
  primary-slow:       # the first provider hangs for 2 seconds, the second answers
    - {provider: primary, model: fake-hang}
    - {provider: backup, model: fake-echo}
  all-down:           # nobody answers
    - {provider: primary, model: fake-500}
    - {provider: backup, model: fake-429}
  free-tier:          # a pretend free tier: 3 requests a minute, then the backup takes over
    - provider: primary
      model: fake-echo-free
      limits: {requests_per_minute: 3}
    - {provider: backup, model: fake-echo}

# Short, so you can repeat the demo. A failing target is skipped for this long.
cooldown_seconds: 5
"""

STARTER_CONFIG = """\
# llm-relay-kit config. Any OpenAI-compatible endpoint works as a provider.
# Keys stay in your environment: api_key_env is the NAME of the variable.
providers:
  openai:
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    timeout_seconds: 60
  # groq:
  #   base_url: https://api.groq.com/openai/v1
  #   api_key_env: GROQ_API_KEY
  # gemini:
  #   base_url: https://generativelanguage.googleapis.com/v1beta/openai
  #   api_key_env: GEMINI_API_KEY
  # ollama:
  #   base_url: http://localhost:11434/v1

# An alias is a list of targets, tried in order.
models:
  smart:
    - {provider: openai, model: gpt-4o-mini}
    # - {provider: groq, model: llama-3.3-70b-versatile}

# A failing target is skipped for this many seconds.
cooldown_seconds: 30

# Optional, USD per million tokens. A model with no price is recorded as "unpriced".
# prices:
#   openai/gpt-4o-mini: {input: 0.15, output: 0.60}
"""


AUTO_CONFIG = """\
# llm-relay-kit: automatic setup. You don't need to edit this file.
#
# Set the API key of any free provider you have (see: llm-relay-kit setup), then run:
#   llm-relay-kit serve
# Providers and models are chosen for you, from what each provider offers right now.
# Some free tiers use your prompts for training. Don't send private data through them.
auto: true

# Optional. Anything you write here replaces the automatic choice.
# models:
#   coding:
#     - {provider: nvidia, model: nvidia/nemotron-3-ultra-550b-a55b}
# cooldown_seconds: 30
"""


def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.config)
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(DEMO_CONFIG if args.demo else AUTO_CONFIG if args.free else STARTER_CONFIG)
    except FileExistsError:
        print(f"{path} already exists. Nothing was changed.", file=sys.stderr)
        return 1
    print(f"Wrote {path}")
    if args.free:
        print("Nothing to edit. Set your API keys (see: llm-relay-kit setup), then run:")
    elif not args.demo:
        print("Set your providers and key variables in that file first, then run:")
    else:
        print("Start the gateway with:")
    print(
        "  llm-relay-kit serve"
        + ("" if args.config == DEFAULT_CONFIG_NAME else f" --config {args.config}")
    )
    return 0


def _setup_text(catalog, env) -> str:
    lines = []
    for name, entry in sorted(catalog.providers.items(), key=lambda item: item[1].order):
        if entry.local:
            lines.append(f"  {name:<11} local   runs on your computer, if Ollama is running")
        elif env.get(entry.key_env or ""):
            lines.append(f"  {name:<11} ready   {entry.key_env} is set")
        else:
            lines.append(
                f"  {name:<11} no key  free key: {entry.signup}   then set {entry.key_env}"
            )
    return "\n".join(lines)


def _no_keys_error(catalog, env) -> ConfigError:
    return ConfigError(
        "No API keys found. llm-relay-kit uses free providers: get a free key from any one "
        "of these and set it in your terminal.\n\n"
        + _setup_text(catalog, env)
        + '\n\nPowerShell:  $env:NVIDIA_API_KEY = "your-key"\n'
        "Mac/Linux:   export NVIDIA_API_KEY=your-key\n\n"
        "Then run this again."
    )


def _wants_updates(path: Path, explicit: bool) -> bool:
    if not path.exists():
        return True
    try:
        return bool(re.search(r"^auto:\s*true", path.read_text(encoding="utf-8"), re.M))
    except OSError:
        return False


def _load(
    args: argparse.Namespace, env=None, *, discover_models: bool, allow_empty: bool = False
) -> Config:
    """The config file, or, with no file, an automatic setup from the keys that are set.

    With ``allow_empty``, having no key at all is fine: the gateway starts anyway, and the
    dashboard is where the user adds one.
    """
    if env is None:
        settings.apply()  # keys saved from the dashboard count as set
        env = os.environ
    explicit = args.config is not None
    path = Path(args.config or DEFAULT_CONFIG_NAME)
    if discover_models and _wants_updates(path, explicit) and (version := catalog_module.refresh()):
        print(f"Updated the list of free providers ({version}).")
    if not explicit and not path.exists():
        config = Config(auto=True, database=str(catalog_module.home() / DEFAULT_DATABASE_NAME))
        known = catalog_module.load()
        add_catalog_providers(config, known, env)
        custom.add_providers(config, env)
        if not config.providers and not allow_empty:
            raise _no_keys_error(known, env)
    else:
        config = load_config(path, env)
        if config.auto:
            custom.add_providers(config, env)
    # A model list the user wrote themselves is theirs: nothing is added to it.
    own_order = ALIAS in config.models or OLD_DEFAULT_ALIAS in config.models
    if discover_models and config.auto:
        # Made even with no provider yet: the gateway still starts and keeps its database here.
        Path(config.database).parent.mkdir(parents=True, exist_ok=True)
    if discover_models and config.auto_providers:
        asyncio.run(discover(config, catalog_module.load(), env))
        if not config.providers and not allow_empty:
            if not config.notes:  # nothing was tried: no keys, and no local server
                raise _no_keys_error(catalog_module.load(), env)
            reasons = "\n".join(config.notes)
            if config.skipped:
                reasons += "\n\nYou can add more free providers:\n" + _setup_text(
                    catalog_module.load(), env
                )
            raise ConfigError(reasons)
    if config.auto and not own_order:
        custom.add_targets(config)
    return config


def _print_startup(config: Config, port: int) -> None:
    for note in config.notes:
        print(f"Note: {note}")
    if config.auto and config.skipped:
        names = ", ".join(config.skipped)
        print(f"No key set for: {names}. Run `llm-relay-kit setup` to see where to get one.")
    elif config.skipped:
        for name, variables in config.skipped.items():
            print(f"Skipping {name}: {', '.join(variables)} is not set")
    print(f"llm-relay-kit {__version__}: OpenAI base URL is http://{HOST}:{port}/v1")
    print(f"Dashboard (usage, and where you can add API keys): http://{HOST}:{port}/dashboard")
    if not config.providers:
        print("No API key is set yet. Open the dashboard and paste a free one to get started.")
    if config.auto and ALIAS in config.models:
        print(f'Order tried for the model "{ALIAS}":')
        for number, target in enumerate(config.models[ALIAS], 1):
            print(f"  {number}. {target}")
        print(f'In your coding agent use the model name "{ALIAS}" (see: llm-relay-kit setup)')


def _port(args: argparse.Namespace) -> int:
    """--port, else LLM_RELAY_KIT_PORT, else the port saved on the dashboard, else 4141."""
    try:
        return settings.choose_port(args.port)
    except settings.InvalidPort as exc:
        raise ConfigError(str(exc)) from None


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":  # as uvicorn does; on Windows it would let a taken port pass
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            return False
    return True


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        port = _port(args)
        if not _port_is_free(port):
            raise ConfigError(
                f"Port {port} is already in use, maybe by another copy of llm-relay-kit. "
                "Choose another with --port, or set one on the dashboard's Setup page."
            )
        config = _load(args, discover_models=True, allow_empty=True)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    # Show the startup lines at once even when output goes to a file or a container log.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    _print_startup(config, port)
    engine = open_database(config.database)
    try:
        usage = describe_usage(config, engine, show_empty=False)
    finally:
        engine.dispose()
    if usage:
        print("Free quota used in the last 24 hours:")
        print(usage)

    def reload() -> Config:
        return _load(args, discover_models=True, allow_empty=True)

    app = create_app(config, port, reload, keep_healthy=True)
    uvicorn.run(app, host=HOST, port=port, log_level="warning")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    try:
        # Reading receipts needs no provider keys, so don't insist on them.
        config = _load(args, _AnyEnv(), discover_models=False)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not Path(config.database).exists():
        print("No receipts yet. Start the gateway and send it a request.", file=sys.stderr)
        return 1
    engine = open_database(config.database)
    try:
        text = describe(engine, args.request_id)
    finally:
        engine.dispose()
    if text is None:
        missing = f"No receipt for {args.request_id}." if args.request_id else "No receipts yet."
        print(missing, file=sys.stderr)
        return 1
    print(text)
    return 0


def cmd_quota(args: argparse.Namespace) -> int:
    try:
        config = _load(args, _AnyEnv(), discover_models=False)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    Path(config.database).parent.mkdir(parents=True, exist_ok=True)
    engine = open_database(config.database)
    try:
        print(describe_usage(config, engine))
    finally:
        engine.dispose()
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    try:
        config = _load(args, discover_models=True)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    for note in config.notes:
        print(f"Note: {note}")
    for name, variables in config.skipped.items():
        print(f"Skipping {name}: {', '.join(variables)} is not set")
    engine = open_database(config.database)
    try:
        text, all_ok = run_check(config, engine, args.tools)
    finally:
        engine.dispose()
    print(text)
    return 0 if all_ok else 1


AGENT_SETTINGS = """\
In Cline or Kilo Code, open the settings and choose:
  API provider   OpenAI Compatible
  Base URL       http://{host}:{port}/v1
  API key        {key}   (any text works; it is not checked)
  Model ID       {alias}
  (If it asks for a context window size: 128000)

In Claude Code, set these in the terminal you start it from, then run: claude

  PowerShell (Windows):
    $env:ANTHROPIC_BASE_URL = "http://{host}:{port}"
    $env:ANTHROPIC_AUTH_TOKEN = "{key}"
    $env:ANTHROPIC_MODEL = "{alias}"
    $env:CLAUDE_CODE_ATTRIBUTION_HEADER = "0"
    $env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "100000"

  Mac and Linux:
    export ANTHROPIC_BASE_URL=http://{host}:{port}
    export ANTHROPIC_AUTH_TOKEN={key}
    export ANTHROPIC_MODEL={alias}
    export CLAUDE_CODE_ATTRIBUTION_HEADER=0
    export CLAUDE_CODE_MAX_CONTEXT_TOKENS=100000

  Prefer a file? Save the same values as .claude/settings.local.json in your folder.
  The dashboard's Setup page shows both ways, ready to copy."""


def cmd_setup(args: argparse.Namespace) -> int:
    settings.apply()  # keys saved from the dashboard count as set
    try:
        port = _port(args)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    known = catalog_module.load()
    print("Providers (set the key of any one; more keys means more free quota):\n")
    print(_setup_text(known, os.environ))
    print('\nSet a key in PowerShell with:  $env:NVIDIA_API_KEY = "your-key"')
    print("Mac/Linux:                      export NVIDIA_API_KEY=your-key\n")
    print(AGENT_SETTINGS.format(host=HOST, port=port, alias=ALIAS, key=PLACEHOLDER_API_KEY))
    print("\nThen start the gateway with:  llm-relay-kit serve")
    print("To test every model first:     llm-relay-kit check --tools")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    before = catalog_module.load().version
    version = catalog_module.refresh()
    if version:
        print(f"Updated the list of free providers: {before} -> {version}")
    else:
        print(f"The list of free providers is up to date ({before}).")
    return 0


class _AnyEnv(dict):
    """An environment in which every variable looks set."""

    def get(self, key, default=None):
        return "unused"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-relay-kit", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="write a config file")
    kind = init.add_mutually_exclusive_group()
    kind.add_argument("--demo", action="store_true", help="use the built-in fake provider")
    kind.add_argument("--free", action="store_true", help="set up popular free providers")
    init.add_argument("--config", default=DEFAULT_CONFIG_NAME)
    init.set_defaults(func=cmd_init)

    serve = commands.add_parser("serve", help="run the gateway on 127.0.0.1")
    serve.add_argument("--config", default=None, help=CONFIG_HELP)
    serve.add_argument("--port", type=int, default=None, help=PORT_HELP)
    serve.set_defaults(func=cmd_serve)

    show = commands.add_parser("show", help="print the receipt for a request")
    show.add_argument("request_id", nargs="?", help="default: the most recent request")
    show.add_argument("--config", default=None, help=CONFIG_HELP)
    show.set_defaults(func=cmd_show)

    quota = commands.add_parser("quota", help="show how much of each limit is used")
    quota.add_argument("--config", default=None, help=CONFIG_HELP)
    quota.set_defaults(func=cmd_quota)

    check = commands.add_parser("check", help="send each model one small request")
    check.add_argument("--tools", action="store_true", help="also test that it can call a tool")
    check.add_argument("--config", default=None, help=CONFIG_HELP)
    check.set_defaults(func=cmd_check)

    setup = commands.add_parser("setup", help="show which keys to get and how to set up your agent")
    setup.add_argument("--port", type=int, default=None, help=PORT_HELP)
    setup.set_defaults(func=cmd_setup)

    update = commands.add_parser("update", help="fetch the newest list of free providers")
    update.set_defaults(func=cmd_update)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
