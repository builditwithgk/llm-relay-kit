"""Command line: ``llm-relay-kit init``, ``serve``, ``show``, ``quota`` and ``check``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from . import __version__
from .app import create_app
from .check import run_check
from .config import DEFAULT_CONFIG_NAME, ConfigError, load_config
from .quota import describe_usage
from .receipts import describe, open_database

HOST = "127.0.0.1"
DEFAULT_PORT = 4141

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


FREE_CONFIG = """\
# llm-relay-kit: stack free quotas. Set the key for any one of these and it works;
# providers whose key is not set are skipped. Get the keys (free) from:
#   Groq        https://console.groq.com/keys         -> GROQ_API_KEY
#   Gemini      https://aistudio.google.com/apikey    -> GEMINI_API_KEY
#   OpenRouter  https://openrouter.ai/keys            -> OPENROUTER_API_KEY
#   NVIDIA NIM  https://build.nvidia.com              -> NVIDIA_API_KEY (may ask for a phone number)
#
# The models and limits below are a starting point from December 2026. Providers change
# both without notice: check your provider's console and edit them to match.
# Some free tiers use your prompts for training. Don't send private data through them.
providers:
  groq:
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    skip_if_no_key: true
  gemini:
    base_url: https://generativelanguage.googleapis.com/v1beta/openai
    api_key_env: GEMINI_API_KEY
    skip_if_no_key: true
  openrouter:
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    skip_if_no_key: true
    limits:                       # shared by all free models on the account
      requests_per_minute: 20
      requests_per_day: 50
  nvidia:
    base_url: https://integrate.api.nvidia.com/v1
    api_key_env: NVIDIA_API_KEY
    skip_if_no_key: true
    limits:                       # about 40 a minute, no daily cap published
      requests_per_minute: 40
  # ollama:                       # a local model as the last resort
  #   base_url: http://localhost:11434/v1
  #   timeout_seconds: 180
  # modal:                        # your own model on Modal, paid from the monthly credit
  #   base_url: https://YOUR-ENDPOINT.modal.run/v1
  #   headers_env:                # if the endpoint uses Modal proxy auth tokens
  #     Modal-Key: MODAL_KEY
  #     Modal-Secret: MODAL_SECRET
  #   timeout_seconds: 180        # a cold start can take a while
  #   limits:
  #     requests_per_day: 200     # also set a spending limit in Modal itself

models:
  coding:                         # this is the model name you give your coding agent
    # Tried in this order. Agents send 10,000+ tokens per request, so models with room
    # for that come first. A model too small for a request is skipped automatically.
    - {provider: nvidia, model: "nvidia/nemotron-3-ultra-550b-a55b"}
    - {provider: nvidia, model: "z-ai/glm-5.3-flash"}
    - {provider: openrouter, model: "z-ai/glm-5.3:free"}
    - {provider: openrouter, model: "nvidia/nemotron-3-ultra-550b-a55b:free"}
    - provider: gemini
      model: gemini-3.8-flash
      limits:                     # Google shows your real limits in AI Studio
        requests_per_minute: 5
        requests_per_day: 100
    - provider: groq              # fast, but only takes small requests on the free tier
      model: openai/gpt-oss-120b
      limits:
        requests_per_minute: 30
        requests_per_day: 1000
        tokens_per_minute: 8000
        tokens_per_day: 200000
    # - {provider: ollama, model: qwen3-coder}
    # - {provider: modal, model: your-model}

cooldown_seconds: 30
"""


def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.config)
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(DEMO_CONFIG if args.demo else FREE_CONFIG if args.free else STARTER_CONFIG)
    except FileExistsError:
        print(f"{path} already exists. Nothing was changed.", file=sys.stderr)
        return 1
    print(f"Wrote {path}")
    if not args.demo:
        print("Set your providers and key variables in that file first.")
    print("Start the gateway with: llm-relay-kit serve")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        config = load_config(Path(args.config))
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    for name, variables in config.skipped.items():
        print(f"Skipping {name}: {', '.join(variables)} is not set")
    print(f"llm-relay-kit {__version__}: OpenAI base URL is http://{HOST}:{args.port}/v1")
    engine = open_database(config.database)
    try:
        usage = describe_usage(config, engine, show_empty=False)
    finally:
        engine.dispose()
    if usage:
        print("Free quota used in the last 24 hours:")
        print(usage)
    uvicorn.run(create_app(config, args.port), host=HOST, port=args.port, log_level="warning")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    try:
        # Reading receipts needs no provider keys, so don't insist on them.
        config = load_config(Path(args.config), env=_AnyEnv())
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
        config = load_config(Path(args.config), env=_AnyEnv())
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    engine = open_database(config.database)
    try:
        print(describe_usage(config, engine))
    finally:
        engine.dispose()
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    try:
        config = load_config(Path(args.config))
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    for name, variables in config.skipped.items():
        print(f"Skipping {name}: {', '.join(variables)} is not set")
    engine = open_database(config.database)
    try:
        text, all_ok = run_check(config, engine, args.tools)
    finally:
        engine.dispose()
    print(text)
    return 0 if all_ok else 1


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
    serve.add_argument("--config", default=DEFAULT_CONFIG_NAME)
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.set_defaults(func=cmd_serve)

    show = commands.add_parser("show", help="print the receipt for a request")
    show.add_argument("request_id", nargs="?", help="default: the most recent request")
    show.add_argument("--config", default=DEFAULT_CONFIG_NAME)
    show.set_defaults(func=cmd_show)

    quota = commands.add_parser("quota", help="show how much of each limit is used")
    quota.add_argument("--config", default=DEFAULT_CONFIG_NAME)
    quota.set_defaults(func=cmd_quota)

    check = commands.add_parser("check", help="send each model one small request")
    check.add_argument("--tools", action="store_true", help="also test that it can call a tool")
    check.add_argument("--config", default=DEFAULT_CONFIG_NAME)
    check.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
