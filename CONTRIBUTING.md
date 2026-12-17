# Contributing to llm-relay-kit

Thanks for helping. This is a small project with one goal: **a coding agent keeps working on free tokens.** A change that doesn't serve that goal will probably be turned down, however good it is.

## The quickest way to help: tell us what broke

Free providers change their models and limits all the time. If a model stopped working, or a limit is wrong, open a **"A provider or model broke"** issue and paste the output of:

```bash
llm-relay-kit check --tools
llm-relay-kit show
```

Never paste an API key. Everything the tool prints is safe to share; if you are unsure, look before you paste.

## Fixing the list of free providers

The built-in list of providers, their limits and the model names we prefer lives in one file: [`src/llm_relay_kit/catalog.json`](src/llm_relay_kit/catalog.json). Most fixes are a one-line change there. Running installs fetch the newest copy of this file from GitHub, so a merged fix reaches users without a new release.

When you change it, please say where you got the number (the provider's own page is best) and run `llm-relay-kit check --tools` with a real key if you have one.

## Setting up for development

You need Python 3.12 or newer.

```bash
git clone https://github.com/builditwithgk/llm-relay-kit
cd llm-relay-kit
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ruff check .
pytest -q
```

The tests need no API keys and no internet: they run the gateway against small fake providers on your own machine. The full run takes a few minutes.

## What a good change looks like

- **A test goes with it.** Behaviour you can see from outside (a request in, an answer or an error out) is tested through the real gateway, as in `tests/test_failover.py`. Look at the existing tests for the pattern.
- **`ruff check .` is clean** and the code is formatted with `ruff format`.
- **Nothing the user has to maintain.** A feature that makes people edit model names or limits by hand goes against the main design rule.
- **Free and local first.** No feature that needs a paid service, an account with us, or a server we run.
- **No secrets, ever.** Not in code, tests, issues or screenshots. Test keys are obviously fake.
- **Small and plain.** Prefer the smaller change. Explain *why* in the pull request.

## Good first issues

Look for the [`good first issue`](https://github.com/builditwithgk/llm-relay-kit/labels/good%20first%20issue) label. Adding a new free provider to the catalog is a good first change: if it speaks the OpenAI format, it is mostly one entry in `catalog.json` and a test.

## Questions and ideas

Use [Discussions](https://github.com/builditwithgk/llm-relay-kit/discussions) for questions and ideas, and Issues for bugs. For a security problem, see [SECURITY.md](SECURITY.md) and don't open a public issue.

Built by [Scaleup Solutions](https://scaleup-solutions.in/).
