# llm-relay-kit

Keep coding when your free quota runs out. Point your coding agent at llm-relay-kit and it switches between your free models automatically: when one hits its limit or fails, the next one answers. It runs on your machine, as one process with one SQLite file.

> **Work in progress.** Switching, free-quota tracking, tool calls and receipts are built and tested against simulated providers. Cline and Kilo Code have both been tried end to end against OpenRouter's free models. Claude Code support, the dashboard and masking are not built yet. It is not on PyPI yet.

## Try it without an API key

You need Python 3.12 or newer. From a clone of this repo:

```bash
pip install -e .
llm-relay-kit init --demo
llm-relay-kit serve
```

In another terminal, ask for the model `primary-down`. Its first provider always fails:

```bash
curl http://127.0.0.1:4141/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{"model": "primary-down", "messages": [{"role": "user", "content": "hello"}]}'
```

You still get an answer. Now see why:

```console
$ llm-relay-kit show
Request    req_5b0e...
Asked for  primary-down
Result     ok, HTTP 200, 24 ms
Served by  backup/fake-echo
Attempts
  1. primary/fake-500  http_500  11 ms
  2. backup/fake-echo  ok         9 ms
```

(Output shortened.) The demo config has five models to try: `healthy`, `primary-down`, `primary-slow`, `all-down` and `free-tier` (3 requests a minute, then the backup takes over).

## Use it with Cline or Kilo Code

1. Get a free key from [OpenRouter](https://openrouter.ai/keys) or [NVIDIA NIM](https://build.nvidia.com). Gemini and Groq keys can be added too.
2. Create the config and start the gateway:

   ```bash
   llm-relay-kit init --free
   export OPENROUTER_API_KEY=...     # PowerShell: $env:OPENROUTER_API_KEY = "..."
   llm-relay-kit serve
   ```

3. In Cline or Kilo Code, open the settings and choose:

   | Setting | Value |
   |---|---|
   | API provider | OpenAI Compatible |
   | Base URL | `http://127.0.0.1:4141/v1` |
   | API key | anything, for example `unused` |
   | Model ID | `coding` |

4. Give it a small task. To see which model answered, run `llm-relay-kit show`. To see what is left today, run `llm-relay-kit quota`.

Before a long task, run `llm-relay-kit check --tools`. It sends each model one small request and tells you which are broken, renamed, out of quota or unable to call tools. It uses one request of each model's quota.

What it does for an agent:

- **Switches** to the next model on a rate limit, an outage, a bad key or a removed model.
- **Skips models that are too small** for the request, before calling them.
- **Keeps a task on one model.** After a switch, the task stays with the new model for as long as it keeps answering (`sticky_minutes`, default 30).

A single task can take dozens of requests, so a free daily quota can be gone in one or two tasks. Free models are also weaker than paid ones.

## Stack free quotas

`init --free` writes a config for NVIDIA NIM, OpenRouter, Gemini and Groq. Set the keys you have; providers without a key are skipped. Each provider or model can have limits:

```yaml
limits:
  requests_per_minute: 30
  requests_per_day: 1000
  tokens_per_minute: 8000
  tokens_per_day: 200000
  max_request_tokens: 30000   # skip this one for prompts bigger than this
```

- A target at one of its limits is skipped without being called. If all are, the client gets a 429 with `Retry-After`.
- Limits on a provider are shared by all its models. Limits on a target apply to that model.
- "Per day" is the last 24 hours. Counts are saved and survive a restart.
- Requests count when sent, even if they fail. Request sizes are estimated. If a provider doesn't report usage, the estimate is counted.
- `llm-relay-kit quota` shows what you have used and what is left. `llm-relay-kit serve` prints the same when it starts.

The limits in the generated file are a starting point. Providers change them without notice, so check your provider's console. Some free tiers use your prompts for training.

## Use any providers

Run `llm-relay-kit init` (in a folder without a config yet) and edit `llm-relay-kit.yaml`:

```yaml
providers:
  openai:
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY   # the name of the environment variable, not the key
  groq:
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY

models:
  smart:                          # tried in this order
    - {provider: openai, model: gpt-4o-mini}
    - {provider: groq, model: llama-3.3-70b-versatile}

cooldown_seconds: 30

prices:                           # optional, USD per million tokens
  openai/gpt-4o-mini: {input: 0.15, output: 0.60}
```

Then point any OpenAI client at it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:4141/v1", api_key="unused")
client.chat.completions.create(model="smart", messages=[{"role": "user", "content": "hello"}])
```

A client can also name a target directly, as `groq/llama-3.3-70b-versatile`.

## How failover works

- The next target is tried on a timeout, a connection failure, a 5xx, and on 401, 402, 403, 404, 413 or 429, which usually mean a problem with that key or model. Other 4xx errors, such as an invalid request, are returned at once.
- For a stream, the next target is tried only if nothing of the answer has arrived yet. Once the first words are on their way, a failure becomes an error event, because switching would splice two models' answers together.
- A target that fails is skipped for `cooldown_seconds`, or for as long as the provider's `Retry-After` header says (up to an hour). If every target is cooling down, they are all tried anyway.
- If a conversation is too long for one model (a 400 saying so), the next, larger model gets it. That model is not put on cooldown, because a shorter task may suit it fine.
- `timeout_seconds` is per target: for a stream it is the time allowed until the first words arrive.

## Receipts

Every response has an `X-Request-Id` header. `llm-relay-kit show <id>` prints that request, and `llm-relay-kit show` prints the latest one.

- Stored: model asked for, every attempt, who answered, status, duration, and token counts and cost when known.
- Not stored: prompts, answers, provider error messages, keys.
- Token counts appear only if the provider reports them. For streams, many providers need `stream_options: {"include_usage": true}` in the request.
- Receipts are written by a background thread. If the process is killed, the last few may be missing.

## Current limits

- Listens on `127.0.0.1` only. There is no client authentication yet, so don't expose it.
- One process. Cooldowns and which task is on which model are held in memory and reset on restart.

## Develop

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT. Built by [Scaleup Solutions](https://scaleup-solutions.in/).
