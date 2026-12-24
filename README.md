# llm-relay-kit

[![CI](https://github.com/builditwithgk/llm-relay-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/builditwithgk/llm-relay-kit/actions/workflows/ci.yml) [MIT licence](https://github.com/builditwithgk/llm-relay-kit/blob/main/LICENSE) · Python 3.12+ · runs on Windows, macOS and Linux

Keep coding when your free quota runs out. Point your coding agent at llm-relay-kit and it switches between your free models automatically: when one hits its limit or fails, the next one answers. It runs on your machine, as one process with one SQLite file.

> **Early release (0.1.2).** Automatic setup, switching, free-quota tracking, tool calls, receipts, a local dashboard (where you can also add your own OpenAI-compatible provider) and an Anthropic-compatible endpoint for Claude Code are built. Cline, Kilo Code and Claude Code have each been tried end to end on real free models (NVIDIA, OpenRouter). Longer tasks, and Gemini and Groq as the first choice, have had less testing. Masking of secrets in prompts is planned and not built. Install it with `pip install llm-relay-kit`.

## Try the switching without an API key

You need Python 3.12 or newer.

```bash
pip install llm-relay-kit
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

## Quick start: a coding agent on free quotas

You need Python 3.12 or newer.

```bash
pip install llm-relay-kit
llm-relay-kit setup        # shows where to get free keys, and how to set up your agent
```

1. Get a free key from any one of the providers `setup` lists ([NVIDIA NIM](https://build.nvidia.com), [OpenRouter](https://openrouter.ai/keys), [Gemini](https://aistudio.google.com/apikey), [Groq](https://console.groq.com/keys)) and set it in your terminal, for example `export NVIDIA_API_KEY=...` (PowerShell: `$env:NVIDIA_API_KEY = "..."`). More keys means more free quota. Or skip this step and paste the key into the dashboard once the gateway is running (step 2).
2. Start it. There is no config file to write:

   ```bash
   llm-relay-kit serve
   ```

3. In Cline or Kilo Code, open the settings and choose:

   | Setting | Value |
   |---|---|
   | API provider | OpenAI Compatible |
   | Base URL | `http://127.0.0.1:4141/v1` |
   | API key | `api-key-llm-relay-kit` (any text works; it is not checked) |
   | Model ID | `coding-with-llm-relay-kit` |

4. Give it a small task. `llm-relay-kit show` says which model answered, and `llm-relay-kit quota` says what is left today.

Before a long task, run `llm-relay-kit check --tools`. It sends each model one small request and tells you which are broken, out of quota or unable to call tools. It uses one request of each model's quota.

### Names to type, and the old ones

The automatic model is called `coding-with-llm-relay-kit` and the API key you type in the agent is `api-key-llm-relay-kit`. The key is never checked; agents only insist on having one. If you set an agent up with the earlier name, `coding`, it keeps working: that name is still accepted and means the same model. A `coding` model you wrote yourself in a config file is left as it is.

### Changing the port

The gateway listens on port 4141. If something else on your computer uses it, choose another port (1024 to 65535) in any of these ways. The first one that applies wins:

1. `llm-relay-kit serve --port 5000`
2. the environment variable `LLM_RELAY_KIT_PORT=5000`
3. the **Port** box on the dashboard's Setup page, which remembers your choice for next time (it takes effect the next time you start the gateway)

After changing the port, use the new address in your agent: `http://127.0.0.1:5000/v1` for Cline and Kilo Code, `http://127.0.0.1:5000` for Claude Code. `llm-relay-kit setup` and the dashboard's Setup page print the right values for the port in use. If the port is already taken, `serve` says so and exits instead of failing later.

## Dashboard

Open `http://127.0.0.1:4141/dashboard` while the gateway runs. It has two pages:

- **Usage**: requests, how many were answered, how often it had to use a fallback, tokens, the free quota left per provider, requests over time, which model answered, what went wrong, and the latest requests with every model that was tried. It refreshes every few seconds. A collapsed cost estimate is there for people who pay an API by the token: enter the paid model's price per million input and output tokens to see what the traffic would have cost (the prices stay in your browser). If you are on a flat monthly plan, ignore it.
- **Setup**: paste a free API key for any provider, and it is used straight away, with no restart. It also shows the exact settings to copy into Cline, Kilo Code and Claude Code. Starting the gateway with no key at all is fine: it starts anyway and points you here.

How keys are handled:

- A key you paste is saved in `keys.json` in `~/.llm-relay-kit` (your user folder; on Mac and Linux it is readable only by you). It is used only to talk to that provider. It is not stored anywhere else, and the page only ever shows the last four characters.
- A key set in your environment always takes priority, and the page says so instead of overwriting it.
- Everything answers to this computer only. The page loads nothing from the internet, and only requests from the dashboard itself can change a key, so another web page you have open cannot.
- Usage numbers come from the receipts, which hold no prompts and no answers.

## It looks after itself

Free tiers change every few weeks. You should not have to keep up with them.

- **Models come from the providers' own lists.** At start-up, and every few hours, it asks each provider what it offers now. The names in the package only decide what to try first, so a model it has never heard of can still be used.
- **Models are tested, not assumed.** While it runs, it sends the models in use a tiny tool-call request. One that fails is replaced by the next that passes, and a model with an unfamiliar name is used only after it passes. What it learns is kept in `health.json`, so a restart does not test everything again. This uses a little of your free quota: at most 12 tests per provider per day.
- **The list of providers and usual limits updates itself.** A copy ships with the package. A newer one is fetched from this project's repository when there is one (about 3 seconds at most, nothing is sent). `llm-relay-kit update` does it on demand, and `LLM_RELAY_KIT_NO_UPDATE=1` turns it off.
- **A model that stops working is left alone.** If a provider says a model no longer exists, it is skipped for 6 hours. A refused key or missing credit, for an hour. A model that keeps failing rests longer each time (up to an hour), and returns on its own when it works again. Each of these prints a one-line warning saying why.
- **Limits are learned from the providers' answers.** If a provider says in its rate-limit headers that quota is used up, that model is left alone until the reset time it gives. (This follows the common `x-ratelimit-*` headers. It has not been checked against every provider.)
- **A local Ollama server is used as a last resort** if it is running.

What it does for an agent:

- **Switches** to the next model on a rate limit, an outage, a bad key, a removed model, or a broken tool call.
- **Skips models that are too small** for the request, before calling them.
- **Keeps a task on one model.** After a switch, the task stays with the new model for as long as it keeps answering (`sticky_minutes`, default 30).

Testing and replacing cannot create free quota: if every free model you have access to is down or used up, requests will fail until one returns or you add another provider. Testing may also call a paid model if your key is on a billed account.

A single task can take dozens of requests, so a free daily quota can be gone in one or two tasks. Free models are also weaker than paid ones, and some free tiers use your prompts for training. Don't send private code through them.

**NVIDIA's free API is for testing and evaluation only, not production.** Its [trial terms](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf) also say what you send may be used to improve NVIDIA products, and forbid confidential or sensitive data. Read each provider's terms before you use its key.

### Claude Code

llm-relay-kit also speaks Anthropic's Messages API (`/v1/messages`), which is what Claude Code uses. Start the gateway as above, then set these in the terminal you start Claude Code from (PowerShell shown; `llm-relay-kit setup` prints both shells):

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:4141"
$env:ANTHROPIC_AUTH_TOKEN = "api-key-llm-relay-kit"
$env:ANTHROPIC_MODEL = "coding-with-llm-relay-kit"
$env:CLAUDE_CODE_ATTRIBUTION_HEADER = "0"        # keeps Claude Code's tracking block out of the prompt
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "100000"   # tells Claude Code the real size of the models' memory
claude
```

Those lines only last for that terminal window. To keep them for one folder instead, save the same values as a settings file, `.claude/settings.local.json` in that folder (the dashboard's Setup page has it ready to copy):

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:4141",
    "ANTHROPIC_AUTH_TOKEN": "api-key-llm-relay-kit",
    "ANTHROPIC_MODEL": "coding-with-llm-relay-kit",
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "100000"
  }
}
```

Claude Code started from any other folder is not affected. (The Claude desktop app does not read either of these; it has its own third-party inference setting, which changes the whole app, so don't use it for a test.)

Switching, quota tracking and receipts work the same as for Cline. Things to know:

- **Free models are much weaker than Claude.** Claude Code will run, but expect it to feel different from Claude Code on Sonnet or Opus. It sends long prompts and relies on tool calls, so some free models will struggle.
- **It uses quota quickly.** Every turn carries the whole conversation, plus tool definitions. Providers with small free limits (Groq's token limit, for example) are skipped automatically when a request is too big for them.
- **A conversation that is too long for every model** is reported in the words Claude Code recognises, so it shortens the conversation and tries again.
- **Left out on purpose:** thinking settings, prompt-caching markers, and tools that Anthropic runs for itself (such as web search). Tools Claude Code runs on your machine work as usual.
- Any model name starting with `claude` is treated as `coding-with-llm-relay-kit`, so Claude Code's background requests go to the same place even if you don't set every model variable.

### Adding another provider

NVIDIA, OpenRouter, Gemini and Groq only need a key. For any other service that speaks the OpenAI format (Cerebras, Mistral, a paid API, your own vLLM), open the dashboard's **Setup** page and use **Add another provider**: a name, the API address (usually ending in `/v1`), the key if it has one, and the models (**Fetch model list** shows what it offers). It works straight away, with no file and no restart, and is tried after the built-in providers. Run `llm-relay-kit check --tools` to see whether its models can call tools, which coding agents need.

Know what you are adding: your prompts and that key go to the address you type, and a paid provider will charge you once the free ones are out. Only `https` addresses are accepted, or `http` on your own computer. Remove it on the same page, which also forgets its key.

### Changing the automatic choice

You rarely need to. If you do, run `llm-relay-kit init --free`. It writes a short `llm-relay-kit.yaml` containing `auto: true`. Add a `models:` section to it, and what you write replaces the automatic choice for that model name. Any provider you list there is used as well as the automatic ones.

## Limits and quota

Each provider or model can have limits, either in your own config or from the built-in list:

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
- The built-in limits are cautious guesses from public pages. Providers change them without notice.

## Use any providers, with your own config

Run `llm-relay-kit init` (in a folder without a config yet) and edit `llm-relay-kit.yaml`. With a config file and no `auto: true`, nothing is chosen for you:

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

client = OpenAI(base_url="http://127.0.0.1:4141/v1", api_key="api-key-llm-relay-kit")
client.chat.completions.create(model="smart", messages=[{"role": "user", "content": "hello"}])
```

A client can also name a target directly, as `groq/llama-3.3-70b-versatile`.

## How failover works

- The next target is tried on a timeout, a connection failure, a 5xx, and on 401, 402, 403, 404, 413 or 429, which usually mean a problem with that key or model. Other 4xx errors, such as an invalid request, are returned at once.
- For a stream, the next target is tried only if nothing of the answer has arrived yet. Once the first words are on their way, a failure becomes an error event, because switching would splice two models' answers together.
- A target that fails is skipped for `cooldown_seconds` (doubling each time it fails again, up to an hour), or for as long as the provider's `Retry-After` header says (up to an hour). If every target is cooling down, they are all tried anyway.
- A model the provider says does not exist is skipped for 6 hours, and a refused key for an hour. A broken tool call (Groq's `tool_use_failed`, for example) moves to the next model with no cooldown.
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
- Free models are weaker than paid ones, free quotas are small (one agent task can use dozens of requests), and some free tiers use prompts for training. See [SECURITY.md](https://github.com/builditwithgk/llm-relay-kit/blob/main/SECURITY.md) for what is and isn't stored.

## Develop and contribute

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

See [CONTRIBUTING.md](https://github.com/builditwithgk/llm-relay-kit/blob/main/CONTRIBUTING.md). The most useful thing you can send is a report that a free model or limit changed: open the "A provider or model broke" issue and paste `llm-relay-kit check --tools`.

## License

MIT. Built by [Scaleup Solutions](https://scaleup-solutions.in/).
