"""The gateway: an OpenAI-compatible API in front of the configured providers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, anthropic, dashboard, fake_provider, heal
from .auto import ALIAS
from .config import DEMO_BASE_URL, Config, Price, Provider, Target
from .quota import Ledger
from .receipts import Receipt, ReceiptWriter, open_database
from .router import Answer, Attempt, Cooldowns, Failure, error_body, is_context_overflow, route
from .sessions import StickyModels, conversation_key, estimate_tokens

log = logging.getLogger("llm_relay_kit")

#: How often the models in use are looked at, and how often their lists are fetched again.
CHECK_SECONDS = 1800
REFRESH_SECONDS = 6 * 3600
#: Never test again sooner than this, however many requests fail.
MIN_ROUND_SECONDS = 60

CONNECT_TIMEOUT_SECONDS = 10
DEMO_PATH = "/_demo/v1"
DONE_MARKER = b"[DONE]"
#: While a provider is quiet, a Messages stream still gets a ping this often.
PING_SECONDS = 10
#: After a reload, requests already streaming keep their old connections for this long.
RETIRE_SECONDS = 600
NO_PROVIDERS = (
    "No provider is set up yet. Open http://127.0.0.1:{port}/dashboard and paste a free API "
    "key, or set one in your environment (see: llm-relay-kit setup)."
)


def error_response(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse(error_body(message, kind), status_code=status)


class UsageReader:
    """Picks the token counts out of an SSE stream as it passes, if the provider sends them."""

    def __init__(self) -> None:
        self.usage: dict[str, Any] | None = None
        self._partial = b""

    def feed(self, chunk: bytes) -> None:
        *lines, self._partial = (self._partial + chunk).split(b"\n")
        for line in lines:
            if line.startswith(b"data:") and b'"usage"' in line:
                try:
                    usage = json.loads(line[5:]).get("usage")
                except (ValueError, AttributeError):
                    continue
                if isinstance(usage, dict):
                    self.usage = usage


def _usage_of(content: bytes) -> dict[str, Any] | None:
    try:
        usage = json.loads(content).get("usage")
    except (ValueError, AttributeError):
        return None
    return usage if isinstance(usage, dict) else None


def _tokens(usage: dict[str, Any] | None, key: str) -> int | None:
    value = (usage or {}).get(key)
    return value if isinstance(value, int) else None


def _cost(price: Price | None, input_tokens: int | None, output_tokens: int | None):
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * price.input + output_tokens * price.output) / 1_000_000


def _client_for(provider: Provider, port: int) -> httpx.AsyncClient:
    is_demo = provider.base_url == DEMO_BASE_URL
    headers = {name: os.environ[var] for name, var in provider.headers_env.items()}
    if key := provider.api_key():
        headers["authorization"] = f"Bearer {key}"
    return httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}{DEMO_PATH}" if is_demo else provider.base_url,
        headers=headers,
        timeout=httpx.Timeout(provider.timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS),
        # The demo provider is this same process; a system proxy must not get in the way.
        trust_env=not is_demo,
    )


def create_app(
    config: Config,
    port: int,
    reload: Callable[[], Config] | None = None,
    keep_healthy: bool = False,
) -> FastAPI:
    """The gateway. ``reload`` builds a fresh Config, so the dashboard can apply a new key.

    With ``keep_healthy``, models are tested and replaced in the background while it runs.
    """
    cooldowns = Cooldowns(config.cooldown_seconds)
    sticky = StickyModels(config.sticky_minutes * 60)
    health = heal.Health() if keep_healthy else None
    wake = asyncio.Event()

    def learn(attempts: list[Attempt]) -> None:
        if health is not None and heal.observe(config, attempts, health):
            wake.set()

    async def keep_models_working(app: FastAPI) -> None:
        refreshed = time.monotonic()
        while True:
            wake.clear()
            try:
                if reload is not None and time.monotonic() - refreshed > REFRESH_SECONDS:
                    refreshed = time.monotonic()
                    new = await asyncio.to_thread(reload)  # asks what is on offer now
                    cooldowns.reset()
                    await apply_config(new)
                    wake.clear()
                await heal.maintain(config, app.state.clients, app.state.ledger, health)
            except Exception as exc:
                # Only the kind of error: its text could contain something private.
                log.warning("could not check the models (%s)", type(exc).__name__)
            await asyncio.sleep(MIN_ROUND_SECONDS)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(wake.wait(), CHECK_SECONDS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = open_database(config.database)
        app.state.engine = engine
        app.state.ledger = Ledger(config, engine)
        app.state.retired = []
        writer = ReceiptWriter(engine)
        app.state.writer = writer
        try:
            async with AsyncExitStack() as stack:
                app.state.stack = stack
                app.state.clients = {
                    name: await stack.enter_async_context(_client_for(provider, port))
                    for name, provider in config.providers.items()
                }
                keeper = (
                    asyncio.create_task(keep_models_working(app)) if health is not None else None
                )
                try:
                    yield
                finally:
                    if keeper is not None:
                        keeper.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await keeper
        finally:
            for _, old in app.state.retired:
                await old.aclose()
            writer.close()

    app = FastAPI(title="llm-relay-kit", version=__version__, lifespan=lifespan)
    # No client auth yet, so only answer to local hostnames (blocks DNS rebinding).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    if any(p.base_url == DEMO_BASE_URL for p in config.providers.values()):
        app.include_router(fake_provider.router, prefix=DEMO_PATH)

    async def apply_config(new: Config) -> None:
        """Switch to a new set of providers while running."""
        nonlocal config
        stack = AsyncExitStack()
        try:
            clients = {
                name: await stack.enter_async_context(_client_for(provider, port))
                for name, provider in new.providers.items()
            }
        except BaseException:
            await stack.aclose()
            raise
        app.state.ledger = Ledger(new, app.state.engine)
        app.state.clients = clients
        config = new
        now = time.monotonic()
        app.state.retired.append((now, app.state.stack))
        app.state.stack = stack
        keep = []
        for since, old in app.state.retired:
            if now - since > RETIRE_SECONDS:
                await old.aclose()
            else:
                keep.append((since, old))
        app.state.retired = keep
        wake.set()  # new providers or models: test them

    dashboard.add_routes(
        app,
        config=lambda: config,
        cooldowns=cooldowns,
        port=port,
        reload=reload,
        apply=apply_config,
    )

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = f"req_{uuid.uuid4().hex}"
        response = await call_next(request)
        response.headers["x-request-id"] = request.state.request_id
        return response

    def record(
        request_id: str,
        model: str,
        stream: bool,
        started: float,
        attempts: list[Attempt],
        outcome: str,
        status: int,
        target: Target | None = None,
        usage: dict[str, Any] | None = None,
        estimated_tokens: int = 0,
    ) -> None:
        input_tokens = _tokens(usage, "prompt_tokens")
        output_tokens = _tokens(usage, "completion_tokens")
        price = config.prices.get(str(target)) if target else None
        if target:
            counted = (input_tokens or 0) + (output_tokens or 0)
            # Not every provider reports usage. Counting the prompt beats counting nothing.
            app.state.ledger.add_tokens(target, counted or estimated_tokens)
        app.state.writer.add(
            Receipt(
                id=request_id,
                requested_model=model,
                stream=stream,
                outcome=outcome,
                status=status,
                duration_ms=round((time.perf_counter() - started) * 1000),
                attempts=attempts,
                served_by=str(target) if target else None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=_cost(price, input_tokens, output_tokens),
            )
        )

    async def relay_stream(answer: Answer, finish) -> AsyncIterator[bytes]:
        """Pass the provider's events through, and say so if the stream is cut short."""
        usage = UsageReader()
        tail = answer.held[-64:]
        outcome = "client_disconnected"
        problem: str | None = None
        try:
            usage.feed(answer.held)
            yield answer.held
            try:
                async for chunk in answer.rest:
                    usage.feed(chunk)
                    tail = (tail + chunk)[-64:]
                    yield chunk
            except httpx.TimeoutException:
                problem = "The provider stopped sending data before the response was finished."
            except httpx.HTTPError:
                problem = "The connection to the provider broke before the response was finished."
            else:
                if DONE_MARKER not in tail:
                    problem = "The provider closed the stream before the response was finished."
            outcome = "stream_interrupted" if problem else "ok"
            if problem:
                event = json.dumps(error_body(problem, "upstream_stream_error"))
                # The leading blank line ends any half-written event from the provider.
                yield f"\n\ndata: {event}\n\n".encode()
        finally:
            finish(outcome, usage.usage)
            await asyncio.shield(answer.response.aclose())

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/models")
    async def models() -> Response:
        if not config.providers:
            return JSONResponse({"object": "list", "data": []})
        if config.models or len(config.providers) > 1:
            data = [
                {"id": alias, "object": "model", "created": 0, "owned_by": "llm-relay-kit"}
                for alias in config.models
            ]
            return JSONResponse({"object": "list", "data": data})
        client: httpx.AsyncClient = next(iter(app.state.clients.values()))
        try:
            upstream = await client.get("/models")
        except httpx.TimeoutException:
            return error_response(504, "The provider did not answer in time.", "upstream_timeout")
        except httpx.HTTPError:
            return error_response(502, "Could not reach the provider.", "upstream_unreachable")
        return Response(upstream.content, upstream.status_code, media_type="application/json")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        # Requiring this header means a web page cannot quietly spend your quota: browsers
        # ask permission (a CORS preflight) before sending it to another origin.
        media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if media_type != "application/json":
            return error_response(415, "Send the request as application/json.", "invalid_request")
        try:
            body = await request.json()
        except ValueError:
            return error_response(400, "The request body is not valid JSON.", "invalid_request")
        if not isinstance(body, dict) or not isinstance(body.get("model"), str):
            return error_response(
                400, "The request body must be a JSON object with a 'model'.", "invalid_request"
            )

        if not config.providers:
            return error_response(503, NO_PROVIDERS.format(port=port), "no_providers")
        model: str = body["model"]
        stream = body.get("stream") is True
        request_id: str = request.state.request_id
        started = time.perf_counter()

        targets = config.resolve(model)
        if targets is None:
            record(request_id, model, stream, started, [], "failed", 404)
            return error_response(
                404,
                f"Unknown model {model!r}. Use an alias from the config, or provider/model.",
                "model_not_found",
            )

        tokens = estimate_tokens(body)
        conversation = conversation_key(body)
        result, attempts = await route(
            targets,
            app.state.clients,
            cooldowns,
            app.state.ledger,
            body,
            stream,
            tokens,
            sticky.get(conversation),
        )
        learn(attempts)

        if not isinstance(result, Answer):
            record(request_id, model, stream, started, attempts, "failed", result.status)
            return Response(result.body, result.status, result.headers)

        target, upstream = result.target, result.response
        sticky.remember(conversation, target)
        headers = {"x-relay-served-by": str(target)}
        if content_type := upstream.headers.get("content-type"):
            headers["content-type"] = content_type

        if not stream:
            record(
                request_id,
                model,
                stream,
                started,
                attempts,
                "ok",
                upstream.status_code,
                target,
                _usage_of(upstream.content),
                tokens,
            )
            return Response(upstream.content, upstream.status_code, headers)

        def finish(outcome: str, usage: dict[str, Any] | None) -> None:
            record(
                request_id,
                model,
                stream,
                started,
                attempts,
                outcome,
                upstream.status_code,
                target,
                usage,
                tokens,
            )

        return StreamingResponse(
            relay_stream(result, finish),
            upstream.status_code,
            headers,
            background=BackgroundTask(upstream.aclose),
        )

    # ------------------------------------------------------------ Anthropic Messages API

    def messages_error(status: int, message: str, headers: dict[str, str] | None = None):
        return JSONResponse(anthropic.error_body(status, message), status, headers)

    def messages_targets(model: str) -> list[Target] | None:
        # Claude Code asks for Claude model names unless told otherwise. Those mean "use
        # whatever is set up", so the user need not configure model names in their agent.
        if model.lower().startswith("claude") and model not in config.models and config.models:
            return list(
                config.models[ALIAS if ALIAS in config.models else next(iter(config.models))]
            )
        return config.resolve(model)

    def messages_failure(result: Failure, tokens: int, targets: list[Target]) -> Response:
        status = result.status
        message = anthropic.message_of(result.body) or "The provider returned an error."
        if status == 413 or is_context_overflow(status, result.body):
            # In the words Claude Code recognises, so it shortens the conversation and retries.
            known = [c for t in targets if (c := app.state.ledger.capacity(t)) is not None]
            limit = max(known) if known else max(tokens - 1, 1)
            message, status = f"prompt is too long: {tokens} tokens > {limit} maximum", 400
        headers = {k: v for k, v in result.headers.items() if k == "retry-after"}
        return messages_error(status, message, headers)

    async def messages_body(request: Request) -> tuple[dict[str, Any] | None, Response | None]:
        media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if media_type != "application/json":
            return None, messages_error(415, "Send the request as application/json.")
        try:
            body = await request.json()
        except ValueError:
            return None, messages_error(400, "The request body is not valid JSON.")
        if not isinstance(body, dict) or not isinstance(body.get("model"), str):
            return None, messages_error(
                400, "The request body must be a JSON object with a 'model'."
            )
        return body, None

    async def relay_messages(answer: Answer, translator: anthropic.StreamTranslator, finish):
        """Send the provider's answer on as Messages events, with pings while it is quiet."""
        outcome = "client_disconnected"
        problem: str | None = None
        pending: asyncio.Future | None = None
        try:
            for event in translator.start() + translator.feed(answer.held):
                yield event
            chunks = answer.rest.__aiter__()
            while True:
                pending = asyncio.ensure_future(chunks.__anext__())
                while not (await asyncio.wait({pending}, timeout=PING_SECONDS))[0]:
                    yield anthropic.PING
                try:
                    chunk = pending.result()
                except StopAsyncIteration:
                    break
                except httpx.TimeoutException:
                    problem = "The provider stopped sending data before the response was finished."
                    break
                except httpx.HTTPError:
                    problem = (
                        "The connection to the provider broke before the response was finished."
                    )
                    break
                for event in translator.feed(chunk):
                    yield event
            pending = None
            if not problem and not translator.done:
                problem = "The provider closed the stream before the response was finished."
            outcome = "stream_interrupted" if problem else "ok"
            for event in translator.error(502, problem) if problem else translator.finish():
                yield event
        finally:
            if pending is not None and not pending.done():
                pending.cancel()
            finish(outcome, translator.usage)
            await asyncio.shield(answer.response.aclose())

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        body, problem = await messages_body(request)
        if problem is not None:
            return problem
        if not config.providers:
            return messages_error(503, NO_PROVIDERS.format(port=port))
        model: str = body["model"]
        try:
            converted = anthropic.to_openai(body, config.max_output_tokens)
        except anthropic.InvalidRequest as exc:
            return messages_error(400, str(exc))
        stream = converted.get("stream") is True
        request_id: str = request.state.request_id
        started = time.perf_counter()

        targets = messages_targets(model)
        if targets is None:
            record(request_id, model, stream, started, [], "failed", 404)
            return messages_error(404, f"Unknown model {model!r}.")

        tokens = estimate_tokens(converted)
        conversation = conversation_key(converted)
        result, attempts = await route(
            targets,
            app.state.clients,
            cooldowns,
            app.state.ledger,
            converted,
            stream,
            tokens,
            sticky.get(conversation),
        )
        learn(attempts)
        if not isinstance(result, Answer):
            record(request_id, model, stream, started, attempts, "failed", result.status)
            return messages_failure(result, tokens, targets)

        target, upstream = result.target, result.response
        sticky.remember(conversation, target)
        headers = {"x-relay-served-by": str(target)}

        if not stream:
            try:
                answer = json.loads(upstream.content)
                payload = anthropic.from_openai(answer, model)
            except (ValueError, AttributeError):
                record(request_id, model, stream, started, attempts, "failed", 502, target)
                return messages_error(502, "The provider's answer could not be read.")
            record(
                request_id, model, stream, started, attempts, "ok", 200, target,
                _usage_of(upstream.content), tokens,
            )  # fmt: skip
            return JSONResponse(payload, 200, headers)

        def finish(outcome: str, usage: dict[str, Any] | None) -> None:
            record(
                request_id, model, stream, started, attempts, outcome, 200, target, usage, tokens
            )  # fmt: skip

        translator = anthropic.StreamTranslator(model, tokens)
        headers["cache-control"] = "no-cache"
        return StreamingResponse(
            relay_messages(result, translator, finish),
            200,
            headers,
            media_type="text/event-stream",
            background=BackgroundTask(upstream.aclose),
        )

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        body, problem = await messages_body(request)
        if problem is not None:
            return problem
        try:
            return JSONResponse({"input_tokens": anthropic.count_tokens(body)})
        except anthropic.InvalidRequest as exc:
            return messages_error(400, str(exc))

    return app
