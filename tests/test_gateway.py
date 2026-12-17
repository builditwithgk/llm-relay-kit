"""End-to-end tests: a real gateway on a real port, against the fake provider."""

from __future__ import annotations

import contextlib
import socket
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import openai
import pytest
import uvicorn
from fastapi import FastAPI, Request

from llm_relay_kit.app import create_app
from llm_relay_kit.config import Config


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def running(app: FastAPI, port: int) -> Iterator[str]:
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="critical", timeout_graceful_shutdown=1
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("test server did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@contextlib.contextmanager
def gateway(**provider) -> Iterator[str]:
    port = free_port()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config = Config.model_validate(
            {"provider": provider, "database": str(Path(folder) / "test.db")}
        )
        with running(create_app(config, port), port) as url:
            yield url


@pytest.fixture(scope="module")
def demo() -> Iterator[str]:
    with gateway(base_url="demo") as url:
        yield url


@pytest.fixture
def client(demo: str) -> Iterator[openai.OpenAI]:
    with openai.OpenAI(base_url=f"{demo}/v1", api_key="unused", max_retries=0) as sdk:
        yield sdk


def ask(client: openai.OpenAI, model: str, **kwargs):
    return client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "hello there"}], **kwargs
    )


def test_completion_through_the_openai_sdk(client):
    reply = ask(client, "fake-echo")
    assert reply.choices[0].message.content == "You said: hello there"


def test_streaming_through_the_openai_sdk(client):
    parts = [c.choices[0].delta.content or "" for c in ask(client, "fake-echo", stream=True)]
    assert "".join(parts) == "You said: hello there"


def test_models(client):
    assert "fake-echo" in [m.id for m in client.models.list()]


def test_rate_limit_is_passed_on_with_retry_after(client):
    with pytest.raises(openai.RateLimitError) as caught:
        ask(client, "fake-429")
    assert caught.value.response.headers["retry-after"] == "7"


def test_server_error_is_passed_on(client):
    with pytest.raises(openai.InternalServerError, match="fake server error"):
        ask(client, "fake-500")


@pytest.mark.parametrize("status_model", ["fake-429", "fake-500"])
def test_error_before_a_stream_starts_keeps_its_status(client, status_model):
    with pytest.raises(openai.APIStatusError) as caught:
        ask(client, status_model, stream=True)
    assert caught.value.status_code == int(status_model.removeprefix("fake-"))


def test_stream_cut_short_raises_in_the_sdk(client):
    stream = ask(client, "fake-drop", stream=True)
    with pytest.raises(openai.APIError, match="before the response was finished"):
        list(stream)


def test_provider_that_hangs_gives_504():
    port = free_port()
    slow = FastAPI()

    @slow.post("/v1/chat/completions")
    async def never():
        import asyncio

        await asyncio.sleep(3)

    with running(slow, port) as upstream:
        with gateway(base_url=f"{upstream}/v1", timeout_seconds=0.5) as url:
            response = httpx.post(f"{url}/v1/chat/completions", json={"model": "x"}, timeout=10)
    assert response.status_code == 504
    assert response.json()["error"]["type"] == "upstream_timeout"


def test_unreachable_provider_gives_an_error_not_a_crash():
    with gateway(base_url=f"http://127.0.0.1:{free_port()}/v1", timeout_seconds=2) as url:
        response = httpx.post(f"{url}/v1/chat/completions", json={"model": "x"}, timeout=15)
    # Linux and macOS refuse the connection at once; Windows may run into the timeout first.
    assert response.status_code in (502, 504)


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"messages": []}'])
def test_bad_requests_get_400(demo, body):
    response = httpx.post(
        f"{demo}/v1/chat/completions", content=body, headers={"content-type": "application/json"}
    )
    assert response.status_code == 400


def test_every_response_has_a_request_id(demo):
    first = httpx.get(f"{demo}/healthz").headers["x-request-id"]
    second = httpx.get(f"{demo}/healthz").headers["x-request-id"]
    assert first.startswith("req_") and first != second


def test_foreign_host_header_is_rejected(demo):
    response = httpx.get(f"{demo}/v1/models", headers={"host": "evil.example"})
    assert response.status_code == 400


def test_provider_gets_our_key_and_never_the_clients(monkeypatch):
    monkeypatch.setenv("TEST_PROVIDER_KEY", "provider-secret")
    seen: dict[str, str] = {}
    spy = FastAPI()

    @spy.post("/v1/chat/completions")
    async def capture(request: Request):
        seen.update(request.headers)
        return {"ok": True}

    port = free_port()
    with running(spy, port) as upstream:
        with gateway(base_url=f"{upstream}/v1", api_key_env="TEST_PROVIDER_KEY") as url:
            httpx.post(
                f"{url}/v1/chat/completions",
                json={"model": "x"},
                headers={"authorization": "Bearer client-secret"},
            )
    assert seen["authorization"] == "Bearer provider-secret"
    assert "client-secret" not in str(seen)
