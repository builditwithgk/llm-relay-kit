"""A provider that refuses the model's earlier reasoning text must not end the task."""

from __future__ import annotations

import json

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from test_gateway import free_port, running

from llm_relay_kit.app import create_app
from llm_relay_kit.config import Config, Provider, Target
from llm_relay_kit.router import without_reasoning

REFUSED = json.dumps(
    {"error": {"message": "'messages.3' : property 'reasoning_content' is unsupported"}}
).encode()
REQUEST = {
    "model": "m",
    "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok", "reasoning_content": "thinking", "tool_calls": [1]},
    ],
}


def test_only_the_reasoning_is_removed():
    cleaned = without_reasoning(400, REFUSED, REQUEST)
    assert cleaned["messages"][1] == {"role": "assistant", "content": "ok", "tool_calls": [1]}
    assert cleaned["messages"][0] == REQUEST["messages"][0]
    assert "reasoning_content" in REQUEST["messages"][1]  # the original is untouched


def test_nothing_is_retried_for_other_errors():
    assert without_reasoning(400, b"bad temperature", REQUEST) is None
    assert without_reasoning(429, REFUSED, REQUEST) is None
    assert without_reasoning(400, REFUSED, {"messages": [{"role": "user", "content": "x"}]}) is None


def test_the_gateway_retries_the_same_model_without_it():
    seen = []
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        seen.append(body)
        if any("reasoning_content" in m for m in body["messages"]):
            return JSONResponse(json.loads(REFUSED), 400)
        reply = {"role": "assistant", "content": "done"}
        return {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": reply, "finish_reason": "stop"}],
        }

    upstream, port = free_port(), free_port()
    config = Config(
        providers={"picky": Provider(base_url=f"http://127.0.0.1:{upstream}/v1")},
        models={"m": [Target(provider="picky", model="x")]},
        database=":memory:",
    )
    with running(app, upstream), running(create_app(config, port), port) as url:
        answer = httpx.post(f"{url}/v1/chat/completions", json=REQUEST, timeout=20)
    assert answer.status_code == 200
    assert answer.json()["choices"][0]["message"]["content"] == "done"
    assert len(seen) == 2
