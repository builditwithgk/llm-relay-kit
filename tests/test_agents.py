"""What a coding agent needs: tool calls, size-aware routing, one model per task.

The providers here are scripted stand-ins, so the tests can decide who fails and when.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import openai
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from test_gateway import free_port, running

from llm_relay_kit.app import create_app
from llm_relay_kit.config import Config, Target
from llm_relay_kit.sessions import StickyModels, conversation_key, estimate_tokens

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Replace a file's contents",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            },
        },
    }
]


@dataclass
class Script:
    """One scripted provider. Set ``status`` to make it fail."""

    name: str
    status: int = 200
    error_text: str = "scripted"
    headers: dict[str, str] = field(default_factory=dict)
    calls_tools: bool = False
    ok_headers: dict[str, str] = field(default_factory=dict)
    models: list[dict[str, Any]] = field(default_factory=list)
    models_status: int = 200
    text_stream: bool = False
    cut_after_text: bool = False
    chunk_delay: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)
    arguments: str = json.dumps(
        {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}
    )

    def app(self) -> FastAPI:
        app = FastAPI()

        @app.get("/v1/models")
        async def listing():
            if self.models_status != 200:
                return JSONResponse({"error": {"message": "no"}}, status_code=self.models_status)
            return {"object": "list", "data": self.models}

        @app.post("/v1/chat/completions")
        async def chat(request: Request):
            body = await request.json()
            self.calls.append(body)
            if self.status != 200:
                return JSONResponse(
                    {"error": {"message": self.error_text}},
                    status_code=self.status,
                    headers=self.headers,
                )
            if body.get("stream"):
                return StreamingResponse(
                    self._events(body), media_type="text/event-stream", headers=self.ok_headers
                )
            return JSONResponse(
                headers=self.ok_headers,
                content={
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": self.name}
                            | (
                                {
                                    "tool_calls": [
                                        {
                                            "id": "c1",
                                            "type": "function",
                                            "function": {
                                                "name": "write_file",
                                                "arguments": self.arguments,
                                            },
                                        }
                                    ]
                                }
                                if self.calls_tools and body.get("tools")
                                else {}
                            ),
                        }
                    ],
                },
            )  # JSONResponse

        return app

    async def _text_events(self, body):
        def event(delta, finish=None):
            payload = {
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(payload)}\n\n".encode()

        yield event({"role": "assistant"})
        for word in ("Hello", " from", f" {self.name}"):
            if self.chunk_delay:
                await asyncio.sleep(self.chunk_delay)
            yield event({"content": word})
        if self.cut_after_text:
            return
        yield event({}, finish="stop")
        usage = {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
        yield f"data: {json.dumps(usage)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def _events(self, body):
        if self.text_stream:
            async for chunk in self._text_events(body):
                yield chunk
            return

        def event(delta, finish=None):
            payload = {
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(payload)}\n\n".encode()

        def call(**function):
            return {"tool_calls": [{"index": 0, **function}]}

        yield event({"role": "assistant"})
        yield event(
            call(id="call_1", type="function", function={"name": "write_file", "arguments": ""})
        )
        # Arguments arrive in small pieces, the way real providers send them.
        for start in range(0, len(self.arguments), 7):
            yield event(call(function={"arguments": self.arguments[start : start + 7]}))
        yield event({}, finish="tool_calls")
        yield b"data: [DONE]\n\n"


@dataclass
class Setup:
    url: str
    first: Script
    second: Script
    database: str

    def ask(self, text: str = "fix the bug", history: list | None = None) -> httpx.Response:
        messages = [{"role": "user", "content": text}, *(history or [])]
        return httpx.post(
            f"{self.url}/v1/chat/completions",
            json={"model": "coding", "messages": messages},
            timeout=10,
        )


@contextmanager
def setup(
    tmp_path,
    first_limits: dict | None = None,
    second_limits: dict | None = None,
    cooldown: float = 0,
) -> Iterator[Setup]:
    first, second = Script("first"), Script("second")
    ports = free_port(), free_port(), free_port()

    def target(provider, limits):
        entry = {"provider": provider, "model": "m"}
        return {**entry, "limits": limits} if limits else entry

    config = Config.model_validate(
        {
            "providers": {
                "first": {"base_url": f"http://127.0.0.1:{ports[0]}/v1", "timeout_seconds": 5},
                "second": {"base_url": f"http://127.0.0.1:{ports[1]}/v1", "timeout_seconds": 5},
            },
            "models": {"coding": [target("first", first_limits), target("second", second_limits)]},
            "cooldown_seconds": cooldown,
            "database": str(tmp_path / "agents.db"),
        }
    )
    with running(first.app(), ports[0]), running(second.app(), ports[1]):
        with running(create_app(config, ports[2]), ports[2]) as url:
            yield Setup(url, first, second, config.database)


# ------------------------------------------------------------------- tool calls


@pytest.mark.parametrize("first_status", [200, 429], ids=["first-answers", "after-a-switch"])
def test_agent_fixes_a_file_with_a_streamed_tool_call(tmp_path, first_status):
    """Read the tool call off the stream exactly as an agent would, and apply it."""
    source = tmp_path / "calc.py"
    source.write_text("def add(a, b):\n    return a - b\n")

    with setup(tmp_path) as s:
        s.first.status = first_status
        with openai.OpenAI(base_url=f"{s.url}/v1", api_key="unused", max_retries=0) as client:
            stream = client.chat.completions.create(
                model="coding",
                messages=[{"role": "user", "content": "add() subtracts. Fix calc.py"}],
                tools=TOOLS,
                stream=True,
            )
            name, arguments, finish = "", "", None
            for chunk in stream:
                choice = chunk.choices[0]
                finish = choice.finish_reason or finish
                for call in choice.delta.tool_calls or []:
                    name += call.function.name or ""
                    arguments += call.function.arguments or ""

        answered = s.first if first_status == 200 else s.second
        assert answered.calls[-1]["tools"] == TOOLS

    assert (name, finish) == ("write_file", "tool_calls")
    source.write_text(json.loads(arguments)["content"])
    namespace: dict[str, Any] = {}
    exec(source.read_text(), namespace)
    assert namespace["add"](2, 3) == 5


def test_tool_results_go_back_to_the_provider_unchanged(tmp_path):
    history = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "3 tests passed"},
    ]
    with setup(tmp_path) as s:
        assert s.ask(history=history).status_code == 200
        assert s.first.calls[0]["messages"][1:] == history


# ----------------------------------------------- which failures move on, and which don't


@pytest.mark.parametrize("status", [401, 402, 403, 404, 413, 429, 500, 503])
def test_a_problem_with_one_provider_moves_to_the_next(tmp_path, status):
    with setup(tmp_path) as s:
        s.first.status = status
        response = s.ask()
    assert response.headers["x-relay-served-by"] == "second/m"


@pytest.mark.parametrize("status", [400, 422])
def test_a_problem_with_the_request_is_returned_at_once(tmp_path, status):
    with setup(tmp_path) as s:
        s.first.status = status
        response = s.ask()
        assert s.second.calls == []
    assert response.status_code == status


def test_413_does_not_put_the_provider_on_cooldown(tmp_path):
    with setup(tmp_path, cooldown=300) as s:
        s.first.status = 413
        s.ask("a big task")
        s.first.status = 200
        assert s.ask("a small task").headers["x-relay-served-by"] == "first/m"


# ------------------------------------------------------------- size-aware routing

BIG = "x" * 40_000  # about 10,000 tokens


@pytest.mark.parametrize("limit", ["max_request_tokens", "tokens_per_minute", "tokens_per_day"])
def test_a_model_too_small_for_the_request_is_never_called(tmp_path, limit):
    with setup(tmp_path, {limit: 8000}) as s:
        assert s.ask(BIG).headers["x-relay-served-by"] == "second/m"
        assert s.first.calls == []
    with closing(sqlite3.connect(s.database)) as db:
        outcomes = db.execute("select outcome from attempts order by position").fetchall()
    assert outcomes == [("skipped_too_large",), ("ok",)]


def test_a_request_too_big_for_every_model_says_so(tmp_path):
    small = {"max_request_tokens": 8000}
    with setup(tmp_path, small, small) as s:
        response = s.ask(BIG)
        assert s.first.calls == [] and s.second.calls == []
    assert response.status_code == 413
    assert "more than any model configured" in response.json()["error"]["message"]


def test_tool_definitions_count_towards_the_size():
    messages = [{"role": "user", "content": "hi"}]
    huge = [{"type": "function", "function": {"name": "f", "description": BIG}}]
    assert estimate_tokens({"messages": messages, "tools": huge}) > 9000


def test_a_screenshot_is_not_counted_as_text():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 400_000}}
    assert estimate_tokens({"messages": [{"role": "user", "content": [image]}]}) < 2000


# ------------------------------------------------------------- one model per task


def test_a_task_stays_on_the_model_that_took_it_over(tmp_path):
    with setup(tmp_path) as s:
        s.first.status = 429
        assert s.ask("task A").headers["x-relay-served-by"] == "second/m"
        s.first.status = 200
        step = [{"role": "assistant", "content": "reading files"}]
        assert s.ask("task A", step).headers["x-relay-served-by"] == "second/m"
        assert s.ask("task B").headers["x-relay-served-by"] == "first/m"


def test_a_task_moves_again_if_its_model_fails(tmp_path):
    with setup(tmp_path) as s:
        s.first.status = 429
        s.ask("task A")
        s.first.status, s.second.status = 200, 500
        assert s.ask("task A").headers["x-relay-served-by"] == "first/m"


def test_a_task_moves_if_its_model_runs_out_of_quota(tmp_path):
    with setup(tmp_path, second_limits={"requests_per_day": 1}) as s:
        s.first.status = 429
        assert s.ask("task A").headers["x-relay-served-by"] == "second/m"
        s.first.status = 200
        assert s.ask("task A").headers["x-relay-served-by"] == "first/m"


def test_conversation_key():
    def key(*messages, model="coding"):
        return conversation_key({"model": model, "messages": list(messages)})

    system = {"role": "system", "content": "You are Cline"}
    task = {"role": "user", "content": "fix the bug"}
    later = {"role": "user", "content": "now add a test"}
    assert key(system, task) == key(system, task, later)
    assert key(system, task) != key(system, later)
    assert key(system, task) != key(system, task, model="other")
    assert key(system) is None


def test_stickiness_expires_and_can_be_turned_off():
    now = [0.0]
    target = Target(provider="a", model="b")
    sticky = StickyModels(60, clock=lambda: now[0])
    sticky.remember("k", target)
    assert sticky.get("k") == target
    now[0] = 61
    assert sticky.get("k") is None

    off = StickyModels(0)
    off.remember("k", target)
    assert off.get("k") is None


# ------------------------------------------------------------------------ safety


def test_a_web_page_cannot_post_without_a_preflight(tmp_path):
    with setup(tmp_path) as s:
        response = httpx.post(
            f"{s.url}/v1/chat/completions",
            content=json.dumps({"model": "coding", "messages": []}),
            headers={"content-type": "text/plain"},
        )
        assert s.first.calls == []
    assert response.status_code == 415
