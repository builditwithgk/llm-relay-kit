"""A fake OpenAI-compatible provider, for the no-key demo and for tests.

The model name picks the behaviour:

    fake-echo   replies with the last user message
    fake-429    rate-limit error
    fake-500    server error
    fake-hang   accepts the request and never answers
    fake-drop   starts a stream, then closes it after the first word
    fake-drop-early  opens a stream, then closes it before any words
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse

MODELS = ["fake-echo", "fake-429", "fake-500", "fake-hang", "fake-drop", "fake-drop-early"]
HANG_SECONDS = 3600

router = APIRouter()


def _last_user_text(body: dict[str, Any]) -> str:
    for message in reversed(body.get("messages") or []):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def _chunk(model: str, delta: dict[str, str], finish: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


async def _stream(model: str, text: str) -> AsyncIterator[bytes]:
    yield _chunk(model, {"role": "assistant"})
    if model == "fake-drop-early":
        return
    for index, word in enumerate(text.split(" ")):
        yield _chunk(model, {"content": word if index == 0 else f" {word}"})
        if model == "fake-drop":
            return
        await asyncio.sleep(0.01)
    yield _chunk(model, {}, finish="stop")
    yield b"data: [DONE]\n\n"


@router.get("/models")
async def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "created": 0, "owned_by": "fake"} for m in MODELS],
    }


@router.post("/chat/completions")
async def chat_completions(body: dict[str, Any]):
    model = body.get("model", "fake-echo")
    if model == "fake-429":
        return JSONResponse(
            {"error": {"message": "fake rate limit", "type": "rate_limit_error"}},
            status_code=429,
            headers={"retry-after": "7"},
        )
    if model == "fake-500":
        return JSONResponse(
            {"error": {"message": "fake server error", "type": "server_error"}}, status_code=500
        )
    if model == "fake-hang":
        await asyncio.sleep(HANG_SECONDS)

    text = f"You said: {_last_user_text(body)}"
    if body.get("stream"):
        return StreamingResponse(_stream(model, text), media_type="text/event-stream")
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
