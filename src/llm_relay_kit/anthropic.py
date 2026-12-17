"""Speaking Anthropic's Messages API to clients such as Claude Code.

The providers behind llm-relay-kit speak the OpenAI chat format. This module translates a
Messages request into that format, and the answer (whole, or as a stream of events) back.

Things Claude Code sends that have no equivalent for these providers are dropped on
purpose: thinking settings, caching markers, beta fields, and tools that run on Anthropic's
servers. Everything that carries the conversation is kept: text, images, tool calls and
tool results.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from .sessions import estimate_tokens

MAX_STOP_SEQUENCES = 4
IMAGE_PLACEHOLDER = "[image]"

_STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}

_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
    503: "overloaded_error",
    529: "overloaded_error",
}


class InvalidRequest(ValueError):
    """The request is not a Messages request we can make sense of."""


# --------------------------------------------------------------------------- request


def _text_of(content: Any) -> str:
    """Plain text of a content field: a string, or a list of blocks (text and the rest)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif block.get("type") == "image":
                parts.append(IMAGE_PLACEHOLDER)
    return "\n\n".join(p for p in parts if p)


def _image_part(block: dict[str, Any]) -> dict[str, Any] | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    if source.get("type") == "base64" and source.get("data"):
        url = f"data:{source.get('media_type', 'image/png')};base64,{source['data']}"
    elif source.get("type") == "url" and source.get("url"):
        url = source["url"]
    else:
        return None
    return {"type": "image_url", "image_url": {"url": url}}


def _user_messages(content: Any) -> list[dict[str, Any]]:
    """One Messages user turn becomes tool messages (for tool results) then a user message."""
    if isinstance(content, str):
        return [{"role": "user", "content": content}] if content.strip() else []
    if not isinstance(content, list):
        return []
    tool_messages: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            parts.append({"type": "text", "text": block})
            continue
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str) and block["text"].strip():
            parts.append({"type": "text", "text": block["text"]})
        elif kind == "image" and (image := _image_part(block)):
            parts.append(image)
        elif kind == "tool_result":
            text = _text_of(block.get("content"))
            if block.get("is_error") and not text.lower().startswith("error"):
                text = f"Error: {text}"
            tool_messages.append(
                {"role": "tool", "tool_call_id": block.get("tool_use_id", ""), "content": text}
            )
    messages = tool_messages
    if parts:
        if all(p["type"] == "text" for p in parts):
            messages.append({"role": "user", "content": "\n\n".join(p["text"] for p in parts)})
        else:
            messages.append({"role": "user", "content": parts})
    return messages


def _assistant_message(content: Any) -> dict[str, Any] | None:
    if isinstance(content, str):
        return {"role": "assistant", "content": content} if content.strip() else None
    if not isinstance(content, list):
        return None
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
        elif block.get("type") == "tool_use":
            calls.append(
                {
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                }
            )
        # Thinking blocks are not sent back: the providers cannot use another model's.
    text = "\n".join(t for t in texts if t.strip())
    if not text and not calls:
        return None
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if calls:
        message["tool_calls"] = calls
    return message


def _tool(tool: Any) -> dict[str, Any] | None:
    """A tool the client runs. Tools Anthropic runs for itself (search, code) are left out."""
    if not isinstance(tool, dict) or not tool.get("name"):
        return None
    schema = tool.get("input_schema")
    if not isinstance(schema, dict):
        return None
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": schema,
        },
    }


def _tool_choice(choice: Any) -> tuple[Any, bool | None]:
    """(OpenAI tool_choice, parallel_tool_calls) for an Anthropic tool_choice."""
    if not isinstance(choice, dict):
        return None, None
    parallel = False if choice.get("disable_parallel_tool_use") else None
    kind = choice.get("type")
    if kind == "any":
        return "required", parallel
    if kind == "none":
        return "none", parallel
    if kind == "tool" and choice.get("name"):
        return {"type": "function", "function": {"name": choice["name"]}}, parallel
    return ("auto" if kind == "auto" else None), parallel


def to_openai(body: Any, max_output_tokens: int | None = None) -> dict[str, Any]:
    """Turn a Messages request into an OpenAI chat request."""
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise InvalidRequest("The request body must be a JSON object with a 'messages' list.")

    messages: list[dict[str, Any]] = []
    if system := _text_of(body.get("system")).strip():
        messages.append({"role": "system", "content": system})
    for entry in body["messages"]:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role")
        if role == "assistant":
            if message := _assistant_message(entry.get("content")):
                messages.append(message)
        elif role == "system":
            # Claude Code sometimes adds reminders as system entries in mid-conversation.
            # Providers want one system message at the start, so the text goes in as the user's.
            if text := _text_of(entry.get("content")).strip():
                messages.append({"role": "user", "content": text})
        else:
            messages.extend(_user_messages(entry.get("content")))

    result: dict[str, Any] = {"model": body.get("model", ""), "messages": messages}
    tools = [t for t in (_tool(t) for t in body.get("tools") or []) if t]
    if tools:
        result["tools"] = tools
        choice, parallel = _tool_choice(body.get("tool_choice"))
        if choice is not None:
            result["tool_choice"] = choice
        if parallel is not None:
            result["parallel_tool_calls"] = parallel
    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, int) and max_tokens > 0:
        result["max_tokens"] = min(max_tokens, max_output_tokens or max_tokens)
    for name in ("temperature", "top_p"):
        if isinstance(body.get(name), int | float):
            result[name] = body[name]
    stops = body.get("stop_sequences")
    if isinstance(stops, list) and stops:
        result["stop"] = [s for s in stops if isinstance(s, str)][:MAX_STOP_SEQUENCES]
    if body.get("stream") is True:
        result["stream"] = True
        result["stream_options"] = {"include_usage": True}
    return result


def count_tokens(body: Any) -> int:
    return estimate_tokens(to_openai(body))


# -------------------------------------------------------------------------- response


def _message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


def _tool_id() -> str:
    return f"toolu_{uuid.uuid4().hex[:24]}"


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _usage(usage: Any) -> dict[str, int]:
    usage = usage if isinstance(usage, dict) else {}
    return {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
    }


def from_openai(response: dict[str, Any], model: str) -> dict[str, Any]:
    """Turn a whole OpenAI answer into a Messages answer."""
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else {}
    message = choice.get("message") or {}
    content: list[dict[str, Any]] = []
    if isinstance(message.get("content"), str) and message["content"]:
        content.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        function = (call or {}).get("function") or {}
        content.append(
            {
                "type": "tool_use",
                "id": call.get("id") or _tool_id(),
                "name": function.get("name", ""),
                "input": _arguments(function.get("arguments")),
            }
        )
    if not content:
        content.append({"type": "text", "text": ""})
    finish = choice.get("finish_reason")
    stop_reason = _STOP_REASONS.get(finish, "end_turn")
    if any(b["type"] == "tool_use" for b in content) and finish in (None, "stop"):
        stop_reason = "tool_use"
    return {
        "id": _message_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": _usage(response.get("usage")),
    }


# ---------------------------------------------------------------------------- errors


def error_type(status: int) -> str:
    return _ERROR_TYPES.get(status, "api_error")


def error_body(status: int, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type(status), "message": message}}


def message_of(body: bytes) -> str | None:
    """The human-readable message in a provider's error body, if it has one."""
    try:
        data = json.loads(body)
    except ValueError:
        return None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        if isinstance(error, str):
            return error
        if isinstance(data.get("message"), str):
            return data["message"]
    return None


# ---------------------------------------------------------------------------- stream


def _event(kind: str, data: dict[str, Any]) -> bytes:
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


PING = _event("ping", {"type": "ping"})


class StreamTranslator:
    """Turns an OpenAI event stream into a Messages event stream, one chunk at a time.

    Claude Code reads the whole sequence: message_start, blocks, then message_delta and
    message_stop. ``finish`` always completes it, so the client is never left hanging.
    """

    def __init__(self, model: str, input_tokens: int = 0):
        self.model = model
        self.input_tokens = input_tokens
        self.usage: dict[str, Any] | None = None  # OpenAI-style, as the provider reported it
        self.finish_reason: str | None = None
        self.done = False  # saw [DONE] or a finish reason: the provider finished properly
        self._buffer = b""
        self._next_index = 0
        self._open: tuple[str, int] | None = None  # ("text", block) or ("tool", block)
        self._tools: dict[int, int] = {}  # the provider's tool index -> our block index
        self._saw_tool = False
        self._started = False

    # -- output pieces

    def start(self) -> list[bytes]:
        self._started = True
        message = {
            "id": _message_id(),
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": self.input_tokens, "output_tokens": 1},
        }
        return [_event("message_start", {"type": "message_start", "message": message}), PING]

    def _close(self) -> list[bytes]:
        if self._open is None:
            return []
        _, index = self._open
        self._open = None
        return [_event("content_block_stop", {"type": "content_block_stop", "index": index})]

    def _begin(self, block: dict[str, Any]) -> tuple[int, list[bytes]]:
        out = self._close()
        index = self._next_index
        self._next_index += 1
        out.append(
            _event(
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": block},
            )
        )
        return index, out

    # -- input

    def feed(self, chunk: bytes) -> list[bytes]:
        """Take the next bytes from the provider; return the events to send on."""
        self._buffer += chunk
        normalised = self._buffer.replace(b"\r\n", b"\n")
        *events, self._buffer = normalised.split(b"\n\n")
        out: list[bytes] = []
        for event in events:
            for line in event.splitlines():
                if line.startswith(b"data:"):
                    out += self._data(line[5:].strip())
        return out

    def _data(self, data: bytes) -> list[bytes]:
        if data == b"[DONE]":
            self.done = True
            return []
        try:
            payload = json.loads(data)
        except ValueError:
            return []
        if not isinstance(payload, dict):
            return []
        if isinstance(payload.get("usage"), dict):
            self.usage = payload["usage"]
        out: list[bytes] = []
        for choice in payload.get("choices") or []:
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str) and delta["content"]:
                out += self._text(delta["content"])
            for call in delta.get("tool_calls") or []:
                out += self._tool_call(call)
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
                self.done = True
        return out

    def _text(self, text: str) -> list[bytes]:
        out: list[bytes] = []
        if self._open is None or self._open[0] != "text":
            index, out = self._begin({"type": "text", "text": ""})
            self._open = ("text", index)
        out.append(
            _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": self._open[1],
                    "delta": {"type": "text_delta", "text": text},
                },
            )
        )
        return out

    def _tool_call(self, call: Any) -> list[bytes]:
        if not isinstance(call, dict):
            return []
        position = call.get("index") if isinstance(call.get("index"), int) else 0
        function = call.get("function") or {}
        out: list[bytes] = []
        if position not in self._tools:
            block = {
                "type": "tool_use",
                "id": call.get("id") or _tool_id(),
                "name": function.get("name") or "",
                "input": {},
            }
            index, out = self._begin(block)
            self._tools[position] = index
            self._open = ("tool", index)
            self._saw_tool = True
        arguments = function.get("arguments")
        if (
            isinstance(arguments, str)
            and arguments
            and self._open == ("tool", self._tools[position])
        ):
            out.append(
                _event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._tools[position],
                        "delta": {"type": "input_json_delta", "partial_json": arguments},
                    },
                )
            )
        return out

    def finish(self) -> list[bytes]:
        """Close whatever is open and end the message properly."""
        out = self._close()
        if self._next_index == 0:  # a message needs at least one block
            index, out = self._begin({"type": "text", "text": ""})
            out += [_event("content_block_stop", {"type": "content_block_stop", "index": index})]
            self._open = None
        stop_reason = _STOP_REASONS.get(self.finish_reason or "", "end_turn")
        if self._saw_tool and self.finish_reason in (None, "stop"):
            stop_reason = "tool_use"
        usage = _usage(self.usage)
        out.append(
            _event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {
                        "input_tokens": usage["input_tokens"] or self.input_tokens,
                        "output_tokens": usage["output_tokens"],
                    },
                },
            )
        )
        out.append(_event("message_stop", {"type": "message_stop"}))
        return out

    def error(self, status: int, message: str) -> list[bytes]:
        """End the stream with an error event, in the form Claude Code knows how to retry."""
        return [_event("error", error_body(status, message))]
