"""Trying targets in order until one answers.

The rule that matters: a request can move to the next target only until the first piece
of the answer is ready to go to the client. For a stream that means we hold back the
provider's opening events until one of them carries content.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from .config import Target

if TYPE_CHECKING:
    from .quota import Ledger

#: If a provider sends this much without any content, stop holding it back.
MAX_HELD_BYTES = 64 * 1024


@dataclass
class Attempt:
    target: Target
    outcome: str  # ok, http_<status>, timeout, unreachable, stream_ended_early, skipped_*
    duration_ms: int


@dataclass
class Answer:
    """A target answered. For a stream, ``response`` is still open."""

    target: Target
    response: httpx.Response
    held: bytes = b""
    rest: AsyncIterator[bytes] | None = None


@dataclass
class Failure:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)


class Cooldowns:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.seconds = seconds
        self._clock = clock
        self._until: dict[Target, float] = {}

    def start(self, target: Target, seconds: float | None = None) -> None:
        self._until[target] = self._clock() + (self.seconds if seconds is None else seconds)

    def clear(self, target: Target) -> None:
        self._until.pop(target, None)

    def active(self, target: Target) -> bool:
        return self._until.get(target, 0) > self._clock()


def error_body(message: str, kind: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": kind}}


def _failure(status: int, message: str, kind: str) -> Failure:
    return Failure(
        status, json.dumps(error_body(message, kind)).encode(), {"content-type": "application/json"}
    )


#: Statuses that say something about this provider, key or model, not about the request.
#: Another target may well answer: bad key, no credit, model removed, request too big.
TRY_ELSEWHERE = {401, 402, 403, 404, 413, 429}


def is_retryable(status: int) -> bool:
    return status in TRY_ELSEWHERE or status >= 500


#: Phrases providers use when the conversation is longer than the model can take.
#: Read only to decide where to send the request: the text is never stored.
_CONTEXT_PHRASES = (
    "context_length_exceeded",
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
    "prompt is too long",
    "input is too long",
    "reduce the length",
)

#: Phrases providers use when the model itself wrote a broken tool call. That says
#: something about this model on this attempt, so another model may do better.
_TOOL_MISFIRE_PHRASES = (
    "tool_use_failed",
    "failed to parse tool call",
    "failed to call a function",
)

#: The longest we will honour a provider's own "try again in" time.
MAX_RETRY_AFTER_SECONDS = 3600


def is_context_overflow(status: int, body: bytes) -> bool:
    """A 400-style answer saying this conversation is too long for this model."""
    if status not in (400, 413, 422):
        return False
    text = body[:4096].decode("utf-8", errors="ignore").lower()
    return any(phrase in text for phrase in _CONTEXT_PHRASES)


def is_tool_misfire(status: int, body: bytes) -> bool:
    """A 400 saying the model produced a tool call that could not be read."""
    if status != 400:
        return False
    text = body[:4096].decode("utf-8", errors="ignore").lower()
    return any(phrase in text for phrase in _TOOL_MISFIRE_PHRASES)


def retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    """The provider's own wait, from a Retry-After header in seconds. Dates are ignored."""
    try:
        seconds = float(headers.get("retry-after", ""))
    except ValueError:
        return None
    if seconds != seconds or seconds < 0:  # NaN or negative
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def event_state(event: bytes) -> str:
    """Classify one SSE event as 'content', 'error' or 'preamble'."""
    for line in event.splitlines():
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return "content"
        try:
            payload = json.loads(data)
        except ValueError:
            return "content"  # not something we understand: don't sit on it
        if not isinstance(payload, dict):
            return "content"
        if payload.get("error"):
            return "error"
        for choice in payload.get("choices") or []:
            delta = choice.get("delta") or {}
            if choice.get("finish_reason") or any(
                value for key, value in delta.items() if key != "role"
            ):
                return "content"
    return "preamble"


async def _hold_until_content(chunks: AsyncIterator[bytes]) -> bytes | None:
    """Read until the stream has something for the client. None means it never did."""
    held = b""
    checked = 0
    async for chunk in chunks:
        held += chunk
        normalised = held.replace(b"\r\n", b"\n")
        events = normalised.split(b"\n\n")[:-1]
        for event in events[checked:]:
            state = event_state(event)
            if state == "error":
                return None
            if state == "content":
                return held
        checked = len(events)
        if len(held) > MAX_HELD_BYTES:
            return held
    return None


async def _try(
    client: httpx.AsyncClient, target: Target, body: Mapping[str, Any], stream: bool
) -> tuple[str, Answer | Failure]:
    payload = {**body, "model": target.model}
    request = client.build_request("POST", "/chat/completions", json=payload)
    response: httpx.Response | None = None
    keep_open = False
    try:
        # One deadline for the whole wait, so keep-alive bytes can't stretch it forever.
        async with asyncio.timeout(client.timeout.read):
            response = await client.send(request, stream=True)
            if not response.is_success:
                await response.aread()
                headers = {
                    h: response.headers[h]
                    for h in ("content-type", "retry-after")
                    if h in response.headers
                }
                return (
                    f"http_{response.status_code}",
                    Failure(response.status_code, response.content, headers),
                )
            if not stream:
                await response.aread()
                return "ok", Answer(target, response)
            chunks = response.aiter_bytes()
            held = await _hold_until_content(chunks)
            if held is None:
                return "stream_ended_early", _failure(
                    502,
                    "The provider closed the stream or sent an error before any answer.",
                    "upstream_stream_error",
                )
            keep_open = True
            return "ok", Answer(target, response, held, chunks)
    except (TimeoutError, httpx.TimeoutException):
        return "timeout", _failure(504, "The provider did not answer in time.", "upstream_timeout")
    except httpx.HTTPError:
        return "unreachable", _failure(502, "Could not reach the provider.", "upstream_unreachable")
    finally:
        if response is not None and not keep_open:
            await response.aclose()


def _too_large(tokens: int) -> Failure:
    return _failure(
        413,
        f"This request is about {tokens:,} tokens, which is more than any model configured "
        "for it accepts. Add a model with a larger limit, or start a new task in your agent.",
        "request_too_large",
    )


def _quota_exhausted(targets: list[Target], ledger: Ledger, tokens: int) -> Failure:
    wait = max(min(ledger.wait_seconds(t, tokens) for t in targets), 1)
    failure = _failure(
        429, "Every provider for this model has used up its quota for now.", "quota_exhausted"
    )
    failure.headers["retry-after"] = str(wait)
    return failure


async def route(
    targets: list[Target],
    clients: Mapping[str, httpx.AsyncClient],
    cooldowns: Cooldowns,
    ledger: Ledger,
    body: Mapping[str, Any],
    stream: bool,
    tokens: int = 0,
    preferred: Target | None = None,
) -> tuple[Answer | Failure, list[Attempt]]:
    # Targets are compared by provider and model only; limits live in the ledger.
    targets = [Target(provider=t.provider, model=t.model) for t in targets]
    fitting = [t for t in targets if ledger.fits(t, tokens)]
    attempts = [Attempt(t, "skipped_too_large", 0) for t in targets if t not in fitting]
    if not fitting:
        return _too_large(tokens), attempts

    available = [t for t in fitting if not ledger.wait_seconds(t, tokens)]
    attempts += [Attempt(t, "skipped_quota", 0) for t in fitting if t not in available]
    if not available:
        return _quota_exhausted(fitting, ledger, tokens), attempts

    ready = [t for t in available if not cooldowns.active(t)]
    if ready:
        attempts += [Attempt(t, "skipped_cooldown", 0) for t in available if t not in ready]
    else:
        ready = available  # everything is cooling down: trying beats refusing
    if preferred in ready:
        ready = [preferred] + [t for t in ready if t != preferred]

    result: Answer | Failure = _failure(502, "No provider was tried.", "upstream_unreachable")
    for target in ready:
        # Checked again here: other requests may have used the quota while we waited.
        if not ledger.try_reserve(target, tokens):
            attempts.append(Attempt(target, "skipped_quota", 0))
            result = _quota_exhausted(fitting, ledger, tokens)
            continue
        started = time.perf_counter()
        outcome, result = await _try(clients[target.provider], target, body, stream)
        attempts.append(Attempt(target, outcome, round((time.perf_counter() - started) * 1000)))
        if isinstance(result, Answer):
            cooldowns.clear(target)
            break
        if outcome.startswith("http_"):
            about_this_attempt = is_context_overflow(result.status, result.body) or is_tool_misfire(
                result.status, result.body
            )
            if not (about_this_attempt or is_retryable(result.status)):
                break  # the request itself is wrong; it will not get better somewhere else
            if about_this_attempt or result.status == 413:
                continue  # says nothing about this model's next request: no cooldown
        cooldowns.start(target, retry_after_seconds(getattr(result, "headers", {})))
    return result, attempts
