"""``llm-relay-kit check``: send each configured model one small request.

This is how you find out, before a coding task, that a free model was renamed or removed,
that a key is wrong, or that a model ignores tools. It spends one request of each model's
quota, and says so in the quota counts.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

import httpx
from sqlalchemy import Engine

from .app import _client_for
from .config import DEMO_BASE_URL, Config, Target
from .quota import Ledger

TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write text to a file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
}


@dataclass
class Result:
    target: Target
    ok: bool
    detail: str
    seconds: float = 0.0

    def line(self, width: int) -> str:
        mark = "ok  " if self.ok else "FAIL"
        timing = f"{self.seconds:.1f}s  " if self.seconds else ""
        return f"{mark}  {str(self.target):<{width}}  {timing}{self.detail}".rstrip()


def targets_of(config: Config) -> list[Target]:
    seen: dict[Target, None] = {}
    for targets in config.models.values():
        for target in targets:
            seen[Target(provider=target.provider, model=target.model)] = None
    return list(seen)


def _problem(response: httpx.Response) -> str:
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = response.text
    return f"HTTP {response.status_code}: {' '.join(str(message).split())[:120]}".rstrip(": ")


async def _check_one(config: Config, ledger: Ledger, target: Target, tools: bool) -> Result:
    provider = config.providers[target.provider]
    if provider.base_url == DEMO_BASE_URL:
        return Result(target, True, "built-in demo provider, nothing to check")
    if not ledger.try_reserve(target, 50):
        return Result(target, True, "skipped: its quota is used up for now")
    prompt = (
        "Write the text hi into a.txt by calling the tool." if tools else "Reply with the word OK."
    )
    body: dict = {
        "model": target.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
    }
    if tools:
        body["tools"] = [TOOL]
    started = time.perf_counter()
    async with _client_for(provider, 0) as client:
        try:
            response = await client.post("/chat/completions", json=body)
        except httpx.TimeoutException:
            return Result(target, False, f"no answer within {provider.timeout_seconds:g}s")
        except httpx.HTTPError:
            return Result(target, False, "could not reach the provider")
    seconds = time.perf_counter() - started
    if not response.is_success:
        return Result(target, False, _problem(response), seconds)
    try:
        payload = response.json()
        message = payload["choices"][0]["message"]
        used = (payload.get("usage") or {}).get("total_tokens") or 0
    except (ValueError, KeyError, IndexError, TypeError):
        return Result(target, False, "answered, but not in the OpenAI format", seconds)
    ledger.add_tokens(target, used)
    if tools and not message.get("tool_calls"):
        return Result(
            target, False, "answered without using the tool: poor fit for an agent", seconds
        )
    if tools:
        try:
            json.loads(message["tool_calls"][0]["function"]["arguments"])
        except (ValueError, KeyError, IndexError, TypeError):
            return Result(target, False, "tool call arguments were not valid JSON", seconds)
        return Result(target, True, "tool call works", seconds)
    return Result(target, True, "answers", seconds)


async def check_all(config: Config, engine: Engine, tools: bool) -> list[Result]:
    ledger = Ledger(config, engine)
    results = []
    for target in targets_of(config):  # one at a time: free tiers dislike bursts
        results.append(await _check_one(config, ledger, target, tools))
    return results


def run_check(config: Config, engine: Engine, tools: bool) -> tuple[str, bool]:
    results = asyncio.run(check_all(config, engine, tools))
    width = max((len(str(r.target)) for r in results), default=0)
    return "\n".join(r.line(width) for r in results), all(r.ok for r in results)
