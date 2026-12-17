"""Keeping a coding agent's task on one model, and sizing its requests.

Agents resend the whole conversation on every step. The system prompt and the first user
message stay the same for a task, so together with the alias they identify it.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any

from .config import Target

MAX_CONVERSATIONS = 1000
CHARS_PER_TOKEN = 4
TOKENS_PER_IMAGE = 1000

_INLINE_DATA = re.compile(r"data:[\w.+/-]+;base64,[A-Za-z0-9+/=]+")


def estimate_tokens(body: Mapping[str, Any]) -> int:
    """A rough size for the prompt, including tool definitions. Good enough for routing."""
    text = json.dumps([body.get("messages"), body.get("tools")], ensure_ascii=False)
    text, images = _INLINE_DATA.subn("", text)
    return len(text) // CHARS_PER_TOKEN + images * TOKENS_PER_IMAGE


def conversation_key(body: Mapping[str, Any]) -> str | None:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    opening = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        if role in ("system", "developer"):
            opening.append([role, message.get("content")])
        elif role == "user":
            opening.append([role, message.get("content")])
            break
    else:
        return None
    raw = json.dumps([body.get("model"), opening], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


class StickyModels:
    """Which target is answering each conversation. In memory only."""

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.seconds = seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[Target, float]] = OrderedDict()

    def get(self, key: str | None) -> Target | None:
        entry = self._entries.get(key) if key else None
        if entry is None:
            return None
        target, expires = entry
        if expires <= self._clock():
            del self._entries[key]
            return None
        return target

    def remember(self, key: str | None, target: Target) -> None:
        if not key or not self.seconds:
            return
        self._entries[key] = (target, self._clock() + self.seconds)
        self._entries.move_to_end(key)
        while len(self._entries) > MAX_CONVERSATIONS:
            self._entries.popitem(last=False)
