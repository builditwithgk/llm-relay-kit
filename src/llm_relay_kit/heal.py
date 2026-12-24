"""Keeping the model list working as providers change what they offer.

Names go out of date, so nothing here depends on one. Each provider has a bench of every
suitable model it lists, best guess first. The few in use are tested with a real tool call,
a model that fails is replaced from the bench, and what was learnt is remembered in
``health.json`` so a restart does not spend quota finding it out again.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

import httpx

from . import catalog, settings
from .config import DEFAULT_ALIAS, Config, Target

log = logging.getLogger("llm_relay_kit")

FILE_NAME = "health.json"
#: How long a passed test, or a real answer, is trusted.
GOOD_SECONDS = 24 * 3600
#: Gone, or cannot do the job: not worth asking again today.
UNSUITABLE_SECONDS = 24 * 3600
#: Slow, broken or unreachable just now.
FAILING_SECONDS = 3600
#: Busy or out of quota.
BUSY_SECONDS = 1800
#: Tests per provider per round, so finding a working model never drains a free quota.
MAX_PROBES = 4
#: And per provider per day: some free tiers allow only 50 requests a day.
MAX_PROBES_PER_DAY = 12
PROBE_TIMEOUT_SECONDS = 30.0
#: Room for a model that thinks before it answers.
PROBE_MAX_TOKENS = 1024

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


class Health:
    """Which models have been working, and which to leave alone for a while."""

    def __init__(self, path: Path | None = None):
        self.path = path or catalog.home() / FILE_NAME
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        now = time.time()
        self._entries: dict[str, dict] = {
            name: entry
            for name, entry in (data.items() if isinstance(data, dict) else [])
            if isinstance(entry, dict)
            and isinstance(entry.get("until"), int | float)
            and entry["until"] > now
        }

    def state(self, target: Target) -> str:
        """ "good", "bad" or "unknown"."""
        entry = self._entries.get(str(target))
        if not entry or entry["until"] <= time.time():
            return "unknown"
        return "good" if entry.get("ok") else "bad"

    def mark(self, target: Target, ok: bool, seconds: float) -> None:
        self._entries[str(target)] = {"ok": ok, "until": time.time() + seconds}
        self._save()

    def may_probe(self, provider: str) -> bool:
        return len(self._probes(provider)) < MAX_PROBES_PER_DAY

    def probed(self, provider: str) -> None:
        times = [*self._probes(provider), time.time()]
        self._entries[f"#{provider}"] = {"until": times[-1] + 24 * 3600, "times": times}
        self._save()

    def _probes(self, provider: str) -> list[float]:
        times = self._entries.get(f"#{provider}", {}).get("times", [])
        return [t for t in times if t > time.time() - 24 * 3600]

    def _save(self) -> None:
        try:
            settings._write_json(self.path, self._entries)
        except OSError:  # it is only a memory: working without it costs a few extra tests
            log.warning("could not save what was learnt about the models")


def pick(bench: Iterable[Target], take: int, health: Health, named: int) -> list[Target]:
    """The ones to use: proven first, then untested ones with a familiar name.

    The first ``named`` models of the bench match a name worth trusting. Any other model is
    used only once it has passed a test, since a list can hold things that cannot do the job.
    """
    bench = list(bench)
    good = [t for t in bench if health.state(t) == "good"]
    untried = [t for t in bench[:named] if health.state(t) == "unknown"]
    return (good + untried)[:take]


def assemble(config: Config, health: Health) -> None:
    """Rebuild the automatic order from the benches. A list the user wrote is never touched.

    Models that have passed a test come before any that have not, whoever offers them.
    """
    if not config._managed:
        return
    targets = [
        t for take, bench, named in config._bench.values() for t in pick(bench, take, health, named)
    ]
    targets.sort(key=lambda t: health.state(t) != "good")
    others = [t for t in config.models.get(DEFAULT_ALIAS, []) if t.provider not in config._bench]
    if not targets and not others:  # nothing has worked: trying beats refusing
        targets = [t for take, bench, _ in config._bench.values() for t in bench[:take]]
    if targets or others:
        config.models[DEFAULT_ALIAS] = targets + others


async def probe(client: httpx.AsyncClient, target: Target) -> tuple[bool | None, float]:
    """Ask the model to call a tool. Returns (did it, how long to believe that).

    ``None`` means the key itself was refused, which says nothing about the model.
    """
    body = {
        "model": target.model,
        "messages": [{"role": "user", "content": "Write the text hi into a.txt using the tool."}],
        "tools": [TOOL],
        "max_tokens": PROBE_MAX_TOKENS,
    }
    try:
        response = await client.post("/chat/completions", json=body, timeout=PROBE_TIMEOUT_SECONDS)
    except httpx.HTTPError:
        return False, FAILING_SECONDS
    status = response.status_code
    if status == 401:
        return None, 0
    if status == 429:
        return False, BUSY_SECONDS
    if status >= 500:
        return False, FAILING_SECONDS
    if status in (402, 403, 404, 410):
        return False, UNSUITABLE_SECONDS
    if not response.is_success:  # often a one-off, such as a garbled tool call
        return False, FAILING_SECONDS
    try:
        call = response.json()["choices"][0]["message"]["tool_calls"][0]
        json.loads(call["function"]["arguments"])
    except (ValueError, KeyError, IndexError, TypeError):
        return False, UNSUITABLE_SECONDS
    return True, GOOD_SECONDS


async def maintain(
    config: Config, clients: Mapping[str, httpx.AsyncClient], ledger, health: Health
) -> None:
    """Make sure each provider has its share of tested, working models."""
    for name, (take, bench, _) in list(config._bench.items()):
        if name not in clients:
            continue
        working = probes = 0
        for target in bench:
            if working >= take or probes >= MAX_PROBES:
                break
            state = health.state(target)
            if state == "good":
                working += 1
            if state != "unknown" or not health.may_probe(name):
                continue
            if not ledger.try_reserve(target, 200):
                continue
            probes += 1
            health.probed(name)
            ok, seconds = await probe(clients[name], target)
            if ok is None:
                log.warning("%s: the key was refused. Check it on the dashboard.", name)
                break
            health.mark(target, ok, seconds)
            if ok:
                working += 1
            else:
                log.warning("%s did not pass its test; trying the next model.", target)
        assemble(config, health)


def observe(config: Config, attempts: Iterable, health: Health) -> bool:
    """Learn from real requests. True if a model should be replaced."""
    benched = {str(t): t for _, bench, _ in config._bench.values() for t in bench}
    failed = False
    for attempt in attempts:
        target = benched.get(str(attempt.target))
        if target is None:
            continue
        if attempt.outcome == "ok":
            if health.state(target) != "good":
                health.mark(target, True, GOOD_SECONDS)
        elif attempt.outcome in ("http_404", "http_410"):
            health.mark(target, False, UNSUITABLE_SECONDS)
            failed = True
        elif attempt.outcome in ("http_402", "http_403", "timeout", "unreachable"):
            health.mark(target, False, FAILING_SECONDS)
            failed = True
    if failed:
        assemble(config, health)
    return failed
