"""Counting what has been used of each provider's free quota.

Limits can sit on a provider (shared by all its models) and on a single target
(provider + model). Both windows roll: "per day" means the last 24 hours, which stays
under a daily cap whatever hour the provider resets at.

Requests are counted when they are sent, including ones that then fail. Tokens are
counted when the answer is finished, so one request can overshoot a token limit.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import Engine, delete, insert, select

from .config import Config, Limits, Target
from .receipts import QuotaEventRow

log = logging.getLogger(__name__)

MINUTE = 60
DAY = 24 * 60 * 60


@dataclass(frozen=True)
class Rule:
    scope: str  # "groq" or "groq/some-model"
    name: str  # "requests per minute"
    limit: int
    window: int
    counts_tokens: bool


def rules_for(scope: str, limits: Limits | None) -> list[Rule]:
    if limits is None:
        return []
    candidates = [
        ("requests per minute", limits.requests_per_minute, MINUTE, False),
        ("requests per day", limits.requests_per_day, DAY, False),
        ("tokens per minute", limits.tokens_per_minute, MINUTE, True),
        ("tokens per day", limits.tokens_per_day, DAY, True),
    ]
    return [Rule(scope, n, lim, w, t) for n, lim, w, t in candidates if lim is not None]


@dataclass(frozen=True)
class Event:
    at: float
    requests: int
    tokens: int


class Ledger:
    def __init__(self, config: Config, engine: Engine, clock: Callable[[], float] = time.time):
        self._engine = engine
        self._clock = clock
        self._rules: dict[str, list[Rule]] = {
            name: rules_for(name, p.limits) for name, p in config.providers.items()
        }
        self._max_request = {
            name: p.limits.max_request_tokens for name, p in config.providers.items() if p.limits
        }
        for target, limits in config.target_limits().items():
            self._rules[str(target)] = rules_for(str(target), limits)
            self._max_request[str(target)] = limits.max_request_tokens
        self._events: dict[str, deque[Event]] = defaultdict(deque)

        since = clock() - DAY
        with engine.begin() as connection:
            connection.execute(delete(QuotaEventRow).where(QuotaEventRow.at < since))
            rows = connection.execute(select(QuotaEventRow).order_by(QuotaEventRow.at))
            for row in rows:
                self._events[row.scope].append(Event(row.at, row.requests, row.tokens))

    @staticmethod
    def _scopes(target: Target) -> tuple[str, str]:
        return target.provider, str(target)

    def rules(self) -> list[Rule]:
        return [rule for rules in self._rules.values() for rule in rules]

    def used(self, rule: Rule) -> int:
        since = self._clock() - rule.window
        events = self._events.get(rule.scope, ())
        return sum(e.tokens if rule.counts_tokens else e.requests for e in events if e.at > since)

    def fits(self, target: Target, tokens: int) -> bool:
        """False if a request this big can never go to the target, however long we wait."""
        for scope in self._scopes(target):
            largest = self._max_request.get(scope)
            if largest is not None and tokens > largest:
                return False
            if any(r.counts_tokens and tokens > r.limit for r in self._rules.get(scope, [])):
                return False
        return True

    def capacity(self, target: Target) -> int | None:
        """The largest request the target can ever take, or None if no limit is known."""
        limits = []
        for scope in self._scopes(target):
            if (largest := self._max_request.get(scope)) is not None:
                limits.append(largest)
            limits += [r.limit for r in self._rules.get(scope, []) if r.counts_tokens]
        return min(limits) if limits else None

    def wait_seconds(self, target: Target, tokens: int = 0) -> int:
        """0 if the target has room now for a request of about this many tokens.

        Otherwise, roughly how long until it does.
        """
        wait = 0.0
        for scope in self._scopes(target):
            for rule in self._rules.get(scope, []):
                needed = max(tokens, 1) if rule.counts_tokens else 1
                excess = self.used(rule) - rule.limit + needed
                if excess <= 0:
                    continue
                since = self._clock() - rule.window
                free_at = self._clock() + rule.window
                for event in self._events.get(scope, ()):
                    if event.at <= since:
                        continue
                    excess -= event.tokens if rule.counts_tokens else event.requests
                    if excess <= 0:
                        free_at = event.at + rule.window
                        break
                wait = max(wait, free_at - self._clock())
        return math.ceil(wait)

    def try_reserve(self, target: Target, tokens: int = 0) -> bool:
        """Count one request against the target if it has room. False if it is at a limit."""
        if self.wait_seconds(target, tokens):
            return False
        self._add(target, requests=1, tokens=0)
        return True

    def add_tokens(self, target: Target, tokens: int) -> None:
        if tokens > 0:
            self._add(target, requests=0, tokens=tokens)

    def _add(self, target: Target, requests: int, tokens: int) -> None:
        scopes = [s for s in self._scopes(target) if self._rules.get(s)]
        if not scopes:
            return
        now = self._clock()
        for scope in scopes:
            events = self._events[scope]
            while events and events[0].at <= now - DAY:
                events.popleft()
            events.append(Event(now, requests, tokens))
        try:
            with self._engine.begin() as connection:
                connection.execute(
                    insert(QuotaEventRow),
                    [
                        {"at": now, "scope": s, "requests": requests, "tokens": tokens}
                        for s in scopes
                    ],
                )
        except Exception:
            # Keep serving on the in-memory counts; only a restart would forget these.
            log.exception("could not save quota usage")


def describe_usage(config: Config, engine: Engine, show_empty: bool = True) -> str:
    ledger = Ledger(config, engine)
    rules = ledger.rules()
    if not rules:
        return "No limits are set in the config." if show_empty else ""
    lines = []
    scope_width = max(len(r.scope) for r in rules)
    for rule in rules:
        used = ledger.used(rule)
        left = max(rule.limit - used, 0)
        filled = min(round(10 * used / rule.limit), 10) if rule.limit else 10
        bar = "#" * filled + "." * (10 - filled)
        lines.append(
            f"{rule.scope:<{scope_width}}  {rule.name:<19}  [{bar}]  "
            f"{used:>7,} of {rule.limit:>7,}   {left:,} left"
        )
    return "\n".join(lines)
