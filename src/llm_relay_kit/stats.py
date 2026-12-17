"""The numbers behind the dashboard, worked out from the receipts.

Only the metadata in the receipts is used: no prompts and no answers are ever stored.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, selectinload

from .receipts import RequestRow

MAX_HOURS = 24 * 7
RECENT_REQUESTS = 30
TOP_PROBLEMS = 20
SKIPPED = "skipped_too_large"
FAILED = {"failed", "stream_interrupted"}


def clamp_hours(hours: int) -> int:
    return max(1, min(hours, MAX_HOURS))


def _bucket_minutes(hours: int) -> int:
    if hours <= 6:
        return 10
    return 60 if hours <= 48 else 360


def _iso(moment: datetime) -> str:
    return moment.replace(tzinfo=UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def collect(engine: Engine, hours: int = 24, now: datetime | None = None) -> dict[str, Any]:
    """Totals, per-model figures, problems, a time series and the latest requests."""
    hours = clamp_hours(hours)
    now = (now or datetime.now(UTC)).astimezone(UTC).replace(tzinfo=None)
    since = now - timedelta(hours=hours)
    with Session(engine) as session:
        rows = session.scalars(
            select(RequestRow)
            .options(selectinload(RequestRow.attempts))
            .where(RequestRow.created_at >= since)
            .order_by(RequestRow.created_at)
        ).all()

        minutes = _bucket_minutes(hours)
        count = math.ceil(hours * 60 / minutes)
        series = [{"ok": 0, "failed": 0, "tokens": 0} for _ in range(count)]
        by_model: dict[str, dict[str, int]] = defaultdict(
            lambda: {"requests": 0, "input": 0, "output": 0, "ms": 0}
        )
        problems: Counter[tuple[str, str]] = Counter()
        totals = Counter()

        for row in rows:
            ok = row.outcome == "ok"
            real = [a for a in row.attempts if a.outcome != SKIPPED]
            totals["requests"] += 1
            totals["ok" if ok else "failed" if row.outcome in FAILED else "other"] += 1
            totals["input"] += row.input_tokens or 0
            totals["output"] += row.output_tokens or 0
            if ok:
                totals["ok_ms"] += row.duration_ms
                if len(real) >= 2:
                    totals["switched"] += 1
                model = by_model[row.served_by or "unknown"]
                model["requests"] += 1
                model["input"] += row.input_tokens or 0
                model["output"] += row.output_tokens or 0
                model["ms"] += row.duration_ms
            for attempt in row.attempts:
                if attempt.outcome == SKIPPED:
                    totals["skipped"] += 1
                if attempt.outcome != "ok":
                    problems[(attempt.target, attempt.outcome)] += 1
            slot = min(int((row.created_at - since).total_seconds() // (minutes * 60)), count - 1)
            bucket = series[max(slot, 0)]
            if ok:
                bucket["ok"] += 1
            elif row.outcome in FAILED:
                bucket["failed"] += 1
            bucket["tokens"] += (row.input_tokens or 0) + (row.output_tokens or 0)

        decided = totals["ok"] + totals["failed"]
        recent = [
            {
                "id": row.id,
                "at": _iso(row.created_at),
                "asked": row.requested_model,
                "stream": row.stream,
                "outcome": row.outcome,
                "status": row.status,
                "served_by": row.served_by,
                "input": row.input_tokens,
                "output": row.output_tokens,
                "ms": row.duration_ms,
                "attempts": [
                    {"target": a.target, "outcome": a.outcome, "ms": a.duration_ms}
                    for a in row.attempts
                ],
            }
            for row in reversed(rows[-RECENT_REQUESTS:])
        ]

    return {
        "hours": hours,
        "since": _iso(since),
        "until": _iso(now),
        "bucket_minutes": minutes,
        "totals": {
            "requests": totals["requests"],
            "ok": totals["ok"],
            "failed": totals["failed"],
            "success_rate": round(totals["ok"] / decided, 4) if decided else None,
            "switched": totals["switched"],
            "skipped_too_large": totals["skipped"],
            "input_tokens": totals["input"],
            "output_tokens": totals["output"],
            "average_ms": round(totals["ok_ms"] / totals["ok"]) if totals["ok"] else None,
        },
        "series": series,
        "by_model": sorted(
            (
                {
                    "target": target,
                    "requests": m["requests"],
                    "input_tokens": m["input"],
                    "output_tokens": m["output"],
                    "average_ms": round(m["ms"] / m["requests"]),
                }
                for target, m in by_model.items()
            ),
            key=lambda item: -item["requests"],
        ),
        "problems": [
            {"target": target, "outcome": outcome, "count": n}
            for (target, outcome), n in problems.most_common(TOP_PROBLEMS)
        ],
        "recent": recent,
    }
