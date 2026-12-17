"""Receipts: what happened to each request, stored in SQLite.

Only metadata is stored. Prompts, answers and provider error text never reach this module.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import Engine, ForeignKey, create_engine, event, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

from .router import Attempt

log = logging.getLogger(__name__)

BATCH_SIZE = 200
QUEUE_LIMIT = 10_000


class Base(DeclarativeBase):
    pass


class RequestRow(Base):
    __tablename__ = "requests"

    id: Mapped[str] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(index=True)
    requested_model: Mapped[str]
    stream: Mapped[bool]
    outcome: Mapped[str]
    status: Mapped[int]
    served_by: Mapped[str | None]
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    cost_usd: Mapped[float | None]
    duration_ms: Mapped[int]
    attempts: Mapped[list[AttemptRow]] = relationship(order_by="AttemptRow.position")


class AttemptRow(Base):
    __tablename__ = "attempts"

    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True)
    target: Mapped[str]
    outcome: Mapped[str]
    duration_ms: Mapped[int]


class QuotaEventRow(Base):
    __tablename__ = "quota_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[float] = mapped_column(index=True)
    scope: Mapped[str]
    requests: Mapped[int]
    tokens: Mapped[int]


@dataclass
class Receipt:
    id: str
    requested_model: str
    stream: bool
    outcome: str  # ok, failed, stream_interrupted, client_disconnected
    status: int
    duration_ms: int
    attempts: list[Attempt]
    served_by: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_row(self) -> RequestRow:
        return RequestRow(
            id=self.id,
            created_at=self.created_at,
            requested_model=self.requested_model,
            stream=self.stream,
            outcome=self.outcome,
            status=self.status,
            served_by=self.served_by,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cost_usd=self.cost_usd,
            duration_ms=self.duration_ms,
            attempts=[
                AttemptRow(
                    position=i, target=str(a.target), outcome=a.outcome, duration_ms=a.duration_ms
                )
                for i, a in enumerate(self.attempts, start=1)
            ],
        )


def open_database(path: str | Path) -> Engine:
    """Open the SQLite file in WAL mode and bring its schema up to date."""
    engine = create_engine(f"sqlite:///{path}")

    @event.listens_for(engine, "connect")
    def _pragmas(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    config = AlembicConfig()
    config.set_main_option("script_location", "llm_relay_kit:migrations")
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    return engine


class ReceiptWriter:
    """Writes receipts from a background thread, in batches, off the request path."""

    def __init__(self, engine: Engine):
        self._engine = engine
        self._queue: queue.Queue[Receipt | None] = queue.Queue(maxsize=QUEUE_LIMIT)
        self._thread = threading.Thread(target=self._run, name="receipt-writer", daemon=True)
        self._thread.start()

    def add(self, receipt: Receipt) -> None:
        try:
            self._queue.put_nowait(receipt)
        except queue.Full:
            log.error("receipt queue is full; receipt %s was not saved", receipt.id)

    def close(self) -> None:
        """Save what is queued, then stop."""
        self._queue.put(None)
        self._thread.join(timeout=10)
        self._engine.dispose()

    def _run(self) -> None:
        running = True
        while running:
            batch = [self._queue.get()]
            while len(batch) < BATCH_SIZE:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            running = None not in batch
            receipts = [r for r in batch if r is not None]
            if not receipts:
                continue
            try:
                with Session(self._engine) as session, session.begin():
                    session.add_all(r.to_row() for r in receipts)
            except Exception:
                # A broken disk must not take the gateway down with it.
                log.exception("could not save %d receipt(s)", len(receipts))


def describe(engine: Engine, request_id: str | None) -> str | None:
    """A readable receipt for one request (the latest if no id is given), or None."""
    with Session(engine) as session:
        if request_id:
            row = session.get(RequestRow, request_id)
        else:
            row = session.scalars(
                select(RequestRow).order_by(RequestRow.created_at.desc()).limit(1)
            ).first()
        if row is None:
            return None

        if row.input_tokens is None and row.output_tokens is None:
            tokens, cost = "not reported by the provider", "unknown"
        else:
            tokens = f"{row.input_tokens or 0} in, {row.output_tokens or 0} out"
            cost = "unpriced" if row.cost_usd is None else f"${row.cost_usd:.6f}"

        lines = [
            f"Request    {row.id}",
            f"When       {row.created_at:%Y-%m-%d %H:%M:%S} UTC",
            f"Asked for  {row.requested_model}{' (stream)' if row.stream else ''}",
            f"Result     {row.outcome}, HTTP {row.status}, {row.duration_ms} ms",
            f"Served by  {row.served_by or 'nobody'}",
            f"Tokens     {tokens}",
            f"Cost       {cost}",
            "Attempts",
        ]
        width = max((len(a.target) for a in row.attempts), default=0)
        lines += [
            f"  {a.position}. {a.target:<{width}}  {a.outcome}  {a.duration_ms} ms"
            for a in row.attempts
        ]
        return "\n".join(lines)
