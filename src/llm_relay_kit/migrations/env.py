"""Alembic environment. The connection is supplied by llm_relay_kit.receipts.open_database."""

from alembic import context

context.configure(connection=context.config.attributes["connection"])
with context.begin_transaction():
    context.run_migrations()
