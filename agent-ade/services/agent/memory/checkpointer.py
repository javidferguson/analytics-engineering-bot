"""
PostgreSQL-backed LangGraph checkpointer.
Provides durable, thread-scoped conversation state persistence.
"""
from __future__ import annotations

import os

import structlog
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

log = structlog.get_logger(__name__)

_checkpointer: AsyncPostgresSaver | None = None


async def get_checkpointer() -> AsyncPostgresSaver:
    """Return a singleton async PostgresSaver, initializing tables on first call."""
    global _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    postgres_url = os.environ["POSTGRES_URL"]
    # AsyncConnectionPool uses the native psycopg URI (strip SQLAlchemy driver suffix)
    conn_string = postgres_url.replace("postgresql+psycopg://", "postgresql://")
    log.info("checkpointer.init", url=conn_string.split("@")[-1])

    pool = AsyncConnectionPool(
        conninfo=conn_string,
        max_size=20,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=False,
    )
    await pool.open()

    _checkpointer = AsyncPostgresSaver(pool)
    await _checkpointer.setup()
    log.info("checkpointer.ready")
    return _checkpointer
