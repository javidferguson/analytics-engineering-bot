"""
User profile management.
Reads and writes user preferences from the PostgreSQL user_preferences table.
Provides typed access to per-user defaults (datasource, output format, timezone).
"""
from __future__ import annotations

import os
from typing import Any

import psycopg
import structlog

log = structlog.get_logger(__name__)

DEFAULT_PREFERENCES: dict[str, Any] = {
    "preferred_datasource": "postgres",
    "preferred_output_format": "html",
    "timezone": "UTC",
}


class UserProfile:
    """Reads and updates user preferences from the ona_memory database."""

    def __init__(self):
        # Strip SQLAlchemy driver prefix so psycopg3 can parse the URL directly
        raw = os.environ["POSTGRES_URL"]
        self._dsn = raw.replace("postgresql+psycopg://", "postgresql://")

    async def load(self, user_id: str) -> dict[str, Any]:
        """Load preferences for a user; returns defaults if user not found."""
        try:
            async with await psycopg.AsyncConnection.connect(self._dsn) as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        SELECT preferred_datasource, preferred_output_format, timezone, metadata
                        FROM user_preferences
                        WHERE user_id = %s
                        """,
                        (user_id,),
                    )
                    row = await cur.fetchone()
                    if row:
                        prefs = {
                            "preferred_datasource": row[0],
                            "preferred_output_format": row[1],
                            "timezone": row[2],
                        }
                        if row[3]:
                            prefs.update(row[3])
                        log.info("user_profile.loaded", user_id=user_id)
                        return prefs
        except Exception as e:
            log.warning("user_profile.load_failed", user_id=user_id, error=str(e))
        return dict(DEFAULT_PREFERENCES)

    async def save(self, user_id: str, preferences: dict[str, Any]) -> None:
        """Upsert user preferences extracted from the conversation."""
        try:
            async with await psycopg.AsyncConnection.connect(self._dsn) as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO user_preferences
                            (user_id, preferred_datasource, preferred_output_format, timezone, updated_at)
                        VALUES (%s, %s, %s, %s, NOW())
                        ON CONFLICT (user_id) DO UPDATE
                            SET preferred_datasource   = EXCLUDED.preferred_datasource,
                                preferred_output_format = EXCLUDED.preferred_output_format,
                                timezone                = EXCLUDED.timezone,
                                updated_at              = NOW()
                        """,
                        (
                            user_id,
                            preferences.get("preferred_datasource", DEFAULT_PREFERENCES["preferred_datasource"]),
                            preferences.get("preferred_output_format", DEFAULT_PREFERENCES["preferred_output_format"]),
                            preferences.get("timezone", DEFAULT_PREFERENCES["timezone"]),
                        ),
                    )
                await conn.commit()
            log.info("user_profile.saved", user_id=user_id)
        except Exception as e:
            log.warning("user_profile.save_failed", user_id=user_id, error=str(e))


_instance: UserProfile | None = None


def get_user_profile() -> UserProfile:
    global _instance
    if _instance is None:
        _instance = UserProfile()
    return _instance
