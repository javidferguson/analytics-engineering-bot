"""
Metabase REST API tool.
Creates/updates questions and dashboards via the Metabase API.
"""
from __future__ import annotations

import os
from typing import Any

import httpx
import structlog
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

log = structlog.get_logger(__name__)

METABASE_URL = os.getenv("METABASE_URL", "")


class MetabaseSession:
    """Manages Metabase session token with auto-refresh."""

    _token: str | None = None

    @classmethod
    def get_token(cls) -> str:
        if cls._token:
            return cls._token
        resp = httpx.post(
            f"{METABASE_URL}/api/session",
            json={
                "username": os.environ["METABASE_USERNAME"],
                "password": os.environ["METABASE_PASSWORD"],
            },
            timeout=10,
        )
        resp.raise_for_status()
        cls._token = resp.json()["id"]
        return cls._token

    @classmethod
    def headers(cls) -> dict[str, str]:
        return {"X-Metabase-Session": cls.get_token(), "Content-Type": "application/json"}

    @classmethod
    def invalidate(cls):
        cls._token = None


def _mb_get(path: str) -> Any:
    resp = httpx.get(f"{METABASE_URL}/api{path}", headers=MetabaseSession.headers(), timeout=15)
    if resp.status_code == 401:
        MetabaseSession.invalidate()
        resp = httpx.get(f"{METABASE_URL}/api{path}", headers=MetabaseSession.headers(), timeout=15)
    resp.raise_for_status()
    return resp.json()


def _mb_post(path: str, payload: dict) -> Any:
    resp = httpx.post(f"{METABASE_URL}/api{path}", json=payload, headers=MetabaseSession.headers(), timeout=30)
    if resp.status_code == 401:
        MetabaseSession.invalidate()
        resp = httpx.post(f"{METABASE_URL}/api{path}", json=payload, headers=MetabaseSession.headers(), timeout=30)
    resp.raise_for_status()
    return resp.json()


class MetabaseToolInput(BaseModel):
    action: str = Field(
        description=(
            "Action to perform: 'create_question', 'list_databases', "
            "'list_questions', 'create_dashboard', 'add_question_to_dashboard'"
        )
    )
    title: str | None = Field(None, description="Title for question or dashboard")
    sql: str | None = Field(None, description="Native SQL query for a new question")
    database_id: int | None = Field(None, description="Metabase database ID (use list_databases to find)")
    collection_id: int | None = Field(None, description="Metabase collection to save into (optional)")
    question_id: int | None = Field(None, description="Question ID for dashboard operations")
    dashboard_id: int | None = Field(None, description="Dashboard ID for add_question_to_dashboard")


@tool(args_schema=MetabaseToolInput)
def metabase_tool(
    action: str,
    title: str | None = None,
    sql: str | None = None,
    database_id: int | None = None,
    collection_id: int | None = None,
    question_id: int | None = None,
    dashboard_id: int | None = None,
) -> str:
    """Interact with Metabase: create questions/dashboards, list databases and existing questions."""
    try:
        if action == "list_databases":
            dbs = _mb_get("/database")
            lines = ["## Metabase Databases", ""]
            for db in dbs.get("data", []):
                lines.append(f"- **ID {db['id']}**: {db['name']} ({db['engine']})")
            return "\n".join(lines)

        if action == "list_questions":
            items = _mb_get("/card")
            lines = ["## Existing Metabase Questions (last 20)", ""]
            for card in items[:20]:
                lines.append(f"- **ID {card['id']}**: {card['name']} (DB: {card.get('database_id')})")
            return "\n".join(lines)

        if action == "create_question":
            if not title or not sql or not database_id:
                return "Error: 'title', 'sql', and 'database_id' are required for create_question."
            payload = {
                "name": title,
                "dataset_query": {
                    "type": "native",
                    "native": {"query": sql},
                    "database": database_id,
                },
                "display": "table",
                "visualization_settings": {},
            }
            if collection_id:
                payload["collection_id"] = collection_id
            result = _mb_post("/card", payload)
            card_id = result["id"]
            card_url = f"{METABASE_URL}/question/{card_id}"
            return (
                f"Question created successfully!\n"
                f"- **ID**: {card_id}\n"
                f"- **Name**: {title}\n"
                f"- **URL**: {card_url}\n\n"
                f"[ARTIFACT:metabase|{card_url}]"
            )

        if action == "create_dashboard":
            if not title:
                return "Error: 'title' is required for create_dashboard."
            payload = {"name": title}
            if collection_id:
                payload["collection_id"] = collection_id
            result = _mb_post("/dashboard", payload)
            dash_id = result["id"]
            dash_url = f"{METABASE_URL}/dashboard/{dash_id}"
            return (
                f"Dashboard created!\n"
                f"- **ID**: {dash_id}\n"
                f"- **URL**: {dash_url}\n\n"
                f"[ARTIFACT:metabase|{dash_url}]"
            )

        if action == "add_question_to_dashboard":
            if not dashboard_id or not question_id:
                return "Error: 'dashboard_id' and 'question_id' are required."
            _mb_post(
                f"/dashboard/{dashboard_id}/cards",
                {"cardId": question_id, "row": 0, "col": 0, "size_x": 12, "size_y": 8},
            )
            return f"Question {question_id} added to dashboard {dashboard_id}."

        return f"Unknown action: {action}"

    except httpx.HTTPStatusError as e:
        log.error("metabase.http_error", status=e.response.status_code, body=e.response.text)
        return f"Metabase API error ({e.response.status_code}): {e.response.text}"
    except Exception as e:
        log.error("metabase.error", error=str(e))
        return f"Metabase error: {e}"
