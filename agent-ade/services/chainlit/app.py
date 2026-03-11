"""
Chainlit UI application.
Handles user authentication, rate limiting, file uploads, and agent communication.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import chainlit as cl
import httpx
import redis.asyncio as aioredis
import structlog

log = structlog.get_logger(__name__)

AGENT_URL = os.getenv("AGENT_SERVICE_URL", "http://agent:8080")
RATE_LIMIT_RPM = int(os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "20"))
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")
DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))

# File types the agent can work with
SUPPORTED_EXTENSIONS = {".parquet", ".csv", ".json", ".jsonl", ".xlsx", ".xls", ".txt"}


# ── Auth ──────────────────────────────────────────────────────────────────────

def _load_users() -> dict[str, str]:
    """Load username:password_hash pairs from env."""
    raw = os.getenv("CHAINLIT_USERS", "")
    users = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if ":" in entry:
            username, pw_hash = entry.split(":", 1)
            users[username.strip()] = pw_hash.strip()
    return users


_USERS = _load_users()


@cl.password_auth_callback
def auth_callback(username: str, password: str) -> Optional[cl.User]:
    pw_hash = hashlib.sha256(password.encode()).hexdigest()
    stored_hash = _USERS.get(username)
    if stored_hash and hmac.compare_digest(pw_hash, stored_hash):
        return cl.User(
            identifier=username,
            metadata={"role": "user", "provider": "credentials"},
        )
    return None


# ── Rate limiting ─────────────────────────────────────────────────────────────

async def _check_rate_limit(user_id: str) -> bool:
    """Token bucket rate limiter backed by Redis. Returns True if allowed."""
    try:
        r = aioredis.from_url(
            REDIS_URL,
            password=REDIS_PASSWORD if REDIS_PASSWORD else None,
            decode_responses=True,
        )
        key = f"rate:{user_id}"
        window = 60
        now = int(time.time())
        bucket_key = f"{key}:{now // window}"

        count = await r.incr(bucket_key)
        if count == 1:
            await r.expire(bucket_key, window * 2)

        await r.aclose()
        return count <= RATE_LIMIT_RPM

    except Exception as e:
        log.warning("rate_limit.redis_error", error=str(e))
        return True  # Fail open if Redis is unavailable


# ── File upload handling ──────────────────────────────────────────────────────

async def _handle_uploads(elements: list) -> list[dict]:
    """
    Save any attached files to /app/data/ and return metadata about each.
    Files are saved with their original name; duplicates get a short suffix.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    for element in elements:
        if not hasattr(element, "path") or not element.path:
            continue

        src = Path(element.path)
        ext = src.suffix.lower()
        name = element.name or src.name

        if ext not in SUPPORTED_EXTENSIONS:
            log.warning("upload.unsupported_type", name=name, ext=ext)
            continue

        # Avoid overwriting existing files with the same name
        dest = DATA_DIR / name
        if dest.exists():
            stem = Path(name).stem
            dest = DATA_DIR / f"{stem}_{uuid.uuid4().hex[:6]}{ext}"

        shutil.copy2(src, dest)
        file_size_mb = dest.stat().st_size / (1024 * 1024)

        log.info("upload.saved", filename=dest.name, size_mb=round(file_size_mb, 2))
        saved.append({
            "filename": dest.name,
            "path": str(dest),
            "ext": ext,
            "size_mb": round(file_size_mb, 2),
        })

    return saved


def _build_upload_context(uploads: list[dict], user_message: str) -> str:
    """
    Prepend file context to the user's message so the agent knows what was uploaded.
    """
    lines = []
    for f in uploads:
        ext = f["ext"]
        if ext == ".parquet":
            lines.append(
                f"The user uploaded a Parquet file: `{f['path']}` ({f['size_mb']} MB). "
                "You can query it directly with DuckDB using `read_parquet('{path}')` "
                "or load it into a persistent DuckDB table."
            )
        elif ext in (".csv", ".txt"):
            lines.append(
                f"The user uploaded a CSV file: `{f['path']}` ({f['size_mb']} MB). "
                "You can query it with DuckDB using `read_csv('{path}')` "
                "or load it into PostgreSQL using psql \\copy."
            )
        elif ext in (".json", ".jsonl"):
            lines.append(
                f"The user uploaded a JSON file: `{f['path']}` ({f['size_mb']} MB). "
                "You can query it with DuckDB using `read_json('{path}')`."
            )
        elif ext in (".xlsx", ".xls"):
            lines.append(
                f"The user uploaded an Excel file: `{f['path']}` ({f['size_mb']} MB). "
                "Convert it to CSV or use pandas `read_excel` before querying."
            )

    if lines:
        upload_note = "\n".join(lines)
        return f"{upload_note}\n\nUser message: {user_message}" if user_message.strip() else upload_note

    return user_message


# ── Chainlit lifecycle ────────────────────────────────────────────────────────

@cl.on_chat_start
async def on_start():
    user = cl.user_session.get("user")
    user_id = user.identifier if user else "anonymous"
    thread_id = cl.user_session.get("id") or uuid.uuid4().hex

    cl.user_session.set("thread_id", thread_id)
    cl.user_session.set("user_id", user_id)

    await cl.Message(
        content=(
            "Hello! I'm **ONA**, your data engineering and analytics assistant.\n\n"
            "I can help you with:\n"
            "- Writing and optimizing SQL queries\n"
            "- Exploring schemas across PostgreSQL, BigQuery, Redshift, Athena, and DuckDB\n"
            "- Running analyses and surfacing insights\n"
            "- Generating PDF and HTML reports\n"
            "- Creating Metabase dashboards and questions\n\n"
            "You can also **attach a file** (CSV, Parquet, JSON, Excel) directly in the chat "
            "and I'll load it for you.\n\n"
            "What would you like to work on?"
        ),
        author="ONA",
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    user_id = cl.user_session.get("user_id", "anonymous")
    thread_id = cl.user_session.get("thread_id", uuid.uuid4().hex)

    # Rate limit check
    allowed = await _check_rate_limit(user_id)
    if not allowed:
        await cl.Message(
            content=f"You've reached the rate limit of {RATE_LIMIT_RPM} requests/minute. Please wait a moment.",
            author="ONA",
        ).send()
        return

    # ── Handle file uploads ───────────────────────────────────────────────────
    agent_message = message.content or ""

    if message.elements:
        uploads = await _handle_uploads(message.elements)

        if uploads:
            # Acknowledge uploads immediately before sending to the agent
            upload_lines = [
                f"- **{u['filename']}** ({u['size_mb']} MB) saved to `{u['path']}`"
                for u in uploads
            ]
            await cl.Message(
                content=(
                    f"File{'s' if len(uploads) > 1 else ''} uploaded successfully:\n"
                    + "\n".join(upload_lines)
                    + "\n\nAnalyzing..."
                ),
                author="ONA",
            ).send()

            # Enrich the message sent to the agent with file context
            agent_message = _build_upload_context(uploads, agent_message)

        elif message.elements and not uploads:
            await cl.Message(
                content=(
                    f"Unsupported file type. I can work with: "
                    f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                ),
                author="ONA",
            ).send()
            if not agent_message.strip():
                return

    # If nothing to send to the agent after processing uploads, stop here
    if not agent_message.strip():
        return

    # ── Stream the agent response ─────────────────────────────────────────────
    msg = cl.Message(content="", author="ONA")
    artifacts: list[dict] = []
    agents_invoked: list[str] = []

    async with cl.Step(name="Thinking...", show_input=False) as step:
        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                async with client.stream(
                    "POST",
                    f"{AGENT_URL}/stream",
                    json={
                        "message": agent_message,
                        "thread_id": thread_id,
                        "user_id": user_id,
                    },
                ) as response:
                    response.raise_for_status()
                    await msg.send()  # open the message bubble immediately

                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        raw = line[6:]
                        if raw == "[DONE]":
                            break

                        event = json.loads(raw)
                        etype = event.get("type")

                        if etype == "token":
                            await msg.stream_token(event["content"])
                        elif etype == "step":
                            step.output = f"Running {event['agent']} agent..."
                        elif etype == "done":
                            artifacts = event.get("artifacts", [])
                            agents_invoked = event.get("agents_invoked", [])
                        elif etype == "error":
                            await msg.stream_token(f"\n\nError: {event['message']}")

        except httpx.TimeoutException:
            await cl.Message(
                content="The request timed out. The query may be too complex — try breaking it into smaller steps.",
                author="ONA",
            ).send()
            return
        except Exception as e:
            log.error("agent_call.failed", error=str(e))
            await cl.Message(
                content=f"An error occurred: {e}",
                author="ONA",
            ).send()
            return

        await msg.update()
        step.output = f"Agents used: {', '.join(agents_invoked)}"

    # ── Deliver downloadable artifacts ────────────────────────────────────────
    for artifact in artifacts:
        artifact_type = artifact.get("type", "file")
        artifact_path = artifact.get("path", "")

        if not artifact_path:
            continue

        if artifact_type in ("pdf", "html"):
            filename = Path(artifact_path).name
            local_path = ARTIFACTS_DIR / filename
            if local_path.exists():
                # Send as a native Chainlit file attachment — no routing issues,
                # works as a direct browser download.
                await cl.Message(
                    content=f"Your {artifact_type.upper()} report is ready:",
                    elements=[cl.File(name=filename, path=str(local_path))],
                    author="ONA",
                ).send()
            else:
                await cl.Message(
                    content=f"Report generated but file not found at `{local_path}`. Check the artifacts volume.",
                    author="ONA",
                ).send()

        elif artifact_type == "metabase":
            await cl.Message(
                content=f"View in Metabase: [{artifact_path}]({artifact_path})",
                author="ONA",
            ).send()


@cl.on_chat_end
async def on_end():
    log.info("chat.ended", user_id=cl.user_session.get("user_id"))
