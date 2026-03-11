"""
File tools: read, grep, search_replace, write.
All paths are relative to CODEBASE_PATH. Path traversal is rejected.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import structlog
from langchain_core.tools import tool
from pydantic import BaseModel, Field

log = structlog.get_logger(__name__)


def _get_codebase_path() -> Path:
    return Path(os.getenv("CODEBASE_PATH", "/app"))


def _resolve_path(path: str) -> Path:
    """Resolve path relative to CODEBASE_PATH. Reject if outside workspace."""
    base = _get_codebase_path().resolve()
    # Treat as relative: strip leading slash
    rel = path.lstrip("/")
    full = (base / rel).resolve()
    if not str(full).startswith(str(base)):
        raise ValueError(f"Path outside workspace: {path}")
    return full


# ── Tool: read_file ───────────────────────────────────────────────────────────


class ReadFileInput(BaseModel):
    path: str = Field(description="File path relative to codebase root")
    offset: int | None = Field(None, description="Line number to start reading (1-based)")
    limit: int | None = Field(None, description="Max number of lines to read")


@tool(args_schema=ReadFileInput)
def read_file_tool(path: str, offset: int | None = None, limit: int | None = None) -> str:
    """Read a file from the codebase. Use offset and limit for large files."""
    try:
        fp = _resolve_path(path)
    except ValueError as e:
        return str(e)

    if not fp.exists():
        return f"File not found: {path}"
    if not fp.is_file():
        return f"Not a file: {path}"

    try:
        content = fp.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        log.warning("read_file.error", path=path, error=str(e))
        return f"Error reading file: {e}"

    lines = content.splitlines()
    if offset is not None or limit is not None:
        start = (offset or 1) - 1
        end = start + (limit or len(lines)) if limit else len(lines)
        lines = lines[start:end]
        content = "\n".join(lines)

    return content


# ── Tool: grep ────────────────────────────────────────────────────────────────


class GrepInput(BaseModel):
    pattern: str = Field(description="Regex pattern to search for")
    path: str | None = Field(None, description="Directory or file to search (relative to codebase root)")
    glob: str | None = Field(None, description="Glob pattern to filter files, e.g. '*.py'")
    output_mode: str = Field(
        default="content",
        description="'content' for matching lines, 'files_with_matches' for file paths only",
    )


@tool(args_schema=GrepInput)
def grep_tool(
    pattern: str,
    path: str | None = None,
    glob: str | None = None,
    output_mode: str = "content",
) -> str:
    """Search for exact text or regex pattern in files. Use for symbol lookups, exact matches."""
    try:
        base = _get_codebase_path().resolve()
        search_root = base / path if path else base
        search_root = search_root.resolve()
        if not str(search_root).startswith(str(base)):
            return f"Path outside workspace: {path}"
    except Exception as e:
        return str(e)

    if not search_root.exists():
        return f"Path not found: {path or '.'}"

    try:
        regex = re.compile(pattern)
    except re.error as e:
        return f"Invalid regex: {e}"

    try:
        if search_root.is_file():
            files = [search_root]
        else:
            glob_pattern = glob or "*"
            files = list(search_root.rglob(glob_pattern))
            files = [f for f in files if f.is_file()]

        # Skip ignored dirs
        skip = {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build"}
        files = [f for f in files if not any(p in f.parts for p in skip)]

    except Exception as e:
        return f"Error listing files: {e}"

    matches: list[str] = []
    for fp in files:
        try:
            rel = fp.relative_to(base)
            text = fp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                if output_mode == "files_with_matches":
                    matches.append(str(rel))
                    break
                matches.append(f"{rel}:{i}: {line}")

    if not matches:
        return f"No matches for pattern: {pattern}"

    if output_mode == "files_with_matches":
        return "\n".join(sorted(set(matches)))
    return "\n".join(matches[:100])  # Cap at 100 lines


# ── Tool: search_replace ──────────────────────────────────────────────────────


class SearchReplaceInput(BaseModel):
    path: str = Field(description="File path relative to codebase root")
    old_string: str = Field(description="Exact string to replace (must match exactly)")
    new_string: str = Field(description="Replacement string")


@tool(args_schema=SearchReplaceInput)
def search_replace_tool(path: str, old_string: str, new_string: str) -> str:
    """Replace exact string in a file. Preserves indentation. Fails if old_string not found or not unique."""
    try:
        fp = _resolve_path(path)
    except ValueError as e:
        return str(e)

    if not fp.exists():
        return f"File not found: {path}"
    if not fp.is_file():
        return f"Not a file: {path}"

    try:
        content = fp.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return f"Error reading file: {e}"

    if content.count(old_string) == 0:
        return f"String not found in file: {path}"
    if content.count(old_string) > 1:
        return f"String appears multiple times; use a more specific old_string"

    new_content = content.replace(old_string, new_string, 1)
    try:
        fp.write_text(new_content, encoding="utf-8")
    except Exception as e:
        return f"Error writing file: {e}"

    return f"Replaced 1 occurrence in {path}"


# ── Tool: write ───────────────────────────────────────────────────────────────


class WriteInput(BaseModel):
    path: str = Field(description="File path relative to codebase root")
    content: str = Field(description="Content to write (overwrites existing file)")


@tool(args_schema=WriteInput)
def write_tool(path: str, content: str) -> str:
    """Create or overwrite a file. Creates parent directories if needed."""
    try:
        fp = _resolve_path(path)
    except ValueError as e:
        return str(e)

    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    except Exception as e:
        return f"Error writing file: {e}"

    return f"Wrote {path}"
