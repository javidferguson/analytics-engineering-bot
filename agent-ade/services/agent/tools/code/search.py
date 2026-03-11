"""
Codebase semantic search using ChromaDB and OpenAI embeddings.
Lazy indexing on first search; simple chunking by def/class for Python.
"""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

import chromadb
import structlog
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from pydantic import BaseModel, Field

log = structlog.get_logger(__name__)

COLLECTION_NAME = "ona_code"
TOP_K = 10
CHUNK_SIZE = 500
_IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build"}


def _get_codebase_path() -> Path:
    return Path(os.getenv("CODEBASE_PATH", "/app"))


def _get_chroma_client():
    return chromadb.HttpClient(
        host=os.getenv("CHROMADB_HOST", "chromadb"),
        port=int(os.getenv("CHROMADB_PORT", "8000")),
        headers={"Authorization": f"Bearer {os.environ['CHROMADB_TOKEN']}"},
    )


class CodeIndex:
    """ChromaDB-backed code index. Lazy indexing on first query if empty."""

    def __init__(self):
        self._client = _get_chroma_client()
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    def _chunk_file(self, content: str, filepath: str) -> list[tuple[str, int, int]]:
        """Return list of (chunk_text, line_start, line_end)."""
        lines = content.splitlines()
        if not lines:
            return []

        ext = Path(filepath).suffix.lower()
        chunks: list[tuple[str, int, int]] = []

        if ext == ".py":
            # Split by def, class, async def
            pattern = re.compile(r"^(\s*(?:async\s+)?def\s|\s*class\s)")
            current: list[str] = []
            start_line = 1
            for i, line in enumerate(lines, 1):
                if pattern.match(line) and current:
                    chunk_text = "\n".join(current)
                    if chunk_text.strip():
                        chunks.append((chunk_text, start_line, i - 1))
                    current = [line]
                    start_line = i
                else:
                    current.append(line)
            if current:
                chunk_text = "\n".join(current)
                if chunk_text.strip():
                    chunks.append((chunk_text, start_line, len(lines)))
        else:
            # Generic: ~500 char chunks
            text = content
            pos = 0
            line_num = 1
            while pos < len(text):
                end = min(pos + CHUNK_SIZE, len(text))
                chunk = text[pos:end]
                line_count = chunk.count("\n") + (1 if chunk else 0)
                if chunk.strip():
                    chunks.append((chunk, line_num, line_num + line_count - 1))
                pos = end
                line_num += line_count

        return chunks

    def _should_index(self, path: Path) -> bool:
        if not path.is_file():
            return False
        for part in path.parts:
            if part in _IGNORE_DIRS:
                return False
        return path.suffix.lower() in {".py", ".js", ".ts", ".tsx", ".jsx", ".sql", ".yaml", ".yml", ".md", ".json"}

    def index(self, root: Path | None = None) -> int:
        """Index codebase. Returns number of chunks indexed."""
        root = root or _get_codebase_path()
        if not root.exists():
            log.warning("code_index.root_missing", path=str(root))
            return 0

        ids_list: list[str] = []
        docs_list: list[str] = []
        metas_list: list[dict] = []

        for filepath in root.rglob("*"):
            if not self._should_index(filepath):
                continue
            try:
                content = filepath.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                log.warning("code_index.read_error", path=str(filepath), error=str(e))
                continue

            rel_path = str(filepath.relative_to(root))
            for chunk_text, line_start, line_end in self._chunk_file(content, rel_path):
                doc_id = uuid.uuid4().hex
                ids_list.append(doc_id)
                docs_list.append(chunk_text)
                metas_list.append({
                    "filepath": rel_path,
                    "line_start": line_start,
                    "line_end": line_end,
                })

        if ids_list:
            embeddings = self._embeddings.embed_documents(docs_list)
            self._collection.add(
                ids=ids_list,
                embeddings=embeddings,
                documents=docs_list,
                metadatas=metas_list,
            )
            log.info("code_index.indexed", chunks=len(ids_list), root=str(root))

        return len(ids_list)

    def query(self, query: str, target_directories: list[str] | None = None, top_k: int = TOP_K) -> list[dict]:
        """Semantic search. Returns list of {filepath, line_start, line_end, content}."""
        embedding = self._embeddings.embed_query(query)

        count = self._collection.count()
        if count == 0:
            self.index()

        n_results = min(top_k * 2 if target_directories else top_k, self._collection.count())
        if n_results == 0:
            return []

        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            include=["documents", "metadatas"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0] or []

        out = []
        for doc, meta in zip(docs, metas):
            fp = meta.get("filepath", "")
            if target_directories:
                if not any(fp.startswith(d) or fp.startswith(d + "/") for d in target_directories):
                    continue
            out.append({
                "filepath": fp,
                "line_start": meta.get("line_start", 0),
                "line_end": meta.get("line_end", 0),
                "content": doc or "",
            })
            if len(out) >= top_k:
                break
        return out


_index: CodeIndex | None = None


def _get_code_index() -> CodeIndex:
    global _index
    if _index is None:
        _index = CodeIndex()
    return _index


class CodebaseSearchInput(BaseModel):
    query: str = Field(description="Natural language question about the codebase, e.g. 'Where is authentication handled?'")
    target_directories: list[str] | None = Field(
        None,
        description="Optional list of directory paths to limit search (relative to codebase root)",
    )
    num_results: int = Field(default=10, description="Max number of results to return (default 10)")


@tool(args_schema=CodebaseSearchInput)
def codebase_search_tool(
    query: str,
    target_directories: list[str] | None = None,
    num_results: int = 10,
) -> str:
    """
    Semantic search over the codebase. Finds code by meaning, not exact text.
    Use for: exploring the codebase, finding where X is defined, understanding how Y works.
    """
    index = _get_code_index()
    results = index.query(query, target_directories=target_directories, top_k=num_results)
    if not results:
        return "No relevant code found."

    lines = []
    for i, r in enumerate(results, 1):
        fp = r["filepath"]
        start = r["line_start"]
        end = r["line_end"]
        content = r["content"]
        lines.append(f"--- {fp} (lines {start}-{end}) ---")
        lines.append(content)
        lines.append("")
    return "\n".join(lines).strip()
