"""
ChromaDB-backed long-term semantic memory.
Stores summaries of past conversations, queries, and insights.
Retrieved via similarity search at the start of each session.

Memory types stored:
  - "conversation_summary": high-level summary of a completed conversation
  - "learning": reusable fact extracted via A-MEM style LLM extraction

A-MEM approach (arxiv 2502.12110): the LLM decides what to remember (ADD),
what to update (supersedes existing), or skip (duplicate). New memories trigger
re-evaluation of related past memories via keyword/tag linking.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from typing import Any

import chromadb
import structlog
from langchain_openai import OpenAIEmbeddings

log = structlog.get_logger(__name__)

COLLECTION_NAME = "ona_memory"
TOP_K = 5  # Number of memories to retrieve per query

# Max characters of conversation text sent to the extraction LLM
_EXTRACT_MAX_CHARS = 6000


class VectorMemory:
    """Long-term semantic memory backed by ChromaDB."""

    def __init__(self):
        self._client = chromadb.HttpClient(
            host=os.getenv("CHROMADB_HOST", "chromadb"),
            port=int(os.getenv("CHROMADB_PORT", "8000")),
            headers={"Authorization": f"Bearer {os.environ['CHROMADB_TOKEN']}"},
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    def store(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        user_id: str = "",
    ) -> str:
        """Embed and store a memory entry."""
        doc_id = uuid.uuid4().hex
        embedding = self._embeddings.embed_query(text)
        meta = {
            "user_id": user_id,
            "created_at": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }
        self._collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[meta],
        )
        log.info("vector_memory.stored", doc_id=doc_id, user_id=user_id)
        return doc_id

    def retrieve(self, query: str, user_id: str = "", top_k: int = TOP_K) -> list[str]:
        """Retrieve the most semantically similar memories for a query."""
        count = self._collection.count()
        if count == 0:
            return []

        embedding = self._embeddings.embed_query(query)
        where_filter = {"user_id": user_id} if user_id else None

        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, count),
            where=where_filter,
            include=["documents", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        log.info("vector_memory.retrieved", count=len(docs), user_id=user_id)
        return docs

    def build_memory_context(self, query: str, user_id: str = "") -> str:
        """Return a formatted string of relevant past memories for injection into agent context."""
        memories = self.retrieve(query, user_id=user_id)
        if not memories:
            return ""
        lines = ["## Relevant past context:", ""]
        for i, mem in enumerate(memories, 1):
            lines.append(f"{i}. {mem}")
        return "\n".join(lines)

    def store_conversation_summary(
        self,
        thread_id: str,
        user_id: str,
        summary: str,
        agent_type: str = "supervisor",
    ) -> None:
        """Persist a summary of a completed conversation turn for future retrieval."""
        self.store(
            text=summary,
            metadata={"thread_id": thread_id, "agent_type": agent_type, "type": "conversation_summary"},
            user_id=user_id,
        )

    def get_linked_memories(self, memory_text: str, user_id: str = "", top_k: int = 3) -> list[str]:
        """
        Retrieve memories linked to a given memory by semantic similarity.
        Used for A-MEM-style context enrichment when storing a new memory.
        """
        return self.retrieve(memory_text, user_id=user_id, top_k=top_k)

    def extract_and_store(
        self,
        conversation_text: str,
        user_id: str,
        thread_id: str = "",
    ) -> None:
        """
        A-MEM style agentic memory extraction (arxiv 2502.12110).

        Uses an LLM to extract salient, reusable facts from the conversation.
        For each fact, checks existing memories and applies ADD / UPDATE / SKIP logic:
          - ADD:    genuinely new information
          - UPDATE: supersedes an existing memory (old is kept; new is added with higher recency)
          - SKIP:   duplicate of existing memory
        """
        if not conversation_text.strip():
            return

        try:
            llm = self._get_extraction_llm()

            # Step 1: extract salient facts
            extract_prompt = (
                "Extract the most important, reusable facts from this conversation that would "
                "help a future AI assistant serve this user better.\n\n"
                "Focus on:\n"
                "- User preferences (datasource, output format, communication style)\n"
                "- Technical context (project paths, table names, recurring tasks)\n"
                "- Domain knowledge (business rules, data patterns the user cares about)\n"
                "- Constraints or requirements the user has mentioned\n\n"
                f"Conversation:\n{conversation_text[:_EXTRACT_MAX_CHARS]}\n\n"
                "Return a JSON array of concise fact strings (max 10). "
                "Each fact must be self-contained (no pronouns without context). "
                "If no reusable facts exist, return [].\n"
                "Return ONLY the JSON array, no other text."
            )

            response = llm.invoke(extract_prompt)
            raw = response.content if hasattr(response, "content") else str(response)

            try:
                facts: list[str] = json.loads(raw)
                if not isinstance(facts, list):
                    return
            except json.JSONDecodeError:
                log.warning("vector_memory.extract_json_failed", user_id=user_id)
                return

            added = 0
            for fact in facts:
                if not fact or not isinstance(fact, str):
                    continue

                similar = self.retrieve(fact, user_id=user_id, top_k=1)

                if similar:
                    # Let the LLM decide: ADD, UPDATE, or SKIP
                    decision_prompt = (
                        f"Existing memory: {similar[0]}\n"
                        f"New fact: {fact}\n\n"
                        "Is the new fact:\n"
                        "A) New information that should be ADDED alongside the existing memory\n"
                        "B) An UPDATE that supersedes the existing memory\n"
                        "C) A DUPLICATE (essentially the same as existing)\n\n"
                        "Return only one word: ADD, UPDATE, or SKIP"
                    )
                    decision = llm.invoke(decision_prompt)
                    decision_text = (
                        decision.content if hasattr(decision, "content") else str(decision)
                    ).strip().upper()

                    if "SKIP" in decision_text:
                        continue

                self.store(
                    text=fact,
                    metadata={"thread_id": thread_id, "type": "learning"},
                    user_id=user_id,
                )
                added += 1

            log.info(
                "vector_memory.extract_and_store",
                facts_found=len(facts),
                facts_stored=added,
                user_id=user_id,
            )

        except Exception as e:
            log.warning("vector_memory.extract_and_store_failed", user_id=user_id, error=str(e))

    def _get_extraction_llm(self):
        """Return the LLM used for memory extraction (falls back to OpenAI gpt-4o-mini)."""
        provider = os.getenv("MEMORY_LLM_PROVIDER", os.getenv("LLM_PROVIDER", "openai")).lower()
        model = os.getenv("MEMORY_LLM_MODEL", "gpt-4o-mini")

        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model, temperature=0)
        if provider == "ollama":
            from langchain_ollama import ChatOllama
            return ChatOllama(
                model=os.getenv("MEMORY_LLM_MODEL", "qwen3:4b"),
                base_url=os.getenv("OLLAMA_HOST", "http://ollama:11434"),
                num_ctx=int(os.getenv("OLLAMA_CONTEXT_LIMIT", "4096")),
            )
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0)


_instance: VectorMemory | None = None


def get_vector_memory() -> VectorMemory:
    global _instance
    if _instance is None:
        _instance = VectorMemory()
    return _instance
