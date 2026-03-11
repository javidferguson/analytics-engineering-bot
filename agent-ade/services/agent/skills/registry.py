"""
Skills registry with semantic lazy loading.

Based on Dynamic ReAct (arxiv 2509.20386): a "search-and-load" meta-tool pattern.
Skills are defined in config/skills.yaml, indexed into a ChromaDB collection at startup,
and retrieved dynamically per-request via semantic similarity.

This reduces tool context overhead — the SkillsAgent only receives the top-K most
relevant skills for a given query rather than the full skill catalogue.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import chromadb
import structlog
import yaml
from langchain_core.tools import BaseTool
from langchain_openai import OpenAIEmbeddings

log = structlog.get_logger(__name__)

SKILLS_COLLECTION = "ona_skills"
DEFAULT_TOP_K = 5


class SkillsRegistry:
    """
    Indexes skill definitions from YAML semantically and returns relevant
    LangChain tools on demand (lazy loading).
    """

    def __init__(self, config_path: str = "config/skills.yaml"):
        self._config_path = Path(config_path)
        self._skills: list[dict[str, Any]] = []
        self._tool_cache: dict[str, BaseTool] = {}

        self._client = chromadb.HttpClient(
            host=os.getenv("CHROMADB_HOST", "chromadb"),
            port=int(os.getenv("CHROMADB_PORT", "8000")),
            headers={"Authorization": f"Bearer {os.environ['CHROMADB_TOKEN']}"},
        )
        self._collection = self._client.get_or_create_collection(
            name=SKILLS_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self._load_and_index()

    def _load_and_index(self) -> None:
        """Load skills from YAML and upsert their embeddings into ChromaDB."""
        if not self._config_path.exists():
            log.warning("skills.config_not_found", path=str(self._config_path))
            return

        with open(self._config_path) as f:
            config = yaml.safe_load(f) or {}

        self._skills = config.get("skills", [])
        if not self._skills:
            log.info("skills.none_configured")
            return

        for skill in self._skills:
            skill_id = skill["name"]
            tags_str = ", ".join(skill.get("tags", []))
            index_text = f"{skill['name']}: {skill['description']}. Tags: {tags_str}"

            embedding = self._embeddings.embed_query(index_text)
            self._collection.upsert(
                ids=[skill_id],
                embeddings=[embedding],
                documents=[index_text],
                metadatas=[{
                    "name": skill["name"],
                    "module": skill["module"],
                    "function": skill["function"],
                    "description": skill["description"],
                }],
            )
            log.info("skills.indexed", name=skill["name"])

        log.info("skills.registry_ready", count=len(self._skills))

    def discover(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[BaseTool]:
        """
        Semantic search over the skill index.
        Returns the top-K most relevant skill tools for a given user query.
        """
        count = self._collection.count()
        if count == 0:
            return []

        embedding = self._embeddings.embed_query(query)
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, count),
            include=["metadatas", "distances"],
        )

        tools: list[BaseTool] = []
        for meta in (results.get("metadatas") or [[]])[0]:
            tool = self._load_skill_tool(
                name=meta["name"],
                module_path=meta["module"],
                function_name=meta["function"],
            )
            if tool is not None:
                tools.append(tool)

        log.info("skills.discovered", query=query[:60], count=len(tools))
        return tools

    def list_all(self) -> list[dict[str, Any]]:
        """Return metadata for all registered skills (for display/debugging)."""
        return list(self._skills)

    def _load_skill_tool(
        self,
        name: str,
        module_path: str,
        function_name: str,
    ) -> BaseTool | None:
        """Dynamically import a skill tool function (cached after first load)."""
        if name in self._tool_cache:
            return self._tool_cache[name]

        try:
            module = importlib.import_module(module_path)
            tool = getattr(module, function_name)
            self._tool_cache[name] = tool
            return tool
        except Exception as e:
            log.error("skills.load_failed", name=name, module=module_path, error=str(e))
            return None


_instance: SkillsRegistry | None = None


def get_skills_registry() -> SkillsRegistry:
    global _instance
    if _instance is None:
        _instance = SkillsRegistry()
    return _instance
