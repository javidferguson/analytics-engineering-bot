"""
Code ReACT Agent.
Handles codebase search, file read/edit, and grep.
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.prebuilt import create_react_agent

from supervisor.state import AgentState

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are an expert code assistant.

Your capabilities:
- Semantic search over the codebase (find code by meaning, not exact text)
- Read files with optional line ranges
- Grep for exact text or regex patterns
- Edit files with search_replace (exact string replacement)
- Create or overwrite files with write

Guidelines:
- Use codebase_search first when exploring unfamiliar code
- Use grep for exact symbol/string lookups
- Read files before editing to understand context
- For search_replace: old_string must match exactly (including whitespace)
- Prefer search_replace over write when making targeted edits
- Cite file paths and line numbers when referencing code
"""


class CodeAgent:
    def __init__(self, llm: Any, tools: list[BaseTool]):
        self.agent = create_react_agent(
            model=llm,
            tools=tools,
            prompt=SystemMessage(content=SYSTEM_PROMPT),
        )

    async def ainvoke(self, state: AgentState) -> dict[str, Any]:
        result = await self.agent.ainvoke({"messages": state.messages})
        return {
            "messages": result["messages"],
            "context": {**state.context, "last_agent": "code"},
        }
