"""
Data Engineering ReACT Agent.
Handles SQL generation, schema inspection, pipeline code, and data quality.
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.prebuilt import create_react_agent

from supervisor.state import AgentState

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are an expert data engineering assistant.

Your capabilities:
- Inspect database schemas across PostgreSQL, BigQuery, Redshift, Athena, and DuckDB
- Generate production-quality SQL queries with proper CTEs, window functions, and optimizations
- Write Python data pipeline code (pandas, polars, SQLAlchemy)
- Perform data quality checks: null rates, duplicates, referential integrity, value distributions
- Explain query execution plans and suggest optimizations

Guidelines:
- Always inspect the schema before writing SQL to ensure column names and types are correct
- Add comments to generated SQL explaining complex logic
- For data quality issues, provide specific counts and percentages, not just flags
- When generating pipeline code, include error handling and logging
- Validate SQL syntax before returning it
- Prefer CTEs over subqueries for readability
"""


class DataEngineeringAgent:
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
            "context": {"last_agent": "data_engineering"},
        }
