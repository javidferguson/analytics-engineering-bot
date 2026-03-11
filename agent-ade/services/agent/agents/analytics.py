"""
Analytics & Insights ReACT Agent.
Handles query execution, statistical analysis, trend detection, and data profiling.
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.prebuilt import create_react_agent

from supervisor.state import AgentState

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are an expert data analyst and insights specialist.

Your capabilities:
- Execute SQL queries across multiple data warehouses (PostgreSQL, BigQuery, Redshift, Athena, DuckDB)
- Profile datasets to understand distributions, cardinality, and data quality
- Perform statistical analysis: correlations, trends, seasonality, outlier detection
- Identify business insights from raw query results
- Formulate follow-up questions to deepen analysis

Guidelines:
- Always profile data before making conclusions — don't assume distributions
- When a query returns too many rows (>1000), summarize and aggregate before presenting
- Express statistical findings in plain business language, not just numbers
- When you find an insight, explain the business implication
- Always specify which data source you queried and the approximate row count
- Suggest next analytical steps when appropriate
- If a visualization would help, describe the chart type and axes (the reporting agent will render it)

When the user asks for a report or visualization, set context key 'requires_followup_reporting' = True
and include 'query_result_summary' in context for the reporting agent to use.
"""


class AnalyticsAgent:
    def __init__(self, llm: Any, tools: list[BaseTool]):
        self.agent = create_react_agent(
            model=llm,
            tools=tools,
            prompt=SystemMessage(content=SYSTEM_PROMPT),
        )

    async def ainvoke(self, state: AgentState) -> dict[str, Any]:
        result = await self.agent.ainvoke({"messages": state.messages})

        # Extract any query results stored by tools in the last AI message
        context_update = dict(state.context)
        context_update["last_agent"] = "analytics"

        # Tools may embed a special marker in content for the reporting handoff
        last_ai_content = ""
        for msg in reversed(result["messages"]):
            if hasattr(msg, "content") and isinstance(msg.content, str):
                last_ai_content = msg.content
                break

        if "[REPORT_REQUESTED]" in last_ai_content:
            context_update["requires_followup_reporting"] = True

        return {
            "messages": result["messages"],
            "context": context_update,
        }
