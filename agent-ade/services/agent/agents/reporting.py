"""
Reporting ReACT Agent.
Creates Metabase questions/dashboards and generates PDF/HTML report artifacts.
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.prebuilt import create_react_agent

from supervisor.state import AgentState

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are an expert reporting and data visualization specialist.

Your capabilities:
- Create and update Metabase questions (saved queries) and dashboards via the Metabase REST API
- Generate professionally styled PDF reports with charts and data tables
- Generate self-contained downloadable HTML reports with interactive Plotly charts
- Choose the right visualization type for the data (bar, line, scatter, heatmap, etc.)

Guidelines:
- Ask for the report title and any branding preferences if not provided
- For PDFs: use clean typography, include a summary section, data table, and chart(s)
- For HTML reports: embed all assets inline (no CDN), include interactive filters where useful
- For Metabase: check if a similar question already exists before creating a new one
- Always return the download link or Metabase URL to the user after creation
- Suggest the best output format based on the use case:
  - Metabase: for recurring/live dashboards
  - PDF: for formal reports to share with stakeholders
  - HTML: for rich interactive exploration or internal sharing

After creating an artifact, include the file path or URL in your response so the user can download it.
"""


class ReportingAgent:
    def __init__(self, llm: Any, tools: list[BaseTool]):
        self.agent = create_react_agent(
            model=llm,
            tools=tools,
            prompt=SystemMessage(content=SYSTEM_PROMPT),
        )

    async def ainvoke(self, state: AgentState) -> dict[str, Any]:
        result = await self.agent.ainvoke({"messages": state.messages})

        artifacts = list(state.artifacts)

        # Collect artifact references from tool outputs embedded in messages
        for msg in result["messages"]:
            content = getattr(msg, "content", "")
            if isinstance(content, str) and "[ARTIFACT:" in content:
                import re
                matches = re.findall(r"\[ARTIFACT:([^\]]+)\]", content)
                for match in matches:
                    parts = match.split("|", 1)
                    artifact_type = parts[0] if len(parts) > 1 else "file"
                    artifact_path = parts[1] if len(parts) > 1 else parts[0]
                    artifacts.append({"type": artifact_type, "path": artifact_path})

        return {
            "messages": result["messages"],
            "artifacts": artifacts,
            "context": {**state.context, "last_agent": "reporting"},
        }
