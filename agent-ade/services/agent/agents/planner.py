"""
Planner Agent.
Generates a structured, ordered execution plan for complex multi-step requests
before the supervisor routes to domain sub-agents.

Pattern: Plan-and-Execute (LangGraph tutorial reference).
Runs as a single structured LLM call (not a ReAct loop) for speed.
The plan is injected into AgentState and used by the supervisor as routing context.
"""
from __future__ import annotations

from typing import Any, Literal

import structlog
from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field

from supervisor.state import AgentState

log = structlog.get_logger(__name__)

PLANNER_SYSTEM = """You are a planning specialist for ONA, a data engineering AI assistant.

Your job: decompose the user's request into a clear, ordered execution plan.

Available agents:
- data_engineering: SQL generation, schema inspection, dbt pipelines, data quality checks
- analytics: Query execution, statistical analysis, trend detection, insights
- code: Codebase search, file read/edit, grep, code modifications
- reporting: Metabase dashboards, PDF reports, HTML reports with charts
- skills: Extended capabilities (dbt runs, notifications, custom integrations)

Planning rules:
- Create the minimal number of steps needed — avoid over-engineering
- Order steps logically (e.g., schema inspection before SQL generation)
- Use the plan to expose dependencies between steps
- For simple single-agent tasks, create a 1-step plan
- If user memory/preferences are provided, incorporate them into the plan
"""


class Plan(BaseModel):
    """Structured output from the PlannerAgent."""

    steps: list[str] = Field(
        description="Ordered natural-language steps to complete the task"
    )
    agents_needed: list[str] = Field(
        description="Ordered list of agent names to invoke (one per step)"
    )
    estimated_complexity: Literal["low", "medium", "high"] = Field(
        description="Overall task complexity"
    )
    reasoning: str = Field(
        description="One sentence explaining the plan strategy"
    )


class PlannerAgent:
    """Creates an execution plan from the user's request."""

    def __init__(self, llm: Any):
        self.llm = llm.with_structured_output(Plan)

    async def ainvoke(self, state: AgentState) -> dict[str, Any]:
        memory_section = (
            f"\n\nUser memory context:\n{state.memory_context}"
            if state.memory_context
            else ""
        )
        prefs_section = ""
        if state.user_preferences:
            prefs_lines = "\n".join(f"  - {k}: {v}" for k, v in state.user_preferences.items())
            prefs_section = f"\n\nUser preferences:\n{prefs_lines}"

        prompt = [
            SystemMessage(content=PLANNER_SYSTEM + memory_section + prefs_section),
            *state.messages,
        ]

        plan: Plan = await self.llm.ainvoke(prompt)

        log.info(
            "planner.plan_created",
            steps=len(plan.steps),
            complexity=plan.estimated_complexity,
            agents=plan.agents_needed,
        )

        return {
            "plan": plan.steps,
            "plan_step_index": 0,
            "planning_mode": True,
            "context": {
                **state.context,
                "plan_agents": plan.agents_needed,
                "plan_complexity": plan.estimated_complexity,
                "plan_reasoning": plan.reasoning,
            },
        }
