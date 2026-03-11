"""
Supervisor router — classifies incoming user intent and decides which
sub-agent(s) to delegate to. Uses structured output for reliability.
"""
from __future__ import annotations

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from supervisor.state import AgentName

ROUTER_SYSTEM_PROMPT = """You are the supervisor of a data engineering AI assistant called ONA.
Your job is to analyze the user's CURRENT MESSAGE and route it to the most appropriate specialized agent.

IMPORTANT: Memory context and user preferences provided in the conversation are background personalization only.
They tell you HOW to serve the user, NOT what they are currently asking for.
If the user's message is a greeting, question about memory, or small talk — route to FINISH regardless of their preferences.

Available agents:
- **data_engineering**: SQL generation, schema inspection, dbt pipelines, data pipeline code,
  data quality checks, table creation, ETL logic.
- **analytics**: Running queries against data warehouses, statistical analysis, trend detection,
  data profiling, ad-hoc exploration, finding insights in data.
- **code**: Searching the codebase, reading/editing files, grep for exact text.
  Use for: "find where X is defined", "add a function to do Y", "refactor Z", "fix bug in file".
- **reporting**: Creating Metabase dashboards/questions, generating PDF reports, generating
  downloadable HTML reports with charts.
- **skills**: Extended / custom capabilities beyond the above — for example: running dbt models,
  sending notifications, triggering external pipelines, or custom integrations.
  Use when the request involves an action not covered by the agents above.
- **FINISH**: The user's request has been fully answered and no further agent work is needed.

Routing rules:
- Choose the SINGLE most appropriate agent for the core task.
- If the request involves generating a report FROM an analysis, route to analytics first
  (the reporting agent will be called next automatically if an artifact is needed).
- If the message is conversational (greeting, clarification, thanks), return FINISH.
- Always return brief reasoning alongside your decision.

Complexity detection:
- Set is_complex=true when the request:
  * Spans multiple agents or requires a sequence of dependent steps
  * Is ambiguous and needs decomposition before execution
  * References multiple tables, pipelines, or systems together
  * Asks for end-to-end workflows (e.g. "inspect schema, write SQL, then generate a report")
- Set is_complex=false for single-step requests routable to one agent.

If a plan is already present in the conversation context, use it to inform routing.
"""


class RouterDecision(BaseModel):
    """Structured output from the supervisor router."""

    next_agent: AgentName = Field(
        description="The agent to route this request to."
    )
    reasoning: str = Field(
        description="One sentence explaining why this agent was chosen."
    )
    requires_followup_reporting: bool = Field(
        default=False,
        description="Set true if the analytics result should automatically be passed to the reporting agent.",
    )
    is_complex: bool = Field(
        default=False,
        description="True when the request requires multi-step planning across agents.",
    )


def build_router_chain(llm):
    """Return a chain that produces a RouterDecision from the conversation state."""
    structured_llm = llm.with_structured_output(RouterDecision)

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])

    return prompt | structured_llm


def route_after_agent(state) -> str:
    """
    Called after a sub-agent (non-reporting) completes.
    Checks if the analytics result should chain to reporting; otherwise routes to critic.
    """
    context = state.context or {}

    if (
        state.next_agent == "analytics"
        and context.get("requires_followup_reporting")
        and context.get("query_result") is not None
    ):
        return "reporting"

    return "critic"


def route_after_critic(state) -> str:
    """
    Called after the critic evaluates the last sub-agent response.
    Routes to 'supervisor' for a retry (with critique feedback injected),
    or to 'memory_save' when quality passes or max retries are exhausted.
    """
    result = state.critique_result or {}
    passed = result.get("passed", True)
    retries = state.critique_retries
    max_retries = state.max_critique_retries

    if passed or retries >= max_retries:
        return "memory_save"

    return "supervisor"
