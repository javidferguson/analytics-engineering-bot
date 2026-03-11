"""
Skills Agent.
Handles extended capabilities defined in config/skills.yaml.

Uses semantic lazy loading (Dynamic ReAct pattern): at invocation time, the registry
performs a semantic search over the skill catalogue and binds only the top-K most
relevant skills as tools — keeping the tool context lean and scalable to 100+ skills.
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent

from skills.registry import get_skills_registry
from supervisor.state import AgentState

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are a specialist agent for ONA with access to extended skills.

Your capabilities are loaded dynamically based on the user's request. Use the available
tools to complete the task. If the required skill is not available in your tool list,
clearly state that the skill is not configured.

Guidelines:
- Use tools in the correct sequence (check prerequisites before execution)
- Report success or failure clearly, with relevant output or error details
- Do not attempt to use tools not in your tool list
"""


class SkillsAgent:
    def __init__(self, llm: Any):
        self.llm = llm
        self.registry = get_skills_registry()

    async def ainvoke(self, state: AgentState) -> dict[str, Any]:
        # Determine the user's intent from the last human message
        user_message = ""
        for msg in reversed(state.messages):
            if hasattr(msg, "type") and msg.type == "human":
                user_message = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

        # Lazy-load relevant skills based on semantic similarity
        tools = self.registry.discover(user_message, top_k=5)

        if not tools:
            log.warning("skills_agent.no_tools_discovered", user_message=user_message[:80])
            no_skill_msg = SystemMessage(
                content="No matching skills found for this request. "
                        "Ask the user to check config/skills.yaml or describe available skills."
            )
            return {
                "messages": [no_skill_msg],
                "context": {**state.context, "last_agent": "skills"},
            }

        agent = create_react_agent(
            model=self.llm,
            tools=tools,
            prompt=SystemMessage(content=SYSTEM_PROMPT),
        )

        result = await agent.ainvoke({"messages": state.messages})

        log.info("skills_agent.completed", tools_loaded=len(tools))
        return {
            "messages": result["messages"],
            "context": {**state.context, "last_agent": "skills"},
        }
